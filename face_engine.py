"""
Optimized face engine with two-tier processing:

1. FAST path (detection + landmarks only): ~15-20ms per frame
   - Uses allowed_modules=["detection", "landmark_2d_106"] 
   - No embedding extraction = much faster per face
   - Used for intermediate frames (bbox tracking + emotion from landmarks)

2. FULL path (detection + landmarks + recognition): ~40-80ms per frame
   - Full buffalo_l pipeline including w600k_r50 recognition
   - Used every Nth frame for identity matching
   - Embeddings cached and reused between full frames

Architecture:
  - detect_faces_fast(): returns bboxes + landmarks + pose (no embedding)
  - detect_faces_full(): returns everything including embedding
  - Caller decides which to use based on frame counter
"""

import time
from collections import deque
from typing import Dict, List, Optional, Tuple

import numpy as np
import cv2
from insightface.app import FaceAnalysis


def compute_iou(box_a: List[int], box_b: List[int]) -> float:
    """Compute Intersection over Union between two [x1, y1, x2, y2] bboxes."""
    x1 = max(box_a[0], box_b[0])
    y1 = max(box_a[1], box_b[1])
    x2 = min(box_a[2], box_b[2])
    y2 = min(box_a[3], box_b[3])
    inter = max(0, x2 - x1) * max(0, y2 - y1)
    if inter == 0:
        return 0.0
    area_a = (box_a[2] - box_a[0]) * (box_a[3] - box_a[1])
    area_b = (box_b[2] - box_b[0]) * (box_b[3] - box_b[1])
    union = area_a + area_b - inter
    if union <= 0:
        return 0.0
    return inter / union


class RecognitionTracker:
    """Multi-frame voting system for stable face recognition.

    Tracks last N recognition results per face (matched by bbox IoU).
    Requires confirmation_frames consistent matches before labeling someone.
    Once confirmed, identity is sticky for sticky_seconds even if 1-2 frames mismatch.
    Auto-decays tracks not seen for decay_seconds.
    """

    def __init__(self, confirmation_frames: int = 3, sticky_seconds: float = 15.0,
                 threshold: float = 0.35, history_size: int = 5,
                 iou_threshold: float = 0.3, decay_seconds: float = 10.0):
        self._confirmation_frames = confirmation_frames
        self._sticky_seconds = sticky_seconds
        self._threshold = threshold
        self._history_size = history_size
        self._iou_threshold = iou_threshold
        self._decay_seconds = decay_seconds
        self._next_track_id = 0

        # track_id -> tracking state
        self._tracks = {}  # type: Dict[int, dict]

    def match_or_create_track(self, bbox: List[int], timestamp: float) -> int:
        """Match a bbox to an existing track using IoU, or create a new one.

        Returns the track_id for this face.
        """
        best_track_id = None
        best_iou = 0.0

        for track_id, track in self._tracks.items():
            iou = compute_iou(bbox, track["bbox"])
            if iou > best_iou:
                best_iou = iou
                best_track_id = track_id

        if best_iou >= self._iou_threshold and best_track_id is not None:
            self._tracks[best_track_id]["bbox"] = bbox
            self._tracks[best_track_id]["last_seen"] = timestamp
            return best_track_id

        # Create new track
        track_id = self._next_track_id
        self._next_track_id += 1
        self._tracks[track_id] = {
            "bbox": bbox,
            "votes": deque(maxlen=self._history_size * 2),
            "confirmed_id": None,
            "confirmed_name": "Unknown",
            "confirmed_at": 0.0,
            "last_seen": timestamp,
            "confidence_history": deque(maxlen=self._history_size),
        }
        return track_id

    def update(self, track_id: int, embedding, enrolled: list,
               timestamp: float) -> Tuple[Optional[int], str, float, str]:
        """Process a recognition result for a tracked face.

        Call match_or_create_track first to get the track_id, then call this
        with the embedding from a recognition frame.

        Returns (person_id, name, confidence, status) where status is
        'confirmed', 'pending', or 'unknown'.
        """
        track = self._tracks.get(track_id)
        if track is None:
            return None, "Unknown", 0.0, "unknown"

        track["last_seen"] = timestamp

        # Match embedding against enrolled
        person_id, name, similarity = self._match_embedding(embedding, enrolled)

        # Record this vote
        track["votes"].append((timestamp, person_id, name, similarity))
        if similarity > 0:
            track["confidence_history"].append(similarity)

        # Check if we have a confirmed identity that's still sticky
        if track["confirmed_id"] is not None:
            time_since_confirm = timestamp - track["confirmed_at"]
            if time_since_confirm < self._sticky_seconds:
                # Still within sticky window — check if votes overwhelmingly disagree
                recent_votes = [(t, pid, n, s) for t, pid, n, s in track["votes"]
                                if timestamp - t < 3.0]
                if recent_votes:
                    disagree_count = sum(1 for _, pid, _, _ in recent_votes
                                         if pid != track["confirmed_id"])
                    # Only override if ALL recent votes disagree
                    if disagree_count < len(recent_votes):
                        avg_conf = self._rolling_confidence(track)
                        return (track["confirmed_id"], track["confirmed_name"],
                                avg_conf, "confirmed")

            # Sticky expired or all votes disagree — re-evaluate
            if time_since_confirm >= self._sticky_seconds:
                track["confirmed_id"] = None
                track["confirmed_name"] = "Unknown"

        # Count votes for each identity in recent window
        vote_window = [(t, pid, n, s) for t, pid, n, s in track["votes"]
                       if timestamp - t < 5.0]
        if not vote_window:
            return None, "Unknown", 0.0, "unknown"

        # Tally votes by person_id
        vote_counts = {}  # type: Dict[Optional[int], int]
        vote_names = {}  # type: Dict[Optional[int], str]
        for _, pid, n, s in vote_window:
            if pid is not None:
                vote_counts[pid] = vote_counts.get(pid, 0) + 1
                vote_names[pid] = n

        if not vote_counts:
            return None, "Unknown", 0.0, "unknown"

        # Find the candidate with most votes
        best_pid = max(vote_counts, key=vote_counts.get)
        best_count = vote_counts[best_pid]
        best_name = vote_names[best_pid]

        avg_conf = self._rolling_confidence(track)

        if best_count >= self._confirmation_frames:
            # Confirmed!
            track["confirmed_id"] = best_pid
            track["confirmed_name"] = best_name
            track["confirmed_at"] = timestamp
            return best_pid, best_name, avg_conf, "confirmed"
        elif best_count >= 1:
            # Pending — have some votes but not enough
            return best_pid, best_name, avg_conf, "pending"
        else:
            return None, "Unknown", 0.0, "unknown"

    def get_identity(self, track_id: int) -> Tuple[Optional[int], str, float, str]:
        """Get current identity for a tracked face without updating votes."""
        track = self._tracks.get(track_id)
        if track is None:
            return None, "Unknown", 0.0, "unknown"

        if track["confirmed_id"] is not None:
            now = time.time()
            if now - track["confirmed_at"] < self._sticky_seconds:
                avg_conf = self._rolling_confidence(track)
                return track["confirmed_id"], track["confirmed_name"], avg_conf, "confirmed"
            # Sticky expired
            track["confirmed_id"] = None
            track["confirmed_name"] = "Unknown"

        # Check if there's a pending best candidate from votes
        now = time.time()
        vote_window = [(t, pid, n, s) for t, pid, n, s in track["votes"]
                       if now - t < 5.0]
        vote_counts = {}  # type: Dict[Optional[int], int]
        vote_names = {}  # type: Dict[Optional[int], str]
        for _, pid, n, s in vote_window:
            if pid is not None:
                vote_counts[pid] = vote_counts.get(pid, 0) + 1
                vote_names[pid] = n

        if vote_counts:
            best_pid = max(vote_counts, key=vote_counts.get)
            best_count = vote_counts[best_pid]
            avg_conf = self._rolling_confidence(track)
            if best_count >= self._confirmation_frames:
                return best_pid, vote_names[best_pid], avg_conf, "confirmed"
            elif best_count >= 1:
                return best_pid, vote_names[best_pid], avg_conf, "pending"

        return None, "Unknown", 0.0, "unknown"

    def cleanup(self, now: float, stale_seconds: Optional[float] = None):
        """Remove tracks that haven't been seen recently."""
        if stale_seconds is None:
            stale_seconds = self._decay_seconds
        stale = [tid for tid, t in self._tracks.items()
                 if now - t["last_seen"] > stale_seconds]
        for tid in stale:
            del self._tracks[tid]

    def _match_embedding(self, query, enrolled: list):
        """Match embedding against enrolled faces using the tracker's threshold."""
        if query is None or not enrolled:
            return None, "Unknown", 0.0
        best_id, best_name, best_sim = None, "Unknown", 0.0
        for person_id, name, emb in enrolled:
            sim = float(
                np.dot(query, emb) / (np.linalg.norm(query) * np.linalg.norm(emb) + 1e-6)
            )
            if sim > best_sim:
                best_sim = sim
                best_id = person_id
                best_name = name
        if best_sim >= self._threshold:
            return best_id, best_name, round(best_sim, 3)
        return None, "Unknown", round(best_sim, 3)

    def _rolling_confidence(self, track: dict) -> float:
        """Compute rolling average of last N similarity scores."""
        hist = track["confidence_history"]
        if not hist:
            return 0.0
        return round(sum(hist) / len(hist), 3)


class FaceEngine:
    def __init__(self):
        providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]

        # Full pipeline — used for recognition frames
        self.app = FaceAnalysis(name="buffalo_l", providers=providers)
        self.app.prepare(ctx_id=-1, det_size=(320, 320))

        # Fast pipeline — detection + landmarks only (skip recognition + genderage)
        self.fast_app = FaceAnalysis(
            name="buffalo_l",
            allowed_modules=["detection", "landmark_2d_106"],
            providers=providers,
        )
        self.fast_app.prepare(ctx_id=-1, det_size=(320, 320))

        # Separate instance for enrollment (higher quality)
        self._enroll_app = None

    def _get_enroll_app(self):
        if self._enroll_app is None:
            providers = ["CoreMLExecutionProvider", "CPUExecutionProvider"]
            self._enroll_app = FaceAnalysis(name="buffalo_l", providers=providers)
            self._enroll_app.prepare(ctx_id=-1, det_size=(640, 640))
        return self._enroll_app

    def extract_embedding(self, image_bytes: bytes):
        """Extract embedding for enrollment (high quality)."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        faces = self._get_enroll_app().get(img)
        if not faces:
            return None
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding

    def detect_faces_fast(self, frame: np.ndarray) -> list:
        """Fast detection: bboxes + landmarks + pose only. No embeddings.
        ~15-20ms on M2 with CoreML."""
        faces = self.fast_app.get(frame)
        return self._format_results(faces, include_embedding=False)

    def detect_faces(self, frame: np.ndarray) -> list:
        """Full detection: bboxes + landmarks + pose + embeddings.
        ~40-80ms on M2 depending on face count."""
        faces = self.app.get(frame)
        return self._format_results(faces, include_embedding=True)

    def _format_results(self, faces, include_embedding: bool) -> list:
        result = []
        for face in faces:
            bbox = [int(x) for x in face.bbox]
            pose = (
                [float(x) for x in face.pose]
                if hasattr(face, "pose") and face.pose is not None
                else None
            )

            landmarks = None
            landmark_count = 0
            if hasattr(face, "landmark_2d_106") and face.landmark_2d_106 is not None:
                landmarks = face.landmark_2d_106.tolist()
                landmark_count = 106
            elif hasattr(face, "landmark_3d_68") and face.landmark_3d_68 is not None:
                landmarks = face.landmark_3d_68.tolist()
                landmark_count = 68
            elif hasattr(face, "kps") and face.kps is not None:
                landmarks = face.kps.tolist()
                landmark_count = len(landmarks)

            embedding = None
            if include_embedding and hasattr(face, "embedding") and face.embedding is not None:
                embedding = face.embedding

            result.append({
                "bbox": bbox,
                "embedding": embedding,
                "pose": pose,
                "landmarks": landmarks,
                "landmark_count": landmark_count,
            })
        return result

    def extract_embedding_live(self, image_bytes: bytes):
        """Extract embedding using the SAME pipeline as live detection.
        Use this for enrollment from the live camera feed so embeddings match."""
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        # Use the same app/det_size as live detection for consistent embeddings
        faces = self.app.get(img)
        if not faces:
            return None
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding

    def match_embedding(self, query: np.ndarray, enrolled: list, threshold: float = 0.35):
        if query is None or not enrolled:
            return None, "Unknown", 0.0
        best_id, best_name, best_sim = None, "Unknown", 0.0
        for person_id, name, emb in enrolled:
            sim = float(
                np.dot(query, emb) / (np.linalg.norm(query) * np.linalg.norm(emb) + 1e-6)
            )
            if sim > best_sim:
                best_sim = sim
                best_id = person_id
                best_name = name
        if best_sim >= threshold:
            return best_id, best_name, round(best_sim, 3)
        return None, "Unknown", round(best_sim, 3)
