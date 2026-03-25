"""
Lightweight expression estimation from InsightFace landmarks.

Instead of running a separate FER CNN (~50-200ms per face), we derive
emotion from the 106-point or 5-point landmarks that InsightFace already
computes as part of its detection pipeline — effectively FREE.

Signals used:
  - Mouth curvature (smile vs frown) from landmark geometry
  - Eye aspect ratio (surprise = wide open, sad = squinted)
  - Brow height relative to eyes (raised = surprise/confused)
  - Mouth openness (surprise, speaking)

Maps to our 5-emotion set: happy, neutral, confused, sad, distracted
"""

import math
import numpy as np


EMOTION_MAP = {
    "happy": "happy",
    "sad": "sad",
    "fear": "confused",
    "disgust": "confused",
    "angry": "distracted",
    "surprise": "distracted",
    "neutral": "neutral",
}

EMOTION_COLORS = {
    "happy": "#22c55e",
    "sad": "#ef4444",
    "confused": "#f97316",
    "distracted": "#eab308",
    "neutral": "#94a3b8",
}


def _dist(a, b):
    return math.sqrt((a[0] - b[0]) ** 2 + (a[1] - b[1]) ** 2)


class ExpressionEngine:
    """Zero-cost expression estimation from InsightFace landmarks."""

    def __init__(self):
        self._fer = None  # Keep lazy FER as fallback, but don't use it by default

    def analyze_from_landmarks(self, landmarks, landmark_count: int) -> str:
        """Estimate emotion from landmark geometry. ~0ms cost."""
        if landmarks is None or landmark_count == 0:
            return "neutral"

        try:
            if landmark_count == 106:
                return self._analyze_106(landmarks)
            elif landmark_count >= 68:
                return self._analyze_68(landmarks)
            elif landmark_count == 5:
                return self._analyze_5(landmarks)
        except Exception:
            pass
        return "neutral"

    def _analyze_106(self, lm) -> str:
        """Analyze using InsightFace's 106-point landmarks.
        
        Key landmark indices for 106-point model:
        - Left eye: 33-42
        - Right eye: 87-96  
        - Nose tip: 72
        - Mouth outer: 52-71
        - Left brow: 43-51
        - Right brow: 97-105
        - Mouth corners: 52 (left), 61 (right)
        - Upper lip top: 56-57
        - Lower lip bottom: 65-66
        """
        # Mouth curvature: compare mouth corner height to mouth center
        mouth_left = lm[52]
        mouth_right = lm[61]
        upper_lip_center = lm[57]  # top center of upper lip
        lower_lip_center = lm[65]  # bottom center of lower lip

        # Mouth corner average height vs lip center height
        corner_avg_y = (mouth_left[1] + mouth_right[1]) / 2
        mouth_center_y = (upper_lip_center[1] + lower_lip_center[1]) / 2

        # Mouth width for normalization
        mouth_width = _dist(mouth_left, mouth_right)
        if mouth_width < 1:
            return "neutral"

        # Smile ratio: negative = corners above center (smile), positive = below (frown)
        smile_ratio = (corner_avg_y - mouth_center_y) / mouth_width

        # Mouth openness
        mouth_open = _dist(upper_lip_center, lower_lip_center) / mouth_width

        # Eye aspect ratio (openness)
        # Left eye: top=35, bottom=40
        left_eye_open = _dist(lm[35], lm[40])
        left_eye_width = _dist(lm[33], lm[39])
        left_ear = left_eye_open / (left_eye_width + 1e-6)

        # Right eye: top=89, bottom=94
        right_eye_open = _dist(lm[89], lm[94])
        right_eye_width = _dist(lm[87], lm[93])
        right_ear = right_eye_open / (right_eye_width + 1e-6)

        avg_ear = (left_ear + right_ear) / 2

        # Brow height relative to eyes
        # Left brow center: ~47, left eye top: 35
        left_brow_height = lm[35][1] - lm[47][1]  # positive = brow above eye
        right_brow_height = lm[89][1] - lm[101][1]
        brow_raise = (left_brow_height + right_brow_height) / 2

        # Normalize brow raise by eye width
        norm_brow = brow_raise / (left_eye_width + 1e-6)

        return self._classify(smile_ratio, mouth_open, avg_ear, norm_brow)

    def _analyze_68(self, lm) -> str:
        """Analyze using 68-point landmarks.
        
        Key indices:
        - Mouth corners: 48, 54
        - Upper lip top center: 51
        - Lower lip bottom center: 57
        - Left eye: 36-41
        - Right eye: 42-47
        - Left brow: 17-21
        - Right brow: 22-26
        """
        mouth_left = lm[48]
        mouth_right = lm[54]
        upper_lip = lm[51]
        lower_lip = lm[57]

        mouth_width = _dist(mouth_left, mouth_right)
        if mouth_width < 1:
            return "neutral"

        corner_avg_y = (mouth_left[1] + mouth_right[1]) / 2
        mouth_center_y = (upper_lip[1] + lower_lip[1]) / 2
        smile_ratio = (corner_avg_y - mouth_center_y) / mouth_width

        mouth_open = _dist(upper_lip, lower_lip) / mouth_width

        # Eye aspect ratio
        left_ear = _dist(lm[37], lm[41]) / (_dist(lm[36], lm[39]) + 1e-6)
        right_ear = _dist(lm[43], lm[47]) / (_dist(lm[42], lm[45]) + 1e-6)
        avg_ear = (left_ear + right_ear) / 2

        # Brow raise
        left_brow_h = lm[37][1] - lm[19][1]
        right_brow_h = lm[43][1] - lm[24][1]
        brow_raise = (left_brow_h + right_brow_h) / 2
        norm_brow = brow_raise / (_dist(lm[36], lm[39]) + 1e-6)

        return self._classify(smile_ratio, mouth_open, avg_ear, norm_brow)

    def _analyze_5(self, lm) -> str:
        """Minimal analysis from 5-point landmarks (eyes, nose, mouth corners).
        Points: left_eye, right_eye, nose, mouth_left, mouth_right
        """
        mouth_left = lm[3]
        mouth_right = lm[4]
        nose = lm[2]
        
        mouth_width = _dist(mouth_left, mouth_right)
        if mouth_width < 1:
            return "neutral"
        
        # With only 5 points, we can check mouth curvature relative to nose
        corner_avg_y = (mouth_left[1] + mouth_right[1]) / 2
        # If corners are higher than expected (closer to nose), it's a smile
        nose_to_mouth = corner_avg_y - nose[1]
        ratio = nose_to_mouth / mouth_width
        
        if ratio < 0.3:
            return "happy"
        elif ratio > 0.6:
            return "sad"
        return "neutral"

    def _classify(self, smile_ratio: float, mouth_open: float,
                  eye_aspect_ratio: float, brow_raise: float) -> str:
        """Classify emotion from geometric features.
        
        Thresholds tuned for typical classroom scenarios.
        """
        # Strong smile detection
        if smile_ratio < -0.15 and mouth_open < 0.4:
            return "happy"
        if smile_ratio < -0.08:
            return "happy"

        # Surprise/confusion: wide eyes + open mouth + raised brows
        if eye_aspect_ratio > 0.35 and mouth_open > 0.3:
            return "confused"  # maps surprise/fear to confused

        # Raised brows without open mouth = confused/thinking
        if brow_raise > 1.5 and eye_aspect_ratio > 0.3:
            return "confused"

        # Sad: frown + squinted eyes
        if smile_ratio > 0.1 and eye_aspect_ratio < 0.2:
            return "sad"

        # Frown without squint = distracted/annoyed
        if smile_ratio > 0.15:
            return "distracted"

        # Very squinted eyes = fatigued/distracted
        if eye_aspect_ratio < 0.15:
            return "distracted"

        return "neutral"

    # Legacy method — kept for backward compatibility but should not be called
    # in the optimized pipeline
    def analyze(self, frame, bbox: list) -> str:
        """FER-based analysis. SLOW — avoid in real-time pipeline."""
        try:
            x1, y1, x2, y2 = bbox
            pad = 20
            h, w = frame.shape[:2]
            x1 = max(0, x1 - pad)
            y1 = max(0, y1 - pad)
            x2 = min(w, x2 + pad)
            y2 = min(h, y2 + pad)
            face_crop = frame[y1:y2, x1:x2]
            if face_crop.size == 0:
                return "neutral"
            if self._fer is None:
                from fer.fer import FER
                self._fer = FER(mtcnn=False)
            result = self._fer.detect_emotions(face_crop)
            if not result:
                return "neutral"
            emotions = result[0]["emotions"]
            dominant = max(emotions, key=emotions.get)
            return EMOTION_MAP.get(dominant, "neutral")
        except Exception:
            return "neutral"
