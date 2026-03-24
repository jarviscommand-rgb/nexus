import numpy as np
import cv2
from insightface.app import FaceAnalysis


class FaceEngine:
    def __init__(self):
        self.app = FaceAnalysis(name="buffalo_l", providers=["CPUExecutionProvider"])
        self.app.prepare(ctx_id=-1, det_size=(640, 640))

    def extract_embedding(self, image_bytes: bytes):
        nparr = np.frombuffer(image_bytes, np.uint8)
        img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
        if img is None:
            return None
        faces = self.app.get(img)
        if not faces:
            return None
        largest = max(faces, key=lambda f: (f.bbox[2] - f.bbox[0]) * (f.bbox[3] - f.bbox[1]))
        return largest.embedding

    def detect_faces(self, frame: np.ndarray) -> list:
        faces = self.app.get(frame)
        result = []
        for face in faces:
            bbox = [int(x) for x in face.bbox]
            pose = [float(x) for x in face.pose] if hasattr(face, 'pose') else None
            result.append({"bbox": bbox, "embedding": face.embedding, "pose": pose})
        return result

    def match_embedding(self, query: np.ndarray, enrolled: list, threshold: float = 0.45):
        if not enrolled:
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
