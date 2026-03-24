import cv2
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


class ExpressionEngine:
    def __init__(self):
        self._fer = None

    def _get_fer(self):
        if self._fer is None:
            from fer.fer import FER
            self._fer = FER(mtcnn=False)  # Use OpenCV haarcascade (faster, no TF needed for detection)
        return self._fer

    def analyze(self, frame: np.ndarray, bbox: list) -> str:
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
            fer = self._get_fer()
            result = fer.detect_emotions(face_crop)
            if not result:
                return "neutral"
            emotions = result[0]["emotions"]
            dominant = max(emotions, key=emotions.get)
            return EMOTION_MAP.get(dominant, "neutral")
        except Exception:
            return "neutral"
