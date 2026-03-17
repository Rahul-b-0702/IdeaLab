"""Real-time eye detection using MediaPipe Face Mesh."""

from __future__ import annotations
from typing import Optional, Tuple

import cv2
import mediapipe as mp
import numpy as np

# Eye landmark subsets
LEFT_EYE_LANDMARKS = [33, 133, 159, 145, 153, 154, 155, 158, 160, 161, 246]
RIGHT_EYE_LANDMARKS = [362, 263, 386, 374, 380, 381, 382, 385, 387, 388, 466]

# Initialize FaceMesh safely.
# Some mediapipe builds expose only `mp.tasks` and do not include `mp.solutions`.
try:
    _mp_face_mesh = getattr(mp, "solutions", None)
    if _mp_face_mesh is not None:
        _mp_face_mesh = _mp_face_mesh.face_mesh
        _face_mesh = _mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        )
    else:
        _face_mesh = None
except Exception as e:
    print("MediaPipe initialization failed:", e)
    _face_mesh = None

# OpenCV fallback detector (works when MediaPipe FaceMesh is unavailable).
_eye_cascade = cv2.CascadeClassifier(
    cv2.data.haarcascades + "haarcascade_eye_tree_eyeglasses.xml"
)


def _crop_eye_region(
    frame: np.ndarray,
    landmarks,
    eye_indices: list[int],
    margin: int = 8,
) -> Optional[np.ndarray]:
    """Crop an eye region from the input frame."""

    height, width = frame.shape[:2]
    points = []

    for idx in eye_indices:
        lm = landmarks[idx]
        x = int(lm.x * width)
        y = int(lm.y * height)
        points.append((x, y))

    xs = [p[0] for p in points]
    ys = [p[1] for p in points]

    x_min = max(0, min(xs) - margin)
    x_max = min(width, max(xs) + margin)
    y_min = max(0, min(ys) - margin)
    y_max = min(height, max(ys) + margin)

    if x_max <= x_min or y_max <= y_min:
        return None

    return frame[y_min:y_max, x_min:x_max].copy()


def detect_eyes(frame: np.ndarray) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
    """Detect and crop left and right eye regions."""

    if frame is None or frame.size == 0:
        return None, None

    if _face_mesh is not None:
        rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        result = _face_mesh.process(rgb_frame)

        if result.multi_face_landmarks:
            face_landmarks = result.multi_face_landmarks[0].landmark

            left_eye = _crop_eye_region(frame, face_landmarks, LEFT_EYE_LANDMARKS)
            right_eye = _crop_eye_region(frame, face_landmarks, RIGHT_EYE_LANDMARKS)
            if left_eye is not None and right_eye is not None:
                return left_eye, right_eye

    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    eyes = _eye_cascade.detectMultiScale(
        gray,
        scaleFactor=1.1,
        minNeighbors=5,
        minSize=(20, 20),
    )

    if len(eyes) < 2:
        return None, None

    # Pick the two largest detections and sort by x so left/right order is stable.
    eyes_sorted = sorted(eyes, key=lambda e: int(e[2] * e[3]), reverse=True)[:2]
    eyes_sorted = sorted(eyes_sorted, key=lambda e: int(e[0]))
    (x1, y1, w1, h1), (x2, y2, w2, h2) = eyes_sorted

    margin = 8
    h, w = frame.shape[:2]

    def _crop_box(x: int, y: int, bw: int, bh: int) -> Optional[np.ndarray]:
        x_min = max(0, x - margin)
        y_min = max(0, y - margin)
        x_max = min(w, x + bw + margin)
        y_max = min(h, y + bh + margin)
        if x_max <= x_min or y_max <= y_min:
            return None
        return frame[y_min:y_max, x_min:x_max].copy()

    left_eye = _crop_box(int(x1), int(y1), int(w1), int(h1))
    right_eye = _crop_box(int(x2), int(y2), int(w2), int(h2))

    return left_eye, right_eye


__all__ = ["detect_eyes"]