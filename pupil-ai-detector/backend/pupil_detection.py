"""Pupil detection from a cropped eye image."""

from __future__ import annotations

from typing import Dict, Optional, Tuple

import cv2
import numpy as np


def _fallback_contour_pupil(binary_image: np.ndarray) -> Tuple[Optional[Tuple[int, int]], int]:
	"""Fallback pupil estimation using largest dark contour."""
	contours, _ = cv2.findContours(binary_image, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not contours:
		return None, 0

	largest = max(contours, key=cv2.contourArea)
	(x, y), radius = cv2.minEnclosingCircle(largest)
	if radius <= 0:
		return None, 0
	return (int(x), int(y)), int(radius)


def detect_pupil(eye_image: np.ndarray) -> Dict[str, object]:
	"""Detect pupil center and radius from an eye image.

	Steps:
	1. Convert image to grayscale
	2. Apply Gaussian blur
	3. Threshold to isolate dark region
	4. Detect circle with HoughCircles
	5. Return center and radius
	"""
	if eye_image is None or eye_image.size == 0:
		return {"center": None, "radius": 0}

	height, width = eye_image.shape[:2]
	max_reasonable_radius = int(max(2, min(height, width) * 0.45))

	gray = cv2.cvtColor(eye_image, cv2.COLOR_BGR2GRAY)
	blurred = cv2.GaussianBlur(gray, (9, 9), 2)

	_, thresh = cv2.threshold(
		blurred,
		0,
		255,
		cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU,
	)

	circles = cv2.HoughCircles(
		blurred,
		cv2.HOUGH_GRADIENT,
		dp=1.2,
		minDist=max(8, eye_image.shape[0] // 8),
		param1=100,
		param2=18,
		minRadius=max(2, eye_image.shape[0] // 20),
		maxRadius=max(8, eye_image.shape[0] // 3),
	)

	if circles is not None and len(circles[0]) > 0:
		circles = np.round(circles[0, :]).astype(int)
		x, y, r = circles[0]
		if r <= 0 or r > max_reasonable_radius:
			return {"center": None, "radius": 0}
		return {"center": (int(x), int(y)), "radius": int(r)}

	center, radius = _fallback_contour_pupil(thresh)
	if radius <= 0 or radius > max_reasonable_radius:
		return {"center": None, "radius": 0}
	return {"center": center, "radius": radius}


__all__ = ["detect_pupil"]
