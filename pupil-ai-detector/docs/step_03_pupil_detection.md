# Step 03 - Pupil Detection

## Status
Completed

## Implemented In
- backend/pupil_detection.py

## What Was Implemented
- Grayscale conversion.
- Gaussian blur preprocessing.
- Otsu inverse threshold for dark pupil isolation.
- HoughCircles pupil detection.
- Fallback contour-based enclosing circle when HoughCircles fails.
- Structured response with center and radius.

## Main Function
- detect_pupil(eye_image)

## Output Format
- {"center": (x, y), "radius": r}
- If not found: center is None and radius is 0.
