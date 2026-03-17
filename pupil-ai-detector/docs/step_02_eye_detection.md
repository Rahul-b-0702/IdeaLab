# Step 02 - Eye Detection

## Status
Completed

## Implemented In
- backend/eye_detection.py

## What Was Implemented
- MediaPipe Face Mesh initialization for real-time face landmarks.
- Left and right eye landmark index groups.
- Landmark-to-pixel conversion.
- Eye bounding box crop with margin and boundary checks.
- Real-time frame processing and tuple return.

## Main Function
- detect_eyes(frame)

## Output
- tuple(left_eye, right_eye)

## Dependency
- mediapipe
- opencv-python
- numpy
