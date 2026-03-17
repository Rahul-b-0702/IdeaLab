# Step 01 - Camera Access

## Status
Completed

## Implemented In
- backend/camera.py

## What Was Implemented
- Webcam capture via OpenCV default camera index 0.
- IP webcam capture support for Android stream URLs.
- Shared stream capture routine for both modes.
- Continuous frame generator output for downstream pipeline.
- Exit control using q key.
- Safe camera/window cleanup in finally block.

## Public Functions
- start_webcam()
- start_ip_webcam(url)

## Input Example
- http://192.168.0.10:8080/video

## Output
- Continuous frames for pupil detection pipeline.
