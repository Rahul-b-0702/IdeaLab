# Implementation Log

## Camera Module
Added support for laptop webcam and IP Webcam streaming.

Purpose:
Allows flexible camera input for pupil detection.

---

## Eye Detection
Used MediaPipe Face Mesh with OpenCV Haar fallback.

Purpose:
Locate eye landmarks precisely.

---

## Pupil Detection
Implemented Hough Circle detection with contour fallback.

Purpose:
Extract pupil radius and center.

---

## Feature Extraction
Added feature extraction for pupil response analysis.

Purpose:
Generate a machine-learning feature vector from pupil measurements.

---

## Dataset Collection
Script generates synthetic pupil-response feature rows for training.

Purpose:
Generate training data.

---

## Model Training
Random Forest classifier.

Purpose:
Predict neurological abnormalities.

---

## Prediction Module
Added model loading and probability-based disease inference.

Purpose:
Convert feature vector into condition prediction.

---

## Backend API
Implemented FastAPI endpoint /analyze.

Purpose:
Serve model predictions to frontend and external clients.

---

## Frontend
React UI implemented.

Purpose:
User-friendly interaction with real-time camera feed.

---

## Final Execution Workflow
Step 1: Collect dataset

Step 2: Train model

Step 3: Run backend API

Step 4: Start React UI

Step 5: Capture webcam / IP webcam

Step 6: Run pupil detection

Step 7: AI prediction displayed

Notes:
- Session-based history is used in the backend to avoid cross-client feature contamination.
- If MediaPipe FaceMesh is unavailable in the environment, OpenCV eye detection is used.

FREE OF COST IMPLEMENTATION
