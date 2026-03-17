# Step 12 - Full Run Guide

## Purpose
Run the project end-to-end with real webcam frames and backend pupil analysis.

## Prerequisites
- Use the parent virtual environment at ../.venv
- Install dependencies:

powershell
& "d:/VS Code/Pupil Light Reflex/.venv/Scripts/python.exe" -m pip install -r requirements.txt

- Frontend dependencies:

powershell
cd frontend
npm install

## 1. Collect Dataset
powershell
cd "d:/VS Code/Pupil Light Reflex/pupil-ai-detector"
& "d:/VS Code/Pupil Light Reflex/.venv/Scripts/python.exe" backend/dataset_collector.py

## 2. Train Model
powershell
cd "d:/VS Code/Pupil Light Reflex/pupil-ai-detector"
& "d:/VS Code/Pupil Light Reflex/.venv/Scripts/python.exe" backend/train_model.py

## 3. Run Backend API
powershell
cd "d:/VS Code/Pupil Light Reflex/pupil-ai-detector/backend"
& "d:/VS Code/Pupil Light Reflex/.venv/Scripts/python.exe" api_server.py

## 4. Run Frontend
powershell
cd "d:/VS Code/Pupil Light Reflex/pupil-ai-detector/frontend"
npm start

## Runtime Notes
- Frontend sends captured webcam frames to POST /analyze.
- Backend decodes each frame and runs eye + pupil detection.
- Eye detection prefers MediaPipe FaceMesh when available and falls back to OpenCV Haar eye detection.
- Backend computes feature vector from time history and predicts class.
- Frontend includes session_id so rolling history is isolated per client session.
- If model.pkl is missing or invalid, heuristic fallback prediction is used.
