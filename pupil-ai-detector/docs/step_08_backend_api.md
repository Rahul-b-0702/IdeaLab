# Step 08 - Backend API

## Status
Completed

## Implemented In
- backend/api_server.py

## What Was Implemented
- FastAPI application setup.
- CORS middleware for frontend communication.
- Request model with feature_vector validation.
- Optional frame_base64 field for camera frame payload.
- POST /analyze endpoint connected to predictor module.
- GET /health endpoint.
- HTTP error handling for missing model and invalid input.

## Endpoint
- POST /analyze

## Input
- feature_vector: [left_pupil, right_pupil, diff, contraction_speed, dilation_speed, reaction_time]
- frame_base64: optional

## Output
- predicted_disease
- confidence_score
- class_id

## Run
- python backend/api_server.py
