# Step 07 - Prediction Module

## Status
Completed

## Implemented In
- backend/predictor.py

## What Was Implemented
- Model loading from models/model.pkl.
- Feature vector length and order validation.
- Single-sample prediction from extracted features.
- Probability extraction when model supports predict_proba.
- Class ID to medical label mapping.

## Main Function
- predict_condition(feature_vector)

## Response
- class_id
- predicted_label
- probability
