# Step 06 - Model Training Script

## Status
Completed

## Implemented In
- backend/train_model.py

## What Was Implemented
- Dataset loading from data/dataset.csv.
- Required column validation.
- Train/test split with optional stratification.
- Pipeline with median imputer and RandomForestClassifier.
- Accuracy and classification report output.
- Trained model serialization to models/model.pkl.

## Model Classes
- 0 Normal
- 1 Anisocoria
- 2 Stroke indicator
- 3 Drug overdose indicator
- 4 Concussion
- 5 Horner syndrome
- 6 Third nerve palsy
- 7 Optic nerve abnormality

## CLI
- python backend/train_model.py
