# Step 05 - Dataset Collection Script

## Status
Completed

## Implemented In
- backend/dataset_collector.py

## What Was Implemented
- Synthetic pupil feature generation for four classes.
- Balanced class sampling with configurable sample count.
- Reproducible generation using random seed control.
- CSV dataset row generation and export.
- Class mapping for labels:
	- 0 normal
	- 1 anisocoria
	- 2 stroke_like
	- 3 drug_overdose_like

## Output CSV
- data/dataset.csv

## Output Columns
- left_pupil
- right_pupil
- diff
- contraction_speed
- dilation_speed
- reaction_time
- label

## CLI
- python backend/dataset_collector.py --samples 600 --seed 42
