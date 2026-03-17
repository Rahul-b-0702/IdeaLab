"""Synthetic dataset generator for pupil-analysis training data.

Generates at least 500 samples across classes:
- normal
- stroke_like
- drug_overdose_like
- anisocoria

Output columns:
- left_pupil
- right_pupil
- diff
- contraction_speed
- dilation_speed
- reaction_time
- label
"""

from __future__ import annotations

import argparse
import random
from pathlib import Path
from typing import Dict, List

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = PROJECT_ROOT / "data"
DATASET_CSV = DATA_DIR / "dataset.csv"

CLASS_LABELS: Dict[str, int] = {
	"normal": 0,
	"anisocoria": 1,
	"stroke_like": 2,
	"drug_overdose_like": 3,
}


def _clamp(value: float, lower: float, upper: float) -> float:
	return max(lower, min(upper, value))


def _sample_normal() -> Dict[str, float]:
	left = random.uniform(4.6, 6.2)
	right = _clamp(left + random.uniform(-0.35, 0.35), 4.5, 6.4)
	return {
		"left_pupil": left,
		"right_pupil": right,
		"contraction_speed": random.uniform(0.18, 0.55),
		"dilation_speed": random.uniform(0.18, 0.62),
		"reaction_time": random.uniform(0.18, 0.45),
	}


def _sample_anisocoria() -> Dict[str, float]:
	base = random.uniform(4.4, 6.2)
	shift = random.uniform(0.8, 2.2)
	if random.random() < 0.5:
		left = _clamp(base + shift, 4.2, 8.8)
		right = base
	else:
		left = base
		right = _clamp(base + shift, 4.2, 8.8)
	return {
		"left_pupil": left,
		"right_pupil": right,
		"contraction_speed": random.uniform(0.08, 0.40),
		"dilation_speed": random.uniform(0.10, 0.45),
		"reaction_time": random.uniform(0.28, 0.95),
	}


def _sample_stroke_like() -> Dict[str, float]:
	left = random.uniform(5.0, 7.1)
	right = _clamp(left + random.uniform(-0.7, 0.7), 4.7, 7.4)
	return {
		"left_pupil": left,
		"right_pupil": right,
		"contraction_speed": random.uniform(0.01, 0.16),
		"dilation_speed": random.uniform(0.01, 0.18),
		"reaction_time": random.uniform(0.55, 1.70),
	}


def _sample_drug_overdose_like() -> Dict[str, float]:
	left = random.uniform(6.6, 8.8)
	right = _clamp(left + random.uniform(-0.55, 0.55), 6.2, 9.2)
	return {
		"left_pupil": left,
		"right_pupil": right,
		"contraction_speed": random.uniform(0.02, 0.20),
		"dilation_speed": random.uniform(0.05, 0.24),
		"reaction_time": random.uniform(0.45, 1.25),
	}


CLASS_SAMPLERS = {
	"normal": _sample_normal,
	"anisocoria": _sample_anisocoria,
	"stroke_like": _sample_stroke_like,
	"drug_overdose_like": _sample_drug_overdose_like,
}


def generate_synthetic_dataset(total_samples: int = 600, seed: int = 42) -> pd.DataFrame:
	"""Generate synthetic pupil dataset with balanced class representation."""
	if total_samples < 500:
		total_samples = 500

	random.seed(seed)
	class_names = list(CLASS_SAMPLERS.keys())
	base_count = total_samples // len(class_names)
	remainder = total_samples % len(class_names)

	rows: List[Dict[str, float]] = []
	for idx, class_name in enumerate(class_names):
		sample_count = base_count + (1 if idx < remainder else 0)
		sampler = CLASS_SAMPLERS[class_name]

		for _ in range(sample_count):
			row = sampler()
			row["diff"] = abs(row["left_pupil"] - row["right_pupil"])
			row["label"] = CLASS_LABELS[class_name]
			rows.append(row)

	df = pd.DataFrame(
		rows,
		columns=[
			"left_pupil",
			"right_pupil",
			"diff",
			"contraction_speed",
			"dilation_speed",
			"reaction_time",
			"label",
		],
	)
	return df


def write_dataset_csv(df: pd.DataFrame, output_csv: Path = DATASET_CSV) -> None:
	output_csv.parent.mkdir(parents=True, exist_ok=True)
	df.to_csv(output_csv, index=False)


def main() -> None:
	parser = argparse.ArgumentParser(description="Generate synthetic pupil dataset.csv")
	parser.add_argument(
		"--samples",
		type=int,
		default=600,
		help="Total synthetic samples to generate (minimum enforced: 500)",
	)
	parser.add_argument(
		"--output-csv",
		default=str(DATASET_CSV),
		help="Path to output dataset.csv",
	)
	parser.add_argument(
		"--seed",
		type=int,
		default=42,
		help="Random seed for reproducibility",
	)
	args = parser.parse_args()

	output_csv = Path(args.output_csv)

	df = generate_synthetic_dataset(total_samples=args.samples, seed=args.seed)
	write_dataset_csv(df, output_csv=output_csv)
	counts = df["label"].value_counts().sort_index().to_dict()
	print(f"Saved {len(df)} rows to {output_csv}")
	print(f"Label counts: {counts}")


if __name__ == "__main__":
	main()
