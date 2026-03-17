"""Train RandomForest model for pupil abnormality classification."""

from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.metrics import accuracy_score, classification_report
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DATASET_PATH = PROJECT_ROOT / "data" / "dataset.csv"
MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

FEATURE_COLUMNS = [
	"left_pupil",
	"right_pupil",
	"diff",
	"contraction_speed",
	"dilation_speed",
	"reaction_time",
]

CLASS_NAMES = {
	0: "Normal",
	1: "Anisocoria",
	2: "Stroke indicator",
	3: "Drug overdose indicator",
	4: "Concussion",
	5: "Horner syndrome",
	6: "Third nerve palsy",
	7: "Optic nerve abnormality",
}


def train_model(dataset_path: Path = DATASET_PATH, model_path: Path = MODEL_PATH) -> Pipeline:
	"""Train model and persist it to disk."""
	df = pd.read_csv(dataset_path)
	required_cols = FEATURE_COLUMNS + ["label"]

	missing = [c for c in required_cols if c not in df.columns]
	if missing:
		raise ValueError(f"Missing required columns: {missing}")

	if df.empty:
		raise ValueError("Dataset is empty. Run dataset_collector.py first.")

	x = df[FEATURE_COLUMNS]
	y = df["label"]

	stratify = y if y.nunique() > 1 else None
	x_train, x_test, y_train, y_test = train_test_split(
		x,
		y,
		test_size=0.2,
		random_state=42,
		stratify=stratify,
	)

	model = Pipeline(
		steps=[
			("imputer", SimpleImputer(strategy="median")),
			(
				"rf",
				RandomForestClassifier(
					n_estimators=250,
					random_state=42,
					class_weight="balanced_subsample",
				),
			),
		]
	)

	model.fit(x_train, y_train)
	predictions = model.predict(x_test)
	acc = accuracy_score(y_test, predictions)

	labels_sorted = sorted(df["label"].dropna().unique().tolist())
	target_names = [CLASS_NAMES.get(int(lbl), str(lbl)) for lbl in labels_sorted]
	report = classification_report(
		y_test,
		predictions,
		labels=labels_sorted,
		target_names=target_names,
		zero_division=0,
	)

	model_path.parent.mkdir(parents=True, exist_ok=True)
	joblib.dump(model, model_path)

	print(f"Model saved to: {model_path}")
	print(f"Accuracy: {acc:.4f}")
	print("Classification report:")
	print(report)

	return model


if __name__ == "__main__":
	train_model()
