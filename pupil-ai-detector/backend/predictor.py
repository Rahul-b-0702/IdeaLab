"""Prediction utility for trained pupil-abnormality model."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Dict, Iterable, List, Sequence

import joblib
import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MODEL_PATH = PROJECT_ROOT / "models" / "model.pkl"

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


def load_model(model_path: Path = DEFAULT_MODEL_PATH) -> Any:
	"""Load and return the trained model pipeline from disk."""
	if not model_path.exists():
		raise FileNotFoundError(f"Model not found at {model_path}. Run train_model.py first.")
	return joblib.load(model_path)


def fallback_predict_condition(feature_vector: Iterable[float]) -> Dict[str, Any]:
	"""Heuristic fallback when trained model is unavailable.

	This keeps the API usable before a real model is trained.
	"""
	features = _normalize_feature_vector(list(feature_vector))
	left_pupil, right_pupil, diff, contraction_speed, dilation_speed, _ = features

	if diff > 1.2:
		class_id = 1
	elif contraction_speed < 0.05 and dilation_speed < 0.05:
		class_id = 2
	elif left_pupil > 8.0 or right_pupil > 8.0:
		class_id = 3
	else:
		class_id = 0

	return {
		"class_id": class_id,
		"predicted_label": CLASS_NAMES.get(class_id, f"Unknown({class_id})"),
		"probability": None,
		"source": "heuristic_fallback",
	}


def _normalize_feature_vector(feature_vector: Sequence[float]) -> List[float]:
	if len(feature_vector) != len(FEATURE_COLUMNS):
		raise ValueError(
			f"Expected {len(FEATURE_COLUMNS)} features, got {len(feature_vector)}. "
			f"Required order: {FEATURE_COLUMNS}"
		)
	return [float(v) for v in feature_vector]


def predict_condition(
	feature_vector: Iterable[float],
	model_path: Path = DEFAULT_MODEL_PATH,
	allow_fallback: bool = True,
) -> Dict[str, Any]:
	"""Predict disease class from a feature vector.

	Returns:
		{
			"class_id": int,
			"predicted_label": str,
			"probability": float,
		}
	"""
	features = _normalize_feature_vector(list(feature_vector))

	try:
		model = load_model(model_path=model_path)
	except Exception:
		if allow_fallback:
			return fallback_predict_condition(features)
		raise

	sample = pd.DataFrame([features], columns=FEATURE_COLUMNS)
	class_id = int(model.predict(sample)[0])

	probability = None
	if hasattr(model, "predict_proba"):
		probabilities = model.predict_proba(sample)[0]
		classes = getattr(model, "classes_", list(range(len(probabilities))))
		class_to_prob = {int(cls): float(prob) for cls, prob in zip(classes, probabilities)}
		probability = class_to_prob.get(class_id, float(max(probabilities)))

	return {
		"class_id": class_id,
		"predicted_label": CLASS_NAMES.get(class_id, f"Unknown({class_id})"),
		"probability": probability,
		"source": "trained_model",
	}


if __name__ == "__main__":
	# Example dummy vector in required feature order.
	example = [5.8, 5.7, 0.1, 0.4, 0.5, 0.2]
	print(predict_condition(example))
