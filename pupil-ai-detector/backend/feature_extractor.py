"""Feature extraction for pupil response analysis."""

from __future__ import annotations

from typing import Iterable, List, Optional

import numpy as np


def _to_array(values: Iterable[float]) -> np.ndarray:
	arr = np.asarray(list(values), dtype=float)
	return arr[~np.isnan(arr)] if arr.size else arr


def _compute_speeds(signal: np.ndarray, times: np.ndarray) -> tuple[float, float]:
	"""Return contraction (negative) and dilation (positive) peak speeds."""
	if signal.size < 2:
		return 0.0, 0.0

	dt = np.diff(times)
	dt[dt == 0] = 1e-6
	slopes = np.diff(signal) / dt

	contraction_speed = float(abs(np.min(slopes))) if np.any(slopes < 0) else 0.0
	dilation_speed = float(np.max(slopes)) if np.any(slopes > 0) else 0.0
	return contraction_speed, dilation_speed


def _estimate_reaction_time(
	signal: np.ndarray,
	times: np.ndarray,
	stimulus_time: float,
	threshold_ratio: float = 0.05,
) -> float:
	"""Estimate time to first meaningful pupil response after stimulus."""
	if signal.size < 2:
		return -1.0

	baseline_mask = times <= stimulus_time
	baseline = float(np.mean(signal[baseline_mask])) if np.any(baseline_mask) else float(signal[0])
	threshold = abs(baseline) * threshold_ratio

	post_mask = times >= stimulus_time
	post_times = times[post_mask]
	post_signal = signal[post_mask]

	for t, value in zip(post_times, post_signal):
		if abs(value - baseline) >= threshold:
			return float(t - stimulus_time)
	return -1.0


def extract_features(
	left_radii: Iterable[float],
	right_radii: Iterable[float],
	timestamps: Optional[Iterable[float]] = None,
	stimulus_time: float = 0.0,
) -> List[float]:
	"""Build a feature vector from left/right pupil radius measurements.

	Output vector format:
		[
			left_pupil_diameter,
			right_pupil_diameter,
			difference_between_pupils,
			contraction_speed,
			dilation_speed,
			reaction_time,
		]
	"""
	left = _to_array(left_radii)
	right = _to_array(right_radii)

	if left.size == 0 or right.size == 0:
		return [0.0, 0.0, 0.0, 0.0, 0.0, -1.0]

	n = int(min(left.size, right.size))
	left = left[:n]
	right = right[:n]

	if timestamps is None:
		times = np.arange(n, dtype=float)
	else:
		times = _to_array(timestamps)
		if times.size < n:
			pad_start = float(times[-1] + 1.0) if times.size else 0.0
			padding = np.arange(pad_start, pad_start + (n - times.size), dtype=float)
			times = np.concatenate([times, padding])
		times = times[:n]

	left_diameter = left * 2.0
	right_diameter = right * 2.0
	mean_diameter = (left_diameter + right_diameter) / 2.0

	left_pupil = float(np.mean(left_diameter))
	right_pupil = float(np.mean(right_diameter))
	diff = float(abs(left_pupil - right_pupil))

	contraction_speed, dilation_speed = _compute_speeds(mean_diameter, times)
	reaction_time = _estimate_reaction_time(mean_diameter, times, stimulus_time)

	return [
		left_pupil,
		right_pupil,
		diff,
		contraction_speed,
		dilation_speed,
		reaction_time,
	]


__all__ = ["extract_features"]
