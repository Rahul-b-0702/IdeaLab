"""FastAPI server for pupil-analysis predictions."""

from __future__ import annotations

import base64
import time
from collections import Counter
from collections import deque
from typing import Deque, Dict, List, Optional, Tuple

import cv2
import numpy as np
import requests
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field

from predictor import predict_condition
from eye_detection import detect_eyes
from feature_extractor import extract_features
from pupil_detection import detect_pupil


class AnalyzeRequest(BaseModel):
	session_id: Optional[str] = Field(
		default="default",
		description="Client session key used to isolate short-term pupil history",
	)
	ip_webcam_url: Optional[str] = Field(
		default=None,
		description="Optional Android IP Webcam stream URL, e.g. http://PHONE_IP:8080/video",
	)
	feature_vector: Optional[List[float]] = Field(
		default=None,
		min_length=6,
		max_length=6,
		description=(
			"Feature order: left_pupil, right_pupil, diff, contraction_speed, "
			"dilation_speed, reaction_time"
		),
	)
	frame_base64: Optional[str] = Field(
		default=None,
		description="Optional captured frame from frontend camera as base64 data URL",
	)


class AnalyzeResponse(BaseModel):
	predicted_disease: str
	confidence_score: Optional[float]
	class_id: int
	features: List[float]
	source: str


app = FastAPI(title="Pupil AI Detector API", version="1.0.0")

CLASS_NAMES = {
	0: "Normal",
	1: "Anisocoria",
	2: "Stroke indicator",
	3: "Drug overdose indicator",
}

SESSION_HISTORY: Dict[str, Dict[str, object]] = {
	"default": {
		"left": deque(maxlen=24),
		"right": deque(maxlen=24),
		"time": deque(maxlen=24),
		"predictions": deque(maxlen=5),
		"last_seen": time.time(),
	}
}
SESSION_TTL_SECONDS = 300.0
MAX_TRACKED_SESSIONS = 128
MIN_PUPIL_DIAMETER = 1.0
MAX_PUPIL_DIAMETER = 14.0
MAX_ALLOWED_DIFF = 3.0

app.add_middleware(
	CORSMiddleware,
	allow_origins=["*"],
	allow_credentials=True,
	allow_methods=["*"],
	allow_headers=["*"],
)


@app.get("/health")
def health() -> dict:
	return {"status": "ok"}


def _decode_base64_frame(frame_base64: str) -> np.ndarray:
	encoded = frame_base64
	if "," in frame_base64:
		encoded = frame_base64.split(",", 1)[1]

	data = base64.b64decode(encoded)
	np_arr = np.frombuffer(data, dtype=np.uint8)
	frame = cv2.imdecode(np_arr, cv2.IMREAD_COLOR)
	if frame is None:
		raise ValueError("Unable to decode image frame")
	return frame


def _normalize_ip_webcam_snapshot_url(stream_url: str) -> str:
	url = stream_url.strip()
	if url.endswith("/video"):
		return f"{url[:-6]}/shot.jpg"
	if url.endswith("/video/"):
		return f"{url[:-7]}/shot.jpg"
	return url


def _read_frame_from_ip_webcam(stream_url: str) -> np.ndarray:
	snapshot_url = _normalize_ip_webcam_snapshot_url(stream_url)
	try:
		response = requests.get(snapshot_url, timeout=(2, 4))
		response.raise_for_status()
		img_bytes = np.frombuffer(response.content, dtype=np.uint8)
		frame = cv2.imdecode(img_bytes, cv2.IMREAD_COLOR)
		if frame is not None:
			return frame
	except requests.RequestException:
		pass

	# Fallback for MJPEG endpoint (typically /video): read first JPEG frame from stream.
	try:
		with requests.get(stream_url, stream=True, timeout=(2, 6)) as stream_resp:
			stream_resp.raise_for_status()
			buffer = bytearray()
			for chunk in stream_resp.iter_content(chunk_size=4096):
				if not chunk:
					continue
				buffer.extend(chunk)
				start = buffer.find(b"\xff\xd8")
				end = buffer.find(b"\xff\xd9", start + 2 if start >= 0 else 0)
				if start >= 0 and end > start:
					jpeg = bytes(buffer[start : end + 2])
					arr = np.frombuffer(jpeg, dtype=np.uint8)
					frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
					if frame is not None:
						return frame
					buffer = bytearray()
				if len(buffer) > 2_000_000:
					# Prevent unbounded growth on malformed streams.
					buffer = bytearray()
	except requests.RequestException as exc:
		raise ValueError(
			f"Unable to fetch frame from IP Webcam URL. Tried snapshot ({snapshot_url}) and stream ({stream_url})."
		) from exc

	raise ValueError(
		f"IP Webcam responded but no decodable frame was found. Checked snapshot ({snapshot_url}) and stream ({stream_url})."
	)


def _get_session_state(session_id: str) -> Dict[str, object]:
	now = time.time()
	if len(SESSION_HISTORY) >= MAX_TRACKED_SESSIONS:
		expired = [
			key
			for key, state in SESSION_HISTORY.items()
			if key != "default" and (now - float(state.get("last_seen", 0.0))) > SESSION_TTL_SECONDS
		]
		for key in expired:
			SESSION_HISTORY.pop(key, None)

	state = SESSION_HISTORY.get(session_id)
	if state is None:
		state = {
			"left": deque(maxlen=24),
			"right": deque(maxlen=24),
			"time": deque(maxlen=24),
			"predictions": deque(maxlen=5),
			"last_seen": now,
		}
		SESSION_HISTORY[session_id] = state

	state["last_seen"] = now
	return state


def _is_reliable_measurement(left_diameter: float, right_diameter: float, feature_vector: List[float]) -> bool:
	if left_diameter < MIN_PUPIL_DIAMETER or right_diameter < MIN_PUPIL_DIAMETER:
		return False
	if left_diameter > MAX_PUPIL_DIAMETER or right_diameter > MAX_PUPIL_DIAMETER:
		return False
	if abs(left_diameter - right_diameter) > MAX_ALLOWED_DIFF:
		return False
	if float(feature_vector[5]) < 0:
		return False
	return True


def _smooth_prediction(session_state: Dict[str, object], result: Dict[str, object]) -> Dict[str, object]:
	predictions = session_state.get("predictions")
	if not isinstance(predictions, deque):
		return result

	class_id = int(result["class_id"])
	predictions.append(class_id)
	counts = Counter(predictions)
	majority_class, majority_count = counts.most_common(1)[0]

	if majority_count >= 3 and majority_class != class_id:
		result = dict(result)
		result["class_id"] = int(majority_class)
		result["predicted_label"] = CLASS_NAMES.get(int(majority_class), f"Unknown({majority_class})")
		result["source"] = f"{result.get('source', 'trained_model')}+smoothed"

	return result


def _extract_feature_vector_from_frame_for_session(
	frame: np.ndarray, session_id: str
) -> Tuple[List[float], float, float]:
	left_eye, right_eye = detect_eyes(frame)
	if left_eye is None or right_eye is None:
		h, w = frame.shape[:2]
		left_eye = frame[h // 3 : 2 * h // 3, : w // 2]
		right_eye = frame[h // 3 : 2 * h // 3, w // 2 :]

	left_info = detect_pupil(left_eye)
	right_info = detect_pupil(right_eye)

	left_radius = float(left_info.get("radius", 0) or 0)
	right_radius = float(right_info.get("radius", 0) or 0)
	state = _get_session_state(session_id=session_id)
	left_history = state["left"]
	right_history = state["right"]
	time_history = state["time"]

	now = time.time()
	left_history.append(left_radius)
	right_history.append(right_radius)
	time_history.append(now)

	times = list(time_history)
	t0 = times[0] if times else now
	relative_times = [t - t0 for t in times]

	feature_vector = extract_features(
		left_radii=list(left_history),
		right_radii=list(right_history),
		timestamps=relative_times,
		stimulus_time=0.0,
	)
	return feature_vector, left_radius * 2.0, right_radius * 2.0


@app.post("/analyze", response_model=AnalyzeResponse)
def analyze(payload: AnalyzeRequest) -> AnalyzeResponse:
	try:
		left_diameter = 0.0
		right_diameter = 0.0
		session_id = payload.session_id or "default"
		session_state = _get_session_state(session_id=session_id)

		if payload.ip_webcam_url:
			frame = _read_frame_from_ip_webcam(stream_url=payload.ip_webcam_url)
			feature_vector, left_diameter, right_diameter = _extract_feature_vector_from_frame_for_session(
				frame, session_id=session_id
			)
			if not _is_reliable_measurement(left_diameter, right_diameter, feature_vector):
				return AnalyzeResponse(
					predicted_disease="Insufficient eye detection",
					confidence_score=None,
					class_id=-1,
					features=[
						left_diameter,
						right_diameter,
						float(feature_vector[2]),
						float(feature_vector[3]),
						float(feature_vector[4]),
						float(feature_vector[5]),
					],
					source="quality_guard",
				)
		elif payload.frame_base64:
			frame = _decode_base64_frame(payload.frame_base64)
			feature_vector, left_diameter, right_diameter = _extract_feature_vector_from_frame_for_session(
				frame, session_id=session_id
			)
			if not _is_reliable_measurement(left_diameter, right_diameter, feature_vector):
				return AnalyzeResponse(
					predicted_disease="Insufficient eye detection",
					confidence_score=None,
					class_id=-1,
					features=[
						left_diameter,
						right_diameter,
						float(feature_vector[2]),
						float(feature_vector[3]),
						float(feature_vector[4]),
						float(feature_vector[5]),
					],
					source="quality_guard",
				)
		elif payload.feature_vector is not None:
			feature_vector = payload.feature_vector
			left_diameter = float(feature_vector[0])
			right_diameter = float(feature_vector[1])
		else:
			raise ValueError("Provide either frame_base64 or feature_vector")

		result = predict_condition(feature_vector)
		if payload.frame_base64 or payload.ip_webcam_url:
			result = _smooth_prediction(session_state=session_state, result=result)
	except FileNotFoundError as exc:
		raise HTTPException(status_code=500, detail=str(exc)) from exc
	except ValueError as exc:
		raise HTTPException(status_code=400, detail=str(exc)) from exc
	except Exception as exc:  # pragma: no cover
		raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}") from exc

	return AnalyzeResponse(
		predicted_disease=result["predicted_label"],
		confidence_score=result.get("probability"),
		class_id=result["class_id"],
		features=[
			left_diameter,
			right_diameter,
			float(feature_vector[2]),
			float(feature_vector[3]),
			float(feature_vector[4]),
			float(feature_vector[5]),
		],
		source=result.get("source", "trained_model"),
	)


if __name__ == "__main__":
	import uvicorn

	uvicorn.run("api_server:app", host="0.0.0.0", port=8000, reload=True)
