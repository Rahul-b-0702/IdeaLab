from typing import Generator
import cv2
import time


def _capture_stream(source: int | str, window_name: str) -> Generator:
    """Yield frames from a video source until 'q' is pressed."""

    cap = cv2.VideoCapture(source)

    if not cap.isOpened():
        raise RuntimeError(f"Unable to open video source: {source}")

    try:
        while True:
            ok, frame = cap.read()

            if not ok:
                print("Frame not received. Retrying...")
                time.sleep(0.5)
                continue

            cv2.imshow(window_name, frame)
            yield frame

            # Press 'q' to exit
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        cap.release()
        cv2.destroyAllWindows()


def start_webcam() -> Generator:
    """Capture frames from the default laptop webcam."""
    return _capture_stream(0, "Laptop Webcam Feed")


def start_ip_webcam(url: str) -> Generator:
    """Capture frames from Android IP Webcam stream."""
    print(f"Connecting to IP Webcam: {url}")
    return _capture_stream(url, "IP Webcam Feed")


if __name__ == "__main__":
    USE_IP_CAM = True

    if USE_IP_CAM:
        stream = start_ip_webcam("http://172.100.2.15:8080/video")
    else:
        stream = start_webcam()

    for _ in stream:
        pass