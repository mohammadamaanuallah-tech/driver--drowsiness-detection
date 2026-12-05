"""
detector.py — Webcam capture, MediaPipe Face Landmarker, EAR, and MAR detection.

This module handles:
1. Opening the laptop webcam safely (with clear error messages if missing).
2. Running MediaPipe FaceLandmarker in VIDEO mode to find facial landmarks.
3. Computing Eye Aspect Ratio (EAR) for drowsiness and Mouth Aspect Ratio (MAR)
   for yawning, plus checking frame brightness for low-light conditions.
4. Drawing only the eye and mouth contours (never the full 468-point mesh) to
   keep real-time FPS high.
"""

from __future__ import annotations

from dataclasses import dataclass
import os
import sys
import time
from typing import Optional, Sequence, Tuple
import urllib.request

import cv2
import mediapipe as mp
import numpy as np

import config


@dataclass
class DetectionResult:
    """Measurements extracted from a single camera frame."""

    face_found: bool
    landmarks_px: Optional[np.ndarray] = None
    landmarks_norm: Optional[np.ndarray] = None
    left_ear: float = 0.0
    right_ear: float = 0.0
    ear: float = 0.0
    mar: float = 0.0
    brightness: float = 0.0
    low_light: bool = False
    face_bbox: Optional[Tuple[int, int, int, int]] = None


def _euclidean_dist(p1: np.ndarray, p2: np.ndarray) -> float:
    """Return Euclidean distance between two 2D points."""
    return float(np.linalg.norm(p1 - p2))


def compute_ear(landmarks_px: np.ndarray, indices: Sequence[int]) -> float:
    """Compute Eye Aspect Ratio (EAR) from 6 eye landmark indices."""
    p0, p1, p2, p3, p4, p5 = [landmarks_px[idx] for idx in indices]
    vertical_1 = _euclidean_dist(p1, p5)
    vertical_2 = _euclidean_dist(p2, p4)
    horizontal = _euclidean_dist(p0, p3)
    if horizontal <= 1e-6:
        return 0.0
    return (vertical_1 + vertical_2) / (2.0 * horizontal)


def compute_mar(landmarks_px: np.ndarray) -> float:
    """Compute Mouth Aspect Ratio (MAR) from inner lip landmarks."""
    left_corner = landmarks_px[config.MOUTH_MAR_HORIZONTAL[0]]
    right_corner = landmarks_px[config.MOUTH_MAR_HORIZONTAL[1]]
    horizontal = _euclidean_dist(left_corner, right_corner)
    if horizontal <= 1e-6:
        return 0.0

    vertical_sum = 0.0
    for top_idx, bottom_idx in config.MOUTH_MAR_VERTICAL_PAIRS:
        vertical_sum += _euclidean_dist(landmarks_px[top_idx], landmarks_px[bottom_idx])

    return vertical_sum / (len(config.MOUTH_MAR_VERTICAL_PAIRS) * horizontal)


def ensure_model_exists(model_path: str = config.FACE_LANDMARKER_MODEL_PATH) -> str:
    """Download the MediaPipe face_landmarker.task model if not already present."""
    if os.path.exists(model_path) and os.path.getsize(model_path) > 0:
        return model_path

    os.makedirs(os.path.dirname(model_path), exist_ok=True)
    print(f"[INFO] Downloading MediaPipe FaceLandmarker model to {model_path}...")
    try:
        urllib.request.urlretrieve(config.FACE_LANDMARKER_MODEL_URL, model_path)
    except Exception as exc:
        raise RuntimeError(
            f"Could not download FaceLandmarker model from "
            f"{config.FACE_LANDMARKER_MODEL_URL}: {exc}"
        ) from exc
    return model_path


def open_webcam(
    camera_index: int = config.CAMERA_INDEX,
    width: int = config.FRAME_WIDTH,
    height: int = config.FRAME_HEIGHT,
    fps: int = config.TARGET_FPS,
) -> cv2.VideoCapture:
    """Open the webcam and validate that frames can be read."""
    # DirectShow backend opens built-in Windows webcams much faster than MSMF.
    if sys.platform.startswith("win"):
        cap = cv2.VideoCapture(camera_index, cv2.CAP_DSHOW)
        if not cap.isOpened():
            cap.release()
            cap = cv2.VideoCapture(camera_index)
    else:
        cap = cv2.VideoCapture(camera_index)

    if not cap.isOpened():
        cap.release()
        raise RuntimeError(
            f"Unable to open camera at index {camera_index}. "
            "Check that your webcam is connected and not used by another app."
        )

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)

    ret, _ = cap.read()
    if not ret:
        cap.release()
        raise RuntimeError(
            f"Camera index {camera_index} opened, but failed to capture a video frame."
        )
    return cap


class FaceFeatureDetector:
    """Detects face landmarks, EAR, MAR, and ambient brightness per frame."""

    def __init__(
        self,
        model_path: str = config.FACE_LANDMARKER_MODEL_PATH,
        running_mode: mp.tasks.vision.RunningMode = mp.tasks.vision.RunningMode.VIDEO,
    ) -> None:
        resolved_model = ensure_model_exists(model_path)
        options = mp.tasks.vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=resolved_model),
            running_mode=running_mode,
            num_faces=1,
            min_face_detection_confidence=config.MIN_FACE_DETECTION_CONFIDENCE,
            min_face_presence_confidence=config.MIN_FACE_PRESENCE_CONFIDENCE,
            min_tracking_confidence=config.MIN_TRACKING_CONFIDENCE,
        )
        self._running_mode = running_mode
        self._landmarker = mp.tasks.vision.FaceLandmarker.create_from_options(options)
        self._start_time = time.perf_counter()
        self._last_timestamp_ms = 0

    def process_frame(self, frame_bgr: np.ndarray) -> DetectionResult:
        """Analyze one BGR frame and return EAR, MAR, brightness, and landmarks."""
        if frame_bgr is None or frame_bgr.size == 0:
            return DetectionResult(face_found=False)

        gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
        brightness = float(np.mean(gray))
        low_light = brightness < config.LOW_LIGHT_BRIGHTNESS_THRESHOLD

        rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)

        if self._running_mode == mp.tasks.vision.RunningMode.VIDEO:
            elapsed_ms = int((time.perf_counter() - self._start_time) * 1000)
            timestamp_ms = max(self._last_timestamp_ms + 1, elapsed_ms)
            self._last_timestamp_ms = timestamp_ms
            result = self._landmarker.detect_for_video(mp_image, timestamp_ms)
        else:
            result = self._landmarker.detect(mp_image)

        if not result.face_landmarks:
            return DetectionResult(
                face_found=False,
                brightness=brightness,
                low_light=low_light,
            )

        h, w = frame_bgr.shape[:2]
        raw_landmarks = result.face_landmarks[0]
        landmarks_norm = np.array(
            [[lm.x, lm.y, lm.z] for lm in raw_landmarks], dtype=np.float32
        )
        landmarks_px = np.column_stack(
            [landmarks_norm[:, 0] * w, landmarks_norm[:, 1] * h]
        ).astype(np.float32)

        left_ear = compute_ear(landmarks_px, config.LEFT_EYE_EAR_INDICES)
        right_ear = compute_ear(landmarks_px, config.RIGHT_EYE_EAR_INDICES)
        avg_ear = (left_ear + right_ear) * 0.5
        mar = compute_mar(landmarks_px)

        x_min = int(max(0, np.min(landmarks_px[:, 0])))
        y_min = int(max(0, np.min(landmarks_px[:, 1])))
        x_max = int(min(w - 1, np.max(landmarks_px[:, 0])))
        y_max = int(min(h - 1, np.max(landmarks_px[:, 1])))

        return DetectionResult(
            face_found=True,
            landmarks_px=landmarks_px,
            landmarks_norm=landmarks_norm,
            left_ear=left_ear,
            right_ear=right_ear,
            ear=avg_ear,
            mar=mar,
            brightness=brightness,
            low_light=low_light,
            face_bbox=(x_min, y_min, x_max, y_max),
        )

    def close(self) -> None:
        """Release MediaPipe FaceLandmarker resources."""
        if self._landmarker is not None:
            self._landmarker.close()
            self._landmarker = None

    def __enter__(self) -> "FaceFeatureDetector":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()


def draw_face_contours(
    frame_bgr: np.ndarray,
    detection: DetectionResult,
    eyes_closed: bool = False,
    yawning: bool = False,
) -> None:
    """Draw only eye and mouth contours (no 468-point mesh) to preserve FPS."""
    if not detection.face_found or detection.landmarks_px is None:
        return

    pts = detection.landmarks_px.astype(np.int32)
    eye_color = config.COLOR_RED if eyes_closed else config.COLOR_SAFE_GREEN
    mouth_color = config.COLOR_AMBER if yawning else config.COLOR_CYAN

    for eye_loop in (config.LEFT_EYE_CONTOUR, config.RIGHT_EYE_CONTOUR):
        poly = pts[eye_loop].reshape((-1, 1, 2))
        cv2.polylines(frame_bgr, [poly], isClosed=True, color=eye_color, thickness=1, lineType=cv2.LINE_AA)

    mouth_poly = pts[config.MOUTH_OUTER_CONTOUR].reshape((-1, 1, 2))
    cv2.polylines(frame_bgr, [mouth_poly], isClosed=True, color=mouth_color, thickness=1, lineType=cv2.LINE_AA)


def _run_synthetic_selftest() -> None:
    """Headless sanity check for math and detector without needing a camera."""
    with FaceFeatureDetector() as detector:
        blank = np.zeros((480, 640, 3), dtype=np.uint8)
        res = detector.process_frame(blank)
        assert not res.face_found
        assert res.low_light

    # Verify EAR/MAR formulas on known synthetic coordinates
    dummy_lm = np.zeros((478, 2), dtype=np.float32)
    # Left eye: width 20, height 6 -> EAR = (6+6)/(2*20) = 0.30
    dummy_lm[33] = [0.0, 10.0]
    dummy_lm[133] = [20.0, 10.0]
    dummy_lm[160] = [6.0, 7.0]
    dummy_lm[144] = [6.0, 13.0]
    dummy_lm[158] = [14.0, 7.0]
    dummy_lm[153] = [14.0, 13.0]
    ear = compute_ear(dummy_lm, config.LEFT_EYE_EAR_INDICES)
    assert abs(ear - 0.30) < 1e-5, f"Unexpected EAR: {ear}"

    # Mouth: width 40, height 30 -> MAR = (30+30+30)/(3*40) = 0.75
    dummy_lm[78] = [100.0, 200.0]
    dummy_lm[308] = [140.0, 200.0]
    for top_idx, bot_idx in config.MOUTH_MAR_VERTICAL_PAIRS:
        dummy_lm[top_idx] = [120.0, 185.0]
        dummy_lm[bot_idx] = [120.0, 215.0]
    mar = compute_mar(dummy_lm)
    assert abs(mar - 0.75) < 1e-5, f"Unexpected MAR: {mar}"
    print("Step 2 synthetic self-test passed! (EAR=0.30, MAR=0.75)")


def _run_live_webcam_test() -> None:
    """Quick standalone webcam test for Step 2."""
    cap = open_webcam()
    prev_time = time.perf_counter()

    with FaceFeatureDetector() as detector:
        print("Step 2 live test running. Press 'Q' in the video window to quit.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[WARN] Failed to grab frame.")
                    break

                if config.FLIP_HORIZONTAL:
                    frame = cv2.flip(frame, 1)

                res = detector.process_frame(frame)
                eyes_closed = res.face_found and (res.ear < config.DEFAULT_EAR_THRESHOLD)
                yawning = res.face_found and (res.mar > config.MAR_THRESHOLD)
                draw_face_contours(frame, res, eyes_closed=eyes_closed, yawning=yawning)

                now = time.perf_counter()
                fps = 1.0 / max(1e-6, now - prev_time)
                prev_time = now

                if res.face_found:
                    info = f"EAR: {res.ear:.2f} | MAR: {res.mar:.2f} | Bright: {res.brightness:.0f} | FPS: {fps:.1f}"
                    color = config.COLOR_SAFE_GREEN
                else:
                    info = f"Face not found | Bright: {res.brightness:.0f} | FPS: {fps:.1f}"
                    color = config.COLOR_RED

                cv2.putText(frame, info, (20, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.75, color, 2, cv2.LINE_AA)
                if res.low_light:
                    cv2.putText(frame, "LOW LIGHT", (20, 75), cv2.FONT_HERSHEY_SIMPLEX, 0.75, config.COLOR_AMBER, 2, cv2.LINE_AA)

                cv2.imshow("Step 2 Test - Eye & Mouth Detector (Press Q)", frame)
                if (cv2.waitKey(1) & 0xFF) == config.KEY_QUIT:
                    break
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _run_synthetic_selftest()
    else:
        _run_live_webcam_test()
