"""
head_pose.py — 3D Head Pose Estimation (solvePnP) and Posture Monitoring.

This module estimates where the driver's head is pointing in 3D space:
- Pitch: looking/nodding down (negative) or up (positive)
- Yaw:   turning head left or right away from the road
- Roll:  tilting head sideways toward either shoulder

It also tracks a 5-second neutral baseline during calibration and applies
hold/recovery timers so brief glances never trigger false alarms.
"""

from __future__ import annotations

from dataclasses import dataclass
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from detector import FaceFeatureDetector, draw_face_contours, open_webcam


# Generic 3D face coordinates (millimeters, image-aligned: +X right, +Y down, +Z into head)
# Matching config.HEAD_POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]
MODEL_POINTS_3D = np.array(
    [
        [0.0, 0.0, 0.0],        # 1:   Nose tip
        [0.0, 63.0, 12.0],      # 152: Chin
        [-43.0, -32.0, 26.0],   # 33:  Left eye outer corner
        [43.0, -32.0, 26.0],    # 263: Right eye outer corner
        [-28.0, 28.0, 24.0],    # 61:  Left mouth corner
        [28.0, 28.0, 24.0],     # 291: Right mouth corner
    ],
    dtype=np.float64,
)


@dataclass
class HeadPoseResult:
    """Head pose angles (both raw and relative to calibrated baseline) and posture status."""

    valid: bool = False
    raw_pitch: float = 0.0
    raw_yaw: float = 0.0
    raw_roll: float = 0.0
    pitch: float = 0.0        # Relative to calibrated neutral pose (deg)
    yaw: float = 0.0
    roll: float = 0.0
    rvec: Optional[np.ndarray] = None
    tvec: Optional[np.ndarray] = None
    camera_matrix: Optional[np.ndarray] = None
    nose_tip_px: Optional[Tuple[int, int]] = None
    posture_state: str = "NORMAL"      # NORMAL | LOOK AHEAD | IMPROPER POSTURE
    posture_reason: str = "NORMAL"     # HEAD DOWN | HEAD UP | LOOKING AWAY | HEAD TILTED | NORMAL
    nodding_down: bool = False
    bad_pose_elapsed: float = 0.0


class HeadPoseEstimator:
    """Estimates 3D head orientation from 2D facial landmarks using cv2.solvePnP."""

    def __init__(self) -> None:
        self.baseline_pitch = 0.0
        self.baseline_yaw = 0.0
        self.baseline_roll = 0.0
        self._last_rvec: Optional[np.ndarray] = None
        self._last_tvec: Optional[np.ndarray] = None

    def set_baseline(self, pitch: float, yaw: float, roll: float) -> None:
        """Store the driver's neutral driving head pose from calibration."""
        self.baseline_pitch = float(pitch)
        self.baseline_yaw = float(yaw)
        self.baseline_roll = float(roll)

    def reset_baseline(self) -> None:
        """Clear calibrated baseline and solver state."""
        self.baseline_pitch = 0.0
        self.baseline_yaw = 0.0
        self.baseline_roll = 0.0
        self._last_rvec = None
        self._last_tvec = None

    def estimate(self, landmarks_px: Optional[np.ndarray], frame_shape: Tuple[int, ...]) -> HeadPoseResult:
        """Compute raw and baseline-relative Pitch, Yaw, and Roll in degrees."""
        if landmarks_px is None:
            self._last_rvec = None
            self._last_tvec = None
            return HeadPoseResult(valid=False)

        h, w = frame_shape[:2]
        image_points = np.array(
            [landmarks_px[idx] for idx in config.HEAD_POSE_LANDMARK_IDS],
            dtype=np.float64,
        )

        focal_length = float(w)
        camera_matrix = np.array(
            [
                [focal_length, 0.0, w * 0.5],
                [0.0, focal_length, h * 0.5],
                [0.0, 0.0, 1.0],
            ],
            dtype=np.float64,
        )
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)

        use_guess = self._last_rvec is not None and self._last_tvec is not None
        if use_guess:
            success, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS_3D,
                image_points,
                camera_matrix,
                dist_coeffs,
                rvec=self._last_rvec.copy(),
                tvec=self._last_tvec.copy(),
                useExtrinsicGuess=True,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )
        else:
            success, rvec, tvec = cv2.solvePnP(
                MODEL_POINTS_3D,
                image_points,
                camera_matrix,
                dist_coeffs,
                flags=cv2.SOLVEPNP_ITERATIVE,
            )

        if not success:
            return HeadPoseResult(valid=False)

        self._last_rvec = rvec
        self._last_tvec = tvec

        rot_mat, _ = cv2.Rodrigues(rvec)
        angles, *_ = cv2.RQDecomp3x3(rot_mat)
        raw_pitch = float(angles[0])
        raw_yaw = float(angles[1])
        raw_roll = float(angles[2])

        rel_pitch = raw_pitch - self.baseline_pitch
        rel_yaw = raw_yaw - self.baseline_yaw
        rel_roll = raw_roll - self.baseline_roll

        nose_pt = (int(image_points[0][0]), int(image_points[0][1]))
        return HeadPoseResult(
            valid=True,
            raw_pitch=raw_pitch,
            raw_yaw=raw_yaw,
            raw_roll=raw_roll,
            pitch=rel_pitch,
            yaw=rel_yaw,
            roll=rel_roll,
            rvec=rvec,
            tvec=tvec,
            camera_matrix=camera_matrix,
            nose_tip_px=nose_pt,
        )


class PostureMonitor:
    """Tracks head-pose durations with pre-warning, hold, and recovery timers."""

    def __init__(self) -> None:
        self.state = "NORMAL"
        self.reason = "NORMAL"
        self.bad_pose_timer = 0.0
        self.good_pose_timer = 0.0

    def reset(self) -> None:
        """Reset timers and return posture to NORMAL."""
        self.state = "NORMAL"
        self.reason = "NORMAL"
        self.bad_pose_timer = 0.0
        self.good_pose_timer = 0.0

    @staticmethod
    def _classify_deviation(pitch: float, yaw: float, roll: float) -> Tuple[bool, str]:
        """Return (is_abnormal, human_readable_reason) from calibrated angles."""
        if pitch < -config.PITCH_THRESHOLD_DEG:
            return True, "HEAD DOWN"
        if pitch > config.PITCH_THRESHOLD_DEG:
            return True, "HEAD UP"
        if abs(yaw) > config.YAW_THRESHOLD_DEG:
            return True, "LOOKING AWAY"
        if abs(roll) > config.ROLL_THRESHOLD_DEG:
            return True, "HEAD TILTED"
        return False, "NORMAL"

    def update(self, pose: HeadPoseResult, dt: float) -> HeadPoseResult:
        """Update posture timers using frame delta time (seconds) and annotate pose."""
        if not pose.valid:
            return pose

        is_abnormal, reason = self._classify_deviation(pose.pitch, pose.yaw, pose.roll)
        pose.nodding_down = pose.pitch <= -config.PITCH_NOD_DOWN_DEG

        if is_abnormal:
            self.good_pose_timer = 0.0
            self.bad_pose_timer += dt
            self.reason = reason

            if self.bad_pose_timer >= config.POSTURE_HOLD_SEC:
                self.state = "IMPROPER POSTURE"
            elif (
                self.bad_pose_timer >= config.POSTURE_PRE_WARNING_SEC
                and self.state != "IMPROPER POSTURE"
            ):
                self.state = "LOOK AHEAD"
        else:
            if self.state != "NORMAL":
                self.good_pose_timer += dt
                if self.good_pose_timer >= config.POSTURE_RECOVERY_SEC:
                    self.reset()
            else:
                self.bad_pose_timer = 0.0
                self.reason = "NORMAL"

        pose.posture_state = self.state
        pose.posture_reason = self.reason
        pose.bad_pose_elapsed = self.bad_pose_timer
        return pose


def draw_head_pose_axes(frame_bgr: np.ndarray, pose: HeadPoseResult, axis_len: float = 70.0) -> None:
    """Draw 3D head-pose direction lines extending from the nose tip."""
    if not pose.valid or pose.rvec is None or pose.tvec is None or pose.camera_matrix is None:
        return

    dist_coeffs = np.zeros((4, 1), dtype=np.float64)
    axis_points_3d = np.array(
        [
            [0.0, 0.0, 0.0],          # Nose origin
            [axis_len, 0.0, 0.0],     # X axis (right)
            [0.0, axis_len, 0.0],     # Y axis (down)
            [0.0, 0.0, -axis_len],    # Z axis (forward out of face toward road/camera)
        ],
        dtype=np.float64,
    )
    projected, _ = cv2.projectPoints(
        axis_points_3d, pose.rvec, pose.tvec, pose.camera_matrix, dist_coeffs
    )
    pts = projected.reshape(-1, 2).astype(np.int32)
    origin = tuple(pts[0])

    # X = subtle red, Y = green, Z (forward gaze vector) = bright lime
    cv2.line(frame_bgr, origin, tuple(pts[1]), config.COLOR_RED, 2, cv2.LINE_AA)
    cv2.line(frame_bgr, origin, tuple(pts[2]), config.COLOR_SAFE_GREEN, 2, cv2.LINE_AA)
    cv2.line(frame_bgr, origin, tuple(pts[3]), config.COLOR_LIME, 3, cv2.LINE_AA)
    cv2.circle(frame_bgr, origin, 4, config.COLOR_WHITE, -1, cv2.LINE_AA)


def _run_synthetic_selftest() -> None:
    """Verify solvePnP signs and PostureMonitor hold/recovery timing without a webcam."""
    estimator = HeadPoseEstimator()
    monitor = PostureMonitor()

    K = np.array([[1280.0, 0.0, 640.0], [0.0, 1280.0, 360.0], [0.0, 0.0, 1.0]])
    dist = np.zeros((4, 1))
    tvec = np.array([[0.0], [0.0], [500.0]])

    def make_landmarks(rx: float, ry: float, rz: float) -> np.ndarray:
        pts, _ = cv2.projectPoints(MODEL_POINTS_3D, np.array([[rx], [ry], [rz]]), tvec, K, dist)
        lm = np.zeros((478, 2), dtype=np.float32)
        for idx, pt in zip(config.HEAD_POSE_LANDMARK_IDS, pts.reshape(-1, 2)):
            lm[idx] = pt
        return lm

    # Neutral frame
    neutral = estimator.estimate(make_landmarks(0.0, 0.0, 0.0), (720, 1280, 3))
    assert neutral.valid and abs(neutral.pitch) < 1.0 and abs(neutral.yaw) < 1.0

    # Head nodding down (-0.5 rad = -28.6 deg) -> pre-warn at 1.0s, improper at 2.0s
    down_lm = make_landmarks(-0.5, 0.0, 0.0)
    pose_1 = monitor.update(estimator.estimate(down_lm, (720, 1280, 3)), dt=1.1)
    assert pose_1.posture_state == "LOOK AHEAD", pose_1
    assert pose_1.nodding_down

    pose_2 = monitor.update(estimator.estimate(down_lm, (720, 1280, 3)), dt=1.0)
    assert pose_2.posture_state == "IMPROPER POSTURE" and pose_2.posture_reason == "HEAD DOWN"

    # Brief 0.3s good pose should NOT flicker back to NORMAL yet
    good_lm = make_landmarks(0.0, 0.0, 0.0)
    pose_3 = monitor.update(estimator.estimate(good_lm, (720, 1280, 3)), dt=0.3)
    assert pose_3.posture_state == "IMPROPER POSTURE"

    # Full 0.75s good pose recovers to NORMAL
    pose_4 = monitor.update(estimator.estimate(good_lm, (720, 1280, 3)), dt=0.5)
    assert pose_4.posture_state == "NORMAL"
    print("Step 3 synthetic self-test passed! (Pitch down sign, 1s pre-warn, 2s hold, 0.75s recovery)")


def _run_live_webcam_test() -> None:
    """Standalone live test: 5s calibration then head-pose + posture monitoring."""
    cap = open_webcam()
    estimator = HeadPoseEstimator()
    monitor = PostureMonitor()

    calibrating = True
    calib_start = time.perf_counter()
    calib_samples = []
    prev_time = time.perf_counter()

    with FaceFeatureDetector() as detector:
        print("Step 3 live test: sit normally for 5s calibration. Press C to recalibrate, Q to quit.")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if config.FLIP_HORIZONTAL:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = min(0.25, max(1e-4, now - prev_time))
                prev_time = now

                det = detector.process_frame(frame)
                draw_face_contours(frame, det)

                if det.face_found:
                    pose = estimator.estimate(det.landmarks_px, frame.shape)
                    if calibrating:
                        elapsed = now - calib_start
                        if pose.valid:
                            calib_samples.append((pose.raw_pitch, pose.raw_yaw, pose.raw_roll))
                        rem = max(0.0, config.CALIBRATION_DURATION_SEC - elapsed)
                        cv2.putText(
                            frame,
                            f"CALIBRATING NEUTRAL POSE... {rem:.1f}s (Look straight ahead)",
                            (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.75,
                            config.COLOR_LIME,
                            2,
                            cv2.LINE_AA,
                        )
                        if elapsed >= config.CALIBRATION_DURATION_SEC:
                            if calib_samples:
                                arr = np.median(np.array(calib_samples), axis=0)
                                estimator.set_baseline(arr[0], arr[1], arr[2])
                            calibrating = False
                            monitor.reset()
                    else:
                        pose = monitor.update(pose, dt)
                        draw_head_pose_axes(frame, pose)
                        color = (
                            config.COLOR_RED
                            if pose.posture_state == "IMPROPER POSTURE"
                            else config.COLOR_AMBER
                            if pose.posture_state == "LOOK AHEAD"
                            else config.COLOR_SAFE_GREEN
                        )
                        cv2.putText(
                            frame,
                            f"Posture: {pose.posture_state} ({pose.posture_reason})",
                            (20, 45),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.8,
                            color,
                            2,
                            cv2.LINE_AA,
                        )
                        cv2.putText(
                            frame,
                            f"Pitch: {pose.pitch:+.1f} deg | Yaw: {pose.yaw:+.1f} deg | Roll: {pose.roll:+.1f} deg",
                            (20, 80),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            0.7,
                            config.COLOR_WHITE,
                            2,
                            cv2.LINE_AA,
                        )
                else:
                    cv2.putText(
                        frame,
                        "Face not found",
                        (20, 45),
                        cv2.FONT_HERSHEY_SIMPLEX,
                        0.8,
                        config.COLOR_RED,
                        2,
                        cv2.LINE_AA,
                    )

                cv2.imshow("Step 3 Test - Head Pose & Posture (C=Recalibrate, Q=Quit)", frame)
                key = cv2.waitKey(1) & 0xFF
                if key == config.KEY_QUIT:
                    break
                if key == config.KEY_RECALIBRATE:
                    calibrating = True
                    calib_start = time.perf_counter()
                    calib_samples.clear()
                    estimator.reset_baseline()
                    monitor.reset()
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _run_synthetic_selftest()
    else:
        _run_live_webcam_test()
