"""
main.py — Main entry point for the Real-Time Driver Drowsiness Detection System.

Ties together:
- detector.py   (webcam, MediaPipe FaceLandmarker, EAR, MAR, brightness)
- head_pose.py  (solvePnP 3D Pitch/Yaw/Roll, posture timers)
- alerts.py     (non-blocking English/Tamil pyttsx3 voice alerts)
- dashboard.py  (dark automotive cockpit HUD + DMS tracking overlay)

Run with:
    python main.py
"""

from __future__ import annotations

from collections import deque
import csv
from datetime import datetime
import os
import sys
import time
from typing import Deque, List, Optional, Tuple

import cv2
import numpy as np

import config
from alerts import VoiceAlertManager
from dashboard import CockpitDashboard, DashboardState
from detector import DetectionResult, FaceFeatureDetector, open_webcam
from head_pose import HeadPoseEstimator, HeadPoseResult, PostureMonitor


class EventLogger:
    """Writes driver alert transitions to logs/driver_events.csv."""

    HEADER = ["timestamp", "status", "reason", "ear", "mar", "pitch", "yaw", "roll", "voice_lang"]

    def __init__(self, log_path: str = config.EVENT_LOG_PATH) -> None:
        self.log_path = log_path
        os.makedirs(os.path.dirname(log_path), exist_ok=True)
        if not os.path.exists(log_path) or os.path.getsize(log_path) == 0:
            with open(log_path, "w", newline="", encoding="utf-8") as f:
                csv.writer(f).writerow(self.HEADER)
        self._last_logged_status: Optional[str] = None

    def log_if_changed(
        self,
        status: str,
        reason: str,
        ear: float,
        mar: float,
        pitch: float,
        yaw: float,
        roll: float,
        voice_lang: str,
    ) -> None:
        """Append a CSV row only when the driver status transitions."""
        if status == self._last_logged_status:
            return
        self._last_logged_status = status

        ts = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
        with open(self.log_path, "a", newline="", encoding="utf-8") as f:
            csv.writer(f).writerow(
                [ts, status, reason, f"{ear:.3f}", f"{mar:.3f}", f"{pitch:.1f}", f"{yaw:.1f}", f"{roll:.1f}", voice_lang]
            )


class DriverStateMachine:
    """Combines 5s calibration, EAR, MAR, yawn history, and head pose into final status."""

    YAWN_DISPLAY_HOLD_SEC = 2.0
    FATIGUE_RECOVERY_SEC = 6.0

    def __init__(self, pose_estimator: HeadPoseEstimator) -> None:
        self.pose_estimator = pose_estimator
        self.posture_monitor = PostureMonitor()

        self.calibrating = True
        self.calib_elapsed = 0.0
        self.calib_ear_samples: List[float] = []
        self.calib_pose_samples: List[Tuple[float, float, float]] = []

        self.ear_baseline = 0.28
        self.ear_threshold = config.DEFAULT_EAR_THRESHOLD

        self.eye_closed_timer = 0.0
        self.mar_open_timer = 0.0
        self.yawn_eyes_closed_timer = 0.0
        self.yawn_display_timer = 0.0
        self.yawn_registered_this_episode = False
        self.yawn_timestamps: Deque[float] = deque()
        self.yawn_fatigue_drowsy = False
        self.fatigue_recovery_timer = 0.0
        self.face_missing_timer = 0.0

    def start_calibration(self) -> None:
        """Restart the 5-second baseline calibration."""
        self.calibrating = True
        self.calib_elapsed = 0.0
        self.calib_ear_samples.clear()
        self.calib_pose_samples.clear()
        self.pose_estimator.reset_baseline()
        self._reset_active_timers()
        self.yawn_timestamps.clear()
        self.yawn_fatigue_drowsy = False

    def _reset_active_timers(self) -> None:
        self.eye_closed_timer = 0.0
        self.mar_open_timer = 0.0
        self.yawn_eyes_closed_timer = 0.0
        self.yawn_display_timer = 0.0
        self.yawn_registered_this_episode = False
        self.fatigue_recovery_timer = 0.0
        self.posture_monitor.reset()

    def _finalize_calibration(self) -> None:
        if len(self.calib_ear_samples) >= 5:
            self.ear_baseline = float(np.median(self.calib_ear_samples))
            raw_thresh = self.ear_baseline * config.EAR_CALIBRATION_FACTOR
            self.ear_threshold = float(
                max(config.MIN_CALIBRATED_EAR, min(config.MAX_CALIBRATED_EAR, raw_thresh))
            )
        else:
            self.ear_baseline = 0.28
            self.ear_threshold = config.DEFAULT_EAR_THRESHOLD

        if len(self.calib_pose_samples) >= 5:
            med_pose = np.median(np.array(self.calib_pose_samples), axis=0)
            self.pose_estimator.set_baseline(med_pose[0], med_pose[1], med_pose[2])

        self.calibrating = False
        self._reset_active_timers()

    def step(
        self,
        det: DetectionResult,
        pose: HeadPoseResult,
        dt: float,
        now_monotonic: float,
    ) -> Tuple[str, Optional[str], HeadPoseResult]:
        """Update timers for one frame and return (driver_status, alert_key, updated_pose)."""
        if not det.face_found:
            self.face_missing_timer += dt
            if self.face_missing_timer >= config.FACE_MISSING_RESET_SEC:
                self._reset_active_timers()
            return "NORMAL", None, pose

        self.face_missing_timer = 0.0

        # Phase 1: 5-second calibration
        if self.calibrating:
            self.calib_elapsed += dt
            self.calib_ear_samples.append(det.ear)
            if pose.valid:
                self.calib_pose_samples.append((pose.raw_pitch, pose.raw_yaw, pose.raw_roll))
            if self.calib_elapsed >= config.CALIBRATION_DURATION_SEC:
                self._finalize_calibration()
            return "NORMAL", None, pose

        # Phase 2: Active driver monitoring
        pose = self.posture_monitor.update(pose, dt)

        # 1) Eye closure timer
        eyes_closed_now = det.ear < self.ear_threshold
        if eyes_closed_now:
            self.eye_closed_timer += dt
        else:
            self.eye_closed_timer = 0.0

        eye_drowsy = self.eye_closed_timer >= config.EAR_CONSEC_SECONDS

        # 2) Yawn detection + rolling 10-minute history
        while self.yawn_timestamps and (now_monotonic - self.yawn_timestamps[0]) > config.YAWN_WINDOW_SECONDS:
            self.yawn_timestamps.popleft()

        mouth_open = det.mar > config.MAR_THRESHOLD
        if mouth_open:
            self.mar_open_timer += dt
            if self.mar_open_timer >= config.MAR_HOLD_SECONDS:
                self.yawn_display_timer = self.YAWN_DISPLAY_HOLD_SEC
                if not self.yawn_registered_this_episode:
                    self.yawn_registered_this_episode = True
                    self.yawn_timestamps.append(now_monotonic)
                    if len(self.yawn_timestamps) >= config.YAWN_COUNT_FOR_DROWSY:
                        self.yawn_fatigue_drowsy = True
                        self.fatigue_recovery_timer = 0.0
        else:
            # Hysteresis before resetting yawn episode so brief lip jitter doesn't split one yawn
            if det.mar < (config.MAR_THRESHOLD * 0.85):
                self.mar_open_timer = 0.0
                self.yawn_registered_this_episode = False

        if self.yawn_display_timer > 0.0 and not mouth_open:
            self.yawn_display_timer = max(0.0, self.yawn_display_timer - dt)

        yawn_active = (self.mar_open_timer >= config.MAR_HOLD_SECONDS) or (self.yawn_display_timer > 0.0)

        # 3) Yawn + closed eyes (>= 1.5s) OR yawn + head nodding down -> immediate DROWSY
        if mouth_open and det.ear < config.YAWN_EYES_CLOSED_EAR:
            self.yawn_eyes_closed_timer += dt
        else:
            self.yawn_eyes_closed_timer = 0.0

        yawn_eyes_drowsy = self.yawn_eyes_closed_timer >= config.YAWN_EYES_CLOSED_HOLD_SEC
        yawn_nod_drowsy = yawn_active and pose.valid and pose.nodding_down

        # Auto-recovery for 3-yawns fatigue state once driver stays alert and upright
        if self.yawn_fatigue_drowsy:
            if (not eyes_closed_now) and (not mouth_open) and (pose.posture_state == "NORMAL"):
                self.fatigue_recovery_timer += dt
                if self.fatigue_recovery_timer >= self.FATIGUE_RECOVERY_SEC:
                    self.yawn_fatigue_drowsy = False
                    self.yawn_timestamps.clear()
                    self.fatigue_recovery_timer = 0.0
            else:
                self.fatigue_recovery_timer = 0.0

        is_drowsy = eye_drowsy or self.yawn_fatigue_drowsy or yawn_eyes_drowsy or yawn_nod_drowsy

        # Priority order (highest to lowest):
        # DROWSY > IMPROPER POSTURE > LOOK AHEAD (pre-warning) > YAWN DETECTED > NORMAL
        if is_drowsy:
            return "DROWSY", "DROWSY", pose
        if pose.posture_state == "IMPROPER POSTURE":
            return "IMPROPER POSTURE", "IMPROPER_POSTURE", pose
        if pose.posture_state == "LOOK AHEAD":
            return "LOOK AHEAD", None, pose
        if yawn_active:
            return "YAWN DETECTED", "YAWN", pose
        return "NORMAL", None, pose


def _save_screenshot(frame_bgr: np.ndarray) -> str:
    """Save a PNG snapshot inside logs/screenshots/ and return the filename."""
    os.makedirs(config.SCREENSHOTS_DIR, exist_ok=True)
    name = f"snapshot_{datetime.now().strftime('%Y%m%d_%H%M%S')}.png"
    path = os.path.join(config.SCREENSHOTS_DIR, name)
    cv2.imwrite(path, frame_bgr)
    return name


def _run_selftest() -> None:
    """Verify calibration, yawn/eye/posture drowsiness rules, priority, and recovery."""
    est = HeadPoseEstimator()
    sm = DriverStateMachine(est)

    open_det = DetectionResult(face_found=True, ear=0.30, mar=0.20, brightness=120.0)
    neutral_pose = HeadPoseResult(valid=True, raw_pitch=2.0, raw_yaw=-1.0, raw_roll=0.5, pitch=0.0, yaw=0.0, roll=0.0)

    # 1) 5-second calibration
    for _ in range(10):
        status, _, _ = sm.step(open_det, neutral_pose, dt=0.55, now_monotonic=1.0)
    assert not sm.calibrating
    assert abs(sm.ear_threshold - 0.234) < 0.01

    # 2) Eyes closed 2.5s -> DROWSY, then open eyes -> auto-recovers to NORMAL
    closed_det = DetectionResult(face_found=True, ear=0.14, mar=0.20, brightness=120.0)
    status, alert, _ = sm.step(closed_det, neutral_pose, dt=2.6, now_monotonic=10.0)
    assert status == "DROWSY" and alert == "DROWSY"
    status, _, _ = sm.step(open_det, neutral_pose, dt=0.1, now_monotonic=10.1)
    assert status == "NORMAL"

    # 3) Single yawn -> YAWN DETECTED (not DROWSY); 3 yawns in 10 min -> DROWSY
    yawn_det = DetectionResult(face_found=True, ear=0.30, mar=0.72, brightness=120.0)
    for idx in range(3):
        t = 20.0 + idx * 15.0
        status, alert, _ = sm.step(yawn_det, neutral_pose, dt=1.6, now_monotonic=t)
        if idx < 2:
            assert status == "YAWN DETECTED" and alert == "YAWN"
        else:
            assert status == "DROWSY" and alert == "DROWSY"
        # Close mouth between yawns
        sm.step(open_det, neutral_pose, dt=2.5, now_monotonic=t + 3.0)

    # Wait 6s upright with open eyes -> recovers to NORMAL
    status, _, _ = sm.step(open_det, neutral_pose, dt=6.2, now_monotonic=60.0)
    assert status == "NORMAL"

    # 4) Yawn + head nodding down -> immediate DROWSY
    nod_pose = HeadPoseResult(valid=True, raw_pitch=-24.0, raw_yaw=0.0, raw_roll=0.0, pitch=-26.0, yaw=0.0, roll=0.0)
    status, alert, _ = sm.step(yawn_det, nod_pose, dt=1.6, now_monotonic=70.0)
    assert status == "DROWSY" and alert == "DROWSY"

    # 5) Logger creates logs/driver_events.csv cleanly
    logger = EventLogger()
    logger.log_if_changed("DROWSY", "TEST", 0.14, 0.72, -26.0, 0.0, 0.0, "EN")
    assert os.path.exists(config.EVENT_LOG_PATH)

    print("Step 6 self-test passed! (Calibration, EAR/MAR/Posture rules, priority, recovery, CSV log)")


def main() -> int:
    """Run the live Driver Drowsiness Detection application."""
    os.makedirs(config.ASSETS_DIR, exist_ok=True)
    os.makedirs(config.LOGS_DIR, exist_ok=True)

    try:
        cap = open_webcam()
    except RuntimeError as exc:
        print(f"[ERROR] {exc}")
        return 1

    pose_estimator = HeadPoseEstimator()
    state_machine = DriverStateMachine(pose_estimator)
    dashboard = CockpitDashboard()
    logger = EventLogger()

    show_landmarks = True
    show_dashboard = True
    toast_text = ""
    toast_until = 0.0
    fps_smoothed = 0.0
    prev_time = time.perf_counter()

    print("[INFO] Driver Drowsiness Detection System started.")
    print("[INFO] Keys: L=Landmarks | C=Recalibrate | D=Dashboard | S=Screenshot | V=Voice(EN/TA) | Q=Quit")

    with FaceFeatureDetector() as detector, VoiceAlertManager() as alerts:
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    print("[WARN] Camera frame read failed. Exiting cleanly.")
                    break

                if config.FLIP_HORIZONTAL:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                dt = min(0.25, max(1e-4, now - prev_time))
                prev_time = now
                inst_fps = 1.0 / dt
                fps_smoothed = inst_fps if fps_smoothed == 0.0 else (0.85 * fps_smoothed + 0.15 * inst_fps)

                det = detector.process_frame(frame)
                pose = (
                    pose_estimator.estimate(det.landmarks_px, frame.shape)
                    if det.face_found
                    else HeadPoseResult(valid=False)
                )

                driver_status, alert_key, pose = state_machine.step(
                    det, pose, dt, time.monotonic()
                )

                if alert_key is not None:
                    alerts.trigger_alert(alert_key)

                reason = (
                    pose.posture_reason
                    if driver_status in ("IMPROPER POSTURE", "LOOK AHEAD")
                    else driver_status
                )
                if not state_machine.calibrating and det.face_found:
                    logger.log_if_changed(
                        driver_status,
                        reason,
                        det.ear,
                        det.mar,
                        pose.pitch,
                        pose.yaw,
                        pose.roll,
                        alerts.display_language,
                    )

                if now > toast_until:
                    toast_text = ""

                hud_state = DashboardState(
                    driver_status=driver_status,
                    camera_active=True,
                    eyes_closed=det.face_found and (det.ear < state_machine.ear_threshold),
                    yawning=det.face_found and (det.mar > config.MAR_THRESHOLD),
                    ear=det.ear,
                    ear_threshold=state_machine.ear_threshold,
                    ear_baseline=state_machine.ear_baseline,
                    mar=det.mar,
                    yawn_count=len(state_machine.yawn_timestamps),
                    pitch=pose.pitch,
                    yaw=pose.yaw,
                    roll=pose.roll,
                    posture_state=pose.posture_state,
                    posture_reason=pose.posture_reason,
                    fps=fps_smoothed,
                    face_found=det.face_found,
                    low_light=det.low_light,
                    brightness=det.brightness,
                    calibrating=state_machine.calibrating,
                    calibration_progress=min(1.0, state_machine.calib_elapsed / config.CALIBRATION_DURATION_SEC),
                    calibration_remaining=max(0.0, config.CALIBRATION_DURATION_SEC - state_machine.calib_elapsed),
                    voice_lang=alerts.display_language,
                    show_landmarks=show_landmarks,
                    show_dashboard=show_dashboard,
                    toast_message=toast_text,
                )

                canvas = dashboard.render(frame, det, pose, hud_state)
                cv2.imshow("Driver Drowsiness Detection System", canvas)

                key = cv2.waitKey(1) & 0xFF
                if key == config.KEY_QUIT:
                    break
                elif key == config.KEY_TOGGLE_LANDMARKS:
                    show_landmarks = not show_landmarks
                elif key == config.KEY_TOGGLE_DASHBOARD:
                    show_dashboard = not show_dashboard
                elif key == config.KEY_RECALIBRATE:
                    state_machine.start_calibration()
                    toast_text = "Recalibrating (5s)..."
                    toast_until = now + 2.0
                elif key == config.KEY_TOGGLE_VOICE_LANG:
                    alerts.toggle_language()
                    toast_text = f"Voice: {alerts.display_language}"
                    toast_until = now + 2.5
                elif key == config.KEY_SCREENSHOT:
                    saved_name = _save_screenshot(canvas)
                    toast_text = f"Saved {saved_name}"
                    toast_until = now + 2.5
        finally:
            cap.release()
            cv2.destroyAllWindows()

    print("[INFO] Session ended cleanly.")
    return 0


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _run_selftest()
    else:
        sys.exit(main())
