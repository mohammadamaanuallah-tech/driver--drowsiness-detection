"""
dashboard.py — Automotive Cockpit HUD + DMS Tracking Overlay.

Combines the dark automotive card + arc-gauge style with the live DMS
face-tracking reticle (Pitch/Yaw bars, curved Roll arcs, and telemetry overlay).
"""

from __future__ import annotations

from dataclasses import dataclass
import math
import sys
import time
from typing import Optional, Tuple

import cv2
import numpy as np

import config
from detector import DetectionResult, FaceFeatureDetector, draw_face_contours, open_webcam
from head_pose import HeadPoseEstimator, HeadPoseResult, draw_head_pose_axes


@dataclass
class DashboardState:
    """All live values rendered by the cockpit dashboard."""

    driver_status: str = "NORMAL"         # NORMAL | YAWN DETECTED | LOOK AHEAD | IMPROPER POSTURE | DROWSY
    camera_active: bool = True
    eyes_closed: bool = False
    yawning: bool = False
    ear: float = 0.0
    ear_threshold: float = config.DEFAULT_EAR_THRESHOLD
    ear_baseline: float = 0.28
    mar: float = 0.0
    yawn_count: int = 0
    pitch: float = 0.0
    yaw: float = 0.0
    roll: float = 0.0
    posture_state: str = "NORMAL"         # NORMAL | LOOK AHEAD | IMPROPER POSTURE
    posture_reason: str = "NORMAL"
    fps: float = 0.0
    face_found: bool = False
    low_light: bool = False
    brightness: float = 0.0
    calibrating: bool = False
    calibration_progress: float = 1.0     # 0.0 -> 1.0
    calibration_remaining: float = 0.0
    voice_lang: str = "EN"
    show_landmarks: bool = True
    show_dashboard: bool = True
    toast_message: str = ""               # Temporary confirmation (e.g., screenshot saved)


def _draw_rounded_rect(
    img: np.ndarray,
    pt1: Tuple[int, int],
    pt2: Tuple[int, int],
    color: Tuple[int, int, int],
    radius: int = 12,
    thickness: int = -1,
) -> None:
    """Draw a clean rounded rectangle (filled if thickness == -1)."""
    x1, y1 = pt1
    x2, y2 = pt2
    r = max(1, min(radius, (x2 - x1) // 2, (y2 - y1) // 2))

    if thickness < 0:
        cv2.rectangle(img, (x1 + r, y1), (x2 - r, y2), color, -1)
        cv2.rectangle(img, (x1, y1 + r), (x2, y2 - r), color, -1)
        for cx, cy in ((x1 + r, y1 + r), (x2 - r, y1 + r), (x1 + r, y2 - r), (x2 - r, y2 - r)):
            cv2.circle(img, (cx, cy), r, color, -1, cv2.LINE_AA)
    else:
        cv2.line(img, (x1 + r, y1), (x2 - r, y1), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1 + r, y2), (x2 - r, y2), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x1, y1 + r), (x1, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.line(img, (x2, y1 + r), (x2, y2 - r), color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y1 + r), (r, r), 180, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y1 + r), (r, r), 270, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x1 + r, y2 - r), (r, r), 90, 0, 90, color, thickness, cv2.LINE_AA)
        cv2.ellipse(img, (x2 - r, y2 - r), (r, r), 0, 0, 90, color, thickness, cv2.LINE_AA)


def _draw_card(
    img: np.ndarray,
    x: int,
    y: int,
    w: int,
    h: int,
    border_color: Tuple[int, int, int] = config.COLOR_CARD_BORDER,
) -> None:
    """Draw a dark cockpit card with subtle border."""
    _draw_rounded_rect(img, (x, y), (x + w, y + h), config.COLOR_CARD_BG, radius=12, thickness=-1)
    _draw_rounded_rect(img, (x, y), (x + w, y + h), border_color, radius=12, thickness=1)


def _draw_arc_gauge(
    img: np.ndarray,
    center: Tuple[int, int],
    radius: int,
    fraction: float,
    accent_color: Tuple[int, int, int],
    value_text: str,
    label_text: str,
    sub_text: str = "",
) -> None:
    """Draw a cockpit-style 240-degree circular arc gauge with tick marks."""
    cx, cy = center
    clamped = max(0.0, min(1.0, fraction))
    start_angle = 150
    total_sweep = 240

    # Background track arc
    cv2.ellipse(
        img,
        (cx, cy),
        (radius, radius),
        0,
        start_angle,
        start_angle + total_sweep,
        (55, 52, 48),
        6,
        cv2.LINE_AA,
    )

    # Tick marks along outer rim (inspired by speedometer gauge)
    for step in range(9):
        deg = start_angle + (total_sweep * step / 8.0)
        rad = math.radians(deg)
        p_in = (int(cx + (radius - 9) * math.cos(rad)), int(cy + (radius - 9) * math.sin(rad)))
        p_out = (int(cx + (radius - 3) * math.cos(rad)), int(cy + (radius - 3) * math.sin(rad)))
        cv2.line(img, p_in, p_out, config.COLOR_MUTED, 1, cv2.LINE_AA)

    # Active progress arc
    if clamped > 0.01:
        end_angle = start_angle + total_sweep * clamped
        cv2.ellipse(
            img,
            (cx, cy),
            (radius, radius),
            0,
            start_angle,
            end_angle,
            accent_color,
            6,
            cv2.LINE_AA,
        )

    # Center value
    (tw, th), _ = cv2.getTextSize(value_text, cv2.FONT_HERSHEY_SIMPLEX, 0.58, 2)
    cv2.putText(
        img,
        value_text,
        (cx - tw // 2, cy + th // 2 - 2),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.58,
        config.COLOR_WHITE,
        2,
        cv2.LINE_AA,
    )

    # Label below gauge
    (lw, _), _ = cv2.getTextSize(label_text, cv2.FONT_HERSHEY_SIMPLEX, 0.44, 1)
    cv2.putText(
        img,
        label_text,
        (cx - lw // 2, cy + radius - 6),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.44,
        config.COLOR_MUTED,
        1,
        cv2.LINE_AA,
    )
    if sub_text:
        (sw, _), _ = cv2.getTextSize(sub_text, cv2.FONT_HERSHEY_SIMPLEX, 0.40, 1)
        cv2.putText(
            img,
            sub_text,
            (cx - sw // 2, cy + radius + 12),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.40,
            accent_color,
            1,
            cv2.LINE_AA,
        )


def _status_visuals(state: DashboardState) -> Tuple[str, Tuple[int, int, int], str, str, str]:
    """Return (big_banner_text, accent_color, driver_label, posture_label, alert_label)."""
    if state.calibrating:
        return (
            f"CALIBRATING BASELINE... {state.calibration_remaining:.1f}s",
            config.COLOR_LIME,
            "CALIBRATING",
            "Calibrating",
            "Safe",
        )
    if not state.face_found:
        return (
            "FACE NOT FOUND",
            config.COLOR_RED,
            "NO FACE",
            "Unknown",
            "Warning",
        )

    if state.driver_status == "DROWSY":
        return ("DROWSINESS DETECTED", config.COLOR_RED, "DROWSY", "Abnormal" if state.posture_state != "NORMAL" else "Normal", "Warning")
    if state.driver_status == "IMPROPER POSTURE":
        return ("IMPROPER POSTURE DETECTED", config.COLOR_RED, "ALERT", "Abnormal", "Warning")
    if state.driver_status == "LOOK AHEAD":
        return ("LOOK AHEAD", config.COLOR_AMBER, "ALERT", "Abnormal", "Warning")
    if state.driver_status == "YAWN DETECTED":
        return ("YAWN DETECTED", config.COLOR_AMBER, "ALERT", "Normal", "Warning")

    return ("DRIVER ALERT", config.COLOR_SAFE_GREEN, "ALERT", "Normal", "Safe")


class CockpitDashboard:
    """Renders the reference-matched automotive cockpit HUD + DMS tracking overlay."""

    CANVAS_W = 1280
    CANVAS_H = 720
    TOP_BAR_H = 52
    SIDEBAR_W = 350

    def _draw_dms_reticle(
        self,
        video: np.ndarray,
        detection: DetectionResult,
        pose: HeadPoseResult,
        state: DashboardState,
    ) -> None:
        """Draw the DMS tracking grid, Pitch/Yaw sliders, and curved Roll arcs."""
        if not detection.face_found or detection.face_bbox is None:
            return

        h, w = video.shape[:2]
        x1, y1, x2, y2 = detection.face_bbox
        pad_x = int((x2 - x1) * 0.18)
        pad_y = int((y2 - y1) * 0.16)
        rx1 = max(12, x1 - pad_x)
        ry1 = max(12, y1 - pad_y)
        rx2 = min(w - 50, x2 + pad_x)
        ry2 = min(h - 36, y2 + pad_y)
        if rx2 - rx1 < 60 or ry2 - ry1 < 60:
            return

        # Faint reticle grid blended subtly over face bounding region
        overlay = video.copy()
        step_x = max(18, (rx2 - rx1) // 10)
        step_y = max(18, (ry2 - ry1) // 10)
        for gx in range(rx1, rx2 + 1, step_x):
            cv2.line(overlay, (gx, ry1), (gx, ry2), config.COLOR_GRID, 1)
        for gy in range(ry1, ry2 + 1, step_y):
            cv2.line(overlay, (rx1, gy), (rx2, gy), config.COLOR_GRID, 1)
        cv2.addWeighted(overlay, 0.22, video, 0.78, 0.0, dst=video)

        # Crisp corner brackets
        accent = (
            config.COLOR_RED
            if state.driver_status in ("DROWSY", "IMPROPER POSTURE")
            else config.COLOR_AMBER
            if state.driver_status in ("LOOK AHEAD", "YAWN DETECTED")
            else config.COLOR_WHITE
        )
        b = 16
        for (px, py), (dx, dy) in (
            ((rx1, ry1), (1, 1)),
            ((rx2, ry1), (-1, 1)),
            ((rx1, ry2), (1, -1)),
            ((rx2, ry2), (-1, -1)),
        ):
            cv2.line(video, (px, py), (px + dx * b, py), accent, 2, cv2.LINE_AA)
            cv2.line(video, (px, py), (px, py + dy * b), accent, 2, cv2.LINE_AA)

        # Curved top & bottom Roll arcs + tick indicator (from Ref 2)
        cx = (rx1 + rx2) // 2
        arc_rx = max(40, (rx2 - rx1) // 2 - 12)
        arc_ry = 20
        cv2.ellipse(video, (cx, ry1 + 22), (arc_rx, arc_ry), 0, 20, 160, config.COLOR_WHITE, 1, cv2.LINE_AA)
        cv2.ellipse(video, (cx, ry2 - 22), (arc_rx, arc_ry), 0, 20, 160, config.COLOR_WHITE, 1, cv2.LINE_AA)

        roll_offset = int(max(-1.0, min(1.0, state.roll / 35.0)) * (arc_rx * 0.65))
        cv2.line(video, (cx + roll_offset, ry1 + 36), (cx + roll_offset, ry1 + 48), config.COLOR_LIME, 2, cv2.LINE_AA)
        cv2.line(video, (cx + roll_offset, ry2 - 8), (cx + roll_offset, ry2 + 4), config.COLOR_LIME, 2, cv2.LINE_AA)

        # Vertical Pitch bar on the right side of the reticle
        bar_x = rx2 + 12
        cv2.line(video, (bar_x, ry1), (bar_x, ry2), config.COLOR_MUTED, 1, cv2.LINE_AA)
        pitch_frac = max(-1.0, min(1.0, -state.pitch / 40.0))
        pitch_cy = int((ry1 + ry2) * 0.5 + pitch_frac * ((ry2 - ry1) * 0.42))
        cv2.line(video, (bar_x, max(ry1, pitch_cy - 18)), (bar_x, min(ry2, pitch_cy + 18)), config.COLOR_LIME, 4, cv2.LINE_AA)
        cv2.putText(
            video,
            f"Pitch: {state.pitch:+.0f}",
            (bar_x - 10, max(18, ry1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            config.COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )

        # Horizontal Yaw bar along the bottom of the reticle
        bar_y = ry2 + 12
        cv2.line(video, (rx1, bar_y), (rx2, bar_y), config.COLOR_MUTED, 1, cv2.LINE_AA)
        yaw_frac = max(-1.0, min(1.0, state.yaw / 45.0))
        yaw_cx = int(cx + yaw_frac * ((rx2 - rx1) * 0.42))
        cv2.line(video, (max(rx1, yaw_cx - 22), bar_y), (min(rx2, yaw_cx + 22), bar_y), config.COLOR_LIME, 4, cv2.LINE_AA)
        cv2.putText(
            video,
            f"Yaw: {state.yaw:+.0f}",
            (rx1, min(h - 8, bar_y + 18)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            config.COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )
        cv2.putText(
            video,
            f"Roll: {state.roll:+.0f}",
            (rx2 - 68, ry2 - 26),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.46,
            config.COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )

        if pose.valid:
            draw_head_pose_axes(video, pose, axis_len=65.0)

    def _draw_top_status_bar(self, canvas: np.ndarray, state: DashboardState) -> None:
        """Draw the persistent top strip with all required status labels."""
        banner_text, accent, driver_lbl, posture_lbl, alert_lbl = _status_visuals(state)
        cam_lbl = "Active" if state.camera_active else "Offline"
        eye_lbl = "Closed" if state.eyes_closed else ("Open" if state.face_found else "--")

        cv2.rectangle(canvas, (0, 0), (canvas.shape[1], self.TOP_BAR_H), config.COLOR_CARD_BG, -1)
        cv2.line(canvas, (0, self.TOP_BAR_H - 1), (canvas.shape[1], self.TOP_BAR_H - 1), accent, 2)

        # Required status tokens
        tokens = [
            (f"Camera: {cam_lbl}", config.COLOR_LIME if state.camera_active else config.COLOR_RED),
            (f"Eye: {eye_lbl}", config.COLOR_RED if state.eyes_closed else config.COLOR_SAFE_GREEN),
            (f"Driver: {driver_lbl}", config.COLOR_RED if driver_lbl == "DROWSY" else config.COLOR_SAFE_GREEN),
            (f"Posture: {posture_lbl}", config.COLOR_RED if posture_lbl == "Abnormal" else config.COLOR_SAFE_GREEN),
            (f"Alert: {alert_lbl}", accent if alert_lbl == "Warning" else config.COLOR_SAFE_GREEN),
        ]

        x = 18
        for idx, (text, color) in enumerate(tokens):
            cv2.putText(canvas, text, (x, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, color, 2 if idx in (2, 4) else 1, cv2.LINE_AA)
            (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.54, 2)
            x += tw + 16
            if idx < len(tokens) - 1:
                cv2.putText(canvas, "|", (x - 10, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.54, config.COLOR_MUTED, 1, cv2.LINE_AA)

        # Right side: Voice language + FPS pill
        right_txt = f"Voice: {state.voice_lang}   FPS: {state.fps:.1f}"
        (rw, _), _ = cv2.getTextSize(right_txt, cv2.FONT_HERSHEY_SIMPLEX, 0.52, 1)
        cv2.putText(
            canvas,
            right_txt,
            (canvas.shape[1] - rw - 18, 32),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.52,
            config.COLOR_WHITE,
            1,
            cv2.LINE_AA,
        )

    def _draw_alert_banner_on_video(self, video: np.ndarray, state: DashboardState) -> None:
        """Draw the prominent status banner on the video feed (always visible)."""
        banner_text, accent, *_ = _status_visuals(state)
        vh, vw = video.shape[:2]

        # Semi-transparent banner pill at bottom-left of video
        bw = min(vw - 32, 540)
        bh = 56
        bx, by = 16, vh - bh - 16
        overlay = video.copy()
        _draw_rounded_rect(overlay, (bx, by), (bx + bw, by + bh), config.COLOR_BG_DARK, radius=10, thickness=-1)
        cv2.addWeighted(overlay, 0.78, video, 0.22, 0.0, dst=video)
        _draw_rounded_rect(video, (bx, by), (bx + bw, by + bh), accent, radius=10, thickness=2)

        cv2.putText(
            video,
            banner_text,
            (bx + 18, by + 37),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.82,
            accent,
            2,
            cv2.LINE_AA,
        )

        # Calibration progress bar if calibrating
        if state.calibrating:
            bar_w = int((bw - 36) * max(0.0, min(1.0, state.calibration_progress)))
            cv2.rectangle(video, (bx + 18, by + bh - 10), (bx + bw - 18, by + bh - 5), (50, 50, 50), -1)
            if bar_w > 0:
                cv2.rectangle(video, (bx + 18, by + bh - 10), (bx + 18 + bar_w, by + bh - 5), config.COLOR_LIME, -1)

        # Low light / toast badges at top-left of video
        badge_y = 18
        if state.low_light:
            _draw_rounded_rect(video, (16, badge_y), (196, badge_y + 30), (20, 35, 65), radius=8, thickness=-1)
            _draw_rounded_rect(video, (16, badge_y), (196, badge_y + 30), config.COLOR_AMBER, radius=8, thickness=1)
            cv2.putText(video, "LOW LIGHT", (32, badge_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.56, config.COLOR_AMBER, 2, cv2.LINE_AA)
            badge_y += 38

        if state.toast_message:
            _draw_rounded_rect(video, (16, badge_y), (360, badge_y + 30), config.COLOR_CARD_BG, radius=8, thickness=-1)
            _draw_rounded_rect(video, (16, badge_y), (360, badge_y + 30), config.COLOR_LIME, radius=8, thickness=1)
            cv2.putText(video, state.toast_message, (28, badge_y + 21), cv2.FONT_HERSHEY_SIMPLEX, 0.50, config.COLOR_LIME, 1, cv2.LINE_AA)

        # Critical red screen-edge pulse when DROWSY or IMPROPER POSTURE
        if state.driver_status in ("DROWSY", "IMPROPER POSTURE"):
            cv2.rectangle(video, (2, 2), (vw - 3, vh - 3), config.COLOR_RED, 4)

    def _draw_sidebar(self, canvas: np.ndarray, state: DashboardState) -> None:
        """Draw the right-hand automotive telemetry cards and circular arc gauges."""
        sx = self.CANVAS_W - self.SIDEBAR_W + 8
        sw = self.SIDEBAR_W - 20
        y = self.TOP_BAR_H + 12

        banner_text, accent, *_ = _status_visuals(state)

        # Card 1: Driver Safety Status Card
        _draw_card(canvas, sx, y, sw, 98, border_color=accent)
        cv2.putText(canvas, "DRIVER MONITOR", (sx + 16, y + 26), cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_MUTED, 1, cv2.LINE_AA)
        cv2.putText(canvas, banner_text[:24], (sx + 16, y + 58), cv2.FONT_HERSHEY_SIMPLEX, 0.66, accent, 2, cv2.LINE_AA)
        sub = f"Reason: {state.posture_reason}" if state.posture_state != "NORMAL" else (
            "Eyes closed alert!" if state.driver_status == "DROWSY" else f"Yawns (10m): {state.yawn_count}/{config.YAWN_COUNT_FOR_DROWSY}"
        )
        cv2.putText(canvas, sub, (sx + 16, y + 83), cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_WHITE, 1, cv2.LINE_AA)
        y += 110

        # Card 2: Circular Arc Gauges (Eye Openness / EAR + Mouth MAR)
        _draw_card(canvas, sx, y, sw, 185)
        cv2.putText(canvas, "BIOMETRIC GAUGES", (sx + 16, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_MUTED, 1, cv2.LINE_AA)

        # Eye openness % scaled between threshold and baseline
        denom = max(0.05, state.ear_baseline - state.ear_threshold * 0.75)
        eye_open_pct = max(0.0, min(1.0, (state.ear - state.ear_threshold * 0.75) / denom)) if state.face_found else 0.0
        eye_color = config.COLOR_RED if state.eyes_closed else config.COLOR_LIME
        _draw_arc_gauge(
            canvas,
            center=(sx + sw // 4 + 4, y + 98),
            radius=48,
            fraction=eye_open_pct,
            accent_color=eye_color,
            value_text=f"{int(eye_open_pct * 100)}%" if state.face_found else "--",
            label_text="EYE OPEN",
            sub_text=f"EAR {state.ear:.2f} (T:{state.ear_threshold:.2f})",
        )

        mar_frac = min(1.0, state.mar / 1.0) if state.face_found else 0.0
        mar_color = config.COLOR_AMBER if state.yawning else config.COLOR_SAFE_GREEN
        _draw_arc_gauge(
            canvas,
            center=(sx + (3 * sw) // 4 - 4, y + 98),
            radius=48,
            fraction=mar_frac,
            accent_color=mar_color,
            value_text=f"{state.mar:.2f}" if state.face_found else "--",
            label_text="MOUTH MAR",
            sub_text=f"Yawns: {state.yawn_count}/{config.YAWN_COUNT_FOR_DROWSY}",
        )
        y += 197

        # Card 3: Head Pose Angles Card
        _draw_card(canvas, sx, y, sw, 178)
        cv2.putText(canvas, "HEAD POSE TELEMETRY", (sx + 16, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_MUTED, 1, cv2.LINE_AA)

        pose_rows = [
            ("Pitch (Nod)", state.pitch, config.PITCH_THRESHOLD_DEG),
            ("Yaw (Turn)", state.yaw, config.YAW_THRESHOLD_DEG),
            ("Roll (Tilt)", state.roll, config.ROLL_THRESHOLD_DEG),
        ]
        row_y = y + 52
        for label, angle, limit in pose_rows:
            over = abs(angle) > limit
            bar_color = config.COLOR_RED if over else config.COLOR_LIME
            cv2.putText(canvas, label, (sx + 16, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_WHITE, 1, cv2.LINE_AA)
            cv2.putText(canvas, f"{angle:+.1f} deg", (sx + sw - 92, row_y), cv2.FONT_HERSHEY_SIMPLEX, 0.48, bar_color, 1, cv2.LINE_AA)

            # Centered bi-directional progress bar
            bx1, bx2 = sx + 16, sx + sw - 16
            by = row_y + 10
            mid = (bx1 + bx2) // 2
            cv2.rectangle(canvas, (bx1, by), (bx2, by + 6), (55, 52, 48), -1)
            offset = int(max(-1.0, min(1.0, angle / (limit * 1.4))) * ((bx2 - bx1) // 2))
            if offset >= 0:
                cv2.rectangle(canvas, (mid, by), (mid + offset, by + 6), bar_color, -1)
            else:
                cv2.rectangle(canvas, (mid + offset, by), (mid, by + 6), bar_color, -1)
            cv2.line(canvas, (mid, by - 2), (mid, by + 8), config.COLOR_WHITE, 1)
            row_y += 42
        y += 190

        # Card 4: Controls & System Info Card
        rem_h = self.CANVAS_H - y - 12
        _draw_card(canvas, sx, y, sw, max(90, rem_h))
        cv2.putText(canvas, "CONTROLS", (sx + 16, y + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.48, config.COLOR_MUTED, 1, cv2.LINE_AA)
        controls = [
            f"[L] Landmarks: {'ON' if state.show_landmarks else 'OFF'}   [D] HUD: ON",
            f"[V] Voice: {state.voice_lang}   [C] Recalibrate",
            "[S] Screenshot   [Q] Quit",
        ]
        cy = y + 48
        for line in controls:
            cv2.putText(canvas, line, (sx + 16, cy), cv2.FONT_HERSHEY_SIMPLEX, 0.46, config.COLOR_WHITE, 1, cv2.LINE_AA)
            cy += 23

    def render(
        self,
        frame_bgr: np.ndarray,
        detection: DetectionResult,
        pose: HeadPoseResult,
        state: DashboardState,
    ) -> np.ndarray:
        """Render the complete HUD canvas (full cockpit or compact video mode)."""
        video = frame_bgr.copy()

        if state.show_landmarks and detection.face_found:
            draw_face_contours(video, detection, eyes_closed=state.eyes_closed, yawning=state.yawning)
            self._draw_dms_reticle(video, detection, pose, state)

        if state.show_dashboard:
            canvas = np.full((self.CANVAS_H, self.CANVAS_W, 3), config.COLOR_BG_DARK, dtype=np.uint8)
            feed_w = self.CANVAS_W - self.SIDEBAR_W - 16
            feed_h = self.CANVAS_H - self.TOP_BAR_H - 24
            resized_video = cv2.resize(video, (feed_w, feed_h), interpolation=cv2.INTER_LINEAR)
            self._draw_alert_banner_on_video(resized_video, state)

            vx, vy = 12, self.TOP_BAR_H + 12
            canvas[vy : vy + feed_h, vx : vx + feed_w] = resized_video
            _draw_rounded_rect(canvas, (vx, vy), (vx + feed_w, vy + feed_h), config.COLOR_CARD_BORDER, radius=10, thickness=1)

            self._draw_top_status_bar(canvas, state)
            self._draw_sidebar(canvas, state)
            return canvas

        # Compact mode (D toggled OFF): full video + required status strip & banner
        compact = cv2.resize(video, (self.CANVAS_W, self.CANVAS_H), interpolation=cv2.INTER_LINEAR)
        self._draw_top_status_bar(compact, state)
        self._draw_alert_banner_on_video(compact, state)

        # Keep live EAR/MAR/Angles readout visible in compact mode too
        metrics = f"EAR:{state.ear:.2f}  MAR:{state.mar:.2f}  P:{state.pitch:+.0f}  Y:{state.yaw:+.0f}  R:{state.roll:+.0f}"
        cv2.putText(compact, metrics, (18, self.TOP_BAR_H + 28), cv2.FONT_HERSHEY_SIMPLEX, 0.56, config.COLOR_WHITE, 2, cv2.LINE_AA)
        return compact


def _run_selftest() -> None:
    """Verify rendering works in both full cockpit and compact modes without errors."""
    dash = CockpitDashboard()
    blank = np.zeros((720, 1280, 3), dtype=np.uint8)
    det = DetectionResult(face_found=False, brightness=20.0, low_light=True)
    pose = HeadPoseResult(valid=False)

    for show_hud, status in ((True, "NORMAL"), (True, "DROWSY"), (False, "IMPROPER POSTURE")):
        st = DashboardState(driver_status=status, show_dashboard=show_hud, low_light=True)
        out = dash.render(blank, det, pose, st)
        assert out.shape == (720, 1280, 3)

    print("Step 5 synthetic self-test passed! (Cockpit HUD + compact mode rendered 1280x720)")


def _run_live_preview() -> None:
    """Quick live webcam preview of the Cockpit Dashboard for Step 5."""
    cap = open_webcam()
    pose_est = HeadPoseEstimator()
    dash = CockpitDashboard()
    show_landmarks = True
    show_dashboard = True
    prev_t = time.perf_counter()

    with FaceFeatureDetector() as detector:
        print("Step 5 live HUD preview. Keys: L=Landmarks, D=Toggle Dashboard, Q=Quit")
        try:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break
                if config.FLIP_HORIZONTAL:
                    frame = cv2.flip(frame, 1)

                now = time.perf_counter()
                fps = 1.0 / max(1e-6, now - prev_t)
                prev_t = now

                det = detector.process_frame(frame)
                pose = pose_est.estimate(det.landmarks_px, frame.shape) if det.face_found else HeadPoseResult(valid=False)

                eyes_closed = det.face_found and det.ear < config.DEFAULT_EAR_THRESHOLD
                yawning = det.face_found and det.mar > config.MAR_THRESHOLD
                status = "YAWN DETECTED" if yawning else "NORMAL"

                state = DashboardState(
                    driver_status=status,
                    eyes_closed=eyes_closed,
                    yawning=yawning,
                    ear=det.ear,
                    mar=det.mar,
                    pitch=pose.pitch,
                    yaw=pose.yaw,
                    roll=pose.roll,
                    fps=fps,
                    face_found=det.face_found,
                    low_light=det.low_light,
                    brightness=det.brightness,
                    show_landmarks=show_landmarks,
                    show_dashboard=show_dashboard,
                )
                hud = dash.render(frame, det, pose, state)
                cv2.imshow("Step 5 Preview - Cockpit HUD (L/D/Q)", hud)

                key = cv2.waitKey(1) & 0xFF
                if key == config.KEY_QUIT:
                    break
                if key == config.KEY_TOGGLE_LANDMARKS:
                    show_landmarks = not show_landmarks
                if key == config.KEY_TOGGLE_DASHBOARD:
                    show_dashboard = not show_dashboard
        finally:
            cap.release()
            cv2.destroyAllWindows()


if __name__ == "__main__":
    if "--selftest" in sys.argv:
        _run_selftest()
    else:
        _run_live_preview()
