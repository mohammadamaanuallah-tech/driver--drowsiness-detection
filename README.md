# Real-Time Driver Drowsiness Detection System

A real-time computer vision driver monitoring system built with **Python**, **OpenCV**, **MediaPipe Face Landmarker**, **NumPy**, and **pyttsx3** (offline text-to-speech). Designed to monitor eye closure (EAR), yawning (MAR), and 3D head pose (`solvePnP`) live from a laptop webcam with a dark automotive cockpit HUD.

> **Safety Notice:** This project provides **visual and audio warnings only** — no vehicle control.

---

## Features

- **5-Second Automatic Calibration**: Measures your normal Eye Aspect Ratio (EAR) and neutral sitting head pose during the first 5 seconds, then sets personalized thresholds automatically.
- **Drowsiness Detection (EAR)**: Marks `DROWSY` if eyes stay closed continuously for `2.5` seconds (configurable in `config.py`), and auto-returns to `DRIVER ALERT` when you open your eyes.
- **3D Head Pose & Posture Monitoring (`solvePnP`)**:
  - Tracks **Pitch** (nodding down/up beyond `±25°`), **Yaw** (looking away beyond `±28°`), and **Roll** (head tilt beyond `±20°`).
  - Displays a `LOOK AHEAD` pre-warning at `1.0 s`, marks `IMPROPER POSTURE` after `2.0 s`, and waits `0.75 s` of good posture before resetting to `NORMAL` to avoid flickering.
- **Yawning Detection (MAR)**:
  - Shows `YAWN DETECTED` immediately when Mouth Aspect Ratio exceeds `0.60` for `1.5 s`.
  - Marks `DROWSY` after `3` yawns within `10` minutes, or immediately if a yawn occurs with eyes closed (`EAR < 0.20` for `1.5 s`) or with head nodding down.
- **Status Priority**: `DROWSY` > `IMPROPER POSTURE` > `LOOK AHEAD` > `YAWN DETECTED` > `NORMAL`.
- **Non-Blocking Bilingual Voice Alerts (`pyttsx3`)**:
  - Runs in a separate background thread with a `5.0 s` cooldown so video never freezes.
  - Switchable between **English** and **Tamil** with **`V`** (automatically falls back to English if the Windows Tamil voice pack isn't installed).
- **Cockpit HUD & DMS Tracking Overlay**:
  - Live status bar (`Camera`, `Eye`, `Driver`, `Posture`, `Alert`, `Voice`, `FPS`), circular arc gauges, Pitch/Yaw/Roll sliders, and `Face not found` / `LOW LIGHT` warnings.
- **Event Logging & Snapshots**: Automatically logs status changes to `logs/driver_events.csv` and saves screenshots to `logs/screenshots/`.

---

## Project Structure

```text
driver-drowsiness-detection/
├── main.py             # Main loop, calibration, state machine, CSV logging
├── config.py           # All thresholds, colors, keys, and voice messages
├── detector.py         # Webcam capture, MediaPipe landmarks, EAR & MAR
├── head_pose.py        # 3D solvePnP Pitch/Yaw/Roll and posture timers
├── alerts.py           # Threaded English/Tamil pyttsx3 voice alerts
├── dashboard.py        # Dark automotive cockpit HUD + DMS reticle overlay
├── requirements.txt    # Python dependencies
├── assets/             # FaceLandmarker model & generated WAV alert sound
└── logs/               # Runtime CSV event logs & saved screenshots
```

---

## Setup & Installation

1. **Create and activate a virtual environment** (recommended):
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\Activate.ps1
   ```
2. **Install dependencies**:
   ```powershell
   pip install -r requirements.txt
   ```
   *(Note: On first run, `assets/face_landmarker.task` is downloaded automatically if not already present.)*

---

## How to Run

```powershell
python main.py
```
*(Or using the project `.venv` directly: `.\.venv\Scripts\python.exe main.py`)*

### Keyboard Controls

| Key | Action |
| :---: | :--- |
| **`L`** | Toggle eye/mouth contours & DMS head-pose reticle (banner stays visible) |
| **`C`** | Recalibrate neutral EAR and head posture (5 seconds) |
| **`D`** | Toggle side cockpit dashboard (full-screen compact mode) |
| **`V`** | Switch voice language (**English** ↔ **Tamil**) |
| **`S`** | Save screenshot to `logs/screenshots/` |
| **`Q`** | Quit application |

---

## Module Self-Tests (Optional)

Each module includes an automated `--selftest` mode for quick verification without a webcam:

```powershell
.\.venv\Scripts\python.exe detector.py --selftest
.\.venv\Scripts\python.exe head_pose.py --selftest
.\.venv\Scripts\python.exe alerts.py --selftest
.\.venv\Scripts\python.exe dashboard.py --selftest
.\.venv\Scripts\python.exe main.py --selftest
```
