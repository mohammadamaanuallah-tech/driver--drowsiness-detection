"""
config.py — Central configuration for the Driver Drowsiness Detection System.

All thresholds, colors, landmark indices, file paths, and voice messages
live here so you can tune the system without editing detection logic.
"""

import os

# ---------------------------------------------------------------------------
# Paths (created automatically at runtime when needed)
# ---------------------------------------------------------------------------
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
ASSETS_DIR = os.path.join(BASE_DIR, "assets")
LOGS_DIR = os.path.join(BASE_DIR, "logs")
SCREENSHOTS_DIR = os.path.join(LOGS_DIR, "screenshots")

FACE_LANDMARKER_MODEL_PATH = os.path.join(ASSETS_DIR, "face_landmarker.task")
FACE_LANDMARKER_MODEL_URL = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
ALERT_SOUND_PATH = os.path.join(ASSETS_DIR, "alert_beep.wav")
EVENT_LOG_PATH = os.path.join(LOGS_DIR, "driver_events.csv")

# ---------------------------------------------------------------------------
# Camera Settings
# ---------------------------------------------------------------------------
CAMERA_INDEX = 0
FRAME_WIDTH = 1280
FRAME_HEIGHT = 720
TARGET_FPS = 30
FLIP_HORIZONTAL = True  # Mirror view feels natural on a laptop webcam

# ---------------------------------------------------------------------------
# 5-Second Startup Calibration
# ---------------------------------------------------------------------------
CALIBRATION_DURATION_SEC = 5.0
EAR_CALIBRATION_FACTOR = 0.78  # Eye closed threshold = normal_EAR * 0.78
MIN_CALIBRATED_EAR = 0.16
MAX_CALIBRATED_EAR = 0.26
DEFAULT_EAR_THRESHOLD = 0.21   # Fallback if calibration gets too few frames

# ---------------------------------------------------------------------------
# Drowsiness (Eye Aspect Ratio)
# ---------------------------------------------------------------------------
EAR_CONSEC_SECONDS = 2.5       # Eyes closed continuously >= 2.5s -> DROWSY

# ---------------------------------------------------------------------------
# Yawning (Mouth Aspect Ratio)
# ---------------------------------------------------------------------------
MAR_THRESHOLD = 0.60           # Mouth open ratio above 0.60
MAR_HOLD_SECONDS = 1.5         # Must stay open >= 1.5s to count as a yawn
YAWN_WINDOW_SECONDS = 600.0    # 10-minute rolling window
YAWN_COUNT_FOR_DROWSY = 3      # 3 yawns in 10 minutes -> DROWSY
YAWN_EYES_CLOSED_EAR = 0.20    # Immediate DROWSY if yawn + EAR < 0.20 for 1.5s
YAWN_EYES_CLOSED_HOLD_SEC = 1.5

# ---------------------------------------------------------------------------
# Head Pose Estimation (degrees relative to calibrated neutral pose)
# ---------------------------------------------------------------------------
PITCH_THRESHOLD_DEG = 25.0     # Up / down head bend limit
PITCH_NOD_DOWN_DEG = 18.0      # Downward nod threshold (used for yawn + nod = DROWSY)
YAW_THRESHOLD_DEG = 28.0       # Left / right looking away limit
ROLL_THRESHOLD_DEG = 20.0      # Sideways head tilt limit

POSTURE_PRE_WARNING_SEC = 1.0  # Show "LOOK AHEAD" after 1.0s bad posture
POSTURE_HOLD_SEC = 2.0         # Mark "IMPROPER POSTURE" after 2.0s bad posture
POSTURE_RECOVERY_SEC = 0.75    # Require 0.75s good posture before reset (anti-flicker)

# ---------------------------------------------------------------------------
# Low-Light & Face-Loss Detection
# ---------------------------------------------------------------------------
LOW_LIGHT_BRIGHTNESS_THRESHOLD = 45.0  # Mean grayscale value (0-255)
FACE_MISSING_RESET_SEC = 1.0

# ---------------------------------------------------------------------------
# MediaPipe Face Landmarker Settings & Landmark Indices
# ---------------------------------------------------------------------------
MIN_FACE_DETECTION_CONFIDENCE = 0.5
MIN_FACE_PRESENCE_CONFIDENCE = 0.5
MIN_TRACKING_CONFIDENCE = 0.5

# 6-point Eye Aspect Ratio indices: [outer, top1, top2, inner, bottom2, bottom1]
LEFT_EYE_EAR_INDICES = [33, 160, 158, 133, 153, 144]
RIGHT_EYE_EAR_INDICES = [362, 385, 387, 263, 373, 380]

# Smooth eye contour loops for drawing (keeps FPS high vs full 468 mesh)
LEFT_EYE_CONTOUR = [33, 7, 163, 144, 145, 153, 154, 155, 133, 173, 157, 158, 159, 160, 161, 246]
RIGHT_EYE_CONTOUR = [362, 382, 381, 380, 374, 373, 390, 249, 263, 466, 388, 387, 386, 385, 384, 398]

# Inner-lip Mouth Aspect Ratio indices:
# Horizontal corners: (78, 308); 3 vertical pairs: (81, 178), (13, 14), (311, 402)
MOUTH_MAR_HORIZONTAL = (78, 308)
MOUTH_MAR_VERTICAL_PAIRS = [(81, 178), (13, 14), (311, 402)]
MOUTH_OUTER_CONTOUR = [
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
]

# 6 canonical facial points for solvePnP head pose:
# Nose tip, Chin, Left eye outer corner, Right eye outer corner,
# Left mouth corner, Right mouth corner
HEAD_POSE_LANDMARK_IDS = [1, 152, 33, 263, 61, 291]

# ---------------------------------------------------------------------------
# Voice Alerts (pyttsx3 offline TTS, switchable English <-> Tamil with 'V')
# ---------------------------------------------------------------------------
DEFAULT_VOICE_LANG = "en"  # "en" or "ta"
VOICE_COOLDOWN_SEC = 5.0
VOICE_RATE = 165
VOICE_VOLUME = 1.0

VOICE_MESSAGES = {
    "en": {
        "DROWSY": "You are drowsy, please stay alert",
        "IMPROPER_POSTURE": "Please look ahead",
        "YAWN": "Yawn detected, consider taking a break",
    },
    "ta": {
        "DROWSY": "தூக்கம் வருகிறது, எச்சரிக்கையாக இருங்கள்",
        "IMPROPER_POSTURE": "நேராக பாருங்கள்",
        "YAWN": "கொட்டாவி கண்டறியப்பட்டது, ஓய்வு எடுங்கள்",
    },
}

# ---------------------------------------------------------------------------
# UI Colors (BGR format for OpenCV) — Dark Cockpit + DMS HUD Theme
# ---------------------------------------------------------------------------
COLOR_BG_DARK = (24, 21, 18)          # #121518 deep cockpit charcoal
COLOR_CARD_BG = (34, 31, 27)          # #1B1F22 card surface
COLOR_CARD_BORDER = (68, 62, 54)      # #363E44 subtle border
COLOR_LIME = (0, 245, 184)            # #B8F500 electric lime accent
COLOR_SAFE_GREEN = (116, 224, 31)     # #1FE074 attentive green
COLOR_AMBER = (0, 184, 255)           # #FFB800 warning / yawn / look ahead
COLOR_RED = (92, 59, 255)             # #FF3B5C critical drowsy / posture red
COLOR_CYAN = (235, 210, 80)           # #50D2EB telemetry cyan
COLOR_WHITE = (245, 245, 245)         # #F5F5F5 primary text
COLOR_MUTED = (160, 152, 144)         # #9098A0 secondary label
COLOR_GRID = (85, 92, 82)             # Subtle DMS tracking reticle grid

# ---------------------------------------------------------------------------
# Keyboard Shortcuts (lowercase)
# ---------------------------------------------------------------------------
KEY_TOGGLE_LANDMARKS = ord("l")
KEY_RECALIBRATE = ord("c")
KEY_TOGGLE_DASHBOARD = ord("d")
KEY_SCREENSHOT = ord("s")
KEY_TOGGLE_VOICE_LANG = ord("v")
KEY_QUIT = ord("q")

# ---------------------------------------------------------------------------
# Driver Status Priority (higher number = higher priority)
# ---------------------------------------------------------------------------
STATUS_PRIORITY = {
    "NORMAL": 0,
    "YAWN DETECTED": 1,
    "IMPROPER POSTURE": 2,
    "DROWSY": 3,
}
