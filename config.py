from pydantic import BaseModel

# built in webcam 
CAMERA_INDEX = 0

# Ultralytics pose model weights (this is for the YOLO version of the project, the mediapipe one uses its own)
MODEL_WEIGHTS = "yolo11n-pose.pt"

# Smoothing and alert parameters
SMOOTH_WINDOW = 10            # frames to average over
ALERT_PERSIST_FRAMES = 30     # how long a risky posture must persist
COOLDOWN_FRAMES = 120         # cooldown before repeating alert

# thresholds and weights
class Thresholds(BaseModel):
    trunk_low: int = 20
    trunk_high: int = 60
    neck_low: int = 10
    neck_high: int = 20
    knee_low: int = 30
    knee_high: int = 60
    sidebend_warn: int = 12
    sidebend_high: int = 15

class Weights(BaseModel):
    trunk: float = 1.0
    knee: float = 1.0
    neck: float = 0.8
    sidebend: float = 0.5

# presets for different scenarios
PRESETS = {
    "Pick-up": {
        "thresholds": Thresholds(),
        "weights": Weights(trunk=1.2, knee=1.2, sidebend=0.6, neck=0.4),
    },
    "Desk": {
        "thresholds": Thresholds(trunk_low=10, trunk_high=25, neck_low=10, neck_high=20),
        "weights": Weights(trunk=0.6, knee=0.2, neck=1.4, sidebend=0.4),
    },
}

DEFAULT_PRESET = "Pick-up"
