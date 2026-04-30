"""Configuration for Driver Drowsy Detection System."""

import os
from dataclasses import dataclass


@dataclass
class Config:
    # EAR (Eye Aspect Ratio) thresholds
    ear_threshold: float = 0.25
    ear_consec_frames: int = 20  # Frames below threshold to trigger alert

    # MAR (Mouth Aspect Ratio) for yawn detection
    mar_threshold: float = 0.6
    yawn_consec_frames: int = 15

    # Camera
    camera_source: int = 0  # 0 = default webcam
    frame_width: int = 640
    frame_height: int = 480

    # Face detection
    face_detector_model: str = "hog"  # "hog" (fast) or "cnn" (accurate)
    shape_predictor_path: str = os.path.join(
        os.path.dirname(__file__), "assets", "shape_predictor_68_face_landmarks.dat"
    )

    # Alert
    alert_sound_path: str = os.path.join(os.path.dirname(__file__), "assets", "alert.wav")
    alert_cooldown_seconds: float = 3.0

    # Logging
    log_dir: str = os.path.join(os.path.dirname(__file__), "logs")
    log_events: bool = True

    def ensure_dirs(self):
        os.makedirs(os.path.join(os.path.dirname(__file__), "assets"), exist_ok=True)
        os.makedirs(self.log_dir, exist_ok=True)
