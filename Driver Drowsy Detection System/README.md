# 🚗 Driver Drowsy Detection System

Real-time driver drowsiness detection using computer vision. Monitors eye aspect ratio (EAR) and mouth aspect ratio (MAR) via webcam to detect fatigue and trigger alerts.

## Architecture

```
Driver Drowsy Detection System/
├── README.md
├── requirements.txt
├── config.py
├── main.py                # Entry point - starts detection
├── src/
│   ├── __init__.py
│   ├── face_detector.py   # Face & landmark detection
│   ├── drowsiness.py      # EAR/MAR calculation & state machine
│   ├── alert_system.py    # Audio & visual alerts
│   └── camera.py          # Webcam capture manager
├── utils/
│   ├── __init__.py
│   └── landmarks.py       # Facial landmark indices
├── assets/
│   └── alert.wav          # Alert sound (generated at runtime if missing)
└── logs/
    └── .gitkeep
```

## Quick Start

```bash
pip install -r requirements.txt
python main.py                      # Start real-time detection
python main.py --source video.mp4   # Analyze a video file
```
