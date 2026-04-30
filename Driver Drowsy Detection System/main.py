#!/usr/bin/env python3
"""
Driver Drowsy Detection System - Main Entry Point.
Usage:
    python main.py                      # Webcam
    python main.py --source video.mp4   # Video file
"""

import argparse
import cv2
import numpy as np
import datetime

from config import Config
from src.face_detector import FaceDetector
from src.drowsiness import DrowsinessDetector
from src.alert_system import AlertSystem
from src.camera import Camera
from utils.landmarks import LEFT_EYE, RIGHT_EYE


def draw_overlay(frame, state, landmarks=None):
    """Draw HUD overlay on frame."""
    h, w = frame.shape[:2]

    # Status bar background
    cv2.rectangle(frame, (0, 0), (w, 45), (0, 0, 0), -1)

    ear_text = f"EAR: {state['ear']:.3f}"
    mar_text = f"MAR: {state['mar']:.3f}"
    cv2.putText(frame, ear_text, (10, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
    cv2.putText(frame, mar_text, (200, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)

    # Alerts
    if state["drowsy"]:
        cv2.putText(frame, "!! DROWSY !!", (w // 2 - 100, h // 2),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 0, 255), 3)
        cv2.rectangle(frame, (0, 0), (w, h), (0, 0, 255), 8)

    if state["yawning"]:
        cv2.putText(frame, "YAWNING", (w // 2 - 80, h // 2 + 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 165, 255), 3)

    # Draw eye contours
    if landmarks is not None:
        for eye_pts in [landmarks[LEFT_EYE], landmarks[RIGHT_EYE]]:
            hull = cv2.convexHull(eye_pts)
            cv2.drawContours(frame, [hull], -1, (0, 255, 0), 1)

    # Timestamp
    ts = datetime.datetime.now().strftime("%H:%M:%S")
    cv2.putText(frame, ts, (w - 120, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)

    return frame


def main():
    parser = argparse.ArgumentParser(description="Driver Drowsy Detection System")
    parser.add_argument("--source", default=0, help="Video source (0=webcam, or file path)")
    args = parser.parse_args()

    config = Config()
    config.ensure_dirs()

    # Try to parse source as int for webcam index
    try:
        source = int(args.source)
    except ValueError:
        source = args.source

    print("🚗 Starting Driver Drowsy Detection System...")
    print(f"   EAR Threshold: {config.ear_threshold} | MAR Threshold: {config.mar_threshold}")
    print("   Press 'q' to quit\n")

    face_detector = FaceDetector(config)
    drowsiness = DrowsinessDetector(
        ear_threshold=config.ear_threshold,
        ear_frames=config.ear_consec_frames,
        mar_threshold=config.mar_threshold,
        yawn_frames=config.yawn_consec_frames,
    )
    alert = AlertSystem(config.alert_sound_path, config.alert_cooldown_seconds)

    with Camera(source, config.frame_width, config.frame_height) as cam:
        while True:
            frame = cam.read()
            if frame is None:
                break

            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            detections = face_detector.detect(gray)

            if detections:
                _, landmarks = detections[0]  # Use first face
                state = drowsiness.update(landmarks)

                if state["drowsy"] or state["yawning"]:
                    alert.trigger()

                frame = draw_overlay(frame, state, landmarks)
            else:
                # No face detected
                cv2.putText(frame, "No face detected", (10, 30),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

            cv2.imshow("Driver Drowsy Detection", frame)
            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    cv2.destroyAllWindows()
    print("\n✅ Detection stopped.")


if __name__ == "__main__":
    main()
