"""
Real-time Driver Fatigue Detection using webcam + MediaPipe + trained ML model.

Pipeline:
Webcam frame -> FaceMesh landmarks -> EAR/MAR/head pitch -> saved scaler
-> trained Random Forest/XGBoost model -> smoothed alert/drowsy status.

This script intentionally uses the existing structured ML architecture.
It does not use CNNs, LSTMs, Transformers, Flask, or cloud deployment.
"""

from collections import deque
from pathlib import Path
import math
import time
from typing import Optional, Tuple

import cv2
import joblib
import mediapipe as mp
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PREPROCESSED_DATASET_PATH = PROJECT_ROOT / "data" / "processed" / "preprocessed_fatigue_features.csv"

# Change MODEL_PATH if you want to use XGBoost instead.
MODEL_PATH = MODELS_DIR / "random_forest_fatigue_model.joblib"
# MODEL_PATH = MODELS_DIR / "xgboost_fatigue_model.joblib"

# This must be the StandardScaler fitted during preprocessing/training.
SCALER_PATH = MODELS_DIR / "standard_scaler.joblib"

RAW_FEATURE_COLUMNS = ["EAR", "MAR", "head_pitch"]
MODEL_FEATURE_COLUMNS = ["EAR_scaled", "MAR_scaled", "Headpitch_scaled"]

LABEL_NAMES = {
    0: "ALERT",
    1: "DROWSY",
}

WEBCAM_INDEX = 0
FRAME_FLIP_HORIZONTAL = True
DROWSY_CONSECUTIVE_FRAME_LIMIT = 15
NO_FACE_MESSAGE = "NO FACE DETECTED"


# MediaPipe FaceMesh landmark indices.
LEFT_EYE = [33, 160, 158, 133, 153, 144]
RIGHT_EYE = [362, 385, 387, 263, 373, 380]
MOUTH = [61, 81, 13, 291, 311, 14]

NOSE_TIP = 1
CHIN = 152
LEFT_EYE_OUTER = 33
RIGHT_EYE_OUTER = 263


# ---------------------------------------------------------------------
# Artifact Loading
# ---------------------------------------------------------------------

def load_artifact(path: Path, artifact_name: str):
    """Load a saved model/scaler artifact with a clear error message."""
    if not path.exists():
        raise FileNotFoundError(
            f"{artifact_name} not found at: {path}\n"
            f"Update the path in this script or save the artifact there."
        )

    return joblib.load(path)


def load_model_and_scaler(model_path: Path, scaler_path: Path):
    """Load the trained classifier and the saved StandardScaler."""
    model = load_artifact(model_path, "Trained model")
    scaler = load_or_create_scaler(scaler_path)
    return model, scaler


def load_or_create_scaler(scaler_path: Path):
    """Load the saved scaler, or rebuild it once from the cleaned training dataset.

    The live webcam frame is never used to fit the scaler. If the scaler artifact
    was not saved during preprocessing, this function reconstructs it from the
    cleaned raw feature columns and saves it for future runs.
    """
    if scaler_path.exists():
        return joblib.load(scaler_path)

    if not PREPROCESSED_DATASET_PATH.exists():
        raise FileNotFoundError(
            f"StandardScaler not found at: {scaler_path}\n"
            f"Could not rebuild it because this dataset is missing: {PREPROCESSED_DATASET_PATH}"
        )

    print(f"StandardScaler not found at: {scaler_path}")
    print("Rebuilding scaler from cleaned preprocessing dataset...")

    preprocessed_df = pd.read_csv(PREPROCESSED_DATASET_PATH)
    missing_columns = [column for column in RAW_FEATURE_COLUMNS if column not in preprocessed_df.columns]
    if missing_columns:
        raise ValueError(
            f"Cannot rebuild scaler. Missing raw feature columns in "
            f"{PREPROCESSED_DATASET_PATH}: {missing_columns}"
        )

    scaler = StandardScaler()
    scaler.fit(preprocessed_df[RAW_FEATURE_COLUMNS])

    scaler_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(scaler, scaler_path)
    print(f"Saved rebuilt StandardScaler to: {scaler_path}")

    return scaler


# ---------------------------------------------------------------------
# Feature Extraction
# ---------------------------------------------------------------------

def normalized_landmarks_to_pixels(landmarks, frame_shape: Tuple[int, int, int]) -> np.ndarray:
    """Convert MediaPipe normalized landmarks to pixel coordinates."""
    height, width = frame_shape[:2]

    points = []
    for landmark in landmarks.landmark:
        points.append((landmark.x * width, landmark.y * height, landmark.z))

    return np.array(points, dtype=np.float32)


def euclidean_distance(point_a: np.ndarray, point_b: np.ndarray) -> float:
    """Compute 2D Euclidean distance between two landmark points."""
    return float(np.linalg.norm(point_a[:2] - point_b[:2]))


def calculate_aspect_ratio(points: np.ndarray, landmark_indices: list[int]) -> float:
    """Calculate an eye/mouth aspect ratio from six ordered landmarks."""
    p1, p2, p3, p4, p5, p6 = [points[index] for index in landmark_indices]

    vertical_distance_1 = euclidean_distance(p2, p6)
    vertical_distance_2 = euclidean_distance(p3, p5)
    horizontal_distance = euclidean_distance(p1, p4)

    if horizontal_distance == 0:
        return np.nan

    return (vertical_distance_1 + vertical_distance_2) / (2.0 * horizontal_distance)


def calculate_ear(points: np.ndarray) -> float:
    """Calculate average Eye Aspect Ratio across both eyes."""
    left_ear = calculate_aspect_ratio(points, LEFT_EYE)
    right_ear = calculate_aspect_ratio(points, RIGHT_EYE)
    return float(np.nanmean([left_ear, right_ear]))


def calculate_mar(points: np.ndarray) -> float:
    """Calculate Mouth Aspect Ratio."""
    return float(calculate_aspect_ratio(points, MOUTH))


def estimate_head_pitch(points: np.ndarray) -> float:
    """Estimate head pitch using the same lightweight 2D proxy as training.

    Positive values usually indicate downward head tilt.
    Negative values usually indicate upward head tilt.
    """
    left_eye = points[LEFT_EYE_OUTER]
    right_eye = points[RIGHT_EYE_OUTER]
    eye_midpoint = (left_eye + right_eye) / 2.0

    nose_tip = points[NOSE_TIP]
    chin = points[CHIN]

    face_height = euclidean_distance(eye_midpoint, chin)
    if face_height == 0:
        return np.nan

    nose_vertical_ratio = (nose_tip[1] - eye_midpoint[1]) / face_height
    neutral_ratio = 0.35
    pitch_radians = math.atan(nose_vertical_ratio - neutral_ratio)

    return float(math.degrees(pitch_radians))


def extract_frame_features(face_landmarks, frame_shape: Tuple[int, int, int]) -> Optional[dict]:
    """Extract EAR, MAR, and head pitch from one detected face."""
    points = normalized_landmarks_to_pixels(face_landmarks, frame_shape)

    ear = calculate_ear(points)
    mar = calculate_mar(points)
    head_pitch = estimate_head_pitch(points)

    feature_values = np.array([ear, mar, head_pitch], dtype=np.float32)
    if not np.isfinite(feature_values).all():
        return None

    if ear <= 0 or mar <= 0:
        return None

    return {
        "EAR": ear,
        "MAR": mar,
        "head_pitch": head_pitch,
    }


# ---------------------------------------------------------------------
# Prediction
# ---------------------------------------------------------------------

def scale_features(features: dict, scaler) -> pd.DataFrame:
    """Scale raw features using the saved scaler. Never fit during inference."""
    raw_feature_df = pd.DataFrame([[features[column] for column in RAW_FEATURE_COLUMNS]], columns=RAW_FEATURE_COLUMNS)
    scaled_values = scaler.transform(raw_feature_df)
    return pd.DataFrame(scaled_values, columns=MODEL_FEATURE_COLUMNS)


def predict_fatigue(model, scaled_feature_df: pd.DataFrame) -> Tuple[int, Optional[float]]:
    """Predict alert/drowsy and return optional drowsy probability."""
    prediction = int(model.predict(scaled_feature_df)[0])

    drowsy_probability = None
    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(scaled_feature_df)[0]
        if len(probabilities) > 1:
            drowsy_probability = float(probabilities[1])

    return prediction, drowsy_probability


def update_temporal_status(prediction: int, drowsy_counter: int) -> Tuple[str, int]:
    """Smooth frame-level predictions with consecutive drowsy counting."""
    if prediction == 1:
        drowsy_counter += 1
    else:
        drowsy_counter = 0

    if drowsy_counter >= DROWSY_CONSECUTIVE_FRAME_LIMIT:
        return "DROWSY ALERT", drowsy_counter

    return "ALERT", drowsy_counter


# ---------------------------------------------------------------------
# Display Helpers
# ---------------------------------------------------------------------

def draw_text(frame, text: str, position: Tuple[int, int], color: Tuple[int, int, int], scale: float = 0.75) -> None:
    """Draw readable text with a dark outline."""
    font = cv2.FONT_HERSHEY_SIMPLEX
    cv2.putText(frame, text, position, font, scale, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(frame, text, position, font, scale, color, 2, cv2.LINE_AA)


def draw_inference_overlay(
    frame,
    features: Optional[dict],
    status_text: str,
    frame_prediction: Optional[int],
    drowsy_probability: Optional[float],
    fps: float,
    drowsy_counter: int,
) -> None:
    """Overlay real-time feature values, prediction, smoothing state, and FPS."""
    if status_text == "DROWSY ALERT":
        status_color = (0, 0, 255)
    elif status_text == NO_FACE_MESSAGE:
        status_color = (0, 165, 255)
    else:
        status_color = (0, 200, 0)

    draw_text(frame, f"Status: {status_text}", (20, 40), status_color, scale=0.9)

    if frame_prediction is not None:
        frame_label = LABEL_NAMES.get(frame_prediction, str(frame_prediction))
        draw_text(frame, f"Frame prediction: {frame_label}", (20, 75), status_color)

    if drowsy_probability is not None:
        draw_text(frame, f"Drowsy probability: {drowsy_probability:.2f}", (20, 110), (255, 255, 255))

    if features is not None:
        draw_text(frame, f"EAR: {features['EAR']:.3f}", (20, 145), (255, 255, 255))
        draw_text(frame, f"MAR: {features['MAR']:.3f}", (20, 180), (255, 255, 255))
        draw_text(frame, f"Head pitch: {features['head_pitch']:.2f}", (20, 215), (255, 255, 255))

    draw_text(frame, f"Drowsy frames: {drowsy_counter}", (20, 250), (255, 255, 255))
    draw_text(frame, f"FPS: {fps:.1f}", (20, 285), (255, 255, 255))
    draw_text(frame, "Press 'q' to quit", (20, frame.shape[0] - 25), (255, 255, 255), scale=0.65)


# ---------------------------------------------------------------------
# Real-Time Inference Loop
# ---------------------------------------------------------------------

def run_realtime_inference() -> None:
    """Run webcam-based fatigue detection until the user presses q."""
    model, scaler = load_model_and_scaler(MODEL_PATH, SCALER_PATH)

    mp_face_mesh = mp.solutions.face_mesh
    drowsy_counter = 0
    fps_history = deque(maxlen=20)

    webcam = cv2.VideoCapture(WEBCAM_INDEX)
    if not webcam.isOpened():
        raise RuntimeError(
            f"Could not open webcam index {WEBCAM_INDEX}. "
            "Check that the webcam is connected and not used by another app."
        )

    try:
        with mp_face_mesh.FaceMesh(
            static_image_mode=False,
            max_num_faces=1,
            refine_landmarks=True,
            min_detection_confidence=0.5,
            min_tracking_confidence=0.5,
        ) as face_mesh:
            while True:
                frame_start_time = time.time()
                success, frame = webcam.read()

                if not success or frame is None:
                    print("Warning: failed to read webcam frame. Retrying...")
                    continue

                if FRAME_FLIP_HORIZONTAL:
                    frame = cv2.flip(frame, 1)

                frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                frame_rgb.flags.writeable = False

                try:
                    results = face_mesh.process(frame_rgb)
                except Exception as error:
                    print(f"Warning: MediaPipe processing failed: {error}")
                    continue

                frame_rgb.flags.writeable = True

                features = None
                frame_prediction = None
                drowsy_probability = None
                status_text = NO_FACE_MESSAGE

                detected_faces = results.multi_face_landmarks or []

                if len(detected_faces) == 1:
                    features = extract_frame_features(detected_faces[0], frame.shape)

                    if features is not None:
                        scaled_feature_df = scale_features(features, scaler)
                        frame_prediction, drowsy_probability = predict_fatigue(model, scaled_feature_df)
                        status_text, drowsy_counter = update_temporal_status(frame_prediction, drowsy_counter)
                    else:
                        status_text = "INVALID FEATURES"
                        drowsy_counter = 0
                else:
                    drowsy_counter = 0

                frame_time = time.time() - frame_start_time
                if frame_time > 0:
                    fps_history.append(1.0 / frame_time)
                fps = float(np.mean(fps_history)) if fps_history else 0.0

                draw_inference_overlay(
                    frame=frame,
                    features=features,
                    status_text=status_text,
                    frame_prediction=frame_prediction,
                    drowsy_probability=drowsy_probability,
                    fps=fps,
                    drowsy_counter=drowsy_counter,
                )

                cv2.imshow("Driver Fatigue Detection", frame)

                if cv2.waitKey(1) & 0xFF == ord("q"):
                    break

    finally:
        webcam.release()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime_inference()
