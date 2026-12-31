# Driver Fatigue Detection using Computer Vision
 
Real-time drowsiness detection from a webcam. MediaPipe FaceMesh finds facial landmarks, three interpretable features are computed from them, and a classical ML model classifies each frame as **alert** or **drowsy**.

## Live demo

[Open the deployed app](https://driver-fatigue-detection-using-computer.onrender.com/)
 
## How it works
 
```mermaid
flowchart LR
    A[Webcam frame] --> B[MediaPipe FaceMesh]
    B --> C[EAR, MAR, head pitch]
    C --> D[StandardScaler]
    D --> E[Random Forest / XGBoost]
    E --> F[15-frame smoothing]
    F --> G[On-screen status]
```
 
| Feature | What it captures |
|---|---|
| EAR (Eye Aspect Ratio) | Eye closure, averaged over both eyes |
| MAR (Mouth Aspect Ratio) | Mouth opening, such as yawning |
| Head pitch | A lightweight 2D estimate of head tilt |
 
A `DROWSY ALERT` appears only after 15 consecutive frames are predicted drowsy, so an ordinary blink does not trigger it. The alert is visual only.
 
## Results
 
Image-level dataset: 46,343 images, of which 45,746 yielded usable features (24,790 drowsy, 20,956 alert). Evaluated on a stratified 80/20 split (9,150 test images).
 
| Model | Accuracy | Precision | Recall | F1 |
|---|---|---|---|---|
| Random Forest (default) | 79.0% | 86.8% | 72.3% | 78.9% |
| XGBoost | 78.1% | 83.3% | 74.5% | 78.7% |
 
Precision, recall and F1 are for the drowsy class. EAR was the most important feature in both models.
 
## Project structure
 
```
app/realtime_fatigue_inference.py   Webcam application
data/raw/                           Input images (not included)
data/processed/                     Generated CSVs (not included)
models/                             Trained models and scaler
notebooks/
  mediapipe_setup.ipynb                       FaceMesh experiments
  fatigue_feature_dataset.ipynb               Images to feature CSV
  preprocess_fatigue_features.ipynb           Cleaning, encoding, scaling
  train_evaluate_structured_ml_models.ipynb   Training and evaluation
outputs/                            Reserved for outputs
```
 
## Setup
 
Requires Python 3.10 and a webcam.
 
```bash
git clone https://github.com/Charishma270/Driver_fatigue_detection_using_computer_vision.git
cd Driver_fatigue_detection_using_computer_vision
 
python -m venv venv
source venv/bin/activate        # Windows: venv\Scripts\activate
 
pip install "mediapipe==0.10.14" opencv-python numpy pandas "scikit-learn==1.7.2" xgboost joblib matplotlib tqdm jupyter
```
 
## Run
 
```bash
python app/realtime_fatigue_inference.py
```
 
Press `q` to quit. To use XGBoost, change `MODEL_PATH` at the top of the script. To use a different camera, change `WEBCAM_INDEX`.
 
## Retraining
 
1. Place images in `data/raw/drowsy/` and `data/raw/non_drowsy/` (or `alert/`).
2. Run `fatigue_feature_dataset.ipynb`.
3. Run `preprocess_fatigue_features.ipynb`. Its export cells (section 14) sit at the top of the notebook, so run them **last**.
4. Run `train_evaluate_structured_ml_models.ipynb`.
5. Delete `models/standard_scaler.joblib`. The app rebuilds it from the new processed data on its next run.
 
## Limitations
 
- Each frame is classified on its own. Blink duration and PERCLOS are not modelled.
- The scaler was fitted on the full dataset before the train/test split.
- The split is by image, not by person. If the same people appear in both sets, the scores above will overstate performance on new drivers.
- Lighting, glasses, occlusion and camera angle can affect landmark quality.
- This is a prototype and must not be relied on as a safety system.
 
## Future work
 
- Temporal features (blink duration, PERCLOS, rolling windows)
- Subject-wise evaluation
- Audible alarm
 
