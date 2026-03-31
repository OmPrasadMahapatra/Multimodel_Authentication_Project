# Multimodal Biometric Authentication Using Face Recognition and Air-Drawn Finger Gesture Password

Research prototype implementing a dual-factor biometric system:

1. Face recognition (identity verification)
2. Air gesture password using index finger trajectory

Authentication is granted only if both modalities pass.

## Project structure

```text
main.py
enroll.py
authenticate.py
collect_gesture_dataset.py
evaluate_system.py
accuracy_test.py
biometric_settings.py

face_module/
    face_detection.py
    face_embedding.py
    face_matcher.py
    liveness.py

gesture_module/
    hand_tracker.py
    path_recorder.py
    gesture_normalizer.py
    gesture_matcher.py

dataset/
user_database/
utils/
    preprocessing.py
    visualization.py
```

## Security and research features

- Strict face verification (high threshold + impostor margin + multi-frame consensus)
- FaceNet embeddings (`facenet-pytorch`, pretrained on VGGFace2 large-scale dataset)
- Low-light enhancement (adaptive gamma + CLAHE)
- Air trajectory smoothing + outlier removal
- Scale/translation/rotation gesture normalization
- Fixed-length trajectory resampling
- DTW-based gesture similarity matching
- Exact 3x3 pattern-lock sequence validation
- Time-constrained gesture validation
- Offline evaluation with confusion matrix (accuracy/FAR/FRR)
- LFW face verification benchmark (ROC/EER/accuracy)

## Installation

```bash
pip install -r requirements.txt
```

If you ever see `AttributeError: module 'mediapipe' has no attribute 'solutions'`,
reinstall the pinned version:

```bash
pip install --force-reinstall mediapipe==0.10.14
```

## Enrollment

```bash
python enroll.py --username alice --face-samples 20 --gesture-samples 10
```

If you upgrade face backend/config (for example switching to FaceNet), re-enroll user templates to avoid embedding-dimension mismatch.

For low-end laptops, use fast enrollment:

```bash
python enroll.py --username alice --face-samples 12 --gesture-samples 10
```

For better face accuracy, collect proper enrollment data:

- 18-30 face samples
- different head angles (front, slight left/right, slight up/down)
- normal indoor lighting (avoid very dark or backlight scenes)
- look straight at camera for at least half of samples; include slight pose changes for rest

For best accuracy, capture a proper dataset per user:

- Face: 25-40 samples in different head angles and lighting.
- Gesture: 10 consistent repetitions of the same 3x3 pattern.

Gesture capture controls in the camera window:

- `S` start recording
- `S` again or `E` stop recording
- `R` reset current drawing
- `Q` cancel

During capture, the left camera view shows a 3x3 mobile-lock pattern grid and the right panel shows a live path preview.
Connect dots exactly like a phone pattern password.
If a sample fails repeatedly, enrollment now auto-selects the best attempt so it does not get stuck on sample 1.

Output artifacts:

- `user_database/alice/face_embedding.npy`
- `user_database/alice/gesture_pattern.npy`
- `dataset/alice/gesture_sample_1.npy` ... `gesture_sample_10.npy`

## Authentication

```bash
python authenticate.py --expected-user alice
```

`--expected-user` is required for secure verification. Unknown/open-set auto-identification is intentionally disabled.

Outputs include:

- `Face recognized: USER_NAME`
- `Gesture similarity score: VALUE`
- `Pattern exact match: True/False`
- `ACCESS GRANTED` or `ACCESS DENIED`

Notes:

- Camera display runs at high resolution, while face detection uses an internal scaled pipeline for higher FPS and lower lag.
- Face verification uses adaptive user-specific thresholding from enrollment samples.
- If low light is unavoidable, keep a stable light source in front of your face (monitor/desk lamp).

## Dataset collection

```bash
python collect_gesture_dataset.py --username alice --gesture-label triangle --samples 10
```

## Evaluation (accuracy + confusion matrix)

```bash
python evaluate_system.py
# or
python accuracy_test.py
```

Outputs:

- `evaluation/confusion_matrix.png`
- `evaluation/metrics.json`

## LFW face benchmark (VGGFace2 pretrained model)

```bash
python evaluate_lfw_face.py --subset test --max-pairs 2000
```

Outputs:

- `evaluation/lfw/lfw_roc_curve.png`
- `evaluation/lfw/lfw_confusion_matrix.png`
- `evaluation/lfw/lfw_metrics.json`

## Web dashboard

```bash
python web_app.py --host 127.0.0.1 --port 5050
# or
python main.py web --host 127.0.0.1 --port 5050
```

Open: `http://127.0.0.1:5050`

Dashboard actions:

- Enroll Face + Gesture
- Authenticate Face + Gesture + Voice
- Voice Authentication

## Public dataset references

- EgoGesture Dataset
- NVGesture Dataset

Use these for comparative experiments and benchmarking in publications.
