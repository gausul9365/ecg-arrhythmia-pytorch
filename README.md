# ECG Arrhythmia Classifier

A patient-aware ECG arrhythmia classification system built using **PyTorch, 1D ResNet, Temperature Scaling, 1D Grad-CAM, FastAPI and Streamlit**.

The project classifies individual ECG heartbeats into five AAMI categories and provides calibrated class probabilities and Grad-CAM visualizations to help interpret model predictions.

> **Research demonstration only:** This project is not a certified medical diagnostic system.

## 1. Project Overview

The objective is to develop and evaluate a deep learning pipeline for ECG heartbeat classification while avoiding patient-level data leakage.

### Key Features

- MIT-BIH Arrhythmia Database integration using WFDB.
- ECG signal filtering and heartbeat segmentation.
- Patient-disjoint training, validation and testing.
- Custom 1D ResNet architecture using PyTorch.
- Class imbalance handling through weighted loss.
- Controlled ECG augmentation experiments.
- Temperature Scaling for probability calibration.
- 1D Grad-CAM for model interpretability.
- FastAPI prediction backend.
- Streamlit interactive dashboard.
- Automated tests using pytest.

## 2. Technology Stack

| Category | Technologies |
|---|---|
| Language | Python 3.10 |
| Deep Learning | PyTorch |
| Data Processing | NumPy, SciPy, WFDB |
| Machine Learning | Scikit-learn |
| Backend | FastAPI, Uvicorn |
| Frontend | Streamlit |
| Visualization | Matplotlib |
| Testing | Pytest |
| Deployment preparation | Docker (pending verification) |

## 3. Dataset

**MIT-BIH Arrhythmia Database**

The dataset is divided into patient-disjoint subsets:

- DS1: Training and validation.
- DS2: Held-out testing.

### Processed Dataset

| Split | Heartbeats | Records |
|---|---:|---:|
| Training | 39,989 | 17 |
| Validation | 11,006 | 5 |
| Testing | 49,687 | 22 |
| **Total** | **100,682** | **44** |

Patient-level separation is enforced to prevent records from the same patient appearing across different splits.

### AAMI Class Mapping

| Class ID | Symbol | Description |
|---:|---|---|
| 0 | N | Normal |
| 1 | S | Supraventricular ectopic |
| 2 | V | Ventricular ectopic |
| 3 | F | Fusion |
| 4 | Q | Unknown / Unclassifiable |

## 4. ECG Preprocessing

The implemented preprocessing pipeline includes:

1. Extract the MLII ECG lead.
2. Apply a fourth-order Butterworth bandpass filter (0.5–40 Hz).
3. Use forward-backward filtering with `filtfilt`.
4. Detect annotated R-peaks.
5. Extract 360-sample heartbeat windows (180 samples before and after the R-peak).
6. Skip beats that cross signal boundaries.
7. Apply per-beat z-score normalization.
8. Map annotations to the five AAMI classes.
9. Exclude annotations outside the required heartbeat categories.

## 5. Model Architecture

The project uses a custom **1D ResNet** architecture.

### Architecture Configuration

- Input: `[batch_size, 1, 360]`
- Initial convolution: 1 → 32 channels.
- Residual stages: 32, 64, 128 and 256 channels.
- Residual skip connections.
- Batch Normalization.
- ReLU activation.
- Dropout.
- Adaptive Average Pooling.
- Fully connected output layer with 5 classes.

### Training Strategy

- Weighted Cross-Entropy Loss.
- AdamW optimizer.
- Cosine Annealing Learning Rate Scheduler.
- Gradient clipping (1.0).
- Early stopping based on validation Macro-F1.

## Model Interpretability and Calibration

### E1 Reliability Diagram

The reliability diagram compares confidence calibration before and
after temperature scaling on the validation dataset.

Temperature scaling reduced validation NLL from 0.474808 to 0.443148.
However, calibration improvement is not uniform across all confidence bins.

![E1 Validation Reliability Diagram](docs/images/reliability_diagram_e1.png)

### Grad-CAM Visualizations

The following examples show Grad-CAM explanations for held-out DS2 beats.
These examples were misclassified by the model and are included to
illustrate model behaviour, not successful clinical detection.

**V beat — Actual: V, Predicted: N**

![V beat Grad-CAM](docs/images/gradcam_v.png)

**S beat — Actual: S, Predicted: N**

![S beat Grad-CAM](docs/images/gradcam_s.png)

**S beat — Actual: S, Predicted: N**

![S beat Grad-CAM](docs/images/gradcam_s_2.png)

## 6. Controlled Model Experiments

Four controlled experiments were conducted to investigate class-weighting strategies and ECG augmentation.

| Experiment | Class Weighting | Augmentation | Validation Macro-F1 |
|---|---|---|---:|
| E0 | Inverse frequency | No | 0.2985 |
| E1 | Square-root inverse frequency | No | **0.337646** |
| E2 | Inverse frequency | Yes | 0.280851 |
| E3 | Square-root inverse frequency | Yes | 0.325844 |

### Augmentation Strategy

For E2 and E3, training-time augmentation included:

- Gaussian noise.
- Baseline wander.
- Augmentation applied selectively to minority classes S and F.

The architecture, data splits, seed and core training strategy were kept fixed across experiments.

### Final Model Selection

**E1 was selected** because it achieved the highest validation Macro-F1 among the four experiments.

Checkpoint: `best_resnet1d_sqrt_weighted.pt`

## 7. Final Held-Out Test Results

The selected E1 model was evaluated on DS2.

| Metric | Result |
|---|---:|
| Accuracy | 89.78% |
| Macro-F1 | 0.348986 |

### Per-Class Performance

| Class | Precision | Recall | F1-Score |
|---|---:|---:|---:|
| N | 0.9342 | 0.9569 | 0.9454 |
| S | 0.0600 | 0.0152 | 0.0243 |
| V | 0.8570 | 0.6978 | 0.7693 |
| F | 0.0039 | 0.0129 | 0.0060 |
| Q | 0.0000 | 0.0000 | 0.0000 |

**Important interpretation:** Although overall accuracy is high, performance across the five classes is highly imbalanced. S, F and Q remain major weaknesses. Accuracy alone does not represent reliable arrhythmia classification.



## 8. Probability Calibration

Temperature Scaling was applied to the selected E1 model.

- Calibration data: validation split.
- Learned temperature: `1.409610`.
- Validation NLL before calibration: `0.474808`.
- Validation NLL after calibration: `0.443148`.

The fitted temperature is saved separately as:

`models/checkpoints/temperature_e1.pt`

The final DS2 calibrated evaluation reported:

| Metric | Result |
|---|---:|
| NLL | 0.447979 |
| ECE (15 bins) | 0.043839 |
| Brier Score | 0.180773 |

The DS2 test split was not used to fit the temperature.

## 9. Model Interpretability — 1D Grad-CAM

The project implements 1D Grad-CAM using the final residual block's main-branch convolution:

`model.stage4.conv2`

The generated heatmap contains 360 importance values corresponding to the input heartbeat.

Grad-CAM visualizations are overlaid on the ECG waveform to show which temporal regions influence a model prediction.

These visualizations are exploratory explanations, not proof of clinical relevance or model correctness.


### API Inference Performance

Local CPU benchmark (100 sequential HTTP requests):

| Metric | Latency |
|---|---:|
| Average | 10.19 ms |
| Median | 8.77 ms |
| P95 | 14.63 ms |
| Minimum | 7.37 ms |
| Maximum | 111.29 ms |

Environment: Local Windows machine, CPU inference.
This is a single-client benchmark, not a production load test.

## 10. Project Structure

```text
ecg-arrhythmia-pytorch/
│
├── configs/
│   └── config.yaml
│
├── data/
│   ├── raw/
│   └── processed/
│
├── src/
│   ├── data/
│   │   ├── download.py
│   │   ├── preprocess.py
│   │   └── dataset.py
│   │
│   ├── models/
│   │   ├── resnet1d.py
│   │   └── losses.py
│   │
│   ├── evaluation/
│   │   ├── metrics.py
│   │   ├── calibration.py
│   │   ├── calibrate_e1.py
│   │   ├── evaluate_e1_final.py
│   │   └── gradcam1d.py
│   │
│   └── train.py
│
├── api/
│   └── main.py
│
├── app/
│   └── streamlit_app.py
│
├── tests/
│   ├── test_model.py
│   ├── test_splits.py
│   └── test_api.py
│
├── models/
│   └── checkpoints/
│
├── requirements.txt
├── Dockerfile
└── README.md
```

Generated datasets and model checkpoints are stored locally and should not be committed to Git unless explicitly required.

## 11. Installation and Setup

### Prerequisites

- Python 3.10
- Git
- pip

### Clone the Repository

```bash
git clone https://github.com/gausul9365/ecg-arrhythmia-pytorch.git

cd ecg-arrhythmia-pytorch
```

### Create Virtual Environment

Windows PowerShell:

```powershell
python -m venv .venv

.venv\Scripts\Activate.ps1
```

### Install Dependencies

```powershell
python -m pip install -r requirements.txt
```

### Prepare Local Artifacts

The application requires:

- Processed dataset files in `data/processed/`.
- E1 model checkpoint in `models/checkpoints/`.
- E1 temperature file in `models/checkpoints/`.

These files are required locally for the corresponding evaluation and application workflows.

## 12. Running the Application

### Start FastAPI Backend

From the project root:

```bash
python -m uvicorn api.main:app --host 127.0.0.1 --port 8000 --reload
```

API documentation:

`http://127.0.0.1:8000/docs`

Health endpoint:

`http://127.0.0.1:8000/health`

### Start Streamlit Frontend

Open another terminal:

```bash
streamlit run app/streamlit_app.py
```

Open:

`http://localhost:8501`

### Supported Input

- Preloaded DS2 heartbeat samples.
- Uploaded `.npy` files.
- Uploaded `.csv` files.

Each input must contain exactly 360 finite ECG samples.

## 13. API Endpoints

### Health Check

`GET /health`

Returns the API health status, model availability and device.

### ECG Prediction

`POST /predict`

Example request:

```json
{
  "signal": [0.12, 0.15, 0.18]
}
```

The example above is abbreviated. The actual request must contain exactly 360 finite samples.

Example response structure:

```json
{
  "predicted_class": "N",
  "predicted_class_id": 0,
  "calibrated_probabilities": {
    "N": 0.90,
    "S": 0.02,
    "V": 0.05,
    "F": 0.02,
    "Q": 0.01
  },
  "gradcam": [],
  "inference_time_ms": 13.221
}
```

The probability values and latency above are illustrative. Actual values depend on the input and execution environment.

## 14. Automated Testing

Run the test suite:

```bash
python -m pytest -q
```

The current test suite contains 12 passing tests covering:

- Model behavior.
- Patient-disjoint data splitting.
- API health endpoint.
- Valid predictions.
- Invalid signal lengths.
- NaN and Infinity rejection.
- Probability outputs.
- Grad-CAM output validation.

Latest recorded result:

`12 passed, 2 warnings`

## 15. Limitations

The current implementation has several important limitations:

1. Low classification performance for S, F and Q classes.
2. Extremely limited Q-class training examples.
3. The model's performance requires further validation on independent datasets.
4. Grad-CAM visualizations do not establish clinical validity.
5. CPU latency depends on the hardware and request conditions.
6. The project is a research prototype and is not intended for clinical diagnosis.

## 16. Future Improvements

- Improve minority-class representation.
- Investigate class-specific error patterns.
- Evaluate additional imbalance-handling strategies.
- Validate on independent ECG datasets.
- Investigate calibration stability across datasets.
- Improve interpretability evaluation.
- Complete and verify Docker deployment.
- Explore model optimization for deployment.

## 17. License and Disclaimer

This project is developed for educational and research purposes.

It is not a substitute for professional medical evaluation, diagnosis or treatment.
