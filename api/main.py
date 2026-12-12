
from contextlib import asynccontextmanager
from pathlib import Path
import time

import numpy as np
import torch
import torch.nn.functional as F

from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field

from src.models.resnet1d import ResNet1D
from src.evaluation.gradcam1d import GradCAM1D


# 1. Project configuration
PROJECT_ROOT = Path(__file__).resolve().parents[1]

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_resnet1d_sqrt_weighted.pt"
)

TEMPERATURE_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "temperature_e1.pt"
)

DEVICE = torch.device("cpu")

CLASS_NAMES = {
    0: "N",
    1: "S",
    2: "V",
    3: "F",
    4: "Q"
}


# 2. Request schema

class ECGRequest(BaseModel):

    signal: list[float] = Field(
        ...,
        min_length=360,
        max_length=360,
        description="Exactly 360 ECG samples"
    )


# 3. Load model and temperature at startup

@asynccontextmanager
async def lifespan(app: FastAPI):

    print("Loading ECG Arrhythmia Classifier...")

    if not CHECKPOINT_PATH.exists():
        raise FileNotFoundError(
            f"Model checkpoint not found: {CHECKPOINT_PATH}"
        )

    if not TEMPERATURE_PATH.exists():
        raise FileNotFoundError(
            f"Temperature file not found: {TEMPERATURE_PATH}"
        )

    # Load trained ResNet
    model = ResNet1D(num_classes=5).to(DEVICE)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=DEVICE,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    # Load learned temperature
    temperature_data = torch.load(
        TEMPERATURE_PATH,
        map_location="cpu",
        weights_only=True
    )

    temperature = float(
        temperature_data["temperature"]
    )

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid temperature value.")

    # Initialize Grad-CAM
    gradcam = GradCAM1D(model)

    # Store loaded objects in application state
    app.state.model = model
    app.state.temperature = temperature
    app.state.gradcam = gradcam

    print("Model loaded successfully.")
    print(f"Device: {DEVICE}")
    print(f"Temperature: {temperature:.6f}")

    yield

    # Cleanup
    gradcam.remove_hooks()

    print("ECG API shutting down.")


app = FastAPI(
    title="ECG Arrhythmia Classifier API",
    description=(
        "Patient-aware ECG arrhythmia classification "
        "with calibrated probabilities and 1D Grad-CAM."
    ),
    version="1.0.0",
    lifespan=lifespan
)


# 4. ECG normalization

def normalize_signal(signal):

    signal = np.asarray(
        signal,
        dtype=np.float32
    )

    mean = signal.mean()
    std = signal.std()

    normalized = (
        signal - mean
    ) / (std + 1e-8)

    return normalized.astype(np.float32)


# 5. Health endpoint

@app.get("/health")
def health_check():

    return {
        "status": "healthy",
        "model_loaded": hasattr(app.state, "model"),
        "device": str(DEVICE)
    }


# 6. Prediction endpoint

@app.post("/predict")
def predict(request: ECGRequest):

    if not np.isfinite(request.signal).all():
        raise HTTPException(
            status_code=422,
            detail="ECG signal must contain only finite values."
        )

    start_time = time.perf_counter()

    try:

        # Normalize ECG signal
        normalized_signal = normalize_signal(
            request.signal
        )

        # Convert to tensor: [batch, channel, samples]
        signal_tensor = torch.from_numpy(
            normalized_signal
        ).unsqueeze(0).unsqueeze(0)

        # Model inference
        with torch.no_grad():

            logits = app.state.model(
                signal_tensor
            )

            calibrated_logits = (
                logits / app.state.temperature
            )

            probabilities = F.softmax(
                calibrated_logits,
                dim=1
            )

            predicted_class = int(
                probabilities.argmax(dim=1).item()
            )

        # Generate Grad-CAM for predicted class
        heatmap, _, _ = app.state.gradcam.generate(
            signal_tensor,
            target_class=predicted_class
        )

        inference_time = (
            time.perf_counter() - start_time
        ) * 1000

        # Convert probabilities to JSON-friendly format
        calibrated_probabilities = {
            CLASS_NAMES[i]: float(probabilities[0, i].item())
            for i in range(5)
        }

        return {
            "predicted_class": CLASS_NAMES[predicted_class],
            "predicted_class_id": predicted_class,
            "calibrated_probabilities": calibrated_probabilities,
            "gradcam": heatmap.tolist(),
            "inference_time_ms": round(inference_time, 3)
        }

    except HTTPException:
        raise

    except Exception as error:

        raise HTTPException(
            status_code=500,
            detail=f"Prediction failed: {str(error)}"
        ) from error
