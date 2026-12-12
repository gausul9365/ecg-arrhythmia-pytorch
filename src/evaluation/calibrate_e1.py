
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from src.models.resnet1d import ResNet1D


# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

VAL_PATH = PROJECT_ROOT / "data" / "processed" / "val.npz"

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


# 2. TEMPERATURE SCALER

class TemperatureScaler(nn.Module):

    def __init__(self):
        super().__init__()

        self.log_temperature = nn.Parameter(
            torch.zeros(1)
        )

    def forward(self, logits):
        temperature = torch.exp(self.log_temperature)
        return logits / temperature


# 3. LOAD VALIDATION DATA

def load_validation_data():

    data = np.load(VAL_PATH)

    X = torch.tensor(
        data["X"],
        dtype=torch.float32
    ).unsqueeze(1)

    y = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    dataset = TensorDataset(X, y)

    return DataLoader(
        dataset,
        batch_size=512,
        shuffle=False
    )


# 4. COLLECT VALIDATION LOGITS

def collect_validation_logits(model, loader, device):

    all_logits = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for signals, labels in loader:

            signals = signals.to(device)

            logits = model(signals)

            all_logits.append(logits.cpu())
            all_labels.append(labels)

    return (
        torch.cat(all_logits, dim=0).to(device),
        torch.cat(all_labels, dim=0).to(device)
    )


# 5. FIT TEMPERATURE

def fit_temperature(logits, labels):

    scaler = TemperatureScaler().to(logits.device)

    optimizer = torch.optim.LBFGS(
        [scaler.log_temperature],
        lr=0.01,
        max_iter=1000
    )

    def closure():

        optimizer.zero_grad()

        calibrated_logits = scaler(logits)

        loss = F.cross_entropy(
            calibrated_logits,
            labels
        )

        loss.backward()

        return loss

    optimizer.step(closure)

    return scaler


# 6. MAIN

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load E1 model
    model = ResNet1D(num_classes=5).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(f"Loaded E1 checkpoint: {CHECKPOINT_PATH.name}")

    # Load validation data only
    val_loader = load_validation_data()

    # Collect validation logits
    logits, labels = collect_validation_logits(
        model,
        val_loader,
        device
    )

    print(f"Validation logits: {logits.shape}")
    print(f"Validation labels: {labels.shape}")

    # Calculate original NLL
    nll_before = F.cross_entropy(
        logits,
        labels
    ).item()

    # Fit fresh temperature
    scaler = fit_temperature(
        logits,
        labels
    )

    temperature = torch.exp(
        scaler.log_temperature
    ).item()

    # Calculate calibrated NLL
    calibrated_logits = logits / temperature

    nll_after = F.cross_entropy(
        calibrated_logits,
        labels
    ).item()

    # Save E1 temperature separately
    torch.save(
        {
            "temperature": temperature,
            "experiment": "E1",
            "checkpoint": CHECKPOINT_PATH.name,
            "validation_nll_before": nll_before,
            "validation_nll_after": nll_after
        },
        TEMPERATURE_PATH
    )

    print("\n========== E1 CALIBRATION RESULTS ==========")

    print(f"Temperature: {temperature:.6f}")
    print(f"Validation NLL before: {nll_before:.6f}")
    print(f"Validation NLL after:  {nll_after:.6f}")

    print(f"\nSaved temperature: {TEMPERATURE_PATH}")

    if temperature <= 0:
        raise RuntimeError("Invalid temperature.")

    if nll_after > nll_before:
        print("\nWARNING: Calibration increased validation NLL.")
    else:
        print("\nCalibration reduced validation NLL.")


if __name__ == "__main__":
    main()
