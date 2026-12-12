import matplotlib.pyplot as plt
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


def plot_reliability_diagram(logits, labels, temperature, save_path):

    # Probabilities before calibration
    probs_before = torch.softmax(logits, dim=1)

    # Probabilities after calibration
    probs_after = torch.softmax(logits / temperature, dim=1)

    def calculate_bins(probs, labels, n_bins=15):

        confidences, predictions = torch.max(probs, dim=1)
        accuracies = predictions.eq(labels)

        bin_edges = torch.linspace(
            0, 1, n_bins + 1, device=probs.device
        )

        bin_confidence = []
        bin_accuracy = []

        for i in range(n_bins):

            mask = (
                (confidences > bin_edges[i]) &
                (confidences <= bin_edges[i + 1])
            )

            if mask.any():
                bin_confidence.append(
                    confidences[mask].mean().item()
                )
                bin_accuracy.append(
                    accuracies[mask].float().mean().item()
                )

        return bin_confidence, bin_accuracy

    conf_before, acc_before = calculate_bins(probs_before, labels)
    conf_after, acc_after = calculate_bins(probs_after, labels)

    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1], [0, 1],
        linestyle="--",
        label="Perfect calibration"
    )

    plt.plot(
        conf_before, acc_before,
        marker="o",
        label="Before temperature scaling"
    )

    plt.plot(
        conf_after, acc_after,
        marker="o",
        label="After temperature scaling"
    )

    plt.xlabel("Mean confidence")
    plt.ylabel("Accuracy")
    plt.title("E1 Validation Reliability Diagram")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    save_path.parent.mkdir(parents=True, exist_ok=True)
    plt.savefig(save_path, dpi=300)
    plt.close()

    print(f"Reliability diagram saved: {save_path}")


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

    RELIABILITY_PATH = (
    PROJECT_ROOT
    / "docs"
    / "images"
    / "reliability_diagram_e1.png"
    )

    plot_reliability_diagram(
    logits,
    labels,
    temperature,
    RELIABILITY_PATH
    )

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
