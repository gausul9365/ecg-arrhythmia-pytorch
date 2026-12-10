
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from torch.utils.data import DataLoader, TensorDataset

from src.models.resnet1d import ResNet1D


# --------------------------------------------------
# 1. Project paths
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.npz"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_resnet1d_weighted_ce.pt"
)

TEMPERATURE_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "temperature.pt"
)

RELIABILITY_PATH = PROJECT_ROOT / "reliability_diagram.png"


# --------------------------------------------------
# 2. Temperature Scaler
# --------------------------------------------------

class TemperatureScaler(nn.Module):

    def __init__(self, temperature=1.0):
        super().__init__()

        self.temperature = temperature

    def forward(self, logits):
        return logits / self.temperature


# --------------------------------------------------
# 3. Load DS2 test data
# --------------------------------------------------

def load_test_data():

    data = np.load(TEST_PATH)

    X = torch.tensor(
        data["X"],
        dtype=torch.float32
    ).unsqueeze(1)

    y = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False
    )

    return loader


# --------------------------------------------------
# 4. Collect test logits
# --------------------------------------------------

def collect_test_logits(model, loader, device):

    all_logits = []
    all_labels = []

    model.eval()

    with torch.no_grad():

        for signals, labels in loader:

            signals = signals.to(device)

            logits = model(signals)

            all_logits.append(logits.cpu())
            all_labels.append(labels)

    logits = torch.cat(all_logits, dim=0).to(device)
    labels = torch.cat(all_labels, dim=0).to(device)

    return logits, labels


# --------------------------------------------------
# 5. Expected Calibration Error (ECE)
# --------------------------------------------------

def calculate_ece(probabilities, labels, num_bins=15):

    confidences, predictions = torch.max(
        probabilities,
        dim=1
    )

    accuracies = predictions.eq(labels).float()

    bin_boundaries = torch.linspace(
        0,
        1,
        num_bins + 1,
        device=probabilities.device
    )

    ece = torch.tensor(
        0.0,
        device=probabilities.device
    )

    for i in range(num_bins):

        lower = bin_boundaries[i]
        upper = bin_boundaries[i + 1]

        if i == 0:
            mask = (
                (confidences >= lower)
                & (confidences <= upper)
            )
        else:
            mask = (
                (confidences > lower)
                & (confidences <= upper)
            )

        if mask.any():

            bin_accuracy = accuracies[mask].mean()
            bin_confidence = confidences[mask].mean()

            bin_weight = mask.float().mean()

            ece += bin_weight * torch.abs(
                bin_accuracy - bin_confidence
            )

    return ece.item()


# --------------------------------------------------
# 6. Multiclass Brier Score
# --------------------------------------------------

def calculate_brier_score(probabilities, labels):

    num_classes = probabilities.shape[1]

    true_labels = F.one_hot(
        labels,
        num_classes=num_classes
    ).float()

    squared_error = (
        probabilities - true_labels
    ) ** 2

    # Sum over classes, then average over samples.
    brier_score = squared_error.sum(dim=1).mean()

    return brier_score.item()


# --------------------------------------------------
# 7. Reliability Diagram
# --------------------------------------------------

def plot_reliability_diagram(
    probabilities_before,
    probabilities_after,
    labels,
    num_bins=15
):

    plt.figure(figsize=(8, 6))

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Perfect Calibration"
    )

    for probabilities, label in [
        (probabilities_before, "Before Calibration"),
        (probabilities_after, "After Calibration")
    ]:

        confidences, predictions = torch.max(
            probabilities,
            dim=1
        )

        accuracies = predictions.eq(labels).float()

        bin_boundaries = torch.linspace(
            0,
            1,
            num_bins + 1,
            device=probabilities.device
        )

        bin_confidences = []
        bin_accuracies = []

        for i in range(num_bins):

            lower = bin_boundaries[i]
            upper = bin_boundaries[i + 1]

            if i == 0:
                mask = (
                    (confidences >= lower)
                    & (confidences <= upper)
                )
            else:
                mask = (
                    (confidences > lower)
                    & (confidences <= upper)
                )

            if mask.any():

                bin_confidences.append(
                    confidences[mask].mean().item()
                )

                bin_accuracies.append(
                    accuracies[mask].mean().item()
                )

        plt.plot(
            bin_confidences,
            bin_accuracies,
            marker="o",
            label=label
        )

    plt.xlabel("Mean Predicted Confidence")
    plt.ylabel("Actual Accuracy")
    plt.title("Reliability Diagram - DS2 Test Set")

    plt.legend()
    plt.grid(True)
    plt.tight_layout()

    plt.savefig(
        RELIABILITY_PATH,
        dpi=300
    )

    plt.show()

    print(f"Reliability diagram saved: {RELIABILITY_PATH}")


# --------------------------------------------------
# 8. Main execution
# --------------------------------------------------

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    # Load selected Weighted CE model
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

    print(
        f"Loaded checkpoint: {CHECKPOINT_PATH.name}"
    )

    # Load previously learned temperature
    temperature_data = torch.load(
        TEMPERATURE_PATH,
        map_location="cpu",
        weights_only=True
    )

    temperature = float(
        temperature_data["temperature"]
    )

    print(f"Loaded temperature: {temperature:.6f}")

    # Load DS2 test data
    test_loader = load_test_data()

    # Collect test logits
    logits, labels = collect_test_logits(
        model,
        test_loader,
        device
    )

    print(f"Test logits shape: {logits.shape}")
    print(f"Test labels shape: {labels.shape}")

    # Before calibration: T = 1
    probabilities_before = torch.softmax(
        logits,
        dim=1
    )

    # After calibration: learned T
    scaler = TemperatureScaler(temperature)

    calibrated_logits = scaler(logits)

    probabilities_after = torch.softmax(
        calibrated_logits,
        dim=1
    )

    # Calculate metrics
    ece_before = calculate_ece(
        probabilities_before,
        labels,
        num_bins=15
    )

    ece_after = calculate_ece(
        probabilities_after,
        labels,
        num_bins=15
    )

    brier_before = calculate_brier_score(
        probabilities_before,
        labels
    )

    brier_after = calculate_brier_score(
        probabilities_after,
        labels
    )

    nll_before = F.cross_entropy(
        logits,
        labels
    ).item()

    nll_after = F.cross_entropy(
        calibrated_logits,
        labels
    ).item()

    # Display results
    print("\n========== DS2 CALIBRATION RESULTS ==========")

    print("\nBefore Temperature Scaling (T=1)")
    print(f"NLL:         {nll_before:.6f}")
    print(f"ECE (15):    {ece_before:.6f}")
    print(f"Brier Score: {brier_before:.6f}")

    print("\nAfter Temperature Scaling")
    print(f"Temperature: {temperature:.6f}")
    print(f"NLL:         {nll_after:.6f}")
    print(f"ECE (15):    {ece_after:.6f}")
    print(f"Brier Score: {brier_after:.6f}")

    print("\n========== METRIC COMPARISON ==========")

    print(f"ECE Change:   {ece_before - ece_after:+.6f}")
    print(f"Brier Change: {brier_before - brier_after:+.6f}")

    # Save reliability diagram
    plot_reliability_diagram(
        probabilities_before,
        probabilities_after,
        labels,
        num_bins=15
    )


if __name__ == "__main__":
    main()
