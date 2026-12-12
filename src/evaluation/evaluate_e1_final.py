
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from torch.utils.data import DataLoader, TensorDataset

from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.models.resnet1d import ResNet1D


# 1. PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.npz"

CHECKPOINT_PATH = (
    PROJECT_ROOT / "models" / "checkpoints"
    / "best_resnet1d_sqrt_weighted.pt"
)

TEMPERATURE_PATH = (
    PROJECT_ROOT / "models" / "checkpoints"
    / "temperature_e1.pt"
)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = len(CLASS_NAMES)


# 2. LOAD DS2

def load_test_data():

    data = np.load(TEST_PATH)

    X = torch.tensor(data["X"], dtype=torch.float32).unsqueeze(1)
    y = torch.tensor(data["y"], dtype=torch.long)
    record_ids = data["record_ids"]

    dataset = TensorDataset(X, y)

    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )

    return loader, record_ids


# 3. LOAD E1 MODEL AND TEMPERATURE

def load_model(device):

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model = ResNet1D(num_classes=NUM_CLASSES).to(device)

    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()

    temperature_data = torch.load(
        TEMPERATURE_PATH,
        map_location="cpu",
        weights_only=True,
    )

    temperature = float(temperature_data["temperature"])

    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError("Invalid E1 temperature.")

    print(f"Checkpoint: {CHECKPOINT_PATH.name}")
    print(f"Temperature file: {TEMPERATURE_PATH.name}")
    print(f"Best epoch: {checkpoint['epoch']}")
    print(f"Best validation Macro-F1: {checkpoint['best_val_macro_f1']:.6f}")
    print(f"E1 temperature: {temperature:.6f}")

    return model, temperature


# 4. COLLECT DS2 LOGITS

def collect_logits(model, loader, device):

    all_logits = []
    all_labels = []

    with torch.no_grad():

        for signals, labels in loader:

            signals = signals.to(device)

            logits = model(signals)

            all_logits.append(logits.cpu())
            all_labels.append(labels)

    logits = torch.cat(all_logits, dim=0).to(device)
    labels = torch.cat(all_labels, dim=0).to(device)

    return logits, labels


# 5. CALIBRATION METRICS

def calculate_ece(probabilities, labels, num_bins=15):

    confidences, predictions = probabilities.max(dim=1)
    accuracies = predictions.eq(labels).float()

    boundaries = torch.linspace(
        0, 1, num_bins + 1,
        device=probabilities.device,
    )

    ece = torch.tensor(0.0, device=probabilities.device)

    for i in range(num_bins):

        lower = boundaries[i]
        upper = boundaries[i + 1]

        if i == 0:
            mask = (confidences >= lower) & (confidences <= upper)
        else:
            mask = (confidences > lower) & (confidences <= upper)

        if mask.any():

            bin_accuracy = accuracies[mask].mean()
            bin_confidence = confidences[mask].mean()
            bin_weight = mask.float().mean()

            ece += bin_weight * torch.abs(
                bin_accuracy - bin_confidence
            )

    return ece.item()


def calculate_brier_score(probabilities, labels):

    targets = F.one_hot(
        labels,
        num_classes=NUM_CLASSES,
    ).float()

    return (
        (probabilities - targets).pow(2)
        .sum(dim=1)
        .mean()
        .item()
    )


# 6. FINAL EVALUATION

def evaluate(logits, labels, temperature):

    # Apply E1 temperature scaling
    calibrated_logits = logits / temperature

    probabilities = torch.softmax(
        calibrated_logits,
        dim=1,
    )

    predictions = probabilities.argmax(dim=1)

    y_true = labels.cpu().numpy()
    y_pred = predictions.cpu().numpy()
    y_prob = probabilities.cpu().numpy()

    # Overall classification metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            zero_division=0,
        )
    )

    macro_f1 = float(np.mean(f1))

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=np.arange(NUM_CLASSES),
    )

    # One-vs-rest average precision
    y_onehot = np.eye(NUM_CLASSES)[y_true]

    pr_auc = average_precision_score(
        y_onehot,
        y_prob,
        average=None,
    )

    # Calibration metrics
    nll = F.cross_entropy(
        calibrated_logits,
        labels,
    ).item()

    ece = calculate_ece(
        probabilities,
        labels,
        num_bins=15,
    )

    brier = calculate_brier_score(
        probabilities,
        labels,
    )

    # Results
    print("\n" + "=" * 70)
    print("FINAL E1 — HELD-OUT DS2 EVALUATION")
    print("=" * 70)

    print(f"\nTest samples: {len(y_true)}")
    print(f"Accuracy:    {accuracy:.6f}")
    print(f"Macro-F1:    {macro_f1:.6f}")

    print("\nPer-class metrics:")
    print("-" * 75)

    print(
        f"{'Class':<10}{'Precision':<12}"
        f"{'Recall':<12}{'F1':<12}"
        f"{'PR-AUC':<12}{'Support':<10}"
    )

    for i, name in enumerate(CLASS_NAMES):

        print(
            f"{name:<10}{precision[i]:<12.6f}"
            f"{recall[i]:<12.6f}{f1[i]:<12.6f}"
            f"{pr_auc[i]:<12.6f}{support[i]:<10}"
        )

    print("\nClassification report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=np.arange(NUM_CLASSES),
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("Confusion matrix:")
    print("Rows = Actual | Columns = Predicted")
    print(cm)

    print("\nActual class distribution:")
    print(dict(zip(
        CLASS_NAMES,
        np.bincount(y_true, minlength=NUM_CLASSES).tolist(),
    )))

    print("\nPredicted class distribution:")
    print(dict(zip(
        CLASS_NAMES,
        np.bincount(y_pred, minlength=NUM_CLASSES).tolist(),
    )))

    print("\nCalibration metrics (E1 temperature applied):")
    print(f"Temperature: {temperature:.6f}")
    print(f"NLL:         {nll:.6f}")
    print(f"ECE (15):    {ece:.6f}")
    print(f"Brier:       {brier:.6f}")

    print("\n" + "=" * 70)


# 7. MAIN

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    loader, record_ids = load_test_data()

    print("DS2 test samples:", len(loader.dataset))
    print("Unique DS2 records:", len(np.unique(record_ids)))

    model, temperature = load_model(device)

    logits, labels = collect_logits(
        model,
        loader,
        device,
    )

    print("DS2 logits shape:", tuple(logits.shape))
    print("DS2 labels shape:", tuple(labels.shape))

    evaluate(logits, labels, temperature)


if __name__ == "__main__":
    main()
