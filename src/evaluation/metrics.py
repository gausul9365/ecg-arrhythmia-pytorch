
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader, TensorDataset
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    precision_recall_fscore_support,
)

from src.models.resnet1d import ResNet1D


PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.npz"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_resnet1d_weighted_ce.pt"
)

CLASS_NAMES = ["N", "S", "V", "F", "Q"]
NUM_CLASSES = len(CLASS_NAMES)


def load_test_data():
    data = np.load(TEST_PATH)

    X_test = torch.tensor(data["X"], dtype=torch.float32)
    y_test = torch.tensor(data["y"], dtype=torch.long)

    record_ids = data["record_ids"]

    dataset = TensorDataset(X_test.unsqueeze(1), y_test)

    return dataset, record_ids


def load_model(device):
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False,
    )

    model = ResNet1D(num_classes=NUM_CLASSES)

    model.load_state_dict(checkpoint["model_state_dict"])

    model.to(device)
    model.eval()

    print(f"Loaded checkpoint: {CHECKPOINT_PATH.name}")
    print(f"Best training epoch: {checkpoint['epoch']}")
    print(
        "Best validation Macro-F1:",
        round(checkpoint["best_val_macro_f1"], 4),
    )

    return model


def predict(model, dataset, device):
    loader = DataLoader(
        dataset,
        batch_size=512,
        shuffle=False,
        num_workers=0,
    )

    all_predictions = []
    all_probabilities = []
    all_targets = []

    with torch.no_grad():
        for signals, labels in loader:

            signals = signals.to(device)

            logits = model(signals)

            probabilities = torch.softmax(logits, dim=1)

            predictions = torch.argmax(logits, dim=1)

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_probabilities.extend(
                probabilities.cpu().numpy()
            )

            all_targets.extend(labels.numpy())

    return (
        np.array(all_targets),
        np.array(all_predictions),
        np.array(all_probabilities),
    )


def evaluate(y_true, y_pred, y_prob):

    labels = np.arange(NUM_CLASSES)

    # Overall metrics
    accuracy = accuracy_score(y_true, y_pred)

    precision, recall, f1, support = (
        precision_recall_fscore_support(
            y_true,
            y_pred,
            labels=labels,
            zero_division=0,
        )
    )

    macro_f1 = np.mean(f1)

    # Confusion matrix
    cm = confusion_matrix(
        y_true,
        y_pred,
        labels=labels,
    )

    # One-vs-rest PR-AUC / Average Precision
    y_true_onehot = np.eye(NUM_CLASSES)[y_true]

    pr_auc = average_precision_score(
        y_true_onehot,
        y_prob,
        average=None,
    )

    print("\n" + "=" * 60)
    print("HELD-OUT DS2 TEST RESULTS")
    print("=" * 60)

    print(f"\nTest samples: {len(y_true)}")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Macro-F1: {macro_f1:.4f}")

    print("\nPer-class metrics:")
    print("-" * 75)

    print(
        f"{'Class':<10}"
        f"{'Precision':<12}"
        f"{'Recall':<12}"
        f"{'F1':<12}"
        f"{'PR-AUC':<12}"
        f"{'Support':<10}"
    )

    for i, name in enumerate(CLASS_NAMES):
        print(
            f"{name:<10}"
            f"{precision[i]:<12.4f}"
            f"{recall[i]:<12.4f}"
            f"{f1[i]:<12.4f}"
            f"{pr_auc[i]:<12.4f}"
            f"{support[i]:<10}"
        )

    print("\nClassification Report:")
    print(
        classification_report(
            y_true,
            y_pred,
            labels=labels,
            target_names=CLASS_NAMES,
            zero_division=0,
        )
    )

    print("Confusion Matrix:")
    print("Rows = Actual | Columns = Predicted")
    print("\n", cm)

    print("\n" + "=" * 60)


def main():

    print("=" * 60)
    print("ECG ARRHYTHMIA — DS2 FINAL EVALUATION")
    print("=" * 60)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("Device:", device)

    dataset, record_ids = load_test_data()

    print("Test dataset size:", len(dataset))
    print("Unique test records:", len(np.unique(record_ids)))

    model = load_model(device)

    y_true, y_pred, y_prob = predict(
        model,
        dataset,
        device,
    )

    evaluate(y_true, y_pred, y_prob)


if __name__ == "__main__":
    main()
