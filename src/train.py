import math
from pathlib import Path
import random

import numpy as np
import torch
import torch.nn as nn

from torch.utils.data import TensorDataset, DataLoader
from sklearn.metrics import f1_score, classification_report

import yaml

from src.models.resnet1d import ResNet1D
from src.models.losses import compute_class_weights, FocalLoss


# PROJECT PATHS

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data" / "processed"

CHECKPOINT_DIR = PROJECT_ROOT / "models" / "checkpoints"
CHECKPOINT_PATH = (
    CHECKPOINT_DIR / "best_resnet1d_inverse_augmented.pt"
)



def augment_ecg_batch(signals, labels, probability=0.5):
    """
    Apply mild ECG augmentation to S and F beats only.

    signals: (batch, 1, 360)
    labels:  (batch,)

    Class mapping:
        S = 1
        F = 3
    """

    augmented = signals.clone()

    # Only S and F samples are eligible.
    eligible_mask = (labels == 1) | (labels == 3)

    # Select eligible samples with the given probability.
    selected_mask = (
        eligible_mask &
        (torch.rand(labels.shape, device=labels.device) < probability)
    )

    if not selected_mask.any():
        return augmented

    selected = augmented[selected_mask]

    # 1. Gaussian noise
    noise = torch.randn_like(selected) * 0.01
    selected = selected + noise

    # 2. Mild baseline wander
    batch_size = selected.shape[0]
    signal_length = selected.shape[-1]

    time = torch.linspace(
        0,
        1,
        signal_length,
        device=selected.device,
        dtype=selected.dtype
    ).view(1, 1, -1)

    frequency = torch.rand(
        batch_size, 1, 1, device=selected.device
    ) * 0.5 + 0.1

    phase = torch.rand(
        batch_size, 1, 1, device=selected.device
    ) * (2 * math.pi)

    amplitude = torch.rand(
        batch_size, 1, 1, device=selected.device
    ) * 0.02 + 0.01

    wander = amplitude * torch.sin(
        2 * math.pi * frequency * time + phase
    )

    selected = selected + wander

    augmented[selected_mask] = selected

    return augmented



# CONFIGURATION

def load_config():
    with open(CONFIG_PATH, "r") as file:
        return yaml.safe_load(file)


# REPRODUCIBILITY

def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# DATA LOADING

def load_dataset(file_path):
    data = np.load(file_path)

    X = torch.tensor(
        data["X"],
        dtype=torch.float32
    ).unsqueeze(1)

    y = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    return TensorDataset(X, y), y


def create_dataloaders(config):
    train_dataset, train_labels = load_dataset(
        DATA_DIR / "train.npz"
    )

    val_dataset, _ = load_dataset(
        DATA_DIR / "val.npz"
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config["batch_size"],
        shuffle=True,
        num_workers=0
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=config["batch_size"],
        shuffle=False,
        num_workers=0
    )

    return train_loader, val_loader, train_labels


# LOSS FUNCTION

def create_loss_function(config, train_labels, device):
    weight_strategy = config.get(
    "class_weight_strategy", "sqrt"
    )

    class_weights = compute_class_weights(
        train_labels,
        num_classes=5,
        strategy=weight_strategy
    ).to(device)

    print(f"Class weight strategy: {weight_strategy}")

    loss_type = config.get("loss", "weighted_ce").lower()

    if loss_type == "weighted_ce":
        criterion = nn.CrossEntropyLoss(
            weight=class_weights
        )

    elif loss_type == "focal":
        criterion = FocalLoss(
            alpha=class_weights,
            gamma=config.get("focal_gamma", 2.0)
        ).to(device)

    else:
        raise ValueError(
            f"Unsupported loss type: {loss_type}"
        )

    print(f"Loss function: {loss_type}")
    print("Class weights:", class_weights.cpu().tolist())

    return criterion


# TRAINING


def train_one_epoch(
    model,
    loader,
    criterion,
    optimizer,
    device
):
    model.train()

    running_loss = 0.0

    for signals, labels in loader:

        # Move batch to selected device
        signals = signals.to(device)
        labels = labels.to(device)

        # E2: Augment only eligible training beats (S and F)
        signals = augment_ecg_batch(
            signals,
            labels,
            probability=0.5
        )

        # Reset gradients
        optimizer.zero_grad()

        # Forward pass
        outputs = model(signals)

        # Calculate loss
        loss = criterion(outputs, labels)

        # Backpropagation
        loss.backward()

        # Prevent excessively large gradients
        torch.nn.utils.clip_grad_norm_(
            model.parameters(),
            max_norm=1.0
        )

        # Update model parameters
        optimizer.step()

        running_loss += loss.item()

    return running_loss / len(loader)



# VALIDATION

def validate(
    model,
    loader,
    criterion,
    device
):
    model.eval()

    running_loss = 0.0

    all_predictions = []
    all_labels = []

    with torch.no_grad():
        for signals, labels in loader:
            signals = signals.to(device)
            labels = labels.to(device)

            outputs = model(signals)

            loss = criterion(outputs, labels)

            running_loss += loss.item()

            predictions = torch.argmax(
                outputs,
                dim=1
            )

            all_predictions.extend(
                predictions.cpu().numpy()
            )

            all_labels.extend(
                labels.cpu().numpy()
            )

    average_loss = running_loss / len(loader)

    macro_f1 = f1_score(
        all_labels,
        all_predictions,
        average="macro",
        zero_division=0
    )

    per_class_f1 = f1_score(
        all_labels,
        all_predictions,
        labels=[0, 1, 2, 3, 4],
        average=None,
        zero_division=0
    )

    accuracy = (
        np.array(all_predictions) ==
        np.array(all_labels)
    ).mean() * 100

    return (
        average_loss,
        accuracy,
        macro_f1,
        per_class_f1,
        all_labels,
        all_predictions
    )


# MAIN TRAINING PIPELINE

def main():
    config = load_config()

    set_seed(config["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 55)
    print("ECG ARRHYTHMIA RESNET1D TRAINING")
    print("=" * 55)

    print(f"Device: {device}")

    train_loader, val_loader, train_labels = (
        create_dataloaders(config)
    )

    model = ResNet1D(num_classes=5).to(device)

    criterion = create_loss_function(
        config,
        train_labels,
        device
    )

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config["lr"]
    )

    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=config["epochs"]
    )

    epochs = config["epochs"]

    patience = config.get(
        "early_stopping_patience",
        7
    )

    best_macro_f1 = -1.0
    epochs_without_improvement = 0

    CHECKPOINT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    print("\nStarting training...\n")

    for epoch in range(epochs):

        train_loss = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        (
            val_loss,
            val_accuracy,
            val_macro_f1,
            per_class_f1,
            _,
            _
        ) = validate(
            model,
            val_loader,
            criterion,
            device
        )

        current_lr = optimizer.param_groups[0]["lr"]

        print(f"\nEpoch [{epoch + 1}/{epochs}]")
        print(f"Learning Rate: {current_lr:.7f}")
        print(f"Train Loss: {train_loss:.4f}")
        print(f"Validation Loss: {val_loss:.4f}")
        print(f"Validation Accuracy: {val_accuracy:.2f}%")
        print(f"Validation Macro-F1: {val_macro_f1:.4f}")

        print("Per-class F1:")
        for class_id, score in enumerate(per_class_f1):
            print(f"  Class {class_id}: {score:.4f}")

        # Save best model using validation Macro-F1
        if val_macro_f1 > best_macro_f1:
            best_macro_f1 = val_macro_f1
            epochs_without_improvement = 0

            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": model.state_dict(),
                    "optimizer_state_dict": optimizer.state_dict(),
                    "best_val_macro_f1": best_macro_f1,
                    "config": config
                },
                CHECKPOINT_PATH
            )

            print("Best checkpoint saved!")

        else:
            epochs_without_improvement += 1

        scheduler.step()

        # Early stopping
        if epochs_without_improvement >= patience:
            print("\nEarly stopping triggered.")
            break

    print("\n" + "=" * 55)
    print("TRAINING COMPLETED")
    print("=" * 55)

    print(f"Best Validation Macro-F1: {best_macro_f1:.4f}")
    print(f"Checkpoint: {CHECKPOINT_PATH}")

    # Report the final validation classification metrics
    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    (
        _,
        _,
        _,
        _,
        final_labels,
        final_predictions
    ) = validate(
        model,
        val_loader,
        criterion,
        device
    )

    print("\nBest checkpoint validation report:\n")

    print(
        classification_report(
            final_labels,
            final_predictions,
            labels=[0, 1, 2, 3, 4],
            target_names=["N", "S", "V", "F", "Q"],
            zero_division=0
        )
    )


if __name__ == "__main__":
    main()



























# from pathlib import Path

# import numpy as np
# import torch
# import torch.nn as nn
# import yaml

# from torch.utils.data import DataLoader

# from src.data.dataset import ECGDataset


# # 1. Project configuration

# PROJECT_ROOT = Path(__file__).resolve().parents[1]

# CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
# DATA_DIR = PROJECT_ROOT / "data" / "processed"


# def load_config():
#     with open(CONFIG_PATH, "r", encoding="utf-8") as file:
#         return yaml.safe_load(file)


# # 2. Reproducibility

# def set_seed(seed):
#     torch.manual_seed(seed)
#     np.random.seed(seed)

#     if torch.cuda.is_available():
#         torch.cuda.manual_seed_all(seed)


# # 3. Simple two-layer 1D CNN

# class BaselineCNN(nn.Module):

#     def __init__(self, num_classes=5):
#         super().__init__()

#         self.features = nn.Sequential(

#             # First convolutional layer
#             nn.Conv1d(
#                 in_channels=1,
#                 out_channels=16,
#                 kernel_size=7,
#                 padding=3
#             ),
#             nn.ReLU(),
#             nn.MaxPool1d(kernel_size=2),

#             # Second convolutional layer
#             nn.Conv1d(
#                 in_channels=16,
#                 out_channels=32,
#                 kernel_size=5,
#                 padding=2
#             ),
#             nn.ReLU(),

#             # Reduce temporal dimension
#             nn.AdaptiveAvgPool1d(1)
#         )

#         self.classifier = nn.Linear(
#             in_features=32,
#             out_features=num_classes
#         )

#     def forward(self, x):

#         x = self.features(x)

#         x = torch.flatten(x, start_dim=1)

#         x = self.classifier(x)

#         return x


# # 4. Load processed datasets

# def load_dataloaders(config):

#     train_data = np.load(DATA_DIR / "train.npz")
#     val_data = np.load(DATA_DIR / "val.npz")

#     train_dataset = ECGDataset(
#         train_data["X"],
#         train_data["y"]
#     )

#     val_dataset = ECGDataset(
#         val_data["X"],
#         val_data["y"]
#     )

#     train_loader = DataLoader(
#         train_dataset,
#         batch_size=config["batch_size"],
#         shuffle=True,
#         num_workers=0
#     )

#     val_loader = DataLoader(
#         val_dataset,
#         batch_size=config["batch_size"],
#         shuffle=False,
#         num_workers=0
#     )

#     return train_loader, val_loader


# # 5. Training for one epoch

# def train_one_epoch(
#     model,
#     train_loader,
#     criterion,
#     optimizer,
#     device
# ):

#     model.train()

#     total_loss = 0.0
#     correct = 0
#     total = 0

#     for ecg, labels in train_loader:

#         ecg = ecg.to(device)
#         labels = labels.to(device)

#         optimizer.zero_grad()

#         outputs = model(ecg)

#         loss = criterion(outputs, labels)

#         loss.backward()

#         optimizer.step()

#         total_loss += loss.item() * labels.size(0)

#         predictions = outputs.argmax(dim=1)

#         correct += (predictions == labels).sum().item()
#         total += labels.size(0)

#     epoch_loss = total_loss / total
#     epoch_accuracy = correct / total

#     return epoch_loss, epoch_accuracy


# # 6. Validation

# def evaluate(
#     model,
#     val_loader,
#     criterion,
#     device
# ):

#     model.eval()

#     total_loss = 0.0
#     correct = 0
#     total = 0

#     with torch.no_grad():

#         for ecg, labels in val_loader:

#             ecg = ecg.to(device)
#             labels = labels.to(device)

#             outputs = model(ecg)

#             loss = criterion(outputs, labels)

#             total_loss += loss.item() * labels.size(0)

#             predictions = outputs.argmax(dim=1)

#             correct += (predictions == labels).sum().item()
#             total += labels.size(0)

#     val_loss = total_loss / total
#     val_accuracy = correct / total

#     return val_loss, val_accuracy


# # 7. Main training pipeline

# def main():

#     config = load_config()

#     set_seed(config["seed"])

#     device = torch.device(
#         "cuda" if torch.cuda.is_available() else "cpu"
#     )

#     print("====================================")
#     print("ECG BASELINE CNN TRAINING")
#     print("====================================")

#     print("Device:", device)

#     train_loader, val_loader = load_dataloaders(config)

#     model = BaselineCNN(num_classes=5).to(device)

#     criterion = nn.CrossEntropyLoss()

#     optimizer = torch.optim.Adam(
#         model.parameters(),
#         lr=config["lr"]
#     )

#     epochs = 5

#     print("\nTraining started...")
#     print("Epochs:", epochs)

#     for epoch in range(epochs):

#         train_loss, train_accuracy = train_one_epoch(
#             model,
#             train_loader,
#             criterion,
#             optimizer,
#             device
#         )

#         val_loss, val_accuracy = evaluate(
#             model,
#             val_loader,
#             criterion,
#             device
#         )

#         print(
#             f"\nEpoch [{epoch + 1}/{epochs}]"
#         )

#         print(
#             f"Train Loss: {train_loss:.4f} | "
#             f"Train Accuracy: {train_accuracy * 100:.2f}%"
#         )

#         print(
#             f"Validation Loss: {val_loss:.4f} | "
#             f"Validation Accuracy: {val_accuracy * 100:.2f}%"
#         )

#     print("\n====================================")
#     print("BASELINE TRAINING COMPLETED")
#     print("====================================")


# if __name__ == "__main__":
#     main()



# # ====================================
# # ECG BASELINE CNN TRAINING
# # ====================================



# # Device: cpu

# # Training started...
# # Epochs: 5

# # Epoch [1/5]
# # Train Loss: 0.5167 | Train Accuracy: 90.62%
# # Validation Loss: 0.4625 | Validation Accuracy: 87.23%

# # Epoch [2/5]
# # Train Loss: 0.3407 | Train Accuracy: 90.62%
# # Validation Loss: 0.3867 | Validation Accuracy: 87.68%

# # Epoch [3/5]
# # Train Loss: 0.2644 | Train Accuracy: 93.32%
# # Validation Loss: 0.4574 | Validation Accuracy: 82.91%

# # Epoch [4/5]
# # Train Loss: 0.2356 | Train Accuracy: 94.52%
# # Validation Loss: 0.4558 | Validation Accuracy: 83.70%

# # Epoch [5/5]
# # Train Loss: 0.2200 | Train Accuracy: 94.65%
# # Validation Loss: 0.5090 | Validation Accuracy: 82.00%

# # ====================================
# # BASELINE TRAINING COMPLETED
# # ====================================