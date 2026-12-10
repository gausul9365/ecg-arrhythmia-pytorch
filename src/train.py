
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import yaml

from torch.utils.data import DataLoader

from src.data.dataset import ECGDataset


# 1. Project configuration

PROJECT_ROOT = Path(__file__).resolve().parents[1]

CONFIG_PATH = PROJECT_ROOT / "configs" / "config.yaml"
DATA_DIR = PROJECT_ROOT / "data" / "processed"


def load_config():
    with open(CONFIG_PATH, "r", encoding="utf-8") as file:
        return yaml.safe_load(file)


# 2. Reproducibility

def set_seed(seed):
    torch.manual_seed(seed)
    np.random.seed(seed)

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 3. Simple two-layer 1D CNN

class BaselineCNN(nn.Module):

    def __init__(self, num_classes=5):
        super().__init__()

        self.features = nn.Sequential(

            # First convolutional layer
            nn.Conv1d(
                in_channels=1,
                out_channels=16,
                kernel_size=7,
                padding=3
            ),
            nn.ReLU(),
            nn.MaxPool1d(kernel_size=2),

            # Second convolutional layer
            nn.Conv1d(
                in_channels=16,
                out_channels=32,
                kernel_size=5,
                padding=2
            ),
            nn.ReLU(),

            # Reduce temporal dimension
            nn.AdaptiveAvgPool1d(1)
        )

        self.classifier = nn.Linear(
            in_features=32,
            out_features=num_classes
        )

    def forward(self, x):

        x = self.features(x)

        x = torch.flatten(x, start_dim=1)

        x = self.classifier(x)

        return x


# 4. Load processed datasets

def load_dataloaders(config):

    train_data = np.load(DATA_DIR / "train.npz")
    val_data = np.load(DATA_DIR / "val.npz")

    train_dataset = ECGDataset(
        train_data["X"],
        train_data["y"]
    )

    val_dataset = ECGDataset(
        val_data["X"],
        val_data["y"]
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

    return train_loader, val_loader


# 5. Training for one epoch

def train_one_epoch(
    model,
    train_loader,
    criterion,
    optimizer,
    device
):

    model.train()

    total_loss = 0.0
    correct = 0
    total = 0

    for ecg, labels in train_loader:

        ecg = ecg.to(device)
        labels = labels.to(device)

        optimizer.zero_grad()

        outputs = model(ecg)

        loss = criterion(outputs, labels)

        loss.backward()

        optimizer.step()

        total_loss += loss.item() * labels.size(0)

        predictions = outputs.argmax(dim=1)

        correct += (predictions == labels).sum().item()
        total += labels.size(0)

    epoch_loss = total_loss / total
    epoch_accuracy = correct / total

    return epoch_loss, epoch_accuracy


# 6. Validation

def evaluate(
    model,
    val_loader,
    criterion,
    device
):

    model.eval()

    total_loss = 0.0
    correct = 0
    total = 0

    with torch.no_grad():

        for ecg, labels in val_loader:

            ecg = ecg.to(device)
            labels = labels.to(device)

            outputs = model(ecg)

            loss = criterion(outputs, labels)

            total_loss += loss.item() * labels.size(0)

            predictions = outputs.argmax(dim=1)

            correct += (predictions == labels).sum().item()
            total += labels.size(0)

    val_loss = total_loss / total
    val_accuracy = correct / total

    return val_loss, val_accuracy


# 7. Main training pipeline

def main():

    config = load_config()

    set_seed(config["seed"])

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("====================================")
    print("ECG BASELINE CNN TRAINING")
    print("====================================")

    print("Device:", device)

    train_loader, val_loader = load_dataloaders(config)

    model = BaselineCNN(num_classes=5).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=config["lr"]
    )

    epochs = 5

    print("\nTraining started...")
    print("Epochs:", epochs)

    for epoch in range(epochs):

        train_loss, train_accuracy = train_one_epoch(
            model,
            train_loader,
            criterion,
            optimizer,
            device
        )

        val_loss, val_accuracy = evaluate(
            model,
            val_loader,
            criterion,
            device
        )

        print(
            f"\nEpoch [{epoch + 1}/{epochs}]"
        )

        print(
            f"Train Loss: {train_loss:.4f} | "
            f"Train Accuracy: {train_accuracy * 100:.2f}%"
        )

        print(
            f"Validation Loss: {val_loss:.4f} | "
            f"Validation Accuracy: {val_accuracy * 100:.2f}%"
        )

    print("\n====================================")
    print("BASELINE TRAINING COMPLETED")
    print("====================================")


if __name__ == "__main__":
    main()



# ====================================
# ECG BASELINE CNN TRAINING
# ====================================



# Device: cpu

# Training started...
# Epochs: 5

# Epoch [1/5]
# Train Loss: 0.5167 | Train Accuracy: 90.62%
# Validation Loss: 0.4625 | Validation Accuracy: 87.23%

# Epoch [2/5]
# Train Loss: 0.3407 | Train Accuracy: 90.62%
# Validation Loss: 0.3867 | Validation Accuracy: 87.68%

# Epoch [3/5]
# Train Loss: 0.2644 | Train Accuracy: 93.32%
# Validation Loss: 0.4574 | Validation Accuracy: 82.91%

# Epoch [4/5]
# Train Loss: 0.2356 | Train Accuracy: 94.52%
# Validation Loss: 0.4558 | Validation Accuracy: 83.70%

# Epoch [5/5]
# Train Loss: 0.2200 | Train Accuracy: 94.65%
# Validation Loss: 0.5090 | Validation Accuracy: 82.00%

# ====================================
# BASELINE TRAINING COMPLETED
# ====================================