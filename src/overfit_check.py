
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import TensorDataset, DataLoader

from src.models.resnet1d import ResNet1D


def main():
    # Reproducibility
    torch.manual_seed(42)
    np.random.seed(42)

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print("=" * 45)
    print("RESNET1D OVERFITTING CHECK")
    print("=" * 45)
    print(f"Device: {device}")

    # Load training data only
    data = np.load("data/processed/train.npz")

    X = data["X"]
    y = data["y"]

    # Select 100 random training samples
    rng = np.random.default_rng(42)
    indices = rng.choice(len(X), size=100, replace=False)

    X_small = torch.tensor(
        X[indices], dtype=torch.float32
    ).unsqueeze(1)

    y_small = torch.tensor(
        y[indices], dtype=torch.long
    )

    print(f"\nSelected samples: {len(X_small)}")

    classes, counts = np.unique(
        y[indices], return_counts=True
    )

    print("Subset class distribution:")
    for class_id, count in zip(classes, counts):
        print(f"Class {class_id}: {count}")

    dataset = TensorDataset(X_small, y_small)

    loader = DataLoader(
        dataset,
        batch_size=25,
        shuffle=True
    )

    # Initialize model
    model = ResNet1D(num_classes=5).to(device)

    criterion = nn.CrossEntropyLoss()

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=0.005
    )

    epochs = 150

    print("\nStarting overfitting test...\n")

    for epoch in range(epochs):
        model.train()

        total_loss = 0.0

        for signals, labels in loader:
            signals = signals.to(device)
            labels = labels.to(device)

            optimizer.zero_grad()

            outputs = model(signals)
            loss = criterion(outputs, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        # Measure accuracy in evaluation mode
        model.eval()

        with torch.no_grad():
            signals = X_small.to(device)
            labels = y_small.to(device)

            outputs = model(signals)
            predictions = torch.argmax(outputs, dim=1)

            accuracy = (
                (predictions == labels).float().mean().item()
                * 100
            )

        average_loss = total_loss / len(loader)

        if (epoch + 1) % 10 == 0 or accuracy == 100:
            print(
                f"Epoch [{epoch + 1}/{epochs}] "
                f"| Loss: {average_loss:.4f} "
                f"| Accuracy: {accuracy:.2f}%"
            )

        # Stop early if all 100 samples are memorized
        if accuracy == 100:
            print("\nSUCCESS: Model memorized all 100 samples!")
            break

    print("\n" + "=" * 45)
    print(f"Final Accuracy: {accuracy:.2f}%")

    if accuracy >= 99:
        print("RESULT: OVERFITTING CHECK PASSED")
    else:
        print("RESULT: TARGET NOT REACHED")
        print("Further investigation may be needed.")

    print("=" * 45)


if __name__ == "__main__":
    main()
