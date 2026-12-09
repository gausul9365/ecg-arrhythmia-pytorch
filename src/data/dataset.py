
import numpy as np
import torch

from torch.utils.data import Dataset


class ECGDataset(Dataset):
    """
    Custom PyTorch Dataset for ECG heartbeat classification.

    Expected input:
        X: NumPy array of shape (N, 360)
        y: NumPy array of shape (N,)

    Returns:
        ECG tensor: shape (1, 360), dtype float32
        Label tensor: scalar, dtype int64
    """

    def __init__(self, X, y):

        # Convert inputs into NumPy arrays
        X = np.asarray(X, dtype=np.float32)
        y = np.asarray(y, dtype=np.int64)

        # Validate input dimensions
        if X.ndim != 2:
            raise ValueError(
                f"Expected X to have 2 dimensions, got {X.ndim}"
            )

        if y.ndim != 1:
            raise ValueError(
                f"Expected y to have 1 dimension, got {y.ndim}"
            )

        if len(X) != len(y):
            raise ValueError(
                "Number of ECG samples and labels must match."
            )

        if X.shape[1] != 360:
            raise ValueError(
                f"Expected 360 samples per heartbeat, got {X.shape[1]}"
            )

        if not np.all(np.isfinite(X)):
            raise ValueError(
                "ECG data contains NaN or infinite values."
            )

        if np.any((y < 0) | (y > 4)):
            raise ValueError(
                "Labels must be between 0 and 4."
            )

        # Convert NumPy arrays into PyTorch tensors
        self.X = torch.from_numpy(X)
        self.y = torch.from_numpy(y)

    def __len__(self):
        """Return total number of heartbeat samples."""
        return len(self.X)

    def __getitem__(self, index):
        """Return one ECG heartbeat and its label."""

        ecg = self.X[index]

        # Add channel dimension: (360,) -> (1, 360)
        ecg = ecg.unsqueeze(0)

        label = self.y[index]

        return ecg, label
