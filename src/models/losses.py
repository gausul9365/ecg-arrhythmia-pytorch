
import torch
import torch.nn as nn
import torch.nn.functional as F



def compute_class_weights(labels, num_classes=5, strategy="sqrt"):

    labels = torch.as_tensor(
        labels, dtype=torch.long
    ).flatten()

    if labels.numel() == 0:
        raise ValueError("Labels cannot be empty.")

    if torch.any(labels < 0) or torch.any(labels >= num_classes):
        raise ValueError("Labels contain invalid class indices.")

    class_counts = torch.bincount(
        labels, minlength=num_classes
    ).float()

    if torch.any(class_counts == 0):
        raise ValueError(
            "At least one class has zero training samples."
        )

    if strategy == "inverse":
        weights = labels.numel() /(
        num_classes * class_counts
    )

    elif strategy == "sqrt":
        weights = 1.0 / torch.sqrt(class_counts)
        weights = weights / weights.mean()

    else:
        raise ValueError("Unknown weight strategy.")


    return weights



class FocalLoss(nn.Module):
    """
    Focal Loss for multi-class classification.

    alpha: Optional class weights.
    gamma: Controls how strongly easy examples are down-weighted.
    reduction: 'mean', 'sum', or 'none'.
    """

    def __init__(self, alpha=None, gamma=2.0, reduction="mean"):
        super().__init__()

        if gamma < 0:
            raise ValueError("Gamma must be non-negative.")

        if reduction not in ("mean", "sum", "none"):
            raise ValueError(
                "Reduction must be 'mean', 'sum', or 'none'."
            )

        if alpha is not None:
            alpha = torch.as_tensor(
                alpha,
                dtype=torch.float32
            )

        self.register_buffer("alpha", alpha)
        self.gamma = gamma
        self.reduction = reduction

    def forward(self, logits, targets):
        # Log probabilities for each class
        log_probs = F.log_softmax(logits, dim=1)

        # Probability assigned to the correct class
        log_pt = log_probs.gather(
            dim=1,
            index=targets.unsqueeze(1)
        ).squeeze(1)

        pt = log_pt.exp()

        # Focal modulation factor
        focal_factor = (1.0 - pt) ** self.gamma

        # Negative log likelihood
        loss = -focal_factor * log_pt

        # Optional class weighting
        if self.alpha is not None:
            alpha_t = self.alpha[targets]
            loss = alpha_t * loss

        if self.reduction == "mean":
            return loss.mean()

        if self.reduction == "sum":
            return loss.sum()

        return loss
