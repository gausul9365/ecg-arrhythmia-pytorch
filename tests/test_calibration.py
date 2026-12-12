
import torch
import torch.nn.functional as F

from src.evaluation.calibrate_e1 import (
    TemperatureScaler,
    fit_temperature,
)


def test_temperature_is_positive():
    scaler = TemperatureScaler()

    temperature = torch.exp(scaler.log_temperature)

    assert temperature.item() > 0


def test_temperature_scaling_reduces_nll():
    torch.manual_seed(42)

    labels = torch.tensor([0, 1, 2, 3, 4] * 20)

    # Correct predictions, but deliberately overconfident.
    logits = F.one_hot(labels, num_classes=5).float() * 5.0

    nll_before = F.cross_entropy(logits, labels).item()

    scaler = fit_temperature(logits, labels)

    calibrated_logits = scaler(logits)

    nll_after = F.cross_entropy(
        calibrated_logits, labels
    ).item()

    assert torch.exp(scaler.log_temperature).item() > 0
    assert nll_after < nll_before
