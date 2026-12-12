
import numpy as np
import torch

from src.models.resnet1d import ResNet1D
from src.evaluation.gradcam1d import GradCAM1D


def test_gradcam_output_shape_and_range():
    torch.manual_seed(42)

    model = ResNet1D(num_classes=5)
    gradcam = GradCAM1D(model)

    signal = torch.randn(1, 1, 360)

    try:
        heatmap, predicted_class, logits = gradcam.generate(signal)

        assert heatmap.shape == (360,)
        assert np.isfinite(heatmap).all()
        assert np.all(heatmap >= 0)
        assert np.all(heatmap <= 1)

        assert predicted_class in range(5)
        assert logits.shape == (1, 5)

    finally:
        gradcam.remove_hooks()


def test_gradcam_supports_explicit_target_class():
    torch.manual_seed(42)

    model = ResNet1D(num_classes=5)
    gradcam = GradCAM1D(model)

    signal = torch.randn(1, 1, 360)

    try:
        for target_class in range(5):
            heatmap, _, _ = gradcam.generate(
                signal,
                target_class=target_class
            )

            assert heatmap.shape == (360,)
            assert np.isfinite(heatmap).all()

    finally:
        gradcam.remove_hooks()
