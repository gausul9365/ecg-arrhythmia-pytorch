
import torch

from src.models.resnet1d import ResNet1D


def test_model_output_shape():
    model = ResNet1D(num_classes=5)
    model.eval()

    # Batch of 8 ECG beats, 1 channel, 360 samples
    x = torch.randn(8, 1, 360)

    with torch.no_grad():
        output = model(x)

    assert output.shape == (8, 5)


def test_model_has_no_nan():
    model = ResNet1D(num_classes=5)
    model.eval()

    x = torch.randn(8, 1, 360)

    with torch.no_grad():
        output = model(x)

    assert not torch.isnan(output).any()


def test_model_backward_pass():
    model = ResNet1D(num_classes=5)
    model.train()

    x = torch.randn(8, 1, 360)
    labels = torch.randint(0, 5, (8,))

    criterion = torch.nn.CrossEntropyLoss()

    output = model(x)
    loss = criterion(output, labels)

    loss.backward()

    # At least one model parameter should receive gradients
    gradients = [
        parameter.grad
        for parameter in model.parameters()
        if parameter.grad is not None
    ]

    assert len(gradients) > 0
    assert all(torch.isfinite(grad).all() for grad in gradients)
