
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import matplotlib.pyplot as plt

from src.models.resnet1d import ResNet1D


# --------------------------------------------------
# 1. Project paths and class names
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

TEST_PATH = PROJECT_ROOT / "data" / "processed" / "test.npz"

CHECKPOINT_PATH = (
    PROJECT_ROOT
    / "models"
    / "checkpoints"
    / "best_resnet1d_weighted_ce.pt"
)

OUTPUT_DIR = PROJECT_ROOT / "gradcam_outputs"

CLASS_NAMES = {
    0: "N - Normal",
    1: "S - Supraventricular",
    2: "V - Ventricular",
    3: "F - Fusion",
    4: "Q - Unknown"
}


# --------------------------------------------------
# 2. Grad-CAM implementation
# --------------------------------------------------

class GradCAM1D:

    def __init__(self, model):

        self.model = model
        self.activations = None

        # Automatically identify the final Conv1d layer.
        conv_layers = [
            module
            for module in model.modules()
            if isinstance(module, nn.Conv1d)
        ]

        if not conv_layers:
            raise RuntimeError("No Conv1d layer found in model.")

        self.target_layer = conv_layers[-1]

        self.hook = self.target_layer.register_forward_hook(
            self._forward_hook
        )

        print(
            f"Grad-CAM target layer: "
            f"{self.target_layer}"
        )

    def _forward_hook(self, module, inputs, output):

        self.activations = output

    def generate(self, signal, target_class=None):

        self.model.eval()

        self.activations = None

        # Enable gradients for Grad-CAM.
        with torch.enable_grad():

            signal = signal.detach().clone()
            signal.requires_grad_(True)

            logits = self.model(signal)

            predicted_class = logits.argmax(dim=1).item()

            if target_class is None:
                target_class = predicted_class

            if self.activations is None:
                raise RuntimeError(
                    "Target layer activations were not captured."
                )

            # Calculate gradient of selected class score
            # with respect to final convolution activations.
            class_score = logits[0, target_class]

            gradients = torch.autograd.grad(
                outputs=class_score,
                inputs=self.activations,
                retain_graph=False,
                create_graph=False
            )[0]

            # Global average pooling over time.
            weights = gradients.mean(dim=2, keepdim=True)

            # Weighted sum of activation maps.
            cam = (
                weights * self.activations
            ).sum(dim=1, keepdim=True)

            # Keep positive contributions.
            cam = F.relu(cam)

            # Upsample to original ECG length.
            cam = F.interpolate(
                cam,
                size=signal.shape[-1],
                mode="linear",
                align_corners=False
            )

            cam = cam.squeeze()

            # Normalize between 0 and 1.
            cam_min = cam.min()
            cam_max = cam.max()

            cam = (cam - cam_min) / (
                cam_max - cam_min + 1e-8
            )

        return (
            cam.detach().cpu().numpy(),
            predicted_class,
            logits.detach().cpu()
        )

    def remove_hooks(self):

        self.hook.remove()


# --------------------------------------------------
# 3. Plot ECG with Grad-CAM overlay
# --------------------------------------------------

def plot_gradcam(signal, heatmap, true_label, predicted_label, index):

    signal = signal.squeeze().cpu().numpy()

    time_axis = np.arange(len(signal))

    fig, ax = plt.subplots(figsize=(12, 4))

    # ECG waveform
    ax.plot(
        time_axis,
        signal,
        color="black",
        linewidth=1,
        label="ECG Signal"
    )

    # Heatmap overlay
    y_min = signal.min()
    y_max = signal.max()

    ax.imshow(
        heatmap[np.newaxis, :],
        aspect="auto",
        extent=[
            0,
            len(signal) - 1,
            y_min,
            y_max
        ],
        cmap="jet",
        alpha=0.35,
        interpolation="bilinear",
        origin="lower"
    )

    ax.set_title(
        f"Grad-CAM | True: {CLASS_NAMES[true_label]} "
        f"| Predicted: {CLASS_NAMES[predicted_label]}"
    )

    ax.set_xlabel("Time (samples)")
    ax.set_ylabel("Normalized ECG Amplitude")

    ax.legend(loc="upper right")

    plt.tight_layout()

    save_path = OUTPUT_DIR / f"gradcam_{index}.png"

    plt.savefig(
        save_path,
        dpi=200,
        bbox_inches="tight"
    )

    plt.show()
    plt.close()

    print(f"Saved: {save_path}")


# --------------------------------------------------
# 4. Main execution
# --------------------------------------------------

def main():

    device = torch.device(
        "cuda" if torch.cuda.is_available() else "cpu"
    )

    print(f"Device: {device}")

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    # Load model
    model = ResNet1D(num_classes=5).to(device)

    checkpoint = torch.load(
        CHECKPOINT_PATH,
        map_location=device,
        weights_only=False
    )

    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    model.eval()

    print(
        f"Loaded checkpoint: {CHECKPOINT_PATH.name}"
    )

    # Load DS2 test data
    data = np.load(TEST_PATH)

    X = torch.tensor(
        data["X"],
        dtype=torch.float32
    )

    y = torch.tensor(
        data["y"],
        dtype=torch.long
    )

    print(f"Test dataset shape: {X.shape}")

    # Initialize Grad-CAM
    gradcam = GradCAM1D(model)

    # Select 5 actual V beats and 5 actual S beats.
    selected_indices = []

    for class_id in [2, 1]:

        class_indices = torch.where(
            y == class_id
        )[0]

        selected = class_indices[:5].tolist()

        selected_indices.extend(selected)

    print(
        f"\nSelected {len(selected_indices)} "
        "test beats for visualization."
    )

    # Generate Grad-CAM
    for count, index in enumerate(selected_indices, start=1):

        signal = X[index].unsqueeze(0).unsqueeze(0).to(device)

        true_label = y[index].item()

        heatmap, predicted_class, logits = gradcam.generate(
            signal
        )

        print(f"\nBeat {count}")
        print(f"Test index: {index}")
        print(f"True class: {CLASS_NAMES[true_label]}")
        print(f"Predicted class: {CLASS_NAMES[predicted_class]}")
        print(f"Heatmap shape: {heatmap.shape}")
        print(f"Heatmap range: {heatmap.min():.4f} - {heatmap.max():.4f}")

        plot_gradcam(
            signal.cpu(),
            heatmap,
            true_label,
            predicted_class,
            count
        )

    gradcam.remove_hooks()

    print("\n========== GRAD-CAM COMPLETED ==========")
    print(f"Total visualizations: {len(selected_indices)}")
    print(f"Output directory: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
