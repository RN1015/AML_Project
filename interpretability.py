from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import torch
from captum.attr import IntegratedGradients

from models import get_model, load_compatible_state_dict


def compute_integrated_gradients(model, input_batch, target_labels) -> torch.Tensor:
    """Compute flattened Integrated Gradients attributions for Fashion-MNIST inputs."""

    model.eval()
    device = next(model.parameters()).device
    inputs = input_batch.to(device)
    targets = target_labels.to(device)
    baseline = torch.zeros_like(inputs, device=device)

    ig = IntegratedGradients(model)
    attributions = ig.attribute(inputs, baselines=baseline, target=targets)
    return attributions.reshape(attributions.size(0), -1)


def generate_integrated_gradients_plot(global_state, inputs, targets, output_path: str, device: str) -> None:
    model = get_model("large").to(device)
    load_compatible_state_dict(model, global_state)
    sample_input = inputs[:1]
    sample_target = targets[:1]

    attributions = compute_integrated_gradients(model, sample_input, sample_target)
    attribution_map = attributions[0].reshape(28, 28).detach().cpu().numpy()
    image = sample_input.squeeze().detach().cpu().numpy()

    figure, axes = plt.subplots(1, 2, figsize=(8, 4))
    axes[0].imshow(image, cmap="gray")
    axes[0].set_title("Input")
    axes[0].axis("off")
    axes[1].imshow(attribution_map, cmap="coolwarm")
    axes[1].set_title("Integrated Gradients")
    axes[1].axis("off")
    figure.tight_layout()

    output_file = Path(output_path)
    output_file.parent.mkdir(parents=True, exist_ok=True)
    figure.savefig(output_file, dpi=200)
    plt.close(figure)
