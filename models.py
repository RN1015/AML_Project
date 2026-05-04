from __future__ import annotations

from collections import OrderedDict
from typing import Dict

import torch
from torch import nn


class SmallMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 64)
        self.relu1 = nn.ReLU()
        self.out = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu1(x)
        return self.out(x)


class MediumMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 128)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(128, 64)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(64, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return self.out(x)


class LargeMLP(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.flatten = nn.Flatten()
        self.fc1 = nn.Linear(784, 256)
        self.relu1 = nn.ReLU()
        self.fc2 = nn.Linear(256, 128)
        self.relu2 = nn.ReLU()
        self.out = nn.Linear(128, 10)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.flatten(x)
        x = self.fc1(x)
        x = self.relu1(x)
        x = self.fc2(x)
        x = self.relu2(x)
        return self.out(x)


MODEL_REGISTRY: Dict[str, type[nn.Module]] = {
    "small": SmallMLP,
    "medium": MediumMLP,
    "large": LargeMLP,
}


def get_model(model_size: str) -> nn.Module:
    if model_size not in MODEL_REGISTRY:
        raise ValueError(f"Unsupported model size: {model_size}")
    return MODEL_REGISTRY[model_size]()


def extract_state_dict(model: nn.Module) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict((name, tensor.detach().cpu().clone()) for name, tensor in model.state_dict().items())


def load_compatible_state_dict(model: nn.Module, source_state: OrderedDict[str, torch.Tensor]) -> nn.Module:
    target_state = model.state_dict()
    updated_state = OrderedDict()

    for name, target_tensor in target_state.items():
        if name not in source_state:
            updated_state[name] = target_tensor
            continue

        source_tensor = source_state[name]
        if source_tensor.shape == target_tensor.shape:
            updated_state[name] = source_tensor.to(dtype=target_tensor.dtype)
            continue

        # Copy the overlapping slice when a smaller model pulls from the larger global model.
        updated_tensor = target_tensor.clone()
        slices = tuple(slice(0, min(s, t)) for s, t in zip(source_tensor.shape, target_tensor.shape))
        updated_tensor[slices] = source_tensor[slices].to(dtype=target_tensor.dtype)
        updated_state[name] = updated_tensor

    model.load_state_dict(updated_state)
    return model
