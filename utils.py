from __future__ import annotations

import os
import random
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch


@dataclass
class SimulationConfig:
    data_dir: str = "data"
    output_dir: str = "outputs"
    seed: int = 42
    rounds: int = 5
    clients: int = 9
    fraction_fit: float = 1.0
    local_epochs: int = 1
    batch_size: int = 64
    lr: float = 1e-3
    dirichlet_alpha: float = 0.5
    device: str = "cpu"


def ensure_dir(path: str | os.PathLike[str]) -> Path:
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    return directory


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def auto_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def config_to_dict(config: SimulationConfig) -> dict:
    return asdict(config)


def pretty_config(config: SimulationConfig) -> str:
    return "\n".join(f"{key}: {value}" for key, value in config_to_dict(config).items())
