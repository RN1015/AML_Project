from __future__ import annotations

from collections import defaultdict
from typing import Dict, List, Tuple

import numpy as np
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms


def load_fashion_mnist(data_dir: str):
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize((0.2860,), (0.3530,)),
        ]
    )
    train_dataset = datasets.FashionMNIST(root=data_dir, train=True, download=True, transform=transform)
    test_dataset = datasets.FashionMNIST(root=data_dir, train=False, download=True, transform=transform)
    return train_dataset, test_dataset


def label_skew_partition(
    dataset,
    num_clients: int,
    classes_per_client: int = 2,
    seed: int = 42,
) -> Dict[int, List[int]]:
    """Create a non-IID partition where each client is dominated by a few labels."""

    if num_clients <= 0:
        raise ValueError("num_clients must be positive")

    labels = np.array(dataset.targets)
    unique_classes = np.unique(labels)
    num_classes = len(unique_classes)
    classes_per_client = max(1, min(classes_per_client, num_classes))
    rng = np.random.default_rng(seed)

    client_class_choices: Dict[int, set[int]] = {}
    for client_id in range(num_clients):
        chosen_classes = {int(unique_classes[client_id % num_classes])}
        while len(chosen_classes) < classes_per_client:
            chosen_classes.add(int(rng.choice(unique_classes)))
        client_class_choices[client_id] = chosen_classes

    class_to_clients: Dict[int, List[int]] = defaultdict(list)
    for client_id, chosen_classes in client_class_choices.items():
        for class_id in chosen_classes:
            class_to_clients[class_id].append(client_id)

    client_indices: Dict[int, List[int]] = {client_id: [] for client_id in range(num_clients)}
    for class_id in unique_classes:
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)

        assigned_clients = class_to_clients[int(class_id)]
        if not assigned_clients:
            assigned_clients = [int(rng.integers(0, num_clients))]

        splits = np.array_split(class_indices, len(assigned_clients))
        for client_id, split in zip(assigned_clients, splits):
            client_indices[client_id].extend(split.tolist())

    for client_id in range(num_clients):
        rng.shuffle(client_indices[client_id])

    return client_indices


def dirichlet_partition(dataset, num_clients: int, alpha: float, seed: int) -> Dict[int, List[int]]:
    """Backward-compatible wrapper that now uses label-skew partitioning."""

    classes_per_client = 2 if alpha <= 0.5 else 3
    return label_skew_partition(
        dataset=dataset,
        num_clients=num_clients,
        classes_per_client=classes_per_client,
        seed=seed,
    )


def make_client_loaders(
    dataset,
    partition_map: Dict[int, List[int]],
    batch_size: int,
    num_workers: int = 0,
) -> Dict[int, DataLoader]:
    loaders = {}
    for client_id, indices in partition_map.items():
        subset = Subset(dataset, indices)
        loaders[client_id] = DataLoader(
            subset,
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
        )
    return loaders


def make_test_loader(dataset, batch_size: int, num_workers: int = 0) -> DataLoader:
    return DataLoader(dataset, batch_size=batch_size, shuffle=False, num_workers=num_workers)


def create_federated_dataloaders(
    data_dir: str,
    num_clients: int,
    batch_size: int,
    classes_per_client: int = 2,
    seed: int = 42,
    num_workers: int = 0,
) -> Tuple[Dict[int, DataLoader], DataLoader]:
    train_dataset, test_dataset = load_fashion_mnist(data_dir)
    partition_map = label_skew_partition(
        dataset=train_dataset,
        num_clients=num_clients,
        classes_per_client=classes_per_client,
        seed=seed,
    )
    train_loaders = make_client_loaders(
        dataset=train_dataset,
        partition_map=partition_map,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    test_loader = make_test_loader(
        dataset=test_dataset,
        batch_size=batch_size,
        num_workers=num_workers,
    )
    return train_loaders, test_loader


def get_client_class_distribution(dataset, partition_map: Dict[int, List[int]]) -> Dict[int, Dict[int, int]]:
    targets = np.array(dataset.targets)
    summary: Dict[int, Dict[int, int]] = {}
    for client_id, indices in partition_map.items():
        labels, counts = np.unique(targets[indices], return_counts=True)
        summary[client_id] = {int(label): int(count) for label, count in zip(labels, counts)}
    return summary


def sample_batch(loader: DataLoader):
    batch = next(iter(loader))
    inputs, targets = batch
    return inputs, targets
