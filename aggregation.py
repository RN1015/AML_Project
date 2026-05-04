from __future__ import annotations

from collections import OrderedDict
from typing import Iterable

import torch


def _zero_large_state_dict(large_model) -> OrderedDict[str, torch.Tensor]:
    return OrderedDict(
        (name, torch.zeros_like(tensor))
        for name, tensor in large_model.state_dict().items()
    )


def _copy_top_left(source_tensor: torch.Tensor, target_tensor: torch.Tensor) -> torch.Tensor:
    updated_tensor = target_tensor.clone()
    slices = tuple(slice(0, min(src_dim, tgt_dim)) for src_dim, tgt_dim in zip(source_tensor.shape, target_tensor.shape))
    updated_tensor[slices] = source_tensor[slices].to(dtype=target_tensor.dtype)
    return updated_tensor


def expand_small_to_large(small_state_dict, large_model) -> OrderedDict[str, torch.Tensor]:
    """Expand a `SmallMLP` state dict into `LargeMLP` parameter space.

    Matching layers are copied into the top-left portion of the large tensors.
    Parameters without a counterpart in `SmallMLP` remain zero-initialized.
    """

    expanded_state = _zero_large_state_dict(large_model)
    name_mapping = {
        "fc1.weight": "fc1.weight",
        "fc1.bias": "fc1.bias",
        "out.weight": "out.weight",
        "out.bias": "out.bias",
    }

    for source_name, target_name in name_mapping.items():
        if source_name not in small_state_dict:
            continue
        expanded_state[target_name] = _copy_top_left(small_state_dict[source_name], expanded_state[target_name])

    return expanded_state


def expand_medium_to_large(medium_state_dict, large_model) -> OrderedDict[str, torch.Tensor]:
    """Expand a `MediumMLP` state dict into `LargeMLP` parameter space."""

    expanded_state = _zero_large_state_dict(large_model)
    name_mapping = {
        "fc1.weight": "fc1.weight",
        "fc1.bias": "fc1.bias",
        "fc2.weight": "fc2.weight",
        "fc2.bias": "fc2.bias",
        "out.weight": "out.weight",
        "out.bias": "out.bias",
    }

    for source_name, target_name in name_mapping.items():
        if source_name not in medium_state_dict:
            continue
        expanded_state[target_name] = _copy_top_left(medium_state_dict[source_name], expanded_state[target_name])

    return expanded_state


def fedavg(
    client_states: Iterable[OrderedDict[str, torch.Tensor]],
    client_weights: Iterable[int],
) -> OrderedDict[str, torch.Tensor]:
    client_states = list(client_states)
    client_weights = list(client_weights)

    if not client_states:
        raise ValueError("client_states must contain at least one client update")

    if len(client_states) != len(client_weights):
        raise ValueError("client_states and client_weights must have the same length")

    total_weight = sum(client_weights)
    if total_weight <= 0:
        raise ValueError("client_weights must sum to a positive value")

    aggregated_state = OrderedDict()
    reference_keys = list(client_states[0].keys())

    for state in client_states[1:]:
        if list(state.keys()) != reference_keys:
            raise ValueError("All client state_dict objects must share the same parameter structure")

    for name in reference_keys:
        weighted_sum = None
        reference_tensor = client_states[0][name]

        for state, weight in zip(client_states, client_weights):
            tensor = state[name].detach().float()
            contribution = tensor * (weight / total_weight)
            weighted_sum = contribution if weighted_sum is None else weighted_sum + contribution

        aggregated_state[name] = weighted_sum.to(dtype=reference_tensor.dtype)

    return aggregated_state


def aggregate_client_updates(
    global_state: OrderedDict[str, torch.Tensor],
    client_states: Iterable[OrderedDict[str, torch.Tensor]],
    client_weights: Iterable[int],
) -> OrderedDict[str, torch.Tensor]:
    """Compatibility wrapper for the rest of the project.

    The homogeneous baseline ignores `global_state` during aggregation and computes
    a standard weighted FedAvg update from the client models directly.
    """

    _ = global_state
    return fedavg(client_states=client_states, client_weights=client_weights)
