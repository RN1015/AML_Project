from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass
from typing import Dict, List

import pandas as pd
import torch
from sklearn.metrics import f1_score
from torch import nn
from tqdm import tqdm

from aggregation import expand_medium_to_large, expand_small_to_large, fedavg
from client import FederatedClient
from interpretability import compute_integrated_gradients
from metrics import compare_attributions
from models import LargeMLP, extract_state_dict


@dataclass
class RoundMetrics:
    round_id: int
    loss: float
    accuracy: float
    f1_score: float


class FederatedServer:
    def __init__(self, clients: List[FederatedClient], test_loader, device: str, method: str) -> None:
        self.clients = clients
        self.test_loader = test_loader
        self.device = device
        self.method = method
        self.history: List[RoundMetrics] = []
        self.round_attributions: Dict[int, torch.Tensor] = {}
        self.attribution_records: List[dict] = []
        self.global_model = LargeMLP().to(self.device) if method in {"homogeneous_fedavg", "flame_expansion"} else None

    def select_clients(self, fraction_fit: float) -> List[FederatedClient]:
        if fraction_fit >= 1.0:
            return self.clients
        num_selected = max(1, int(len(self.clients) * fraction_fit))
        return self.clients[:num_selected]

    def _get_reference_batch(self):
        inputs, targets = next(iter(self.test_loader))
        return inputs[:1], targets[:1]

    def _global_state(self) -> OrderedDict[str, torch.Tensor]:
        if self.global_model is None:
            raise ValueError("Global model is only available for homogeneous_fedavg and flame_expansion")
        return extract_state_dict(self.global_model)

    def _load_global_state(self, state_dict: OrderedDict[str, torch.Tensor]) -> None:
        if self.global_model is None:
            raise ValueError("Global model is only available for homogeneous_fedavg and flame_expansion")
        self.global_model.load_state_dict(state_dict)

    def _evaluate_model(self, model) -> Dict[str, float]:
        model.eval()
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_examples = 0
        all_predictions: List[torch.Tensor] = []
        all_targets: List[torch.Tensor] = []

        with torch.no_grad():
            for inputs, targets in self.test_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)
                logits = model(inputs)
                loss = criterion(logits, targets)

                batch_size = targets.size(0)
                total_examples += batch_size
                total_loss += loss.item() * batch_size
                all_predictions.append(logits.argmax(dim=1).cpu())
                all_targets.append(targets.cpu())

        predictions = torch.cat(all_predictions)
        targets = torch.cat(all_targets)
        accuracy = (predictions == targets).float().mean().item()
        macro_f1 = f1_score(targets.numpy(), predictions.numpy(), average="macro", zero_division=0)
        return {
            "loss": total_loss / max(total_examples, 1),
            "accuracy": accuracy,
            "f1_score": macro_f1,
        }

    def evaluate_client(self, client: FederatedClient) -> Dict[str, float]:
        return self._evaluate_model(client.model)

    def evaluate_global_model(self) -> Dict[str, float]:
        if self.global_model is None:
            raise ValueError("Global model is not configured for this method")
        return self._evaluate_model(self.global_model)

    def _expand_client_state(self, client: FederatedClient, state_dict: OrderedDict[str, torch.Tensor]) -> OrderedDict[str, torch.Tensor]:
        if self.global_model is None:
            raise ValueError("Expansion requires a large global model")
        if client.model_size == "small":
            return expand_small_to_large(state_dict, self.global_model)
        if client.model_size == "medium":
            return expand_medium_to_large(state_dict, self.global_model)
        if client.model_size == "large":
            return OrderedDict((name, tensor.detach().cpu().clone()) for name, tensor in state_dict.items())
        raise ValueError(f"Unsupported client model size: {client.model_size}")

    def _compute_model_attribution(self, model) -> torch.Tensor:
        reference_inputs, reference_targets = self._get_reference_batch()
        attributions = compute_integrated_gradients(model, reference_inputs, reference_targets)
        return attributions[0].detach().cpu()

    def _record_round_metrics(self, round_id: int, evaluation: Dict[str, float], results: List[dict]) -> None:
        round_metrics = RoundMetrics(
            round_id=round_id,
            loss=evaluation["loss"],
            accuracy=evaluation["accuracy"],
            f1_score=evaluation["f1_score"],
        )
        self.history.append(round_metrics)
        results.append(
            {
                "round": round_metrics.round_id,
                "loss": round_metrics.loss,
                "accuracy": round_metrics.accuracy,
                "f1_score": round_metrics.f1_score,
            }
        )

    def _run_homogeneous_fedavg(self, rounds: int, local_epochs: int, lr: float, fraction_fit: float) -> pd.DataFrame:
        results: List[dict] = []

        for round_id in tqdm(range(1, rounds + 1), desc="Homogeneous FedAvg rounds"):
            selected_clients = self.select_clients(fraction_fit)
            if not selected_clients:
                continue

            current_global_state = self._global_state()
            client_states = []
            client_weights = []

            for client in selected_clients:
                client_result = client.fit(current_global_state, epochs=local_epochs, lr=lr)
                client_states.append(client_result.state_dict)
                client_weights.append(client_result.num_examples)

            aggregated_state = fedavg(client_states=client_states, client_weights=client_weights)
            self._load_global_state(aggregated_state)
            evaluation = self.evaluate_global_model()
            self.round_attributions[round_id] = self._compute_model_attribution(self.global_model)
            self._record_round_metrics(round_id, evaluation, results)

        return pd.DataFrame(results)

    def _run_heterogeneous_no_expansion(self, rounds: int, local_epochs: int, lr: float, fraction_fit: float) -> pd.DataFrame:
        results: List[dict] = []

        for round_id in tqdm(range(1, rounds + 1), desc="Heterogeneous baseline rounds"):
            selected_clients = self.select_clients(fraction_fit)
            round_losses: List[float] = []
            round_accuracies: List[float] = []
            round_f1_scores: List[float] = []

            for client in selected_clients:
                client.train_local(epochs=local_epochs, lr=lr)
                evaluation = self.evaluate_client(client)
                round_losses.append(evaluation["loss"])
                round_accuracies.append(evaluation["accuracy"])
                round_f1_scores.append(evaluation["f1_score"])

            if not selected_clients:
                continue

            self._record_round_metrics(
                round_id,
                {
                    "loss": sum(round_losses) / len(round_losses),
                    "accuracy": sum(round_accuracies) / len(round_accuracies),
                    "f1_score": sum(round_f1_scores) / len(round_f1_scores),
                },
                results,
            )

        return pd.DataFrame(results)

    def _run_flame_expansion(self, rounds: int, local_epochs: int, lr: float, fraction_fit: float) -> pd.DataFrame:
        results: List[dict] = []

        for round_id in tqdm(range(1, rounds + 1), desc="FLAME expansion rounds"):
            selected_clients = self.select_clients(fraction_fit)
            if not selected_clients:
                continue

            current_global_state = self._global_state()
            expanded_client_states: List[OrderedDict[str, torch.Tensor]] = []
            client_weights: List[int] = []
            pre_post_scores: List[dict] = []

            for client in selected_clients:
                client_result = client.fit(current_global_state, epochs=local_epochs, lr=lr)
                expanded_state = self._expand_client_state(client, client_result.state_dict)
                expanded_client_states.append(expanded_state)
                client_weights.append(client_result.num_examples)

                if client.model_size in {"small", "medium"}:
                    pre_attr = self._compute_model_attribution(client.model)
                    expanded_model = LargeMLP().to(self.device)
                    expanded_model.load_state_dict(expanded_state)
                    post_attr = self._compute_model_attribution(expanded_model)
                    pre_post_scores.append(compare_attributions(pre_attr, post_attr, k=50))

            aggregated_state = fedavg(client_states=expanded_client_states, client_weights=client_weights)
            self._load_global_state(aggregated_state)
            evaluation = self.evaluate_global_model()
            self.round_attributions[round_id] = self._compute_model_attribution(self.global_model)
            self._record_round_metrics(round_id, evaluation, results)

            if pre_post_scores:
                self.attribution_records.append(
                    {
                        "method": "pre_vs_post_expansion",
                        "round": round_id,
                        "cosine_similarity": sum(score["cosine_similarity"] for score in pre_post_scores) / len(pre_post_scores),
                        "spearman_correlation": sum(score["spearman_correlation"] for score in pre_post_scores) / len(pre_post_scores),
                        "top_k_overlap": sum(score["top_k_overlap"] for score in pre_post_scores) / len(pre_post_scores),
                    }
                )

        return pd.DataFrame(results)

    def run_rounds(self, rounds: int, local_epochs: int, lr: float, fraction_fit: float = 1.0) -> pd.DataFrame:
        if self.method == "homogeneous_fedavg":
            return self._run_homogeneous_fedavg(rounds, local_epochs, lr, fraction_fit)
        if self.method == "heterogeneous_no_expansion":
            return self._run_heterogeneous_no_expansion(rounds, local_epochs, lr, fraction_fit)
        if self.method == "flame_expansion":
            return self._run_flame_expansion(rounds, local_epochs, lr, fraction_fit)
        raise ValueError(f"Unsupported method: {self.method}")

    def get_attribution_results(self) -> pd.DataFrame:
        return pd.DataFrame(
            self.attribution_records,
            columns=["method", "round", "cosine_similarity", "spearman_correlation", "top_k_overlap"],
        )

    def get_round_attributions(self) -> Dict[int, torch.Tensor]:
        return {round_id: attribution.clone() for round_id, attribution in self.round_attributions.items()}
