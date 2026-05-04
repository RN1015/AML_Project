from __future__ import annotations

import argparse
import math
from pathlib import Path

import pandas as pd
import torch

from client import FederatedClient
from data import (
    dirichlet_partition,
    get_client_class_distribution,
    load_fashion_mnist,
    make_client_loaders,
    make_test_loader,
)
from metrics import compare_attributions
from plots import generate_all_plots, plot_training_history
from server import FederatedServer
from utils import SimulationConfig, auto_device, ensure_dir, pretty_config, set_seed


RESULTS_DIR = "results"
TRAINING_RESULT_FILES = {
    "homogeneous_fedavg": "homogeneous_fedavg.csv",
    "heterogeneous_no_expansion": "heterogeneous_no_expansion.csv",
    "flame_expansion": "flame_expansion.csv",
}
ATTRIBUTION_RESULT_FILE = "attribution_similarity.csv"


def parse_args():
    parser = argparse.ArgumentParser(description="Federated learning experiments on Fashion-MNIST")
    parser.add_argument("--data-dir", default="data")
    parser.add_argument("--output-dir", default="outputs")
    parser.add_argument(
        "--method",
        default="heterogeneous_no_expansion",
        choices=sorted(TRAINING_RESULT_FILES.keys()),
    )
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--rounds", type=int, default=5)
    parser.add_argument("--clients", type=int, default=5)
    parser.add_argument("--fraction-fit", type=float, default=1.0)
    parser.add_argument("--local-epochs", type=int, default=1)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--dirichlet-alpha", type=float, default=0.5)
    parser.add_argument("--device", default=None)
    return parser.parse_args()


def assign_model_sizes(num_clients: int) -> list[str]:
    small_count = math.floor(num_clients * 0.4)
    medium_count = math.floor(num_clients * 0.3)
    large_count = num_clients - small_count - medium_count

    model_sizes = (
        ["small"] * small_count
        + ["medium"] * medium_count
        + ["large"] * large_count
    )
    return model_sizes


def determine_model_sizes(method: str, num_clients: int) -> list[str]:
    if method == "homogeneous_fedavg":
        return ["large"] * num_clients
    return assign_model_sizes(num_clients)


def initialize_result_files(results_dir: Path) -> None:
    training_columns = ["round", "method", "accuracy", "f1_score", "loss"]
    attribution_columns = ["method", "round", "cosine_similarity", "spearman_correlation", "top_k_overlap"]

    for filename in TRAINING_RESULT_FILES.values():
        output_path = results_dir / filename
        if not output_path.exists():
            pd.DataFrame(columns=training_columns).to_csv(output_path, index=False)

    attribution_path = results_dir / ATTRIBUTION_RESULT_FILE
    if not attribution_path.exists():
        pd.DataFrame(columns=attribution_columns).to_csv(attribution_path, index=False)


def save_training_results(history: pd.DataFrame, method: str, results_dir: Path) -> Path:
    output_path = results_dir / TRAINING_RESULT_FILES[method]
    ordered_history = history[["round", "accuracy", "f1_score", "loss"]].copy()
    ordered_history.insert(1, "method", method)
    ordered_history.to_csv(output_path, index=False)
    return output_path


def _attribution_cache_path(method: str, results_dir: Path) -> Path:
    return results_dir / f".{method}_attributions.pt"


def save_round_attributions(method: str, round_attributions: dict[int, torch.Tensor], results_dir: Path) -> None:
    serializable = {round_id: tensor.detach().cpu() for round_id, tensor in round_attributions.items()}
    torch.save(serializable, _attribution_cache_path(method, results_dir))


def load_round_attributions(method: str, results_dir: Path) -> dict[int, torch.Tensor]:
    cache_path = _attribution_cache_path(method, results_dir)
    if not cache_path.exists():
        return {}
    raw_cache = torch.load(cache_path, map_location="cpu")
    return {int(round_id): tensor for round_id, tensor in raw_cache.items()}


def update_attribution_results(
    results_dir: Path,
    server_attributions: pd.DataFrame,
    method: str,
    round_attributions: dict[int, torch.Tensor],
) -> Path:
    output_path = results_dir / ATTRIBUTION_RESULT_FILE
    existing = pd.read_csv(output_path) if output_path.exists() else pd.DataFrame(
        columns=["method", "round", "cosine_similarity", "spearman_correlation", "top_k_overlap"]
    )

    rows_to_replace = set()
    if not server_attributions.empty:
        rows_to_replace.update(server_attributions["method"].unique().tolist())
    if method in {"homogeneous_fedavg", "flame_expansion"}:
        rows_to_replace.add("homogeneous_vs_flame")

    updated_frames = []
    if not existing.empty:
        if rows_to_replace:
            existing = existing[~existing["method"].isin(rows_to_replace)]
        updated_frames.append(existing)

    if not server_attributions.empty:
        updated_frames.append(server_attributions)

    if method in {"homogeneous_fedavg", "flame_expansion"}:
        save_round_attributions(method, round_attributions, results_dir)
        homogeneous_cache = load_round_attributions("homogeneous_fedavg", results_dir)
        flame_cache = load_round_attributions("flame_expansion", results_dir)
        common_rounds = sorted(set(homogeneous_cache) & set(flame_cache))

        if common_rounds:
            comparison_rows = []
            for round_id in common_rounds:
                comparison = compare_attributions(homogeneous_cache[round_id], flame_cache[round_id], k=50)
                comparison_rows.append(
                    {
                        "method": "homogeneous_vs_flame",
                        "round": round_id,
                        "cosine_similarity": comparison["cosine_similarity"],
                        "spearman_correlation": comparison["spearman_correlation"],
                        "top_k_overlap": comparison["top_k_overlap"],
                    }
                )
            updated_frames.append(pd.DataFrame(comparison_rows))

    final_df = (
        pd.concat(updated_frames, ignore_index=True)
        if updated_frames
        else pd.DataFrame(columns=["method", "round", "cosine_similarity", "spearman_correlation", "top_k_overlap"])
    )
    final_df = final_df.sort_values(["method", "round"]).reset_index(drop=True)
    final_df.to_csv(output_path, index=False)
    return output_path


def main() -> None:
    args = parse_args()
    config = SimulationConfig(
        data_dir=args.data_dir,
        output_dir=args.output_dir,
        seed=args.seed,
        rounds=args.rounds,
        clients=args.clients,
        fraction_fit=args.fraction_fit,
        local_epochs=args.local_epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        dirichlet_alpha=args.dirichlet_alpha,
        device=args.device or auto_device(),
    )

    set_seed(config.seed)
    ensure_dir(config.output_dir)
    results_dir = ensure_dir(RESULTS_DIR)
    initialize_result_files(results_dir)

    print("Simulation configuration")
    print(pretty_config(config))
    print(f"method: {args.method}")
    print("Suggested first run: clients=5, rounds=5, local_epochs=1")
    print("Suggested later run: clients=10, rounds=20, local_epochs=1")

    train_dataset, test_dataset = load_fashion_mnist(config.data_dir)
    partition_map = dirichlet_partition(
        train_dataset,
        num_clients=config.clients,
        alpha=config.dirichlet_alpha,
        seed=config.seed,
    )
    model_sizes = determine_model_sizes(args.method, config.clients)
    distribution = get_client_class_distribution(train_dataset, partition_map)
    print("Client label distributions:")
    for client_id, stats in distribution.items():
        print(f"  client_{client_id} ({model_sizes[client_id]}): {stats}")

    client_loaders = make_client_loaders(train_dataset, partition_map, config.batch_size)
    test_loader = make_test_loader(test_dataset, config.batch_size)
    clients = [
        FederatedClient(
            client_id=client_id,
            model_size=model_sizes[client_id],
            dataloader=client_loaders[client_id],
            device=config.device,
        )
        for client_id in range(config.clients)
    ]

    server = FederatedServer(clients=clients, test_loader=test_loader, device=config.device, method=args.method)
    history = server.run_rounds(
        rounds=config.rounds,
        local_epochs=config.local_epochs,
        lr=config.lr,
        fraction_fit=config.fraction_fit,
    )

    history_path = f"{config.output_dir}/history.csv"
    history.to_csv(history_path, index=False)
    plot_training_history(history, f"{config.output_dir}/training_curves.png")
    method_result_path = save_training_results(history, args.method, results_dir)
    attribution_result_path = update_attribution_results(
        results_dir=results_dir,
        server_attributions=server.get_attribution_results(),
        method=args.method,
        round_attributions=server.get_round_attributions(),
    )
    generate_all_plots(results_dir=results_dir, figures_dir="figures")

    if not history.empty:
        print("Round metrics:")
        print(history.to_string(index=False))
        print("Final round metrics:")
        print(pd.Series(history.iloc[-1].to_dict()).to_string())
    else:
        print("No clients were selected for training.")

    print(f"Saved history to {history_path}")
    print(f"Saved method results to {method_result_path}")
    print(f"Saved attribution results to {attribution_result_path}")


if __name__ == "__main__":
    main()
