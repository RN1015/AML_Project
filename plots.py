from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt
import pandas as pd


DEFAULT_RESULTS_DIR = Path("results")
DEFAULT_FIGURES_DIR = Path("figures")
TRAINING_FILES = [
    "homogeneous_fedavg.csv",
    "heterogeneous_no_expansion.csv",
    "flame_expansion.csv",
]
ATTRIBUTION_FILE = "attribution_similarity.csv"


def _ensure_directory(path: Path) -> Path:
    path.mkdir(parents=True, exist_ok=True)
    return path


def _read_csv_if_nonempty(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    dataframe = pd.read_csv(path)
    if dataframe.empty:
        return None
    return dataframe


def _load_training_results(results_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []
    for filename in TRAINING_FILES:
        dataframe = _read_csv_if_nonempty(results_dir / filename)
        if dataframe is not None:
            frames.append(dataframe)

    if not frames:
        return pd.DataFrame(columns=["round", "method", "accuracy", "f1_score", "loss"])

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["method", "round"]).reset_index(drop=True)


def _plot_training_metric(training_results: pd.DataFrame, metric: str, title: str, ylabel: str, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))

    if not training_results.empty:
        for method, method_frame in training_results.groupby("method"):
            axis.plot(method_frame["round"], method_frame[metric], marker="o", label=method)
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No training results available", ha="center", va="center", transform=axis.transAxes)

    axis.set_title(title)
    axis.set_xlabel("Federated Round")
    axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def _plot_attribution_metric(attribution_results: pd.DataFrame, metric: str, title: str, ylabel: str, output_path: Path) -> None:
    figure, axis = plt.subplots(figsize=(8, 5))

    if not attribution_results.empty:
        for method, method_frame in attribution_results.groupby("method"):
            axis.plot(method_frame["round"], method_frame[metric], marker="o", label=method)
        axis.legend()
    else:
        axis.text(0.5, 0.5, "No attribution results available", ha="center", va="center", transform=axis.transAxes)

    axis.set_title(title)
    axis.set_xlabel("Federated Round")
    axis.set_ylabel(ylabel)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def generate_all_plots(results_dir: str | Path = DEFAULT_RESULTS_DIR, figures_dir: str | Path = DEFAULT_FIGURES_DIR) -> None:
    results_path = Path(results_dir)
    figures_path = _ensure_directory(Path(figures_dir))

    training_results = _load_training_results(results_path)
    attribution_results = _read_csv_if_nonempty(results_path / ATTRIBUTION_FILE)
    if attribution_results is None:
        attribution_results = pd.DataFrame(
            columns=["method", "round", "cosine_similarity", "spearman_correlation", "top_k_overlap"]
        )
    else:
        attribution_results = attribution_results.sort_values(["method", "round"]).reset_index(drop=True)

    _plot_training_metric(
        training_results,
        metric="accuracy",
        title="Accuracy vs Federated Round",
        ylabel="Accuracy",
        output_path=figures_path / "accuracy_vs_round.png",
    )
    _plot_training_metric(
        training_results,
        metric="f1_score",
        title="F1-score vs Federated Round",
        ylabel="F1-score",
        output_path=figures_path / "f1_score_vs_round.png",
    )
    _plot_training_metric(
        training_results,
        metric="loss",
        title="Loss vs Federated Round",
        ylabel="Loss",
        output_path=figures_path / "loss_vs_round.png",
    )
    _plot_attribution_metric(
        attribution_results,
        metric="cosine_similarity",
        title="Attribution Cosine Similarity Comparison",
        ylabel="Cosine Similarity",
        output_path=figures_path / "attribution_cosine_similarity.png",
    )
    _plot_attribution_metric(
        attribution_results,
        metric="spearman_correlation",
        title="Spearman Correlation Comparison",
        ylabel="Spearman Correlation",
        output_path=figures_path / "spearman_correlation_comparison.png",
    )
    _plot_attribution_metric(
        attribution_results,
        metric="top_k_overlap",
        title="Top-k Attribution Overlap Comparison",
        ylabel="Top-k Overlap",
        output_path=figures_path / "top_k_overlap_comparison.png",
    )


def plot_training_history(history: pd.DataFrame, output_path: str) -> None:
    """Compatibility helper for plotting a single run history."""

    output_file = Path(output_path)
    _ensure_directory(output_file.parent)
    figure, axes = plt.subplots(1, 3, figsize=(15, 4))
    metrics: Iterable[tuple[str, str, str]] = (
        ("loss", "Loss", "Loss"),
        ("accuracy", "Accuracy", "Accuracy"),
        ("f1_score", "F1-score", "F1-score"),
    )

    for axis, (column, title, ylabel) in zip(axes, metrics):
        if column in history.columns and not history.empty:
            axis.plot(history["round"], history[column], marker="o")
        else:
            axis.text(0.5, 0.5, f"No {column} data", ha="center", va="center", transform=axis.transAxes)
        axis.set_title(title)
        axis.set_xlabel("Round")
        axis.set_ylabel(ylabel)

    figure.tight_layout()
    figure.savefig(output_file, dpi=200)
    plt.close(figure)
