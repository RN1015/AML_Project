from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


TRAINING_FILES = [
    "homogeneous_fedavg.csv",
    "heterogeneous_no_expansion.csv",
    "flame_expansion.csv",
]
ATTRIBUTION_FILE = "attribution_similarity.csv"

FIGSIZE = (6, 4)
TITLE_SIZE = 16
LABEL_SIZE = 14
TICK_SIZE = 12
LEGEND_SIZE = 11
LINE_WIDTH = 2.2
MARKER_SIZE = 6


def read_csv_if_nonempty(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None

    dataframe = pd.read_csv(path)
    if dataframe.empty:
        return None

    return dataframe


def load_training_results(results_dir: Path) -> pd.DataFrame:
    frames: list[pd.DataFrame] = []

    for filename in TRAINING_FILES:
        dataframe = read_csv_if_nonempty(results_dir / filename)
        if dataframe is not None:
            frames.append(dataframe)

    if not frames:
        return pd.DataFrame(columns=["round", "method", "accuracy", "f1_score", "loss"])

    combined = pd.concat(frames, ignore_index=True)
    return combined.sort_values(["method", "round"]).reset_index(drop=True)


def style_axis(axis: plt.Axes, title: str, xlabel: str, ylabel: str) -> None:
    # axis.set_title(title, fontsize=TITLE_SIZE, fontweight="bold")
    axis.set_xlabel(xlabel, fontsize=LABEL_SIZE)
    axis.set_ylabel(ylabel, fontsize=LABEL_SIZE)
    axis.tick_params(axis="both", labelsize=TICK_SIZE)
    axis.grid(True, alpha=0.3)


def save_line_plot(
    dataframe: pd.DataFrame,
    metric: str,
    title: str,
    ylabel: str,
    output_path: Path,
    empty_message: str,
) -> None:
    figure, axis = plt.subplots(figsize=FIGSIZE)

    if not dataframe.empty:
        for method, method_frame in dataframe.groupby("method"):
            axis.plot(
                method_frame["round"],
                method_frame[metric],
                marker="o",
                markersize=MARKER_SIZE,
                linewidth=LINE_WIDTH,
                label=method,
            )
        axis.legend(fontsize=LEGEND_SIZE)
    else:
        axis.text(0.5, 0.5, empty_message, ha="center", va="center", fontsize=LABEL_SIZE, transform=axis.transAxes)

    style_axis(axis, title, "Federated Round", ylabel)
    figure.tight_layout()
    figure.savefig(output_path, dpi=300, bbox_inches="tight")
    plt.close(figure)


def generate_comparison_plots(results_dir: Path, figures_dir: Path) -> None:
    figures_dir.mkdir(parents=True, exist_ok=True)

    training_results = load_training_results(results_dir)
    attribution_results = read_csv_if_nonempty(results_dir / ATTRIBUTION_FILE)
    if attribution_results is None:
        attribution_results = pd.DataFrame(
            columns=["method", "round", "cosine_similarity", "spearman_correlation", "top_k_overlap"]
        )
    else:
        attribution_results = attribution_results.sort_values(["method", "round"]).reset_index(drop=True)

    save_line_plot(
        training_results,
        metric="accuracy",
        title="Accuracy vs Federated Round",
        ylabel="Accuracy",
        output_path=figures_dir / "accuracy_vs_round.png",
        empty_message="No training results available",
    )
    save_line_plot(
        training_results,
        metric="f1_score",
        title="F1-score vs Federated Round",
        ylabel="F1-score",
        output_path=figures_dir / "f1_score_vs_round.png",
        empty_message="No training results available",
    )
    save_line_plot(
        training_results,
        metric="loss",
        title="Loss vs Federated Round",
        ylabel="Loss",
        output_path=figures_dir / "loss_vs_round.png",
        empty_message="No training results available",
    )
    save_line_plot(
        attribution_results,
        metric="cosine_similarity",
        title="Attribution Cosine Similarity Comparison",
        ylabel="Cosine Similarity",
        output_path=figures_dir / "attribution_cosine_similarity.png",
        empty_message="No attribution results available",
    )
    save_line_plot(
        attribution_results,
        metric="spearman_correlation",
        title="Spearman Correlation Comparison",
        ylabel="Spearman Correlation",
        output_path=figures_dir / "spearman_correlation_comparison.png",
        empty_message="No attribution results available",
    )
    save_line_plot(
        attribution_results,
        metric="top_k_overlap",
        title="Top-k Attribution Overlap Comparison",
        ylabel="Top-k Overlap",
        output_path=figures_dir / "top_k_overlap_comparison.png",
        empty_message="No attribution results available",
    )


def generate_history_plots(history_csv: Path, figures_dir: Path) -> None:
    history = read_csv_if_nonempty(history_csv)
    if history is None:
        return

    for metric, title, ylabel in (
        ("loss", "Loss", "Loss"),
        ("accuracy", "Accuracy", "Accuracy"),
        ("f1_score", "F1-score", "F1-score"),
    ):
        if metric not in history.columns:
            continue

        figure, axis = plt.subplots(figsize=FIGSIZE)
        axis.plot(
            history["round"],
            history[metric],
            marker="o",
            markersize=MARKER_SIZE,
            linewidth=LINE_WIDTH,
        )
        style_axis(axis, title, "Round", ylabel)
        figure.tight_layout()
        figure.savefig(figures_dir / f"history_{metric}.png", dpi=300, bbox_inches="tight")
        plt.close(figure)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Regenerate project plots with 6x4 size and larger text.")
    parser.add_argument("--results-dir", default="results", help="Directory containing result CSV files.")
    parser.add_argument("--figures-dir", default="figures_large_text", help="Directory where new plots will be saved.")
    parser.add_argument("--history-csv", default=None, help="Optional history.csv path for single-run metric plots.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    results_dir = Path(args.results_dir)
    figures_dir = Path(args.figures_dir)

    generate_comparison_plots(results_dir=results_dir, figures_dir=figures_dir)

    if args.history_csv is not None:
        generate_history_plots(history_csv=Path(args.history_csv), figures_dir=figures_dir)

    print(f"Saved large-text plots to {figures_dir}")


if __name__ == "__main__":
    main()
