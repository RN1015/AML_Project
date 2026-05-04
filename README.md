# Federated Learning Simulation on Fashion-MNIST

This project provides a compact PyTorch scaffold for simulating heterogeneous federated learning on Fashion-MNIST with three model capacities:

- `small` MLP
- `medium` MLP
- `large` MLP

The simulation includes:

- Fashion-MNIST loading and preprocessing
- Heterogeneous client model assignment
- Non-IID client data partitioning with a Dirichlet split
- Local client training
- Federated aggregation across matching parameter names
- Evaluation and history tracking
- Basic interpretability with Integrated Gradients
- Plot generation for accuracy and loss trends

## Project Structure

- `main.py`: entry point for running the simulation
- `data.py`: dataset download, transforms, partitioning, and dataloaders
- `models.py`: small, medium, and large MLP definitions
- `client.py`: local client update logic
- `server.py`: global orchestration for rounds, evaluation, and logging
- `aggregation.py`: FedAvg-style aggregation utilities
- `interpretability.py`: Integrated Gradients helpers for sample explanations
- `metrics.py`: accuracy and summary metric utilities
- `utils.py`: seeding, logging, directory helpers, and config formatting
- `plots.py`: training curve plotting
- `requirements.txt`: Python dependencies

## Quick Start

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
python main.py
```

## Example Run

```bash
python main.py --rounds 3 --clients 9 --local-epochs 1 --batch-size 64
```

Artifacts are saved under `outputs/`:

- `history.csv`
- `training_curves.png`
- `interpretability_client_0.png`

## Notes

- The server maintains a single large-capacity global reference model and aggregates client updates into the overlapping parameter subspace. This keeps the code simple while still simulating heterogeneous model sizes.
- Small and medium clients only update the subset of weights that exists in their local architecture.
