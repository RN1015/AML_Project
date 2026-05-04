from __future__ import annotations

from dataclasses import dataclass
from typing import OrderedDict

import torch
from torch import nn

from metrics import classification_metrics
from models import extract_state_dict, get_model, load_compatible_state_dict


@dataclass
class ClientResult:
    client_id: int
    model_size: str
    num_examples: int
    state_dict: OrderedDict[str, torch.Tensor]
    train_loss: float
    train_accuracy: float


class Client:
    def __init__(self, client_id: int, model: nn.Module, train_loader, device: str) -> None:
        self.client_id = client_id
        self.model = model.to(device)
        self.train_loader = train_loader
        self.device = device
        self.last_train_loss = 0.0
        self.last_train_accuracy = 0.0

    def train(self, epochs: int = 1, lr: float = 1e-3):
        self.model.train()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=lr)
        criterion = nn.CrossEntropyLoss()

        total_loss = 0.0
        total_correct = 0
        total_examples = 0

        for _ in range(epochs):
            for inputs, targets in self.train_loader:
                inputs = inputs.to(self.device)
                targets = targets.to(self.device)

                optimizer.zero_grad()
                logits = self.model(inputs)
                loss = criterion(logits, targets)
                loss.backward()
                optimizer.step()

                batch_size = targets.size(0)
                total_examples += batch_size
                total_loss += loss.item() * batch_size
                total_correct += (logits.argmax(dim=1) == targets).sum().item()

        metrics = classification_metrics(total_loss, total_correct, total_examples)
        self.last_train_loss = metrics["loss"]
        self.last_train_accuracy = metrics["accuracy"]
        return extract_state_dict(self.model), total_examples


class FederatedClient(Client):
    def __init__(self, client_id: int, model_size: str, dataloader, device: str) -> None:
        self.model_size = model_size
        model = get_model(model_size)
        super().__init__(client_id=client_id, model=model, train_loader=dataloader, device=device)

    def fit(self, global_state, epochs: int, lr: float) -> ClientResult:
        load_compatible_state_dict(self.model, global_state)
        state_dict, total_examples = self.train(epochs=epochs, lr=lr)
        return ClientResult(
            client_id=self.client_id,
            model_size=self.model_size,
            num_examples=total_examples,
            state_dict=state_dict,
            train_loss=self.last_train_loss,
            train_accuracy=self.last_train_accuracy,
        )

    def train_local(self, epochs: int, lr: float):
        return self.train(epochs=epochs, lr=lr)
