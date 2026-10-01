from __future__ import annotations
from typing import Any, Mapping
import numpy as np
import torch
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from torch.utils.data import DataLoader, TensorDataset
from .base import FederatedModelAdapter
from ..model import BinaryClassifier


class ToyModelAdapter(FederatedModelAdapter):
    def __init__(self, num_features=20, seed=42):
        torch.manual_seed(seed)
        self.model = BinaryClassifier(num_features)

    def get_parameters(self):
        return [v.detach().cpu().numpy().copy() for v in self.model.state_dict().values()]

    def set_parameters(self, parameters):
        state = self.model.state_dict()
        state.update({k: torch.tensor(v, dtype=state[k].dtype) for k, v in zip(state, parameters)})
        self.model.load_state_dict(state)

    def train(self, data, config: Mapping[str, Any]):
        X, y = data
        loader = DataLoader(TensorDataset(torch.from_numpy(X), torch.from_numpy(y)),
                            batch_size=int(config.get("batch_size", 32)), shuffle=True)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=float(config.get("learning_rate", .001)))
        loss_fn = torch.nn.BCEWithLogitsLoss()
        self.model.train(); losses = []
        for _ in range(int(config.get("local_epochs", 1))):
            for xb, yb in loader:
                optimizer.zero_grad(); loss = loss_fn(self.model(xb), yb); loss.backward(); optimizer.step()
                losses.append(float(loss.detach()))
        return {"train_loss": float(np.mean(losses)) if losses else 0.0}

    def evaluate(self, data):
        X, y = data
        self.model.eval()
        with torch.no_grad():
            logits = self.model(torch.from_numpy(X)); loss = torch.nn.functional.binary_cross_entropy_with_logits(logits, torch.from_numpy(y))
            pred = (torch.sigmoid(logits).numpy() >= .5).astype(int)
        return {"validation_loss": float(loss), "accuracy": float(accuracy_score(y, pred)),
                "precision": float(precision_score(y, pred, zero_division=0)),
                "recall": float(recall_score(y, pred, zero_division=0)),
                "f1": float(f1_score(y, pred, zero_division=0))}
