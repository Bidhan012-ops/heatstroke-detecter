"""Compact edge neural network (5-24-12-1) implemented in pure NumPy.

Architecture matches specification literally:
- Input dimension: 5 (standardized features fit on training fold only)
- Hidden layers: 24 -> 12 with ReLU activations
- Output layer: 1 neuron with sigmoid activation
- Loss: class-weighted binary cross-entropy (+ optional L2 weight decay)
- Optimizer: Adam
- Early stopping: best validation weighted BCE on held-out validation users
- Total trainable parameters: (5*24 + 24) + (24*12 + 12) + (12*1 + 1) = 457
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


def _sigmoid(z: np.ndarray) -> np.ndarray:
    z_clip = np.clip(z, -50.0, 50.0)
    return 1.0 / (1.0 + np.exp(-z_clip))


def _weighted_bce(y_true: np.ndarray, y_prob: np.ndarray, sample_w: np.ndarray) -> float:
    eps = 1e-7
    p = np.clip(y_prob, eps, 1.0 - eps)
    loss = -(y_true * np.log(p) + (1.0 - y_true) * np.log(1.0 - p))
    return float(np.sum(sample_w * loss) / np.sum(sample_w))


@dataclass
class EdgeMLP:
    """Deterministic NumPy implementation of the 5-24-12-1 edge MLP classifier."""

    n_features: int = 5
    hidden1: int = 24
    hidden2: int = 12
    learning_rate: float = 0.005
    weight_decay: float = 1e-4
    batch_size: int = 64
    max_epochs: int = 200
    patience: int = 20
    pos_weight_scale: float = 1.0
    random_seed: int = 42

    def __post_init__(self) -> None:
        self.params_: dict[str, np.ndarray] = {}
        self.best_epoch_: int = 0
        self.best_val_loss_: float = float("inf")
        self.class_weight_pos_: float = 1.0
        self.class_weight_neg_: float = 1.0
        self.history_: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    @property
    def n_parameters(self) -> int:
        return (
            self.n_features * self.hidden1
            + self.hidden1
            + self.hidden1 * self.hidden2
            + self.hidden2
            + self.hidden2
            + 1
        )

    def _init_weights(self, rng: np.random.Generator) -> dict[str, np.ndarray]:
        return {
            "W1": rng.normal(0.0, np.sqrt(2.0 / self.n_features), (self.n_features, self.hidden1)).astype(np.float64),
            "b1": np.zeros(self.hidden1, dtype=np.float64),
            "W2": rng.normal(0.0, np.sqrt(2.0 / self.hidden1), (self.hidden1, self.hidden2)).astype(np.float64),
            "b2": np.zeros(self.hidden2, dtype=np.float64),
            "W3": rng.normal(0.0, np.sqrt(2.0 / self.hidden2), (self.hidden2, 1)).astype(np.float64),
            "b3": np.zeros(1, dtype=np.float64),
        }

    def _forward(
        self, X: np.ndarray, params: dict[str, np.ndarray]
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        z1 = X @ params["W1"] + params["b1"]
        a1 = np.maximum(0.0, z1)
        z2 = a1 @ params["W2"] + params["b2"]
        a2 = np.maximum(0.0, z2)
        z3 = a2 @ params["W3"] + params["b3"]
        p = _sigmoid(z3).reshape(-1)
        return z1, a1, z2, a2, p

    def fit(
        self,
        X_train: np.ndarray,
        y_train: np.ndarray,
        X_val: np.ndarray,
        y_val: np.ndarray,
    ) -> "EdgeMLP":
        """Fit network using class-weighted BCE and early stopping on validation users."""
        X_tr = np.asarray(X_train, dtype=np.float64)
        y_tr = np.asarray(y_train, dtype=np.float64).reshape(-1)
        X_va = np.asarray(X_val, dtype=np.float64)
        y_va = np.asarray(y_val, dtype=np.float64).reshape(-1)

        if X_tr.shape[1] != self.n_features:
            raise ValueError(f"Expected {self.n_features} features; got {X_tr.shape[1]}")

        # Balanced class weights (with optional positive multiplier for recall emphasis)
        n_pos = max(float(np.sum(y_tr == 1)), 1.0)
        n_neg = max(float(np.sum(y_tr == 0)), 1.0)
        n_tot = n_pos + n_neg
        self.class_weight_pos_ = (n_tot / (2.0 * n_pos)) * self.pos_weight_scale
        self.class_weight_neg_ = n_tot / (2.0 * n_neg)

        w_tr = np.where(y_tr == 1.0, self.class_weight_pos_, self.class_weight_neg_)
        w_va = np.where(y_va == 1.0, self.class_weight_pos_, self.class_weight_neg_)

        rng = np.random.default_rng(self.random_seed)
        params = self._init_weights(rng)

        # Adam states
        m = {k: np.zeros_like(v) for k, v in params.items()}
        v = {k: np.zeros_like(v) for k, v in params.items()}
        beta1, beta2, eps = 0.9, 0.999, 1e-8
        step = 0

        best_params = {k: arr.copy() for k, arr in params.items()}
        best_val_loss = float("inf")
        best_epoch = 0
        epochs_no_improve = 0
        self.history_ = {"train_loss": [], "val_loss": []}

        n_samples = X_tr.shape[0]
        for epoch in range(1, self.max_epochs + 1):
            perm = rng.permutation(n_samples)
            for start in range(0, n_samples, self.batch_size):
                idx = perm[start : start + self.batch_size]
                xb = X_tr[idx]
                yb = y_tr[idx]
                wb = w_tr[idx]
                w_sum = float(np.sum(wb))

                z1, a1, z2, a2, p = self._forward(xb, params)
                # d(weighted BCE)/dz3 = w_i * (p_i - y_i) / sum(w)
                dz3 = (wb * (p - yb) / w_sum).reshape(-1, 1)

                grads = {
                    "W3": a2.T @ dz3 + self.weight_decay * params["W3"],
                    "b3": np.sum(dz3, axis=0),
                }
                da2 = dz3 @ params["W3"].T
                dz2 = da2 * (z2 > 0.0)
                grads["W2"] = a1.T @ dz2 + self.weight_decay * params["W2"]
                grads["b2"] = np.sum(dz2, axis=0)
                da1 = dz2 @ params["W2"].T
                dz1 = da1 * (z1 > 0.0)
                grads["W1"] = xb.T @ dz1 + self.weight_decay * params["W1"]
                grads["b1"] = np.sum(dz1, axis=0)

                step += 1
                bc1 = 1.0 - beta1**step
                bc2 = 1.0 - beta2**step
                for k in params:
                    g = grads[k]
                    m[k] = beta1 * m[k] + (1.0 - beta1) * g
                    v[k] = beta2 * v[k] + (1.0 - beta2) * (g * g)
                    m_hat = m[k] / bc1
                    v_hat = v[k] / bc2
                    params[k] -= self.learning_rate * m_hat / (np.sqrt(v_hat) + eps)

            _, _, _, _, p_tr = self._forward(X_tr, params)
            _, _, _, _, p_va = self._forward(X_va, params)
            tr_loss = _weighted_bce(y_tr, p_tr, w_tr)
            va_loss = _weighted_bce(y_va, p_va, w_va)
            self.history_["train_loss"].append(tr_loss)
            self.history_["val_loss"].append(va_loss)

            if va_loss < best_val_loss - 1e-6:
                best_val_loss = va_loss
                best_epoch = epoch
                best_params = {k: arr.copy() for k, arr in params.items()}
                epochs_no_improve = 0
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= self.patience:
                    break

        self.params_ = best_params
        self.best_epoch_ = best_epoch
        self.best_val_loss_ = best_val_loss
        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        """Return (n_samples, 2) array of [P(class=0), P(class=1)]."""
        X_arr = np.asarray(X, dtype=np.float64)
        _, _, _, _, p1 = self._forward(X_arr, self.params_)
        p0 = 1.0 - p1
        return np.column_stack([p0, p1])

    def predict_positive_proba(self, X: np.ndarray) -> np.ndarray:
        return self.predict_proba(X)[:, 1]

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_positive_proba(X) >= threshold).astype(np.int64)

    def to_dict(self) -> dict[str, Any]:
        return {
            "architecture": [self.n_features, self.hidden1, self.hidden2, 1],
            "activations": ["relu", "relu", "sigmoid"],
            "n_parameters": self.n_parameters,
            "learning_rate": self.learning_rate,
            "weight_decay": self.weight_decay,
            "batch_size": self.batch_size,
            "pos_weight_scale": self.pos_weight_scale,
            "class_weight_pos": self.class_weight_pos_,
            "class_weight_neg": self.class_weight_neg_,
            "best_epoch": self.best_epoch_,
            "best_val_loss": self.best_val_loss_,
            "weights": {k: v.tolist() for k, v in self.params_.items()},
        }

    def save_json(self, path: Path) -> Path:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(), indent=2), encoding="utf-8")
        return path

    @classmethod
    def from_json(cls, path: Path) -> "EdgeMLP":
        raw = json.loads(path.read_text(encoding="utf-8"))
        arch = raw["architecture"]
        mlp = cls(
            n_features=int(arch[0]),
            hidden1=int(arch[1]),
            hidden2=int(arch[2]),
            learning_rate=float(raw["learning_rate"]),
            weight_decay=float(raw["weight_decay"]),
            batch_size=int(raw["batch_size"]),
            pos_weight_scale=float(raw["pos_weight_scale"]),
        )
        mlp.class_weight_pos_ = float(raw["class_weight_pos"])
        mlp.class_weight_neg_ = float(raw["class_weight_neg"])
        mlp.best_epoch_ = int(raw["best_epoch"])
        mlp.best_val_loss_ = float(raw["best_val_loss"])
        mlp.params_ = {k: np.asarray(v, dtype=np.float64) for k, v in raw["weights"].items()}
        return mlp
