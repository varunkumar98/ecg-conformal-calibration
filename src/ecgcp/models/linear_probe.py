"""L2-regularised multi-label logistic regression (a linear probe), full-batch L-BFGS.

Objective per class matches sklearn ``LogisticRegression(C=C)`` divided by n:
    mean_i BCE(x_i w + b, y_i) + ||w||^2 / (2 C n)        (bias unpenalised)
All classes are fit jointly (they share nothing but the optimiser), which makes a
layer x C grid search over 768-d embeddings take seconds instead of minutes.
"""
from __future__ import annotations

import numpy as np
import torch


class Standardizer:
    """Per-feature z-scoring; fit on training rows only."""

    def fit(self, X: np.ndarray) -> "Standardizer":
        self.mean_ = X.mean(0)
        self.std_ = X.std(0) + 1e-6
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return ((X - self.mean_) / self.std_).astype(np.float32)


class LinearProbe:
    def __init__(self, C: float = 1.0, max_iter: int = 3000, tol: float = 1e-9):
        self.C, self.max_iter, self.tol = C, max_iter, tol

    def fit(self, X: np.ndarray, Y: np.ndarray) -> "LinearProbe":
        X = torch.as_tensor(X, dtype=torch.float64)
        Y = torch.as_tensor(Y, dtype=torch.float64)
        n, d = X.shape
        W = torch.zeros(d, Y.shape[1], dtype=torch.float64, requires_grad=True)
        b = torch.zeros(Y.shape[1], dtype=torch.float64, requires_grad=True)
        opt = torch.optim.LBFGS([W, b], lr=1, max_iter=self.max_iter, tolerance_grad=self.tol,
                                tolerance_change=1e-12, history_size=20, line_search_fn="strong_wolfe")
        lam = 1.0 / (2 * self.C * n)

        def closure():
            opt.zero_grad()
            loss = torch.nn.functional.binary_cross_entropy_with_logits(X @ W + b, Y, reduction="sum") / n
            loss = loss + lam * (W ** 2).sum()
            loss.backward()
            return loss

        opt.step(closure)
        self.coef_ = W.detach().numpy().T          # (n_classes, d), sklearn layout
        self.intercept_ = b.detach().numpy()
        self.n_iter_ = opt.state[opt._params[0]]["n_iter"]
        return self

    def decision_function(self, X: np.ndarray) -> np.ndarray:
        return np.asarray(X, np.float64) @ self.coef_.T + self.intercept_
