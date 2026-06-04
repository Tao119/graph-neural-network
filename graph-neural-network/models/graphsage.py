"""
models/graphsage.py — GraphSAGE with mean aggregation (pure NumPy).

Layer: h_v^{l+1} = σ( W · CONCAT(h_v^l, AGG({h_u | u∈N(v)})) )
AGG  = element-wise mean of neighbour features.
"""
from __future__ import annotations

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------ #
# Activations
# ------------------------------------------------------------------ #

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy_loss(probs: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    c = np.clip(probs[mask], 1e-9, 1.0)
    n = mask.sum()
    return -np.log(c[np.arange(n), labels[mask]]).mean()


# ------------------------------------------------------------------ #
# Mean Aggregator
# ------------------------------------------------------------------ #

class MeanAggregator:
    """Aggregate neighbour features via row-normalised adjacency."""

    def aggregate(self, adj: np.ndarray, H: np.ndarray) -> np.ndarray:
        """Return mean of neighbour features for each node.

        Parameters
        ----------
        adj : (N, N)  adjacency matrix (no self-loops; diagonal = 0 preferred)
        H   : (N, F)  current node features
        """
        # Row-normalise: each row sums to 1 (or 0 for isolated nodes)
        deg = adj.sum(axis=1, keepdims=True)          # (N, 1)
        deg_safe = np.where(deg > 0, deg, 1.0)
        A_norm = adj / deg_safe                       # (N, N)
        agg = A_norm @ H                              # (N, F)
        self._cache = {"A_norm": A_norm, "H": H}
        return agg

    def backward(self, d_agg: np.ndarray) -> np.ndarray:
        """Gradient w.r.t. H."""
        A_norm = self._cache["A_norm"]
        return A_norm.T @ d_agg


# ------------------------------------------------------------------ #
# SAGELayer
# ------------------------------------------------------------------ #

class SAGELayer:
    """Single GraphSAGE layer with forward/backward."""

    def __init__(self, in_dim: int, out_dim: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        # W operates on [h_self || h_agg] → (2*in_dim, out_dim)
        limit = np.sqrt(6.0 / (2 * in_dim + out_dim))
        self.W = rng.uniform(-limit, limit, (2 * in_dim, out_dim))
        self.b = np.zeros(out_dim)
        self.aggregator = MeanAggregator()

        # Adam moments
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t = 0
        self._cache: dict = {}

    def forward(self, adj: np.ndarray, H: np.ndarray,
                activation: str = "relu") -> np.ndarray:
        agg   = self.aggregator.aggregate(adj, H)     # (N, in_dim)
        concat = np.concatenate([H, agg], axis=1)     # (N, 2*in_dim)
        Z      = concat @ self.W + self.b             # (N, out_dim)

        if activation == "relu":
            H_out = relu(Z)
        elif activation == "softmax":
            H_out = softmax(Z)
        else:
            H_out = Z

        self._cache = {"adj": adj, "H": H, "agg": agg,
                       "concat": concat, "Z": Z, "H_out": H_out,
                       "activation": activation}
        return H_out

    def backward(self, dH_out: np.ndarray) -> np.ndarray:
        Z      = self._cache["Z"]
        concat = self._cache["concat"]
        H      = self._cache["H"]
        agg    = self._cache["agg"]
        adj    = self._cache["adj"]
        act    = self._cache["activation"]
        in_dim = H.shape[1]

        if act == "relu":
            dZ = dH_out * (Z > 0)
        elif act == "softmax":
            dZ = dH_out
        else:
            dZ = dH_out

        self.dW = concat.T @ dZ                       # (2*in_dim, out_dim)
        self.db = dZ.sum(axis=0)
        d_concat = dZ @ self.W.T                      # (N, 2*in_dim)

        d_H_self = d_concat[:, :in_dim]
        d_agg    = d_concat[:, in_dim:]

        d_H_from_agg = self.aggregator.backward(d_agg)
        dH = d_H_self + d_H_from_agg
        return dH

    def adam_update(self, lr: float = 0.01, beta1: float = 0.9,
                    beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.t += 1
        for param, grad, m, v in [
            (self.W, self.dW, self.mW, self.vW),
            (self.b, self.db, self.mb, self.vb),
        ]:
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * grad ** 2
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ------------------------------------------------------------------ #
# GraphSAGE model
# ------------------------------------------------------------------ #

class GraphSAGE:
    """Multi-layer GraphSAGE for node classification."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, seed: int = 42) -> None:
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = [
            SAGELayer(dims[i], dims[i + 1], seed=seed + i)
            for i in range(len(dims) - 1)
        ]

    def forward(self, adj: np.ndarray, X: np.ndarray) -> np.ndarray:
        H = X
        for i, layer in enumerate(self.layers):
            is_last = i == len(self.layers) - 1
            act = "softmax" if is_last else "relu"
            H = layer.forward(adj, H, activation=act)
        return H

    def loss_and_grad(self, adj: np.ndarray, X: np.ndarray,
                      labels: np.ndarray, mask: np.ndarray) -> float:
        probs = self.forward(adj, X)
        loss  = cross_entropy_loss(probs, labels, mask)

        N, C = probs.shape
        dZ = probs.copy()
        dZ[np.arange(N), labels] -= 1.0
        dZ[~mask] = 0.0
        dZ /= mask.sum()

        grad = dZ
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return loss

    def step(self, lr: float = 0.01) -> None:
        for layer in self.layers:
            layer.adam_update(lr=lr)

    def predict(self, adj: np.ndarray, X: np.ndarray) -> np.ndarray:
        return self.forward(adj, X).argmax(axis=1)


# ------------------------------------------------------------------ #
# __main__
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    from datasets.karate import load_karate

    g = load_karate()
    A = g.adjacency_matrix()
    model = GraphSAGE(in_dim=g.node_features.shape[1], hidden_dim=16, out_dim=4)

    for ep in range(50):
        loss = model.loss_and_grad(A, g.node_features, g.node_labels, g.train_mask)
        model.step(lr=0.01)
        if ep % 10 == 0:
            preds = model.predict(A, g.node_features)
            acc = (preds[g.test_mask] == g.node_labels[g.test_mask]).mean()
            print(f"Ep {ep:3d}  loss={loss:.4f}  test_acc={acc:.3f}")
