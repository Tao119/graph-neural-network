"""
models/gcn.py — Graph Convolutional Network (pure NumPy).

Layer: H^{l+1} = σ( Â H^l W^l )
where Â = D^{-1/2}(A+I)D^{-1/2}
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


def relu_grad(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(np.float64)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy_loss(probs: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    n = mask.sum()
    clipped = np.clip(probs[mask], 1e-9, 1.0)
    return -np.log(clipped[np.arange(n), labels[mask]]).mean()


# ------------------------------------------------------------------ #
# GCNLayer
# ------------------------------------------------------------------ #

class GCNLayer:
    """Single GCN propagation layer with manual forward/backward."""

    def __init__(self, in_dim: int, out_dim: int, seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        # Xavier initialisation
        limit = np.sqrt(6.0 / (in_dim + out_dim))
        self.W = rng.uniform(-limit, limit, (in_dim, out_dim))
        self.b = np.zeros(out_dim)
        # Adam moments
        self.mW = np.zeros_like(self.W)
        self.vW = np.zeros_like(self.W)
        self.mb = np.zeros_like(self.b)
        self.vb = np.zeros_like(self.b)
        self.t = 0
        # cache for backward
        self._cache: dict = {}

    def forward(self, A_hat: np.ndarray, H: np.ndarray, activation: str = "relu") -> np.ndarray:
        """H_out = σ(Â H W + b)"""
        AH = A_hat @ H                      # (N, in_dim)
        Z  = AH @ self.W + self.b           # (N, out_dim)
        if activation == "relu":
            H_out = relu(Z)
        elif activation == "softmax":
            H_out = softmax(Z)
        else:
            H_out = Z
        self._cache = {"A_hat": A_hat, "H": H, "AH": AH, "Z": Z,
                       "H_out": H_out, "activation": activation}
        return H_out

    def backward(self, dH_out: np.ndarray) -> np.ndarray:
        """Return gradient w.r.t. H (input node features)."""
        A_hat = self._cache["A_hat"]
        AH    = self._cache["AH"]
        Z     = self._cache["Z"]
        act   = self._cache["activation"]
        H     = self._cache["H"]

        if act == "relu":
            dZ = dH_out * relu_grad(Z)
        elif act == "softmax":
            # For cross-entropy + softmax the caller passes dZ = p - y already
            dZ = dH_out
        else:
            dZ = dH_out

        self.dW = AH.T @ dZ                   # (in_dim, out_dim)
        self.db = dZ.sum(axis=0)              # (out_dim,)
        dAH = dZ @ self.W.T                   # (N, in_dim)
        dH  = A_hat.T @ dAH                   # (N, in_dim)
        return dH

    def adam_update(self, lr: float = 0.01, beta1: float = 0.9,
                    beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.t += 1
        for param, grad, m, v, key in [
            (self.W, self.dW, self.mW, self.vW, "W"),
            (self.b, self.db, self.mb, self.vb, "b"),
        ]:
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * grad ** 2
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ------------------------------------------------------------------ #
# GCN model
# ------------------------------------------------------------------ #

class GCN:
    """Multi-layer GCN for node classification."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, seed: int = 42) -> None:
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = [
            GCNLayer(dims[i], dims[i + 1], seed=seed + i)
            for i in range(len(dims) - 1)
        ]
        self.num_layers = num_layers

    def forward(self, A_hat: np.ndarray, X: np.ndarray) -> np.ndarray:
        H = X
        for i, layer in enumerate(self.layers):
            is_last = (i == len(self.layers) - 1)
            act = "softmax" if is_last else "relu"
            H = layer.forward(A_hat, H, activation=act)
        return H   # (N, num_classes) probabilities

    def loss_and_grad(self, A_hat: np.ndarray, X: np.ndarray,
                      labels: np.ndarray, mask: np.ndarray) -> float:
        probs = self.forward(A_hat, X)
        loss  = cross_entropy_loss(probs, labels, mask)

        # Gradient of cross-entropy+softmax: dL/dZ = p - y (masked)
        N, C = probs.shape
        dZ = probs.copy()
        idx = np.arange(N)
        dZ[idx, labels] -= 1.0
        dZ[~mask] = 0.0
        dZ /= mask.sum()

        grad = dZ
        for layer in reversed(self.layers):
            grad = layer.backward(grad)
        return loss

    def step(self, lr: float = 0.01) -> None:
        for layer in self.layers:
            layer.adam_update(lr=lr)

    def predict(self, A_hat: np.ndarray, X: np.ndarray) -> np.ndarray:
        probs = self.forward(A_hat, X)
        return probs.argmax(axis=1)


# ------------------------------------------------------------------ #
# __main__ smoke-test
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    from graph import Graph, from_edge_list
    from datasets.karate import load_karate

    g = load_karate()
    A_hat = g.normalized_adjacency()
    model = GCN(in_dim=g.node_features.shape[1], hidden_dim=16, out_dim=4)

    for ep in range(50):
        loss = model.loss_and_grad(A_hat, g.node_features, g.node_labels, g.train_mask)
        model.step(lr=0.01)
        if ep % 10 == 0:
            preds = model.predict(A_hat, g.node_features)
            acc = (preds[g.test_mask] == g.node_labels[g.test_mask]).mean()
            print(f"Ep {ep:3d}  loss={loss:.4f}  test_acc={acc:.3f}")
