"""
models/gat.py — Graph Attention Network (pure NumPy, 1 attention head).

Layer: h_i^{l+1} = σ( Σ_j α_{ij} W h_j )
       e_{ij}    = LeakyReLU( a^T [ Wh_i || Wh_j ] )
       α_{ij}    = softmax_j( e_{ij} )  (over neighbours of i, incl. self)
"""
from __future__ import annotations

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


# ------------------------------------------------------------------ #
# Activations
# ------------------------------------------------------------------ #

def leaky_relu(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x >= 0, x, alpha * x)


def leaky_relu_grad(x: np.ndarray, alpha: float = 0.2) -> np.ndarray:
    return np.where(x >= 0, 1.0, alpha)


def softmax_rows(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0.0, x)


def softmax(x: np.ndarray) -> np.ndarray:
    e = np.exp(x - x.max(axis=-1, keepdims=True))
    return e / e.sum(axis=-1, keepdims=True)


def cross_entropy_loss(probs: np.ndarray, labels: np.ndarray, mask: np.ndarray) -> float:
    n = mask.sum()
    c = np.clip(probs[mask], 1e-9, 1.0)
    return -np.log(c[np.arange(n), labels[mask]]).mean()


# ------------------------------------------------------------------ #
# GATLayer
# ------------------------------------------------------------------ #

class GATLayer:
    """Single GAT layer (1 head) with manual forward/backward."""

    def __init__(self, in_dim: int, out_dim: int, leaky_alpha: float = 0.2,
                 seed: int = 0) -> None:
        rng = np.random.default_rng(seed)
        limit_W = np.sqrt(6.0 / (in_dim + out_dim))
        self.W  = rng.uniform(-limit_W, limit_W, (in_dim, out_dim))
        self.a  = rng.uniform(-0.1, 0.1, (2 * out_dim,))   # attention vector
        self.leaky_alpha = leaky_alpha
        self.out_dim = out_dim

        # Adam state
        for name in ("W", "a"):
            param = getattr(self, name)
            setattr(self, f"m_{name}", np.zeros_like(param))
            setattr(self, f"v_{name}", np.zeros_like(param))
        self.t = 0
        self._cache: dict = {}

    # ---- forward -------------------------------------------------- #

    def forward(self, adj: np.ndarray, H: np.ndarray,
                activation: str = "relu") -> np.ndarray:
        """
        Parameters
        ----------
        adj  : (N, N) dense adjacency (0/1), with self-loops expected by caller
        H    : (N, in_dim)
        """
        N = H.shape[0]
        Wh = H @ self.W                            # (N, out_dim)

        # Attention coefficients
        # e_{ij} = LReLU( a^T [Wh_i || Wh_j] ) for all (i,j) pairs
        a_src = self.a[:self.out_dim]              # (out_dim,)
        a_dst = self.a[self.out_dim:]              # (out_dim,)

        e_src = (Wh * a_src).sum(axis=1, keepdims=True)   # (N, 1)
        e_dst = (Wh * a_dst).sum(axis=1, keepdims=True)   # (N, 1)
        E_raw = e_src + e_dst.T                    # (N, N) broadcast: e_src[i] + e_dst[j]
        E_lr  = leaky_relu(E_raw, self.leaky_alpha)

        # Mask non-edges (set to -inf before softmax)
        mask_mat = (adj > 0).astype(np.float64)
        E_masked = np.where(mask_mat > 0, E_lr, -1e9)

        # Row-wise softmax → attention weights
        alpha = softmax_rows(E_masked)             # (N, N)
        alpha = alpha * mask_mat                   # zero out non-edges

        # Aggregate
        H_out_lin = alpha @ Wh                    # (N, out_dim)

        if activation == "relu":
            H_out = relu(H_out_lin)
        elif activation == "softmax":
            H_out = softmax(H_out_lin)
        else:
            H_out = H_out_lin

        self._cache = {
            "adj": adj, "H": H, "Wh": Wh,
            "E_raw": E_raw, "E_lr": E_lr,
            "mask_mat": mask_mat, "alpha": alpha,
            "H_out_lin": H_out_lin, "H_out": H_out,
            "activation": activation,
            "e_src": e_src, "e_dst": e_dst,
        }
        return H_out

    # ---- backward ------------------------------------------------- #

    def backward(self, dH_out: np.ndarray) -> np.ndarray:
        c = self._cache
        adj       = c["adj"]
        H         = c["H"]
        Wh        = c["Wh"]
        E_raw     = c["E_raw"]
        E_lr      = c["E_lr"]
        mask_mat  = c["mask_mat"]
        alpha     = c["alpha"]
        H_out_lin = c["H_out_lin"]
        act       = c["activation"]
        N         = H.shape[0]

        # Activation grad
        if act == "relu":
            d_H_out_lin = dH_out * (H_out_lin > 0)
        elif act == "softmax":
            d_H_out_lin = dH_out        # caller provides dZ = p-y
        else:
            d_H_out_lin = dH_out

        # d(alpha @ Wh) / d_Wh and d_alpha
        dWh_agg  = alpha.T @ d_H_out_lin        # (N, out_dim)
        d_alpha  = d_H_out_lin @ Wh.T           # (N, N)

        # Backprop through row-softmax (simplified: ignore cross-terms between rows
        # for computational tractability in pure NumPy)
        d_E_masked = alpha * (d_alpha - (d_alpha * alpha).sum(axis=1, keepdims=True))
        d_E_masked *= mask_mat

        # Backprop through LeakyReLU
        d_E_raw = d_E_masked * leaky_relu_grad(E_raw, self.leaky_alpha)

        # e_src[i] + e_dst[j] — gradient flows to both
        d_e_src = d_E_raw.sum(axis=1, keepdims=True)    # (N, 1)
        d_e_dst = d_E_raw.sum(axis=0, keepdims=True).T  # (N, 1)

        a_src = self.a[:self.out_dim]
        a_dst = self.a[self.out_dim:]

        d_Wh_from_attn_src = d_e_src * a_src[np.newaxis, :]   # (N, out_dim)
        d_Wh_from_attn_dst = d_e_dst * a_dst[np.newaxis, :]   # (N, out_dim)

        da_src = (d_e_src * Wh).sum(axis=0)    # (out_dim,)
        da_dst = (d_e_dst * Wh).sum(axis=0)    # (out_dim,)
        self.da = np.concatenate([da_src, da_dst])

        dWh = dWh_agg + d_Wh_from_attn_src + d_Wh_from_attn_dst
        self.dW = H.T @ dWh
        dH = dWh @ self.W.T
        return dH

    # ---- optimiser ------------------------------------------------ #

    def adam_update(self, lr: float = 0.01, beta1: float = 0.9,
                    beta2: float = 0.999, eps: float = 1e-8) -> None:
        self.t += 1
        for name, grad_name in [("W", "dW"), ("a", "da")]:
            param = getattr(self, name)
            grad  = getattr(self, grad_name)
            m = getattr(self, f"m_{name}")
            v = getattr(self, f"v_{name}")
            m[:] = beta1 * m + (1 - beta1) * grad
            v[:] = beta2 * v + (1 - beta2) * grad ** 2
            m_hat = m / (1 - beta1 ** self.t)
            v_hat = v / (1 - beta2 ** self.t)
            param -= lr * m_hat / (np.sqrt(v_hat) + eps)


# ------------------------------------------------------------------ #
# GAT model
# ------------------------------------------------------------------ #

class GAT:
    """Two-layer GAT for node classification."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int,
                 num_layers: int = 2, seed: int = 42) -> None:
        dims = [in_dim] + [hidden_dim] * (num_layers - 1) + [out_dim]
        self.layers = [
            GATLayer(dims[i], dims[i + 1], seed=seed + i)
            for i in range(len(dims) - 1)
        ]

    def _adj_with_self_loops(self, adj: np.ndarray) -> np.ndarray:
        return np.clip(adj + np.eye(adj.shape[0]), 0, 1)

    def forward(self, adj: np.ndarray, X: np.ndarray) -> np.ndarray:
        adj_sl = self._adj_with_self_loops(adj)
        H = X
        for i, layer in enumerate(self.layers):
            is_last = (i == len(self.layers) - 1)
            act = "softmax" if is_last else "relu"
            H = layer.forward(adj_sl, H, activation=act)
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
    model = GAT(in_dim=g.node_features.shape[1], hidden_dim=16, out_dim=4)

    for ep in range(50):
        loss = model.loss_and_grad(A, g.node_features, g.node_labels, g.train_mask)
        model.step(lr=0.01)
        if ep % 10 == 0:
            preds = model.predict(A, g.node_features)
            acc = (preds[g.test_mask] == g.node_labels[g.test_mask]).mean()
            print(f"Ep {ep:3d}  loss={loss:.4f}  test_acc={acc:.3f}")
