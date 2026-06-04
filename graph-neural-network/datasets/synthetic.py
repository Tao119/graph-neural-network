"""
datasets/synthetic.py — Synthetic graph dataset generators.

Provides:
- random_graph()      Erdős–Rényi with community structure
- stochastic_block()  Stochastic Block Model
"""
from __future__ import annotations

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graph import Graph, from_edge_list


def stochastic_block(
    n_nodes_per_class: int = 30,
    n_classes: int = 4,
    p_intra: float = 0.4,
    p_inter: float = 0.02,
    n_features: int = 8,
    n_train_per_class: int = 5,
    seed: int = 42,
) -> Graph:
    """Stochastic Block Model dataset."""
    rng  = np.random.default_rng(seed)
    N    = n_nodes_per_class * n_classes
    labels = np.repeat(np.arange(n_classes), n_nodes_per_class).astype(np.int64)

    edges: list[tuple[int, int]] = []
    for i in range(N):
        for j in range(i + 1, N):
            p = p_intra if labels[i] == labels[j] else p_inter
            if rng.random() < p:
                edges.append((i, j))

    # Node features: class-specific Gaussian + noise
    feats = np.zeros((N, n_features))
    for c in range(n_classes):
        idx   = np.where(labels == c)[0]
        mean  = rng.standard_normal(n_features) * 2
        feats[idx] = mean + rng.standard_normal((len(idx), n_features)) * 0.5

    # Masks
    train = np.zeros(N, dtype=bool)
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        chosen = rng.choice(idx, size=min(n_train_per_class, len(idx)), replace=False)
        train[chosen] = True
    test = ~train

    return from_edge_list(edges, feats, labels, train, test)


def random_graph(n_nodes: int = 100, p: float = 0.1, n_features: int = 8,
                 n_classes: int = 2, seed: int = 0) -> Graph:
    """Erdős–Rényi random graph with random node labels."""
    rng    = np.random.default_rng(seed)
    labels = rng.integers(0, n_classes, size=n_nodes).astype(np.int64)
    edges: list[tuple[int, int]] = []
    for i in range(n_nodes):
        for j in range(i + 1, n_nodes):
            if rng.random() < p:
                edges.append((i, j))
    feats = rng.standard_normal((n_nodes, n_features))
    train = np.zeros(n_nodes, dtype=bool)
    for c in range(n_classes):
        idx = np.where(labels == c)[0]
        if len(idx) > 0:
            train[rng.choice(idx)] = True
    test = ~train
    return from_edge_list(edges, feats, labels, train, test)


if __name__ == "__main__":
    g = stochastic_block()
    print(f"SBM — nodes={g.num_nodes}, edges={g.edge_index.shape[1]}, "
          f"classes={len(np.unique(g.node_labels))}")

    g2 = random_graph()
    print(f"ER  — nodes={g2.num_nodes}, edges={g2.edge_index.shape[1]}")
