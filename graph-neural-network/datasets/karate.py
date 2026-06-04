"""
datasets/karate.py — Zachary's Karate Club dataset (1977).

34 nodes, 78 edges, 4 community classes.
Node features: one-hot bucket encoding of node degree (5 buckets).
"""
from __future__ import annotations

import numpy as np
import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from graph import Graph, from_edge_list


# ------------------------------------------------------------------ #
# All 78 edges from Zachary (1977)
# ------------------------------------------------------------------ #

KARATE_EDGES: list[tuple[int, int]] = [
    (0, 1), (0, 2), (0, 3), (0, 4), (0, 5), (0, 6), (0, 7), (0, 8),
    (0, 10), (0, 11), (0, 12), (0, 13), (0, 17), (0, 19), (0, 21), (0, 31),
    (1, 2), (1, 3), (1, 7), (1, 13), (1, 17), (1, 19), (1, 21), (1, 30),
    (2, 3), (2, 7), (2, 8), (2, 9), (2, 27), (2, 28), (2, 32),
    (3, 7), (3, 12), (3, 13),
    (4, 6), (4, 10),
    (5, 6), (5, 10), (5, 16),
    (6, 16),
    (7, 11), (7, 12), (7, 13),
    (8, 30), (8, 32), (8, 33),
    (9, 33),
    (13, 33),
    (14, 32), (14, 33),
    (15, 32), (15, 33),
    (18, 32), (18, 33),
    (19, 33),
    (20, 32), (20, 33),
    (22, 32), (22, 33),
    (23, 25), (23, 27), (23, 29), (23, 32), (23, 33),
    (24, 25), (24, 27), (24, 31),
    (25, 31),
    (26, 29), (26, 33),
    (27, 33),
    (28, 31), (28, 33),
    (29, 32), (29, 33),
    (30, 32), (30, 33),
    (31, 32), (31, 33),
    (32, 33),
]

# ------------------------------------------------------------------ #
# Community labels (4 classes, from Zachary's study)
# Class 0: instructor's group, Class 1: president's group,
# Classes 2-3: peripheral sub-communities
# ------------------------------------------------------------------ #

KARATE_LABELS: list[int] = [
    0, 0, 0, 0, 0, 0, 0, 0, 1, 1,
    0, 0, 0, 0, 1, 1, 0, 0, 1, 0,
    1, 0, 1, 3, 2, 2, 1, 1, 2, 1,
    1, 2, 1, 1,
]

# ------------------------------------------------------------------ #
# Helpers
# ------------------------------------------------------------------ #

def _degree_bucket_features(edges: list[tuple[int, int]], n_nodes: int,
                             n_buckets: int = 5) -> np.ndarray:
    """One-hot bucket encoding of node degree."""
    deg = np.zeros(n_nodes, dtype=np.int64)
    for u, v in edges:
        deg[u] += 1
        deg[v] += 1
    # Bucket boundaries: [0,2), [2,4), [4,6), [6,10), [10,∞)
    boundaries = [2, 4, 6, 10]
    feats = np.zeros((n_nodes, n_buckets), dtype=np.float64)
    for i, d in enumerate(deg):
        bucket = sum(d >= b for b in boundaries)   # 0-4
        feats[i, bucket] = 1.0
    return feats


def _make_masks(n_nodes: int, labels: np.ndarray,
                n_train_per_class: int = 2, seed: int = 42) -> tuple[np.ndarray, np.ndarray]:
    """Semi-supervised: n_train_per_class labelled nodes per class."""
    rng = np.random.default_rng(seed)
    train = np.zeros(n_nodes, dtype=bool)
    for cls in np.unique(labels):
        idx = np.where(labels == cls)[0]
        chosen = rng.choice(idx, size=min(n_train_per_class, len(idx)), replace=False)
        train[chosen] = True
    test = ~train
    return train, test


# ------------------------------------------------------------------ #
# Public loader
# ------------------------------------------------------------------ #

def load_karate(n_train_per_class: int = 2) -> Graph:
    n_nodes  = 34
    labels   = np.array(KARATE_LABELS, dtype=np.int64)
    feats    = _degree_bucket_features(KARATE_EDGES, n_nodes)
    train, test = _make_masks(n_nodes, labels, n_train_per_class)
    return from_edge_list(KARATE_EDGES, feats, labels, train, test)


# ------------------------------------------------------------------ #
# __main__
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    g = load_karate()
    print(f"Nodes: {g.num_nodes}")
    print(f"Edges: {g.edge_index.shape[1]}")
    print(f"Features shape: {g.node_features.shape}")
    print(f"Labels (unique): {np.unique(g.node_labels)}")
    print(f"Train nodes: {g.train_mask.sum()}, Test nodes: {g.test_mask.sum()}")
    print(f"Degree stats: mean={g.degree().mean():.2f}, max={g.degree().max():.0f}")
