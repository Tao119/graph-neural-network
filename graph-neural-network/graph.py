"""
graph.py — Core Graph data structure with NumPy backend.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import numpy as np


@dataclass
class Graph:
    """Homogeneous graph with node features and labels."""

    num_nodes: int
    edge_index: np.ndarray       # (2, E) — row 0: src, row 1: dst
    node_features: np.ndarray    # (N, F)
    node_labels: np.ndarray      # (N,)  integer class labels
    train_mask: np.ndarray       # (N,)  boolean
    test_mask: np.ndarray        # (N,)  boolean

    # ------------------------------------------------------------------ #
    # Core graph operations
    # ------------------------------------------------------------------ #

    def adjacency_matrix(self) -> np.ndarray:
        """Return the dense N×N adjacency matrix (unweighted, directed→symmetric)."""
        N = self.num_nodes
        A = np.zeros((N, N), dtype=np.float64)
        src, dst = self.edge_index
        A[src, dst] = 1.0
        A[dst, src] = 1.0          # make undirected
        return A

    def degree(self) -> np.ndarray:
        """Return per-node degree vector (N,) counting both directions."""
        A = self.adjacency_matrix()
        return A.sum(axis=1)

    def normalized_adjacency(self) -> np.ndarray:
        """Return Â = D^{-1/2}(A+I)D^{-1/2} (GCN-style, with self-loops)."""
        N = self.num_nodes
        A = self.adjacency_matrix()
        A_hat = A + np.eye(N, dtype=np.float64)          # add self-loops
        d = A_hat.sum(axis=1)                             # (N,)
        d_inv_sqrt = np.where(d > 0, 1.0 / np.sqrt(d), 0.0)
        D_inv_sqrt = np.diag(d_inv_sqrt)
        return D_inv_sqrt @ A_hat @ D_inv_sqrt


# ------------------------------------------------------------------ #
# Utility constructors
# ------------------------------------------------------------------ #

def from_edge_list(
    edges: list[tuple[int, int]],
    node_features: np.ndarray,
    node_labels: np.ndarray,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
) -> Graph:
    """Build a Graph from a plain Python list of (src, dst) tuples."""
    src = np.array([e[0] for e in edges], dtype=np.int64)
    dst = np.array([e[1] for e in edges], dtype=np.int64)
    edge_index = np.stack([src, dst], axis=0)
    num_nodes = node_features.shape[0]
    return Graph(
        num_nodes=num_nodes,
        edge_index=edge_index,
        node_features=node_features,
        node_labels=node_labels,
        train_mask=train_mask,
        test_mask=test_mask,
    )


# ------------------------------------------------------------------ #
# __main__ smoke-test
# ------------------------------------------------------------------ #

if __name__ == "__main__":
    edges = [(0, 1), (0, 2), (1, 2), (2, 3)]
    X = np.eye(4)
    y = np.array([0, 0, 1, 1])
    train = np.array([True, False, False, True])
    test  = np.array([False, True, True, False])

    g = from_edge_list(edges, X, y, train, test)
    print("Adjacency:\n", g.adjacency_matrix())
    print("Degree:", g.degree())
    print("Norm Adj:\n", g.normalized_adjacency().round(3))
