"""
train.py — Train GCN, GAT, GraphSAGE on Zachary's Karate Club.

Semi-supervised: 2 nodes per class (8 total) for training.
Saves PCA embedding plot to embeddings.png.
"""
from __future__ import annotations

import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import numpy as np

from datasets.karate import load_karate
from models.gcn import GCN
from models.gat import GAT
from models.graphsage import GraphSAGE


# ------------------------------------------------------------------ #
# Training loop
# ------------------------------------------------------------------ #

def train_model(model, A_or_adj, g, epochs: int = 200, lr: float = 0.01,
                model_name: str = "Model") -> tuple[list[float], np.ndarray]:
    losses = []
    for ep in range(epochs):
        loss = model.loss_and_grad(A_or_adj, g.node_features, g.node_labels, g.train_mask)
        model.step(lr=lr)
        losses.append(loss)
        if (ep + 1) % 50 == 0:
            preds = model.predict(A_or_adj, g.node_features)
            train_acc = (preds[g.train_mask] == g.node_labels[g.train_mask]).mean()
            test_acc  = (preds[g.test_mask]  == g.node_labels[g.test_mask]).mean()
            print(f"  [{model_name}] ep={ep+1:3d}  loss={loss:.4f}  "
                  f"train_acc={train_acc:.3f}  test_acc={test_acc:.3f}")

    # Final embeddings: second-to-last layer activations
    # For 2-layer models, just forward through layer[0]
    if hasattr(model, 'layers'):
        first_layer = model.layers[0]
        if hasattr(first_layer, 'forward'):
            if model_name == "GAT":
                adj_sl = np.clip(A_or_adj + np.eye(A_or_adj.shape[0]), 0, 1)
                emb = first_layer.forward(adj_sl, g.node_features, activation="relu")
            else:
                emb = first_layer.forward(A_or_adj, g.node_features, activation="relu")
        else:
            emb = g.node_features
    else:
        emb = g.node_features

    return losses, emb


# ------------------------------------------------------------------ #
# PCA helper
# ------------------------------------------------------------------ #

def pca_2d(X: np.ndarray) -> np.ndarray:
    """Simple PCA without sklearn."""
    X_c = X - X.mean(axis=0)
    cov = X_c.T @ X_c / (X_c.shape[0] - 1)
    eigvals, eigvecs = np.linalg.eigh(cov)
    idx = np.argsort(eigvals)[::-1]
    return X_c @ eigvecs[:, idx[:2]]


# ------------------------------------------------------------------ #
# Main
# ------------------------------------------------------------------ #

def main():
    print("=" * 60)
    print("Graph Neural Network — Karate Club Node Classification")
    print("=" * 60)

    g = load_karate(n_train_per_class=2)
    print(f"\nDataset: Karate Club | Nodes={g.num_nodes} | "
          f"Edges={g.edge_index.shape[1]} | Classes={len(np.unique(g.node_labels))}")
    print(f"Train: {g.train_mask.sum()} nodes | Test: {g.test_mask.sum()} nodes\n")

    A     = g.adjacency_matrix()
    A_hat = g.normalized_adjacency()
    F     = g.node_features.shape[1]

    results = {}
    embeddings = {}

    # ---- GCN ---- #
    print("--- GCN ---")
    gcn = GCN(in_dim=F, hidden_dim=16, out_dim=4, num_layers=2, seed=42)
    _, emb_gcn = train_model(gcn, A_hat, g, epochs=200, lr=0.01, model_name="GCN")
    preds_gcn = gcn.predict(A_hat, g.node_features)
    results["GCN"] = (preds_gcn[g.test_mask] == g.node_labels[g.test_mask]).mean()
    embeddings["GCN"] = emb_gcn

    # ---- GAT ---- #
    print("\n--- GAT ---")
    gat = GAT(in_dim=F, hidden_dim=16, out_dim=4, num_layers=2, seed=42)
    _, emb_gat = train_model(gat, A, g, epochs=200, lr=0.005, model_name="GAT")
    preds_gat = gat.predict(A, g.node_features)
    results["GAT"] = (preds_gat[g.test_mask] == g.node_labels[g.test_mask]).mean()
    embeddings["GAT"] = emb_gat

    # ---- GraphSAGE ---- #
    print("\n--- GraphSAGE ---")
    sage = GraphSAGE(in_dim=F, hidden_dim=16, out_dim=4, num_layers=2, seed=42)
    _, emb_sage = train_model(sage, A, g, epochs=200, lr=0.01, model_name="GraphSAGE")
    preds_sage = sage.predict(A, g.node_features)
    results["GraphSAGE"] = (preds_sage[g.test_mask] == g.node_labels[g.test_mask]).mean()
    embeddings["GraphSAGE"] = emb_sage

    # ---- Accuracy table ---- #
    print("\n" + "=" * 40)
    print("  Model Comparison — Test Accuracy")
    print("=" * 40)
    for name, acc in results.items():
        bar = "█" * int(acc * 20)
        print(f"  {name:<12} {acc:.1%}  {bar}")
    print("=" * 40)

    # ---- PCA Embedding Plot ---- #
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        fig, axes = plt.subplots(1, 3, figsize=(15, 4))
        colors = ["#e74c3c", "#3498db", "#2ecc71", "#f39c12"]
        markers_train = ["*"] * 4
        model_names = ["GCN", "GAT", "GraphSAGE"]

        for ax, mname in zip(axes, model_names):
            emb  = pca_2d(embeddings[mname])
            labs = g.node_labels
            for c in range(4):
                idx_test  = np.where((labs == c) & g.test_mask)[0]
                idx_train = np.where((labs == c) & g.train_mask)[0]
                ax.scatter(emb[idx_test, 0],  emb[idx_test, 1],
                           c=colors[c], s=60, alpha=0.7, label=f"class {c}")
                ax.scatter(emb[idx_train, 0], emb[idx_train, 1],
                           c=colors[c], s=200, marker="*", edgecolors="k",
                           linewidths=0.8, zorder=5)
            acc = results[mname]
            ax.set_title(f"{mname}  (test acc={acc:.1%})", fontsize=11)
            ax.set_xlabel("PC1"); ax.set_ylabel("PC2")
            ax.legend(fontsize=7, loc="upper right")
            ax.grid(True, alpha=0.3)

        plt.suptitle("Node Embeddings (PCA 2D) — Karate Club\n"
                     "★ = train nodes", fontsize=12, y=1.02)
        plt.tight_layout()
        out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "embeddings.png")
        plt.savefig(out, dpi=120, bbox_inches="tight")
        print(f"\nEmbedding plot saved → {out}")
    except ImportError:
        print("\n[Warning] matplotlib not available — skipping plot")


if __name__ == "__main__":
    main()
