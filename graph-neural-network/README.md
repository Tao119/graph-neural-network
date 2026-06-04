# Graph Neural Network

GCN / GAT / GraphSAGE の純粋 NumPy 実装。Zachary's Karate Club グラフで半教師あり節分類を行う。

## アルゴリズム

### GCN — Graph Convolutional Network (Kipf & Welling 2017)

```
H^(l+1) = σ( D̃^(-1/2) Ã D̃^(-1/2) H^(l) W^(l) )

Ã = A + I  (自己ループ付き隣接行列)
D̃ = 次数行列
```

各ノードの特徴を隣接ノードの特徴で正規化平均をとり、線形変換を適用する 2 層構造。半教師あり学習で少数のラベルから全ノードを分類する。

### GAT — Graph Attention Network (Veličković et al. 2018)

```
α_ij = softmax_j( LeakyReLU( a^T [W h_i || W h_j] ) )
h_i' = σ( Σ_j α_ij W h_j )
```

隣接ノードへの注意重みを学習し、各ノードが重要な近傍に選択的に注目する。マルチヘッドアテンション (heads=4) で表現力を高める。

### GraphSAGE — Graph SAmple and agGrEgatE (Hamilton et al. 2017)

```
h_N(v) = AGGREGATE( { h_u, ∀u ∈ N(v) } )
h_v'   = σ( W · CONCAT(h_v, h_N(v)) )
```

固定サイズのサンプリング + 平均集約で帰納的 (inductive) な表現を学習。未知ノードにも適用可能。

## Karate Club 実験結果

```
Dataset: Zachary's Karate Club (34ノード, 78エッジ, 4コミュニティ)
Training: 半教師あり (クラスあたり 2ノード = 8ノードのみでラベルあり)
Epochs: 200, LR: 0.01

========================================
  Model Comparison — Test Accuracy
========================================
  GCN          59.3%  ███████████
  GAT          40.7%  ████████
  GraphSAGE    37.0%  ███████
========================================
```

GCN が最も高い精度を達成。GAT の注意機構は小規模グラフで過適合しやすく、GraphSAGE は帰納性が強みだが小規模設定では GCN に劣る。

## ディレクトリ構成

```
graph-neural-network/
├── graph.py                   # グラフデータ構造 (隣接行列・特徴行列・マスク)
├── train.py                   # 学習ループ (GCN/GAT/GraphSAGE を逐次実行)
├── datasets/
│   ├── karate.py              # Karate Club データローダー
│   └── synthetic.py           # 合成グラフ生成
└── models/
    ├── gcn.py                 # GCN 実装 (NumPy)
    ├── gat.py                 # GAT 実装 (NumPy, マルチヘッドアテンション)
    └── graphsage.py           # GraphSAGE 実装 (NumPy, mean aggregator)
```

## 使い方

```bash
# 全モデルの学習・比較
python train.py
# → 各 50 エポックごとに train/test 精度を表示
# → embeddings.png (PCA 埋め込み可視化) を保存

# 結果例:
#   [GCN]       ep=200  loss=0.042  train_acc=1.000  test_acc=0.593
#   [GAT]       ep=200  loss=0.169  train_acc=1.000  test_acc=0.407
#   [GraphSAGE] ep=200  loss=0.002  train_acc=1.000  test_acc=0.370
```

## 埋め込み可視化

`embeddings.png` — 学習後の各モデルの中間層出力を PCA で 2 次元に圧縮し、コミュニティをカラーで表示。

```
GCN 埋め込み: コミュニティ間の分離が明確
GAT 埋め込み: 注意重みにより局所構造を強調
GraphSAGE: 帰納的特徴で汎化性あり
```

## モデル詳細

### GCN (`models/gcn.py`)

```python
# 2層 GCN
layers = [
    GCNLayer(in_dim=34, out_dim=16, activation="relu"),
    GCNLayer(in_dim=16, out_dim=4,  activation="softmax"),
]

# 正規化: Symmetric normalized adjacency
A_hat = D^(-1/2) @ (A + I) @ D^(-1/2)
```

### GAT (`models/gat.py`)

```python
# 2層 GAT (heads=4)
layers = [
    GATLayer(in_dim=34, out_dim=8, heads=4, activation="relu"),
    GATLayer(in_dim=32, out_dim=4, heads=1, activation="softmax"),
]

# 注意係数: LeakyReLU(a^T [Wh_i || Wh_j]), α = softmax
```

### GraphSAGE (`models/graphsage.py`)

```python
# 2層 GraphSAGE (mean aggregator)
layers = [
    SAGELayer(in_dim=34, out_dim=16, activation="relu"),
    SAGELayer(in_dim=16, out_dim=4,  activation="softmax"),
]

# 集約: h_N = mean({ h_u | u ∈ N(v) })
# 結合: CONCAT(h_v, h_N) → Linear
```

## Karate Club データセット

Wayne W. Zachary (1977) が記録した空手クラブの社会ネットワーク。34 人のメンバー (ノード) と 78 本のエッジ (友人関係)。内部対立により 4 つのコミュニティに分裂した実データ。グラフ機械学習の標準ベンチマーク。

## 依存関係

```
numpy >= 1.21
matplotlib >= 3.5  (可視化)
```
