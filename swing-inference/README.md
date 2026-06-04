# swing-inference

ゴルフスイング画像（前面・側面）から骨格計測値 87次元を推論するプロダクト。

## 概要

- 入力: スイング7フェーズ(AD/HB/TP/KD/HD/IM/FT)の前面・側面画像
- 出力: AIGIA骨格計測16項目×7フェーズ = 87値
- 前面のみ・側面のみ・両面のどれでも推論可能

## データ形式

```
data/swings/
├── swing_0001/
│   ├── front_AD.jpg
│   ├── front_HB.jpg
│   ├── front_TP.jpg
│   ├── front_KD.jpg
│   ├── front_HD.jpg
│   ├── front_IM.jpg
│   ├── front_FT.jpg
│   ├── side_AD.jpg  〜  side_FT.jpg
│   └── labels.json
└── swing_0002/
    └── ...
```

`labels.json` の形式（出力キーは `config.py` の `OUTPUT_KEYS` 参照）:
```json
{
  "forwardLean_ad": 28.5,
  "forwardLean_hb": 27.1,
  ...
  "rhythm_adToTp": 45.0,
  "rhythm_tpToIm": 18.0
}
```

## 学習

```bash
python3 train.py --data data/swings --epochs 100 --batch 16 --lr 1e-3 --out results
```

MPS（Apple Silicon）/ CUDA / CPU を自動選択。

## 推論

```bash
# 前面+側面
python3 infer.py --weights results/best.pt --swing_dir path/to/swing --view both

# 前面のみ
python3 infer.py --weights results/best.pt --swing_dir path/to/swing --view front

# 結果をファイルに保存
python3 infer.py --weights results/best.pt --swing_dir path/to/swing --out result.json
```

## ダミーデータ生成（動作確認用）

```bash
python3 gen_dummy_data.py --n 50 --out data/swings
```

## モデル構成

- ViewEncoder × 2（前面・側面）
  - Stem Conv(in=21ch, out=32) → 6× Depthwise Separable Conv → GlobalAvgPool → 512次元
  - 21ch = 7フェーズ × 3ch(RGB) をチャネル方向に結合
- Fusion: 512+512 = 1024次元 → FC(512) → FC(256) → FC(87)
- 総パラメータ: 約1.2M

## 出力項目

| 項目 | キー例 | フェーズ |
|------|--------|----------|
| 前傾角度 | forwardLean_ad 〜 _ft | AD〜FT |
| 体重移動 | weightTransfer_ad 〜 | AD〜FT |
| 体の傾き | bodyTilt_ad 〜 | AD〜FT |
| 頭の位置 | headPosition_ad 〜 | AD〜FT |
| リリースポイント | releasePoint_ad 〜 | AD〜FT |
| 肩腰捻転差 | rotationDiff_ad 〜 | AD〜FT |
| 右腰 | rightHip_ad 〜 | AD〜FT |
| 左腰 | leftHip_ad 〜 | AD〜FT |
| 右膝角度 | rightKnee_ad 〜 | AD〜FT |
| 左膝角度 | leftKnee_ad 〜 | AD〜FT |
| 肩回転角 | shoulderRotation_ad 〜 | AD〜FT |
| 腰回転角 | hipRotation_ad 〜 | AD〜FT |
| チキンウィング | chickenWing_ft | FTのみ |
| リズム(BS) | rhythm_adToTp | — |
| リズム(DS) | rhythm_tpToIm | — |
