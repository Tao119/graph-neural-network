import os
import json
import numpy as np
from PIL import Image
from config import PHASES, OUTPUT_KEYS, OUTPUT_RANGES


def make_dummy_label():
    labels = {}
    for key in OUTPUT_KEYS:
        metric = key.rsplit("_", 1)[0] if "_" in key else key
        for base, (lo, hi) in OUTPUT_RANGES.items():
            if metric.startswith(base) or key.startswith(base):
                labels[key] = float(np.random.uniform(lo, hi))
                break
        else:
            labels[key] = 0.0
    return labels


def make_dummy_swing(out_dir):
    os.makedirs(out_dir, exist_ok=True)
    for view in ("front", "side"):
        for phase in PHASES:
            img = np.random.randint(0, 256, (224, 224, 3), dtype=np.uint8)
            Image.fromarray(img).save(os.path.join(out_dir, f"{view}_{phase}.jpg"))
    labels = make_dummy_label()
    with open(os.path.join(out_dir, "labels.json"), "w") as f:
        json.dump(labels, f, indent=2)


if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=30)
    parser.add_argument("--out", default="data/swings")
    args = parser.parse_args()

    os.makedirs(args.out, exist_ok=True)
    for i in range(args.n):
        swing_dir = os.path.join(args.out, f"swing_{i:04d}")
        make_dummy_swing(swing_dir)
        print(f"\r{i+1}/{args.n}", end="", flush=True)
    print(f"\ndone: {args.out}/swing_{{0000..{args.n-1:04d}}}/")
