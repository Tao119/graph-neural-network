import os
import argparse
import json
import numpy as np
import torch

from config import OUTPUT_KEYS
from dataset import load_view_frames
from model import SwingNet


def infer(model, device, front_dir=None, side_dir=None):
    assert front_dir is not None or side_dir is not None, "at least one view required"

    front_np = load_view_frames(front_dir, "front") if front_dir and os.path.isdir(front_dir) else None
    side_np  = load_view_frames(side_dir, "side")   if side_dir  and os.path.isdir(side_dir)  else None

    def to_tensor(arr):
        return torch.from_numpy(arr).unsqueeze(0).to(device) if arr is not None else None

    front_t = to_tensor(front_np)
    side_t  = to_tensor(side_np)

    with torch.no_grad():
        pred = model(front_t, side_t).squeeze(0).cpu().numpy()

    return {k: float(v) for k, v in zip(OUTPUT_KEYS, pred)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--weights", required=True)
    parser.add_argument("--swing_dir", required=True,
                        help="directory with front_AD.jpg... side_AD.jpg... files")
    parser.add_argument("--view", choices=["front", "side", "both"], default="both")
    parser.add_argument("--out", default=None)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")

    model = SwingNet()
    model.load_state_dict(torch.load(args.weights, map_location=device))
    model.to(device).eval()

    front_dir = args.swing_dir if args.view in ("front", "both") else None
    side_dir  = args.swing_dir if args.view in ("side", "both") else None

    results = infer(model, device, front_dir, side_dir)

    if args.out:
        with open(args.out, "w") as f:
            json.dump(results, f, ensure_ascii=False, indent=2)
        print(f"saved: {args.out}")
    else:
        print(json.dumps(results, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
