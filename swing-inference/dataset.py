import os
import json
import random
import numpy as np
from PIL import Image
import torch
from torch.utils.data import Dataset
from config import PHASES, OUTPUT_KEYS, IMAGE_SIZE


def load_image(path, size=IMAGE_SIZE):
    img = Image.open(path).convert("RGB").resize((size, size))
    arr = np.array(img, dtype=np.float32) / 255.0
    mean = np.array([0.485, 0.456, 0.406], dtype=np.float32)
    std  = np.array([0.229, 0.224, 0.225], dtype=np.float32)
    arr = (arr - mean) / std
    return arr.transpose(2, 0, 1)


def load_view_frames(swing_dir, view):
    frames = []
    for phase in PHASES:
        for ext in (".jpg", ".jpeg", ".png"):
            path = os.path.join(swing_dir, f"{view}_{phase}{ext}")
            if os.path.exists(path):
                frames.append(load_image(path))
                break
        else:
            frames.append(np.zeros((3, IMAGE_SIZE, IMAGE_SIZE), dtype=np.float32))
    return np.stack(frames, axis=0)


def load_labels(swing_dir):
    path = os.path.join(swing_dir, "labels.json")
    with open(path) as f:
        raw = json.load(f)
    labels = np.array([raw.get(k, np.nan) for k in OUTPUT_KEYS], dtype=np.float32)
    return labels


class SwingDataset(Dataset):
    def __init__(self, root, split="train", val_ratio=0.1, seed=42,
                 view_dropout=0.2, augment=False):
        swing_ids = sorted([
            d for d in os.listdir(root)
            if os.path.isdir(os.path.join(root, d))
            and os.path.exists(os.path.join(root, d, "labels.json"))
        ])

        rng = random.Random(seed)
        rng.shuffle(swing_ids)
        n_val = max(1, int(len(swing_ids) * val_ratio))
        if split == "val":
            swing_ids = swing_ids[:n_val]
        else:
            swing_ids = swing_ids[n_val:]

        self.root = root
        self.ids = swing_ids
        self.view_dropout = view_dropout if split == "train" else 0.0
        self.augment = augment and split == "train"

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, idx):
        swing_dir = os.path.join(self.root, self.ids[idx])

        front = load_view_frames(swing_dir, "front")
        side  = load_view_frames(swing_dir, "side")

        if self.augment:
            front, side = augment_pair(front, side)

        drop = np.random.rand()
        if drop < self.view_dropout / 2:
            front = np.zeros_like(front)
        elif drop < self.view_dropout:
            side = np.zeros_like(side)

        labels = load_labels(swing_dir)

        valid_mask = (~np.isnan(labels)).astype(np.float32)
        labels = np.where(np.isnan(labels), 0.0, labels)

        return (
            torch.from_numpy(front),
            torch.from_numpy(side),
            torch.from_numpy(labels),
            torch.from_numpy(valid_mask),
        )


def augment_pair(front, side):
    if np.random.rand() < 0.5:
        front = front[:, :, :, ::-1].copy()
    if np.random.rand() < 0.5:
        side = side[:, :, :, ::-1].copy()
    noise = np.random.randn(*front.shape).astype(np.float32) * 0.02
    front = front + noise
    noise = np.random.randn(*side.shape).astype(np.float32) * 0.02
    side = side + noise
    return front, side
