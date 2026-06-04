import os
import sys
import argparse
import time
import json
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from config import NUM_OUTPUTS, OUTPUT_KEYS
from dataset import SwingDataset
from model import SwingNet


def masked_mse(pred, target, mask):
    loss = ((pred - target) ** 2) * mask
    denom = mask.sum().clamp(min=1)
    return loss.sum() / denom


def masked_mae(pred, target, mask):
    err = (pred - target).abs() * mask
    denom = mask.sum().clamp(min=1)
    return err.sum() / denom


def run_epoch(model, loader, optimizer, device, train):
    model.train(train)
    total_loss = total_mae = n = 0

    for front, side, labels, mask in loader:
        front  = front.to(device)
        side   = side.to(device)
        labels = labels.to(device)
        mask   = mask.to(device)

        with torch.set_grad_enabled(train):
            pred = model(front, side)
            loss = masked_mse(pred, labels, mask)
            mae  = masked_mae(pred, labels, mask)

        if train:
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()

        bs = front.shape[0]
        total_loss += loss.item() * bs
        total_mae  += mae.item() * bs
        n += bs

    return total_loss / n, total_mae / n


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data",    default="data/swings")
    parser.add_argument("--epochs",  type=int,   default=100)
    parser.add_argument("--batch",   type=int,   default=16)
    parser.add_argument("--lr",      type=float, default=1e-3)
    parser.add_argument("--out",     default="results")
    parser.add_argument("--workers", type=int,   default=2)
    args = parser.parse_args()

    device = torch.device("mps" if torch.backends.mps.is_available()
                          else "cuda" if torch.cuda.is_available()
                          else "cpu")
    print(f"device: {device}")

    train_ds = SwingDataset(args.data, split="train", augment=True)
    val_ds   = SwingDataset(args.data, split="val")
    print(f"train: {len(train_ds)}  val: {len(val_ds)}")

    train_loader = DataLoader(train_ds, batch_size=args.batch,
                              shuffle=True,  num_workers=args.workers, pin_memory=True)
    val_loader   = DataLoader(val_ds,   batch_size=args.batch,
                              shuffle=False, num_workers=args.workers, pin_memory=True)

    model = SwingNet().to(device)
    n_params = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"params: {n_params:.1f}M  outputs: {NUM_OUTPUTS}")

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.epochs)

    os.makedirs(args.out, exist_ok=True)
    log_path = os.path.join(args.out, "train.log")
    best_val = float("inf")
    history = []

    print(f"\n{'epoch':>6}  {'train_loss':>10}  {'train_mae':>9}  {'val_loss':>9}  {'val_mae':>8}  {'time':>6}")
    print("-" * 60)

    for epoch in range(1, args.epochs + 1):
        t0 = time.time()
        tr_loss, tr_mae = run_epoch(model, train_loader, optimizer, device, train=True)
        va_loss, va_mae = run_epoch(model, val_loader,   optimizer, device, train=False)
        scheduler.step()
        elapsed = int(time.time() - t0)

        row = {"epoch": epoch, "tr_loss": tr_loss, "tr_mae": tr_mae,
               "va_loss": va_loss, "va_mae": va_mae}
        history.append(row)
        print(f"{epoch:>6}  {tr_loss:>10.4f}  {tr_mae:>9.4f}  {va_loss:>9.4f}  {va_mae:>8.4f}  {elapsed:>5}s")
        sys.stdout.flush()

        with open(log_path, "a") as f:
            f.write(json.dumps(row) + "\n")

        if va_loss < best_val:
            best_val = va_loss
            torch.save(model.state_dict(), os.path.join(args.out, "best.pt"))

    torch.save(model.state_dict(), os.path.join(args.out, "last.pt"))
    print(f"\nbest val_loss: {best_val:.4f}")


if __name__ == "__main__":
    main()
