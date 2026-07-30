"""Predict risk class for a single 14×F sequence (CSV or random demo row)."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch

from src import config
from src.evaluate import load_model
from src.train import apply_scaler, load_dataset


def main() -> None:
    parser = argparse.ArgumentParser(description="Predict wildfire risk for one sequence")
    parser.add_argument(
        "--checkpoint",
        type=Path,
        default=config.OUTPUT_DIR / "lstm_wildfire.pt",
    )
    parser.add_argument(
        "--index",
        type=int,
        default=0,
        help="Use this row from the processed dataset (after scaler)",
    )
    args = parser.parse_args()

    if not args.checkpoint.exists():
        raise SystemExit(f"Missing checkpoint {args.checkpoint}")
    if not config.DATASET_PATH.exists():
        raise SystemExit("Build a dataset first.")

    X, y, dates, names = load_dataset()
    scaler = np.load(config.SCALER_PATH, allow_pickle=True)
    X = apply_scaler(X, scaler["mean"], scaler["std"])

    i = args.index % len(X)
    device = torch.device("cpu")
    model = load_model(args.checkpoint, X.shape[-1], device)
    with torch.no_grad():
        logits = model(torch.from_numpy(X[i : i + 1]))
        probs = torch.softmax(logits, dim=1).numpy()[0]
        pred = int(probs.argmax())

    print(f"index={i}  date={dates[i]}  true={config.CLASS_NAMES[int(y[i])]}")
    print(f"pred={config.CLASS_NAMES[pred]}")
    for name, p in zip(config.CLASS_NAMES, probs):
        print(f"  {name}: {p:.3f}")


if __name__ == "__main__":
    main()
