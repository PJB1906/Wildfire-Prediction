"""Evaluate trained models on the held-out test split."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from sklearn.metrics import (
    classification_report,
    confusion_matrix,
    f1_score,
    recall_score,
)

from src import config
from src.models.lstm import WildfireLSTM
from src.models.mlp import WildfireMLP
from src.train import apply_scaler, load_dataset, select_features


def load_model(path: Path, n_features: int, device: torch.device) -> torch.nn.Module:
    ckpt = torch.load(path, map_location=device, weights_only=False)
    mtype = ckpt.get("model_type", "")
    if "MLP" in mtype or "mlp" in path.name:
        model = WildfireMLP(n_features)
    else:
        model = WildfireLSTM(n_features)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)
    model.eval()
    return model


def predict(model: torch.nn.Module, X: np.ndarray, device: torch.device) -> np.ndarray:
    preds = []
    with torch.no_grad():
        for i in range(0, len(X), config.BATCH_SIZE):
            xb = torch.from_numpy(X[i : i + config.BATCH_SIZE]).to(device)
            logits = model(xb)
            preds.append(logits.argmax(dim=1).cpu().numpy())
    return np.concatenate(preds) if preds else np.array([], dtype=np.int64)


def plot_confusion(cm: np.ndarray, title: str, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(4.5, 4))
    im = ax.imshow(cm, cmap="Blues")
    ax.set_xticks(range(3), config.CLASS_NAMES)
    ax.set_yticks(range(3), config.CLASS_NAMES)
    ax.set_xlabel("Predicted")
    ax.set_ylabel("True")
    ax.set_title(title)
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", color="black")
    fig.colorbar(im, ax=ax, fraction=0.046)
    fig.tight_layout()
    fig.savefig(out, dpi=140)
    plt.close(fig)
    print(f"Wrote {out}")


def metrics_row(name: str, y_true: np.ndarray, y_pred: np.ndarray) -> dict:
    return {
        "model": name,
        "macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "high_recall": recall_score(
            y_true, y_pred, labels=[2], average="macro", zero_division=0
        ),
        "per_class_f1": f1_score(
            y_true, y_pred, average=None, labels=[0, 1, 2], zero_division=0
        ),
    }


def evaluate(rain_only: bool = False) -> None:
    config.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, dates, names = load_dataset()
    splits = np.load(config.PROCESSED_DIR / "splits.npz")
    test_m = splits["test"]

    scaler_path = (
        config.PROCESSED_DIR / "scaler_rain_only.npz"
        if rain_only
        else config.SCALER_PATH
    )
    scaler = np.load(scaler_path, allow_pickle=True)
    feat_names = list(scaler["feature_names"])
    if rain_only:
        X, feat_names = select_features(X, names, config.RAIN_ONLY_FEATURES)
    elif list(names) != [str(f) for f in feat_names]:
        X, feat_names = select_features(X, names, [str(f) for f in feat_names])

    X = apply_scaler(X, scaler["mean"], scaler["std"])
    X_test, y_test = X[test_m], y[test_m]
    n_features = X_test.shape[-1]

    suffix = "_rain_only" if rain_only else ""
    candidates = []
    if rain_only:
        candidates.append(("LSTM rain-only", config.OUTPUT_DIR / "lstm_wildfire_rain_only.pt"))
    else:
        candidates.extend(
            [
                ("LSTM", config.OUTPUT_DIR / "lstm_wildfire.pt"),
                ("MLP", config.OUTPUT_DIR / "mlp_baseline.pt"),
            ]
        )

    rows = []
    for name, path in candidates:
        if not path.exists():
            print(f"Skip {name}: missing {path}")
            continue
        model = load_model(path, n_features, device)
        y_pred = predict(model, X_test, device)
        print(f"\n=== {name} ===")
        print(
            classification_report(
                y_test, y_pred, target_names=config.CLASS_NAMES, zero_division=0
            )
        )
        cm = confusion_matrix(y_test, y_pred, labels=[0, 1, 2])
        plot_confusion(
            cm,
            f"{name} — test",
            config.OUTPUT_DIR / f"cm_{path.stem}.png",
        )
        rows.append(metrics_row(name, y_test, y_pred))

    if not rows:
        raise SystemExit("No models found to evaluate. Train first.")

    print("\n=== Comparison ===")
    print(f"{'model':<18} {'macro_f1':>10} {'high_recall':>12}  per-class F1 (L/M/H)")
    for r in rows:
        pc = " ".join(f"{v:.3f}" for v in r["per_class_f1"])
        print(
            f"{r['model']:<18} {r['macro_f1']:>10.3f} {r['high_recall']:>12.3f}  {pc}"
        )

    # Save table
    lines = ["model,macro_f1,high_recall,f1_low,f1_med,f1_high"]
    for r in rows:
        pc = r["per_class_f1"]
        lines.append(
            f"{r['model']},{r['macro_f1']:.4f},{r['high_recall']:.4f},"
            f"{pc[0]:.4f},{pc[1]:.4f},{pc[2]:.4f}"
        )
    out_csv = config.OUTPUT_DIR / f"comparison{suffix}.csv"
    out_csv.write_text("\n".join(lines) + "\n")
    print(f"Wrote {out_csv}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate wildfire risk models")
    parser.add_argument("--rain-only", action="store_true")
    args = parser.parse_args()
    evaluate(rain_only=args.rain_only)


if __name__ == "__main__":
    main()
