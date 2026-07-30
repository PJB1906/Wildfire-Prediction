"""Train LSTM and/or MLP with time-based split, class weights, early stopping."""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import f1_score
from sklearn.utils.class_weight import compute_class_weight
from torch.utils.data import DataLoader, TensorDataset

from src import config
from src.models.lstm import WildfireLSTM
from src.models.mlp import WildfireMLP


def set_seed(seed: int = config.SEED) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_dataset(path: Path = config.DATASET_PATH):
    if not path.exists():
        raise SystemExit(f"Missing {path}. Run: python -m src.data.build_dataset")
    data = np.load(path, allow_pickle=True)
    return (
        data["X"].astype(np.float32),
        data["y"].astype(np.int64),
        data["dates"],
        list(data["feature_names"]),
    )


def time_split(dates: np.ndarray):
    """Return boolean masks for train/val/test by chronological unique days."""
    dates_n = np.asarray(dates).astype("datetime64[D]")
    uniq = np.sort(np.unique(dates_n))
    n = len(uniq)
    n_train = max(1, int(n * config.TRAIN_FRAC))
    n_val = max(1, int(n * config.VAL_FRAC))
    if n_train + n_val >= n:
        n_val = max(1, n - n_train - 1) if n > n_train + 1 else 0
    train_days = uniq[:n_train]
    val_days = uniq[n_train : n_train + n_val]
    test_days = uniq[n_train + n_val :]
    if len(test_days) == 0:
        test_days = uniq[-1:]
        val_days = uniq[n_train:-1]
    train_m = np.isin(dates_n, train_days)
    val_m = np.isin(dates_n, val_days)
    test_m = np.isin(dates_n, test_days)
    return train_m, val_m, test_m


def fit_scaler(X_train: np.ndarray):
    # X: (N, T, F)
    mean = X_train.mean(axis=(0, 1))
    std = X_train.std(axis=(0, 1))
    std = np.where(std < 1e-6, 1.0, std)
    return mean.astype(np.float32), std.astype(np.float32)


def apply_scaler(X: np.ndarray, mean: np.ndarray, std: np.ndarray) -> np.ndarray:
    return (X - mean) / std


def select_features(X: np.ndarray, names: list[str], keep: list[str]) -> np.ndarray:
    idx = [names.index(f) for f in keep if f in names]
    if not idx:
        raise SystemExit(f"None of {keep} found in {names}")
    return X[:, :, idx], [names[i] for i in idx]


def make_loader(X, y, shuffle: bool) -> DataLoader:
    ds = TensorDataset(torch.from_numpy(X), torch.from_numpy(y))
    return DataLoader(ds, batch_size=config.BATCH_SIZE, shuffle=shuffle)


def train_one(
    model: nn.Module,
    train_loader: DataLoader,
    val_loader: DataLoader,
    class_weights: torch.Tensor,
    device: torch.device,
    save_path: Path,
) -> dict:
    model = model.to(device)
    opt = torch.optim.Adam(model.parameters(), lr=config.LR)
    criterion = nn.CrossEntropyLoss(weight=class_weights.to(device))

    best_f1 = -1.0
    best_state = None
    patience_left = config.PATIENCE
    history = {"train_loss": [], "val_loss": [], "val_macro_f1": []}

    for epoch in range(1, config.EPOCHS + 1):
        model.train()
        total, n = 0.0, 0
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            opt.zero_grad()
            loss = criterion(model(xb), yb)
            loss.backward()
            opt.step()
            total += loss.item() * len(yb)
            n += len(yb)
        train_loss = total / max(n, 1)

        model.eval()
        total, n = 0.0, 0
        all_preds, all_true = [], []
        with torch.no_grad():
            for xb, yb in val_loader:
                xb, yb = xb.to(device), yb.to(device)
                logits = model(xb)
                loss = criterion(logits, yb)
                total += loss.item() * len(yb)
                n += len(yb)
                all_preds.append(logits.argmax(dim=1).cpu().numpy())
                all_true.append(yb.cpu().numpy())
        val_loss = total / max(n, 1)
        val_preds = np.concatenate(all_preds)
        val_true = np.concatenate(all_true)
        val_macro_f1 = f1_score(
            val_true, val_preds, average="macro", labels=[0, 1, 2], zero_division=0
        )
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["val_macro_f1"].append(val_macro_f1)
        print(
            f"epoch {epoch:02d}  train={train_loss:.4f}  val={val_loss:.4f}  "
            f"val_macro_f1={val_macro_f1:.4f}"
        )

        if val_macro_f1 > best_f1 + 1e-4:
            best_f1 = val_macro_f1
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            patience_left = config.PATIENCE
        else:
            patience_left -= 1
            if patience_left <= 0:
                print("Early stopping")
                break

    if best_state is None:
        best_state = model.state_dict()
    save_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "state_dict": best_state,
            "n_features": model_n_features(model),
            "model_type": type(model).__name__,
        },
        save_path,
    )
    print(f"Saved {save_path}")
    return history


def model_n_features(model: nn.Module) -> int:
    if isinstance(model, WildfireLSTM):
        return model.lstm1.input_size
    # MLP: recover from first linear
    for layer in model.net:
        if isinstance(layer, nn.Linear):
            return layer.in_features // config.SEQ_LEN
    raise RuntimeError("Cannot infer n_features")


def run(
    model_name: str = "both",
    rain_only: bool = False,
) -> None:
    set_seed()
    config.ensure_dirs()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    X, y, dates, names = load_dataset()

    if rain_only:
        X, names = select_features(X, names, config.RAIN_ONLY_FEATURES)
        suffix = "_rain_only"
    else:
        suffix = ""

    train_m, val_m, test_m = time_split(dates)
    print(
        f"Split sizes — train={train_m.sum()} val={val_m.sum()} test={test_m.sum()} "
        f"| features={names}"
    )

    mean, std = fit_scaler(X[train_m])
    scaler_path = (
        config.PROCESSED_DIR / "scaler_rain_only.npz"
        if rain_only
        else config.SCALER_PATH
    )
    np.savez(scaler_path, mean=mean, std=std, feature_names=np.asarray(names))
    X = apply_scaler(X, mean, std)

    # Persist split indices for evaluate.py (shared across ablations)
    np.savez(
        config.PROCESSED_DIR / "splits.npz",
        train=train_m,
        val=val_m,
        test=test_m,
        y=y,
    )

    for split_name, mask in [("train", train_m), ("val", val_m), ("test", test_m)]:
        vals, counts = np.unique(y[mask], return_counts=True)
        dist = {config.CLASS_NAMES[int(v)]: int(c) for v, c in zip(vals, counts)}
        print(f"{split_name} class distribution: {dist}")

    classes = np.unique(y[train_m])
    weights = compute_class_weight("balanced", classes=classes, y=y[train_m])
    weight_vec = np.ones(config.NUM_CLASSES, dtype=np.float32)
    for c, w in zip(classes, weights):
        weight_vec[int(c)] = w

    # Empirically, plain balanced weights work best for LSTM (macro-F1 0.637,
    # High recall 80%, healthier Medium F1), while MLP does better with an
    # extra High boost (macro-F1 0.654 vs 0.637, much better High recall).
    # Different architectures respond differently to class weighting — use
    # per-model weight vectors rather than forcing one setting on both.
    lstm_weight_vec = weight_vec.copy()
    mlp_weight_vec = weight_vec.copy()
    mlp_weight_vec[2] *= 1.5
    lstm_class_weights = torch.tensor(lstm_weight_vec, dtype=torch.float32)
    mlp_class_weights = torch.tensor(mlp_weight_vec, dtype=torch.float32)
    print(f"LSTM class weights: {lstm_weight_vec}")
    print(f"MLP class weights: {mlp_weight_vec}")

    train_loader = make_loader(X[train_m], y[train_m], shuffle=True)
    val_loader = make_loader(X[val_m], y[val_m], shuffle=False)
    n_features = X.shape[-1]

    models = []
    if model_name in ("lstm", "both"):
        models.append(
            (
                "lstm",
                WildfireLSTM(n_features),
                config.OUTPUT_DIR / f"lstm_wildfire{suffix}.pt",
                lstm_class_weights,
            )
        )
    if model_name in ("mlp", "both") and not rain_only:
        models.append(
            (
                "mlp",
                WildfireMLP(n_features),
                config.OUTPUT_DIR / f"mlp_baseline{suffix}.pt",
                mlp_class_weights,
            )
        )
    if model_name == "lstm" and rain_only:
        pass  # already added
    if rain_only and model_name == "both":
        # H2 ablation: LSTM only
        models = [
            (
                "lstm",
                WildfireLSTM(n_features),
                config.OUTPUT_DIR / f"lstm_wildfire{suffix}.pt",
                lstm_class_weights,
            )
        ]

    for name, model, path, cw in models:
        print(f"\n=== Training {name} ===")
        train_one(model, train_loader, val_loader, cw, device, path)


def main() -> None:
    parser = argparse.ArgumentParser(description="Train wildfire risk models")
    parser.add_argument("--model", choices=["lstm", "mlp", "both"], default="both")
    parser.add_argument(
        "--rain-only",
        action="store_true",
        help="H2 ablation: train LSTM on rainfall-proxy features only",
    )
    args = parser.parse_args()
    run(model_name=args.model, rain_only=args.rain_only)


if __name__ == "__main__":
    main()
