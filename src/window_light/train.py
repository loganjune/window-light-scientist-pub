"""Train, evaluate and record an inspectable QM9 experiment."""

from __future__ import annotations

import argparse
import copy
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch.utils.data import DataLoader

from .data import ELEMENTS, MoleculeDataset
from .model import ModelConfig, MolecularEGNN, symmetry_audit


ELEMENT_NUMBERS = tuple(ELEMENTS.values())
TARGET_UNITS = {"mu": "Debye"}


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def choose_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def element_count_features(atomic_numbers: torch.Tensor) -> np.ndarray:
    columns = [(atomic_numbers == number).sum(dim=1).numpy() for number in ELEMENT_NUMBERS]
    columns.append(np.ones(len(atomic_numbers), dtype=np.float64))
    return np.column_stack(columns).astype(np.float64)


def regression_metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    error = prediction - truth
    residual = float(np.square(error).sum())
    total = float(np.square(truth - truth.mean()).sum())
    return {
        "mae": float(np.abs(error).mean()),
        "rmse": float(np.sqrt(np.square(error).mean())),
        "r2": float(1.0 - residual / total) if total > 0 else 0.0,
    }


def fit_element_baseline(train: MoleculeDataset, test: MoleculeDataset) -> tuple[dict[str, float], list[float]]:
    train_features = element_count_features(train.atomic_numbers)
    test_features = element_count_features(test.atomic_numbers)
    coefficients, *_ = np.linalg.lstsq(train_features, train.targets.numpy(), rcond=None)
    # An explicit weighted sum avoids sporadic Accelerate/BLAS warnings seen on
    # some macOS builds for this tiny, narrow matrix multiplication.
    prediction = np.sum(test_features * coefficients[None, :], axis=1)
    return regression_metrics(test.targets.numpy(), prediction), coefficients.tolist()


def move_batch(batch: dict, device: torch.device) -> tuple[torch.Tensor, ...]:
    return (
        batch["atomic_numbers"].to(device),
        batch["positions"].to(device),
        batch["mask"].to(device),
        batch["target"].to(device),
    )


@torch.no_grad()
def predict_loader(
    model: MolecularEGNN, loader: DataLoader, device: torch.device
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    truths: list[np.ndarray] = []
    predictions: list[np.ndarray] = []
    for batch in loader:
        atomic_numbers, positions, mask, target = move_batch(batch, device)
        prediction = model.predict(atomic_numbers, positions, mask)
        truths.append(target.cpu().numpy())
        predictions.append(prediction.cpu().numpy())
    return np.concatenate(truths), np.concatenate(predictions)


def train_epoch(
    model: MolecularEGNN,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
) -> float:
    model.train()
    total_loss = 0.0
    examples = 0
    for batch in loader:
        atomic_numbers, positions, mask, target = move_batch(batch, device)
        normalized_target = (target - model.target_mean) / model.target_std
        optimizer.zero_grad(set_to_none=True)
        prediction = model(atomic_numbers, positions, mask)
        loss = torch.nn.functional.mse_loss(prediction, normalized_target)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=5.0)
        optimizer.step()
        total_loss += float(loss.detach().cpu()) * len(target)
        examples += len(target)
    return total_loss / max(examples, 1)


def load_trained_model(path: str | Path, device: str | torch.device = "cpu") -> tuple[MolecularEGNN, dict]:
    checkpoint = torch.load(Path(path), map_location=device, weights_only=True)
    config = ModelConfig(**checkpoint["model_config"])
    model = MolecularEGNN(
        config,
        target_mean=checkpoint["target_mean"],
        target_std=checkpoint["target_std"],
    )
    model.load_state_dict(checkpoint["model_state"])
    model.to(device).eval()
    return model, checkpoint


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Train and evaluate the Window Light EGNN.")
    parser.add_argument("--dataset", type=Path, default=Path("data/qm9-small.npz"))
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/egnn.pt"))
    parser.add_argument("--model-card", type=Path, default=Path("artifacts/model-card.json"))
    parser.add_argument("--epochs", type=int, default=40)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--learning-rate", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-5)
    parser.add_argument("--patience", type=int, default=8)
    parser.add_argument("--lr-patience", type=int, default=3)
    parser.add_argument("--hidden-dim", type=int, default=96)
    parser.add_argument("--layers", type=int, default=4)
    parser.add_argument("--radial-features", type=int, default=0)
    parser.add_argument("--radial-cutoff", type=float, default=5.0)
    parser.add_argument("--pooling", choices=("mean", "mean_sum"), default="mean")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--device", default="auto")
    return parser


def main(argv: Iterable[str] | None = None) -> None:
    args = build_parser().parse_args(argv)
    if not args.dataset.exists():
        raise SystemExit(f"Dataset not found: {args.dataset}. Run window-light-prepare first.")
    seed_everything(args.seed)
    device = choose_device(args.device)

    train_data = MoleculeDataset(args.dataset, split=0)
    validation_data = MoleculeDataset(args.dataset, split=1)
    test_data = MoleculeDataset(args.dataset, split=2)
    train_loader = DataLoader(train_data, batch_size=args.batch_size, shuffle=True)
    validation_loader = DataLoader(validation_data, batch_size=args.batch_size)
    test_loader = DataLoader(test_data, batch_size=args.batch_size)

    target_mean = float(train_data.targets.mean())
    target_std = float(train_data.targets.std(unbiased=False).clamp_min(1e-8))
    config = ModelConfig(
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        radial_features=args.radial_features,
        radial_cutoff=args.radial_cutoff,
        pooling=args.pooling,
    )
    model = MolecularEGNN(config, target_mean, target_std).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.learning_rate, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=args.lr_patience, min_lr=1e-5
    )

    best_state = copy.deepcopy(model.state_dict())
    best_validation = math.inf
    best_epoch = 0
    history: list[dict[str, float]] = []
    stale_epochs = 0
    for epoch in range(1, args.epochs + 1):
        loss = train_epoch(model, train_loader, optimizer, device)
        validation_truth, validation_prediction = predict_loader(model, validation_loader, device)
        validation_metrics = regression_metrics(validation_truth, validation_prediction)
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            {"epoch": epoch, "train_mse_normalized": loss, "learning_rate": learning_rate, **validation_metrics}
        )
        print(
            f"epoch {epoch:03d} | train mse {loss:.5f} | "
            f"validation mae {validation_metrics['mae']:.5f} | lr {learning_rate:.2e}"
        )
        scheduler.step(validation_metrics["mae"])
        if validation_metrics["mae"] < best_validation:
            best_validation = validation_metrics["mae"]
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale_epochs = 0
        else:
            stale_epochs += 1
            if stale_epochs >= args.patience:
                print(f"early stopping after {epoch} epochs")
                break

    model.load_state_dict(best_state)
    test_truth, test_prediction = predict_loader(model, test_loader, device)
    model_metrics = regression_metrics(test_truth, test_prediction)
    baseline_metrics, baseline_coefficients = fit_element_baseline(train_data, test_data)
    audit_batch = next(iter(test_loader))
    atomic_numbers, positions, mask, _ = move_batch(audit_batch, device)
    audit = symmetry_audit(model, atomic_numbers, positions, mask)

    raw = np.load(args.dataset, allow_pickle=False)
    target_name = train_data.target_name
    model_card = {
        "name": "Window Light QM9 EGNN",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Educational molecular-property prediction and symmetry demonstration",
        "not_for": "Experimental, clinical, consumer-safety, or regulatory decisions",
        "dataset": {
            "name": "QM9",
            "path": str(args.dataset),
            "source_url": str(raw["source_url"]),
            "molecules": int(len(raw["targets"])),
            "selection": str(raw["selection"]) if "selection" in raw.files else "not recorded",
            "split_strategy": str(raw["split_strategy"]) if "split_strategy" in raw.files else "not recorded",
            "split_seed": int(raw["split_seed"]),
            "splits": {
                "train": len(train_data),
                "validation": len(validation_data),
                "test": len(test_data),
            },
        },
        "target": {"name": target_name, "unit": TARGET_UNITS.get(target_name, "QM9 native unit")},
        "model": {"family": "E(3)-equivariant graph neural network", **config.to_dict()},
        "training": {
            "seed": args.seed,
            "device": str(device),
            "requested_epochs": args.epochs,
            "best_epoch": best_epoch,
            "batch_size": args.batch_size,
            "learning_rate": args.learning_rate,
            "lr_patience": args.lr_patience,
            "weight_decay": args.weight_decay,
        },
        "evaluation": {
            "held_out_test": model_metrics,
            "element_count_baseline": baseline_metrics,
            "baseline_coefficients": {
                **{element: value for element, value in zip(ELEMENTS, baseline_coefficients[:-1])},
                "bias": baseline_coefficients[-1],
            },
            "symmetry_audit": audit,
        },
        "history": history,
    }
    checkpoint = {
        "format_version": 1,
        "model_config": config.to_dict(),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "target_name": target_name,
        "target_unit": TARGET_UNITS.get(target_name, "QM9 native unit"),
        "target_mean": target_mean,
        "target_std": target_std,
        "model_card": model_card,
    }
    args.checkpoint.parent.mkdir(parents=True, exist_ok=True)
    args.model_card.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.checkpoint)
    args.model_card.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(model_card["evaluation"], indent=2))
    print(f"saved {args.checkpoint} and {args.model_card}")


if __name__ == "__main__":
    main()
