"""Nonlinear regressor over invariant molecular geometry features."""

from __future__ import annotations

import argparse
import copy
import json
import random
from dataclasses import asdict, dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from .geometric_baseline import fit_ridge, geometric_features, metrics, predict_ridge


@dataclass(frozen=True)
class FeatureMLPConfig:
    input_dim: int
    hidden_dim: int = 128
    bottleneck_dim: int = 64
    dropout: float = 0.05


class FeatureMLP(nn.Module):
    def __init__(self, config: FeatureMLPConfig):
        super().__init__()
        self.config = config
        self.network = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.SiLU(),
            nn.Dropout(config.dropout),
            nn.Linear(config.hidden_dim, config.bottleneck_dim),
            nn.SiLU(),
            nn.Linear(config.bottleneck_dim, 1),
        )

    def forward(self, features: torch.Tensor) -> torch.Tensor:
        return self.network(features).squeeze(-1)


@torch.no_grad()
def predict_mlp(model: FeatureMLP, features: np.ndarray, checkpoint: dict) -> np.ndarray:
    model.eval()
    feature_mean = checkpoint["feature_mean"]
    feature_scale = checkpoint["feature_scale"]
    if isinstance(feature_mean, torch.Tensor):
        feature_mean = feature_mean.numpy()
    if isinstance(feature_scale, torch.Tensor):
        feature_scale = feature_scale.numpy()
    normalized = (features - feature_mean) / feature_scale
    prediction = model(torch.from_numpy(normalized.astype(np.float32))).numpy()
    return prediction * checkpoint["target_std"] + checkpoint["target_mean"]


def load_feature_mlp(path: str | Path) -> tuple[FeatureMLP, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = FeatureMLP(FeatureMLPConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a nonlinear invariant molecular predictor.")
    parser.add_argument("--dataset", type=Path, default=Path("data/qm9-small.npz"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/geometric-mlp-candidate.pt"))
    parser.add_argument("--model-card", type=Path, default=Path("artifacts/geometric-mlp-candidate.json"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=30)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--bottleneck-dim", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--loss", choices=("mse", "huber", "mae"), default="mse")
    parser.add_argument("--bag-features", type=int, default=0)
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = np.load(args.dataset, allow_pickle=False)
    features = geometric_features(
        data["atomic_numbers"],
        data["positions"],
        data["mask"],
        bag_features=args.bag_features,
    )
    train, validation, test = (data["split"] == value for value in range(3))

    feature_mean = features[train].mean(axis=0)
    feature_scale = features[train].std(axis=0)
    feature_scale[feature_scale < 1e-10] = 1.0
    target_mean = float(data["targets"][train].mean())
    target_std = float(data["targets"][train].std())
    normalized_features = ((features - feature_mean) / feature_scale).astype(np.float32)
    normalized_targets = ((data["targets"] - target_mean) / target_std).astype(np.float32)

    train_dataset = TensorDataset(
        torch.from_numpy(normalized_features[train]), torch.from_numpy(normalized_targets[train])
    )
    generator = torch.Generator().manual_seed(args.seed)
    train_loader = DataLoader(
        train_dataset, batch_size=args.batch_size, shuffle=True, generator=generator
    )
    config = FeatureMLPConfig(
        input_dim=features.shape[1],
        hidden_dim=args.hidden_dim,
        bottleneck_dim=args.bottleneck_dim,
        dropout=args.dropout,
    )
    model = FeatureMLP(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )

    validation_tensor = torch.from_numpy(normalized_features[validation])
    best_validation = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_features, batch_targets in train_loader:
            optimizer.zero_grad(set_to_none=True)
            prediction = model(batch_features)
            if args.loss == "mse":
                loss = torch.nn.functional.mse_loss(prediction, batch_targets)
            elif args.loss == "huber":
                loss = torch.nn.functional.smooth_l1_loss(prediction, batch_targets, beta=0.5)
            else:
                loss = torch.nn.functional.l1_loss(prediction, batch_targets)
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            validation_prediction = model(validation_tensor).numpy() * target_std + target_mean
        validation_mae = float(np.abs(validation_prediction - data["targets"][validation]).mean())
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            {"epoch": epoch, "train_mse_normalized": float(np.mean(losses)), "validation_mae": validation_mae, "learning_rate": learning_rate}
        )
        scheduler.step(validation_mae)
        if validation_mae < best_validation:
            best_validation = validation_mae
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(f"epoch {epoch:03d} | validation mae {validation_mae:.5f} | best {best_validation:.5f}")
        if stale >= args.patience:
            print(f"early stopping after {epoch} epochs")
            break

    model.load_state_dict(best_state)
    provisional = {
        "feature_mean": torch.from_numpy(feature_mean),
        "feature_scale": torch.from_numpy(feature_scale),
        "target_mean": target_mean,
        "target_std": target_std,
    }
    mlp_prediction = predict_mlp(model, features, provisional)
    ridge = fit_ridge(features[train], data["targets"][train], features[validation], data["targets"][validation])
    ridge_prediction = predict_ridge(ridge, features)
    mlp_test = metrics(data["targets"][test], mlp_prediction[test])
    ridge_test = metrics(data["targets"][test], ridge_prediction[test])
    result = {
        "best_epoch": best_epoch,
        "validation_mae": best_validation,
        "held_out_test": mlp_test,
        "ridge_held_out_test": ridge_test,
    }
    test_names = data["names"][test]
    match = np.flatnonzero(np.char.find(test_names, "000030") >= 0)
    if len(match):
        local_index = int(match[0])
        global_index = int(np.flatnonzero(test)[local_index])
        result["spot_check_000030"] = {
            "prediction": float(mlp_prediction[global_index]),
            "truth": float(data["targets"][global_index]),
            "absolute_error": float(abs(mlp_prediction[global_index] - data["targets"][global_index])),
        }

    model_card = {
        "name": "Molly nonlinear geometric candidate",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset": {
            "name": "QM9",
            "molecules": int(len(data["targets"])),
            "selection": str(data["selection"]),
            "split_strategy": str(data["split_strategy"]),
            "split_seed": int(data["split_seed"]),
            "splits": {"train": int(train.sum()), "validation": int(validation.sum()), "test": int(test.sum())},
        },
        "target": {"name": str(data["target_name"]), "unit": "Debye"},
        "model": {
            "family": "Invariant geometric MLP",
            "features": "element counts, radial histograms, Coulomb eigenvalues, and bag of bonds",
            "bag_features_per_pair_type": args.bag_features,
            **asdict(config),
        },
        "training": {
            "seed": args.seed,
            "loss": args.loss,
            "best_epoch": best_epoch,
            "requested_epochs": args.epochs,
        },
        "evaluation": {"held_out_test": mlp_test, "validation_mae": best_validation, "ridge_control": ridge_test, "spot_check_000030": result.get("spot_check_000030")},
        "history": history,
    }
    checkpoint = {
        "format_version": 1,
        "model_config": asdict(config),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "feature_mean": torch.from_numpy(feature_mean),
        "feature_scale": torch.from_numpy(feature_scale),
        "target_mean": target_mean,
        "target_std": target_std,
        "radial_features": 12,
        "radial_cutoff": 5.0,
        "bag_features": args.bag_features,
        "max_atoms": int(data["atomic_numbers"].shape[1]),
        "target_name": str(data["target_name"]),
        "target_unit": "Debye",
        "model_card": model_card,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_card.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    args.model_card.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    result["saved"] = str(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
