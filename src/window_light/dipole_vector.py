"""Physics-structured dipole prediction from neutral atom-centered charges."""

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

from .ensemble import element_count_baseline, load_invariant_ensemble, predict_ensemble
from .geometric_baseline import metrics


ELEMENT_NUMBERS = (1, 6, 7, 8, 9)


def atomic_environment_features(
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    mask: np.ndarray,
    radial_features: int = 12,
    radial_cutoff: float = 5.0,
    batch_size: int = 256,
) -> np.ndarray:
    """Return per-atom scalar features that are invariant to rigid transformations."""
    outputs = []
    lookup = torch.full((max(ELEMENT_NUMBERS) + 1,), -1, dtype=torch.long)
    for index, number in enumerate(ELEMENT_NUMBERS):
        lookup[number] = index
    centers = torch.linspace(0.0, radial_cutoff, radial_features)
    width = radial_cutoff / max(radial_features - 1, 1)
    for start in range(0, len(atomic_numbers), batch_size):
        stop = start + batch_size
        numbers = torch.from_numpy(atomic_numbers[start:stop]).long()
        coordinates = torch.from_numpy(positions[start:stop]).float()
        valid = torch.from_numpy(mask[start:stop]).bool()
        element_indices = lookup[numbers.clamp(min=0, max=max(ELEMENT_NUMBERS))]
        central = torch.nn.functional.one_hot(
            element_indices.clamp(min=0), num_classes=len(ELEMENT_NUMBERS)
        ).float()
        central = central * valid.unsqueeze(-1)

        distances = torch.cdist(coordinates, coordinates)
        atom_count = numbers.shape[1]
        pair_mask = valid[:, :, None] & valid[:, None, :]
        pair_mask &= ~torch.eye(atom_count, dtype=torch.bool).unsqueeze(0)
        radial = torch.exp(-torch.square((distances[..., None] - centers) / width))
        radial = radial * pair_mask[..., None]
        environment = torch.einsum("bijr,bje->bire", radial, central)
        features = torch.cat((central, environment.flatten(start_dim=2)), dim=-1)
        outputs.append(features.numpy())
    return np.concatenate(outputs).astype(np.float32)


@dataclass(frozen=True)
class DipoleVectorConfig:
    input_dim: int
    hidden_dim: int = 128
    layers: int = 3
    dropout: float = 0.05


class DipoleVectorModel(nn.Module):
    """Predict neutral latent charges, their dipole vector, and its magnitude."""

    def __init__(self, config: DipoleVectorConfig):
        super().__init__()
        self.config = config
        self.input_projection = nn.Sequential(
            nn.Linear(config.input_dim, config.hidden_dim),
            nn.SiLU(),
        )
        self.blocks = nn.ModuleList(
            nn.Sequential(
                nn.LayerNorm(config.hidden_dim),
                nn.Linear(config.hidden_dim, config.hidden_dim),
                nn.SiLU(),
                nn.Dropout(config.dropout),
                nn.Linear(config.hidden_dim, config.hidden_dim),
            )
            for _ in range(config.layers)
        )
        self.charge_head = nn.Sequential(
            nn.LayerNorm(config.hidden_dim),
            nn.Linear(config.hidden_dim, 1),
        )

    def forward(
        self,
        features: torch.Tensor,
        positions: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        hidden = self.input_projection(features)
        for block in self.blocks:
            hidden = hidden + block(hidden)
        valid = mask.to(features.dtype)
        raw_charges = self.charge_head(hidden).squeeze(-1) * valid
        atom_count = valid.sum(dim=1, keepdim=True).clamp(min=1.0)
        charges = (raw_charges - raw_charges.sum(dim=1, keepdim=True) / atom_count) * valid

        center = (positions * valid[..., None]).sum(dim=1, keepdim=True) / atom_count[..., None]
        centered_positions = positions - center
        vector = (charges[..., None] * centered_positions).sum(dim=1)
        magnitude = torch.linalg.vector_norm(vector, dim=-1)
        return vector, magnitude, charges


def _array(checkpoint: dict, key: str) -> np.ndarray:
    value = checkpoint[key]
    return value.numpy() if isinstance(value, torch.Tensor) else np.asarray(value)


@torch.no_grad()
def predict_dipoles(
    model: DipoleVectorModel,
    features: np.ndarray,
    positions: np.ndarray,
    mask: np.ndarray,
    checkpoint: dict,
    batch_size: int = 512,
) -> tuple[np.ndarray, np.ndarray]:
    model.eval()
    normalized = (features - _array(checkpoint, "feature_mean")) / _array(
        checkpoint, "feature_scale"
    )
    vectors = []
    magnitudes = []
    for start in range(0, len(features), batch_size):
        stop = start + batch_size
        vector, magnitude, _ = model(
            torch.from_numpy(normalized[start:stop].astype(np.float32)),
            torch.from_numpy(positions[start:stop]).float(),
            torch.from_numpy(mask[start:stop]).bool(),
        )
        vectors.append(vector.numpy())
        magnitudes.append(magnitude.numpy())
    return np.concatenate(vectors), np.concatenate(magnitudes)


def load_dipole_model(path: str | Path) -> tuple[DipoleVectorModel, dict]:
    checkpoint = torch.load(Path(path), map_location="cpu", weights_only=True)
    model = DipoleVectorModel(DipoleVectorConfig(**checkpoint["model_config"]))
    model.load_state_dict(checkpoint["model_state"])
    model.eval()
    return model, checkpoint


def slice_metrics(truth: np.ndarray, prediction: np.ndarray, threshold: float) -> dict:
    selected = truth < threshold
    if not np.any(selected):
        return {
            "threshold": threshold,
            "count": 0,
            "mae": None,
            "rmse": None,
            "r2": None,
            "mean_prediction": None,
        }
    return {
        "threshold": threshold,
        "count": int(selected.sum()),
        **metrics(truth[selected], prediction[selected]),
        "mean_prediction": float(prediction[selected].mean()),
    }


def evaluate_post_selection_audit(
    model: DipoleVectorModel,
    checkpoint: dict,
    source: np.lib.npyio.NpzFile,
    audit_path: Path,
    near_zero_threshold: float,
) -> dict:
    """Evaluate records absent from the selection dataset without retraining."""
    audit = np.load(audit_path, allow_pickle=False)
    audit_mask = ~np.isin(audit["names"], source["names"])
    audit_features = atomic_environment_features(
        audit["atomic_numbers"],
        audit["positions"],
        audit["mask"],
        radial_features=int(checkpoint["radial_features"]),
        radial_cutoff=float(checkpoint["radial_cutoff"]),
    )
    _, audit_prediction = predict_dipoles(
        model,
        audit_features,
        audit["positions"],
        audit["mask"],
        checkpoint,
    )
    return {
        "records": int(audit_mask.sum()),
        **metrics(audit["targets"][audit_mask], audit_prediction[audit_mask]),
        "near_zero": slice_metrics(
            audit["targets"][audit_mask],
            audit_prediction[audit_mask],
            near_zero_threshold,
        ),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a neutral-charge dipole-vector model.")
    parser.add_argument("--dataset", type=Path, default=Path("data/qm9-small.npz"))
    parser.add_argument("--audit-dataset", type=Path)
    parser.add_argument("--ensemble", type=Path, default=Path("artifacts/molly-ensemble.json"))
    parser.add_argument("--output", type=Path, default=Path("artifacts/dipole-vector.pt"))
    parser.add_argument("--model-card", type=Path, default=Path("artifacts/dipole-vector.json"))
    parser.add_argument("--epochs", type=int, default=300)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=1e-3)
    parser.add_argument("--patience", type=int, default=35)
    parser.add_argument("--hidden-dim", type=int, default=128)
    parser.add_argument("--layers", type=int, default=3)
    parser.add_argument("--dropout", type=float, default=0.05)
    parser.add_argument("--radial-features", type=int, default=12)
    parser.add_argument("--radial-cutoff", type=float, default=5.0)
    parser.add_argument("--near-zero-threshold", type=float, default=0.05)
    parser.add_argument("--near-zero-loss-weight", type=float, default=4.0)
    parser.add_argument("--near-zero-score-weight", type=float, default=0.5)
    parser.add_argument(
        "--audit-only",
        action="store_true",
        help="Attach a later-record audit to an existing checkpoint without retraining.",
    )
    parser.add_argument("--seed", type=int, default=7)
    args = parser.parse_args()

    if args.audit_only:
        if args.audit_dataset is None:
            parser.error("--audit-only requires --audit-dataset")
        source = np.load(args.dataset, allow_pickle=False)
        model, checkpoint = load_dipole_model(args.output)
        post_selection_audit = evaluate_post_selection_audit(
            model,
            checkpoint,
            source,
            args.audit_dataset,
            args.near_zero_threshold,
        )
        checkpoint["model_card"]["evaluation"]["post_selection_audit"] = post_selection_audit
        evaluation = checkpoint["model_card"]["evaluation"]
        if evaluation.get("element_count_baseline") is None:
            split = source["split"]
            evaluation["element_count_baseline"] = element_count_baseline(source, split == 0, split == 2)
        torch.save(checkpoint, args.output)
        args.model_card.parent.mkdir(parents=True, exist_ok=True)
        args.model_card.write_text(
            json.dumps(checkpoint["model_card"], indent=2) + "\n",
            encoding="utf-8",
        )
        print(json.dumps({"post_selection_audit": post_selection_audit}, indent=2))
        return

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    data = np.load(args.dataset, allow_pickle=False)
    train, validation, test = (data["split"] == value for value in range(3))
    print("building invariant atomic environments", flush=True)
    features = atomic_environment_features(
        data["atomic_numbers"],
        data["positions"],
        data["mask"],
        radial_features=args.radial_features,
        radial_cutoff=args.radial_cutoff,
    )
    train_atoms = features[train][data["mask"][train]]
    feature_mean = train_atoms.mean(axis=0)
    feature_scale = train_atoms.std(axis=0)
    feature_scale[feature_scale < 1e-6] = 1.0
    normalized = ((features - feature_mean) / feature_scale).astype(np.float32)

    dataset = TensorDataset(
        torch.from_numpy(normalized[train]),
        torch.from_numpy(data["positions"][train]).float(),
        torch.from_numpy(data["mask"][train]).bool(),
        torch.from_numpy(data["targets"][train]).float(),
    )
    loader = DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=True,
        generator=torch.Generator().manual_seed(args.seed),
    )
    config = DipoleVectorConfig(
        input_dim=features.shape[-1],
        hidden_dim=args.hidden_dim,
        layers=args.layers,
        dropout=args.dropout,
    )
    model = DipoleVectorModel(config)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.learning_rate, weight_decay=1e-5)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=8, min_lr=1e-5
    )
    validation_features = torch.from_numpy(normalized[validation])
    validation_positions = torch.from_numpy(data["positions"][validation]).float()
    validation_mask = torch.from_numpy(data["mask"][validation]).bool()
    validation_targets = data["targets"][validation]
    validation_near_zero = validation_targets < args.near_zero_threshold

    best_score = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(model.state_dict())
    stale = 0
    history = []
    for epoch in range(1, args.epochs + 1):
        model.train()
        losses = []
        for batch_features, batch_positions, batch_mask, batch_targets in loader:
            optimizer.zero_grad(set_to_none=True)
            _, magnitude, charges = model(batch_features, batch_positions, batch_mask)
            point_loss = torch.nn.functional.smooth_l1_loss(
                magnitude, batch_targets, beta=0.2, reduction="none"
            )
            weights = torch.where(
                batch_targets < args.near_zero_threshold,
                torch.full_like(batch_targets, args.near_zero_loss_weight),
                torch.ones_like(batch_targets),
            )
            loss = (point_loss * weights).sum() / weights.sum()
            loss = loss + 1e-5 * torch.square(charges).mean()
            loss.backward()
            optimizer.step()
            losses.append(float(loss.detach()))
        model.eval()
        with torch.no_grad():
            _, validation_prediction, _ = model(
                validation_features, validation_positions, validation_mask
            )
        validation_prediction_np = validation_prediction.numpy()
        validation_mae = float(np.abs(validation_prediction_np - validation_targets).mean())
        near_zero_mae = float(
            np.abs(
                validation_prediction_np[validation_near_zero]
                - validation_targets[validation_near_zero]
            ).mean()
        )
        score = validation_mae + args.near_zero_score_weight * near_zero_mae
        learning_rate = optimizer.param_groups[0]["lr"]
        history.append(
            {
                "epoch": epoch,
                "train_loss": float(np.mean(losses)),
                "validation_mae": validation_mae,
                "near_zero_validation_mae": near_zero_mae,
                "selection_score": score,
                "learning_rate": learning_rate,
            }
        )
        scheduler.step(score)
        if score < best_score:
            best_score = score
            best_epoch = epoch
            best_state = copy.deepcopy(model.state_dict())
            stale = 0
        else:
            stale += 1
        if epoch == 1 or epoch % 10 == 0:
            print(
                f"epoch {epoch:03d} | val {validation_mae:.5f} | near-zero {near_zero_mae:.5f} | best score {best_score:.5f}",
                flush=True,
            )
        if stale >= args.patience:
            print(f"early stopping after {epoch} epochs", flush=True)
            break

    model.load_state_dict(best_state)
    provisional = {
        "feature_mean": torch.from_numpy(feature_mean),
        "feature_scale": torch.from_numpy(feature_scale),
    }
    vectors, prediction = predict_dipoles(
        model, features, data["positions"], data["mask"], provisional
    )
    validation_metrics = metrics(data["targets"][validation], prediction[validation])
    test_metrics = metrics(data["targets"][test], prediction[test])
    near_zero_validation = slice_metrics(
        data["targets"][validation], prediction[validation], args.near_zero_threshold
    )
    near_zero_test = slice_metrics(
        data["targets"][test], prediction[test], args.near_zero_threshold
    )

    ensemble_comparison = None
    element_baseline = element_count_baseline(data, train, test)
    if args.ensemble.exists():
        ensemble_members, _ = load_invariant_ensemble(args.ensemble)
        ensemble_prediction = predict_ensemble(
            ensemble_members,
            data["atomic_numbers"],
            data["positions"],
            data["mask"],
        )
        ensemble_comparison = {
            "validation": metrics(data["targets"][validation], ensemble_prediction[validation]),
            "near_zero_validation": slice_metrics(
                data["targets"][validation],
                ensemble_prediction[validation],
                args.near_zero_threshold,
            ),
            "held_out_test": metrics(data["targets"][test], ensemble_prediction[test]),
            "near_zero_test": slice_metrics(
                data["targets"][test], ensemble_prediction[test], args.near_zero_threshold
            ),
        }

    post_selection_audit = None
    if args.audit_dataset:
        audit_checkpoint = {
            **provisional,
            "radial_features": args.radial_features,
            "radial_cutoff": args.radial_cutoff,
        }
        post_selection_audit = evaluate_post_selection_audit(
            model,
            audit_checkpoint,
            data,
            args.audit_dataset,
            args.near_zero_threshold,
        )

    spot_checks = {}
    for molecule_id in ("000030", "000105"):
        match = np.flatnonzero(np.char.find(data["names"], molecule_id) >= 0)
        if len(match):
            index = int(match[0])
            spot_checks[molecule_id] = {
                "prediction": float(prediction[index]),
                "truth": float(data["targets"][index]),
                "absolute_error": float(abs(prediction[index] - data["targets"][index])),
            }

    angle = 0.73
    transform = np.asarray(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    ) @ np.diag([-1.0, 1.0, 1.0])
    audit_indices = np.flatnonzero(test)[:64]
    moved_positions = data["positions"][audit_indices] @ transform.T + np.asarray([1.4, -0.8, 2.1])
    moved_features = atomic_environment_features(
        data["atomic_numbers"][audit_indices],
        moved_positions,
        data["mask"][audit_indices],
        radial_features=args.radial_features,
        radial_cutoff=args.radial_cutoff,
    )
    moved_vectors, moved_magnitudes = predict_dipoles(
        model,
        moved_features,
        moved_positions.astype(np.float32),
        data["mask"][audit_indices],
        provisional,
    )
    expected_vectors = vectors[audit_indices] @ transform.T
    symmetry_audit = {
        "vector_equivariance_max_abs_error": float(np.max(np.abs(moved_vectors - expected_vectors))),
        "magnitude_invariance_max_abs_error": float(
            np.max(np.abs(moved_magnitudes - prediction[audit_indices]))
        ),
        "prediction_max_abs_error": float(
            np.max(np.abs(moved_magnitudes - prediction[audit_indices]))
        ),
        "minimum_predicted_magnitude": float(prediction.min()),
    }

    model_card = {
        "name": "Molly neutral-charge dipole-vector model",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Educational molecular dipole prediction with explicit vector equivariance",
        "not_for": "Experimental, clinical, consumer-safety, or regulatory decisions",
        "dataset": {
            "name": "QM9",
            "molecules": int(len(data["targets"])),
            "selection": str(data["selection"]),
            "split_strategy": str(data["split_strategy"]),
            "split_seed": int(data["split_seed"]),
            "splits": {
                "train": int(train.sum()),
                "validation": int(validation.sum()),
                "test": int(test.sum()),
            },
        },
        "target": {"name": str(data["target_name"]), "unit": "Debye"},
        "model": {
            "family": "Neutral atomic-charge dipole network",
            "description": "Invariant atom environments produce neutral latent charges; their coordinate-weighted sum is an equivariant dipole vector.",
            **asdict(config),
            "radial_features": args.radial_features,
            "radial_cutoff": args.radial_cutoff,
        },
        "selection_rationale": "Early stopping minimized validation MAE plus a preregistered near-zero validation penalty; the held-out test and later-record audit were reported afterward.",
        "training": {
            "seed": args.seed,
            "best_epoch": best_epoch,
            "requested_epochs": args.epochs,
            "near_zero_threshold": args.near_zero_threshold,
            "near_zero_loss_weight": args.near_zero_loss_weight,
            "near_zero_score_weight": args.near_zero_score_weight,
        },
        "evaluation": {
            "validation": validation_metrics,
            "near_zero_validation": near_zero_validation,
            "held_out_test": test_metrics,
            "near_zero_test": near_zero_test,
            "post_selection_audit": post_selection_audit,
            "element_count_baseline": element_baseline,
            "previous_ensemble": ensemble_comparison,
            "symmetry_audit": symmetry_audit,
            "spot_checks": spot_checks,
        },
        "history": history,
    }
    checkpoint = {
        "format_version": 1,
        "model_config": asdict(config),
        "model_state": {key: value.detach().cpu() for key, value in model.state_dict().items()},
        "feature_mean": torch.from_numpy(feature_mean),
        "feature_scale": torch.from_numpy(feature_scale),
        "radial_features": args.radial_features,
        "radial_cutoff": args.radial_cutoff,
        "target_name": str(data["target_name"]),
        "target_unit": "Debye",
        "model_card": model_card,
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_card.parent.mkdir(parents=True, exist_ok=True)
    torch.save(checkpoint, args.output)
    args.model_card.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "best_epoch": best_epoch,
                "validation": validation_metrics,
                "near_zero_validation": near_zero_validation,
                "held_out_test": test_metrics,
                "near_zero_test": near_zero_test,
                "post_selection_audit": post_selection_audit,
                "spot_checks": spot_checks,
                "symmetry_audit": symmetry_audit,
                "previous_ensemble": ensemble_comparison,
                "saved": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
