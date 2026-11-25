"""Build and serve auditable ensembles of invariant geometric predictors."""

from __future__ import annotations

import argparse
import json
import os
from dataclasses import dataclass
from datetime import datetime, timezone
from itertools import product
from pathlib import Path
from typing import Iterable

import numpy as np

from .data import ELEMENTS
from .geometric_baseline import geometric_features, metrics
from .geometric_mlp import FeatureMLP, load_feature_mlp, predict_mlp


@dataclass
class EnsembleMember:
    model: FeatureMLP
    checkpoint: dict
    weight: float
    path: Path


def simplex_weights(member_count: int, resolution: int) -> Iterable[np.ndarray]:
    """Yield non-negative weights on a fixed grid that sum to one."""
    if member_count < 1 or resolution < 1:
        raise ValueError("member_count and resolution must be positive")
    if member_count == 1:
        yield np.asarray([1.0])
        return
    for prefix in product(range(resolution + 1), repeat=member_count - 1):
        remainder = resolution - sum(prefix)
        if remainder >= 0:
            yield np.asarray((*prefix, remainder), dtype=np.float64) / resolution


def load_invariant_ensemble(path: str | Path) -> tuple[list[EnsembleMember], dict]:
    manifest_path = Path(path)
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    members = []
    for entry in manifest["members"]:
        model_path = Path(entry["path"])
        if not model_path.is_absolute():
            model_path = manifest_path.parent / model_path
        model, checkpoint = load_feature_mlp(model_path)
        members.append(EnsembleMember(model, checkpoint, float(entry["weight"]), model_path))
    if not members or not np.isclose(sum(member.weight for member in members), 1.0):
        raise ValueError("Ensemble weights must sum to one")
    return members, manifest


def predict_ensemble(
    members: list[EnsembleMember],
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    mask: np.ndarray,
) -> np.ndarray:
    cache: dict[tuple[int, float, int, int], np.ndarray] = {}
    prediction = np.zeros(len(atomic_numbers), dtype=np.float64)
    for member in members:
        checkpoint = member.checkpoint
        feature_key = (
            int(checkpoint["radial_features"]),
            float(checkpoint["radial_cutoff"]),
            int(checkpoint["max_atoms"]),
            int(checkpoint.get("bag_features", 0)),
        )
        if feature_key not in cache:
            cache[feature_key] = geometric_features(
                atomic_numbers,
                positions,
                mask,
                radial_features=feature_key[0],
                radial_cutoff=feature_key[1],
                max_atoms=feature_key[2],
                bag_features=feature_key[3],
            )
        prediction += member.weight * predict_mlp(member.model, cache[feature_key], checkpoint)
    return prediction


def element_count_baseline(data: np.lib.npyio.NpzFile, train: np.ndarray, test: np.ndarray) -> dict[str, float]:
    numbers = data["atomic_numbers"]
    columns = [(numbers == number).sum(axis=1) for number in ELEMENTS.values()]
    columns.append(np.ones(len(numbers)))
    features = np.column_stack(columns).astype(np.float64)
    coefficients, *_ = np.linalg.lstsq(features[train], data["targets"][train], rcond=None)
    prediction = np.sum(features[test] * coefficients[None, :], axis=1)
    return metrics(data["targets"][test], prediction)


def main() -> None:
    parser = argparse.ArgumentParser(description="Select and record an invariant MLP ensemble.")
    parser.add_argument("--dataset", type=Path, default=Path("data/qm9-small.npz"))
    parser.add_argument("--audit-dataset", type=Path)
    parser.add_argument(
        "--member",
        type=Path,
        action="append",
        dest="members",
        help="Candidate checkpoint; repeat for multiple candidates.",
    )
    parser.add_argument("--resolution", type=int, default=40)
    parser.add_argument("--output", type=Path, default=Path("artifacts/molly-ensemble.json"))
    args = parser.parse_args()
    candidate_paths = args.members or [
        Path("artifacts/geometric-mlp-candidate.pt"),
        Path("artifacts/geometric-mlp-huber.pt"),
        Path("artifacts/geometric-mlp-bag.pt"),
    ]
    data = np.load(args.dataset, allow_pickle=False)
    train, validation, test = (data["split"] == value for value in range(3))
    loaded = []
    candidate_predictions = []
    for candidate_path in candidate_paths:
        model, checkpoint = load_feature_mlp(candidate_path)
        member = EnsembleMember(model, checkpoint, 0.0, candidate_path)
        loaded.append(member)
        candidate_predictions.append(
            predict_ensemble(
                [EnsembleMember(model, checkpoint, 1.0, candidate_path)],
                data["atomic_numbers"],
                data["positions"],
                data["mask"],
            )
        )
    prediction_matrix = np.stack(candidate_predictions)

    def blend(weights: np.ndarray, values: np.ndarray) -> np.ndarray:
        # An explicit reduction avoids sporadic Accelerate/BLAS warnings on some macOS builds.
        return np.sum(weights[:, None] * values, axis=0)

    best_weights = min(
        simplex_weights(len(loaded), args.resolution),
        key=lambda weights: np.abs(
            blend(weights, prediction_matrix[:, validation]) - data["targets"][validation]
        ).mean(),
    )
    for member, weight in zip(loaded, best_weights):
        member.weight = float(weight)
    prediction = blend(best_weights, prediction_matrix)
    validation_mae = float(np.abs(prediction[validation] - data["targets"][validation]).mean())
    test_metrics = metrics(data["targets"][test], prediction[test])

    test_indices = np.flatnonzero(test)
    match = test_indices[np.char.find(data["names"][test], "000030") >= 0]
    spot_check = None
    if len(match):
        index = int(match[0])
        spot_check = {
            "prediction": float(prediction[index]),
            "truth": float(data["targets"][index]),
            "absolute_error": float(abs(prediction[index] - data["targets"][index])),
        }

    audit_metrics = None
    if args.audit_dataset:
        audit_data = np.load(args.audit_dataset, allow_pickle=False)
        known_names = set(data["names"].tolist())
        audit_mask = np.asarray([name not in known_names for name in audit_data["names"]])
        audit_prediction = predict_ensemble(
            loaded,
            audit_data["atomic_numbers"],
            audit_data["positions"],
            audit_data["mask"],
        )
        audit_metrics = {
            "records": int(audit_mask.sum()),
            **metrics(audit_data["targets"][audit_mask], audit_prediction[audit_mask]),
        }

    angle = 0.73
    rotation = np.asarray(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    ) @ np.diag([-1.0, 1.0, 1.0])
    audit_indices = test_indices[:64]
    transformed_positions = data["positions"][audit_indices] @ rotation.T + np.asarray([1.4, -0.8, 2.1])
    transformed_prediction = predict_ensemble(
        loaded,
        data["atomic_numbers"][audit_indices],
        transformed_positions,
        data["mask"][audit_indices],
    )
    symmetry_error = float(np.max(np.abs(transformed_prediction - prediction[audit_indices])))

    model_card = {
        "name": "Molly invariant geometric ensemble",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Educational molecular-property prediction and symmetry demonstration",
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
            "family": "Invariant geometric MLP ensemble",
            "members": [
                {
                    "family": member.checkpoint["model_card"]["model"]["family"],
                    "loss": member.checkpoint["model_card"]["training"].get("loss", "mse"),
                    "bag_features": int(member.checkpoint.get("bag_features", 0)),
                    "weight": member.weight,
                }
                for member in loaded
            ],
        },
        "selection_rationale": "Convex weights were selected by lowest validation MAE; test and audit results were reported afterward.",
        "evaluation": {
            "validation_mae": validation_mae,
            "held_out_test": test_metrics,
            "post_selection_audit": audit_metrics,
            "element_count_baseline": element_count_baseline(data, train, test),
            "symmetry_audit": {"prediction_max_abs_error": symmetry_error},
            "spot_check_000030": spot_check,
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    members_json = []
    for member in loaded:
        relative_path = os.path.relpath(member.path.resolve(), args.output.parent.resolve())
        members_json.append({"path": relative_path, "weight": member.weight})
    manifest = {
        "format_version": 1,
        "target_name": str(data["target_name"]),
        "target_unit": "Debye",
        "members": members_json,
        "model_card": model_card,
    }
    args.output.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                "weights": best_weights.tolist(),
                "validation_mae": validation_mae,
                "held_out_test": test_metrics,
                "post_selection_audit": audit_metrics,
                "spot_check_000030": spot_check,
                "symmetry_max_abs_error": symmetry_error,
                "saved": str(args.output),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
