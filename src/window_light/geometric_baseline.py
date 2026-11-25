"""Fast invariant molecular descriptors and ridge-regression control model."""

from __future__ import annotations

import argparse
import json
from datetime import datetime, timezone
from itertools import combinations_with_replacement
from pathlib import Path

import numpy as np
import torch

from .data import ELEMENTS


ELEMENT_NUMBERS = tuple(ELEMENTS.values())
PAIR_TYPES = tuple(combinations_with_replacement(ELEMENT_NUMBERS, 2))


def geometric_features(
    atomic_numbers: np.ndarray,
    positions: np.ndarray,
    mask: np.ndarray,
    radial_features: int = 12,
    radial_cutoff: float = 5.0,
    max_atoms: int | None = None,
    bag_features: int = 0,
) -> np.ndarray:
    """Build invariant count, distance, Coulomb and optional bag-of-bonds features."""
    rows = []
    centers = np.linspace(0.0, radial_cutoff, radial_features)
    width = radial_cutoff / max(radial_features - 1, 1)
    pair_to_index = {pair: index for index, pair in enumerate(PAIR_TYPES)}
    output_atoms = max_atoms or atomic_numbers.shape[1]
    for numbers_row, positions_row, mask_row in zip(atomic_numbers, positions, mask):
        numbers = numbers_row[mask_row].astype(np.float64)
        coordinates = positions_row[mask_row].astype(np.float64)
        counts = np.asarray([(numbers == number).sum() for number in ELEMENT_NUMBERS], dtype=np.float64)

        displacement = coordinates[:, None, :] - coordinates[None, :, :]
        distances = np.sqrt(np.square(displacement).sum(axis=-1) + 1e-12)
        coulomb = np.outer(numbers, numbers) / distances
        np.fill_diagonal(coulomb, 0.5 * np.power(numbers, 2.4))
        eigenvalues = np.linalg.eigvalsh(coulomb)
        eigenvalues = eigenvalues[np.argsort(np.abs(eigenvalues))[::-1]]
        if len(eigenvalues) > output_atoms:
            raise ValueError(f"Molecule has {len(eigenvalues)} atoms; model supports {output_atoms}")
        eigenvalues = np.pad(eigenvalues, (0, output_atoms - len(eigenvalues)))

        pair_histogram = np.zeros((len(PAIR_TYPES), radial_features), dtype=np.float64)
        pair_bags: list[list[float]] = [[] for _ in PAIR_TYPES]
        for left in range(len(numbers)):
            for right in range(left + 1, len(numbers)):
                pair = tuple(sorted((int(numbers[left]), int(numbers[right]))))
                pair_index = pair_to_index[pair]
                pair_histogram[pair_index] += np.exp(-np.square((distances[left, right] - centers) / width))
                if bag_features:
                    pair_bags[pair_index].append(
                        float(numbers[left] * numbers[right] / distances[left, right])
                    )
        components = [counts, eigenvalues, pair_histogram.ravel()]
        if bag_features:
            bag_row = np.zeros((len(PAIR_TYPES), bag_features), dtype=np.float64)
            for pair_index, values in enumerate(pair_bags):
                ordered = sorted(values, reverse=True)[:bag_features]
                bag_row[pair_index, : len(ordered)] = ordered
            components.append(bag_row.ravel())
        rows.append(np.concatenate(components))
    return np.asarray(rows)


def fit_ridge(
    train_features: np.ndarray,
    train_targets: np.ndarray,
    validation_features: np.ndarray,
    validation_targets: np.ndarray,
) -> dict:
    mean = train_features.mean(axis=0)
    scale = train_features.std(axis=0)
    scale[scale < 1e-10] = 1.0
    train = (train_features - mean) / scale
    validation = (validation_features - mean) / scale
    target_mean = float(train_targets.mean())
    centered_target = train_targets - target_mean
    # Explicit reductions avoid sporadic Accelerate/BLAS warnings on some macOS builds.
    gram = np.einsum("ni,nj->ij", train, train, optimize=False)
    right_hand_side = np.sum(train * centered_target[:, None], axis=0)
    best = None
    for alpha in np.logspace(-4, 4, 17):
        coefficients = np.linalg.solve(gram + alpha * np.eye(gram.shape[0]), right_hand_side)
        prediction = np.sum(validation * coefficients[None, :], axis=1) + target_mean
        mae = float(np.abs(prediction - validation_targets).mean())
        if best is None or mae < best["validation_mae"]:
            best = {
                "alpha": float(alpha),
                "validation_mae": mae,
                "mean": mean,
                "scale": scale,
                "target_mean": target_mean,
                "coefficients": coefficients,
            }
    assert best is not None
    return best


def predict_ridge(model: dict, features: np.ndarray) -> np.ndarray:
    normalized = (features - model["mean"]) / model["scale"]
    return np.sum(normalized * model["coefficients"][None, :], axis=1) + model["target_mean"]


@torch.no_grad()
def predict_egnn(checkpoint: Path, data: np.lib.npyio.NpzFile, batch_size: int = 64) -> np.ndarray:
    from .train import load_trained_model

    model, _ = load_trained_model(checkpoint)
    predictions = []
    for start in range(0, len(data["targets"]), batch_size):
        stop = start + batch_size
        numbers = torch.from_numpy(data["atomic_numbers"][start:stop]).long()
        positions = torch.from_numpy(data["positions"][start:stop]).float()
        mask = torch.from_numpy(data["mask"][start:stop]).bool()
        predictions.append(model.predict(numbers, positions, mask).numpy())
    return np.concatenate(predictions)


def metrics(truth: np.ndarray, prediction: np.ndarray) -> dict[str, float]:
    residual = prediction - truth
    total = np.square(truth - truth.mean()).sum()
    return {
        "mae": float(np.abs(residual).mean()),
        "rmse": float(np.sqrt(np.square(residual).mean())),
        "r2": float(1.0 - np.square(residual).sum() / total),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate an invariant geometric ridge control.")
    parser.add_argument("--dataset", type=Path, default=Path("data/qm9-small.npz"))
    parser.add_argument("--egnn", type=Path)
    parser.add_argument("--output", type=Path, default=Path("artifacts/geometric-ridge.npz"))
    parser.add_argument("--model-card", type=Path, default=Path("artifacts/geometric-ridge-card.json"))
    args = parser.parse_args()
    data = np.load(args.dataset, allow_pickle=False)
    features = geometric_features(data["atomic_numbers"], data["positions"], data["mask"])
    train, validation, test = (data["split"] == value for value in range(3))
    model = fit_ridge(features[train], data["targets"][train], features[validation], data["targets"][validation])
    prediction = predict_ridge(model, features[test])
    names = data["names"][test]
    held_out_metrics = metrics(data["targets"][test], prediction)
    result = {
        "alpha": model["alpha"],
        "validation_mae": model["validation_mae"],
        "held_out_test": held_out_metrics,
    }
    egnn_card = None
    if args.egnn and args.egnn.exists():
        from .train import load_trained_model

        _, egnn_checkpoint = load_trained_model(args.egnn)
        egnn_card = egnn_checkpoint["model_card"]
        egnn_prediction = predict_egnn(args.egnn, data)
        validation_weights = np.linspace(0.0, 1.0, 21)
        best_weight = min(
            validation_weights,
            key=lambda weight: np.abs(
                (1.0 - weight) * predict_ridge(model, features[validation])
                + weight * egnn_prediction[validation]
                - data["targets"][validation]
            ).mean(),
        )
        ensemble = (1.0 - best_weight) * prediction + best_weight * egnn_prediction[test]
        result["ensemble"] = {
            "egnn_weight": float(best_weight),
            "ridge_weight": float(1.0 - best_weight),
            "held_out_test": metrics(data["targets"][test], ensemble),
        }
    match = np.flatnonzero(np.char.find(names, "000030") >= 0)
    if len(match):
        index = int(match[0])
        result["molecule_000030"] = {
            "prediction": float(prediction[index]),
            "truth": float(data["targets"][test][index]),
            "absolute_error": float(abs(prediction[index] - data["targets"][test][index])),
        }
        if args.egnn and args.egnn.exists():
            global_index = int(np.flatnonzero(test)[index])
            ensemble_value = (
                (1.0 - best_weight) * prediction[index]
                + best_weight * egnn_prediction[global_index]
            )
            result["molecule_000030"]["ensemble_prediction"] = float(ensemble_value)
            result["molecule_000030"]["ensemble_absolute_error"] = float(
                abs(ensemble_value - data["targets"][test][index])
            )

    angle = 0.73
    rotation = np.asarray(
        [[np.cos(angle), -np.sin(angle), 0.0], [np.sin(angle), np.cos(angle), 0.0], [0.0, 0.0, 1.0]]
    )
    rotation = rotation @ np.diag([-1.0, 1.0, 1.0])
    transformed_positions = data["positions"][test][:64] @ rotation.T + np.asarray([1.4, -0.8, 2.1])
    transformed_features = geometric_features(
        data["atomic_numbers"][test][:64], transformed_positions, data["mask"][test][:64]
    )
    transformed_prediction = predict_ridge(model, transformed_features)
    symmetry_error = float(np.max(np.abs(transformed_prediction - prediction[:64])))
    element_baseline = (
        egnn_card["evaluation"]["element_count_baseline"]
        if egnn_card is not None
        else {"mae": None, "rmse": None, "r2": None}
    )
    model_card = {
        "name": "Molly geometric predictor",
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "purpose": "Educational molecular-property prediction and symmetry demonstration",
        "not_for": "Experimental, clinical, consumer-safety, or regulatory decisions",
        "dataset": {
            "name": "QM9",
            "path": str(args.dataset),
            "source_url": str(data["source_url"]),
            "molecules": int(len(data["targets"])),
            "selection": str(data["selection"]),
            "split_strategy": str(data["split_strategy"]),
            "split_seed": int(data["split_seed"]),
            "splits": {"train": int(train.sum()), "validation": int(validation.sum()), "test": int(test.sum())},
        },
        "target": {"name": str(data["target_name"]), "unit": "Debye"},
        "model": {
            "family": "Invariant geometric ridge",
            "features": "element counts, pair-distance radial histograms, Coulomb-matrix eigenvalues",
            "radial_features": 12,
            "radial_cutoff": 5.0,
            "ridge_alpha": model["alpha"],
        },
        "selection_rationale": "Lowest validation MAE among the evaluated deployable models; test reported once",
        "evaluation": {
            "held_out_test": held_out_metrics,
            "validation_mae": model["validation_mae"],
            "element_count_baseline": element_baseline,
            "neural_egnn": egnn_card["evaluation"]["held_out_test"] if egnn_card is not None else None,
            "symmetry_audit": {"prediction_max_abs_error": symmetry_error},
            "spot_check_000030": result.get("molecule_000030"),
        },
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.model_card.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        args.output,
        mean=model["mean"],
        scale=model["scale"],
        coefficients=model["coefficients"],
        target_mean=np.asarray(model["target_mean"]),
        alpha=np.asarray(model["alpha"]),
        radial_features=np.asarray(12),
        radial_cutoff=np.asarray(5.0),
        max_atoms=np.asarray(data["atomic_numbers"].shape[1]),
        target_name=data["target_name"],
        target_unit=np.asarray("Debye"),
        model_card_json=np.asarray(json.dumps(model_card)),
    )
    args.model_card.write_text(json.dumps(model_card, indent=2) + "\n", encoding="utf-8")
    result["symmetry_max_abs_error"] = symmetry_error
    result["saved"] = str(args.output)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
