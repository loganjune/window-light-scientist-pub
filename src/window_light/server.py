"""Small standard-library API and static server for the model demo."""

from __future__ import annotations

import argparse
import json
import math
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from importlib.resources import files
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

import numpy as np
import torch

from .data import ELEMENTS
from .dipole_vector import (
    DipoleVectorModel,
    atomic_environment_features,
    load_dipole_model,
    predict_dipoles,
)
from .ensemble import EnsembleMember, load_invariant_ensemble, predict_ensemble
from .geometric_baseline import geometric_features, predict_ridge
from .train import load_trained_model


ALLOWED_ATOMIC_NUMBERS = frozenset(ELEMENTS.values())
CONTENT_TYPES = {".html": "text/html; charset=utf-8", ".css": "text/css; charset=utf-8", ".js": "text/javascript; charset=utf-8"}


def validate_molecule(payload: Any) -> tuple[list[int], list[list[float]]]:
    if not isinstance(payload, dict):
        raise ValueError("Request must be a JSON object")
    atomic_numbers = payload.get("atomic_numbers")
    positions = payload.get("positions")
    if not isinstance(atomic_numbers, list) or not isinstance(positions, list):
        raise ValueError("atomic_numbers and positions must be lists")
    if not 1 <= len(atomic_numbers) <= 29 or len(positions) != len(atomic_numbers):
        raise ValueError("Provide matching arrays for 1 to 29 atoms")
    clean_numbers: list[int] = []
    clean_positions: list[list[float]] = []
    for number, position in zip(atomic_numbers, positions):
        if isinstance(number, bool) or not isinstance(number, int) or number not in ALLOWED_ATOMIC_NUMBERS:
            raise ValueError("This QM9 model supports H, C, N, O and F only")
        if not isinstance(position, list) or len(position) != 3:
            raise ValueError("Every atom needs three coordinates")
        coordinates = [float(value) for value in position]
        if not all(math.isfinite(value) for value in coordinates):
            raise ValueError("Coordinates must be finite numbers")
        clean_numbers.append(number)
        clean_positions.append(coordinates)
    return clean_numbers, clean_positions


class ScientistState:
    def __init__(
        self,
        checkpoint_path: Path,
        dataset_path: Path,
        ridge_path: Path | None = None,
        ensemble_path: Path | None = None,
        dipole_path: Path | None = None,
    ):
        self.checkpoint_path = checkpoint_path
        self.dataset_path = dataset_path
        self.model = None
        self.checkpoint: dict[str, Any] | None = None
        self.ridge: dict[str, Any] | None = None
        self.ensemble: list[EnsembleMember] | None = None
        self.dipole_model: DipoleVectorModel | None = None
        self.dipole_checkpoint: dict[str, Any] | None = None
        self.active_model_card: dict[str, Any] | None = None
        self.dataset: dict[str, np.ndarray] | None = None
        self.error: str | None = None
        try:
            if not dataset_path.exists():
                raise FileNotFoundError(f"Missing {dataset_path}")
            if checkpoint_path.exists():
                self.model, self.checkpoint = load_trained_model(checkpoint_path)
            if dipole_path is not None and dipole_path.exists():
                self.dipole_model, self.dipole_checkpoint = load_dipole_model(dipole_path)
                self.active_model_card = self.dipole_checkpoint["model_card"]
            elif ensemble_path is not None and ensemble_path.exists():
                self.ensemble, ensemble_manifest = load_invariant_ensemble(ensemble_path)
                self.active_model_card = ensemble_manifest["model_card"]
                self.ensemble_target = str(ensemble_manifest["target_name"])
                self.ensemble_unit = str(ensemble_manifest["target_unit"])
            elif ridge_path is not None and ridge_path.exists():
                ridge_data = np.load(ridge_path, allow_pickle=False)
                self.ridge = {
                    "mean": ridge_data["mean"],
                    "scale": ridge_data["scale"],
                    "coefficients": ridge_data["coefficients"],
                    "target_mean": float(ridge_data["target_mean"]),
                    "radial_features": int(ridge_data["radial_features"]),
                    "radial_cutoff": float(ridge_data["radial_cutoff"]),
                    "max_atoms": int(ridge_data["max_atoms"]),
                    "target_name": str(ridge_data["target_name"]),
                    "target_unit": str(ridge_data["target_unit"]),
                }
                self.active_model_card = json.loads(str(ridge_data["model_card_json"]))
            elif self.checkpoint is not None:
                self.active_model_card = self.checkpoint["model_card"]
            else:
                raise FileNotFoundError("No trained predictor was found")
            loaded = np.load(dataset_path, allow_pickle=False)
            self.dataset = {key: loaded[key] for key in loaded.files}
        except (FileNotFoundError, KeyError, RuntimeError, ValueError) as exc:
            self.error = str(exc)

    @property
    def ready(self) -> bool:
        return (
            self.dipole_model is not None
            or self.ensemble is not None
            or self.ridge is not None
            or self.model is not None
        ) and self.dataset is not None

    def health(self) -> dict[str, Any]:
        return {
            "ready": self.ready,
            "service": "Window Light Scientist",
            "message": "Model ready" if self.ready else self.error,
            "active_model": self.active_model_card["model"]["family"] if self.active_model_card else None,
            "setup": None if self.ready else "Run window-light-prepare, then window-light-train.",
        }

    def examples(self, limit: int = 8) -> list[dict[str, Any]]:
        if not self.ready or self.dataset is None:
            return []
        indices = np.flatnonzero(self.dataset["split"] == 2)[:limit]
        examples = []
        for index in indices:
            valid = self.dataset["mask"][index].astype(bool)
            examples.append(
                {
                    "name": str(self.dataset["names"][index]),
                    "atomic_numbers": self.dataset["atomic_numbers"][index][valid].tolist(),
                    "positions": self.dataset["positions"][index][valid].round(6).tolist(),
                    "truth": float(self.dataset["targets"][index]),
                }
            )
        return examples

    @torch.no_grad()
    def predict(self, payload: Any) -> dict[str, Any]:
        if not self.ready:
            raise RuntimeError(self.error or "Model is not ready")
        atomic_numbers, positions = validate_molecule(payload)
        if self.dipole_model is not None and self.dipole_checkpoint is not None:
            numbers_array = np.asarray([atomic_numbers], dtype=np.int64)
            positions_array = np.asarray([positions], dtype=np.float32)
            mask_array = np.ones_like(numbers_array, dtype=bool)
            features = atomic_environment_features(
                numbers_array,
                positions_array,
                mask_array,
                radial_features=int(self.dipole_checkpoint["radial_features"]),
                radial_cutoff=float(self.dipole_checkpoint["radial_cutoff"]),
            )
            vector, magnitude = predict_dipoles(
                self.dipole_model,
                features,
                positions_array,
                mask_array,
                self.dipole_checkpoint,
            )
            return {
                "prediction": float(magnitude[0]),
                "vector": vector[0].tolist(),
                "target": self.dipole_checkpoint["target_name"],
                "unit": self.dipole_checkpoint["target_unit"],
            }
        if self.ensemble is not None:
            numbers_array = np.asarray([atomic_numbers], dtype=np.int64)
            positions_array = np.asarray([positions], dtype=np.float64)
            mask_array = np.ones_like(numbers_array, dtype=bool)
            prediction = float(
                predict_ensemble(self.ensemble, numbers_array, positions_array, mask_array)[0]
            )
            return {
                "prediction": prediction,
                "target": self.ensemble_target,
                "unit": self.ensemble_unit,
            }
        if self.ridge is not None:
            numbers_array = np.asarray([atomic_numbers], dtype=np.int64)
            positions_array = np.asarray([positions], dtype=np.float64)
            mask_array = np.ones_like(numbers_array, dtype=bool)
            features = geometric_features(
                numbers_array,
                positions_array,
                mask_array,
                radial_features=self.ridge["radial_features"],
                radial_cutoff=self.ridge["radial_cutoff"],
                max_atoms=self.ridge["max_atoms"],
            )
            prediction = float(predict_ridge(self.ridge, features)[0])
            return {
                "prediction": prediction,
                "target": self.ridge["target_name"],
                "unit": self.ridge["target_unit"],
            }
        assert self.model is not None and self.checkpoint is not None
        numbers = torch.tensor([atomic_numbers], dtype=torch.long)
        coordinates = torch.tensor([positions], dtype=torch.float32)
        mask = torch.ones_like(numbers, dtype=torch.bool)
        prediction = float(self.model.predict(numbers, coordinates, mask).item())
        return {
            "prediction": prediction,
            "target": self.checkpoint["target_name"],
            "unit": self.checkpoint["target_unit"],
        }


def make_handler(state: ScientistState):
    web_root = files("window_light").joinpath("web")

    class Handler(BaseHTTPRequestHandler):
        server_version = "WindowLight/0.1"

        def send_json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
            body = json.dumps(value).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            path = urlparse(self.path).path
            if path == "/favicon.ico":
                self.send_response(HTTPStatus.NO_CONTENT)
                self.end_headers()
                return
            if path == "/api/health":
                self.send_json(state.health())
                return
            if path == "/api/examples":
                if not state.ready:
                    self.send_json(state.health(), HTTPStatus.SERVICE_UNAVAILABLE)
                else:
                    self.send_json({"examples": state.examples()})
                return
            if path == "/api/model-card":
                if not state.ready or state.active_model_card is None:
                    self.send_json(state.health(), HTTPStatus.SERVICE_UNAVAILABLE)
                else:
                    self.send_json(state.active_model_card)
                return
            asset_name = "index.html" if path in ("/", "/index.html") else path.lstrip("/")
            if asset_name not in {"index.html", "styles.css", "app.js"}:
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            asset = web_root.joinpath(asset_name)
            body = asset.read_bytes()
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", CONTENT_TYPES[Path(asset_name).suffix])
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_POST(self) -> None:  # noqa: N802 - BaseHTTPRequestHandler API
            if urlparse(self.path).path != "/api/predict":
                self.send_error(HTTPStatus.NOT_FOUND)
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
                if length <= 0 or length > 1_000_000:
                    raise ValueError("JSON body must be between 1 byte and 1 MB")
                payload = json.loads(self.rfile.read(length))
                self.send_json(state.predict(payload))
            except (json.JSONDecodeError, TypeError, ValueError) as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.BAD_REQUEST)
            except RuntimeError as exc:
                self.send_json({"error": str(exc)}, HTTPStatus.SERVICE_UNAVAILABLE)

    return Handler


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Serve the Window Light Scientist demo.")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=4174)
    parser.add_argument("--checkpoint", type=Path, default=Path("artifacts/egnn.pt"))
    parser.add_argument("--ensemble", type=Path, default=Path("artifacts/molly-ensemble.json"))
    parser.add_argument("--dipole", type=Path, default=Path("artifacts/dipole-vector.pt"))
    parser.add_argument("--ridge", type=Path, default=Path("artifacts/geometric-ridge.npz"))
    parser.add_argument("--dataset", type=Path, default=Path("data/qm9-small.npz"))
    return parser


def main() -> None:
    args = build_parser().parse_args()
    state = ScientistState(args.checkpoint, args.dataset, args.ridge, args.ensemble, args.dipole)
    server = ThreadingHTTPServer((args.host, args.port), make_handler(state))
    print(f"Window Light Scientist: http://{args.host}:{args.port}")
    if not state.ready:
        print(f"Setup needed: {state.error}")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\nStopping server")
    finally:
        server.server_close()


if __name__ == "__main__":
    main()
