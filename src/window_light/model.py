"""A compact E(n)-equivariant graph neural network implemented in plain PyTorch."""

from __future__ import annotations

from dataclasses import asdict, dataclass

import torch
from torch import nn


@dataclass(frozen=True)
class ModelConfig:
    hidden_dim: int = 96
    layers: int = 4
    max_atomic_number: int = 9
    coordinate_scale: float = 0.1
    radial_features: int = 0
    radial_cutoff: float = 5.0
    pooling: str = "mean"

    def to_dict(self) -> dict:
        return asdict(self)


def mlp(input_dim: int, hidden_dim: int, output_dim: int, *, final_activation: bool = False) -> nn.Sequential:
    blocks: list[nn.Module] = [
        nn.Linear(input_dim, hidden_dim),
        nn.SiLU(),
        nn.Linear(hidden_dim, output_dim),
    ]
    if final_activation:
        blocks.append(nn.SiLU())
    return nn.Sequential(*blocks)


class EGNNLayer(nn.Module):
    """One message-passing layer with equivariant coordinate updates.

    Scalar node features depend only on invariant squared distances. Coordinate
    changes are weighted sums of relative displacement vectors, so they rotate,
    translate and reflect with the input.
    """

    def __init__(
        self,
        hidden_dim: int,
        coordinate_scale: float = 0.1,
        radial_features: int = 0,
        radial_cutoff: float = 5.0,
    ):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.coordinate_scale = coordinate_scale
        self.radial_features = radial_features
        edge_features = radial_features if radial_features > 0 else 1
        self.edge_mlp = mlp(hidden_dim * 2 + edge_features, hidden_dim, hidden_dim, final_activation=True)
        self.node_mlp = mlp(hidden_dim * 2, hidden_dim, hidden_dim)
        self.coordinate_mlp = mlp(hidden_dim, hidden_dim, 1)
        self.node_norm = nn.LayerNorm(hidden_dim)
        coordinate_output = self.coordinate_mlp[-1]
        assert isinstance(coordinate_output, nn.Linear)
        nn.init.xavier_uniform_(coordinate_output.weight, gain=0.001)
        nn.init.zeros_(coordinate_output.bias)
        centers = torch.linspace(0.0, radial_cutoff, radial_features) if radial_features > 0 else torch.empty(0)
        self.register_buffer("radial_centers", centers, persistent=False)
        self.radial_width = radial_cutoff / max(radial_features - 1, 1)

    def forward(
        self,
        features: torch.Tensor,
        coordinates: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        batch, nodes, hidden = features.shape
        if hidden != self.hidden_dim or coordinates.shape != (batch, nodes, 3):
            raise ValueError("Unexpected EGNN tensor shape")

        valid = mask.bool()
        pair_mask = valid[:, :, None] & valid[:, None, :]
        pair_mask &= ~torch.eye(nodes, dtype=torch.bool, device=features.device)[None, :, :]
        edge_weight = pair_mask.to(features.dtype)

        displacement = coordinates[:, :, None, :] - coordinates[:, None, :, :]
        distance_squared = displacement.square().sum(dim=-1, keepdim=True)
        if self.radial_features > 0:
            distance = torch.sqrt(distance_squared + 1e-8)
            distance_features = torch.exp(
                -((distance - self.radial_centers.view(1, 1, 1, -1)) / self.radial_width).square()
            )
        else:
            distance_features = distance_squared
        left = features[:, :, None, :].expand(-1, -1, nodes, -1)
        right = features[:, None, :, :].expand(-1, nodes, -1, -1)
        messages = self.edge_mlp(torch.cat((left, right, distance_features), dim=-1))
        messages = messages * edge_weight[..., None]

        neighbors = edge_weight.sum(dim=2, keepdim=True).clamp_min(1.0)
        coordinate_weights = self.coordinate_mlp(messages).squeeze(-1) * edge_weight
        delta = (displacement * coordinate_weights[..., None]).sum(dim=2) / neighbors
        node_weight = valid.to(features.dtype)[..., None]
        coordinates = coordinates + self.coordinate_scale * delta * node_weight

        aggregate = messages.sum(dim=2) / neighbors
        update = self.node_mlp(torch.cat((features, aggregate), dim=-1))
        features = self.node_norm(features + update) * node_weight
        return features, coordinates


class MolecularEGNN(nn.Module):
    """EGNN encoder with an invariant graph-level scalar readout."""

    def __init__(self, config: ModelConfig | None = None, target_mean: float = 0.0, target_std: float = 1.0):
        super().__init__()
        self.config = config or ModelConfig()
        self.embedding = nn.Embedding(self.config.max_atomic_number + 1, self.config.hidden_dim, padding_idx=0)
        self.layers = nn.ModuleList(
            EGNNLayer(
                self.config.hidden_dim,
                self.config.coordinate_scale,
                self.config.radial_features,
                self.config.radial_cutoff,
            )
            for _ in range(self.config.layers)
        )
        if self.config.pooling not in {"mean", "mean_sum"}:
            raise ValueError("pooling must be 'mean' or 'mean_sum'")
        readout_features = self.config.hidden_dim * (2 if self.config.pooling == "mean_sum" else 1)
        self.readout = mlp(readout_features, self.config.hidden_dim, 1)
        self.register_buffer("target_mean", torch.tensor(float(target_mean)))
        self.register_buffer("target_std", torch.tensor(max(float(target_std), 1e-8)))

    def encode(
        self,
        atomic_numbers: torch.Tensor,
        coordinates: torch.Tensor,
        mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        features = self.embedding(atomic_numbers)
        features = features * mask[..., None].to(features.dtype)
        for layer in self.layers:
            features, coordinates = layer(features, coordinates, mask)
        return features, coordinates

    def forward(self, atomic_numbers: torch.Tensor, coordinates: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        features, _ = self.encode(atomic_numbers, coordinates, mask)
        weights = mask[..., None].to(features.dtype)
        summed = (features * weights).sum(dim=1)
        pooled = summed / weights.sum(dim=1).clamp_min(1.0)
        if self.config.pooling == "mean_sum":
            pooled = torch.cat((pooled, summed), dim=-1)
        return self.readout(pooled).squeeze(-1)

    def predict(self, atomic_numbers: torch.Tensor, coordinates: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        normalized = self(atomic_numbers, coordinates, mask)
        return normalized * self.target_std + self.target_mean


def orthogonal_transform(
    batch_size: int,
    *,
    device: torch.device,
    dtype: torch.dtype,
    seed: int = 17,
    allow_reflection: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Create deterministic random orthogonal matrices and translations."""
    generator = torch.Generator(device=device)
    generator.manual_seed(seed)
    raw = torch.randn(batch_size, 3, 3, generator=generator, device=device, dtype=dtype)
    rotation, _ = torch.linalg.qr(raw)
    if not allow_reflection:
        determinant = torch.linalg.det(rotation)
        rotation[:, :, -1] *= torch.where(determinant < 0, -1.0, 1.0)[:, None]
    translation = torch.randn(batch_size, 1, 3, generator=generator, device=device, dtype=dtype) * 3.0
    return rotation, translation


def transform_coordinates(coordinates: torch.Tensor, rotation: torch.Tensor, translation: torch.Tensor) -> torch.Tensor:
    return torch.matmul(coordinates, rotation.transpose(1, 2)) + translation


@torch.no_grad()
def symmetry_audit(
    model: MolecularEGNN,
    atomic_numbers: torch.Tensor,
    coordinates: torch.Tensor,
    mask: torch.Tensor,
) -> dict[str, float]:
    model.eval()
    rotation, translation = orthogonal_transform(
        coordinates.shape[0], device=coordinates.device, dtype=coordinates.dtype
    )
    transformed = transform_coordinates(coordinates, rotation, translation)
    prediction = model.predict(atomic_numbers, coordinates, mask)
    transformed_prediction = model.predict(atomic_numbers, transformed, mask)
    _, output_coordinates = model.encode(atomic_numbers, coordinates, mask)
    _, transformed_output = model.encode(atomic_numbers, transformed, mask)
    expected_coordinates = transform_coordinates(output_coordinates, rotation, translation)
    valid = mask[..., None].expand_as(expected_coordinates)
    coordinate_error = (transformed_output - expected_coordinates).abs()[valid]
    return {
        "prediction_max_abs_error": float((prediction - transformed_prediction).abs().max().cpu()),
        "coordinate_max_abs_error": float(coordinate_error.max().cpu()) if coordinate_error.numel() else 0.0,
    }
