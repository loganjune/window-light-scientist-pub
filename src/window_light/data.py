"""Download and prepare a deterministic QM9 subset without chemistry toolkits."""

from __future__ import annotations

import argparse
import io
import json
import tarfile
import urllib.request
from dataclasses import dataclass
from pathlib import Path
from typing import Iterable, Iterator

import numpy as np
import torch
from torch.utils.data import Dataset


# Figshare's direct delivery host avoids the browser-facing WAF challenge while
# resolving to the same official file record.
QM9_URL = "https://ndownloader.figshare.com/files/3195389"
QM9_ARCHIVE = "dsgdb9nsd.xyz.tar.bz2"
ELEMENTS = {"H": 1, "C": 6, "N": 7, "O": 8, "F": 9}
TARGET_NAMES = (
    "index", "A", "B", "C", "mu", "alpha", "homo", "lumo", "gap", "r2",
    "zpve", "u0", "u", "h", "g", "cv",
)


@dataclass(frozen=True)
class Molecule:
    name: str
    atomic_numbers: np.ndarray
    positions: np.ndarray
    target: float


def _decode_number(value: str) -> float:
    return float(value.replace("*^", "e"))


def parse_xyz(text: str, target: str = "mu", name: str = "molecule") -> Molecule:
    """Parse one QM9 extended XYZ record."""
    lines = text.strip().splitlines()
    if len(lines) < 3:
        raise ValueError(f"{name}: incomplete XYZ record")
    atom_count = int(lines[0].strip())
    properties = lines[1].split()
    if len(properties) < len(TARGET_NAMES) + 1:
        raise ValueError(f"{name}: expected a tag plus {len(TARGET_NAMES)} properties")
    try:
        # The raw line begins with the literal dataset tag ("gdb"), then the
        # molecule index and the named properties below.
        target_index = TARGET_NAMES.index(target) + 1
    except ValueError as exc:
        raise ValueError(f"Unknown target {target!r}; choose from {TARGET_NAMES[1:]}") from exc
    atoms = []
    coords = []
    for line in lines[2 : 2 + atom_count]:
        fields = line.split()
        if len(fields) < 4 or fields[0] not in ELEMENTS:
            raise ValueError(f"{name}: invalid atom line {line!r}")
        atoms.append(ELEMENTS[fields[0]])
        coords.append([_decode_number(value) for value in fields[1:4]])
    if len(atoms) != atom_count:
        raise ValueError(f"{name}: expected {atom_count} atoms, found {len(atoms)}")
    return Molecule(
        name=name,
        atomic_numbers=np.asarray(atoms, dtype=np.int64),
        positions=np.asarray(coords, dtype=np.float32),
        target=_decode_number(properties[target_index]),
    )


def select_member_indices(size: int, limit: int | None, sample_seed: int | None) -> np.ndarray:
    """Choose archive members reproducibly without parsing the whole archive."""
    if limit is None or limit >= size:
        return np.arange(size)
    if limit <= 0:
        raise ValueError("limit must be positive")
    if sample_seed is None:
        return np.arange(limit)
    selected = np.random.default_rng(sample_seed).choice(size, size=limit, replace=False)
    return np.sort(selected)


def iter_qm9(
    archive: Path,
    target: str,
    limit: int | None = None,
    sample_seed: int | None = None,
) -> Iterator[Molecule]:
    with tarfile.open(archive, mode="r:bz2") as bundle:
        members = sorted(
            (member for member in bundle.getmembers() if member.isfile() and member.name.endswith(".xyz")),
            key=lambda member: member.name,
        )
        indices = select_member_indices(len(members), limit, sample_seed)
        for index in indices:
            member = members[int(index)]
            stream = bundle.extractfile(member)
            if stream is None:
                continue
            yield parse_xyz(io.TextIOWrapper(stream, encoding="utf-8").read(), target, member.name)


def deterministic_split(size: int, seed: int = 7) -> np.ndarray:
    """Return 0/1/2 labels for an 80/10/10 train/validation/test split."""
    if size < 3:
        raise ValueError("At least three molecules are required")
    order = np.random.default_rng(seed).permutation(size)
    split = np.zeros(size, dtype=np.int8)
    validation_start = max(1, int(size * 0.8))
    test_start = max(validation_start + 1, int(size * 0.9))
    split[order[validation_start:test_start]] = 1
    split[order[test_start:]] = 2
    return split


def growth_stable_split(size: int, seed: int = 7, block_size: int = 2000) -> np.ndarray:
    """Split fixed-size blocks so earlier records keep their role as data grows."""
    if size < 3:
        raise ValueError("At least three molecules are required")
    split = np.zeros(size, dtype=np.int8)
    for block_index, start in enumerate(range(0, size, block_size)):
        stop = min(start + block_size, size)
        block_length = stop - start
        if block_length >= 3:
            split[start:stop] = deterministic_split(block_length, seed + block_index)
    return split


def save_dataset(
    molecules: Iterable[Molecule],
    output: Path,
    target: str,
    seed: int,
    selection: str = "provided_order",
) -> dict:
    records = list(molecules)
    if not records:
        raise ValueError("No molecules were parsed")
    max_atoms = max(len(record.atomic_numbers) for record in records)
    size = len(records)
    atomic_numbers = np.zeros((size, max_atoms), dtype=np.int64)
    positions = np.zeros((size, max_atoms, 3), dtype=np.float32)
    mask = np.zeros((size, max_atoms), dtype=np.bool_)
    targets = np.zeros(size, dtype=np.float32)
    names = np.empty(size, dtype=f"U{max(len(record.name) for record in records)}")
    for index, record in enumerate(records):
        atom_count = len(record.atomic_numbers)
        atomic_numbers[index, :atom_count] = record.atomic_numbers
        positions[index, :atom_count] = record.positions
        mask[index, :atom_count] = True
        targets[index] = record.target
        names[index] = record.name
    split = growth_stable_split(size, seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        output,
        atomic_numbers=atomic_numbers,
        positions=positions,
        mask=mask,
        targets=targets,
        names=names,
        split=split,
        target_name=np.asarray(target),
        source_url=np.asarray(QM9_URL),
        selection=np.asarray(selection),
        split_strategy=np.asarray("growth_stable_blocks_2000"),
        split_seed=np.asarray(seed),
    )
    metadata = {
        "source": "QM9",
        "source_url": QM9_URL,
        "target": target,
        "molecules": size,
        "max_atoms": max_atoms,
        "selection": selection,
        "split_strategy": "growth_stable_blocks_2000",
        "split_seed": seed,
        "splits": {"train": int((split == 0).sum()), "validation": int((split == 1).sum()), "test": int((split == 2).sum())},
    }
    output.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n", encoding="utf-8")
    return metadata


def download(url: str, destination: Path) -> None:
    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    request = urllib.request.Request(url, headers={"User-Agent": "window-light-scientist/0.1"})
    with urllib.request.urlopen(request, timeout=120) as response, temporary.open("wb") as handle:
        while chunk := response.read(1024 * 1024):
            handle.write(chunk)
    with temporary.open("rb") as handle:
        signature = handle.read(3)
    if temporary.stat().st_size < 1_000_000 or signature != b"BZh":
        size = temporary.stat().st_size
        temporary.unlink()
        raise RuntimeError(f"Download was not a valid QM9 bzip2 archive ({size} bytes)")
    temporary.replace(destination)


def valid_archive(path: Path) -> bool:
    if not path.is_file() or path.stat().st_size < 1_000_000:
        return False
    with path.open("rb") as handle:
        return handle.read(3) == b"BZh"


class MoleculeDataset(Dataset):
    def __init__(self, path: str | Path, split: int | None = None):
        data = np.load(Path(path), allow_pickle=False)
        indices = np.arange(len(data["targets"]))
        if split is not None:
            indices = indices[data["split"] == split]
        self.atomic_numbers = torch.from_numpy(data["atomic_numbers"][indices]).long()
        self.positions = torch.from_numpy(data["positions"][indices]).float()
        self.mask = torch.from_numpy(data["mask"][indices]).bool()
        self.targets = torch.from_numpy(data["targets"][indices]).float()
        self.names = data["names"][indices].tolist()
        self.target_name = str(data["target_name"])

    def __len__(self) -> int:
        return len(self.targets)

    def __getitem__(self, index: int) -> dict:
        return {
            "atomic_numbers": self.atomic_numbers[index],
            "positions": self.positions[index],
            "mask": self.mask[index],
            "target": self.targets[index],
            "name": self.names[index],
        }


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="Download and prepare a deterministic QM9 subset.")
    parser.add_argument("--archive", type=Path, default=Path("data") / QM9_ARCHIVE)
    parser.add_argument("--output", type=Path, default=Path("data/qm9-small.npz"))
    parser.add_argument("--url", default=QM9_URL)
    parser.add_argument("--target", choices=TARGET_NAMES[1:], default="mu")
    parser.add_argument("--limit", type=int, default=5000)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--selection", choices=("random", "first"), default="first")
    parser.add_argument("--sample-seed", type=int, default=13)
    parser.add_argument("--no-download", action="store_true")
    return parser


def main() -> None:
    args = build_parser().parse_args()
    if not valid_archive(args.archive):
        if args.no_download:
            raise SystemExit(f"Valid archive not found: {args.archive}")
        print(f"Downloading QM9 from {args.url} ...")
        download(args.url, args.archive)
    sample_seed = args.sample_seed if args.selection == "random" else None
    selection = (
        f"random_without_replacement_seed_{sample_seed}"
        if sample_seed is not None
        else "first_by_sorted_filename"
    )
    metadata = save_dataset(
        iter_qm9(args.archive, args.target, args.limit, sample_seed),
        args.output,
        args.target,
        args.seed,
        selection,
    )
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
