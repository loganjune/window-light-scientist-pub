# Window Light Scientist

[![quality](https://github.com/loganjune/window-light-scientist-pub/actions/workflows/ci.yml/badge.svg)](https://github.com/loganjune/window-light-scientist-pub/actions/workflows/ci.yml)

Window Light Scientist is an end-to-end molecular-ML portfolio project: deterministic QM9 ingestion, a physics-structured 3D dipole model, held-out evaluation, symmetry tests, a small prediction API and an interactive browser demo.

The active model predicts neutral atom-centered latent charges, combines them into an equivariant 3D dipole vector and reports its nonnegative magnitude. It is deliberately inspectable: the architecture encodes the transformation law instead of hoping data augmentation will discover it.

## Result at a glance

The selection run used 8,000 training, 1,000 validation and 1,000 untouched test molecules. After model selection, a separate 2,000-record slice was opened as a post-selection audit.

| Lower is better | Active vector model | Previous geometric ensemble | Element-count baseline |
| --- | ---: | ---: | ---: |
| Held-out MAE (Debye) | **0.0902** | 0.4576 | 1.0297 |
| Held-out RMSE (Debye) | **0.1816** | 0.7392 | 1.3651 |
| Held-out R² | **0.9861** | 0.7693 | 0.2134 |

The post-selection slice reached `0.1137` MAE. Maximum dipole-magnitude drift under rotation, reflection and translation was `9.49e-5` Debye, and the architecture cannot produce a negative magnitude. Full metrics, training history and spot checks are preserved in [`reports/dipole-vector-model-card.json`](reports/dipole-vector-model-card.json).

## What a reviewer should inspect

1. [`src/window_light/dipole_vector.py`](src/window_light/dipole_vector.py) — invariant atomic environments, neutral latent charges and the equivariant vector construction.
2. [`src/window_light/data.py`](src/window_light/data.py) — deterministic QM9 parsing and growth-stable train/validation/test assignment.
3. [`tests/test_dipole_vector.py`](tests/test_dipole_vector.py) — direct rotation, reflection, translation, neutrality and nonnegativity checks.
4. [`src/window_light/server.py`](src/window_light/server.py) and [`src/window_light/web/`](src/window_light/web/) — a feature carried from model code to a usable interface.

The additional geometric models are retained as explicit controls and prior candidates, not as duplicate production paths. Their role is to show that the active model earned its added structure on validation and held-out data.

## Data, weights and secrets are hidden

**No QM9 archive, processed molecular dataset, trained checkpoint, API key, credential or local `.env` file is committed to this public repository.** Large datasets and model weights are intentionally hidden from Git.

- `window-light-prepare` retrieves QM9 and deterministically rebuilds the processed arrays.
- Training recreates checkpoints locally under the ignored `artifacts/` directory.
- The compact model card is public because it contains metrics and configuration—not molecular records or weights.
- The application requires no third-party API key.

The ignore policy also blocks common key, credential and environment-file formats. Publishing source code does not turn the research demonstration into a validated chemistry tool.

## Reproduce it

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -e .

window-light-prepare --limit 10000 --target mu --selection first
window-light-prepare --limit 12000 --target mu --selection first \
  --output data/qm9-12k-audit.npz
window-light-dipole
window-light-dipole --audit-dataset data/qm9-12k-audit.npz --audit-only
python -m unittest discover -s tests -v
window-light-serve
```

Then open <http://127.0.0.1:4174>.

## Architecture in plain language

Molly measures each atom's local 3D neighborhood using rotation-invariant distances. A shared neural network produces one scalar latent charge per atom. Those charges are centered so they sum to zero. Multiplying each charge by its centered coordinate and summing creates a vector that rotates and reflects with the molecule; taking its length creates the predicted dipole magnitude.

QM9 supplies dipole magnitudes rather than direction labels. The vector direction is therefore an architectural consequence, not a directly supervised target, and the model card states that boundary explicitly.

## Repository map

```text
src/window_light/data.py                QM9 ingestion and deterministic splits
src/window_light/dipole_vector.py       Active physics-structured model and audits
src/window_light/geometric_baseline.py  Invariant ridge control
src/window_light/geometric_mlp.py       Nonlinear invariant candidates
src/window_light/ensemble.py            Validation-selected comparison ensemble
src/window_light/server.py              Prediction API and static app server
src/window_light/web/                   Interactive held-out molecule demo
reports/                                Weight-free evaluation evidence
tests/                                  Data, model, symmetry and API regressions
```

For the solid-state interatomic-potential project, see [`molly-materials-lab-pub`](https://github.com/loganjune/molly-materials-lab-pub).

## Scope and rights

This is a computational portfolio project, not a validated tool for experiments, product safety, clinical use or regulatory decisions. Copyright © 2026 Logan June. All rights reserved; see [LICENSE](LICENSE).
