Window Light Scientist
======================

**Predicting molecular dipole magnitude from 3D geometry.** A shared neural network estimates a charge at each atom. The charges sum to zero, so translating the molecule leaves its dipole unchanged. Rotating the molecule rotates the predicted vector and preserves its length.

.. image:: figures/dipole.png
   :alt: Held-out mean absolute error in Debye for three models on 1,000 QM9 molecules.

Model and demo
--------------

The project includes the `charge model <src/window_light/dipole_vector.py>`__, `symmetry checks <tests/test_dipole_vector.py>`__, and `prediction API <src/window_light/server.py>`__. The demo lets you rotate and move a held-out molecule, then measures how far the predicted magnitude changed. QM9 provides magnitude labels, so the benchmark measures magnitude accuracy only.

.. image:: figures/prediction.png
   :alt: The running demo showing a held-out molecule, its reference value, and the change after a rigid transformation.

Reported results
----------------

The reference run used the first 10,000 QM9 files in sorted order, split into 8,000 training, 1,000 validation and 1,000 test records. The next 2,000 records formed a separate audit.

============== =================== =========================== ======================
Metric         Active vector model Previous geometric ensemble Element-count baseline
============== =================== =========================== ======================
MAE ↓ (Debye)  **0.0902**          0.4576                      1.0297
RMSE ↓ (Debye) **0.1816**          0.7392                      1.3651
R² ↑           **0.9861**          0.7693                      0.2134
============== =================== =========================== ======================

The post-selection slice reached ``0.1137`` MAE. Maximum dipole-magnitude drift under rotation, reflection and translation was ``9.49e-5`` Debye, and the architecture cannot produce a negative magnitude. Full metrics, training history and spot checks are preserved in `reports/dipole-vector-model-card.json <reports/dipole-vector-model-card.json>`__.

Reproduce it
------------

.. code:: bash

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

Then open http://127.0.0.1:4174.

The commands train the charge model and fit the element-count baseline on the same training split. The historical ensemble comparison comes from the archived model card. Rebuilding that ensemble requires its separate member checkpoints.

A fresh CPU run with Python 3.11, PyTorch 2.15 and four OpenMP threads reached 0.0975 D test MAE and 0.1213 D audit MAE. The screenshot shows this run. The table and chart above use the archived run.

Related projects
----------------

`LiPS-25 benchmark <https://github.com/loganjune/molly-materials-lab-pub>`__ · `Polymer evidence explorer <https://github.com/loganjune/window-light-polymer-pub>`__

AI tools assisted with code review, testing and documentation. See the `license <LICENSE>`__ for reuse terms.
