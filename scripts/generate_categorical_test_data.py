"""
Generate the mgcv golden fixture for `test_category_fit_matches_mgcv`.

Run once (from the repo root) to produce tests/data/categorical_mgcv.json:
    python scripts/generate_categorical_test_data.py

Requires R on the PATH (`Rscript`) with the mgcv and jsonlite packages.
The script:

1. generates Poisson data with one categorical and one continuous covariate,
2. builds the pgam_jax B-spline design and penalty matrices for the continuous
   covariate,
3. calls scripts/generate_categorical_test_data.R, which fits three mgcv models.
   Each model is fit with gam(method = "REML") for laplace_reml and with
   bam(method = "fREML") for pql_reml,
4. writes the data, the basis parameters, the spline matrices and the mgcv
   results to the fixture.

The R models get the pgam_jax spline design and penalties through `paraPen`. The
category uses mgcv's own coding: treatment contrasts with the last level as the
reference (FixedCategory), or `s(a, bs = "re")` (RandomCategory). So the models
are the same as in pgam_jax, and the comparison checks the category coding and
the fitting code, not the basis construction.

The test builds the spline again from the basis parameters and compares it with
the stored matrices. If the pgam_jax spline construction changes, that check
fails. Then run this script again.
"""

import json
import subprocess
import tempfile
import warnings
from pathlib import Path

import jax
import nemos as nmo
import numpy as np

from pgam_jax import GAM, FixedCategory
from pgam_jax.penalty_utils import DROP_LAST_ROW_COL

jax.config.update("jax_enable_x64", True)

SEED = 0
# Unequal counts. "a1" has few rows, so the RandomCategory shrinkage is visible.
LEVEL_COUNTS = {"a1": 15, "a2": 60, "a3": 125, "a4": 200, "a5": 200}
LEVEL_EFFECTS = {"a1": 0.5, "a2": -0.4, "a3": 0.2, "a4": 0.0, "a5": -0.2}
N_BASIS_FUNCS = 8
BOUNDS = (0.0, 1.0)

REPO_ROOT = Path(__file__).resolve().parents[1]
R_SCRIPT = REPO_ROOT / "scripts" / "generate_categorical_test_data.R"
OUT_PATH = REPO_ROOT / "tests" / "data" / "categorical_mgcv.json"


def make_data():
    """Shuffled labels with fixed counts per level, a covariate, and Poisson counts."""
    rng = np.random.default_rng(SEED)
    a = rng.permutation(np.concatenate([[k] * n for k, n in LEVEL_COUNTS.items()]))
    x = rng.uniform(*BOUNDS, a.shape[0])
    eta = 0.3 + np.array([LEVEL_EFFECTS[k] for k in a]) + 0.5 * np.sin(2 * np.pi * x)
    y = rng.poisson(np.exp(eta)).astype(float)
    return a, x, y


def spline_design_and_penalties(a, x, y):
    """
    Return the pgam_jax spline columns and penalties, after the identifiability drop.

    The columns are uncentered. mgcv adds its own intercept, so centering does not
    change the model.
    """
    levels = list(LEVEL_COUNTS)
    spline = nmo.basis.BSplineEval(N_BASIS_FUNCS, bounds=BOUNDS)
    gam = GAM(FixedCategory(levels) + spline)
    X, _, infos, feature_mean = gam._pre_fit_design((a, x), y)
    X_raw = X + feature_mean
    spline_info = infos[1]
    if not spline_info.drops_identifiability_column:
        raise RuntimeError("Expected the spline to drop a column for identifiability.")
    Xs = np.asarray(X_raw)[:, spline_info.identifiable_feature_slice]
    S = np.stack(
        [np.asarray(DROP_LAST_ROW_COL(s)) for s in gam._get_penalty_tree(infos)[1]]
    )
    return Xs, S


def main():
    a, x, y = make_data()
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        Xs, S = spline_design_and_penalties(a, x, y)
    levels = list(LEVEL_COUNTS)
    r_input = {
        "levels": levels,
        "a": a.tolist(),
        "y": y.tolist(),
        "Xs": Xs.tolist(),
        "S": S.tolist(),
    }
    with tempfile.TemporaryDirectory() as tmp:
        in_path = Path(tmp) / "categorical_input.json"
        r_out_path = Path(tmp) / "categorical_mgcv_results.json"
        in_path.write_text(json.dumps(r_input))
        subprocess.run(
            ["Rscript", str(R_SCRIPT), str(in_path), str(r_out_path)], check=True
        )
        mgcv = json.loads(r_out_path.read_text())
    fixture = {
        "mgcv_version": mgcv["mgcv_version"],
        "r_version": mgcv["r_version"],
        "levels": levels,
        "n_basis_funcs": N_BASIS_FUNCS,
        "bounds": list(BOUNDS),
        "a": a.tolist(),
        "x": x.tolist(),
        "y": y.tolist(),
        "Xs": Xs.tolist(),
        "S": S.tolist(),
        "cases": mgcv["cases"],
    }
    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    # json writes the shortest text that round-trips each double.
    OUT_PATH.write_text(json.dumps(fixture, separators=(",", ":")) + "\n")
    print(f"wrote {OUT_PATH.relative_to(REPO_ROOT)}")


if __name__ == "__main__":
    main()
