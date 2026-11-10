"""
The penalty tree and the PenaltyHandler must describe the same penalty.

The REML gradient and S_all use the penalty tree. sqrt and log_det_and_grad
use the handler. If the two disagree, the fit is wrong with no error.
"""

import jax
import jax.numpy as jnp
import nemos as nmo
import numpy as np
import pytest

from pgam_jax import GAM
from pgam_jax._nemos_compat import FixedCategory, RandomCategory
from pgam_jax.penalty_utils import (
    compute_penalty_blocks,
    identifiability_square_fns_per_component,
)

jax.config.update("jax_enable_x64", True)

N_SAMPLES = 600
N_CATEGORIES = 4


def _bspline(n_basis_funcs):
    return nmo.basis.BSplineEval(n_basis_funcs, bounds=(0.0, 1.0))


def _inputs(n_inputs, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.uniform(0.02, 0.98, (n_inputs, N_SAMPLES))
    return tuple(x)


def _category_input(seed=1):
    rng = np.random.default_rng(seed)
    return rng.integers(0, N_CATEGORIES, N_SAMPLES)


def _island_inputs(seed=2):
    """Positions in a disc, so a tensor basis gets empty columns."""
    rng = np.random.default_rng(seed)
    r = 0.22 * np.sqrt(rng.uniform(0, 1, N_SAMPLES))
    theta = rng.uniform(0, 2 * np.pi, N_SAMPLES)
    return (0.3 + r * np.cos(theta), 0.35 + r * np.sin(theta))


CASES = {
    "one_spline": (lambda: _bspline(8), lambda: _inputs(1), False),
    "two_splines": (lambda: _bspline(8) + _bspline(6), lambda: _inputs(2), False),
    "tensor": (lambda: _bspline(6) * _bspline(5), lambda: _inputs(2), False),
    "masked_tensor": (lambda: _bspline(8) * _bspline(8), _island_inputs, True),
    "fixed_category": (
        lambda: _bspline(8) + FixedCategory(N_CATEGORIES),
        lambda: (*_inputs(1), _category_input()),
        False,
    ),
    "random_category": (
        lambda: _bspline(8) + RandomCategory(N_CATEGORIES),
        lambda: (*_inputs(1), _category_input()),
        False,
    ),
}


def _prepared(basis, xi, drop_empty_columns):
    """Run the layout detection only, without a full fit."""
    gam = GAM(basis, drop_empty_columns=drop_empty_columns)
    counts = jnp.ones(N_SAMPLES)
    _, _, infos, _ = gam._fit_design_matrix(xi, counts)
    return gam, infos


def _test_rhos(penalty_tree, seed=3):
    """Different values per leaf, so a swapped or missing lambda shows up."""
    rng = np.random.default_rng(seed)
    return [jnp.asarray(rng.uniform(-2.0, 2.0, pen.shape[0])) for pen in penalty_tree]


@pytest.mark.parametrize("case", CASES)
def test_sqrt_squared_matches_weighted_penalty_tree(case):
    make_basis, make_inputs, drop_empty_columns = CASES[case]
    gam, infos = _prepared(make_basis(), make_inputs(), drop_empty_columns)

    penalty_tree = gam._get_penalty_tree(infos)
    compute_sqrt, _ = gam._build_penalty_handler(penalty_tree, infos).build()
    rhos = _test_rhos(penalty_tree)

    # Handler side: B.T @ B for the whole model.
    sqrt_penalty = compute_sqrt(rhos)
    from_handler = sqrt_penalty.T @ sqrt_penalty

    # Tree side: sum of lambda_j * S_j, after the identifiability drop.
    # compute_penalty_blocks always reserves row and column 0 for the intercept.
    blocks = compute_penalty_blocks(
        penalty_tree,
        apply_identifiability=identifiability_square_fns_per_component(infos),
        shift_by=1,
    )
    all_S = jnp.concatenate(blocks, axis=0)  # (M, P, P), one matrix per lambda
    all_lams = jnp.exp(jnp.concatenate(rhos))  # (M,)
    from_tree = sum(lam * S for lam, S in zip(all_lams, all_S, strict=True))[1:, 1:]

    np.testing.assert_allclose(from_handler, from_tree, rtol=1e-6, atol=1e-8)
