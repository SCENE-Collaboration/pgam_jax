import jax
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from pgam_jax import GAM, FixedCategory

jax.config.update("jax_enable_x64", True)

LEVELS_A = ["a1", "a2", "a3"]
LEVELS_B = ["b1", "b2"]


def _category_data(n=600, seed=0):
    """Poisson counts that depend on two categorical variables, with no interaction."""
    rng = np.random.default_rng(seed)
    a = rng.choice(LEVELS_A, n)
    b = rng.choice(LEVELS_B, n)
    eta = 0.3 + 0.4 * (a == "a2") - 0.3 * (a == "a3") + 0.5 * (b == "b2")
    return a, b, rng.poisson(np.exp(eta))


@pytest.mark.parametrize("use_scipy", [False, True])
@pytest.mark.parametrize("convergence_criterion", ["score", "coef", "coef_and_reg"])
@pytest.mark.parametrize("method", ["pql_reml", "pql_gcv"])
def test_unpenalized_model_fits_and_matches_level_means(
    method, convergence_criterion, use_scipy
):
    """
    A model with only FixedCategory terms has no regularizer strength.

    PQL must skip the regularizer strength solve and still converge. With no
    penalty, the fit is the Poisson MLE. With one indicator column per level and
    an intercept, the MLE sets the fitted rate of each level to the mean count of
    that level.
    """
    a, _, y = _category_data()
    maxiter = 50
    gam = GAM(
        FixedCategory(LEVELS_A),
        method=method,
        convergence_criterion=convergence_criterion,
        use_scipy=use_scipy,
        maxiter=maxiter,
    ).fit((a,), y)

    level_means = [y[a == level].mean() for level in LEVELS_A]
    np.testing.assert_allclose(
        gam.predict((np.array(LEVELS_A),)), level_means, rtol=1e-6
    )
    assert [r.shape for r in gam.regularizer_strength_] == [(0,)]
    # n_iter_ is the index of the last outer iteration. maxiter - 1 means that
    # the loop stopped at maxiter, not because it converged.
    assert gam.n_iter_ < maxiter - 1
    # With no penalty, the edf is the number of parameters, intercept included.
    np.testing.assert_allclose(gam.edf_, gam.coef_.shape[0] + 1, rtol=1e-6)


@pytest.mark.parametrize("method", ["pql_reml", "pql_gcv"])
def test_two_fixed_categories_match_statsmodels_glm(method):
    """
    Compare with a statsmodels Poisson GLM that uses the same coding.

    FixedCategory drops the last level, so statsmodels uses the last level as
    the reference. Then the coefficients are the same numbers. The intercepts
    differ because pgam_jax centers the features, so also compare predictions.
    """
    a, b, y = _category_data()
    df = pd.DataFrame({"a": a, "b": b, "y": y})
    ref = smf.glm(
        f"y ~ C(a, Treatment(reference='{LEVELS_A[-1]}'))"
        f" + C(b, Treatment(reference='{LEVELS_B[-1]}'))",
        df,
        family=sm.families.Poisson(),
    ).fit()
    grid = pd.DataFrame(
        [(level_a, level_b) for level_a in LEVELS_A for level_b in LEVELS_B],
        columns=["a", "b"],
    )

    gam = GAM(FixedCategory(LEVELS_A) + FixedCategory(LEVELS_B), method=method).fit(
        (a, b), y
    )

    np.testing.assert_allclose(gam.coef_, ref.params.to_numpy()[1:], rtol=1e-6)
    pred = gam.predict((grid["a"].to_numpy(), grid["b"].to_numpy()))
    np.testing.assert_allclose(pred, ref.predict(grid).to_numpy(), rtol=1e-6)
