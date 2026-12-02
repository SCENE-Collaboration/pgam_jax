import jax
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from pgam_jax import GAM, FixedCategory, RandomCategory

jax.config.update("jax_enable_x64", True)

LEVELS_A = ["a1", "a2", "a3"]
LEVELS_B = ["b1", "b2"]
CATEGORY_CLASSES = [FixedCategory, RandomCategory]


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


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
def test_category_has_no_out_of_category_option(category_cls):
    """Unknown labels must always raise, so the nemos option is not exposed."""
    basis = category_cls(LEVELS_A)
    assert basis.out_of_category is False
    assert "out_of_category" not in basis.get_params()
    with pytest.raises(TypeError, match="out_of_category"):
        category_cls(LEVELS_A, out_of_category=True)


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
def test_unknown_label_at_predict_raises(category_cls):
    a, _, y = _category_data()
    gam = GAM(category_cls(LEVELS_A)).fit((a,), y)

    with pytest.raises(ValueError, match="zz"):
        gam.predict((np.array([LEVELS_A[0], "zz"]),))


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
def test_label_not_in_categories_at_fit_raises(category_cls):
    """A label in the fit data that is not in ``categories``, for example a typo."""
    a, _, y = _category_data()

    with pytest.raises(ValueError, match=LEVELS_A[-1]):
        GAM(category_cls(LEVELS_A[:-1])).fit((a,), y)


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
def test_nan_label_at_fit_raises(category_cls):
    """
    A NaN label raises instead of becoming an all-zero row.

    The nemos message does not mention NaN. Float labels without NaN must
    work, so that the error comes from the NaN and not from the dtype.
    """
    rng = np.random.default_rng(0)
    a = rng.integers(0, 3, 300).astype(float)
    y = rng.poisson(np.exp(0.3 + 0.2 * a))
    GAM(category_cls(3)).fit((a,), y)

    a[10] = np.nan
    with pytest.raises(ValueError):
        GAM(category_cls(3)).fit((a,), y)
