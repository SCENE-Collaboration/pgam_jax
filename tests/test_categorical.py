import json
from pathlib import Path

import jax
import nemos as nmo
import numpy as np
import pandas as pd
import pytest
import statsmodels.api as sm
import statsmodels.formula.api as smf

from pgam_jax import GAM, FixedCategory, RandomCategory
from pgam_jax.penalty_utils import DROP_LAST_ROW_COL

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


RARE_LEVEL_COUNTS = {"a1": 3, "a2": 400, "a3": 400, "a4": 400}


def _data_with_counts(counts, seed=0):
    """
    Shuffled labels with the given number of rows per level, and Poisson counts.

    The level effects are the same as in ``_category_data``.
    """
    rng = np.random.default_rng(seed)
    a = rng.permutation(np.concatenate([[level] * n for level, n in counts.items()]))
    eta = 0.3 + 0.4 * (a == "a2") - 0.3 * (a == "a3")
    return a, rng.poisson(np.exp(eta)).astype(float)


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


@pytest.mark.parametrize(
    "second_levels, n_coefficients",
    [((0, 1, 2), 5), ((0, 0, 1), 4)],
    ids=["duplicate", "nested"],
)
def test_fixedcategory_redundant_terms_raise(
    second_levels: tuple[int, ...], n_coefficients: int
) -> None:
    """Duplicate and nested factors are redundant even with spikes at every level."""
    a = np.repeat([0, 1, 2], 4)
    b = np.repeat(second_levels, 4)
    y = np.ones(a.size)
    basis = FixedCategory(3) + FixedCategory(np.unique(b))

    with pytest.raises(
        ValueError, match=rf"\(rank 3 for {n_coefficients} coefficients\)"
    ):
        GAM(basis).fit((a, b), y)


def test_fixedcategory_joint_rank_uses_only_fit_rows() -> None:
    """Dropping some responses makes a full-rank design redundant."""
    a = np.tile([0, 0, 1, 1], 4)
    b = np.tile([0, 1, 0, 1], 4)
    y = np.ones(a.size)
    y[a != b] = np.nan
    basis = FixedCategory(2) + FixedCategory(2)

    with pytest.raises(ValueError, match=r"\(rank 2 for 3 coefficients\)"):
        GAM(basis).fit((a, b), y)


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


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
def test_boolean_labels_fit_and_predict(category_cls):
    """
    Boolean labels with categories [False, True] give the same model as 0/1 labels.

    nemos treats the categories [False, True] as its default [0, 1], and then
    rejects Boolean labels. pgam_jax casts Boolean labels to int to avoid this.
    """
    rng = np.random.default_rng(0)
    x = rng.random(400) < 0.4
    y = rng.poisson(np.exp(0.3 + 0.5 * x))

    gam_bool = GAM(category_cls([False, True])).fit((x,), y)
    gam_int = GAM(category_cls([0, 1])).fit((x.astype(int),), y)

    np.testing.assert_allclose(gam_bool.coef_, gam_int.coef_)
    np.testing.assert_allclose(
        gam_bool.predict((np.array([False, True]),)),
        gam_int.predict((np.array([0, 1]),)),
    )
    if category_cls is FixedCategory:
        # With no penalty, the fitted rate of each level is its mean count.
        np.testing.assert_allclose(
            gam_bool.predict((np.array([False, True]),)),
            [y[~x].mean(), y[x].mean()],
            rtol=1e-6,
        )


@pytest.mark.parametrize(
    "categories, empty_levels",
    [
        (LEVELS_A + ["a4"], ["a4"]),
        (["a0"] + LEVELS_A, ["a0"]),
        (["a0"] + LEVELS_A + ["a4"], ["a0", "a4"]),
    ],
    ids=["last", "first", "two"],
)
def test_fixedcategory_empty_level_raises(categories, empty_levels):
    """
    A FixedCategory level with no data has an all-zero column.

    The coefficients are then not unique, so the fit must raise before it runs.
    One error names all empty levels.
    """
    a, _, y = _category_data()

    with pytest.raises(ValueError, match="drop_empty_columns") as exc_info:
        GAM(FixedCategory(categories)).fit((a,), y)
    for level in empty_levels:
        assert repr(level) in str(exc_info.value)


@pytest.mark.parametrize(
    "nan_in, nan_handling",
    [("y", "drop"), ("y", "zero"), ("x", "drop")],
)
def test_fixedcategory_level_without_fit_rows_raises(nan_in, nan_handling):
    """
    Rows that the fit does not use do not count as data for a level.

    Every row of the last level has a NaN in the response, or a NaN in the
    other input with nan_handling="drop". So the fit has no data for it.
    """
    a, _, y = _category_data()
    y = y.astype(float)
    x = np.random.default_rng(1).uniform(size=a.shape[0])
    rows = a == LEVELS_A[-1]
    if nan_in == "y":
        y[rows] = np.nan
    elif nan_in == "x":
        x[rows] = np.nan
    else:
        raise NotImplementedError(nan_in)
    basis = FixedCategory(LEVELS_A) + nmo.basis.BSplineEval(6, bounds=(0, 1))

    with pytest.raises(ValueError, match=repr(LEVELS_A[-1])):
        GAM(basis, nan_handling=nan_handling).fit((a, x), y)


@pytest.mark.parametrize("drop_empty_columns", [False, True])
@pytest.mark.parametrize(
    "level", [LEVELS_A[0], LEVELS_A[-1]], ids=["non_reference", "reference"]
)
def test_fixedcategory_level_with_only_zero_counts_raises(level, drop_empty_columns):
    """
    A FixedCategory level with rows but only zero counts has no finite estimate.

    The Poisson rate of the level is estimated as 0, so its log rate goes to minus
    infinity. With no penalty, the fit gives huge coefficients and a negative EDF.
    The last level is the reference level, so this checks the reference too.
    """
    a, _, y = _category_data()
    y[a == level] = 0

    with pytest.raises(ValueError, match="only zero counts") as exc_info:
        GAM(FixedCategory(LEVELS_A), drop_empty_columns=drop_empty_columns).fit((a,), y)
    assert repr(level) in str(exc_info.value)
    for other in set(LEVELS_A) - {level}:
        assert repr(other) not in str(exc_info.value)


@pytest.mark.parametrize("nan_in", ["y", "x"])
def test_fixedcategory_rejects_level_with_only_zero_counts_on_fit_rows(nan_in):
    """
    Counts on rows that the fit does not use do not count for a level.

    All rows of the last level have zero counts, except a few rows that the fit
    drops: their response is NaN, or the other input is NaN (nan_handling="drop").
    """
    a, _, y = _category_data()
    y = y.astype(float)
    x = np.random.default_rng(1).uniform(size=a.shape[0])
    level = LEVELS_A[-1]
    level_rows = np.flatnonzero(a == level)
    y[level_rows] = 0
    if nan_in == "y":
        y[level_rows[:5]] = np.nan
    elif nan_in == "x":
        y[level_rows[:5]] = 3
        x[level_rows[:5]] = np.nan
    else:
        raise NotImplementedError(nan_in)
    basis = FixedCategory(LEVELS_A) + nmo.basis.BSplineEval(6, bounds=(0, 1))

    with pytest.raises(ValueError, match="only zero counts") as exc_info:
        GAM(basis, nan_handling="drop").fit((a, x), y)
    assert repr(level) in str(exc_info.value)


def test_zero_count_check_finds_category_after_multi_input_component():
    """
    The zero-count check uses the correct category block after a component with 2 inputs.

    The product of two B-splines is one component with 2 inputs, so the number of
    components and the number of inputs are different.
    """
    a, _, y = _category_data()
    y[a == LEVELS_A[0]] = 0
    x1, x2 = np.random.default_rng(1).uniform(size=(2, a.shape[0]))
    product = nmo.basis.BSplineEval(4, bounds=(0, 1)) * nmo.basis.BSplineEval(
        4, bounds=(0, 1)
    )
    basis = product + FixedCategory(LEVELS_A)

    with pytest.raises(ValueError, match="only zero counts") as exc_info:
        GAM(basis).fit((x1, x2, a), y)
    assert repr(LEVELS_A[0]) in str(exc_info.value)


def test_randomcategory_level_with_only_zero_counts_fits():
    """The ridge penalty keeps the coefficient of a RandomCategory level finite, so no error."""
    a, _, y = _category_data()
    y[a == LEVELS_A[0]] = 0
    gam = GAM(RandomCategory(LEVELS_A)).fit((a,), y)

    assert np.all(np.isfinite(gam.coef_))


def test_fixedcategory_prefit_concurvity_runs():
    """Concurvity before fit has no response, so the zero-count check is skipped."""
    a, _, _ = _category_data()
    basis = FixedCategory(LEVELS_A) + nmo.basis.BSplineEval(6, bounds=(0, 1))
    x = np.random.default_rng(1).uniform(size=a.shape[0])

    with pytest.warns(UserWarning, match="not fitted"):
        GAM(basis).concurvity((a, x))


def test_fixedcategory_empty_level_dropped_matches_level_means():
    """
    With drop_empty_columns=True, the empty column is dropped and the fit works.

    Then the last remaining level is the reference, so there are 2 coefficients.
    With no penalty, the fitted rate of each level is its mean count.
    """
    a, _, y = _category_data()
    gam = GAM(FixedCategory(LEVELS_A + ["a4"]), drop_empty_columns=True).fit((a,), y)

    assert gam.coef_.shape == (len(LEVELS_A) - 1,)
    level_means = [y[a == level].mean() for level in LEVELS_A]
    np.testing.assert_allclose(
        gam.predict((np.array(LEVELS_A),)), level_means, rtol=1e-6
    )


def test_randomcategory_empty_level_fits():
    """
    The ridge penalty makes the RandomCategory fit unique, so no error.

    The empty column is all zeros, so only the penalty acts on its coefficient,
    and the coefficient is zero.
    """
    a, _, y = _category_data()
    gam = GAM(RandomCategory(LEVELS_A + ["a4"])).fit((a,), y)

    assert gam.coef_.shape == (len(LEVELS_A) + 1,)
    np.testing.assert_allclose(gam.coef_[-1], 0.0, atol=1e-8)


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
@pytest.mark.parametrize(
    "categories",
    [["a1", "a2", "a3", "a4"], ["a0", "a1", "a2", "a3", "a4"]],
    ids=["rare", "empty_and_rare"],
)
def test_category_threshold_matches_drop_empty_columns_true(category_cls, categories):
    """
    Category bases ignore the drop_empty_columns threshold.

    "a1" has 3 rows, fewer than the threshold of 5, and keeps its column.
    "a0" has no rows, so its column is dropped. So the fit is the same as with
    drop_empty_columns=True.
    """
    a, y = _data_with_counts(RARE_LEVEL_COUNTS)
    gam_thr = GAM(category_cls(categories), drop_empty_columns=5).fit((a,), y)
    gam_one = GAM(category_cls(categories), drop_empty_columns=True).fit((a,), y)

    (info,) = gam_thr.component_infos_
    np.testing.assert_array_equal(info.nonempty_mask, np.isin(info.basis.categories, a))
    np.testing.assert_allclose(gam_thr.coef_, gam_one.coef_, rtol=1e-6)


def test_fixedcategory_rare_levels_predict_own_means():
    """
    Two rare levels keep their own coefficients under a threshold.

    "a1" and "a2" have fewer rows than the threshold. If their columns were
    dropped, both levels would get all-zero encodings and share one
    coefficient. Then both would predict their combined mean, 11 / 7. The
    counts are set so that the two level means differ (3 and 0.5).
    """
    a, y = _data_with_counts({"a1": 3, "a2": 4, "a3": 400, "a4": 400})
    y[a == "a1"] = [3, 3, 3]
    y[a == "a2"] = [0, 1, 0, 1]
    levels = ["a1", "a2", "a3", "a4"]
    gam = GAM(FixedCategory(levels), drop_empty_columns=5).fit((a,), y)

    level_means = [y[a == level].mean() for level in levels]
    np.testing.assert_allclose(gam.predict((np.array(levels),)), level_means, rtol=1e-6)


def test_randomcategory_rare_level_coefficients_sum_to_zero():
    """
    A rare RandomCategory level keeps its coefficient under a threshold.

    Every row has exactly one level, so the coefficients sum to 0. If the
    column of the rare level were dropped, its rows would have no level, and
    the sum would not be 0.
    """
    a, y = _data_with_counts(RARE_LEVEL_COUNTS)
    gam = GAM(RandomCategory(list(RARE_LEVEL_COUNTS)), drop_empty_columns=5).fit(
        (a,), y
    )

    assert gam.coef_.shape == (len(RARE_LEVEL_COUNTS),)
    np.testing.assert_allclose(np.sum(gam.coef_), 0.0, atol=1e-6)


@pytest.mark.parametrize("category_cls", CATEGORY_CLASSES)
def test_category_ignores_threshold_next_to_spline(category_cls):
    """
    The threshold still applies to the other components.

    Only 3 values of x are above 0.55, so the last 2 B-spline columns have
    fewer than 5 nonzero rows, and they are dropped. "a1" also has 3 rows, but
    its column stays.
    """
    a, _ = _data_with_counts(RARE_LEVEL_COUNTS)
    rng = np.random.default_rng(2)
    x = rng.uniform(0, 0.55, a.shape[0])
    x[:3] = rng.uniform(0.9, 1.0, 3)
    y = rng.poisson(np.exp(0.5 + 0.3 * np.sin(2 * np.pi * x)))
    basis = category_cls(list(RARE_LEVEL_COUNTS)) + nmo.basis.BSplineEval(
        8, bounds=(0, 1)
    )
    gam = GAM(basis, drop_empty_columns=5).fit((a, x), y)

    category_info, spline_info = gam.component_infos_
    assert category_info.nonempty_mask.all()
    np.testing.assert_array_equal(spline_info.nonempty_mask, [True] * 6 + [False] * 2)


@pytest.mark.parametrize("empty, other_empty", [("a0", "a4"), ("a4", "a0")])
def test_fixedcategory_predict_level_without_fit_data_raises(empty, other_empty):
    """
    Prediction for a FixedCategory level without fit data raises.

    The fit drops the column of an empty level, so the encoding of that level
    becomes all zeros. That is the encoding of the reference level, so without
    the check in ``raise_on_levels_without_fit_data``, predict would silently
    give the reference level's prediction. "a0" is the first level. "a4" is the
    last level, so it is the reference level before the column drops.
    The error names only the levels in the input.
    """
    a, _, y = _category_data()
    categories = ["a0"] + LEVELS_A + ["a4"]
    gam = GAM(FixedCategory(categories), drop_empty_columns=True).fit((a,), y)

    with pytest.raises(ValueError, match=repr(empty)) as exc_info:
        gam.predict((np.array([LEVELS_A[0], empty]),))
    assert repr(other_empty) not in str(exc_info.value)

    a_with_empty = a.copy()
    a_with_empty[0] = empty
    with pytest.raises(ValueError, match=repr(empty)):
        gam.score((a_with_empty,), y)
    gam.score((a,), y)


@pytest.mark.parametrize("nan_handling", ["zero", "drop"])
def test_fixedcategory_level_only_in_rows_with_nan_y(nan_handling):
    """
    Score accepts its training data if a level occurs only in rows with NaN y.

    The fit drops the column of "a2". Score does not use the rows with NaN y, so
    it does not need an estimate for "a2". Predict has no y, so it must still
    raise for these rows.
    """
    a, _, y = _category_data()
    y = np.where(a == "a2", np.nan, y)
    gam = GAM(
        FixedCategory(LEVELS_A), drop_empty_columns=True, nan_handling=nan_handling
    ).fit((a,), y)

    used = a != "a2"
    np.testing.assert_allclose(gam.score((a,), y), gam.score((a[used],), y[used]))
    with pytest.raises(ValueError, match="'a2'"):
        gam.predict((a,))


def test_fixedcategory_level_only_in_rows_with_nan_x():
    """
    A model accepts its training data if a level occurs only in rows with NaN x.

    Under "drop", these rows are not valid, and the fit drops the column of "a2".
    Predict gives NaN at these rows. Score and concurvity do not use them.
    """
    a, _, y = _category_data()
    x = np.random.default_rng(1).uniform(0, 1, a.size)
    x[a == "a2"] = np.nan
    basis = FixedCategory(LEVELS_A) + nmo.basis.BSplineEval(6, bounds=(0, 1))
    gam = GAM(basis, drop_empty_columns=True, nan_handling="drop").fit((a, x), y)

    used = a != "a2"
    xi_used = (a[used], x[used])
    prediction = np.asarray(gam.predict((a, x)))
    np.testing.assert_array_equal(np.isnan(prediction), ~used)
    np.testing.assert_allclose(prediction[used], gam.predict(xi_used))
    np.testing.assert_allclose(gam.score((a, x), y), gam.score(xi_used, y[used]))
    concurvity = gam.concurvity((a, x))
    for measure, expected in gam.concurvity(xi_used).items():
        np.testing.assert_allclose(concurvity[measure], expected)


@pytest.mark.parametrize("empty_level", ["a0", "a4"])
def test_fixedcategory_smooth_compute_level_without_fit_data_raises(empty_level):
    """An empty level must raise before its encoding becomes the reference row."""
    a, _, y = _category_data()
    categories = ["a0", *LEVELS_A, "a4"]
    gam = GAM(FixedCategory(categories), drop_empty_columns=True).fit((a,), y)

    grid = np.array([LEVELS_A[-1], empty_level])
    with pytest.raises(ValueError, match=repr(empty_level)):
        gam.smooth_compute(grid, component_index=0)


def test_fixedcategory_smooth_compute_accepts_reference_after_empty_level_drop():
    """The last fitted level remains a valid reference when a later level is empty."""
    a, _, y = _category_data()
    gam = GAM(FixedCategory([*LEVELS_A, "a4"]), drop_empty_columns=True).fit((a,), y)

    mean, lower, upper = gam.smooth_compute(np.array(LEVELS_A), component_index=0)

    log_level_means = np.log([y[a == level].mean() for level in LEVELS_A])
    np.testing.assert_allclose(
        mean, log_level_means - log_level_means.mean(), atol=1e-6
    )
    assert np.isfinite([lower, upper]).all()


def test_fixedcategory_threshold_empty_level_raises_rare_level_predicts():
    """
    With a threshold, only a level without fit data raises on predict.

    The threshold's value is ignored, only completely empty columns are dropped.
    "a0" has no rows, and "a1" has 3 rows, fewer than the threshold of 5.
    Category bases ignore the threshold, so only the column of "a0" is dropped.
    "a1" keeps its coefficient and predicts its mean.
    """
    a, y = _data_with_counts(RARE_LEVEL_COUNTS)
    levels = list(RARE_LEVEL_COUNTS)
    gam = GAM(FixedCategory(["a0"] + levels), drop_empty_columns=5).fit((a,), y)

    with pytest.raises(ValueError, match="'a0'") as exc_info:
        gam.predict((np.array(["a1", "a0"]),))
    assert "'a1'" not in str(exc_info.value)

    level_means = [y[a == level].mean() for level in levels]
    np.testing.assert_allclose(gam.predict((np.array(levels),)), level_means, rtol=1e-6)


def test_randomcategory_predict_level_without_fit_data_gives_average_level():
    """
    Prediction for a RandomCategory level without fit data gives the average level.

    The predict check for levels without fit data must skip RandomCategory, so predict
    does not raise.

    With drop_empty_columns=True, the column of an empty level is dropped, so its
    encoding is all zeros and adds no level effect. The coefficients sum to 0, so
    the prediction is the average level: exp of the mean log prediction of the
    levels with data. With drop_empty_columns=False, the column stays and its
    coefficient is 0, so the prediction is the same.
    """
    a, _, y = _category_data()
    categories = ["a0"] + LEVELS_A + ["a4"]
    gam_drop = GAM(RandomCategory(categories), drop_empty_columns=True).fit((a,), y)
    gam_keep = GAM(RandomCategory(categories)).fit((a,), y)

    pred_drop = np.asarray(gam_drop.predict((np.array(categories),)))
    pred_keep = np.asarray(gam_keep.predict((np.array(categories),)))
    np.testing.assert_allclose(pred_drop, pred_keep, rtol=1e-6)
    average_level = np.exp(np.mean(np.log(pred_drop[1:-1])))
    np.testing.assert_allclose(pred_drop[[0, -1]], average_level, rtol=1e-6)


def test_predict_check_finds_category_after_multi_input_component():
    """
    The predict check uses the correct category block after a component with 2 inputs.

    The product of two B-splines is one component with 2 inputs. If the check
    paired components with inputs, the category component would be paired with the
    wrong input and the check would be incorrect.
    """
    a, _, y = _category_data()
    x1, x2 = np.random.default_rng(1).uniform(size=(2, a.shape[0]))
    product = nmo.basis.BSplineEval(4, bounds=(0, 1)) * nmo.basis.BSplineEval(
        4, bounds=(0, 1)
    )
    basis = product + FixedCategory(["a0"] + LEVELS_A)
    gam = GAM(basis, drop_empty_columns=True).fit((x1, x2, a), y)

    gam.predict((x1[:3], x2[:3], a[:3]))
    with pytest.raises(ValueError, match="'a0'"):
        gam.predict((x1[:2], x2[:2], np.array([LEVELS_A[0], "a0"])))


def _bspline():
    return nmo.basis.BSplineEval(5, bounds=(0, 1))


PRODUCT_CASES = {
    "fixed*spline": lambda a, b, x: (FixedCategory(LEVELS_A) * _bspline(), (a, x)),
    "spline*fixed": lambda a, b, x: (_bspline() * FixedCategory(LEVELS_A), (x, a)),
    "random*spline": lambda a, b, x: (RandomCategory(LEVELS_A) * _bspline(), (a, x)),
    "spline*random": lambda a, b, x: (_bspline() * RandomCategory(LEVELS_A), (x, a)),
    "fixed*fixed": lambda a, b, x: (
        FixedCategory(LEVELS_A) * FixedCategory(LEVELS_B),
        (a, b),
    ),
    "random*random": lambda a, b, x: (
        RandomCategory(LEVELS_A) * RandomCategory(LEVELS_B),
        (a, b),
    ),
    "fixed*random": lambda a, b, x: (
        FixedCategory(LEVELS_A) * RandomCategory(LEVELS_B),
        (a, b),
    ),
}


@pytest.mark.parametrize("case", list(PRODUCT_CASES))
def test_category_in_product_raises(case):
    """
    A category inside a product basis is not supported yet, so fit raises.

    This covers a category times a smooth in both orders, and a category times a category.
    """
    a, b, y = _category_data()
    x = np.random.default_rng(1).uniform(size=a.shape[0])
    basis, inputs = PRODUCT_CASES[case](a, b, x)

    with pytest.raises(NotImplementedError, match="MultiplicativeBasis"):
        GAM(basis).fit(inputs, y)


MGCV_FIXTURE = Path(__file__).parent / "data" / "categorical_mgcv.json"
# The category class of each mgcv case, and whether the case has a smooth.
MGCV_CASES = {
    "randomcategory": (RandomCategory, False),
    "fixedcategory_smooth": (FixedCategory, True),
    "randomcategory_smooth": (RandomCategory, True),
}
MGCV_METHODS = ("laplace_reml", "pql_reml")
MGCV_TOLERANCES = {"fitted": 1e-4, "coef": 1e-5, "edf": 1e-4, "log_sp": 1e-3}
MGCV_REGENERATE = (
    "The pgam_jax spline is not the spline that the mgcv fits used. "
    "Run scripts/generate_categorical_test_data.py to update the fixture."
)


@pytest.fixture(scope="module")
def mgcv_reference():
    return json.loads(MGCV_FIXTURE.read_text())


def _assert_spline_matches_mgcv_fixture(gam, inputs, y, reference):
    """
    Check that pgam_jax builds the spline matrices that the fixture stores.

    The mgcv fits got these matrices through paraPen. If pgam_jax builds a
    different spline, the comparison with mgcv is not valid.
    """
    X, _, infos, feature_mean = gam._pre_fit_design(inputs, y)
    X_raw = X + feature_mean  # the fixture stores uncentered columns
    spline_info = infos[1]
    assert spline_info.drops_identifiability_column, MGCV_REGENERATE
    Xs = np.asarray(X_raw)[:, spline_info.identifiable_feature_slice]
    S = np.stack(
        [np.asarray(DROP_LAST_ROW_COL(s)) for s in gam._get_penalty_tree(infos)[1]]
    )
    np.testing.assert_allclose(
        Xs, reference["Xs"], rtol=1e-8, atol=1e-10, err_msg=MGCV_REGENERATE
    )
    np.testing.assert_allclose(
        S, reference["S"], rtol=1e-8, atol=1e-10, err_msg=MGCV_REGENERATE
    )


@pytest.mark.parametrize("method", MGCV_METHODS)
@pytest.mark.parametrize("case", list(MGCV_CASES))
def test_category_fit_matches_mgcv(mgcv_reference, case, method):
    """
    Category fits match mgcv.

    The cases are y ~ s(a, bs = "re") (RandomCategory alone), and a FixedCategory
    or a RandomCategory with a B-spline smooth. The mgcv models get the pgam_jax
    spline design and penalties through paraPen, so the models are the same, and
    only the coding of the category and the fitting code can differ. See
    scripts/generate_categorical_test_data.py.

    Each method has an mgcv reference that optimizes the same criterion. For
    Poisson, gam(method = "REML") optimizes the Laplace-approximate REML, as
    laplace_reml does. bam(method = "fREML") runs PQL, as pql_reml does. At each
    IRLS step, it selects the smoothing parameters by the REML of the working
    model, with the scale fixed at 1.
    """
    expected = mgcv_reference["cases"][case][method]
    tol = MGCV_TOLERANCES
    category_cls, with_smooth = MGCV_CASES[case]
    a = np.array(mgcv_reference["a"])
    x = np.array(mgcv_reference["x"])
    y = np.array(mgcv_reference["y"])
    basis = category_cls(mgcv_reference["levels"])
    inputs = (a,)
    if with_smooth:
        spline = nmo.basis.BSplineEval(
            mgcv_reference["n_basis_funcs"], bounds=tuple(mgcv_reference["bounds"])
        )
        basis = basis + spline
        inputs = (a, x)
    gam = GAM(basis, method=method)
    if with_smooth:
        _assert_spline_matches_mgcv_fixture(gam, inputs, y, mgcv_reference)

    gam.fit(inputs, y)

    np.testing.assert_allclose(
        gam.predict(inputs), expected["fitted"], rtol=tol["fitted"]
    )
    category_coef = gam.coef_[gam.component_infos_[0].identifiable_feature_slice]
    np.testing.assert_allclose(
        category_coef, expected["category_coef"], atol=tol["coef"]
    )
    np.testing.assert_allclose(gam.edf_, expected["edf"], rtol=tol["edf"])
    # regularizer_strength_ is on the log scale, one array per component.
    log_sp = np.concatenate([np.atleast_1d(r) for r in gam.regularizer_strength_])
    np.testing.assert_allclose(log_sp, expected["log_sp"], atol=tol["log_sp"])
