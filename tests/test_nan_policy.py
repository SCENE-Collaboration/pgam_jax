import jax.numpy as jnp
import numpy as np
import pynapple as nap
import pytest

from pgam_jax._nan_policy import (
    _rows_with_nan,
    apply_nan_policy_for_transform,
    center_for_fit,
    fill_or_reject_nans,
    get_valid_rows,
    get_valid_y_rows,
    raise_on_no_valid_rows,
    validate_nan_handling,
)


def test_validate_nan_handling():
    assert validate_nan_handling("zero") == "zero"
    assert validate_nan_handling("drop") == "drop"
    with pytest.raises(ValueError, match="nan_handling.*unknown"):
        validate_nan_handling("unknown")


def test_get_valid_y_rows_handles_single_and_multi_output():
    one_dimensional = jnp.array([1.0, jnp.nan, 3.0])
    two_dimensional = jnp.array(
        [
            [1.0, 2.0],
            [jnp.nan, 4.0],
            [5.0, jnp.nan],
        ]
    )

    np.testing.assert_array_equal(
        get_valid_y_rows(one_dimensional, n_rows=3),
        [True, False, True],
    )
    np.testing.assert_array_equal(
        get_valid_y_rows(two_dimensional, n_rows=3),
        [True, False, False],
    )


@pytest.mark.parametrize(
    "y",
    [jnp.array(1.0), jnp.ones(2)],
    ids=["no-sample-axis", "wrong-row-count"],
)
def test_get_valid_y_rows_rejects_misaligned_responses(y):
    with pytest.raises(ValueError, match="same number of rows"):
        get_valid_y_rows(y, n_rows=3)


def test_rows_with_nan_rejects_scalar_input():
    with pytest.raises(ValueError, match="Expected an array with a sample axis"):
        _rows_with_nan(jnp.array(1.0))


BLOCKS = [
    jnp.array([[1.0], [3.0], [7.0], [11.0]]),
    jnp.array([[jnp.nan], [5.0], [9.0], [13.0]]),  # NaN in the second block
]
Y = jnp.array([10.0, 20.0, jnp.nan, 40.0])


@pytest.mark.parametrize(
    ("mode", "y", "expected"),
    [
        ("zero", Y, [True, True, False, True]),
        ("drop", Y, [False, True, False, True]),
        ("zero", None, [True, True, True, True]),
        ("drop", None, [False, True, True, True]),
    ],
    ids=["zero", "drop", "zero-no-y", "drop-no-y"],
)
def test_get_valid_rows(mode, y, expected):
    valid_rows = get_valid_rows(BLOCKS, y, mode)
    assert isinstance(valid_rows, np.ndarray)
    np.testing.assert_array_equal(valid_rows, expected)


def test_get_valid_rows_accepts_pynapple_blocks():
    t = np.arange(4.0)
    blocks = [nap.TsdFrame(t=t, d=np.asarray(block)) for block in BLOCKS]
    np.testing.assert_array_equal(
        get_valid_rows(blocks, Y, "drop"), [False, True, False, True]
    )


def test_raise_on_no_valid_rows():
    raise_on_no_valid_rows(np.array([False, True]), nan_handling="drop")
    with pytest.raises(ValueError, match="No rows remain.*'drop'"):
        raise_on_no_valid_rows(np.zeros(2, dtype=bool), nan_handling="drop")


def test_fill_or_reject_nans_zero_fills_nans():
    X = jnp.array([[1.0, jnp.nan], [7.0, 9.0]])

    np.testing.assert_allclose(fill_or_reject_nans(X, "zero"), [[1.0, 0.0], [7.0, 9.0]])


def test_fill_or_reject_nans_drop_keeps_values_and_rejects_nans():
    X = jnp.array([[3.0, 5.0], [11.0, 13.0]])

    np.testing.assert_array_equal(fill_or_reject_nans(X, "drop"), X)
    with pytest.raises(RuntimeError, match="should not have NaNs"):
        fill_or_reject_nans(X.at[0, 1].set(jnp.nan), "drop")


def test_center_for_fit_subtracts_column_means():
    X, feature_mean = center_for_fit(jnp.array([[3.0, 5.0], [11.0, 13.0]]))

    np.testing.assert_allclose(feature_mean, [7.0, 9.0])
    np.testing.assert_allclose(X, [[-4.0, -4.0], [4.0, 4.0]])


def test_transform_handlers_preserve_rows_and_expose_policy_eligibility():
    X_raw = jnp.array([[1.0, jnp.nan], [3.0, 5.0]])
    feature_mean = jnp.array([2.0, 4.0])

    zero = apply_nan_policy_for_transform(X_raw, feature_mean, "zero")
    drop = apply_nan_policy_for_transform(X_raw, feature_mean, "drop")

    np.testing.assert_allclose(zero, [[-1.0, -4.0], [1.0, 1.0]])
    np.testing.assert_allclose(
        drop,
        [[-1.0, np.nan], [1.0, 1.0]],
    )
    np.testing.assert_array_equal(~_rows_with_nan(zero), [True, True])
    np.testing.assert_array_equal(~_rows_with_nan(drop), [False, True])


def test_policy_helpers_validate_design_and_feature_shapes():
    with pytest.raises(ValueError, match="2-dimensional"):
        center_for_fit(jnp.ones(3))

    with pytest.raises(ValueError, match="feature_mean must have shape"):
        apply_nan_policy_for_transform(jnp.ones((3, 2)), jnp.ones(3), "zero")
