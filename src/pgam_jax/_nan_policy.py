"""Pure array helpers for GAM design-matrix NaN policies."""

from __future__ import annotations

from typing import Literal, Sequence, assert_never, cast, get_args

import jax
import jax.numpy as jnp
import numpy as np

NanHandling = Literal["zero", "drop"]
VALID_NAN_HANDLING: tuple[NanHandling, ...] = get_args(NanHandling)


def validate_nan_handling(value: str) -> NanHandling:
    """Validate and narrow a user-provided NaN-handling mode."""
    if value not in VALID_NAN_HANDLING:
        raise ValueError(
            f"nan_handling must be one of {VALID_NAN_HANDLING}, got {value!r}."
        )
    return cast(NanHandling, value)


def _as_design_matrix(X_raw) -> jax.Array:
    X_raw = jnp.asarray(X_raw)
    if X_raw.ndim != 2:
        raise ValueError(
            f"Design matrix must be 2-dimensional, got shape {X_raw.shape}."
        )
    return X_raw


def _rows_with_nan(values) -> np.ndarray:
    """Return one boolean per sample indicating a NaN in that sample."""
    values = np.asarray(values)
    if values.ndim == 0:
        raise ValueError("Expected an array with a sample axis.")
    if values.ndim == 1:
        return np.isnan(values)

    return np.any(np.isnan(values), axis=tuple(range(1, values.ndim)))


def get_valid_y_rows(y, *, n_rows: int) -> np.ndarray:
    """Return response rows without NaNs after validating sample alignment."""
    y = jnp.asarray(y)
    if y.ndim == 0 or y.shape[0] != n_rows:
        raise ValueError(
            "Response and design matrix must contain the same number of rows; "
            f"got response shape {y.shape} and {n_rows} design rows."
        )
    return ~_rows_with_nan(y)


def get_valid_rows(
    blocks: Sequence[np.ndarray], y, nan_handling: NanHandling
) -> np.ndarray:
    """
    Return the rows that are valid under the chosen NaN policy, as a NumPy boolean mask.

    Under "drop", a row is valid if its design row has no NaN and its
    response is not NaN.
    Under "zero", a row is valid if its response is not NaN. NaNs in the
    design do not make a row invalid, because they are filled with zeros.

    Callers that need at least one valid row call ``raise_on_no_valid_rows``
    on this function's output.

    Parameters
    ----------
    blocks :
        Full-width feature blocks, one per component, with the same rows.
    y :
        Response, or None to use only the design.
    nan_handling :
        The NaN policy of the model.
    """
    nan_handling = validate_nan_handling(nan_handling)

    # assume every row is valid
    n_rows = blocks[0].shape[0]
    valid_rows = np.ones(n_rows, dtype=bool)

    # first, flip invalid design rows
    if nan_handling == "zero":
        pass  # zero-filling makes every design row usable
    elif nan_handling == "drop":
        for block in blocks:
            valid_rows &= ~_rows_with_nan(block)
    else:
        assert_never(nan_handling)

    # if given, also flip invalid y rows
    if y is not None:
        valid_rows &= get_valid_y_rows(y, n_rows=n_rows)

    return valid_rows


def _zero_fill(X: jax.Array) -> jax.Array:
    """Replace NaNs with zeros in X."""
    return jnp.where(jnp.isnan(X), jnp.zeros_like(X), X)


def raise_on_no_valid_rows(
    valid_rows: np.ndarray,
    *,
    nan_handling: NanHandling,
) -> None:
    """Raise if no row is valid."""
    if not np.any(valid_rows):
        raise ValueError(
            f"No rows remain after applying nan_handling={nan_handling!r} "
            "and any response-row filtering."
        )


def _center(X: jax.Array) -> tuple[jax.Array, jax.Array]:
    feature_mean = X.mean(axis=0)
    return X - feature_mean, feature_mean


def fill_or_reject_nans(X: jax.Array, nan_handling: NanHandling) -> jax.Array:
    """
    Return the design on the valid rows without NaNs.

    Under "zero", each NaN becomes 0. Under "drop", ``get_valid_rows`` already
    removed every row with a NaN, so a NaN here is a bug, and this raises.
    """
    if nan_handling == "zero":
        return _zero_fill(X)
    elif nan_handling == "drop":
        if jnp.any(jnp.isnan(X)):
            raise RuntimeError(
                "X at this point should not have NaNs. They should have already been dropped."
            )
        return X
    else:
        assert_never(nan_handling)


def center_for_fit(X) -> tuple[jax.Array, jax.Array]:
    """Center an already row and column-filtered design matrix."""
    X = _as_design_matrix(X)
    X, feature_mean = _center(X)
    return X, feature_mean


def _transform_zero(
    X_raw: jax.Array,
    feature_mean: jax.Array,
) -> jax.Array:
    """Zero-fill and retain every transformed design row."""
    return _zero_fill(X_raw) - feature_mean


def _transform_drop(
    X_raw: jax.Array,
    feature_mean: jax.Array,
) -> jax.Array:
    """Preserve design NaNs while applying the fitted feature mean."""
    return X_raw - feature_mean


def apply_nan_policy_for_transform(
    X_raw,
    feature_mean,
    nan_handling: NanHandling,
) -> jax.Array:
    """Apply a design policy without changing the number of rows."""
    X_raw = _as_design_matrix(X_raw)
    feature_mean = jnp.asarray(feature_mean)
    nan_handling = validate_nan_handling(nan_handling)

    expected_mean_shape = (X_raw.shape[1],)
    if feature_mean.shape != expected_mean_shape:
        raise ValueError(
            f"feature_mean must have shape {expected_mean_shape}, "
            f"got {feature_mean.shape}."
        )

    if nan_handling == "zero":
        return _transform_zero(X_raw, feature_mean)
    if nan_handling == "drop":
        return _transform_drop(X_raw, feature_mean)
    assert_never(nan_handling)
