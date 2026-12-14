from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING, Sequence

import nemos as nmo
import numpy as np

from ._nemos_compat import get_n_inputs
from ._typing import InputArray
from .basis import FixedCategory, RandomCategory

if TYPE_CHECKING:
    from pynapple import TsdFrame


def resolve_min_obs(drop_empty_columns: bool | int) -> int | None:
    """
    Turn the user-facing flag into a ``min_obs`` threshold for column dropping.

    ``False`` disables dropping and returns None.
    ``True`` means a threshold of 1.
    An integer sets the threshold directly.
    """
    if isinstance(drop_empty_columns, (bool, np.bool_)):
        return 1 if drop_empty_columns else None
    if isinstance(drop_empty_columns, (int, np.integer)):
        min_obs = int(drop_empty_columns)
        if min_obs < 1:
            raise ValueError(
                f"drop_empty_columns must be at least 1 when given as an "
                f"integer, got {min_obs}."
            )
        return min_obs
    raise TypeError(
        f"drop_empty_columns must be a bool or int, got "
        f"{type(drop_empty_columns).__name__}."
    )


# TODO: Consider having a class for the full design / basis that wraps a tuple of these
@dataclass(frozen=True, eq=False)
class BasisComponentInfo:
    """
    Layout record of one smooth component of a GAM.

    ``GAM.basis`` is a sum of components, one per smooth term. Each component turns its
    inputs into a block of ``basis.n_basis_funcs`` feature columns.
    But the fit does not use all columns. It can drop columns with fewer than ``min_obs``
    nonzero entries in the fit rows (called (near-)empty below) and a column to remove
    collinearity with the intercept.
    Which columns remain depends on the training data, so the width and position of each
    block in the design matrix cannot be read from the basis alone. Dropping a column
    from the design matrix also removes a coefficient and a row and column from the
    component's penalty matrices. This record keeps those in sync.

    During a fit, ``GAM._pre_fit_design`` builds one record per component with
    ``_get_basis_component_infos``. The tuple of records is then passed along the fit
    and is used to build the design matrix and penalties.

    When ``GAM.fit`` succeeds, the tuple is stored as ``GAM.component_infos_``.
    Per-component methods reuse it for indexing. Prediction reuses it to drop the same
    columns from the new inputs that the fit dropped from the training data so the
    columns of the design matrix line up with the fitted coefficients.

    Records are immutable. A new fit builds new ones.

    Attributes
    ----------
    index :
        Index within the full basis / which block of the design matrix.
    basis :
        Basis transforming the inputs of this component.
    input_slice :
        Which elements of the input tuple this component's basis transforms.
    identifiable_feature_slice :
        For indexing into the design matrix and coefficients (without the intercept).
        Applies after (near-)empty columns and the identifiability column are dropped.
    nonempty_mask :
        Boolean mask over the full-width columns of this component (all
        ``basis.n_basis_funcs`` columns, before any column drop).
        True marks columns to keep when dropping (near-)empty columns.
        Used by:
        - ``reduce_features`` to drop columns when computing features from inputs
          to build design matrices.
        - ``GAM._get_penalty_tree`` to drop corresponding columns and rows from
          the penalty matrix.
        - ``GAM._build_penalty_handler``, through ``is_masked``, to decide if
          tensor-product components can take the fast penalty path.
    drops_identifiability_column :
        Whether a column will be dropped for identifiability in ``reduce_features``.
        - Evaluation bases: True, unless a near-empty column that was not all zero was
          dropped. Then the remaining columns are no longer collinear with the intercept
          and the drop is not needed.
        - Convolutional bases: equal to ``GAM.drop_conv_basis_col``, which is False by
          default. See the ``GAM`` class docstring for context.
        - Categorical bases:
          - ``FixedCategory``: always True. It drops only empty columns, so the kept
            columns are still collinear with the intercept. The last kept column is
            dropped for identifiability, and its level is the reference level.
          - ``RandomCategory``: always False. The ridge penalty already makes the
            coefficients unique.


    See Also
    --------
    _get_basis_component_infos
    _compute_full_width_feature_blocks
    reduce_component_blocks
    GAM._pre_fit_design
    GAM._get_penalty_tree
    GAM._build_penalty_handler
    """

    index: int
    basis: object
    input_slice: slice
    identifiable_feature_slice: slice
    nonempty_mask: np.ndarray
    drops_identifiability_column: bool

    @classmethod
    def from_block(
        cls,
        basis,
        *,
        index: int,
        input_start: int,
        feature_start: int,
        drop_conv_basis_col: bool,
        block: np.ndarray | None = None,
        min_obs: int | None = None,
    ) -> BasisComponentInfo:
        """
        Build a component layout record from an uncentered training feature block.

        Parameters
        ----------
        basis :
            Basis transforming the inputs of this component.
        index :
            Index within the full basis / which block of the design matrix.
        input_start :
            First index in the tuple of inputs to the full basis pointing
            to the first input that this component transforms.
        feature_start :
            Start of the slice indexing into the resulting design matrix
            and coefficients (without intercept).
            After column drops for identifiability and empty-column drops.
        drop_conv_basis_col :
            Whether to drop columns for convolutional bases for identifiability.
            GAM-level setting set on GAM construction.
            Passed down to ``_should_drop_basis_col``.
        block :
            Design matrix block of the component.
            Used for checking for columns with fewer than ``min_obs`` nonzero elements.
            Uncentered, before column drops.
            Its rows are pre-selected by the caller. E.g. ``_pre_fit_design`` selects
            rows for fitting by checking the NaN-policy.
            NaNs count as zero, matching the zero-fill NaN policy.
        min_obs :
            Minimum number of non-zero elements required for keeping a column from ``block``.
            If None, ``block`` is not required and all columns are kept.
            If >1 and removes columns that are not exactly zero, the identifiability column
            drop for evaluation bases is not needed anymore and is disabled.
            If only all-zero columns are removed, the identifiability column rule is unchanged.
            Category bases use 1 for any value that is not None, so they drop only levels
            without fit data.

        Returns
        -------
        BasisComponentInfo for layout bookkeeping for a smooth component.
        """
        removed_nonempty = False
        if min_obs is None:
            mask = np.ones(basis.n_basis_funcs, dtype=bool)
        else:
            if block is None:
                raise ValueError("Column detection requires a training feature block.")
            block = np.asarray(block)
            if block.ndim != 2 or block.shape[1] != basis.n_basis_funcs:
                raise ValueError(
                    f"Feature block for component {index} must be two-dimensional "
                    f"with {basis.n_basis_funcs} columns, got {block.shape}."
                )
            # Categories drop only empty levels. If a rare level's column was dropped, the level would
            # merge into the reference (FixedCategory) or it would become a hidden reference level
            # for the penalty (RandomCategory).
            if isinstance(basis, (FixedCategory, RandomCategory)):
                min_obs = 1

            counts = np.sum(np.abs(block) > 0, axis=0)
            mask = counts >= min_obs
            removed_nonempty = bool(np.any((counts > 0) & ~mask))

        drops_column = _should_drop_basis_col(
            basis,
            drop_conv_basis_col=drop_conv_basis_col,
            removed_nonempty=removed_nonempty,
        )
        needed = 1 + int(drops_column)
        n_kept = int(mask.sum())
        if n_kept < needed:
            message = (
                f"Basis component {index} drops all columns at min_obs={min_obs}."
                if n_kept == 0
                else f"Basis component {index} keeps 1 column at min_obs={min_obs}."
            )
            if drops_column and n_kept == 1:
                message += (
                    " Identifiability would remove that column,"
                    " leaving that component empty."
                )
            if isinstance(basis, (FixedCategory, RandomCategory)):
                message += (
                    " Category bases drop only levels without fit data, so min_obs is 1."
                    " Remove the component, or add fit data for more levels."
                )
            else:
                message += (
                    " Lower min_obs, use a smaller basis for that covariate,"
                    " or remove the component."
                )
            raise ValueError(message)

        mask.setflags(write=False)
        return cls(
            index=index,
            basis=basis,
            input_slice=slice(input_start, input_start + get_n_inputs(basis)),
            identifiable_feature_slice=slice(
                feature_start, feature_start + n_kept - int(drops_column)
            ),
            nonempty_mask=mask,
            drops_identifiability_column=drops_column,
        )

    @property
    def n_nonempty(self) -> int:
        """
        Number of columns left after the (near-)empty column drop.

        Still counts the identifiability column, if one will be dropped.
        """
        return int(self.nonempty_mask.sum())

    @property
    def n_identifiable_features(self) -> int:
        """
        Number of columns of this component in the fitted design matrix.

        Counted after the (near-)empty column drop and the identifiability column drop.
        Equal to the number of fitted coefficients of the component.
        """
        s = self.identifiable_feature_slice
        return s.stop - s.start

    @property
    def n_empty(self) -> int:
        """
        Number of columns removed as (near-)empty from the full-width feature matrix.

        Does not count the identifiability column.
        """
        return self.nonempty_mask.size - self.n_nonempty

    @property
    def n_inputs(self) -> int:
        """Number of input arrays consumed by this component."""
        return self.input_slice.stop - self.input_slice.start

    @property
    def is_masked(self) -> bool:
        """Whether any columns were removed as (near-)empty from the full-width features."""
        return not bool(self.nonempty_mask.all())

    @property
    def identifiability_column(self) -> int | None:
        """Full-width index of the last survivor, or None without a constraint."""
        if not self.drops_identifiability_column:
            return None
        return int(np.flatnonzero(self.nonempty_mask)[-1])

    def reduce_features(self, block: np.ndarray) -> np.ndarray:
        """
        Drop (near-)empty columns, then the identifiability column from a full-width feature block.

        Near-empty columns are given by ``nonempty_mask``, then the last remaining
        column is dropped for identifiability.

        Used by ``compute_reduced_features`` and ``reduce_component_blocks``.
        """
        if self.is_masked:
            block = block[:, self.nonempty_mask]
        if self.drops_identifiability_column:
            block = block[:, :-1]
        return block

    def compute_reduced_features(self, *inputs: InputArray) -> np.ndarray:
        """Transform the component's inputs into features, then apply column-dropping."""
        return self.reduce_features(self.basis._compute_features(*inputs))


def _should_drop_basis_col(
    basis,
    *,
    drop_conv_basis_col: bool,
    removed_nonempty: bool,
) -> bool:
    """
    Return whether this basis component should drop its last column.

    Without masking or masking only all-zero columns, evaluation bases drop
    and convolutional bases drop if ``drop_conv_basis_col`` is True.
    When threshold masking removes nonempty columns, there is no need to drop
    for evaluation bases either, so it gets disabled.

    Convolution doesn't create linearly dependent columns, so in theory there is no need to drop,
    but the option is added for matching the original implementation if required.
    """
    if isinstance(basis, RandomCategory):
        # don't drop for ridge penalty, the lambda*I already ensures identifiability
        return False
    if isinstance(basis, nmo.basis._basis_mixin.ConvBasisMixin):
        return drop_conv_basis_col
    return not removed_nonempty


def _compute_full_width_feature_blocks(
    infos: tuple[BasisComponentInfo, ...], *inputs: InputArray
) -> list[np.ndarray | TsdFrame]:
    """
    Evaluate full-width blocks of the design matrix.

    Each block corresponds to a smooth and the list of blocks returned
    can be used to build the full design matrix.
    Full-width means without any column drop, computing features from inputs
    with bases.

    Parameters
    ----------
    infos :
        Tuple of BasisComponentInfo, one for each smooth term.
        Used for routing the inputs to the corresponding basis component.
    inputs :
        All inputs of the model. Inputs can be pynapple time series. They reach
        the bases unchanged, so a convolution basis convolves each epoch of the
        time support separately.

    Returns
    -------
    A list of arrays, one for each smooth. With pynapple inputs, the blocks are
    ``TsdFrame`` objects.
    """
    n_expected = sum(info.n_inputs for info in infos)
    if len(inputs) != n_expected:
        raise ValueError(
            f"This basis expects {n_expected} input array(s), got {len(inputs)}."
        )
    return [info.basis._compute_features(*inputs[info.input_slice]) for info in infos]


def _get_basis_component_infos(
    basis,
    *,
    drop_conv_basis_col: bool,
    blocks: Sequence[np.ndarray] | None = None,
    min_obs: int | None = None,
) -> tuple[BasisComponentInfo, ...]:
    """
    Build bookkeeping for smooth components of a GAM from a basis.

    With ``min_obs`` and ``blocks`` set, detect empty columns directly from full-width
    training blocks whose rows have already been selected for fitting.
    Otherwise, build an unmasked layout.

    Parameters
    ----------
    basis :
        Full basis.
    drop_conv_basis_col :
        Whether to drop columns for convolutional bases.
        See GAM class docstring for more info.
    blocks :
        Evaluated features of each component before any column dropping.
        Used to detect (near-)empty columns.
    min_obs :
        If given, drop columns with fewer observations than this in each block.
        If None, ``blocks`` is not required and all columns are kept.
        If >1 and removes columns that are not exactly zero, the identifiability column
        drop for evaluation bases is not needed anymore and is disabled.
        If only all-zero columns are removed, the identifiability column rule is unchanged.

    Returns
    -------
    Tuple of one BasisComponentInfo for each smooth component.
    """
    components = tuple(basis)
    if blocks is not None and len(blocks) != len(components):
        raise ValueError("Expected one feature block per basis component.")
    infos = []
    input_start = 0
    feature_start = 0
    for index, component in enumerate(components):
        info = BasisComponentInfo.from_block(
            component,
            index=index,
            input_start=input_start,
            feature_start=feature_start,
            drop_conv_basis_col=drop_conv_basis_col,
            block=None if blocks is None else blocks[index],
            min_obs=min_obs,
        )
        infos.append(info)
        input_start = info.input_slice.stop
        feature_start = info.identifiable_feature_slice.stop
    return tuple(infos)


# after masking, replaced by BasisComponentInfo.reduce_features
# TODO: Move to a test helper or remove?
def compute_features_identifiable(
    basis,
    *inputs,
    drop_conv_basis_col: bool,
):
    """
    Build the identifiability-constrained design matrix, **uncentered**.

    The returned matrix has one column dropped per eval-basis component to
    remove collinearity with the intercept, but is NOT mean-centered. Callers
    that want a usable design must subtract the per-column means of the
    training matrix. ``GAM._pre_fit_design`` does this, and ``GAM.fit`` stores
    the means as ``feature_mean_`` for reuse at prediction time
    (``GAM._post_fit_design``).

    Without that centering, smooth columns remain correlated with the
    intercept, which both leaves the model only weakly identifiable in
    finite samples and inflates the conditioning of ``H + S_λ/φ``.
    """
    basis.setup_basis(*inputs)
    return _compute_features_identifiable(
        basis,
        *inputs,
        drop_conv_basis_col=drop_conv_basis_col,
    )


def reduce_component_blocks(blocks, infos):
    """Drop columns from full-width blocks using their matching component records."""
    return np.hstack(
        [info.reduce_features(block) for info, block in zip(infos, blocks, strict=True)]
    )


# TODO: Move to a test helper or remove?
def _compute_features_identifiable(
    basis,
    *inputs,
    drop_conv_basis_col: bool,
):
    infos = _get_basis_component_infos(basis, drop_conv_basis_col=drop_conv_basis_col)
    return reduce_component_blocks(
        _compute_full_width_feature_blocks(infos, *inputs), infos
    )


def raise_on_empty_fixedcategory_levels(
    infos: tuple[BasisComponentInfo, ...], fit_blocks: Sequence[np.ndarray]
) -> None:
    """
    Raise if a ``FixedCategory`` level has no data in the rows that the fit uses.

    In other words, if the block corresponding to a ``FixedCategory`` basis has an all-zero column.
    ``FixedCategory`` has no penalty, so the coefficients are then not unique. The fit
    fails or gives meaningless coefficients.
    Only needed when empty columns are kept (``min_obs`` is None), because otherwise empty
    columns are dropped.

    Parameters
    ----------
    infos :
        Layout records of all components, one per block.
    fit_blocks :
        Full-width feature blocks, one per component, restricted to the rows that the fit uses.
        Uncentered, before column drops.

    Raises
    ------
    ValueError
        If a ``FixedCategory`` component has a level with no data.
    """
    for info, block in zip(infos, fit_blocks, strict=True):
        if isinstance(info.basis, FixedCategory):
            n_obs = np.sum(np.abs(block) > 0, axis=0)
            empty_mask = n_obs == 0
            if np.any(empty_mask):
                empty_levels = info.basis.categories[empty_mask]
                raise ValueError(
                    f"The following levels of basis {info.basis.label!r} have no data on rows that are kept"
                    f" for fitting (e.g. rows where y is NaN do not count): {empty_levels.tolist()}."
                    f" Set drop_empty_columns=True or remove these levels from the basis' categories."
                )


def raise_on_fixedcategory_levels_without_counts(
    infos: tuple[BasisComponentInfo, ...],
    fit_blocks: Sequence[np.ndarray],
    y_fit: np.ndarray,
) -> None:
    """
    Raise if a ``FixedCategory`` level has fit rows but only zero counts.

    The Poisson rate of such a level is estimated as 0, so its log rate has no
    finite estimate. ``FixedCategory`` has no penalty to keep it finite, so the
    coefficients and the EDF of the fit are meaningless.
    The reference level is checked too, because the blocks are full-width.
    Levels without fit rows are skipped. ``raise_on_empty_fixedcategory_levels``
    or the empty-column drop handles them.
    Specific to Poisson. Bernoulli would also need a check for levels with only ones.

    Parameters
    ----------
    infos :
        Layout records of all components, one per block.
    fit_blocks :
        Full-width feature blocks, one per component, restricted to the rows that the fit uses.
        Uncentered, before column drops. ``FixedCategory`` blocks contain only zeros and ones.
    y_fit :
        Response restricted to the same rows as ``fit_blocks``.

    Raises
    ------
    ValueError
        If a ``FixedCategory`` component has a level with fit rows but only zero counts.
    """
    y_fit = np.asarray(y_fit)
    for info, block in zip(infos, fit_blocks, strict=True):
        if not isinstance(info.basis, FixedCategory):
            continue
        block = np.asarray(block)
        has_rows = np.any(block, axis=0)
        has_counts = np.any(block[y_fit > 0], axis=0)
        no_counts = has_rows & ~has_counts
        if np.any(no_counts):
            raise ValueError(
                f"Levels {info.basis.categories[no_counts].tolist()} of basis "
                f"{info.basis.label!r} have only zero counts on the rows kept for fitting, "
                "so their coefficients have no finite estimate. "
                "Use RandomCategory, or remove or merge these levels."
            )


def raise_on_rank_deficient_fixedcategory_design(
    infos: tuple[BasisComponentInfo, ...], fit_blocks: Sequence[np.ndarray]
) -> None:
    """
    Check the joint rank of the intercept and unpenalized categorical effects.

    With two or more FixedCategory terms, one can be redundant with the
    others on the rows used for fitting.

    The check drops the columns of each FixedCategory block with
    ``reduce_features``, as the design does. A one-hot block has one 1 in
    each row, so its full-width columns add up to the intercept column. On
    full-width blocks the check would always raise.

    Compute rank in float64 using NumPy's default SVD tolerance.

    Parameters
    ----------
    infos :
        Layout records of all components, one per block.
    fit_blocks :
        Full-width feature blocks, one per component, restricted to the rows that the fit uses.

    Raises
    ------
    ValueError
        If the intercept and the fixed category columns are linearly dependent.
    """
    fixedcategory_blocks = [
        info.reduce_features(block)
        for info, block in zip(infos, fit_blocks, strict=True)
        if isinstance(info.basis, FixedCategory)
    ]
    # fit rejects or drops empty levels, so a single reference-coded
    # FixedCategory term and the intercept form a full-rank design
    if len(fixedcategory_blocks) < 2:
        return

    intercept = np.ones(fixedcategory_blocks[0].shape[0], dtype=np.float64)
    design = np.column_stack((intercept, *fixedcategory_blocks))
    rank = np.linalg.matrix_rank(design)
    if rank < design.shape[1]:
        raise ValueError(
            "The intercept and FixedCategory columns are rank deficient on the fit rows "
            f"(rank {rank} for {design.shape[1]} coefficients). "
            "The fit cannot estimate separate effects for these terms."
        )


def raise_on_levels_without_fit_data(
    infos: tuple[BasisComponentInfo, ...],
    blocks: Sequence[np.ndarray],
    *,
    valid_rows: np.ndarray | None = None,
) -> None:
    """
    Raise if an input uses a ``FixedCategory`` level whose column was dropped in fit.

    By default, prediction reuses the fitted layout: ``reduce_component_blocks``
    drops the same columns that the fit dropped. For a ``FixedCategory``, that is
    wrong. If the column of a level is dropped, the encoding of that level becomes
    all zeros, which is the encoding of the reference level. Then ``predict``
    silently gives the reference level's prediction for a level that has no
    coefficient. So this check looks at the full-width blocks, before the columns
    are dropped, and raises if a row uses a level that was dropped in fit.

    ``GAM._post_fit_design`` passes the valid row mask, so the check runs for
    ``predict``, ``score``, and ``concurvity`` after a fit.
    ``GAM.smooth_compute`` calls it on all rows of the selected component's block.
    All these rows are valid, because a ``FixedCategory`` block has no NaN.

    Parameters
    ----------
    infos :
        Fitted layout records of all components, one per block.
    blocks :
        Full-width feature blocks of the new inputs, one per component,
        before column drops.
    valid_rows :
        Boolean mask of rows that receive an estimate. If None, check all rows.

    Raises
    ------
    ValueError
        If a valid row uses a ``FixedCategory`` level whose column was dropped in fit.
    """
    for info, block in zip(infos, blocks, strict=True):
        if not isinstance(info.basis, FixedCategory) or not info.is_masked:
            continue
        block = np.asarray(block)
        dropped_in_fit = ~info.nonempty_mask
        dropped_block = block[:, dropped_in_fit]
        if valid_rows is not None:
            dropped_block = dropped_block[valid_rows]
        dropped_now_has_data = np.any(dropped_block, axis=0)
        if np.any(dropped_now_has_data):
            unfit_categories = info.basis.categories[dropped_in_fit]
            unfit_categories_with_data = unfit_categories[dropped_now_has_data]
            raise ValueError(
                f"Basis {info.basis.label!r} had no fit data for levels "
                f"{unfit_categories_with_data.tolist()}, so the model has no estimate for them."
            )
