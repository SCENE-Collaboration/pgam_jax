"""Bases that pgam_jax adds on top of the ``nemos.basis`` module."""

import nemos
from numpy.typing import NDArray


class _StrictCategory(nemos.basis.Category):
    """Category basis that raises on labels that are not in ``categories``."""

    def __init__(
        self,
        categories: list | NDArray | int,
        label: str | None = None,
    ):
        """
        Create the basis with a fixed set of valid labels.

        Parameters
        ----------
        categories :
            The set of valid category labels. Accepted forms:

            - ``int``: interpreted as the number of categories. Labels default to
              ``[0, 1, ..., categories-1]``.
            - ``list`` or ``NDArray``: the explicit list of unique category labels. Note
              that the provided category labels will be sorted and stored as an attribute.
              Column ``i`` of the one-hot encoding will correspond to ``basis.categories[i]``.
              When a list is provided, it is converted to an ``NDArray`` via ``np.asarray``.
              Mixed-type lists will be cast to a common dtype (for example, ``["a", 1]``
              becomes ``array(['a', '1'], dtype='<U21')``).

        label :
            The label of the basis, intended to be descriptive of the task variable
            being processed. For example: ``"trial_type"``, ``"stimulus_id"``.

        Notes
        -----
        Unlike ``nemos.basis.Category``, the constructor has no ``out_of_category``
        argument. It is always False, so a label that is not in ``categories``
        raises an error in ``fit`` and in ``predict``.
        """
        # With out_of_category=True, nemos encodes an unknown label as all zeros.
        # FixedCategory: the reference level has the same encoding after its column
        # is dropped, so unknown labels would silently get the reference level's
        # prediction.
        # RandomCategory: all zeros adds no level effect, which is the average level.
        # Unknown labels in the fit data would act as a hidden reference level.
        super().__init__(categories=categories, out_of_category=False, label=label)

    def evaluate(self, xi):
        # TODO: Remove this cast when nemos fixes the bug.
        # nemos treats the classes [False, True] as the default classes [0, 1],
        # and for the default classes it accepts only integer labels. So Boolean
        # labels raise, even when the categories are [False, True].
        # _compute_features calls evaluate, so this covers fit and predict.
        if getattr(xi, "dtype", None) == bool:
            xi = xi.astype(int)
        return super().evaluate(xi)


# TODO: Add the option to set the reference level explicitly?
class FixedCategory(_StrictCategory):
    """
    Categorical variable modeled as a fixed effect.

    The coefficients are not penalized. One column is dropped for
    identifiability, so the last level in ``categories`` is the reference
    level and has no coefficient. The coefficient of each other level is the
    difference between that level and the reference level, on the log scale.
    If ``drop_empty_columns`` is set, it drops the levels without fit data.
    Then the reference level is the last level with fit data.
    ``predict`` raises for a level without fit data.

    Notes
    -----
    If a level has only zero counts on the rows used for fitting, its log
    rate has no finite estimate. ``GAM.fit`` raises a ``ValueError`` in this case.

    With multiple ``FixedCategory`` terms, Poisson separation can occur even
    when every level has at least one positive count. The likelihood can
    keep increasing as some coefficients grow and others decrease without
    bound. ``GAM.fit`` does not detect all such cases. It can return very
    large coefficients and unreliable predictions, especially for
    combinations of levels absent from the training data.

    If this happens, consider merging levels, removing a term, or using
    ``RandomCategory`` if a random effect is appropriate.

    For details on separation, see
    `Correia, Guimarães and Zylkin <https://arxiv.org/abs/1903.01633>`_.
    """


class RandomCategory(_StrictCategory):
    """
    Categorical variable modeled as a random effect.

    Each level gets its own coefficient, and a ridge penalty (identity
    penalty matrix) shrinks all coefficients toward zero. No column is
    dropped, so there is no reference level. Each coefficient is the
    difference between its level and the unweighted average of the levels,
    on the log scale.

    Notes
    -----
    Prediction for a level that is not in ``categories`` is not supported.
    A level in ``categories`` that has no rows in the fit data gets an effect
    of 0. So ``predict`` gives the average level for it.
    """
