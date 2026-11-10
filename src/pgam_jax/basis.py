"""Bases that pgam_jax adds on top of the ``nemos.basis`` module."""

import nemos


class FixedCategory(nemos.basis.Category):
    """
    Categorical variable modeled as a fixed effect.

    Each level gets its own coefficient, and the coefficients are not
    penalized. One column is dropped for identifiability, so the dropped
    level is the reference level and the other coefficients are differences
    from it.
    """


class RandomCategory(nemos.basis.Category):
    """
    Categorical variable modeled as a random effect.

    Each level gets its own coefficient, and a ridge penalty (identity
    penalty matrix) shrinks all coefficients toward zero. No column is
    dropped. The penalty already makes the coefficients unique, and keeping
    all columns treats every level the same way.
    """
