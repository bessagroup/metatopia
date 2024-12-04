import operator as op

import jax
import jax.numpy as jnp
import jax.tree as jt
from jaxtyping import PyTree


# Copied from jax_opt


def tree_extend(base: PyTree, extension: PyTree, axis: int = 0) -> PyTree:
    """Append values to each array in a PyTree along specified axis.

    Parameters
    ----------
    base : PyTree
        Base PyTree containing arrays
    appended : PyTree
        PyTree with arrays to append. Each leaf should have one fewer dimension
        than corresponding leaf in base along the append axis
    axis : int, optional
        Axis along which to append, by default 0

    Returns
    -------
    PyTree
        PyTree with same structure as inputs, where each leaf from appended
        has been appended to corresponding leaf in base along specified axis

    Notes
    -----
    Commonly used to combine sequential outputs (e.g., from scan) with a
    final value, but generalizes to any PyTree append operation.
    """

    def _tree_extend(base, extension):
        return jnp.concatenate(
            [base, jnp.expand_dims(extension, axis)], axis=axis
        )

    return jt.map(_tree_extend, base, extension)


def tree_sum(tree):
    sums = jt.map(jnp.sum, tree)
    return jt.reduce(op.add, sums)


def tree_add_scalar_mul(tree_x, scalar, tree_y):
    """Compute tree_x + scalar * tree_y."""
    return jt.map(lambda x, y: x + scalar * y, tree_x, tree_y)


def tree_div(tree_x, tree_y):
    """Compute tree_x / tree_y."""
    return jt.map(op.truediv, tree_x, tree_y)


def tree_sqrt(tree):
    return jt.map(lambda leaf: jnp.sqrt(leaf), tree)


def tree_l2_norm(tree, squared=True, mean=False):
    """
    Computes the L2 norm of a PyTree containing arrays.

    This function calculates either the squared L2 norm or the regular L2 norm
    of a PyTree structure. It can return either the sum or mean across all elements.

    Args:
        tree: PyTree of arrays
            The input tree structure containing numerical arrays to compute the norm over
        squared: bool, default=True
            If True, returns the squared L2 norm
            If False, returns the regular L2 norm (square root of squared norm)
        mean: bool, default=False
            If True, returns the mean of squared values across all elements
            If False, returns the sum of squared values

    Returns:
        float: The computed norm value. The specific value depends on the squared and
        mean parameters:
        - squared=True, mean=False: Sum of squared values
        - squared=True, mean=True: Mean of squared values
        - squared=False, mean=False: Square root of sum of squared values
        - squared=False, mean=True: Square root of mean of squared values

    Examples:
        >>> tree = {"a": jnp.array([1., 2.]), "b": jnp.array([3.])}
        >>> tree_l2_norm(tree, squared=True, mean=False)  # sum(1² + 2² + 3²) = 14
        >>> tree_l2_norm(tree, squared=False, mean=True)  # sqrt(mean(1² + 2² + 3²)) ≈ 2.16
    """

    squared_tree = jt.map(jnp.square, tree)
    norm = tree_mean(squared_tree) if mean else tree_sum(squared_tree)

    if not squared:
        return jnp.sqrt(norm)
    else:
        return norm


def tree_mean(tree, axis=0):
    return jt.map(lambda g: g.mean(axis=axis), tree)


def tree_std(tree, axis=0):
    return jt.map(lambda g: g.std(axis=axis), tree)


def tree_stack(trees):
    return jt.map(lambda *v: jnp.stack(v), *trees)

def zeros_like(tree):
    """Create a tree of zeros with the same structure as the input tree.
    
    If the leaves are arrays, zero matrix with the same shape is produced.
    """
    return jt.tree_map(jnp.zeros_like, tree)
