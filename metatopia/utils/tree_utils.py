import operator as op

import jax
import jax.numpy as jnp
import jax.tree as jt


# Copied from jax_opt


def append_final_results(accumulated, final):
    """
    Useful for combining the outputs of a scan function with a final output.
    """

    def _expand_and_append(accumulated, final):
        return jnp.append(accumulated, jnp.array([final]), axis=0)

    return jt.map(lambda a, f: _expand_and_append(a, f), accumulated, final)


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


def tree_l2_norm(tree, squared=False, mean=False):
    squared_t = jt.map(lambda leaf: jnp.square(leaf), tree)

    if mean:
        sum_of_squares = tree_sum(squared_t)
        return jax.lax.cond(squared, lambda t: t, tree_sqrt, sum_of_squares)
    else:
        mean_of_squares = tree_mean(squared_t)
        return jax.lax.cond(squared, lambda t: t, tree_sqrt, mean_of_squares)


def tree_mean(tree, axis=0):
    return jt.map(lambda g: g.mean(axis=axis), tree)


def tree_std(tree, axis=0):
    return jt.map(lambda g: g.std(axis=axis), tree)


def tree_stack(trees):
    return jt.map(lambda *v: jnp.stack(v), *trees)
