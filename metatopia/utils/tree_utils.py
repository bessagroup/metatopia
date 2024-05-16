import jax
import jax.numpy as jnp
import jax.tree_util as jtu
import operator

# Copied from jax_opt


def merge_scan_with_final_outputs(accumulated, final):
    """
    Useful for combining the outputs of a scan function with a final output.
    """

    def _expand_and_append(accumulated, final):
        return jnp.append(accumulated, jnp.array([final]), axis=0)

    return jtu.tree_map(lambda a, f: _expand_and_append(a, f), accumulated,
                        final)


def tree_sum(tree):
    sums = jtu.tree_map(jnp.sum, tree)
    return jtu.tree_reduce(operator.add, sums)


def tree_add_scalar_mul(tree_x, scalar, tree_y):
    """Compute tree_x + scalar * tree_y."""
    return jtu.tree_map(lambda x, y: x + scalar * y, tree_x, tree_y)


def tree_div(tree_x, tree_y):
    """Compute tree_x / tree_y."""
    return jtu.tree_map(operator.truediv, tree_x, tree_y)


def tree_sqrt(tree):
    return jtu.tree_map(lambda leaf: jnp.sqrt(leaf), tree)


def tree_l2_norm(tree, squared=False):
    squared_t = jtu.tree_map(lambda leaf: jnp.square(leaf), tree)
    sum_of_squares = tree_sum(squared_t)

    return jax.lax.cond(squared, lambda t: t, tree_sqrt, sum_of_squares)


def tree_mean(tree, axis=0):
    return jax.tree_util.tree_map(lambda g: g.mean(axis=axis), tree)


def tree_std(tree, axis=0):
    return jax.tree_util.tree_map(lambda g: g.std(axis=axis), tree)
