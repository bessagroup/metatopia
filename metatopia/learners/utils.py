from typing import Tuple, Literal
import equinox as eqx
import jax.tree as jt
from jaxtyping import PyTree
import jax
from jax import numpy as jnp
from jax import lax
from metatopia.learners import AbstractMetaLearner, MAML, Reptile


def get_meta_learner_by_name(learner_name) -> AbstractMetaLearner:
    learners = {
        "MAML": MAML,
        "Reptile": Reptile,
    }
    try:
        return learners[learner_name]
    except KeyError:
        raise ValueError(
            f"Unknown learner: {learner_name}. "
            f"Available names are: {learners.keys()}"
        )


def get_filters(
    name: Literal["vanilla", "ANIL", "CAVIA", "finetune", "bilevel",
                  "bilevel_igor", "test_ift"],
    model: eqx.Module
) -> Tuple[PyTree, PyTree]:
    """
    Helper function to create task and meta filters for common
    models. Note that this function is not exhaustive and might not be
    applicable to models which follow a different structure.
    """

    base_filter = jt.map(lambda _: False, model)
    learnable_filter = jt.map(eqx.is_array, model)
    # learnable_filter_with_scalars = jt.map(eqx.is_array_like, model)

    def _vanilla_filters(model):
        return learnable_filter, learnable_filter

    def _ANIL_filters(model):

        task_filter = jt.map(eqx.is_array, model.layers[-1])
        task_filter = eqx.tree_at(
            lambda tree: tree.layers[-1], base_filter, task_filter
        )

        meta_filter = eqx.tree_at(
            lambda tree: tree.layers[-1], learnable_filter, False
        )

        return task_filter, meta_filter

    def _finetune_filters(model):
        task_filter = jt.map(eqx.is_array, model.layers[-1])
        task_filter = eqx.tree_at(
            lambda tree: tree.layers[-1], base_filter, task_filter
        )

        meta_filter = learnable_filter

        return task_filter, meta_filter

    def _CAVIA_filters(model):
        if model.context_params is None:
            raise ValueError(
                "CAVIA requires context_params attribute in the model "
                "that is not None."
            )
        task_filter = jt.map(eqx.is_array, model.context_params)
        task_filter = eqx.tree_at(
            lambda tree: tree.context_params, base_filter, task_filter
        )

        meta_filter = eqx.tree_at(
            lambda tree: tree.context_params, learnable_filter, False
        )

        return task_filter, meta_filter

    def _bilevel_filters(model):
        """For bilevel tuning of hyper-parameters."""
        if model.hyper_model is None:
            raise ValueError(
                "Bilevel tuning requires hyper_model attribute in the model "
                "that is not None."
            )

        def check_name(path, _, name_str):
            return name_str in jax.tree_util.keystr(path)
        task_filter = jax.tree_util.tree_map_with_path(
            lambda path, x: check_name(path, x, "inner_model"), model)
        meta_filter = jax.tree_util.tree_map_with_path(
            lambda path, x: check_name(path, x, "hyper_model"), model)
        return task_filter, meta_filter

    def _bilevel_igor_filters(model):
        task_filter = jt.map(eqx.is_array, model.inner_model)
        task_filter = eqx.tree_at(
            lambda tree: tree.inner_model, base_filter, task_filter
        )
        meta_filter = jt.map(eqx.is_array, model.hyper_model)
        meta_filter = eqx.tree_at(
            lambda tree: tree.hyper_model, base_filter, meta_filter
        )
        return task_filter, meta_filter

    def _test_ift_filters(model):
        task_filter = jt.map(eqx.is_array, model.inner_model.w)
        task_filter = eqx.tree_at(
            lambda tree: tree.inner_model.w, base_filter, task_filter
        )
        meta_filter = jt.map(eqx.is_array, model.hyper_model)
        meta_filter = eqx.tree_at(
            lambda tree: tree.hyper_model, base_filter, meta_filter
        )
        return task_filter, meta_filter

    filters = {
        "vanilla": _vanilla_filters,
        "ANIL": _ANIL_filters,
        "CAVIA": _CAVIA_filters,
        "finetune": _finetune_filters,
        "bilevel": _bilevel_filters,
        "bilevel_igor": _bilevel_igor_filters,
        "test_ift": _test_ift_filters,
    }

    if name not in filters.keys():
        raise ValueError(
            f"Unknown filter set: {name}. " f"Available names are: {filters}"
        )

    # [NOTE:] Nice patterns for solating parameters based on name
    # def is_omega_0(path, _):
    #     return "omega_0" in path[-1].name

    # filter_spec = jax.tree_util.tree_map_with_path(
    #     lambda p, x: is_omega_0(p, x), base_model
    # )

    return filters[name](model)


def combine_to_model(params, static):
    return eqx.combine(params, static)


def partition_model(model, filter):
    params, static = eqx.partition(model, filter)
    return params, static


def vec_inv_hessian_fn_cg(grad_fn, vec,
                          *grad_fn_params,
                          **autodiff_kwargs):
    """Pending testing."""
    _, hvp_fn = jax.linearize(grad_fn, grad_fn_params)
    # Use CG to solve the linear system
    pass


def vec_inv_hessian_fn_neumann(grad_fn, vec,
                               *grad_fn_params,
                               **autodiff_kwargs):
    """Pending testing."""
    # hyper-params
    i = autodiff_kwargs.get("i", 3)
    inner_lr = autodiff_kwargs.get("inner_lr", 0.01)
    # Compute neumann series approx
    _, hvp_fn = jax.linearize(grad_fn, grad_fn_params)
    # Define the scan function

    def scan_fn(carry, _):
        vec, sum_p = carry
        vec -= inner_lr * hvp_fn(vec)
        sum_p += vec
        return (vec, sum_p), None

    # Initialize the carry: (current vector, sum_p)
    carry = (vec, vec)
    # Apply lax.scan
    (final_vec, sum_p), _ = lax.scan(scan_fn, carry, jnp.arange(i))
    return sum_p


def vec_inv_hessian_fn_broyden():
    pass


def vec_inv_hessian_fn_identity(grad_fn, vec,
                                *grad_fn_params,
                                **autodiff_kwargs):
    """Assumes that the Hessian is the identity matrix."""
    return vec

# def vec_inv_hessian_fn_exact(grad_fn, vec,
#                              *grad_fn_params,
#                              **autodiff_kwargs):
#     """Computes the exact inverse Hessian."""
#     hessian_fn = jax.hessian(grad_fn)
#     hessian = hessian_fn(*grad_fn_params, **autodiff_kwargs)
#     return jax.scipy.linalg.solve(hessian, vec)
