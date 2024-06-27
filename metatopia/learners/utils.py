from typing import Callable, Tuple

import equinox as eqx
import jax.tree_util as jtu
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.learners import AbstractMetaLearner, MAML, Reptile


def create_filter_spec(
    model: eqx.Module, where: Callable, inverse: bool = False
):
    try:
        if where is None:
            return jtu.tree_map(eqx.is_array, model)

        if inverse:
            base_filter = jtu.tree_map(eqx.is_array, model)
            filter_spec = eqx.tree_at(where, base_filter, replace=False)

        else:

            base_filter = jtu.tree_map(lambda _: False, model)
            filter_spec = eqx.tree_at(where, base_filter, replace=True)
            
            # filter_spec = jtu.tree_map(eqx.is_array, filter_spec)

            # Ensure that the filter_spec only contains learnable parameters
            # filter_spec = eqx.filter(filter_spec, eqx.is_array)

        return filter_spec

    except AttributeError as ae:
        error_msg = (
            "Invalid 'where' argument in create_filter_spec. The "
            "'where' function used to filter parameters should refer to "
            "existing model attributes. Encountered AttributeError:"
        )

        mtp.logger.error(error_msg)
        raise ae


def get_learner_by_name(learner_name) -> AbstractMetaLearner:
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


def get_context_filters_by_name(
    name: str, model: eqx.Module
) -> Tuple[PyTree, PyTree]:
    """
    Helper function to create context and shared filters for common
    models. Note that this function is not exhaustive and might not be
    applicable to models which follow a different structure.
    """
    wheres = {
        "ANIL": lambda m: m.layers[-1],
        "CAVIA": lambda m: m.context_params,
        "vanilla": None,
    }
    try:
        where = wheres[name]
    except KeyError:
        raise ValueError(
            f"Unknown context filter: {name}. "
            f"Available names are: {wheres.keys()}"
        )

    context_filter = mtp.learners.create_filter_spec(model, where)
    shared_filter = mtp.learners.create_filter_spec(model, where, inverse=True)

    return context_filter, shared_filter
