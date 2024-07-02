from typing import Callable, Tuple

import equinox as eqx
import jax.tree as jt
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.learners import AbstractMetaLearner, MAML, Reptile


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


def get_filter_specs_by_name(
    name: str, model: eqx.Module
) -> Tuple[PyTree, PyTree]:
    """
    Helper function to create context and shared filters for common
    models. Note that this function is not exhaustive and might not be
    applicable to models which follow a different structure.
    """

    base_filter = jt.map(lambda _: False, model)
    learnable_filter = jt.map(eqx.is_array, model)

    def _vanilla_filters():
        return learnable_filter, learnable_filter

    def _ANIL_filters():
        context_filter = jt.map(eqx.is_array, model.layers[-1])
        context_filter = eqx.tree_at(
            lambda tree: tree.layers[-1], base_filter, context_filter
        )

        shared_filter = eqx.tree_at(
            lambda tree: tree.layers[-1], learnable_filter, False
        )

        return context_filter, shared_filter

    def _CAVIA_filters():
        context_filter = jt.map(eqx.is_array, model.context_params)
        context_filter = eqx.tree_at(
            lambda tree: tree.context_params, base_filter, context_filter
        )

        shared_filter = eqx.tree_at(
            lambda tree: tree.context_params, learnable_filter, False
        )

        return context_filter, shared_filter

    def _hypernet_filters():
        hyper_filter = jt.map(eqx.is_array, model.hyper_net)
        context_filter = jt.map(eqx.is_array, model.context_params)

        shared_filter = eqx.tree_at(
            lambda tree: tree.hyper_net, base_filter, hyper_filter
        )
        context_filter = eqx.tree_at(
            lambda tree: tree.context_params, base_filter, context_filter
        )

        return context_filter, shared_filter

    filters = {
        "vanilla": _vanilla_filters,
        "ANIL": _ANIL_filters,
        "CAVIA": _CAVIA_filters,
        "hypernet": _hypernet_filters,
    }

    try:
        filters = filters[name]
    except KeyError:
        raise ValueError(
            f"Unknown context filter: {name}. "
            f"Available names are: {filters.keys()}"
        )

    return filters()
