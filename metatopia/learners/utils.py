from typing import Callable, Tuple, Literal

import equinox as eqx
import jax.tree as jt
import jax.tree_util as jtu
from jaxtyping import PyTree

import metatopia as mtp
from metatopia.learners import AbstractMetaLearner, MAML, Reptile
from metatopia.models import FiLM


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
    name: Literal["vanilla", "ANIL", "CAVIA", "finetune", "latent", "film"],
    model: eqx.Module,
) -> Tuple[PyTree, PyTree]:
    """
    Helper function to create task and meta filters for common
    models. Note that this function is not exhaustive and might not be
    applicable to models which follow a different structure.
    """

    base_filter = jt.map(lambda _: False, model)
    learnable_filter = jt.map(eqx.is_array, model)

    def _latent_filter(model):
        task_filter = jt.map(eqx.is_array, model.latent_vector)
        task_filter = eqx.tree_at(
            lambda tree: tree.latent_vector, base_filter, task_filter
        )

        meta_filter = eqx.tree_at(
            lambda tree: tree.latent_vector, learnable_filter, False
        )

        return task_filter, meta_filter

    def _film_filter(model):
        def is_film(x):
            return isinstance(x, FiLM)

        # True for all film layers
        task_filter = jt.map(is_film, model, is_leaf=is_film)

        # meta_filter = jt.map(
        #     lambda x: eqx.is_array(x) and not is_film(x),
        #     model,
        #     is_leaf=is_film,
        # )
        meta_filter = eqx.is_array

        return task_filter, meta_filter

    def _vanilla_filters(model):
        return learnable_filter, learnable_filter

    def _ANIL_filters(model):
        task_filter = eqx.tree_at(
            lambda tree: tree.layers[-1], base_filter, True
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

    filters = {
        "vanilla": _vanilla_filters,
        "ANIL": _ANIL_filters,
        "CAVIA": _CAVIA_filters,
        "finetune": _finetune_filters,
        "latent": _latent_filter,
        "film": _film_filter,
    }

    if name not in filters.keys():
        raise ValueError(
            f"Unknown filter set: {name}. "
            f"Available names are: {list(filters.keys())}"
        )

    # [NOTE:] Nice patterns for solating parameters based on name
    # def is_omega_0(path, _):
    #     return "omega_0" in path[-1].name

    # filter_spec = jax.tree_util.tree_map_with_path(
    #     lambda p, x: is_omega_0(p, x), base_model
    # )

    return filters[name](model)
