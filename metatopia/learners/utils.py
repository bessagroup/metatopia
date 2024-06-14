from typing import Callable

import equinox as eqx
import jax.tree_util as jtu

import metatopia as mtp
from metatopia.learners import ContextMetaLearner, MAML, Reptile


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

        return filter_spec

    except AttributeError as ae:
        error_msg = (
            "Invalid 'where' argument in create_filter_spec. The "
            "'where' function used to filter parameters should refer to "
            "existing model attributes. Encountered AttributeError:"
        )

        mtp.logger.error(error_msg)
        raise ae


def get_learner_by_name(learner_name):
    learners = {
        "MAML": MAML,
        "Reptile": Reptile,
        "Context": ContextMetaLearner,
    }
    try:
        return learners[learner_name]
    except KeyError:
        raise ValueError(f"Unknown learner: {learner_name}")
