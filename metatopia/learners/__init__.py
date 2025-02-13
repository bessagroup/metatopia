"""
Meta-learning algorithms.
"""

from .base_learner import AbstractMetaLearner, meta_learn, update_base_model
from .maml import MAML
from .reptile import Reptile
from .utils import (
    get_filters,
    get_meta_learner_by_name,
)

# Get Autodiff functions
from .ad_utils import (vec_inv_hessian_fn_cg, vec_inv_hessian_fn_neumann,
                       vec_inv_hessian_fn_identity)

AUTODIFF_IFT_INV_HESS_FNS = {"cg": vec_inv_hessian_fn_cg,
                             "neumann": vec_inv_hessian_fn_neumann,
                             "identity": vec_inv_hessian_fn_identity
                             }

__all__ = [
    "AbstractMetaLearner",
    "MAML",
    "Reptile",
    "get_meta_learner_by_name",
    "get_filters",
    "meta_learn",
    "Leap",
    "AUTODIFF_IFT_INV_HESS_FNS"
]
