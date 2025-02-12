"""Utilities for running bilevel TO experiments."""
import jax
import jax.numpy as jnp
from metatopia.dataset import AbstractTaskIterator
import jax.random as jr
import jax.tree as jt
from typing import Callable
import metatopia.learners as mtpl
import equinox as eqx
from metatopia.filters import (
    get_cone_filter,
    get_hoyer_filter,
    threshold_design,
    get_xu_volume_preserving_filter
)
import metatopia as mtp
import numpy as np


class MockTaskIterator(AbstractTaskIterator):
    generator_fn: Callable
    batch_size: int
    key: jax.random.PRNGKey

    def __init__(self, sample):
        self.batch_size = 1
        self.key = jr.PRNGKey(0)
        sample = jt.map(lambda x: jnp.expand_dims(x, axis=0), sample)
        self.generator_fn = lambda batch_size, key: sample


def run_meta_training(
    meta_learner,
    meta_steps,
    num_inner_steps,
    log_every_n,
    train_iterator_fn,
    use_ift=False,
    vec_invHess_fn=None,
    return_full_outer_aux_data=True,
    **ad_kwargs
):
    if not use_ift:
        vec_invHess_fn = None

    if vec_invHess_fn is None:
        def vec_invHess_fn(x, *args, **kwargs): return x

    # Note: we are using the same sample for all tasks
    meta_learned_model, meta_losses, aux = mtpl.meta_learn(
        meta_learner=meta_learner,
        train_iterator_fn=train_iterator_fn,
        validation_iterator_fn=None,
        batch_size=1,
        outer_steps=meta_steps,
        inner_steps=num_inner_steps,
        log_every_n=log_every_n,
        use_ift=use_ift,
        vec_invHess_fn=vec_invHess_fn,
        return_full_outer_aux_data=return_full_outer_aux_data,
        **ad_kwargs
    )
    return meta_learner, meta_learned_model, meta_losses, aux


def get_enforce_box_constraint_fn(
    func: str = "sine",
    hoyer_filter_fn: Callable = None,
    lb: float = 0.0,
    ub: float = 1.0,
) -> Callable:
    """Enforce box constraints on parameters using various transformations,
      ensuring outputs stay within [lb, ub].

    Args:
        func (str): Transformation function.
             Options: "sine", "sigmoid", "tanh", "clip", "hoyer".
        hoyer_filter_fn (Optional[Callable]):
            Custom function for "hoyer" transformation.
        lb (float): Lower bound for the output.
        ub (float): Upper bound for the output.

    Returns:
        jnp.ndarray: Transformed parameter within bounds.

    Raises:
        ValueError: If an unsupported function is provided.
    """

    def scale_to_bounds(x: jnp.ndarray) -> jnp.ndarray:
        """Scales values from [0,1] to [lb, ub]."""
        return lb + (ub - lb) * x

    func_map = {
        "sine": lambda x: scale_to_bounds((jnp.sin(x) + 1.0) / 2.0),
        "sigmoid": lambda x: scale_to_bounds(jax.nn.sigmoid(x)),
        "tanh": lambda x: scale_to_bounds((jnp.tanh(x) + 1.0) / 2.0),
        "clip": lambda x: jnp.clip(x, lb, ub),
        "hoyer": lambda x: scale_to_bounds(hoyer_filter_fn(x)) if hoyer_filter_fn else x,
    }

    if func not in func_map:
        raise ValueError(
            f"Unsupported function '{func}'. Choose from {list(func_map.keys())}.")

    return func_map[func]


def get_design_parameterisation(domain_shape, filter_radius=2.0, target_vf=0.5,
                                box_enforce_func="sine", vmap_over_input=True):
    """
    Returns the mapping from decision variables to the design space.
    """
    density_filter = get_cone_filter(domain_shape, filter_radius=filter_radius)
    hoyer_filter = get_hoyer_filter(target_vf=target_vf)
    xu_filter = get_xu_volume_preserving_filter()
    enforce_box_constr = get_enforce_box_constraint_fn(
        func=box_enforce_func,
        hoyer_filter_fn=hoyer_filter,
        lb=0.0, ub=1.0)

    def design_parameterisation(input, params, static, beta):
        model = eqx.combine(params, static)
        if vmap_over_input:
            rho = jax.vmap(model)(input)
        else:
            rho = model(input)
        rho = enforce_box_constr(rho)
        # rho *= 10.0  # Boost the signal prior to filtering
        rho = density_filter(rho)  # Volume preserving
        rho = xu_filter(rho, beta=beta, target_vf=target_vf)
        return rho.reshape(domain_shape)

    return design_parameterisation


def discreteness_measure(design):
    """Compute the discreteness measure."""
    design = design.ravel()
    vals = jax.vmap(smooth_square_fn)(design)
    numer = jnp.sum(vals * design)
    deno = jnp.sum(design)
    return numer / deno


def smooth_square_fn(x, c=1, n=40):
    """Butterworth function.

    m_e = 1 / (1 + (rho/c)^n)
    c controls the cutoff frequency
    n controls the sharpness of the transition
    """
    x = 2*x - 1
    val = 1 / (1 + (x/c)**n)
    return val


def get_hyper_param_dict(hyper_param_details):
    """Remove special keyword arguments from hyper-parameter details."""
    h_dict = {k: v['init'] for k, v in hyper_param_details.items()
              if k not in ["enforce_bounds", "box_enforce_fn"]}
    return h_dict


def get_bounding_fns(hyper_param_details):
    """Get bounding functions for hyper-parameters.

    Construct a dictionary of functions that enforce box constraints on
    hyper-parameters.

    Notes
    1. The bounding functions are identity functions if the hyper-parameters
    are not bounded.
    2. Special keyword arguments are:
        - enforce_bounds: bool
        - box_enforce_fn: str
    """
    hyper_params = get_hyper_param_dict(hyper_param_details)
    bounding_fns = {}
    if hyper_param_details.get("enforce_bounds"):
        # Bounded hyper-parameters
        for k, v in hyper_param_details.items():
            # Skip special keyword arguments
            if k not in ["enforce_bounds", "box_enforce_fn"]:
                bounds = v["lb"], v["ub"]
                bounding_fns[k] = get_enforce_box_constraint_fn(
                    func=hyper_param_details.get("box_enforce_fn"),
                    lb=bounds[0], ub=bounds[1])
    else:
        bounding_fns = {k: lambda x: x for k in hyper_params.keys()}
    return bounding_fns


def get_topopt_components(cfg):
    coords = mtp.utils.get_grid_coords((cfg.top_opt.Ny, cfg.top_opt.Nx))
    solver = mtp.solver.setup_solver_cvx_opt_ad_wrapped(cfg.top_opt,
                                                        cfg.top_opt.with_jvp)
    design_parameterization = get_design_parameterisation(
        domain_shape=(cfg.top_opt.Ny, cfg.top_opt.Nx),
        filter_radius=cfg.top_opt.r_min,
        target_vf=cfg.top_opt.problem.target_vf,
        box_enforce_func=cfg.top_opt.box_enforce_fn,
        vmap_over_input=cfg.top_opt.vmap_over_input)
    return coords, solver, design_parameterization


def jax_to_numpy_pytrees(pytree):
    """Convert jax pytree to numpy pytree for saving."""
    return jax.tree_map(lambda x: np.array(x) if isinstance(x, jax.Array) else None, pytree)


def store_pytree_to_disk(pytree, path):
    """Store a pytree to disk."""
    npy_tree = jax_to_numpy_pytrees(pytree)
    np.save(path, npy_tree)
    return path


def load_pytree_from_disk(path):
    """Load a pytree from disk."""
    npy_tree = np.load(path, allow_pickle=True)
    return jax.tree_map(lambda x: jnp.array(x) if x is not None else None, npy_tree)
