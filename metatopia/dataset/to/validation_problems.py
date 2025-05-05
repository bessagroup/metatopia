from typing import Callable, Dict, Literal

import equinox as eqx
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import numpy as np

import metatopia as mtp
from metatopia.solver import setup_solver_cvxopt_elementwise

from ..common import AbstractTaskIterator
from .dataset import process_strain_energy


def get_ref_values(problem, solver):
    se_dtype = problem["strain_energy"].dtype
    rc_dtype = problem["reference_compliance"].dtype

    normals_shape = problem["normals"].shape
    domain_shape = (normals_shape[0] - 1, normals_shape[1] - 1)
    reference_rho = np.ones(domain_shape) * problem["target_vf"]
    reference_compliance, reference_se = solver(reference_rho, problem)
    reference_se = process_strain_energy(reference_se)

    return reference_compliance.astype(rc_dtype), reference_se.astype(se_dtype)


def get_ref_values_callback(problem, solver):
    result_shape_dtypes = eqx.filter_eval_shape(
        lambda p: (p["reference_compliance"], p["strain_energy"]), problem
    )

    return eqx.filter_pure_callback(
        lambda problem: get_ref_values(problem, solver),
        problem,
        result_shape_dtypes=result_shape_dtypes,
        vmap_method="sequential",
    )


def mbb_beam(width, height, target_vf, solver=None):
    normals = np.zeros((width + 1, height + 1, 2))
    normals[-1, -1, 1] = 1
    normals[0, :, 0] = 1
    forces = np.zeros((width + 1, height + 1, 2))
    forces[0, 0, 1] = -1

    problem = {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "id": 0,
        "reference_compliance": np.array(1.0),  # must be an array
        "strain_energy": np.ones((width, height)),
    }

    # Preprocess the problem
    if solver is not None:
        reference_compliance, reference_se = get_ref_values_callback(problem, solver)

        problem = eqx.tree_at(
            lambda x: x["reference_compliance"],
            problem,
            reference_compliance,
        )
        problem = eqx.tree_at(lambda x: x["strain_energy"], problem, reference_se)

    return problem


def cantilever_beam(width, height, target_vf, solver=None):
    normals = np.zeros((width + 1, height + 1, 2))
    normals[0, :, :] = 1

    forces = np.zeros((width + 1, height + 1, 2))
    forces[-1, round((1 - 1.0) * height), 1] = -1

    dummy_se = np.ones((width, height))

    problem = {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "id": 1,
        "reference_compliance": np.array(1.0),
        "strain_energy": dummy_se,
    }

    # Preprocess the problem
    if solver is not None:
        reference_compliance, reference_se = get_ref_values_callback(problem, solver)

        problem = eqx.tree_at(
            lambda x: x["reference_compliance"],
            problem,
            reference_compliance,
        )
        problem = eqx.tree_at(lambda x: x["strain_energy"], problem, reference_se)

    return problem


def tensile(width, height, target_vf):
    normals = np.zeros((width + 1, height + 1, 2))
    normals[0, :, :] = 1

    forces = np.zeros((width + 1, height + 1, 2))
    forces[-1, round(0.5 * height), 0] = -1

    return {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "id": 0,
        "reference_compliance": 1.0,
        "strain_energy": 1.0,
    }


class TOSingleTaskIterator(AbstractTaskIterator):
    batch_size: int
    key: jr.PRNGKey
    generator_fn: Callable
    split: str
    solver: None

    def __init__(
        self,
        domain_shape: tuple[int, int],
        name: Literal["mbb_beam", "cantilever_beam", "tensile"] = "mbb_beam",
        to_cfg: Dict | None = None,
        batch_size: int = 1,
    ):
        self.key = jr.key(0)  # Dummy key
        self.to_cfg = to_cfg

        self.batch_size = batch_size

        if to_cfg is not None:
            solver = setup_solver_cvxopt_elementwise(
                **to_cfg,
            )
        else:
            solver = None

        Ny, Nx = domain_shape

        problem_dict = {
            "mbb_beam": mbb_beam,
            "cantilever_beam": cantilever_beam,
            "tensile": tensile,
        }

        def _generator_fn(batch_size, key):
            target_vf = jnp.full((batch_size,), 0.3)  # Dummy value - single vf

            def get_problem(target_vf):
                problem = problem_dict[name](Nx, Ny, target_vf, solver)

                return problem

            # Get all problems
            problems = jax.vmap(get_problem)(target_vf)

            return problems

        self.generator_fn = _generator_fn


def to_single_task_iterator_fn(domain_shape, name, batch_size, to_cfg=None):
    return TOSingleTaskIterator(
        domain_shape, name, to_cfg=to_cfg, batch_size=batch_size
    )
