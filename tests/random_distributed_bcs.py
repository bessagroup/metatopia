from metatopia.dataset.generate_dataset import random_problem
import numpy.random as npr
from metatopia.dataset.generate_dataset import random_nodes
import numpy as np
import jax.numpy as jnp
import metatopia as mtp
from typing import NamedTuple
import matplotlib.pyplot as plt
import jax
import nlopt
import pandas as pd
import os
from metatopia.filters import get_cone_filter

jax.config.update("jax_enable_x64", True)


def plot_problem(x, problem):
    fig = plt.figure(figsize=(15, 3))
    plt.subplot(1, 5, 1)
    plt.imshow(x)

    plt.subplot(1, 5, 2)
    plt.imshow(problem["normals"][:, :, 0].T)
    plt.title("Supports x")

    plt.subplot(1, 5, 3)
    plt.imshow(problem["normals"][:, :, 1].T)
    plt.title("Supports y")

    plt.subplot(1, 5, 4)
    plt.imshow(problem["forces"][:, :, 0].T)
    plt.title("Forces x")
    plt.subplot(1, 5, 5)
    plt.imshow(problem["forces"][:, :, 1].T)
    plt.title("Forces y")
    plt.show()
    return fig


class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    young: float
    poisson: float
    young_min: float
    penalty: float
    r_min: float


Nx = 64
Ny = 64
r_scale = 0.5
p_edge = 10.0


check_inits = False
if check_inits:
    Nx, Ny = 64, 64
    to_cfg = TopOptConfig(
        Nx=Nx,
        Ny=Ny,
        young=1.0,
        poisson=0.3,
        young_min=1e-9,
        penalty=3.0,
        r_min=2.0,
    )

    np.random.seed(0)
    random_vf = npr.uniform(low=0.2, high=0.5)
    problem = random_problem(
        Nx=Nx,
        Ny=Ny,
        target_vf=random_vf,
        p_edge=p_edge,
    )

    domain_shape = (Nx, Ny)

    solver = mtp.solver.setup_solver_cvxopt_elementwise(to_cfg)

    for i in range(10):
        random_vf = npr.uniform(low=0.2, high=0.5)
        problem = random_problem(
            Nx=Nx,
            Ny=Ny,
            target_vf=random_vf,
            p_edge=p_edge,
            prob_of_distributed_bc=0.5,
        )

        ref_design = jnp.ones(domain_shape) * problem["target_vf"]
        init_compliance, init_ce = solver(ref_design, problem)
        fig = plot_problem(init_ce, problem)


to_cfg = TopOptConfig(
    Nx=Nx,
    Ny=Ny,
    Lx=64.0,
    Ly=64.0,
    young=1.0,
    poisson=0.3,
    young_min=1e-9,
    penalty=3.0,
    r_min=2.0,
)


class Config(NamedTuple):
    top_opt: TopOptConfig
    load_checkpoint: str


cfg = Config(
    top_opt=to_cfg,
    load_checkpoint='temp_results_mma')

def check_for_overlaps(cfg):
    num_problems = 1000
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    for i in range(num_problems):
        mtp.logger.info(f"Processing problem {i}/{num_problems}")
        max_iterations = 0
        # if i==31:
        #     print('tahts the one')
        

        random_vf = npr.uniform(low=0.2, high=0.5)
        problem = random_problem(
            Nx=Nx,
            Ny=Ny,
            target_vf=np.array([random_vf]),
            p_edge=p_edge,
            n_distributed_poisson = 1,
            min_n_distributed = 1,         )
        nb = np.any(problem['normals']>0, axis = 2)
        fb = np.any(problem['forces']>0, axis = 2)
        overlaps = np.logical_and(fb, nb).any()

        assert np.logical_not(overlaps), "Overlapping forces and supports"
    return True



def main(cfg):
    num_problems = 20
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)

    solver_ce = mtp.solver.setup_solver_cvxopt_elementwise(to_cfg)

    # Create a dictionary to store the results
    results = {
        "steps_mma": [],
        "compliance_mma": [],
        "loss_mma": [],
        "target_vf": [],
    }

    for i in range(num_problems):
        mtp.logger.info(f"Processing problem {i}/{num_problems}")
        max_iterations = 10

        random_vf = npr.uniform(low=0.2, high=0.5)
        problem = random_problem(
            Nx=Nx,
            Ny=Ny,
            target_vf=np.array([random_vf]),
            p_edge=p_edge,
            n_distributed_poisson = 1,
            min_n_distributed = 1,         )

        # Set up the solver
        solver = mtp.solver.setup_solver_cvxopt(cfg.top_opt)
        ref_design = jnp.ones(domain_shape) * problem["target_vf"].item()
        init_compliance, init_ce = solver_ce(ref_design, problem)

        problem["reference_compliance"] = init_compliance

        nb = np.any(problem['normals']>0, axis = 2)
        fb = np.any(problem['forces']>0, axis = 2)
        overlaps = np.logical_and(fb, nb).any()

        assert np.logical_not(overlaps), "Overlapping forces and supports"

        def design_parameterisation(x):
            rho = x.reshape(domain_shape)
            rho = density_filter(rho, problem)
            return rho.reshape(domain_shape)

        # Initial guess
        x0 = (
            np.ones(shape=(cfg.top_opt.Nx * cfg.top_opt.Ny,))
            * problem["target_vf"]
        )
        x0 = x0.astype(np.float64)

        # design_parameterisation = get_design_parameterisation(cfg)
        @jax.jit
        def _objective(x):
            rho = design_parameterisation(x)
            # Solve FE for compliance
            compliance = solver(rho, problem)
            return compliance

        @jax.jit
        def _constraint(x):
            constraint = jnp.mean(x) - problem["target_vf"].item()
            return constraint

        def wrap_jax_func(func):
            def wrapper(x, grad):
                if grad.size > 0:
                    value, _grad = jax.value_and_grad(func)(x)
                    grad[:] = np.array(_grad)
                else:
                    value = func(x)

                return np.array(value) * 1.0

            return wrapper

        objective = wrap_jax_func(_objective)
        constraint = wrap_jax_func(_constraint)

        # Optimisation setup
        opt = nlopt.opt(nlopt.LD_MMA, x0.size)
        opt.set_lower_bounds(0.0)
        opt.set_upper_bounds(1.0)

        opt.set_ftol_abs(1e-5)
        opt.set_ftol_rel(1e-5)

        opt.set_min_objective(objective)
        opt.add_inequality_constraint(constraint, 1e-8)
        opt.set_maxeval(max_iterations + 1)

        # ###########################################################################
        # # Load a pre-trained model (optional)
        # ###########################################################################

        x = opt.optimize(x0)
        fig = plot_problem(x.reshape(Nx, Ny), problem)

        # Store the results
        results["steps_mma"].append(opt.get_numevals() - 1)
        results["compliance_mma"].append(opt.last_optimum_value())
        results["loss_mma"].append(
            opt.last_optimum_value() / problem["reference_compliance"].item()
        )
        results["target_vf"].append(problem["target_vf"].item())



    # Convert the results to a DataFrame
    df = pd.DataFrame(results)

    # Save the results to csv
    # results_path = Path(save_path) / cfg.dataset.name / "results"
    # results_path.mkdir(parents=True, exist_ok=True)

    print(df)

    # results_path = os.makedirs('temp_results_mma', exist_ok=True)

    # df.to_csv(
    #     results_path / f"mma_test_{i}.csv",
    #     index=False,
    # )


if __name__ == "__main__":
    #check_for_overlaps(cfg)
    main(cfg)
