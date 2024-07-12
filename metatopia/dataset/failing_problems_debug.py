import jax
import jax.numpy as jnp
import matplotlib.pyplot as plt
import metatopia as mtp


jax.config.update("jax_enable_x64", True)


# plt.subplot(2, 2, 1)
# plt.imshow(normals[0, :, :, 0].T)
# plt.title('normals x')
# plt.colorbar()

# plt.subplot(2, 2, 2)
# plt.imshow(normals[0, :, :, 1].T)
# plt.title('normals y')
# plt.colorbar()
# plt.subplot(2, 2, 3)
# plt.imshow(forces[0, :, :, 0].T)
# plt.colorbar()
# plt.subplot(2, 2, 4)
# plt.imshow(forces[0, :, :, 1].T)
# plt.colorbar()


Nx, Ny = 64, 64
domain_shape = (Nx, Ny)

topopt_cfg = {
    "Nx": Nx,
    "Ny": Ny,
    "young": 1.0,
    "poisson": 0.3,
    "young_min": 1e-9,
    "penalty": 3.0,
    "r_min": 2,
}

to_cfg = mtp.TopOptConfig(**topopt_cfg)

solver = mtp.solver.setup_solver_cvxopt(to_cfg)

# 3. Set up a pseudorandom task generator and sample preprocessor
task_generator_fn = mtp.task_generation.get_2D_problem_generator_fn(
    domain_shape=domain_shape,
    p_edge=100.0,
    min_distance= Nx // 4,
    target_vf=0.1)

# 96, 105, 126, 144
for i in  range(200, 300):

    problem_train, problem_test = task_generator_fn(batch_size = 1, key = jax.random.PRNGKey(i))

    sample = problem_train
    ref_design = jnp.ones(domain_shape) * sample.target_vf
    # design_model(coords, sample)
    reference_compliance = solver(ref_design, sample)

    print(i, reference_compliance)