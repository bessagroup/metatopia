"""Run bilevel optimization for topology optimization.

- Neural TO
    - CNN+LBFGS
    - CNN+ADAM (default)
    - SIREN+ADAM (default), omega=33
    - MBB, 150x50
    - Hoyer + Cone + Xu filter
- To tune
    - p [2, 10]
    - beta [1, 25]
- BLO settings
    - Outer optimizer: ADAM, Hyper-params?
    - Inner steps: [1, 5, 10, 20]
    - Outer obj: c_p=1

ToDo:
-  [] Implement reparameterization of hyper-parameters
-  [] Outer opt- hyper-parameter tuning

Other details
- Max TO iterations in paper =?
- 26 samples [lets take 26*50 = 1300]
"""
import hydra
import time
import jax
import metatopia as mtp
from hydra.utils import instantiate
from omegaconf import DictConfig
import optax
from metatopia.learners import AUTODIFF_IFT_INV_HESS_FNS

from utils import (MockTaskIterator, run_meta_training,
                   get_design_parameterisation, discreteness_measure,
                   get_enforce_box_constraint_fn)
from metatopia.learners.bilevel import BilevelContainerModel

jax.config.update("jax_enable_x64", True)
# Diable JIT for now
# jax.config.update("jax_disable_jit", True)

# optimizer_dict = {
#     "adam": optax.adam,
# }


@hydra.main(version_base=None, config_path="conf", config_name="conf_mbb_2d")
def main(cfg: DictConfig) -> None:
    # 1. Outer optimization details
    outer_loss_factor = cfg.outer_loss_factor
    hyper_param_details = cfg.hyper_params
    hyper_params = {k: v["init"]
                    for k, v in hyper_param_details.items() if k not in ["enforce_bounds",
                                                                         "box_enforce_fn"]}

    bounding_fns = {}
    if hyper_param_details.enforce_bounds:
        for k, v in hyper_param_details.items():
            if k not in ["enforce_bounds", "box_enforce_fn"]:
                bounds = v["lb"], v["ub"]
                bounding_fns[k] = get_enforce_box_constraint_fn(
                    func=hyper_param_details.box_enforce_fn,
                    lb=bounds[0], ub=bounds[1])
    else:
        bounding_fns = {k: lambda x: x for k in hyper_params.keys()}

    # 2. Inner TO setup
    inner_model = instantiate(cfg.base_model)  # Neural TO model
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    coords = mtp.utils.get_grid_coords(domain_shape)
    solver = mtp.solver.setup_solver_cvx_opt_ad_wrapped(cfg.top_opt,
                                                        cfg.top_opt.with_jvp)
    sample = instantiate(cfg.problem)
    design_parameterisation = get_design_parameterisation(
        domain_shape, cfg.top_opt.r_min, sample['target_vf'],
        cfg.top_opt.box_enforce_fn)

    # 3. Make the loss functions

    def inner_loss_fn(params, static, sample, dynamic_params):
        """Task loss function."""
        # Get hyper-param vals
        penalty = dynamic_params["penalty"]
        beta = dynamic_params["beta"]
        # Enforce hyper-param bounds
        penalty = bounding_fns["simp_penalty"](penalty)
        beta = bounding_fns["projection_beta"](beta)
        # Run simulation
        rho = design_parameterisation(coords, params, static, beta)
        compliance = solver(rho, sample, penalty)
        return compliance, {"penalty": penalty, "design": rho, "beta": beta}

    def outer_loss_fn(params, static, sample, dynamic_params, meta_params):
        """Outer loss function."""
        del meta_params
        beta = dynamic_params["beta"]
        # Enforce hyper-param bounds
        beta = bounding_fns["projection_beta"](beta)
        # Run simulation
        rho = design_parameterisation(coords, params, static, beta)
        comp_p_1 = solver(rho, sample, 1.0)
        # Other loss terms
        disc_measure = discreteness_measure(rho)
        loss = (comp_p_1 + outer_loss_factor * disc_measure)  # * 100
        return loss, {"comp_p_1": comp_p_1, "disc_measure": disc_measure}

    # 3. Make the meta-learner
    base_model = BilevelContainerModel(
        inner_model=inner_model, hyper_params=hyper_params)
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    def mock_iterator_fn(batch_size):
        return MockTaskIterator(sample=sample)

    meta_learner_partial = instantiate(cfg.meta_learner)
    task_opt = instantiate(cfg.task_opt)
    # scheduler = optax.schedules.warmup_cosine_decay_schedule(
    #     init_value=cfg.task_opt.learning_rate,
    #     peak_value=0.5,
    #     warmup_steps=50,
    #     decay_steps=500,
    # )
    # outer_opt = optax.inject_hyperparams(
    #     optax.adam)(learning_rate=cfg.task_opt.learning_rate)

    meta_learner = meta_learner_partial(
        base_model=base_model,
        outer_loss_fn=outer_loss_fn,
        inner_loss_fn=inner_loss_fn,
        inner_filter=task_filter,
        outer_filter=meta_filter,
        inner_opt=task_opt,
        # outer_opt=outer_opt,
    )

    mtp.logger.info(f"Running meta-training with {meta_learner.name}.")

    # Training
    use_ift = cfg.autodiff_args.use_IFT
    vec_invHess_fn = AUTODIFF_IFT_INV_HESS_FNS[
        cfg.autodiff_args.vec_invHess_fn]

    t0 = time.time()
    meta_learner, meta_learned_model, meta_losses, _ = run_meta_training(
        meta_learner, train_iterator_fn=mock_iterator_fn,
        vec_invHess_fn=vec_invHess_fn,
        use_ift=use_ift, **cfg.autodiff_args.kwargs, **cfg.meta_train
    )
    t1 = time.time()
    elapsed = t1 - t0
    mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    # Testing
    # Use the meta-learned hyper-parameters and run full TO
    # Compare with full run at initial hyper-params


if __name__ == "__main__":
    main()
