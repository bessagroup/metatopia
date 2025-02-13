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
-  [] Outer opt- hyper-parameter tuning

Other details
- Max TO iterations in paper =?
- 26 samples [lets take 26*50 = 1300]
"""
from f3dasm.datageneration import DataGenerator
from f3dasm.hydra_tools import update_config_with_experiment_sample
import time
import jax
import metatopia as mtp
from hydra.utils import instantiate
from omegaconf import DictConfig
import optax        # noqa
from metatopia.learners import AUTODIFF_IFT_INV_HESS_FNS
from utils import (MockTaskIterator, run_meta_training,
                   get_bounding_fns, discreteness_measure,
                   get_topopt_components, get_hyper_param_dict,
                   store_pytree_to_disk, load_pytree_from_disk)
from metatopia.learners.bilevel import BilevelContainerModel
from metatopia.learners import update_base_model

jax.config.update("jax_enable_x64", True)
# diable JIT for now
# jax.config.update("jax_disable_jit", True)


class BLTO_MBB_2D_GEN(DataGenerator):
    """Performs BLTO with MBB problem with 2 outer params."""

    def __init__(self, cfg):
        self.cfg = cfg
        learner, itr_fn = get_meta_learner(cfg)
        self.meta_learner = learner
        self.itr_fn = itr_fn  # Mock iterator

    def execute(self):  # One row only
        # Set the study's parameters from sample
        num_inner_steps = self.experiment_sample.input_data['num_inner_steps']
        self.cfg.meta_train.num_inner_steps = num_inner_steps

        # Training
        use_ift = self.cfg.autodiff_args.use_IFT
        vec_invHess_fn = AUTODIFF_IFT_INV_HESS_FNS[
            self.cfg.autodiff_args.vec_invHess_fn]

        t0 = time.time()
        meta_learner, meta_learned_model, meta_losses, meta_aux = run_meta_training(
            meta_learner=self.meta_learner,
            train_iterator_fn=self.itr_fn,
            vec_invHess_fn=vec_invHess_fn,
            use_ift=use_ift,
            meta_steps=self.cfg.meta_train.meta_steps,
            num_inner_steps=num_inner_steps,
            log_every_n=self.cfg.meta_train.log_every_n,
            return_full_outer_aux_data=True,
            **self.cfg.autodiff_args.kwargs)
        t1 = time.time()
        elapsed = t1 - t0
        self.experiment_sample.store(
            name="outer_loss_train", object=float(meta_losses[-1]))
        self.experiment_sample.store(
            name="elapsed_time", object=float(elapsed))
        # store the obtained hyper-parameters
        h_param_keys = meta_learner.outer_param_keys
        for key in h_param_keys:
            self.experiment_sample.store(
                name=key, object=float(getattr(meta_learned_model.hyper_model,
                                               key)))

        # Testing
        # Use the meta-learned hyper-parameters and run full TO
        train_iterator = self.itr_fn(batch_size=1)
        train_batch = mtp.dataset.get_next(train_iterator)

        # meta_learner = update_base_model(
        #     meta_learner, meta_learned_model)
        adapted_inner_params, inner_losses, inner_metrics, dynamic_params = \
            meta_learner.run_inner_optimization(
                meta_learned_model,
                self.cfg.meta_test.num_inner_steps,
                train_batch)
        # There is a leading task dimension in the losses
        self.experiment_sample.store(
            name="inner_loss_test", object=float(inner_losses[0, -1]))
        # Store non-scalars
        losses = {"meta_losses": meta_losses, "inner_losses": inner_losses, }
        self.experiment_sample.store(
            name="losses", object=losses, to_disk=True,
            store_function=store_pytree_to_disk,
            load_function=load_pytree_from_disk)
        self.experiment_sample.store(
            name="inner_metrics", object=inner_metrics, to_disk=True,
            store_function=store_pytree_to_disk,
            load_function=load_pytree_from_disk)
        self.experiment_sample.store(
            name="outer_grad", object=meta_aux.outer_grad, to_disk=True,
            store_function=store_pytree_to_disk,
            load_function=load_pytree_from_disk)
        # Clear caches
        # jax.clear_caches()


def get_meta_learner(cfg: DictConfig) -> None:
    # 1. Outer optimization details
    hyper_param_details = cfg.hyper_params
    outer_loss_factor = cfg.outer_loss_factor
    hyper_params_filtered = get_hyper_param_dict(hyper_param_details)
    bounding_fns = get_bounding_fns(hyper_param_details)

    # 2. Inner TO setup
    inner_model = instantiate(cfg.top_opt.nn)  # Neural TO model
    coords, solver, design_parameterisation = get_topopt_components(cfg)
    sample = instantiate(cfg.top_opt.problem)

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

    def outer_loss_fn(params, static, sample, dynamic_params, h_params):
        """Outer loss function."""
        del h_params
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
        inner_model=inner_model, hyper_params=hyper_params_filtered)
    task_filter, meta_filter = mtp.learners.get_filters(
        name=cfg.filters, model=base_model)

    def mock_iterator_fn(batch_size):
        return MockTaskIterator(sample=sample)

    meta_learner_partial = instantiate(cfg.meta_learner)
    inner_opt = instantiate(cfg.top_opt.opt)
    meta_learner = meta_learner_partial(
        base_model=base_model,
        outer_loss_fn=outer_loss_fn,
        inner_loss_fn=inner_loss_fn,
        inner_filter=task_filter,
        outer_filter=meta_filter,
        inner_opt=inner_opt)
    return meta_learner, mock_iterator_fn
