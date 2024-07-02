import time
from functools import partial
from typing import Callable, Tuple

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
import metatopia.learners as mtpl
import optax
from dataset import sin_task_iterator
from metatopia.utils import plot_meta_losses
from omegaconf import DictConfig, OmegaConf
from plot import plot_sinusoid_validation


jax.config.update("jax_enable_x64", True)

###############################################################################
# Configuration
###############################################################################


def parse_configs(cfg: DictConfig):
    cfg_dict = OmegaConf.to_container(cfg, resolve=True)
    learner_cfg = mtp.LearnerConfig(**cfg_dict["learner"])
    experiment_cfg = mtp.ExperimentConfig(**cfg_dict["experiment"])

    return learner_cfg, experiment_cfg


###############################################################################
# Data iterators
###############################################################################


def get_train_test_iterators(
    experiment_cfg: mtp.ExperimentConfig,
) -> Tuple[Callable, Callable]:
    # [NOTE]: The seed is set to the training seed to ensure that the
    # training and test samples come from the same tasks.
    train_iterator_fn = partial(
        sin_task_iterator, num_points=10, seed=experiment_cfg.train_seed
    )
    test_iterator_fn = partial(
        sin_task_iterator,
        num_points=10,
        seed=experiment_cfg.train_seed,
        split="test",
    )
    return train_iterator_fn, test_iterator_fn


def get_val_iterator(
    experiment_cfg: mtp.ExperimentConfig,
) -> Callable:
    val_iterator_fn = partial(
        sin_task_iterator, num_points=10, seed=experiment_cfg.validation_seed
    )
    return val_iterator_fn


###############################################################################
# Loss functions - specific to the sinusoidal regression task.
###############################################################################


def mse_loss_fn(params, static, sample, args=None):
    model = eqx.combine(params, static)
    pred = jax.vmap(model)(sample["x"])
    return jnp.mean((sample["y"] - pred) ** 2)


def inner_loss(params, static, sample, args=None):
    inner_loss = mse_loss_fn(params, static, sample)
    return inner_loss, None


def outer_loss(params, static, sample):
    outer_loss = mse_loss_fn(params, static, sample)
    return outer_loss, None


###############################################################################
# Traning
###############################################################################


def train(learner, learner_cfg, experiment_cfg):
    train_iterator_fn, test_iterator_fn = get_train_test_iterators(
        experiment_cfg
    )

    learned_model, meta_losses, metrics = mtpl.learn(
        learner=learner,
        train_iterator_fn=train_iterator_fn,
        test_iterator_fn=test_iterator_fn,
        cfg=learner_cfg,
    )

    return learner, learned_model, meta_losses, metrics


###############################################################################
# Validation
###############################################################################


def validate(
    learner,
    init_model,
    learned_model,
    meta_losses,
    metrics,
    experiment_cfg,
    plot_results: bool = False,
):
    validation_iterator_fn = get_val_iterator(experiment_cfg)

    validation_batch = next(
        validation_iterator_fn(
            batch_size=experiment_cfg.validation_batch_size,
            seed=experiment_cfg.validation_seed,
        )
    )

    params, static = eqx.partition(learned_model, learner.shared_filter)
    params_init, static_init = eqx.partition(init_model, learner.shared_filter)

    (adapted_params, adapted_static), (_, losses_meta), (_, metrics_meta) = (
        learner.adapt_and_evaluate(
            params,
            static,
            validation_batch,
            validation_batch,
            experiment_cfg.validation_steps,
        )
    )

    (
        (adapted_params_init, adapted_static_init),
        (_, losses_std),
        (_, metrics_std),
    ) = learner.adapt_and_evaluate(
        params_init,
        static_init,
        validation_batch,
        validation_batch,
        experiment_cfg.validation_steps,
    )

    @partial(jax.vmap, in_axes=(0, None, None))
    def apply_model(params, static, X):
        model = eqx.combine(params, static)
        return jax.vmap(model)(X)

    X = jnp.linspace(-5, 5, 100).reshape(-1, 1)

    Ys0 = apply_model(adapted_params_init, adapted_static_init, X)
    Ys = apply_model(adapted_params, adapted_static, X)

    mean_std_loss = jnp.mean(losses_std)
    mean_meta_loss = jnp.mean(losses_meta)

    mtp.logger.info(f"{'Validation loss (standard):':<30}{mean_std_loss:.4f}")
    mtp.logger.info(f"{'Validation loss (meta):':<30}{mean_meta_loss:.4f}")

    if plot_results:
        plot_meta_losses(meta_losses)
        plot_sinusoid_validation(
            X, Ys, Ys0, validation_batch, n_plots=4, algo_name=learner.name
        )
    return None


###############################################################################
# Main script
###############################################################################
@hydra.main(version_base=None, config_path="conf", config_name="config")
def main(cfg: DictConfig) -> None:
    # Parse the Hydra configuration
    learner_cfg, experiment_cfg = parse_configs(cfg)

    learner_name = experiment_cfg.base_learner
    context_name = experiment_cfg.context_learner

    # Define the model
    model = mtp.models.ContextMLP(
        in_features=1,
        hidden_features=40,
        hidden_layers=2,
        out_features=1,
        concatenate_context=(context_name == "CAVIA"),
        embedding_dim=4,
        key=jr.PRNGKey(0),
    )

    # Only when using HyperNetworks
    if experiment_cfg.context_learner == "hypernet":
        model = mtp.models.HyperMLP(
            target_net=model,
            hyper_mlp_depth=1,
            hyper_mlp_width=40,
            embedding_dim=4,
            key=jr.PRNGKey(0),
        )

    # Define the optimisers
    inner_opt = optax.sgd(learner_cfg.inner_lr)
    meta_opt = optax.adam(learner_cfg.outer_lr)

    base_learner_class = mtpl.get_learner_by_name(learner_name)

    context_filter, shared_filter = mtpl.get_context_filters_by_name(
        context_name, model
    )

    # Define the learners - base and context
    learner = base_learner_class(
        model=model,
        inner_opt=inner_opt,
        meta_opt=meta_opt,
        inner_loss_fn=inner_loss,
        outer_loss_fn=outer_loss,
        context_filter=context_filter,
        shared_filter=shared_filter,
    )

    if cfg.experiment.mode == "train":
        mtp.logger.info(
            f"Training {context_name} {learner.name} for "
            f"{learner_cfg.outer_steps} outer "
            f"and {learner_cfg.inner_steps} inner steps."
        )
        t0 = time.time()
        learner, trained_model, meta_losses, metrics = train(
            learner, learner_cfg, experiment_cfg
        )
        t1 = time.time()
        elapsed = t1 - t0
        mtp.logger.info(f"Training completed in {elapsed:.3f} seconds.")

    elif cfg.experiment.mode == "load":
        mtp.logger.info("This script does not support loading checkpoints.")

    # Validate the trained model
    validate(
        learner,
        model,
        trained_model,
        meta_losses,
        metrics,
        experiment_cfg,
        plot_results=True,
    )


if __name__ == "__main__":
    main()
