import logging
import os
from os.path import join

import equinox as eqx
import hydra
import jax
import jax.numpy as jnp
import jax.random as jr
from hydra import compose, initialize
from hydra.core.hydra_config import HydraConfig
from hydra.utils import to_absolute_path
from omegaconf import DictConfig, OmegaConf


logger = logging.getLogger(__name__)


def make(*, key, size, width, depth, use_tanh=False):
    if use_tanh:
        activation = jnp.tanh
    else:
        activation = jax.nn.relu
    # (This is not meant to be a realistically useful model.)
    return eqx.nn.MLP(
        in_size=size,
        out_size=1,
        width_size=width,
        depth=depth,
        activation=activation,
        key=key,
    )


def save(filename, model):
    # Save the model
    output_dir = HydraConfig.get().runtime.output_dir
    filepath = os.path.join(output_dir, filename)

    logger.info(f"Saving model to {filepath}")
    eqx.tree_serialise_leaves(filepath, model)


def load(load_checkpoint):
    load_checkpoint = to_absolute_path(load_checkpoint)

    model_path = join(load_checkpoint, "model.eqx")
    config_path = join(load_checkpoint, ".hydra/config.yaml")

    key = jr.PRNGKey(0)
    cfg = OmegaConf.load(config_path)
    model = make(key=key, **cfg.model.hyperparameters)
    return eqx.tree_deserialise_leaves(model_path, model)


@hydra.main(version_base=None, config_path="conf", config_name="config.yaml")
def main(cfg: DictConfig):
    key = jr.PRNGKey(0)

    if cfg.mode == "train":
        model = make(key=key, **cfg.model.hyperparameters)
        save("model.eqx", model)

    elif cfg.mode == "load":
        model = load(cfg.load_checkpoint)
        print("Loaded model:", model)


if __name__ == "__main__":
    main()
