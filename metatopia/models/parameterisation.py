import equinox as eqx
import jax

###############################################################################
# A generic design model - base model + filters
###############################################################################
from metatopia.filters import (
    get_cone_filter,
    get_hoyer_filter,
    get_xu_volume_preserving_filter,
)


class HParams(eqx.Module):  # Hyperparameters
    beta: float
    beta_max: float
    beta_increment: float


def get_init_hparams():
    return HParams(beta=1.0, beta_max=20.0, beta_increment=1.02)


def get_design_parameterisation(cfg):
    """
    Returns the mapping from decision variables to the design space.
    """
    # model = mtp.models.get_model_by_name(cfg.base_model.name)(
    #     key=key, **cfg.base_model.hyperparameters
    # )
    domain_shape = (cfg.top_opt.Ny, cfg.top_opt.Nx)
    density_filter = get_cone_filter(domain_shape, r_min=cfg.top_opt.r_min)
    hoyer_filter = get_hoyer_filter()
    xu_filter = get_xu_volume_preserving_filter()

    import jax.numpy as jnp

    def design_parameterisation(input, sample, params, static, hparams):
        model = eqx.combine(params, static)
        rho = jax.vmap(model)(input)
        rho *= 10.0  # Boost the signal prior to filtering
        rho = hoyer_filter(rho, sample)  # Enforce volume
        rho = density_filter(rho, sample)  # non-volume preserving
        rho = xu_filter(rho, hparams.beta, sample["target_vf"]) 
        # Update the hyperparameter state
        new_beta = jnp.minimum(hparams.beta * hparams.beta_increment, hparams.beta_max)

        new_hparams = HParams(
            beta=new_beta,
            beta_max=hparams.beta_max,
            beta_increment=hparams.beta_increment,
        )

        return rho.reshape(domain_shape), new_hparams

    return design_parameterisation
