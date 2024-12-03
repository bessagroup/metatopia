import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
from jaxtyping import PyTree
import optax


class Mock(eqx.Module):
    hyperparams: PyTree
    fixed_params: PyTree

    def __call__(self, x):
        return self.hyperparams["lr"] * x


mock = Mock(
    hyperparams={"lr": jnp.array(1e-3, dtype="float32")},
    fixed_params={"seed": 42},
)

# Make a filter which only selects lr:
params, static = eqx.partition(mock, eqx.is_array)


def loss_fn(params):
    model = eqx.combine(params, static)
    return model(jnp.array(1.0)), None


opt = optax.adam(1e-4)


def make_step(params, opt_state):
    (loss, aux), grads = eqx.filter_value_and_grad(loss_fn, has_aux=True)(
        params
    )

    updates, opt_state = opt.update(grads, opt_state, params)
    params = eqx.apply_updates(params, updates)

    return params, opt_state, loss, aux


def scan_fn(carry, _):
    params, opt_state = carry
    params, opt_state, loss, aux = make_step(params, opt_state)
    return (params, opt_state), (loss, aux)


# Perform the optimization
opt_state = opt.init(params)
n_steps = 100
(params, opt_state), (losses, rhos) = eqxi.scan(
    scan_fn,
    (params, opt_state),
    None,
    length=n_steps,
    kind="lax",
)

print(losses)
print(f"Final learning rate: {params.hyperparams}.")
