import equinox as eqx
import jax.random as jr

def create_simple_mlp_model(key: jr.PRNGKey = jr.PRNGKey(0)):
    model = eqx.nn.MLP(in_size=1,
                        out_size=1,
                        width_size=40,
                        depth=2,
                        key=key,)
    return model
