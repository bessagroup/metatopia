import equinox as eqx
import jax.random as jr
import jax.numpy as jnp
import jax.tree_util as jtu
from jaxtyping import PyTree
import jax
import metatopia as mtp


# In this case, CAVIA is built on top of MAML - but we could try
# the same with Reptile
class CAVIAModel(eqx.Module):
    base_model: eqx.Module
    embedding_size: int
    context_params: jax.Array

    def __init__(self, base_model, embedding_size):
        self.base_model = base_model
        self.embedding_size = embedding_size
        self.context_params = jnp.zeros((embedding_size))

    def concatenate_context(self, x):
        x = jnp.atleast_2d(x)
        return jnp.concatenate((x,
                                jnp.resize(self.context_params,
                                           (x.shape[0], self.embedding_size))),
                               axis=-1)

    def change_model_input_size(self, model, x):
        where = lambda m: m.layers[0]
        first_layer = model.layers[0]
        key = jr.PRNGKey(0)
        new_first_layer = eqx.nn.Linear(in_features=x.shape[1],
                                        out_features=first_layer.out_features,
                                        key=key)
        return eqx.tree_at(where, model, new_first_layer)

    def __call__(self, x):
        # Concatenate context parameters to input assuming input is flattened
        x_context = self.concatenate_context(x)
        new_model = self.change_model_input_size()

        return x_context


# def caviator(model, embedding_size, key):
#     # Creates a new model with an additional embedding layer
#     # to be used for the context
#     context_params = jnp.zeros(embedding_size)

#     def new_model(x):
#         x = jnp.concatenate([x, context_params.reshape((x.shape[0],))],
#                             axis=1)

#         print("New shape:", x.shape)
#         # Modify the first layer to accept the new input size
#         where = lambda m: m.layers[0]
#         first_layer = model.layers[0]

#         new_first_layer = eqx.nn.Linear(in_features=x.shape[1],
#                                         out_features=first_layer.out_features,
#                                         key=key)

#         n_model = eqx.tree_at(where, model, new_first_layer)
#         print("New model in_size:", n_model)
#         return n_model(x)

#     return new_model

if __name__ == "__main__":
    key = jr.PRNGKey(0)
    in_size = 2
    embedding_size = 10
    model = eqx.nn.MLP(in_size=in_size,
                       out_size=1,
                       width_size=10,
                       depth=2,
                       key=key)

    cavia_model = CAVIAModel(base_model=model, embedding_size=embedding_size)

    x = jnp.ones((in_size, ))
    print(model(x))
    print(cavia_model(x))
