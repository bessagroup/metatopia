import jax
import jax.numpy as jnp
import jax.random as jr
import metatopia as mtp
import optax

import equinox as eqx

if __name__ == "__main__":
    in_size = 2
    siren = mtp.models.Siren(in_features=in_size,
                             hidden_features=20,
                             hidden_layers=3,
                             out_features=1,
                             concatenate_context=True,
                             embedding_dim=100,
                             outermost_linear=True,
                             key=jr.PRNGKey(0))
    
    x = jnp.ones(shape=(in_size, ))

    # Step 2
    filter_spec = jax.tree_util.tree_map(lambda _: False, siren)
    filter_spec = eqx.tree_at(
        lambda tree: tree.context_params,
        filter_spec,
        replace=True,
    )
    learning_rate = 1e-4
    opt = optax.adam(learning_rate=learning_rate)
    opt_state = opt.init(siren)

    def loss(diff_model, static_model, x, y):
        model = eqx.combine(diff_model, static_model)
        pred_y = model(x)
        return jnp.mean((y - pred_y)**2)

    @eqx.filter_jit
    def make_step(model, x, y, opt_state):
        diff_model, static_model = eqx.partition(model, filter_spec)
        grads = eqx.filter_grad(loss)(diff_model, static_model, x, y)
        updates, opt_state = opt.update(grads, opt_state)
        model = eqx.apply_updates(model, updates)
        return model, opt_state

    y = 2.0

    for i in range(10_000):
        diff_model, static_model = eqx.partition(siren, filter_spec)
        
        if i % 100 == 0:
            loss_value = eqx.filter_jit(loss)(diff_model, static_model, x, y)
            print(f"Step: {i}, Loss: {loss_value:.4e}, Output: {siren(x)}")
        siren, opt_state = make_step(siren, x, 2.0, opt_state)

