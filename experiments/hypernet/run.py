import equinox as eqx
import equinox.internal as eqxi
import jax
import jax.numpy as jnp
import jax.random as jr
import jax.tree as jt
import metatopia as mtp
import optax
import PIL.Image as pil
from jaxtyping import PyTree


jax.config.update("jax_enable_x64", True)


def main():
    key = jr.PRNGKey(0)
    t_key, h_key = jr.split(key)

    target_net = mtp.models.get_siren_residual_model(
        in_features=2,
        hidden_features=256,
        out_features=1,
        num_resnet_blocks=2,
        num_layers_per_block=2,
        outermost_linear=False,
        key=t_key,
        omega_0=60.0,
    )

    hyper_siren = mtp.models.get_hypernet_model(
        target_net=target_net,
        hyper_mlp_width=256,
        hyper_mlp_depth=1,
        embedding_dim=64,
        key=h_key,
        in_features_target_net=2,
    )

    # Example input and target_output
    domain_shape = (64, 64)  # Desired image dimensions
    x = mtp.utils.get_grid_coords(domain_shape)

    def _get_image(path: str, shape: tuple):
        img = pil.open(path).convert("L")
        img = jnp.array(img, dtype=jnp.float32) / 255.0
        img = jax.image.resize(img, shape, method="lanczos3")
        return (img - 0.5) / 0.5

    # Convert to a JAX numpy array
    y = _get_image(
        "./experiments/hypernet/assets/tojax_logo_small.png", domain_shape
    )

    base_filter = jt.map(lambda _: False, hyper_siren)
    hyper_filter = jt.map(eqx.is_array, hyper_siren.hyper_net)
    context_filter = eqx.tree_at(
        lambda tree: tree.hyper_net, base_filter, hyper_filter
    )
    # context_filter = eqx.tree_at(
    #     lambda tree: (tree.hyper_net.layers, tree.context_params),
    #     base_filter,
    #     replace=(True, True),
    # )

    # context_filter = eqx.tree_at(
    #     lambda tree: tree.hyper_net,
    #     base_filter,
    #     replace=True,
    # )

    params, static = eqx.partition(hyper_siren, context_filter)
    # print(params)

    learning_rate = 1e-5
    opt = optax.adam(learning_rate)
    opt_state = opt.init(params)

    # # Training loop
    num_epochs = 1_000

    # Define a simple loss function
    @eqx.filter_jit(donate="all")
    def compute_loss(params, static, sample):
        hyper_net = eqx.combine(params, static)
        y_pred = eqx.filter_vmap(hyper_net)(x)
        y_pred = y_pred.reshape(domain_shape)
        y = sample

        img_loss = (
            1
            / (domain_shape[0] * domain_shape[1])
            * jnp.sum((y_pred - y) ** 2)
        )

        # latent_loss = 1e-1 * jnp.mean(params.context_params**2)
        # reg = 1e2 * jnp.mean(new_weights_flat**2)
        loss = img_loss
        return loss

    def train_step(params, static, y, opt_state):
        loss, grads = eqx.filter_value_and_grad(compute_loss)(
            params, static, y
        )

        # jax.debug.print("grads: {x}", x=grads)

        updates, opt_state = opt.update(grads, opt_state)
        params = eqx.apply_updates(params, updates)
        return params, opt_state, loss

    def verbose_print(n_step, loss, num_epochs):
        if n_step % 100 == 0 or n_step == 1 or n_step == num_epochs:
            mtp.logger.info(f"Step: {n_step:<5}\tLoss: {loss:.4f}")

    def carry_fn(carry, _):
        params, opt_state, n_step = carry
        params, opt_state, loss = train_step(params, static, y, opt_state)

        jax.debug.callback(verbose_print, n_step, loss, num_epochs)

        return (params, opt_state, n_step + 1), loss

    (final_params, *_), losses = eqxi.scan(
        carry_fn,
        (params, opt_state, jnp.array(1)),
        jnp.arange(num_epochs),
        kind="lax",
    )

    final_model = eqx.combine(final_params, static)

    print("Final context:", final_params.context_params)

    # Final outputs
    final_output = eqx.filter_vmap(final_model)(x)
    final_output = final_output.reshape(domain_shape)

    # Plot the final hyperparameter embedding
    import matplotlib.pyplot as plt

    # Plot the target and final output side by side
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(y, cmap="viridis", vmin=-1, vmax=1)
    axs[0].set_title("Target")
    axs[1].imshow(final_output, cmap="viridis", vmin=-1, vmax=1)
    axs[1].set_title("Final Output")
    plt.show()

    # Plot losses
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.show()


if __name__ == "__main__":
    main()
