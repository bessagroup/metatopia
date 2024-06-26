import jax
import jax.numpy as jnp
import jax.random as jr
import metatopia as mtp
from metatopia.models import HyperMLP


jax.config.update("jax_enable_x64", True)

def main():
    key = jr.PRNGKey(0)
    t_key, h_key = jr.split(key)

    target_net = mtp.models.get_siren_residual_model(
        in_features=2,
        hidden_features=256,
        out_features=1,
        num_resnet_blocks=1,
        num_layers_per_block=3,
        outermost_linear=False,
        key=t_key,
        omega_0=30.0,
    )

    hyper_siren = HyperMLP(
        target_net=target_net,
        hyper_mlp_width=256,
        hyper_mlp_depth=5,
        embedding_dim=256,
        key=h_key,
    )

    # Call the model
    y = hyper_siren(jnp.ones((2,)))

    print(y)


if __name__ == "__main__":
    main()


# def param_info(params):
#     param_sizes = [p.size for p in params]
#     param_shapes = [p.shape for p in params]
#     split_idx = np.cumsum(np.array(param_sizes)[:-1])
#     return param_sizes, param_shapes, split_idx


# def prepare_model(
#     target_net: eqx.Module, hyper_net: eqx.Module, z: jnp.ndarray
# ):
#     weights, get_weights = get_model_weights(target_net)
#     weight_sizes, weight_shapes, split_idx = param_info(weights)

#     biases, get_biases = get_model_biases(target_net)
#     bias_sizes, bias_shapes, split_idx = param_info(biases)

#     new_params_flat = hyper_net(z).ravel()

#     new_weights_split = jnp.split(new_weights_flat, split_idx)
#     new_weights = jax.tree.unflatten(
#         jax.tree_util.tree_structure(weights), new_weights_split
#     )

#     new_weights = [w.reshape(s) for w, s in zip(new_weights, weight_shapes)]

#     new_target_net = eqx.tree_at(get_weights, target_net, new_weights)

#     return new_target_net, new_weights_flat


# Example training data
# key = jr.PRNGKey(0)
# t_key, h_key = jr.split(key)

# target_net = mtp.models.get_siren_residual_model(
#     in_features=2,
#     hidden_features=256,
#     out_features=1,
#     num_resnet_blocks=1,
#     num_layers_per_block=3,
#     outermost_linear=False,
#     key=t_key,
#     omega_0=30.0,
# )

# weights, get_weights = get_model_weights(target_net)
# weight_sizes, weight_shapes, split_idx = weight_info(weights)



# latent_size = 256

# # Define the hyper_network
# hyper_net = eqx.nn.MLP(
#     in_size=latent_size,
#     out_size=sum(weight_sizes),
#     width_size=256,
#     depth=4,
#     key=h_key,
# )

# # Initialize the hyper_network
# hyper_net = hypernet_init(
#     hyper_net, in_features_main_net=latent_size, key=h_key
# )

# class HyperNetLearnableInput(eqx.Module):
#     latent_params: jax.Array
#     hyper_net: eqx.Module

#     def __init__(self, hyper_net: eqx.Module, latent_size: int):
#         self.hyper_net = hyper_net
#         self.latent_params = jnp.zeros((latent_size,))

#     def __call__(self, z):
#         # z is a dummy input for consistency with the target network
#         return self.hyper_net(self.latent_params)

# # Example input and target_output
# domain_shape = (64, 64)  # Desired image dimensions
# x = mtpu.get_grid_coords(domain_shape)

# def _get_image(path: str, shape: tuple):
#     img = pil.open(path).convert("L")
#     img = jnp.array(img, dtype=jnp.float32) / 255.0
#     img = jax.image.resize(img, shape, method="lanczos3")
#     return (img - 0.5) / 0.5

# # Convert to a JAX numpy array
# y = _get_image(
#     "./experiments/hypernet/assets/tojax_logo_small.png", domain_shape
# )
# z = jnp.ones((latent_size,))

# # Training setup
# learning_rate = 5e-5
# opt = optax.adam(learning_rate)

# hyper_net_learnable = HyperNetLearnableInput(hyper_net, latent_size)
# learn_only_inputs = False

# if learn_only_inputs:
#     param_filter = jax.tree_util.tree_map(
#         lambda _: False, hyper_net_learnable
#     )
#     param_filter = eqx.tree_at(
#         lambda m: m.latent_params,
#         param_filter,
#         replace=True,
#     )
#     h_params, h_static = eqx.partition(hyper_net_learnable, param_filter)
# else:
#     # In the other case, we freeze the latent vector
#     param_filter = jax.tree_util.tree_map(
#         eqx.is_array, hyper_net_learnable
#     )
#     param_filter = eqx.tree_at(
#         lambda m: m.latent_params,
#         param_filter,
#         replace=False,
#     )
#     h_params, h_static = eqx.partition(hyper_net_learnable, eqx.is_array)

# opt_state = opt.init(h_params)

# # # Training loop
# num_epochs = 1_000

# # Define a simple loss function
# @eqx.filter_jit(donate="all")
# def compute_loss(h_params, h_static, target_net, x, y, z, domain_shape):
#     hyper_net = eqx.combine(h_params, h_static)
#     new_target_net, new_weights_flat = replace_model_weights(
#         target_net, hyper_net, z
#     )
#     y_pred = jax.vmap(new_target_net)(x)
#     y_pred = y_pred.reshape(domain_shape)

#     # Loss follows the formulation from the SIREN paper
#     img_loss = (
#         1
#         / (domain_shape[0] * domain_shape[1])
#         * jnp.sum((y_pred - y) ** 2)
#     )
#     # latent_loss = 1e-1 * jnp.mean(h_params.latent_params**2)
#     # reg = 1e2 * jnp.mean(new_weights_flat**2)
#     loss = img_loss

#     return loss

# def train_step(
#     h_params, h_static, target_net, opt_state, x, y, z, domain_shape
# ):
#     loss, grads = eqx.filter_value_and_grad(compute_loss)(
#         h_params, h_static, target_net, x, y, z, domain_shape
#     )

#     updates, opt_state = opt.update(grads, opt_state)
#     h_params = eqx.apply_updates(h_params, updates)
#     return h_params, opt_state, loss

# def verbose_print(n_step, loss, num_epochs):
#     if n_step % 500 == 0 or n_step == 1 or n_step == num_epochs:
#         mtp.logger.info(f"Step: {n_step:<5}\tLoss: {loss:.4f}")

# def carry_fn(carry, _):
#     h_params, opt_state, n_step = carry
#     h_params, opt_state, loss = train_step(
#         h_params, h_static, target_net, opt_state, x, y, z, domain_shape
#     )

#     jax.debug.callback(verbose_print, n_step, loss, num_epochs)

#     return (h_params, opt_state, n_step + 1), loss

# (h_params, *_), losses = jax.lax.scan(
#     carry_fn, (h_params, opt_state, jnp.array(1)), None, length=num_epochs
# )

# final_hyper_net = eqx.combine(h_params, h_static)

# # Final outputs
# new_target_net, _ = replace_model_weights(target_net, final_hyper_net, z)
# final_output = jax.vmap(new_target_net)(x)
# final_output = final_output.reshape(domain_shape)

# # Plot the final hyperparameter embedding
# import matplotlib.pyplot as plt

# # Plot the target and final output side by side

# fig, axs = plt.subplots(1, 2, figsize=(10, 5))
# axs[0].imshow(y, cmap="viridis", vmin=-1, vmax=1)
# axs[0].set_title("Target")
# axs[1].imshow(final_output, cmap="viridis", vmin=-1, vmax=1)
# axs[1].set_title("Final Output")
# plt.show()

# # Plot losses as well
# plt.plot(losses)
# plt.xlabel("Epoch")
# plt.ylabel("Loss")
# plt.title("Training Loss")
# plt.show()
