import jax
import jax.numpy as jnp
import numpy as np
import jax.random as jr

jax.config.update("jax_enable_x64", True)
import equinox as eqx
from typing import Callable
import optax

import metatopia as mtp
import metatopia.utils as mtpu
import equinox.internal as eqxi


def get_model_weights(model: eqx.Module):
    # Extract target_output model weights
    is_linear = lambda x: isinstance(x, eqx.nn.Linear)
    get_weights = lambda m: [
        x.weight for x in jax.tree_util.tree_leaves(m, is_leaf=is_linear)
        if is_linear(x)
    ]
    weights = get_weights(model)
    return weights, get_weights


def weight_info(weights):
    weight_sizes = [w.size for w in weights]
    weight_shapes = [w.shape for w in weights]
    split_idx = np.cumsum(np.array(weight_sizes)[:-1])
    return weight_sizes, weight_shapes, split_idx


def replace_model_weights(target_net: eqx.Module, hyper_net: eqx.Module,
                          z: jnp.ndarray):

    weights, get_weights = get_model_weights(target_net)
    weight_sizes, weight_shapes, split_idx = weight_info(weights)

    new_weights_flat = jax.vmap(hyper_net)(z).ravel()

    new_weights_split = jnp.split(new_weights_flat, split_idx)
    new_weights = jax.tree.unflatten(jax.tree_util.tree_structure(weights),
                                     new_weights_split)

    new_weights = [w.reshape(s) for w, s in zip(new_weights, weight_shapes)]

    new_target_net = eqx.tree_at(get_weights, target_net, new_weights)

    return new_target_net


# Example training data
def main():
    key = jr.PRNGKey(0)
    t_key, h_key = jr.split(key)
    target_net = mtp.models.get_nif_model(
        in_features=2,
        hidden_features=256,
        out_features=1,
        num_resnet_blocks=2,
        num_layers_per_block=2,
        outermost_linear=False,
        key=t_key,
        omega_0=5.0,
    )

    weights, get_weights = get_model_weights(target_net)
    weight_sizes, weight_shapes, split_idx = weight_info(weights)

    # Define the hyper_network
    hyper_net = eqx.nn.MLP(in_size=1,
                           out_size=sum(weight_sizes),
                           width_size=256,
                           depth=4,
                           key=h_key)

    # Example input and target_output
    N = 64
    domain_shape = (N, N)

    x = mtpu.get_grid_coords(domain_shape)


    domain_shape = (64, 64)  # Desired image dimensions

    def create_concentric_circles(height, width, num_circles):
        # Create an array to hold the concentric circles pattern
        y, x = np.ogrid[:height, :width]
        center_y, center_x = height // 2, width // 2
        radius = min(center_y, center_x)  # Maximum radius of the circles

        # Generate distances from the center
        distance_from_center = np.sqrt((y - center_y)**2 + (x - center_x)**2)

        # Normalize distances and create circle bands
        max_distance = np.max(distance_from_center)
        circle_bands = (distance_from_center / max_distance * num_circles).astype(int) % 2

        return circle_bands
    
    num_circles = 4
    circles_pattern = create_concentric_circles(domain_shape[0], domain_shape[1], num_circles)


    # Convert to a JAX numpy array
    y = jnp.array(circles_pattern)
    z = jnp.array([[1.0]])

    # Training setup
    learning_rate = 1e-4
    opt = optax.adam(learning_rate)

    h_params, h_static = eqx.partition(hyper_net, eqx.is_inexact_array)
    opt_state = opt.init(h_params)

    # # Training loop
    num_epochs = 1_000

    # Define a simple loss function
    def compute_loss(h_params, h_static, target_net, x, y, z, domain_shape):
        hyper_net = eqx.combine(h_params, h_static)
        new_target_net = replace_model_weights(target_net, hyper_net, z)
        y_pred = jax.vmap(new_target_net)(x)
        y_pred = y_pred.reshape(domain_shape)
        loss = jnp.mean((y_pred - y)**2)
        return loss

    # Training step function
    @eqx.filter_jit
    def train_step(h_params, h_static, target_net, opt_state, x, y, z,
                   domain_shape):
        loss, grads = eqx.filter_value_and_grad(compute_loss)(h_params,
                                                              h_static,
                                                              target_net, x, y,
                                                              z, domain_shape)

        updates, opt_state = opt.update(grads, opt_state)
        h_params = eqx.apply_updates(h_params, updates)
        return h_params, opt_state, loss

    def carry_fn(carry, _):
        h_params, opt_state = carry
        h_params, opt_state, loss = train_step(h_params, h_static, target_net,
                                               opt_state, x, y, z,
                                               domain_shape)
        jax.debug.print("Loss: {x}", x=loss)

        return (h_params, opt_state), loss

    (h_params, _), losses = eqxi.scan(carry_fn, (h_params, opt_state),
                                      None,
                                      length=num_epochs,
                                      kind='lax')
    hyper_net = eqx.combine(h_params, h_static)

    # for epoch in range(num_epochs):
    #     hyper_net, opt_state, loss = train_step(hyper_net, target_net, opt,
    #                                             opt_state, x, y, z,
    #                                             domain_shape)
    #     if epoch % 100 == 0:
    #         print(f"Epoch {epoch}, Loss: {loss}")

    # Final outputs
    new_target_net = replace_model_weights(target_net, hyper_net, z)
    final_output = jax.vmap(new_target_net)(x)
    final_output = final_output.reshape(domain_shape)

    # Plot the target and final output side by side
    import matplotlib.pyplot as plt
    fig, axs = plt.subplots(1, 2, figsize=(10, 5))
    axs[0].imshow(y, cmap='viridis', vmin=-1, vmax=1)
    axs[0].set_title("Target")
    axs[1].imshow(final_output, cmap='viridis', vmin=-1, vmax=1)
    axs[1].set_title("Final Output")
    plt.show()

    # Plot losses as well
    plt.plot(losses)
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title("Training Loss")
    plt.show()

    print(f"Final output: {final_output}")


if __name__ == "__main__":
    main()
