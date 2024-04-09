import jax.random as jr
import jax.numpy as jnp
import jax

import seaborn as sns
import matplotlib.pyplot as plt
from functools import partial

@partial(jax.jit, static_argnums=(0))
def random_nodes(n_samples: int, p_edge: float, min_distance: int, key: jr.PRNGKey):
    """
    Randomly sample n_nodes. min_distance is used to prevent sampling
    points that are too close to each other - we do this by sampling
    from a sparsified grid. 
    """
    Nx, Ny = 64, 64

    # Create a grid of node coordinates
    coords = jnp.meshgrid(jnp.arange(Nx + 1),
                          jnp.arange(Ny + 1),
                          indexing='xy')
    coords = jnp.stack(coords, axis=-1)
    coords = coords.reshape(-1, 2)

    def on_boundary(x):
        # Return true if the point is on the boundary
        on_x = jnp.isin(x[0], jnp.array([0, Nx]))
        on_y = jnp.isin(x[1], jnp.array([0, Ny]))
        return jnp.logical_or(on_x, on_y)

    def is_close(coords, points):
        diffs = coords[:, None, :] - points[None, :, :]
        close_mask = jnp.sum(diffs ** 2, axis=-1) < min_distance ** 2
        close_any = jnp.any(close_mask, axis=1)
        return close_any

    boundary_fn = jax.vmap(on_boundary)

    # Initial probabilty distribution
    p = jnp.where(boundary_fn(coords), p_edge, 1.0)

    # Normalize the probabilities
    p = p / jnp.sum(p)

    def scan_fn(carry, xs):
        key, p = carry
        key, subkey = jr.split(key)

        new_point = jr.choice(key=key,
                              a=coords,
                              shape=(1, ),
                              p=p,
                              replace=False)
        
        mask = jnp.where(is_close(coords, new_point), 0.0, 1.0)
        p = p * mask
        p = p / jnp.sum(p)

        return (key, p), new_point

    _, sampled_nodes = jax.lax.scan(scan_fn,
                                    init=(key, p),
                                    xs=None,
                                    length=n_samples)

    return sampled_nodes.reshape(-1, 2)

def plot_sampled_nodes(sampled_nodes_sets):
    plt.figure(figsize=(8, 8))
    ax = plt.gca()  # Get the current Axes instance on the current figure matching the given keyword args, or create one.
    
    
    # Set major ticks for every grid element
    ax.set_xticks(range(0, 65, 1))  # Adjust the step as needed for your grid size
    ax.set_yticks(range(0, 65, 1))

    # Hide the ticks
    ax.tick_params(axis='both', which='both', length=0)
    ax.set_xticklabels([])
    ax.set_yticklabels([])

    ax.grid(True, which='major', color='gray', linestyle='-', linewidth=0.5, zorder=0)
    ax.set_facecolor('white')  # This is usually the default

    # Set the limits of the x and y axes to match your domain size
    ax.set_xlim([0, 64])
    ax.set_ylim([0, 64])
    
    # Get a contrasting colormap
    num_sets = len(sampled_nodes_sets)
    palette = sns.color_palette("hsv", num_sets)
    
    for i, nodes in enumerate(sampled_nodes_sets):
        plt.scatter(nodes[:, 0], nodes[:, 1], color=palette[i], edgecolors='black', s=50, label=f'Set {i+1}', zorder=1)
    
    # plt.legend(title='Sampled Nodes Sets')
    plt.show()






if __name__ == "__main__":
   

    min_distance = 30
    n_sets = 5
    key = jr.PRNGKey(0)
    keys = jr.split(key, n_sets)

    sampled_node_sets = jax.vmap(random_nodes, in_axes=(None, None, None, 0))(3, 10.0, min_distance, keys)
    print(sampled_node_sets)

    # # sampled_node_sets = [random_nodes(3, 10.0,min_distance, jr.PRNGKey(i)) for i in range(n_sets)]
    plot_sampled_nodes(sampled_node_sets)
    
    # Plot the sampled nod
