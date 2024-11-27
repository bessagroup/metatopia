from pathlib import Path

import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.animation as animation
import matplotlib.pyplot as plt
import metatopia as mtp
from metatopia.utils import plot_meta_losses


MM = 0.0393701  # millimeter in inches (1 mm = 0.0393701 in)

FIGWIDTH_2 = 180 * MM
FIGWIDTH_1 = 80 * MM
FIGWIDTH_3 = 50 * MM

SMALL_FIGURE = (FIGWIDTH_1, FIGWIDTH_1)
LARGE_FIGURE = (FIGWIDTH_2, (10.0 / 16.0) * FIGWIDTH_2)
TINY_FIGURE = (FIGWIDTH_3, FIGWIDTH_3)

DPI = 300


# Matplotlib settings
mpl.rcdefaults()

mpl.rcParams["font.size"] = 7
mpl.rcParams["axes.labelsize"] = 7
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial"]


def create_topology_animation(
    rhos_mtl,
    losses_mtl,
    rhos_std,
    losses_std,
    meta_losses,
    domain_shape,
    save_path,
):
    """
    Create an animation of topology optimization progress.

    Args:
        rhos: Array containing the density field at each iteration
        losses: Array containing the compliance values at each iteration
        domain_shape: Tuple of (height, width) for reshaping the density field
        save_path: Directory to save the animation and final design
        save_name: Name of the animation file (default: 'optimization_trajectories.gif')
    """
    n_steps = len(rhos_mtl)
    save_path = Path(save_path)
    save_path.mkdir(parents=True, exist_ok=True)

    plot_settings = {
        "vmin": 0.0,
        "vmax": 1.0,
        "cmap": "Grays",
    }

    # Colors for meta-learned and standard approaches
    color_mtl = "#002488"  # Navy
    color_std = "#FFC000"  # Yellow

    # Create figure with constrained layout
    fig = plt.figure(figsize=SMALL_FIGURE, constrained_layout=True)
    gs = fig.add_gridspec(2, 2, width_ratios=[1, 1])

    ax1 = fig.add_subplot(gs[1, 0])
    ax2 = fig.add_subplot(gs[1, 1])
    ax3 = fig.add_subplot(gs[0, :])

    # Setup design plots
    for ax, title, color in [
        (ax1, "Meta-learned design", color_mtl),
        (ax2, "Standard design", color_std),
    ]:
        ax.set_xticks([])
        ax.set_yticks([])
        for spine in ax.spines.values():
            spine.set_color(color)
            spine.set_linewidth(2)
        ax.set_title(title, color=color, pad=10, weight="bold")

    # Setup convergence plot
    ax3.set_xlim(0, n_steps - 1)
    ax3.set_ylim(
        min(jnp.min(losses_mtl), jnp.min(losses_std)),
        max(jnp.max(losses_mtl), jnp.max(losses_std)),
    )
    (line_mtl,) = ax3.plot(
        [],
        [],
        color=color_mtl,
        linewidth=2.0,
        label="Meta-learned",
    )
    (line_std,) = ax3.plot(
        [], [], color=color_std, linewidth=2.0, label="Standard"
    )
    ax3.legend(
        loc="upper right",
    )
    ax3.tick_params(
        axis="both",
        which="major",
    )
    ax3.grid(True, alpha=0.3)
    ax3.set_xlabel(
        "Iteration",
    )
    ax3.set_ylabel(
        "Compliance",
    )
    ax3.set_title("Convergence", pad=10, weight="bold")

    def animate(i):
        # Update meta-learned design
        ax1.clear()
        im_mtl = ax1.imshow(rhos_mtl[i].reshape(domain_shape), **plot_settings)
        ax1.set_xticks([])
        ax1.set_yticks([])
        for spine in ax1.spines.values():
            spine.set_color(color_mtl)
            spine.set_linewidth(2)
        ax1.set_title(
            "Meta-learned design",
            color=color_mtl,
            pad=10,
            weight="bold",
        )

        # Update standard design
        ax2.clear()
        im_std = ax2.imshow(rhos_std[i].reshape(domain_shape), **plot_settings)
        ax2.set_xticks([])
        ax2.set_yticks([])
        for spine in ax2.spines.values():
            spine.set_color(color_std)
            spine.set_linewidth(2)
        ax2.set_title(
            "Standard design",
            color=color_std,
            pad=10,
            weight="bold",
        )

        # Update convergence plots
        xdata = range(i + 1)
        line_mtl.set_data(xdata, losses_mtl[: i + 1])
        line_std.set_data(xdata, losses_std[: i + 1])

        return [im_mtl, im_std, line_mtl, line_std]

    anim = animation.FuncAnimation(
        fig, animate, frames=n_steps, interval=50, blit=True
    )
    anim.save(save_path / "comparison.gif", writer="pillow", dpi=DPI)
    plt.close()

    # Save final topologies side by side
    fig, (ax1, ax2) = plt.subplots(
        2, 1, figsize=SMALL_FIGURE, constrained_layout=True
    )
    ax1.imshow(rhos_mtl[-1].reshape(domain_shape), **plot_settings)
    ax1.set_title(
        "Meta-learned Design",
        color=color_mtl,
        pad=10,
        weight="bold",
    )
    ax1.set_xticks([])
    ax1.set_yticks([])
    for spine in ax1.spines.values():
        spine.set_color(color_mtl)
        spine.set_linewidth(2)

    ax2.imshow(rhos_std[-1].reshape(domain_shape), **plot_settings)
    ax2.set_title(
        "Standard Design",
        color=color_std,
        pad=10,
        weight="bold",
    )
    ax2.set_xticks([])
    ax2.set_yticks([])
    for spine in ax2.spines.values():
        spine.set_color(color_std)
        spine.set_linewidth(2)

    plt.savefig(save_path / "final_designs_comparison.png", dpi=DPI)
    plt.close()

    # Create a plot of meta-losses
    plot_meta_losses(
        meta_losses,
        window_size=10,
        save_path=save_path,
        save_name="meta_losses",
        clip_upper_bound=True,
    )

    mtp.logger.info(
        f"Saved comparison animation and final designs to {save_path}"
    )
