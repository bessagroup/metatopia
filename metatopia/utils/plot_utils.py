import matplotlib.pyplot as plt
import numpy as np

import seaborn as sns
import pandas as pd
import metatopia as mtp
import xarray as xr
import jax.numpy as jnp

sns.set_style("ticks")
sns.set_context("paper")
sns.set_palette("Dark2")


def plot_sinusoid_validation(X,
                             Ys,
                             Ys0,
                             amp,
                             phase,
                             data,
                             labels,
                             inner_steps,
                             inner_steps_val,
                             n_plots=2,
                             algo_name="MAML"):
    fig, ax = plt.subplots(n_plots, 1, figsize=(8, 6))
    sines = lambda x, amp, phase: amp * np.sin(x + phase)

    for id, (Y, Y0) in enumerate(zip(Ys, Ys0)):
        ax[id].set_title(f"task #{id + 1}", fontsize=9)
        ax[id].plot(X, Y, label=f"{algo_name}", linewidth=2)
        ax[id].plot(X, Y0, label=f"Standard", linewidth=2)
        ax[id].plot(
            X,
            sines(X, amp[id], phase[id]),
            linestyle="--",
            color="k",
            label="Ground Truth",
            linewidth=1,
        )
        ax[id].scatter(
            data[id],
            labels[id],
            color="k",
            s=50,
            label="Observations",
            zorder=3,
        )
        ax[id].set_xlim(-5.0, 5.0)
        ax[id].set_ylim(X.min(), 1.5 * X.max())
        ax[id].legend(framealpha=0.5, fontsize=8)
        if id == n_plots - 1:
            break

    fig.suptitle(
        f"Model fit - {algo_name} vs. standard initialisation ($m=${inner_steps}, $m'=${inner_steps_val})",
        fontsize=14)
    plt.tight_layout()
    plt.show()


def plot_meta_losses(meta_losses, window_size=20):
    # Only plot the moving average if meta_losses exceed the window size
    plt.figure(figsize=(8, 5))
    plt.plot(meta_losses, label="Meta-losses", linewidth=1, alpha=0.5)
    if len(meta_losses) >= 2 * window_size:
        # Calculate moving average
        moving_avg = np.convolve(meta_losses,
                                 np.ones(window_size) / window_size,
                                 mode='valid')

        plt.plot(np.arange(window_size - 1, len(meta_losses)),
                 moving_avg,
                 label=f"Moving average (window size: {window_size})",
                 linewidth=2)
    plt.xlim(0, len(meta_losses))
    plt.title("Evolution of meta-losses", fontsize=14)
    plt.xlabel("Outer loop iteration")
    plt.ylabel("Meta-loss")
    plt.legend()
    plt.show()


def plot_design(design):
    cmap = sns.color_palette("Grays", as_cmap=True)
    fig, ax = plt.subplots(1, figsize=(6, 6))
    g = sns.heatmap(design, ax=ax, square=True, cmap=cmap, vmin=0, vmax=1)
    ax.tick_params(left=False, bottom=False)
    g.set_xticklabels([])
    g.set_yticklabels([])
    ax.set_title("Generated Design")
    plt.show()


def convert_to_xarray(designs):
    # Create a DataArray with the designs
    da = xr.DataArray(designs,
                      dims=['design', 'x', 'y'],
                      coords={
                          'design': range(designs.shape[0]),
                          'x': range(designs.shape[1]),
                          'y': range(designs.shape[2])
                      })
    return da


def plot_designs(designs):
    cmap = sns.color_palette("Grays", as_cmap=True)
    batch_size, Nx, Ny = designs.shape
    da = convert_to_xarray(designs)
    g = da.plot(x='x',
                y='y',
                col='design',
                vmin=0,
                vmax=1,
                col_wrap=batch_size,
                cmap=cmap,
                add_colorbar=True)
    for i, ax in enumerate(g.axs.flat):
        # ax.set_aspect('equal')
        ax.set_title(f"Task {i}")
        ax.set_ylabel("")
        ax.set_xlabel("")

    plt.show()


def plot_validation_designs(designs_standard,
                            designs_meta,
                            compliances_standard=None,
                            compliances_meta=None,
                            validation_batch=None):

    cmap = sns.color_palette("Grays", as_cmap=True)
    assert len(designs_standard) == len(
        designs_meta), "The two design arrays must have the same length."
    batch_size = len(designs_standard)
    designs = jnp.concatenate([designs_standard, designs_meta], axis=0)

    if compliances_meta is not None and compliances_standard is not None:
        compliances = jnp.concatenate([compliances_standard, compliances_meta],
                                      axis=0)

    da = convert_to_xarray(designs)
    g = da.plot(x='x',
                y='y',
                col='design',
                col_wrap=batch_size,
                vmin=0,
                vmax=1,
                cmap=cmap,
                add_colorbar=True)

    for i, ax in enumerate(g.axs.flat):
        # Automatically expand limits with margins
        if validation_batch:
            # Extract points for this subplot, assuming each sublist corresponds to a plot
            points = validation_batch.sampled_nodes[i % batch_size]
            points = points.reshape(-1, 2)
            ax.scatter(points[:, 1], points[:, 0], color='red',
                       s=50)  # Plot them on top of the design

        if compliances_meta is not None and compliances_standard is not None:
            ax.set_title(
                f"Task {i % batch_size}, Compliance: {compliances[i]: .4f} ",
                fontsize=10,
                fontweight='bold')
        ax.set_ylabel(
            "Standard" if i == 0 else "Meta" if i == batch_size else "",
            fontsize=10,
            fontweight='bold')
        ax.set_xlabel("")

    plt.show()
