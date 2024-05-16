import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator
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


def plot_meta_losses(meta_losses, window_size=10):
    # Only plot the moving average if meta_losses exceed the window size
    plt.figure(figsize=(8, 5))

    # Adjust the x-axis values to start from 1 instead of 0
    plt.plot(meta_losses, label="Meta-losses", linewidth=1, alpha=0.5)

    if len(meta_losses) >= 2 * window_size:

        def _moving_avg(data, window_size):
            return np.convolve(data,
                               np.ones(window_size) / window_size,
                               mode='valid')

        # Calculate moving average
        ma_values = _moving_avg(meta_losses, window_size)
        ma_values = np.concatenate(([np.nan] * (window_size - 1), ma_values))

        plt.plot(ma_values,
                 label=f"Moving average (window size: {window_size})",
                 linewidth=2)

    # Set the limits for the x-axis to display from 1 to the number of iterations
    # plt.xlim(0, len(meta_losses))
    plt.ylim(0, 1.1 * np.max(meta_losses))
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))

    plt.title("Evolution of meta-losses", fontsize=14)
    plt.xlabel("Outer loop iteration")
    plt.ylabel("Meta-loss")
    plt.legend()
    plt.show()


def plot_compliance_comparison(meta_results, standard_results, n_plots=None):
    batch_size = len(meta_results.compliance)
    colors = sns.color_palette()

    iters = np.arange(0, meta_results.compliance.shape[1])

    for i in range(batch_size if n_plots is None else n_plots):

        plt.semilogy(
            iters,
            meta_results.compliance[i],
            label=f"Meta {i}",
            linewidth=2,
            color=colors[i],
        )
        plt.semilogy(iters,
                     standard_results.compliance[i],
                     label=f"Standard {i}",
                     linestyle="--",
                     linewidth=1.5,
                     color=colors[i])

    plt.title("Log compliance on validation task", fontsize=14)
    plt.xlabel("Inner loop iteration")
    plt.ylabel("Log compliance")
    plt.gca().xaxis.set_major_locator(MaxNLocator(integer=True))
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
                            validation_batch=None,
                            n_plots=None):

    n_plots = batch_size if n_plots is None else n_plots
    cmap = sns.color_palette("Grays", as_cmap=True)

    assert len(designs_standard) == len(
        designs_meta), "The two design arrays must have the same length."

    designs = jnp.concatenate(
        [designs_standard[:n_plots], designs_meta[:n_plots]], axis=0)

    if compliances_meta is not None and compliances_standard is not None:
        compliances = jnp.concatenate(
            [compliances_standard[:n_plots], compliances_meta[:n_plots]],
            axis=0)

    da = convert_to_xarray(designs)
    g = da.plot(x='x',
                y='y',
                col='design',
                col_wrap=n_plots,
                vmin=0,
                vmax=1,
                cmap=cmap,
                add_colorbar=True,
                zorder=1)

    for i, ax in enumerate(g.axs.flat):
        # Automatically expand limits with margins
        # if validation_batch:
        #     # Extract points for this subplot, assuming each sublist corresponds to a plot
        #     xy_nodes = validation_batch.xy_nodes[i % batch_size].reshape(-1, 2)
        #     load_nodes = validation_batch.load_nodes[i % batch_size].reshape(
        #         -1, 2)
        #     # load_angles = validation_batch.load_angles[i % batch_size].reshape(
        #     #     -1, 1)
        #     colors = sns.color_palette()
        #     ax.scatter(xy_nodes[:, 1] - 0.5,
        #                xy_nodes[:, 0] - 0.5,
        #                color=colors[0],
        #                edgecolors='black',
        #                s=50,
        #                clip_on=False,
        #                zorder=3)

        #     # X, Y = load_nodes[:, 1], load_nodes[:, 0]
        #     # U = np.cos(load_angles)
        #     # V = np.sin(load_angles)

        #     ax.scatter(load_nodes[:, 1] - 0.5,
        #                load_nodes[:, 0] - 0.5,
        #                color=colors[1],
        #                edgecolors='black',
        #                s=50,
        #                clip_on=False,
        #                zorder=3)
        # ax.quiver(X,
        #           Y,
        #           U,
        #           V,
        #           angles='uv',
        #           width=0.01,
        #           scale=10.0,
        #           color='red',
        #           edgecolor='black',
        #           clip_on=False)

        if compliances_meta is not None and compliances_standard is not None:
            ax.set_title(
                f"Task {i % n_plots}, compliance: {compliances[i]: .4} ",
                fontsize=8,
                fontweight='bold')
        ax.set_ylabel("Standard" if i == 0 else "Meta" if i == n_plots else "",
                      fontsize=8,
                      fontweight='bold')
        ax.set_xlabel("")
    plt.show()
