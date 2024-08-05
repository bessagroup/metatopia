import os

import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1 import make_axes_locatable
from typing import Literal

from pandas import DataFrame


MM = 0.0393701  # millimeter in inches (1 mm = 0.0393701 in)

FIGWIDTH_2 = 183 * MM
FIGWIDTH_1 = 89 * MM

SMALL_FIGURE = (FIGWIDTH_1, FIGWIDTH_1)
LARGE_FIGURE = (FIGWIDTH_2, (10.0 / 16.0) * FIGWIDTH_2)

DPI = 300


# Matplotlib settings
mpl.rcdefaults()

mpl.rcParams["font.size"] = 7
mpl.rcParams["axes.labelsize"] = 7
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7

mpl.rcParams["font.family"] = "sans-serif"
# mpl.rcParams["pdf.fonttype"] = 42

# Set line widths
mpl.rcParams["axes.linewidth"] = 0.5
mpl.rcParams["grid.linewidth"] = 0.5
mpl.rcParams["lines.linewidth"] = 1.0
mpl.rcParams["lines.markersize"] = 3

# Seaborn settings
palette = sns.color_palette("Dark2")
sns.set_palette(palette)


def save_figure(save_path, save_name):
    pdf_path = os.path.join(save_path, f"{save_name}.pdf")
    plt.savefig(pdf_path, transparent=True, dpi=DPI)
    png_path = os.path.join(save_path, f"{save_name}.png")
    plt.savefig(png_path, dpi=DPI)


def plot_meta_losses(
    meta_losses, window_size=100, save_path=None, save_name=None
):
    colors = sns.color_palette()
    fig, ax = plt.subplots(figsize=SMALL_FIGURE, layout="constrained")

    # Ensure meta_losses is at least a 2D array
    if meta_losses.ndim == 1:
        meta_losses = jnp.expand_dims(meta_losses, axis=0)

    n_iters = meta_losses.shape[1]

    def _moving_avg(data, window_size):
        return np.convolve(
            data, np.ones(window_size) / window_size, mode="valid"
        )

    for meta_loss, color in zip(meta_losses, colors):
        ax.plot(
            meta_loss,
            label="Meta-loss",
            linewidth=1,
            alpha=0.5,
            color=color,
        )

        if n_iters >= 2 * window_size:
            # Calculate moving average
            ma_values = _moving_avg(meta_loss, window_size)
            ma_values = np.concatenate(
                ([np.nan] * (window_size - 1), ma_values)
            )

            ax.plot(
                ma_values,
                label=f"Moving average (window size: {window_size})",
                linewidth=2,
                color=color,
            )

    ax.set_xlim(0, len(meta_loss) - 1)
    y_upper_bound = min(1.0, 1.1 * max(meta_loss))

    ax.set_ylim(0.0, y_upper_bound)
    ax.set_xlabel("Outer loop iteration")
    ax.set_ylabel("Meta-loss")

    fig.legend(loc="outside lower center", ncol=2, frameon=False)

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()


###############################################################################


def plot_performance_profiles(
    results_df: DataFrame,
    save_path=None,
    save_name=None,
):
    # Plot performance profiles
    fig, axs = plt.subplots(
        figsize=LARGE_FIGURE,
        nrows=1,
        ncols=2,
        subplot_kw=dict(box_aspect=1),
    )
    colors = sns.color_palette()

    titles = ["Steps to convergence", "Final loss"]

    for id, plotted_metric in enumerate(["steps", "loss"]):
        # Extract unique solvers and problems
        solvers = [
            col
            for col in results_df.columns
            if col.startswith(f"{plotted_metric}")
        ]

        best_metrics = results_df[solvers].min(axis=1)
        performance_ratios = results_df[solvers].div(best_metrics, axis=0)

        # Calculate unique tau values
        unique_taus = np.unique(performance_ratios.values)

        # Calculate the fraction of problems solved within each tau
        solver_taus = np.zeros((len(solvers), len(unique_taus)))

        for i, tau in enumerate(unique_taus):
            solver_taus[:, i] = (performance_ratios <= tau).mean(axis=0)

        for i, (solver, color) in enumerate(zip(solvers, colors)):

            is_std = "std" in solver
            axs[id].step(
                unique_taus,
                solver_taus[i, :],
                where="post",
                color=color,
                linewidth=1.5 if is_std else 2,
                linestyle="--" if is_std else "-",
                zorder=1 if is_std else 2,  # Meta should be on top
            )
            axs[id].set_title(titles[id], weight="bold")

        axs[id].set_xlim(1, unique_taus.max())
        axs[id].set_xlabel("Tolerance")
        axs[id].set_ylabel("Fraction of meta-test problems")
        axs[id].grid(True, zorder=0)

    # Custom legend
    handles = [
        Line2D([0], [0], color="gray", lw=2, label="Meta"),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            lw=1.5,
            label="Regular",
        ),
    ]

    # Create a color bar to indicate task numbers
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )

    plt.subplots_adjust(
        hspace=0.3, wspace=0.3, top=0.9, bottom=0.1, left=0.1, right=0.9
    )

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()


def plot_compliance_comparison(
    metrics_standard,  # multiple initialisations
    metrics_meta,
    adapted_state_std,
    adapted_state_meta,
    labels=None,
    save_path=None,
    save_name=None,
):
    n_plots = len(metrics_meta.compliance)

    fig, axs = plt.subplots(
        nrows=1,
        ncols=n_plots,
        subplot_kw=dict(box_aspect=1),
        sharey=True,
        squeeze=False,
        figsize=LARGE_FIGURE,
    )

    iters = np.arange(len(metrics_meta.compliance[0]))

    colors = sns.color_palette()

    steps_meta = adapted_state_meta.step

    for i, (ax, color) in enumerate(zip(axs.flat, colors)):

        iters_meta = np.arange(steps_meta[i] + 1)

        ax.plot(
            iters_meta,
            metrics_meta.compliance[i][: steps_meta[i] + 1],
            linewidth=2,
            color=color,
            zorder=4,
        )

        # Mark convergence points
        ax.scatter(
            steps_meta[i],
            metrics_meta.compliance[i][steps_meta[i]],
            color=color,
            zorder=5,
        )

        steps_standard = adapted_state_std.step
        iters_standard = np.arange(steps_standard[i] + 1)
        ax.plot(
            iters_standard,
            metrics_standard.compliance[i][: steps_standard[i] + 1],
            linestyle="--",
            linewidth=0.75,
            color=color,
            zorder=3,
        )

        ax.scatter(
            steps_standard[i],
            metrics_standard.compliance[i][steps_standard[i]],
            edgecolor=color,
            color="white",
            zorder=4,
        )

        ax.set_title(labels[i], weight="bold")

        ax.grid(True, zorder=0)

        # Formatting the axes
        ax.set_xlim(0, iters[-1])

        ax.set_yscale("log")
        ax.xaxis.set_major_formatter(plt.ScalarFormatter())
        ax.set_xlabel("Inner loop iteration")

    plt.subplots_adjust(
        hspace=0.3, wspace=0.3, top=0.9, bottom=0.1, left=0.1, right=0.9
    )

    axs[0, 0].set_ylabel("Log compliance")

    # Custom legend
    handles = [
        Line2D([0], [0], color="gray", lw=2, label="Meta"),
        Line2D(
            [0],
            [0],
            color="gray",
            linestyle="--",
            lw=0.75,
            label="Regular",
        ),
    ]

    # Create a color bar to indicate task numbers
    fig.legend(
        handles=handles,
        loc="outside lower center",
        ncol=2,
        frameon=False,
    )

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()


###############################################################################


def plot_test_designs(
    designs_standard,
    designs_meta,
    metrics_standard,
    metrics_meta,
    test_batch,
    labels=None,
    save_path=None,
    save_name=None,
):
    # Determine the number of plots from the input designs
    n_plots = len(designs_standard)

    # Default labels if none are provided
    if labels is None:
        labels = [f"Task\,{i+1}" for i in range(n_plots)]

    # Ensure labels are provided for both rows
    if len(labels) < n_plots:
        raise ValueError(
            "Number of labels must match the number of plots in each row."
        )

    # Extract and concatenate metrics
    if metrics_standard is not None:
        compliances_standard = metrics_standard.compliance
        volumes_standard = metrics_standard.volume

    if metrics_meta is not None:
        compliances_meta = metrics_meta.compliance
        volumes_meta = metrics_meta.volume

    if metrics_standard is not None and metrics_meta is not None:
        compliances = jnp.concatenate(
            [compliances_standard[:n_plots], compliances_meta[:n_plots]],
            axis=0,
        )
        volumes = jnp.concatenate(
            [volumes_standard[:n_plots], volumes_meta[:n_plots]], axis=0
        )
    else:
        compliances = jnp.zeros(2 * n_plots)
        volumes = np.zeros(2 * n_plots)

    compliance_improvement = (
        100 * (compliances_standard - compliances_meta) / compliances_standard
    )

    # Concatenate designs
    designs = jnp.concatenate(
        [designs_standard[:n_plots], designs_meta[:n_plots]], axis=0
    )

    # Concatenate forces and supports
    forces = jnp.concatenate([test_batch["forces"][:n_plots]] * 2, axis=0)
    normals = jnp.concatenate([test_batch["normals"][:n_plots]] * 2, axis=0)

    _, Ny, Nx = designs.shape
    x = np.arange(Nx + 1)
    y = np.arange(Ny + 1)

    fig, axs = plt.subplots(
        nrows=2,
        ncols=n_plots,
        figsize=LARGE_FIGURE,
        squeeze=False,
    )

    for i, ax in enumerate(axs.flat):
        cmap = mpl.cm.get_cmap("Dark2")
        colors = cmap.colors
        im = ax.pcolormesh(
            x,
            y,
            designs[i],
            antialiased=True,
            vmin=0,
            vmax=1,
            zorder=0,
            cmap="Greys",
            edgecolors="None",
        )

        # Set title
        if i < n_plots:
            ax.set_title(
                r"$\bf{"
                + labels[i]
                + r"}$"
                + f"\n$c=${compliances[i]:.2e}, $v=${volumes[i]:.2f}",
                pad=10,
                fontsize=7,
            )
        else:
            ax.set_title(
                f"$c=${compliances[i]:.2e}, $v=${volumes[i]:.2f}\n"
                f"improvement: {compliance_improvement[i-n_plots]:+.2f}%",
                pad=10,
                fontsize=7,
            )

        # Add forces using quiver
        force = forces[i]
        force_indices = np.argwhere(np.any(force != 0, axis=2))

        Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
        Fy = force[force_indices[:, 0], force_indices[:, 1], 1]
        
        base_Nx, base_Ny = 64, 64

        ax.scatter(
            force_indices[:, 0],
            force_indices[:, 1],
            linewidths=0,
            color=colors[1],
            label="Forces",
            zorder=2,
            clip_on=False,
        )

        # [NOTE] The scaling solution here is bit hacky
        ax.quiver(
            force_indices[:, 0],
            force_indices[:, 1],
            Fx,
            Fy,
            angles="xy",
            scale_units="xy",
            scale=0.15 * (base_Nx / Nx),
            color=colors[1],
            linewidths=0,
            width=0.010,
            zorder=2,
            clip_on=False,
        )

        # Add supports as scatter points
        support = normals[i]
        x_support_indices = np.argwhere((support[:, :, 0] != 0))
        y_support_indices = np.argwhere((support[:, :, 1] != 0))

        ax.scatter(
            x_support_indices[:, 0],
            x_support_indices[:, 1],
            marker=6,
            s=30,
            linewidths=0,
            color=colors[0],
            label="X supports",
            zorder=2,
            clip_on=False,
        )

        ax.scatter(
            y_support_indices[:, 0],
            y_support_indices[:, 1],
            linewidths=0,
            marker=5,
            s=30,
            color=colors[3],
            label="Y supports",
            zorder=2,
            clip_on=False,
        )

        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.set_xticks([])

        ax.set_axisbelow(True)

        for k, spine in ax.spines.items():
            spine.set_zorder(0)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))

    axs[0, 0].set_ylabel("Regular", weight="bold", labelpad=10)
    axs[1, 0].set_ylabel("Meta", weight="bold", labelpad=10)

    plt.subplots_adjust(
        hspace=0.3, wspace=0.3, top=0.9, bottom=0.1, left=0.1, right=0.9
    )

    fig.legend(
        by_label.values(),
        by_label.keys(),
        loc="outside lower center",
        ncol=4,
        frameon=False,
    )

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()

# def plot_test_design(design, problem):
#     fig, ax = plt.subplots(1, 1, figsize=SMALL_FIGURE)

#     design = design.squeeze()

#     Ny, Nx = design.shape
#     x = np.arange(Nx + 1)
#     y = np.arange(Ny + 1)

#     cmap = mpl.colormaps.get_cmap("Dark2")
#     colors = cmap.colors
#     im = ax.pcolormesh(
#         x,
#         y,
#         design,
#         antialiased=True,
#         vmin=0,
#         vmax=1,
#         zorder=0,
#         cmap="Greys",
#         edgecolors="None",
#     )

#     # Add forces using quiver
#     force = problem["forces"][0]
#     force_indices = np.argwhere(np.any(force != 0, axis=2))

#     Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
#     Fy = force[force_indices[:, 0], force_indices[:, 1], 1]

#     base_Nx, base_Ny = 64, 64

#     ax.scatter(
#         force_indices[:, 0],
#         force_indices[:, 1],
#         linewidths=0,
#         color=colors[1],
#         label="Forces",
#         zorder=2,
#         clip_on=False,
#     )

#     # [NOTE] The scaling solution here is bit hacky
#     ax.quiver(
#         force_indices[:, 0],
#         force_indices[:, 1],
#         Fx,
#         Fy,
#         angles="xy",
#         scale_units="xy",
#         scale=0.2 * (base_Nx / Nx),
#         color=colors[1],
#         linewidths=0,
#         width=0.010,
#         zorder=2,
#         clip_on=False,
#     )

#     # Add supports as scatter points
#     support = problem["normals"][0]
#     x_support_indices = np.argwhere((support[:, :, 0] != 0))
#     y_support_indices = np.argwhere((support[:, :, 1] != 0))

#     ax.scatter(
#         x_support_indices[:, 0],
#         x_support_indices[:, 1],
#         marker=6,
#         s=30,
#         linewidths=0,
#         color=colors[0],
#         label="X supports",
#         zorder=2,
#         clip_on=False,
#     )

#     ax.scatter(
#         y_support_indices[:, 0],
#         y_support_indices[:, 1],
#         linewidths=0,
#         marker=5,
#         s=30,
#         color=colors[3],
#         label="Y supports",
#         zorder=2,
#         clip_on=False,
#     )

#     ax.set_aspect("equal")
#     ax.set_yticks([])
#     ax.set_xticks([])

#     ax.set_axisbelow(True)

#     for k, spine in ax.spines.items():
#         spine.set_zorder(0)

#     plt.show()
