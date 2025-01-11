import os
from typing import Literal

import jax.numpy as jnp
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from matplotlib.lines import Line2D
from mpl_toolkits.axes_grid1.inset_locator import inset_axes
from pandas import DataFrame


plt.set_loglevel("ERROR")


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
    plt.savefig(pdf_path, dpi=DPI, format="pdf", transparent=True)

    png_path = os.path.join(save_path, f"{save_name}.png")
    plt.savefig(png_path, dpi=DPI)


def plot_meta_losses(
    meta_losses,
    window_size=100,
    save_path=None,
    save_name=None,
    clip_percentile=99,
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
        upper_bound = np.percentile(meta_loss, clip_percentile)
        meta_loss = np.clip(
            meta_loss, None, upper_bound
        )  # Filter out outliers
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

    ax.set_xlim(0, len(meta_loss))
    ax.set_ylim(0.0, 1.1 * meta_loss[0])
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
    solver_names: list[str],
    plotted_metric: Literal["steps", "loss"] = "steps",
    dataset_name=None,
    save_path=None,
    save_name=None,
):
    # Plot performance profiles
    fig, ax = plt.subplots(
        figsize=LARGE_FIGURE,
        nrows=1,
        ncols=1,
        subplot_kw=dict(box_aspect=1),
        layout="constrained",
    )
    colors = sns.color_palette().copy()

    # Extract unique solvers and problems
    solvers = [
        col
        for col in results_df.columns
        if col.startswith(f"{plotted_metric}")
        and any(name in col for name in solver_names)
    ]

    best_metrics = results_df[solvers].min(axis=1)
    performance_ratios = results_df[solvers].div(best_metrics, axis=0)

    # Print performance ratios at tau = 1
    print(f"Performance metric: {plotted_metric}")
    print("Performance ratios at tau = 1:")
    for solver in solvers:
        ratio_at_1 = (performance_ratios[solver] == 1).mean()
        print(f"{solver}: {ratio_at_1:.4f}")

    if plotted_metric == "steps":
        limits = [2.0, 3.0, 5.0]

    if plotted_metric == "loss" or plotted_metric == "bw_loss":
        limits = [1.05, 1.1, 1.5]

    for limit in limits:
        print(f"Performance ratios at tau = {limit}:")
        for solver in solvers:
            ratio_at_limit = (performance_ratios[solver] <= limit).mean()
            print(f"{solver}: {ratio_at_limit:.4f}")

    # Calculate unique tau values
    unique_taus = np.sort(np.unique(performance_ratios.values))

    # Calculate the fraction of problems solved within each tau
    solver_taus = np.zeros((len(solvers), len(unique_taus)))

    for i, tau in enumerate(unique_taus):
        fraction_solved = (performance_ratios <= tau).mean(axis=0)
        solver_taus[:, i] = fraction_solved

    solver_styles = {
        "mma_learned_init_nc": {"color": colors[4], "zorder": 3},
        "mma_learned_init": {"color": colors[3], "zorder": 3},
        "mma": {"color": colors[2], "zorder": 3},
        "std": {"color": colors[1], "zorder": 2},
        "meta": {"color": colors[0], "zorder": 4},
    }

    for i, solver in enumerate(solvers):
        # Find the first matching pattern
        solver_style = next(
            style
            for pattern, style in solver_styles.items()
            if pattern in solver
        )

        linewidth = 1.5
        linestyle = "solid"
        alpha = 1.0

        ax.step(
            unique_taus,
            solver_taus[i, :],
            where="post",
            color=solver_style["color"],
            alpha=alpha,
            linewidth=linewidth,
            linestyle=linestyle,
            zorder=solver_style["zorder"],  # Meta should be on top
        )

        dataset_name = dataset_name if dataset_name else "dataset"

        if plotted_metric == "steps":
            limit = 5.0
            ax.set_xticks(np.arange(1, limit + 1.0, step=1.0), minor=False)
            ax.set_xticks(np.arange(1, limit + 0.5, step=0.5), minor=True)
            ax.set_title(f"Number of iterations\n{dataset_name}", fontsize=7)
        elif plotted_metric == "loss" or plotted_metric == "bw_loss":
            limit = 1.2
            ax.set_xticks(np.arange(1, limit + 0.1, step=0.1), minor=False)
            ax.set_xticks(np.arange(1, limit + 0.05, step=0.05), minor=True)

        ax.set_xlim(1.0, limit)

        if plotted_metric == "loss":
            ax.set_title(
                f"Compliance (continuous)\n{dataset_name}", fontsize=7
            )
        elif plotted_metric == "bw_loss":
            ax.set_title(
                f"Compliance (thresholded)\n{dataset_name}", fontsize=7
            )
        ax.tick_params(axis="both", which="minor")

        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0, 1 + 0.1, step=0.1), minor=False)
        ax.set_xlabel("Tolerance", fontsize=7)
        ax.set_ylabel("Fraction of meta-test problems", fontsize=7)

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()


def plot_test_designs(
    designs_standard,
    designs_meta,
    metrics_standard_inner,
    metrics_meta_inner,
    metrics_standard_outer,
    metrics_meta_outer,
    steps_standard,
    steps_meta,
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

    compliances_standard = (
        metrics_standard_outer.compliance / test_batch["reference_compliance"]
    )
    volumes_standard = metrics_standard_outer.volume

    compliances_meta = (
        metrics_meta_outer.compliance / test_batch["reference_compliance"]
    )

    volumes_meta = metrics_meta_outer.volume
    volumes = jnp.concatenate(
        [volumes_standard[:n_plots], volumes_meta[:n_plots]], axis=0
    )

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

    WIDTH = 150 * MM
    fig, axs = plt.subplots(
        nrows=3,
        ncols=n_plots,
        figsize=(WIDTH, WIDTH),
        squeeze=False,
        subplot_kw=dict(box_aspect=1),
        sharey="row",
    )

    # First 2 rows

    for i, ax in enumerate(axs.flat[: 2 * n_plots]):
        cmap = mpl.cm.get_cmap("Dark2")
        colors = cmap.colors
        ax.pcolormesh(
            x,
            y,
            designs[i],
            antialiased=True,
            vmin=0,
            vmax=1,
            zorder=0,
            cmap="Grays",
            edgecolors="None",
            rasterized=True,
        )

        # Set title
        if i < n_plots:
            ax.set_title(
                r"$\bf{"
                + labels[i]
                + r"}$"
                + "\n"
                + f"improvement: {compliance_improvement[i]:+.2f}%"
                + "\n"
                + f"volume fraction: {volumes[i]:.2f}",
                fontsize=7,
                pad=10,
            )

        # Add forces using quiver
        force = forces[i]
        force_indices = np.argwhere(np.any(force != 0, axis=2))

        Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
        Fy = force[force_indices[:, 0], force_indices[:, 1], 1]

        base_Nx, _ = 64, 64

        ax.scatter(
            force_indices[:, 0],
            force_indices[:, 1],
            linewidths=0,
            color=colors[1],
            label="Forces",
            zorder=2,
            s=10,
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
            scale=0.1 * (base_Nx / Nx),
            color=colors[1],
            linewidths=0,
            width=0.015,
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
            s=15,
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
            s=15,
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

    axs[0, 0].set_ylabel("vanilla NRTO", weight="bold")
    axs[1, 0].set_ylabel("Metatopia", weight="bold")
    axs[2, 0].set_ylabel("Final loss", weight="bold")

    axs[2, 1].set_xlabel("Iteration")

    # Adjust y-label positions
    for ax in axs[:, 0]:
        ax.yaxis.set_label_coords(-0.4, 0.5)

    # Third row
    colors = sns.color_palette()
    max_iters = np.arange(len(metrics_meta_inner.compliance[0]))

    for i, ax in enumerate(axs.flat[2 * n_plots :]):
        color = colors[i]

        iters_meta = np.arange(steps_meta[i] + 1)
        iters_standard = np.arange(steps_standard[i] + 1)

        ax.plot(
            iters_meta,
            metrics_meta_inner.compliance[i][: steps_meta[i] + 1]
            / test_batch["reference_compliance"][i],
            linewidth=1.25,
            color=color,
            zorder=4,
        )

        # Mark convergence points
        ax.scatter(
            steps_meta[i],
            metrics_meta_inner.compliance[i][steps_meta[i]]
            / test_batch["reference_compliance"][i],
            color=color,
            zorder=5,
            clip_on=False,
            s=3,
        )

        ax.plot(
            iters_standard,
            metrics_standard_inner.compliance[i][: steps_standard[i] + 1]
            / test_batch["reference_compliance"][i],
            linestyle="--",
            linewidth=0.75,
            color=color,
            zorder=3,
        )

        ax.scatter(
            steps_standard[i],
            metrics_standard_inner.compliance[i][steps_standard[i]]
            / test_batch["reference_compliance"][i],
            edgecolor=color,
            color="white",
            zorder=4,
            clip_on=False,
            s=3,
        )

        # Formatting the axes
        ax.set_xlim(0, max_iters[-1])
        ax.set_ylim(0, 1.0)

        ax.set_yticks([0, 0.5, 1.0])
        ax.set_yticks(np.arange(0, 1.1, 0.1), minor=True)
        ax.set_yticklabels(["0", "0.5", "1.0"])

        ax.xaxis.set_major_formatter(plt.ScalarFormatter())
        # ax.yaxis.set_minor_formatter(ticker.NullFormatter())

        ax.tick_params(axis="both", labelsize=5)

        ax.set_axisbelow(True)

        for k, spine in ax.spines.items():
            spine.set_zorder(0)

        # ax.set_yscale("log")

        # Add an inset in the top right corner
        # Add inset
        axins = inset_axes(ax, width="40%", height="40%", loc="upper right")
        axins.plot(
            iters_meta,
            metrics_meta_inner.compliance[i][: steps_meta[i] + 1]
            / test_batch["reference_compliance"][i],
            linewidth=1.0,
            color=color,
        )
        axins.plot(
            iters_standard,
            metrics_standard_inner.compliance[i][: steps_standard[i] + 1]
            / test_batch["reference_compliance"][i],
            linestyle="--",
            linewidth=1.0,
            color=color,
        )
        axins.set_xlim(0, 10)
        axins.set_ylim(0, 1.0)
        axins.set_yticks([0, 0.5, 1.0])
        axins.set_yticks(np.arange(0, 1.1, 0.1), minor=True)
        axins.set_yticklabels(["0", "0.5", "1.0"])

        axins.xaxis.set_major_formatter(plt.ScalarFormatter())

        # Set ticks to have smaller font size
        axins.tick_params(axis="both", labelsize=5)

    # plt.subplots_adjust(
    #     hspace=0.3, wspace=0.2, top=0.95, bottom=0.05, left=0.05, right=0.95
    # )

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()


def plot_design_gallery(
    designs,
    test_batch,
    save_path=None,
    save_name=None,
):
    # Define the number of rows and columns
    nrows, ncols = 4, 4
    total_plots = nrows * ncols

    # Extend designs to fill the grid if there are fewer than total_plots designs
    if len(designs) < total_plots:
        blank_design = np.zeros_like(designs[0])
        designs = np.concatenate(
            [
                designs,
                np.tile(blank_design, (total_plots - len(designs), 1, 1)),
            ]
        )

    # Concatenate forces and supports
    forces = jnp.concatenate([test_batch["forces"][: len(designs)]], axis=0)
    normals = jnp.concatenate([test_batch["normals"][: len(designs)]], axis=0)

    _, Ny, Nx = designs.shape
    x = np.arange(Nx + 1)
    y = np.arange(Ny + 1)

    fig, axs = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=(12, 12),
        squeeze=False,
        subplot_kw=dict(box_aspect=1),
    )

    # Plot designs
    for i, ax in enumerate(axs.flat):
        cmap = mpl.cm.get_cmap("Dark2")
        colors = cmap.colors
        ax.pcolormesh(
            x,
            y,
            designs[i],
            antialiased=True,
            vmin=0,
            vmax=1,
            zorder=0,
            cmap="Greys",
            edgecolors="None",
            rasterized=True,
        )

        # Add forces using quiver
        force = forces[i]
        force_indices = np.argwhere(np.any(force != 0, axis=2))

        Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
        Fy = force[force_indices[:, 0], force_indices[:, 1], 1]

        base_Nx, _ = 64, 64

        ax.scatter(
            force_indices[:, 0],
            force_indices[:, 1],
            linewidths=0,
            color=colors[1],
            label="Forces",
            zorder=2,
            s=5,
            clip_on=False,
        )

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
            s=10,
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
            s=10,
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

    if save_path and save_name:
        save_figure(save_path, save_name)
    else:
        plt.show()


def plot_sinusoids(X, Ys, Ys0, batch, n_plots, algo_name, n_steps):

    fig, axs = plt.subplots(
        ncols=n_plots,
        subplot_kw=dict(box_aspect=1),
        figsize=LARGE_FIGURE,
        layout="constrained",
    )
    colors = sns.color_palette()

    amp, phase = batch["amp"], batch["phase"]

    # Note - this is a little bit hacky - for validation batch, there should
    # be no split between train and test
    data, labels = batch["x"], batch["y"]

    sines = lambda x, amp, phase: amp * np.sin(x + phase)

    for (id, ax), color in zip(enumerate(axs), colors):
        ax.plot(X, Ys[id], label=f"{algo_name}", linewidth=2, color=color)
        ax.plot(
            X,
            Ys0[id],
            label="Standard",
            linewidth=2,
            color=color,
            linestyle="--",
        )
        ax.plot(
            X,
            sines(X, amp[id], phase[id]),
            linestyle="--",
            color="k",
            label="Ground Truth",
            linewidth=1,
        )
        ax.scatter(
            data[id],
            labels[id],
            color="k",
            s=20,
            label="Observations",
            zorder=3,
        )

        ax.set_title(f"Task {id + 1}")
        ax.set_xlim(-5.0, 5.0)
        ax.set_ylim(-5.5, 5.5)

    fig.legend(
        loc="lower center",
        ncols=4,
        frameon=False,
        labels=[
            f"{algo_name} ({n_steps} it.)",
            f"Standard  ({n_steps} it.)",
            "Ground Truth",
            "Observations",
        ],
        handles=[
            Line2D([0], [0], c="gray", lw=2),
            Line2D([0], [0], c="gray", ls="--", lw=2),
            Line2D([0], [0], c="k", ls="--", lw=1),
            Line2D(
                [0], [0], marker="o", markersize=5, c="k", linestyle="None"
            ),
        ],
    )

    plt.show()
