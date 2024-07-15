import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
import proplot as plt

# import proplot as plt
from matplotlib.lines import Line2D


def plot_meta_losses(meta_losses, window_size=100):
    cmap = "Dark2"
    fig = plt.figure(journal="nat1")
    ax = fig.subplots()
    n_iters = len(meta_losses)

    ax.plot(
        meta_losses,
        label="Meta-loss",
        linewidth=1,
        alpha=0.5,
        color=(cmap, 1),
    )

    if n_iters >= 2 * window_size:

        def _moving_avg(data, window_size):
            return np.convolve(
                data, np.ones(window_size) / window_size, mode="valid"
            )

        # Calculate moving average
        ma_values = _moving_avg(meta_losses, window_size)
        ma_values = np.concatenate(([np.nan] * (window_size - 1), ma_values))

        ax.plot(
            ma_values,
            label=f"Moving average (window size: {window_size})",
            linewidth=2,
            color=(cmap, 1),
        )

    ax.format(
        xlim=(0, len(meta_losses) - 1),
        ylim=(0.0, 1.0),
    )

    fig.format(xlabel="Outer loop iteration", ylabel="Meta-loss")
    fig.legend(loc="b", ncols=2, center=True, frame=False)

    plt.show()


def plot_compliance_comparison(metrics_meta, metrics_standard, n_plots=None):
    cycle = plt.Cycle("Dark2")
    fig = plt.figure(journal="nat1")
    ax = fig.subplots()

    if n_plots is None:
        n_plots = len(metrics_meta.compliance)

    iters = np.arange(len(metrics_meta.compliance[0]))

    for i, c in zip(range(n_plots), cycle):
        color = c["color"]
        ax.plot(
            iters,
            metrics_meta.compliance[i],
            label=f"Meta {i}",
            linewidth=2,
            color=color,
        )
        ax.plot(
            iters,
            metrics_standard.compliance[i],
            label=f"Standard {i}",
            linestyle="--",
            linewidth=1.5,
            color=color,
        )
    ax.legend(
        loc="t",
        ncols=2,
        center=True,
        frame=False,
        labels=["Meta", "Standard"],
        handles=[
            Line2D([0], [0], c="gray", lw=2),
            Line2D([0], [0], c="gray", ls="--", lw=1.5),
        ],
    )

    ax.format(
        xlim=(0, iters[-1] + 1),
        yscale="log",
        yformatter="sci",
        xlabel="Inner loop iteration",
        ylabel="Log compliance",
    ),

    fig.canvas.draw()
    plt.show()


def plot_validation_designs(
    designs_standard,
    designs_meta,
    metrics_standard,
    metrics_meta,
    n_plots=None,
):

    n_plots = len(designs_standard) if n_plots is None else n_plots

    if metrics_meta.compliance is not None:
        compliances_meta = metrics_meta.compliance
        volumes_meta = metrics_meta.volume

    if metrics_standard.compliance is not None:
        compliances_standard = metrics_standard.compliance
        volumes_standard = metrics_standard.volume
    assert len(designs_standard) == len(
        designs_meta
    ), "The two design arrays must have the same length."

    designs = jnp.concatenate(
        [designs_standard[:n_plots], designs_meta[:n_plots]], axis=0
    )

    if compliances_meta is not None and compliances_standard is not None:
        compliances = jnp.concatenate(
            [compliances_standard[:n_plots], compliances_meta[:n_plots]],
            axis=0,
        )

        volumes = jnp.concatenate(
            [volumes_standard[:n_plots], volumes_meta[:n_plots]], axis=0
        )

    _, Ny, Nx = designs.shape
    x = np.arange(Nx) + 0.5
    y = np.arange(Ny) + 0.5

    with plt.rc.context({"cmap": "Grays"}):
        fig = plt.figure()
        axs = fig.subplots(ncols=n_plots, nrows=2, equal=True)

        for i, ax in enumerate(axs):
            m = ax.pcolormesh(
                x,
                y,
                designs[i],
                antialiased=True,
                vmin=0,
                vmax=1,
                discrete=False,
            )
            ax.format(
                title=(
                    f"compliance: {compliances[i]:.2f}, volume: {volumes[i]:.2f}"
                    if compliances is not None
                    else None
                )
            )

        # Add a colorbar
        fig.colorbar(m, loc="r", label="density", length=1.0)

        axs.format(
            xticks="null",
            yticks="null",
            leftlabels=("Standard", "Meta"),
            toplabels=tuple(f"Task {i + 1}" for i in range(n_plots)),
            aspect="equal",
        )

        fig.canvas.draw()
        plt.show()
