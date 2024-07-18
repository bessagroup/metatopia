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
        loc="b",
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
        xlim=(0, iters[-1]),
        yscale="log",
        yformatter="sci",
        xlabel="Inner loop iteration",
        ylabel="Log compliance",
    ),

    fig.canvas.draw()
    plt.show()


def plot_test_designs(
    designs_standard,
    designs_meta,
    metrics_standard,
    metrics_meta,
    meta_test_batch,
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

    forces = meta_test_batch["forces"][:n_plots]
    forces = jnp.concatenate([forces, forces], axis=0)

    normals = meta_test_batch["normals"][:n_plots]
    normals = jnp.concatenate([normals, normals], axis=0)

    strain_energies = meta_test_batch["strain_energy"][:n_plots]
    strain_energies = jnp.concatenate(
        [strain_energies, strain_energies], axis=0
    )

    _, Ny, Nx = designs.shape
    x = np.arange(Nx) + 0.5
    y = np.arange(Ny) + 0.5

    cycle = plt.Cycle("Dark2")

    with plt.rc.context({"cmap": "Greys"}):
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

            # e = ax.pcolormesh(
            #     x,
            #     y,
            #     strain_energies[i],
            #     antialiased=True,
            #     vmin=-1,
            #     vmax=1,
            #     alpha=0.25,
            #     discrete=False,
            #     cmap="Spectral",
            # )

            ax.format(
                title=(
                    f"compliance: {compliances[i]:.2f}, volume: {volumes[i]:.2f}"
                    if compliances is not None
                    else None
                )
            )

            # Add forces and supports
            # Plot forces and supports
            force = forces[i]

            # # Plot forces as arrows
            force_indices = np.argwhere(np.any(force != 0, axis=2))

            # # print(f"Task {i//2 + 1}, force indices {force_indices}")
            ax.scatter(
                force_indices[:, 0],
                force_indices[:, 1],
                edgecolor="k",
                markersize=50,
                cycle=cycle,
                label="Forces",
            )

            support = normals[i]
            support_indices = np.argwhere(np.any(support != 0, axis=2))

            ax.scatter(
                support_indices[:, 0],
                support_indices[:, 1],
                edgecolor="k",
                markersize=50,
                cycle=cycle,
                label="Supports",
            )

        handles, labels = ax.get_legend_handles_labels()
        by_label = dict(zip(labels, handles))

        fig.legend(
            by_label.values(),
            by_label.keys(),
            loc="b",
            ncols=2,
            frame=False,
            center=True,
        )
        fig.colorbar(m, loc="r", label="density", length=1.0)
        # fig.colorbar(e, loc="r", label="strain energy", length=1.0)

        axs.format(
            xticks="null",
            yticks="null",
            leftlabels=("Standard", "Meta"),
            toplabels=tuple(f"Task {i + 1}" for i in range(n_plots)),
            aspect="equal",
        )

        fig.canvas.draw()
        plt.show()
