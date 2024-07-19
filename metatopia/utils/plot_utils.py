import jax.numpy as jnp
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.lines import Line2D


plt.rcParams.update({"font.size": 7})


def plot_meta_losses(meta_losses, window_size=100):

    pass
    # cmap = "Dark2"
    # fig = plt.figure(journal="nat1")
    # ax = fig.subplots()
    # n_iters = len(meta_losses)

    # ax.plot(
    #     meta_losses,
    #     label="Meta-loss",
    #     linewidth=1,
    #     alpha=0.5,
    #     color=(cmap, 1),
    # )

    # if n_iters >= 2 * window_size:

    #     def _moving_avg(data, window_size):
    #         return np.convolve(
    #             data, np.ones(window_size) / window_size, mode="valid"
    #         )

    #     # Calculate moving average
    #     ma_values = _moving_avg(meta_losses, window_size)
    #     ma_values = np.concatenate(([np.nan] * (window_size - 1), ma_values))

    #     ax.plot(
    #         ma_values,
    #         label=f"Moving average (window size: {window_size})",
    #         linewidth=2,
    #         color=(cmap, 1),
    #     )

    # ax.format(
    #     xlim=(0, len(meta_losses) - 1),
    #     ylim=(0.0, 1.0),
    # )

    # fig.format(xlabel="Outer loop iteration", ylabel="Meta-loss")
    # fig.legend(loc="b", ncols=2, center=True, frame=False)

    # plt.show()


def plot_compliance_comparison(metrics_meta, metrics_standard, n_plots=None):

    pass
    # cycle = plt.Cycle("Dark2")
    # fig = plt.figure(journal="nat1")
    # ax = fig.subplots()

    # if n_plots is None:
    #     n_plots = len(metrics_meta.compliance)

    # iters = np.arange(len(metrics_meta.compliance[0]))

    # for i, c in zip(range(n_plots), cycle):
    #     color = c["color"]
    #     ax.plot(
    #         iters,
    #         metrics_meta.compliance[i],
    #         label=f"Meta {i}",
    #         linewidth=2,
    #         color=color,
    #     )
    #     ax.plot(
    #         iters,
    #         metrics_standard.compliance[i],
    #         label=f"Standard {i}",
    #         linestyle="--",
    #         linewidth=1.5,
    #         color=color,
    #     )
    # ax.legend(
    #     loc="b",
    #     ncols=2,
    #     center=True,
    #     frame=False,
    #     labels=["Meta", "Standard"],
    #     handles=[
    #         Line2D([0], [0], c="gray", lw=2),
    #         Line2D([0], [0], c="gray", ls="--", lw=1.5),
    #     ],
    # )

    # ax.format(
    #     xlim=(0, iters[-1]),
    #     yscale="log",
    #     yformatter="sci",
    #     xlabel="Inner loop iteration",
    #     ylabel="Log compliance",
    # ),

    # fig.canvas.draw()
    # plt.show()


def plot_test_designs(
    designs_standard,
    designs_meta,
    metrics_standard,
    metrics_meta,
    meta_test_batch,
    n_plots=None,
):
    import matplotlib as mlp
    import matplotlib.pyplot as plt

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

    if metrics_meta is not None and metrics_standard is not None:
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
    x = np.arange(Nx + 1)
    y = np.arange(Ny + 1)

    nrows = 2
    ncols = n_plots

    fig, axs = plt.subplots(
        nrows=nrows,
        ncols=ncols,
        figsize=((7, 4.5)),
    )

    for i, ax in enumerate(axs.flat):
        cmap = mlp.cm.get_cmap("Dark2")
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

        if i < n_plots:
            ax.set_title(
                r"$\bf{Task\ "
                + f"{i + 1}"
                + r"}$"
                + f"\n$c=${compliances[i]:.2e}\n$v=${volumes[i]:.2f}",
                pad=10,
            )
        else:
            ax.set_title(
                f"$c=${compliances[i]:.2e}\n$v=${volumes[i]:.2f}",
                pad=10,
            )

        # Add forces using quiver
        force = forces[i]
        force_indices = np.argwhere(np.any(force != 0, axis=2))

        Fx = force[force_indices[:, 0], force_indices[:, 1], 0]
        Fy = force[force_indices[:, 0], force_indices[:, 1], 1]

        ax.scatter(
            force_indices[:, 0],
            force_indices[:, 1],
            s=10,
            color=colors[1],
            label="Forces",
            zorder=2,
            clip_on=False,
        )

        ax.quiver(
            force_indices[:, 0],  # x positions
            force_indices[:, 1],  # y positions
            Fx,
            Fy,
            angles="xy",
            scale_units="xy",
            color=colors[1],
            linewidth=0.1,
            scale=0.15,
            width=0.010,
            zorder=2,
            clip_on=False,
        )

        # Add supports as scatter points
        support = normals[i]
        # Identify disjoint support sets
        x_support_indices = np.argwhere((support[:, :, 0] != 0))
        y_support_indices = np.argwhere((support[:, :, 1] != 0))

        # x supports
        ax.scatter(
            x_support_indices[:, 0],
            x_support_indices[:, 1],
            marker=6,  # CARETUP
            s=30,
            color=colors[2],
            label="X Supports",
            zorder=2,
            clip_on=False,
        )

        # y supports
        ax.scatter(
            y_support_indices[:, 0],
            y_support_indices[:, 1],
            marker=5,  # CARETRIGHT
            s=30,
            color=colors[3],
            label="Y Supports",
            zorder=2,
            clip_on=False,
        )

        ax.set_aspect("equal")
        ax.set_yticks([])
        ax.set_xticks([])

        for spine in ax.spines.values():
            spine.set_visible(False)

    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))

    axs[0, 0].set_ylabel("Regular", weight="bold")
    axs[1, 0].set_ylabel("Meta", weight="bold")

    fig.legend(
        by_label.values(),
        by_label.keys(),
        loc="lower center",
        ncol=4,
        frameon=False,
    )

    fig.colorbar(im, ax=axs, label="density", shrink=0.8)

    fig.savefig('saved_image.eps', format='eps', dpi=1200)
    plt.show()
