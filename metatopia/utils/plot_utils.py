import numpy as np
import proplot as plt

from matplotlib.lines import Line2D

import metatopia as mtp
import jax.numpy as jnp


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
    cycle = plt.Cycle('Dark2')
    fig = plt.figure(journal='nat1')
    ax = fig.subplots()
    n_iters = len(meta_losses)

    m = ax.plot(meta_losses,
                label="Meta-loss",
                linewidth=1,
                alpha=0.5,
                cycle=cycle)

    if n_iters >= 2 * window_size:

        def _moving_avg(data, window_size):
            return np.convolve(data,
                               np.ones(window_size) / window_size,
                               mode='valid')

        # Calculate moving average
        ma_values = _moving_avg(meta_losses, window_size)
        ma_values = np.concatenate(([np.nan] * (window_size - 1), ma_values))

        m = ax.plot(ma_values,
                    label=f"Moving average (window size: {window_size})",
                    linewidth=2,
                    cycle=cycle)

    exponent = np.floor(np.log10(n_iters))
    xlocator = np.power(10, exponent)
    xminorlocator = np.power(10, exponent - 1) if exponent > 1 else 'null'

    ax.format(xlim=(0, len(meta_losses) - 1),
              ylim=(0, 1.1 * np.max(meta_losses)),
              xlocator=xlocator,
              xminorlocator=xminorlocator)

    fig.format(xlabel='Outer loop iteration', ylabel='Meta-loss')
    fig.legend(loc='t', ncols=2, center=True, frame=False)

    plt.show()


def plot_compliance_comparison(meta_results, standard_results, n_plots=None):
    cycle = plt.Cycle('Dark2')
    fig = plt.figure(share=False, journal='nat1')
    ax = fig.subplots()

    if n_plots is None:
        n_plots = len(meta_results.compliance)

    n_iters = len(meta_results.compliance[0])
    iters = np.arange(len(meta_results.compliance[0]))

    for i, c in zip(range(n_plots), cycle):
        color = c['color']
        ax.plot(
            iters,
            meta_results.compliance[i],
            label=f"Meta {i}",
            linewidth=2,
            color=color,
        )
        ax.plot(iters,
                standard_results.compliance[i],
                label=f"Standard {i}",
                linestyle="--",
                linewidth=1.5,
                color=color)
    ax.legend(
        loc='t',
        ncols=2,
        center=True,
        frame=False,
        labels=['Meta', 'Standard'],
        handles=[
            Line2D([0], [0], c='k', lw=2),
            Line2D([0], [0], c='k', ls='--', lw=1.5)
        ],
    )

    ax.format(xlim=(0, iters[-1]),
              yscale='log',
              yformatter='sci',
              xlocator=1,
              xminorlocator='null',
              xlabel="Inner loop iteration",
              ylabel="Log compliance"),

    fig.canvas.draw()
    plt.show()


def plot_validation_designs(designs_standard,
                            designs_meta,
                            compliances_standard=None,
                            compliances_meta=None,
                            validation_batch=None,
                            n_plots=None):

    n_plots = validation_batch if n_plots is None else n_plots
    assert len(designs_standard) == len(
        designs_meta), "The two design arrays must have the same length."

    designs = jnp.concatenate(
        [designs_standard[:n_plots], designs_meta[:n_plots]], axis=0)

    if compliances_meta is not None and compliances_standard is not None:
        compliances = jnp.concatenate(
            [compliances_standard[:n_plots], compliances_meta[:n_plots]],
            axis=0)

    _, Ny, Nx = designs.shape
    x = np.arange(Nx) + 0.5
    y = np.arange(Ny) + 0.5

    with plt.rc.context({'cmap': 'Grays'}):
        fig = plt.figure()
        axs = fig.subplots(ncols=n_plots, nrows=2, equal=True)

        for i, ax in enumerate(axs):
            m = ax.pcolormesh(x,
                              y,
                              designs[i],
                              antialiased=True,
                              vmin=0,
                              vmax=1,
                              discrete=False)
            ax.format(title=f"compliance: ${compliances[i]:.4}$"
                      if compliances is not None else None)

        # Add a colorbar
        fig.colorbar(m, loc='r', label='density', length=1.0)

        axs.format(
            xticks='null',
            yticks='null',
            leftlabels=('Standard', 'Meta'),
            toplabels=tuple(f'Task {i}' for i in range(n_plots)),
            aspect='equal',
        )

        fig.canvas.draw()
        plt.show()
