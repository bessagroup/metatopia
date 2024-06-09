import proplot as pplt
import numpy as np

from matplotlib.lines import Line2D


def plot_sinusoid_validation(X,
                             Ys,
                             Ys0,
                             amp,
                             phase,
                             data,
                             labels,
                             n_plots=2,
                             algo_name="MAML"):
    cycle = pplt.Cycle('Dark2')

    fig = pplt.figure(share=True)
    axs = fig.subplots(ncols=n_plots)

    sines = lambda x, amp, phase: amp * np.sin(x + phase)

    for (id, ax), c in zip(enumerate(axs), cycle):
        color = c['color']
        ax.plot(X, Ys[id], label=f"{algo_name}", linewidth=2, color=color)
        ax.plot(X,
                Ys0[id],
                label="Standard",
                linewidth=2,
                color=color,
                linestyle="--")
        ax.plot(X,
                sines(X, amp[id], phase[id]),
                linestyle="--",
                color="k",
                label="Ground Truth",
                linewidth=1)
        ax.scatter(data[id],
                   labels[id],
                   color="k",
                   s=20,
                   label="Observations",
                   zorder=3)
        ax.format(title=f"Task {id + 1}",
                  xlim=(-5.0, 5.0),
                  ylim=(X.min(), 1.5 * X.max()))

    fig.legend(loc='b',
               ncols=4,
               center=True,
               frame=False,
               labels=['CAVIA', 'Standard', 'Ground Truth', 'Observations'],
               handles=[
                   Line2D([0], [0], c='gray', lw=2),
                   Line2D([0], [0], c='gray', ls='--', lw=2),
                   Line2D([0], [0], c='k', ls='--', lw=1),
                   Line2D([0], [0],
                          marker='o',
                          markersize=5,
                          c='k',
                          linestyle='None'),
               ])

    #         ax.legend(
    #         loc='t',
    #         ncols=2,
    #         center=True,
    #         frame=False,
    #         labels=['Meta', 'Standard'],
    #         handles=[
    #             Line2D([0], [0], c='k', lw=2),
    #             Line2D([0], [0], c='k', ls='--', lw=1.5)
    #         ],
    #     )

    fig.canvas.draw()
    pplt.show()
