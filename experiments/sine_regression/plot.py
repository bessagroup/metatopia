import proplot as pplt
import numpy as np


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
    fig = pplt.figure(share=True, journal='nat1')
    axs = fig.subplots(nrows=n_plots)

    sines = lambda x, amp, phase: amp * np.sin(x + phase)

    for id, (Y, Y0), ax, c in zip(range(n_plots), zip(Ys, Ys0), axs, cycle):
        color = c['color']

        ax.plot(X, Y, label=f"{algo_name}", linewidth=2, color=color)
        ax.plot(X,
                Y0,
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
                   s=50,
                   label="Observations",
                   zorder=3)
        ax.format(title=f"Task {id + 1}",
                  xlim=(-5.0, 5.0),
                  ylim=(X.min(), 1.5 * X.max()))
        ax.legend(loc='r', ncols=1, center=True, frame=False)

    fig.canvas.draw()
    pplt.show()
