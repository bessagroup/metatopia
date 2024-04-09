import matplotlib.pyplot as plt
import numpy as np

import seaborn as sns
import pandas as pd
import metatopia as mtp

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


def plot_designs(designs, compliances=None):
    # Create a DataFrame just to define the FacetGrid structure
    df = pd.DataFrame({'Design': range(len(designs))})
    cmap = sns.color_palette("Grays", as_cmap=True)

    if compliances is None:
        compliances = [np.nan for _ in designs]

    # Define a simple plotting function for heatmaps
    def heatmap(data, color, **kwargs):
        i = int(data.iloc[0]['Design'])
        sns.heatmap(designs[i],
                    ax=plt.gca(),
                    square=True,
                    cmap=cmap,
                    cbar=True,
                    vmin=0,
                    vmax=1,
                    xticklabels=[],
                    yticklabels=[])

    # Create and map the FacetGrid
    g = sns.FacetGrid(df,
                      col='Design',
                      col_wrap=len(designs),
                      sharex=False,
                      sharey=False)
    g.map_dataframe(heatmap)

    # Optionally, adjust titles here
    for i, ax in enumerate(g.axes.flat):
        ax.set_title(f"compliance: {compliances[i]:.5f}")

    plt.suptitle("Optimized designs")
    plt.tight_layout()
    plt.show()
