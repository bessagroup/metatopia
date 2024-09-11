import os
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.colors import LinearSegmentedColormap


def moving_average(data, window_size):
    window = np.ones(window_size) / window_size
    return np.convolve(data, window, mode="valid")


new_path = "experiments/topology_optimisation/saved_runs/Reptile/updated/best_model/5_copy"
old_path = "experiments/topology_optimisation/saved_runs/Reptile/archived/residual_siren/01-08_12-22"

paths = [new_path, old_path]
labels = ["new", "old"]

fig, ax = plt.subplots(figsize=(8, 5))

# Use Dark2 color palette
colors = plt.cm.Dark2(np.linspace(0, 1, 6))

window_size = 50

for (path, label), color in zip(zip(paths, labels), colors):
    ml_path = os.path.join(path, "meta_losses.npy")
    meta_losses = np.load(ml_path)

    # Plot original data with low alpha
    # ax.plot(meta_losses, alpha=0.2, color=color)

    # Apply moving average
    smoothed_losses = moving_average(meta_losses, window_size)

    # Create x-axis values, accounting for the reduced length due to convolution
    x = np.arange(len(smoothed_losses)) + window_size // 2

    # Plot smoothed data
    ax.plot(
        x,
        smoothed_losses,
        label=f"{label} (MA{window_size})",
        linewidth=2,
        color=color,
    )

ax.set_xlabel("Iteration")
ax.set_ylabel("Meta Loss")
ax.set_title(
    f"Meta Losses Comparison (Moving Average, Window Size: {window_size})"
)
ax.legend()
ax.grid(True, linestyle="--", alpha=0.7)

# Set y-axis limits to focus on the main part of the data
lower_limit = np.min(
    [
        moving_average(
            np.load(os.path.join(path, "meta_losses.npy")), window_size
        )
        for path in paths
    ]
)
upper_limit = np.percentile(
    [np.load(os.path.join(path, "meta_losses.npy")) for path in paths], 99
)
ax.set_ylim(lower_limit, upper_limit)
ax.set_xlim(0, 6000)

plt.tight_layout()
plt.show()
