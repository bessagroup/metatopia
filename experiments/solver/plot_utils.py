import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("ticks")
sns.set_context("paper")
cmap = sns.color_palette("Greys", as_cmap=True)
# sns.set_palette("Dark2")

def plot_design(design):
    fig, ax = plt.subplots(1, figsize=(8, 8))
    sns.heatmap(design, ax=ax, vmin=0, vmax=1, square=True, cmap=cmap)
    ax.set_title("Final design")
    plt.show()

