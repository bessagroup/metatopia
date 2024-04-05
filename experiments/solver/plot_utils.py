import matplotlib.pyplot as plt
import seaborn as sns

sns.set_style("ticks")
sns.set_context("paper")
cmap = sns.color_palette("coolwarm", as_cmap=True)

def plot_design(design):
    fig, ax = plt.subplots(1, figsize=(6, 6))
    g = sns.heatmap(design, ax=ax, square=True, cmap=cmap, vmin=0, vmax=1)
    ax.tick_params(left=False, bottom=False)
    g.set_xticklabels([])
    g.set_yticklabels([])
    ax.set_title("Design")
    plt.show()

