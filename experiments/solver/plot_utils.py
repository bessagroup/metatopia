import matplotlib.pyplot as plt
import seaborn as sns
import pandas as pd

sns.set_style("ticks")
sns.set_context("paper")
cmap = sns.color_palette("Grays", as_cmap=True)

def plot_design(design):
    fig, ax = plt.subplots(1, figsize=(6, 6))
    g = sns.heatmap(design, ax=ax, square=True, cmap=cmap, vmin=0, vmax=1)
    ax.tick_params(left=False, bottom=False)
    g.set_xticklabels([])
    g.set_yticklabels([])
    ax.set_title("Generated Design")
    plt.show()

def plot_designs(designs, compliances):
    # Create a DataFrame just to define the FacetGrid structure
    df = pd.DataFrame({'Design': range(len(designs))})
    
    # Define a simple plotting function for heatmaps
    def heatmap(data, color, **kwargs):
        i = int(data.iloc[0]['Design'])
        sns.heatmap(designs[i], ax=plt.gca(), square=True, cmap=cmap, cbar=True,
                    vmin=0, vmax=1, xticklabels=[], yticklabels=[])
    
    # Create and map the FacetGrid
    g = sns.FacetGrid(df, col='Design', col_wrap=len(designs), sharex=False, sharey=False)
    g.map_dataframe(heatmap)
    
    # Optionally, adjust titles here
    for i, ax in enumerate(g.axes.flat):
        ax.set_title(f"compliance: {compliances[i]:.5f}")

    plt.suptitle("Optimized designs")
    plt.tight_layout()
    plt.show()



