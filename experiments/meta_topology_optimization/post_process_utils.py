from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Literal, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D


MM = 0.0393701  # millimeter in inches (1 mm = 0.0393701 in)

FIGWIDTH_2 = 180 * MM
FIGWIDTH_1 = 80 * MM
FIGWIDTH_3 = 50 * MM

SMALL_FIGURE = (FIGWIDTH_1, FIGWIDTH_1)
LARGE_FIGURE = (FIGWIDTH_2, (10.0 / 16.0) * FIGWIDTH_2)
TINY_FIGURE = (FIGWIDTH_3, FIGWIDTH_3)

DPI = 300


sns.set_palette("Dark2")
# Matplotlib settings
mpl.rcdefaults()

mpl.rcParams["font.size"] = 7
mpl.rcParams["axes.labelsize"] = 7
mpl.rcParams["xtick.labelsize"] = 7
mpl.rcParams["ytick.labelsize"] = 7
mpl.rcParams["legend.fontsize"] = 7

mpl.rcParams["font.family"] = "sans-serif"
mpl.rcParams["font.sans-serif"] = ["Arial"]
# mpl.rcParams["pdf.fonttype"] = 42

# Set line widths
mpl.rcParams["axes.linewidth"] = 0.5
mpl.rcParams["grid.linewidth"] = 0.5
mpl.rcParams["lines.linewidth"] = 1.0
mpl.rcParams["lines.markersize"] = 3

# Seaborn settings
palette = sns.color_palette("Dark2")
sns.set_palette(palette)


@dataclass
class MetaTestResults:
    """Container for meta-testing results with analysis methods."""

    meta_results: pd.DataFrame
    std_results: List[pd.DataFrame]
    mma_results: Optional[pd.DataFrame] = None

    @classmethod
    def from_paths(
        cls,
        meta_path: Path,
        std_path: Path,
        steps: int,
        dataset_name: Literal["default", "ood", "upscaled"],
        mma_path: Optional[Path] = None,
    ):
        """Load results from directory structure."""
        # Load meta-learned results
        meta_results = pd.read_csv(
            meta_path
            / dataset_name
            / "results"
            / f"{steps}_steps"
            / "meta_test.csv"
        )

        # Load all available standard model results
        std_results = []
        std_result_path = (
            std_path / dataset_name / "results" / f"{steps}_steps"
        )
        std_files = list(std_result_path.glob("std_test_*.csv"))

        if not std_files:
            raise FileNotFoundError(
                f"No standard test results found in {std_result_path}"
            )

        for std_file in sorted(
            std_files, key=lambda x: int(x.stem.split("_")[-1])
        ):
            std_df = pd.read_csv(std_file)
            std_results.append(std_df)

        print(
            f"Loaded meta results and {len(std_results)} standard model results"
        )

        mma_results = None

        # Load MMA results if available
        if mma_path:
            mma_results = pd.read_csv(
                mma_path / dataset_name / f"{steps}_steps" / "mma_test.csv"
            )
        return cls(meta_results, std_results, mma_results)

    def get_solver_names(self) -> List[str]:
        """Extract unique solver names from the results."""
        solver_names = ["meta"]

        # Add standard solvers (excluding last one if MMA exists)
        n_std = len(self.std_results)  # Just get the total number
        solver_names.extend([f"std_{i}" for i in range(n_std)])

        # Add MMA if available
        if self.mma_results is not None:
            solver_names.append("mma")

        return solver_names

    def merge_results(self) -> pd.DataFrame:
        """Merge all results into a single DataFrame with distinct column names."""
        # Start with meta results
        merged_df = self.meta_results.copy()
        merged_df.columns = [
            f"{col}_meta" if col != "id" else col for col in merged_df.columns
        ]

        # Add standard results
        for i, std_df in enumerate(self.std_results):
            std_copy = std_df.copy()
            std_copy.columns = [
                f"{col}_std_{i}" if col != "id" else col
                for col in std_copy.columns
            ]
            merged_df = pd.merge(merged_df, std_copy, on="id")

        # Add MMA results if available
        if self.mma_results is not None:
            mma_copy = self.mma_results.copy()
            mma_copy.columns = [
                f"{col}_mma" if col != "id" else col
                for col in mma_copy.columns
            ]
            merged_df = pd.merge(merged_df, mma_copy, on="id")

        return merged_df

    def summarize_statistics(self) -> pd.DataFrame:
        """Compute summary statistics for all models."""
        stats = []

        # Meta-learned model stats
        meta_stats = {
            "model": "Meta-learned",
            "mean_loss": self.meta_results["loss"].mean(),
            "std_loss": self.meta_results["loss"].std(),
            "mean_steps": self.meta_results["steps"].mean(),
            "mean_compliance": self.meta_results["compliance"].mean(),
            "mean_volume": self.meta_results["volume"].mean(),
        }
        stats.append(meta_stats)

        # Standard model stats (excluding the last one if MMA exists)
        n_std = (
            len(self.std_results) - 1
            if self.mma_results is not None
            else len(self.std_results)
        )

        for i in range(n_std):
            std_df = self.std_results[i]
            std_stats = {
                "model": f"Standard {i}",  # Changed to start from 0
                "mean_loss": std_df["loss"].mean(),
                "std_loss": std_df["loss"].std(),
                "mean_steps": std_df["steps"].mean(),
                "mean_compliance": std_df["compliance"].mean(),
                "mean_volume": std_df["volume"].mean(),
            }
            stats.append(std_stats)

        # MMA stats if available
        if self.mma_results is not None:
            mma_df = self.mma_results
            mma_stats = {
                "model": "MMA",
                "mean_loss": mma_df["loss"].mean(),
                "std_loss": mma_df["loss"].std(),
                "mean_steps": mma_df["steps"].mean(),
                "mean_compliance": mma_df["compliance"].mean(),
                "mean_volume": mma_df["volume"].mean(),
            }
            stats.append(mma_stats)

        return pd.DataFrame(stats)

    def plot_convergence_histogram(self):
        """Plot histogram of steps to convergence."""
        plt.figure(figsize=SMALL_FIGURE)

        # Plot meta-learned convergence
        plt.hist(
            self.meta_results["steps"],
            alpha=0.7,
            label="Meta",
            bins=20,
        )

        # Standard model convergence (excluding the last one if MMA exists)
        n_std = (
            len(self.std_results) - 1
            if self.mma_results is not None
            else len(self.std_results)
        )

        for i in range(n_std):
            std_df = self.std_results[i]
            plt.hist(
                std_df["steps"], alpha=0.3, label=f"Standard {i}", bins=20
            )

        # Plot MMA convergence if available
        if self.mma_results is not None:
            mma_df = self.std_results[-1]
            plt.hist(mma_df["steps"], alpha=0.3, label="MMA", bins=20)

        plt.xlabel("Iterations")
        plt.ylabel("Count")
        plt.title("Convergence speed comparison")
        plt.legend()
        plt.grid(True, alpha=0.3)

    def get_performance_stats(
        self, performance_ratios: pd.DataFrame, solvers: List[str], metric: str
    ) -> pd.DataFrame:
        """
        Generate a DataFrame with performance statistics.

        Args:
            performance_ratios: DataFrame containing performance ratios
            solvers: List of solver columns to analyze
            metric: The metric being analyzed

        Returns:
            DataFrame with performance statistics at different tau values
        """
        # Initialize data for stats
        stats_data = []

        # Set limits based on metric
        if metric == "steps":
            limits = [1.0, 2.0, 3.0, 5.0]
        elif metric in ["loss", "loss_bw"]:
            limits = [1.0, 1.05, 1.1, 1.5]

        # Define name mapping
        def get_solver_name(col: str) -> str:
            if "meta" in col:
                return "Meta"
            elif "mma" in col:
                return "MMA"
            elif "std" in col:
                idx = col.split("_")[-1]
                return f"Standard {idx}"
            return col

        # Calculate stats for each solver at each tau
        for solver in solvers:
            solver_stats = {"Solver": get_solver_name(solver)}
            for tau in limits:
                ratio = (performance_ratios[solver] <= tau).mean()
                solver_stats[f"τ={tau:.2f}"] = f"{ratio:.4f}"
            stats_data.append(solver_stats)

        return pd.DataFrame(stats_data)

    def plot_performance_profiles(
        self,
        metric: Literal["steps", "loss", "bw_loss"] = "steps",
        solver_names: Optional[List[str]] = None,
        dataset_name: Optional[str] = None,
        save_path: Optional[Path] = None,
        save_name: Optional[str] = None,
    ):
        """
        Plot performance profiles comparing different solvers.

        Args:
            solver_names: List of solver names to include in comparison
            metric: Which metric to plot ('steps', 'loss', or 'bw_loss')
            dataset_name: Optional name of dataset for plot title
            save_path: Optional path to save the figure
            save_name: Optional filename for saving the figure
        """
        # Create figure
        fig, ax = plt.subplots(
            figsize=SMALL_FIGURE,  # Square figure
            nrows=1,
            ncols=1,
            subplot_kw=dict(box_aspect=1),
            layout="constrained",
        )
        colors = sns.color_palette().copy()

        # Merge results into single DataFrame
        results_df = self.merge_results()
        solver_names = solver_names or self.get_solver_names()

        # Extract relevant solvers
        solvers = [
            col
            for col in results_df.columns
            if (
                # Exact prefix match for each metric type
                (metric == "steps" and col.startswith("steps_"))
                or (
                    metric == "loss"
                    and col.startswith("loss_")
                    and not col.startswith("loss_bw_")
                )
                or (metric == "loss_bw" and col.startswith("loss_bw_"))
            )
            and any(name in col for name in solver_names)
        ]

        # Calculate performance ratios
        best_metrics = results_df[solvers].min(axis=1)
        performance_ratios = results_df[solvers].div(best_metrics, axis=0)

        # Generate and display performance statistics
        stats_df = self.get_performance_stats(
            performance_ratios, solvers, metric
        )

        # Calculate performance profile data
        unique_taus = np.sort(np.unique(performance_ratios.values))
        solver_taus = np.zeros((len(solvers), len(unique_taus)))

        for i, tau in enumerate(unique_taus):
            fraction_solved = (performance_ratios <= tau).mean(axis=0)
            solver_taus[:, i] = fraction_solved

        # Define solver styles
        solver_styles = {
            "meta": {"color": colors[0], "zorder": 2},
            "mma": {"color": colors[2], "zorder": 1},
            "std": {"color": colors[1], "zorder": 0},
        }

        # Plot each solver
        for i, solver in enumerate(solvers):
            # Find matching style
            solver_style = next(
                style
                for pattern, style in solver_styles.items()
                if pattern in solver
            )

            ax.step(
                unique_taus,
                solver_taus[i, :],
                where="post",
                color=solver_style["color"],
                alpha=1.0,
                linewidth=1.5,
                linestyle="solid",
                zorder=solver_style["zorder"],
            )

        # Set axis limits and labels based on metric
        if metric == "steps":
            limit = 5.0
            ax.set_xticks(np.arange(1, limit + 1.0, step=1.0), minor=False)
            ax.set_xticks(np.arange(1, limit + 0.5, step=0.5), minor=True)
            title = f"Number of iterations\n{dataset_name or 'dataset'}"
        else:
            limit = 1.2
            ax.set_xticks(np.arange(1, limit + 0.1, step=0.1), minor=False)
            ax.set_xticks(np.arange(1, limit + 0.05, step=0.05), minor=True)
            title = (
                f"Compliance ({'thresholded' if metric == 'bw_loss' else 'continuous'})"
                f"\n{dataset_name or 'dataset'}"
            )

        ax.set_title(title, fontsize=7)
        ax.set_xlim(1.0, limit)
        ax.set_ylim(0.0, 1.0)
        ax.set_yticks(np.arange(0, 1 + 0.1, step=0.1), minor=False)
        ax.set_xlabel("Tolerance", fontsize=7)
        ax.set_ylabel("Fraction of meta-test problems", fontsize=7)
        ax.tick_params(axis="both", which="minor")

        # Add legend
        handles = [
            Line2D(
                [0],
                [0],
                color=colors[0],
                linestyle="solid",
                lw=1.5,
                label="SIREN (meta)",
            ),
            Line2D(
                [0],
                [0],
                color=colors[1],
                linestyle="solid",
                lw=1.5,
                label="SIREN (regular)",
            ),
            Line2D(
                [0],
                [0],
                color=colors[2],
                linestyle="solid",
                lw=1.5,
                label="MMA (regular)",
            ),
            Line2D(
                [0],
                [0],
                color=colors[3],
                linestyle="solid",
                lw=1.5,
                label="MMA (meta-learned init from SIREN)",
            ),
        ]
        ax.legend(handles=handles)

        if save_path and save_name:
            plt.savefig(save_path / save_name, bbox_inches="tight")
        else:
            plt.show()

        return stats_df
