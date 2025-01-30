from dataclasses import dataclass
from pathlib import Path
from typing import List, Literal, Optional

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from matplotlib.lines import Line2D
from metatopia import logger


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
            meta_path / dataset_name / "results" / f"{steps}_steps" / "meta_test.csv"
        )

        # Load all available standard model results
        std_results = []
        std_result_path = std_path / dataset_name / "results" / f"{steps}_steps"
        std_files = list(std_result_path.glob("std_test_*.csv"))

        if not std_files:
            raise FileNotFoundError(
                f"No standard test results found in {std_result_path}"
            )

        for std_file in sorted(std_files, key=lambda x: int(x.stem.split("_")[-1])):
            std_df = pd.read_csv(std_file)
            std_results.append(std_df)

        logger.info(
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

    def to_df(self) -> pd.DataFrame:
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
                f"{col}_std_{i}" if col != "id" else col for col in std_copy.columns
            ]
            merged_df = pd.merge(merged_df, std_copy, on="id")

        # Add MMA results if available
        if self.mma_results is not None:
            mma_copy = self.mma_results.copy()
            mma_copy.columns = [
                f"{col}_mma" if col != "id" else col for col in mma_copy.columns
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
