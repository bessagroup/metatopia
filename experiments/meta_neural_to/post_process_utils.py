from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional

import jax.tree as jt
import numpy as np
import pandas as pd
from metatopia.dataset.to import get_iterator_fn


@dataclass
class MetaTestResults:
    """Container for meta-testing results and designs with analysis methods."""

    results_path: Path
    dataset_name: str
    steps: int
    mma_path: Optional[Path] = None
    _cached_problems: Dict[int, Dict] = field(default_factory=dict)
    _cached_designs: Dict[str, Dict[int, np.ndarray]] = field(default_factory=dict)
    _cached_metrics: Optional[pd.DataFrame] = None
    _iterator_fn: Optional[Callable] = None

    def __post_init__(self):
        """Setup dataset iterator and validate paths."""
        self.base_path = Path(self.results_path) / self.dataset_name
        if not self.base_path.exists():
            raise FileNotFoundError(f"Base path does not exist: {self.base_path}")

        # Get dataset root path from config
        current_file = Path(__file__).resolve()
        root_path = current_file.parents[2]
        data_path = root_path / "data" / "to"
        self.dataset_root = data_path / self.dataset_name

        # Setup mma base path if provided
        self.mma_base_path = None
        if self.mma_path is not None:
            self.mma_base_path = Path(self.mma_path)

    def _get_model_path(self, model_name: str) -> Path:
        """Get the base path for a specific model, handling 'mma' specially."""
        if model_name == "mma":
            if self.mma_base_path is None:
                raise ValueError("mma_path must be provided to use 'mma' model")
            # For MMA, use the exact same structure as other models
            return self.mma_base_path / self.dataset_name / "mma"
        return self.base_path / model_name

    @property
    def iterator_fn(self) -> Callable:
        """Lazy loading of iterator function."""
        if self._iterator_fn is None:
            self._iterator_fn = get_iterator_fn(
                path=self.dataset_root,
                seed=0,  # You might want to make this configurable
            )
        return self._iterator_fn

    def _load_model_results(self, model_name: str) -> pd.DataFrame:
        """Load results for a specific model."""
        model_base = self._get_model_path(model_name)
        metrics_path = model_base / f"{self.steps}_steps" / "metrics.csv"

        if not metrics_path.exists():
            raise FileNotFoundError(
                f"No results found for {model_name} at {metrics_path}"
            )
        return pd.read_csv(metrics_path)

    def _load_model_design(self, model_name: str, id_: int) -> np.ndarray:
        """Load a specific design for a model."""
        model_base = self._get_model_path(model_name)
        design_path = model_base / f"{self.steps}_steps" / "designs" / f"{id_}.npy"
        if not design_path.exists():
            raise FileNotFoundError(f"No design found for {model_name}, id {id_}")
        return np.load(design_path)

    def _load_model_losses(self, model_name: str, id_: int) -> Dict:
        """Load optimization trajectory for a specific design."""
        model_base = self._get_model_path(model_name)
        loss_path = model_base / f"{self.steps}_steps" / "losses" / f"{id_}.npy"
        if not loss_path.exists():
            raise FileNotFoundError(f"No trajectory found for {model_name}, id {id_}")
        return np.load(loss_path)

    def get_available_models(self) -> List[str]:
        """Get list of available model results."""
        models = []

        # Check regular model directories
        if self.base_path.exists():
            for model_dir in self.base_path.iterdir():
                if not model_dir.is_dir():
                    continue

                steps_dir = model_dir / f"{self.steps}_steps"
                metrics_file = steps_dir / "metrics.csv"

                if steps_dir.exists() and metrics_file.exists():
                    if model_dir.name != "mma":  # Skip mma in regular path
                        models.append(model_dir.name)

        # Check for MMA results in dedicated path if provided
        if self.mma_base_path is not None:
            mma_model_path = self.mma_base_path / self.dataset_name / "mma"
            steps_dir = mma_model_path / f"{self.steps}_steps"
            metrics_file = steps_dir / "metrics.csv"

            if steps_dir.exists() and metrics_file.exists():
                models.append("mma")

        return sorted(models)

    # Rest of the methods remain unchanged
    def to_df(self) -> pd.DataFrame:
        """Merge all results into a single DataFrame with distinct column names."""
        if self._cached_metrics is not None:
            return self._cached_metrics

        try:
            models = self.get_available_models()
        except FileNotFoundError as e:
            print(f"Error finding models: {e}")
            print(f"Checking path: {self.base_path}")
            if self.base_path.exists():
                print("Contents of base directory:")
                for p in self.base_path.iterdir():
                    print(f"  {p}")
            raise

        if not models:
            msg = f"No model results found in {self.base_path}."
            raise FileNotFoundError(msg)

        # Start with first model's results
        merged_df = self._load_model_results(models[0]).copy()
        merged_df.columns = [
            f"{col}_{models[0]}" if col != "id" else col for col in merged_df.columns
        ]

        # Add other models
        for model in models[1:]:
            model_df = self._load_model_results(model).copy()
            model_df.columns = [
                f"{col}_{model}" if col != "id" else col for col in model_df.columns
            ]
            merged_df = pd.merge(merged_df, model_df, on="id")

        self._cached_metrics = merged_df
        return merged_df

    def get_solver_names(self) -> List[str]:
        """Get list of available solver names."""
        return self.get_available_models()

    def get_design(self, model_name: str, id_: int) -> np.ndarray:
        """Get a specific design."""
        if model_name not in self._cached_designs:
            self._cached_designs[model_name] = {}

        if id_ not in self._cached_designs[model_name]:
            self._cached_designs[model_name][id_] = self._load_model_design(
                model_name, id_
            )

        return self._cached_designs[model_name][id_]

    def get_losses(self, model_name: str, id_: int) -> Dict:
        """Get optimization trajectory for a specific design."""
        return self._load_model_losses(model_name, id_)

    def get_problem(self, id_: int) -> Optional[Dict]:
        """Get problem definition for a specific ID."""
        if id_ not in self._cached_problems:
            # Create iterator with batch size 1
            iterator = self.iterator_fn(batch_size=1)

            for sample in iterator:
                if sample["id"][0] == id_:
                    # Extract the first item from each batch dimension
                    problem = jt.map(lambda x: x[0], sample)
                    self._cached_problems[id_] = problem
                    return problem

            return None

        return self._cached_problems[id_]

    def get_problems(self, ids: List[int]) -> Dict[int, Dict]:
        """Get problem definitions for a list of IDs."""
        problems = {}
        for id_ in ids:
            problem = self.get_problem(id_)
            if problem is not None:
                problems[id_] = problem
            else:
                print(f"Warning: Problem with ID {id_} not found")
        return problems

    def summarize_statistics(self) -> pd.DataFrame:
        """Compute summary statistics for all models."""
        models = self.get_available_models()
        stats = []

        for model in models:
            df = self._load_model_results(model)
            stats.append(
                {
                    "model": model,
                    "mean_loss": df["loss"].mean(),
                    "std_loss": df["loss"].std(),
                    "mean_steps": df["steps"].mean(),
                    "mean_compliance": df["compliance"].mean(),
                    "mean_volume": df["volume"].mean(),
                }
            )

        return pd.DataFrame(stats)

    @classmethod
    def from_path(
        cls,
        results_path: Path,
        dataset_name: str,
        steps: int,
        mma_path: Optional[Path] = None,
    ) -> "MetaTestResults":
        """Create instance from path configuration."""
        return cls(
            results_path=results_path,
            dataset_name=dataset_name,
            steps=steps,
            mma_path=mma_path,
        )
