"""
Remove specific sample IDs from meta-testing results so they get re-evaluated
on the next run.

Deletes matching rows from metrics.csv and removes associated design/loss files.
Reads resampled IDs from the manifest (resampled_ids.json) written by
resample_degenerate.py.

Usage:
    python invalidate_samples.py <results_dir> --from-dataset test_cr_ood
    python invalidate_samples.py <results_dir> --ids 453 810
"""

import argparse
import json
from pathlib import Path

import pandas as pd


DATA_DIR = Path(__file__).resolve().parents[2] / "data" / "to"


def load_resampled_ids(dataset_name):
    """Read the manifest written by resample_degenerate.py."""
    manifest = DATA_DIR / dataset_name / "resampled_ids.json"
    if not manifest.exists():
        print(f"No manifest at {manifest} — nothing to invalidate for {dataset_name}.")
        return []
    return json.loads(manifest.read_text())


def invalidate(results_dir, ids_to_remove):
    results_dir = Path(results_dir)
    metrics_file = results_dir / "metrics.csv"

    if not metrics_file.exists():
        print(f"No metrics.csv found at {results_dir}, nothing to do.")
        return

    df = pd.read_csv(metrics_file)
    ids_set = set(ids_to_remove)

    before = len(df)
    removed = df[df["id"].isin(ids_set)]
    df = df[~df["id"].isin(ids_set)]
    after = len(df)

    removed_ids = sorted(removed["id"].astype(int).tolist())

    if removed_ids:
        df.to_csv(metrics_file, index=False)
        print(f"Removed {before - after} rows from metrics.csv: {removed_ids}")
    else:
        print(f"No matching IDs found in {metrics_file}.")
        return

    # Clean up associated files
    for sid in removed_ids:
        for subdir in ("designs", "losses"):
            f = results_dir / subdir / f"{sid}.npy"
            if f.exists():
                f.unlink()
                print(f"  Deleted {f}")


def main():
    parser = argparse.ArgumentParser(
        description="Invalidate sample results so they get re-evaluated"
    )
    parser.add_argument("results_dir", help="Path to results dir (contains metrics.csv)")
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--ids", nargs="+", type=int, help="Sample IDs to invalidate")
    group.add_argument(
        "--from-dataset", type=str,
        help="Read resampled IDs from the dataset's resampled_ids.json manifest",
    )
    args = parser.parse_args()

    ids = args.ids if args.ids else load_resampled_ids(args.from_dataset)
    if not ids:
        return
    print(f"Invalidating {len(ids)} sample(s) in {args.results_dir}")
    invalidate(args.results_dir, ids)


if __name__ == "__main__":
    main()
