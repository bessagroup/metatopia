"""Count tasks in the training dataset that fall in the low volume fraction range [0.2, 0.4]."""

from collections import Counter
from pathlib import Path

import numpy as np

VF_MIN = 0.2
VF_MAX = 0.4


def main():
    data_path = Path(__file__).resolve().parents[2] / "data" / "to" / "train"

    vf_files = sorted(data_path.glob("*_target_vf.npy"))
    total_tasks = len(vf_files)

    vf_counter = Counter()
    in_range_count = 0

    for vf_file in vf_files:
        vf = float(np.load(vf_file))
        vf_rounded = round(vf, 2)
        vf_counter[vf_rounded] += 1
        if VF_MIN <= vf <= VF_MAX:
            in_range_count += 1

    print(f"Total tasks: {total_tasks}")
    print(f"Tasks in [{VF_MIN}, {VF_MAX}]: {in_range_count}")
    print(f"\nBreakdown by volume fraction (rounded to 2dp):")
    for vf in sorted(vf_counter.keys()):
        marker = " <--" if VF_MIN <= vf <= VF_MAX else ""
        print(f"  VF={vf:.2f}: {vf_counter[vf]} tasks{marker}")


if __name__ == "__main__":
    main()
