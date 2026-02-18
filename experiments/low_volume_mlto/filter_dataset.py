"""Create a filtered dataset directory with symlinks for tasks with VF in [0.2, 0.4]."""

from pathlib import Path

import numpy as np
from omegaconf import OmegaConf

VF_MIN = 0.2
VF_MAX = 0.4

SUFFIXES = [
    "_forces.npy",
    "_normals.npy",
    "_target_vf.npy",
    "_reference_compliance.npy",
    "_strain_energy.npy",
    "_id.npy",
]


def main():
    root = Path(__file__).resolve().parents[2]
    src_path = root / "data" / "to" / "train"
    dst_path = root / "data" / "to" / "train_low_vf"

    dst_path.mkdir(parents=True, exist_ok=True)

    vf_files = sorted(src_path.glob("*_target_vf.npy"))
    linked_tasks = 0
    linked_files = 0

    for vf_file in vf_files:
        vf = float(np.load(vf_file))
        if not (VF_MIN <= vf <= VF_MAX):
            continue

        # Extract problem prefix (e.g. "problem_000123")
        prefix = vf_file.name.removesuffix("_target_vf.npy")
        linked_tasks += 1

        for suffix in SUFFIXES:
            src_file = src_path / f"{prefix}{suffix}"
            dst_file = dst_path / f"{prefix}{suffix}"
            if dst_file.exists() or dst_file.is_symlink():
                dst_file.unlink()
            dst_file.symlink_to(src_file)
            linked_files += 1

    print(f"Linked {linked_tasks} tasks ({linked_files} files) into {dst_path}")

    # Create the dataset YAML config
    train_cfg = OmegaConf.load(root / "data" / "to" / "train.yaml")
    train_cfg.name = "train_low_vf"
    yaml_path = root / "data" / "to" / "train_low_vf.yaml"
    OmegaConf.save(train_cfg, yaml_path)
    print(f"Saved dataset config to {yaml_path}")


if __name__ == "__main__":
    main()
