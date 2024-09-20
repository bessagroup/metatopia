import glob
import os
from pathlib import Path

import numpy as np


def process_files(directory, remove_npz=False):
    """
    Processes all .npz files in the specified directory.

    Args:
    directory (str): Path to the directory containing .npz files.
    remove_npz (bool): Whether to remove .npz files after processing.
    """
    # Get a list of all .npz files in the directory
    npz_files = glob.glob(os.path.join(directory, "*.npz"))
    processed_ids = set()

    # Process each .npz file
    for npz_file in npz_files:
        # Load the .npz file
        data = np.load(npz_file)

        # Create a new .npy filename
        base_filename = os.path.splitext(os.path.basename(npz_file))[0]

        # Create problem id by splitting the filename on _
        id = int(base_filename.split("_")[1])

        # Iterate through each key in the .npz file
        for key in data.keys():
            if key == "id":
                continue
            npy_filename = base_filename + f"_{key}.npy"
            save_path = os.path.join(os.path.dirname(npz_file), npy_filename)
            print(save_path)

            # Save the data under the current key to a .npy file
            np.save(save_path, data[key])

        if id in processed_ids:
            continue

        # Save problem id to a separate .npy file
        save_path = os.path.join(
            os.path.dirname(npz_file), base_filename + "_id.npy"
        )
        np.save(save_path, id)
        processed_ids.add(id)

        # Optionally remove the .npz file
        if remove_npz:
            os.remove(npz_file)
            print(f"Removed {npz_file}")


def add_problem_ids(
    directory,
):
    """
    Processes all .npy files in the specified directory and add problem ids.
    """
    # Get a list of all .npy files in the directory
    npy_files = glob.glob(os.path.join(directory, "*.npy"))

    processed_ids = set()

    # Process each .npy file
    for npy_file in npy_files:
        base_filename = os.path.splitext(os.path.basename(npy_file))[0]

        # Create problem id by splitting the filename on _
        id = int(base_filename.split("_")[1])

        if id in processed_ids:
            continue

        # Save problem id to a separate .npy file
        save_path = os.path.join(
            os.path.dirname(npy_file),
            "_".join(base_filename.split("_")[:2]) + "_id.npy",
        )
        np.save(save_path, id)
        processed_ids.add(id)


if __name__ == "__main__":
    data_path = Path(os.getcwd()) / "upscaled"
    data_path.mkdir(exist_ok=True, parents=True)
    process_files(data_path, remove_npz=True)
