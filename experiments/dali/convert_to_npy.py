import os
import numpy as np


def convert_npz_to_npy(directory):
    # List all files in the directory
    for filename in os.listdir(directory):
        # Check if the file is a .npz file
        if filename.endswith(".npz"):
            # Construct full file path
            file_path = os.path.join(directory, filename)
            # Load the .npz file
            data = np.load(file_path)
            # Iterate through each item in the .npz file
            for key in data:
                # Construct the new .npy file path
                new_filename = f"{os.path.splitext(filename)[0]}_{key}.npy"
                new_file_path = os.path.join(directory, new_filename)
                # Save the array as .npy
                np.save(new_file_path, data[key])


# Usage
directory = "experiments/dali/g_data/dataset_1k/dataset_1k"
convert_npz_to_npy(directory)
