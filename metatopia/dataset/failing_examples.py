import os

import matplotlib.pyplot as plt
import numpy as np


# Directory containing the compliance files
data_path = "dataset_big"

# List of flagged compliance values
flagged_compliances = [
    81.08547056256987,
    1493.3308131366252,
    533.0029345345207,
    1155.302892072513,
    890.121117944813,
    559.1204050352572,
    397.47721940033443,
    2910.3411337804864,
    1974.8069005538493,
    185.69515653597063,
    165.5360955438939,
    104.32734331318062,
    113.60354046835674,
    620.8617273318333,
    101.04438577247852,
    2954.628133512827,
    1291.7499750799077,
    1058.574276064082,
    228.53741793554835,
    1398.7447496660898,
    402.786674390445,
    100.56756960901116,
    138.82433884249335,
]  # Add more flagged values as needed


# Function to find and print files with flagged compliance values

file_names = []


def find_flagged_files(data_path, flagged_compliances):
    for file_name in os.listdir(data_path):
        if file_name.endswith("_reference_compliance.npy"):
            file_path = os.path.join(data_path, file_name)
            compliance_value = np.load(file_path)
            if any(
                np.isclose(compliance_value, flag)
                for flag in flagged_compliances
            ):
                print(f"Flagged compliance value found in file: {file_name}")
                file_names.append(file_name)

    return file_names


def plot_strain_energy_field(file_name, data_path, image_shape):
    base_name = file_name.split("_reference_compliance.npy")[0]
    strain_energy_file = os.path.join(
        data_path, f"{base_name}_strain_energy.npy"
    )

    if os.path.exists(strain_energy_file):
        strain_energy = np.load(strain_energy_file)
        if strain_energy.size != image_shape[0] * image_shape[1]:
            print(
                f"Unexpected shape for strain energy data in file: {strain_energy_file}"
            )
            return

        strain_energy = strain_energy.reshape(image_shape)

        plt.imshow(strain_energy, cmap="viridis")
        plt.colorbar()
        plt.title(f"Strain Energy Field for {base_name}")
        plt.show()
    else:
        print(f"Strain energy file {strain_energy_file} not found.")


def check_collinearity(points):
    """Check if any set of three points in the list are collinear using vector cross product."""
    points = np.array(points)
    if len(points) < 3:
        return False, []
    for i in range(len(points) - 2):
        p1, p2, p3 = points[i], points[i + 1], points[i + 2]
        # Create vectors
        v1 = p2 - p1
        v2 = p3 - p1
        # Calculate the cross product (only z component needed for 2D)
        cross_product = np.cross(v1, v2)
        if np.abs(cross_product) < 1e-6:
            return True
    return False


def plot_forces_and_normals(file_name, data_path, image_shape):
    base_name = file_name.split("_reference_compliance.npy")[0]
    forces_file = os.path.join(data_path, f"{base_name}_forces.npy")
    normals_file = os.path.join(data_path, f"{base_name}_normals.npy")

    if not os.path.exists(forces_file):
        print(f"Force file {forces_file} not found.")
        return

    if not os.path.exists(normals_file):
        print(f"Normal file {normals_file} not found.")
        return

    forces = np.load(forces_file)
    normals = np.load(normals_file)

    if forces.shape != (
        image_shape[0],
        image_shape[1],
        2,
    ) or normals.shape != (image_shape[0], image_shape[1], 2):
        print(f"Unexpected shape for forces or normals in file: {base_name}")
        return

    fig, ax = plt.subplots()
    ax.imshow(
        np.zeros(image_shape[:2]), cmap="gray", alpha=0
    )  # Background for visibility

    # Plot forces
    bc_points = []
    for y in range(image_shape[0]):
        for x in range(image_shape[1]):
            if np.any(forces[y, x] != 0):
                bc_points.append([x, y])
                ax.plot(x, y, "ro", label="forces")  # Red points for forces

    # Plot normals (supports)
    for y in range(image_shape[0]):
        for x in range(image_shape[1]):
            if np.any(normals[y, x] != 0):
                if normals[y, x, 0] != 0 and normals[y, x, 1] != 0:
                    bc_points.append([x, y])
                    ax.plot(x, y, "yo", label="xy support")
                elif normals[y, x, 0] != 0:
                    bc_points.append([x, y])
                    ax.plot(
                        x, y, "go", label="x support"
                    )  # Green points for x-component of normals
                elif normals[y, x, 1] != 0:
                    bc_points.append([x, y])
                    ax.plot(
                        x, y, "bo", label="y support"
                    )  # Blue points for y-component of normals

    # Check for collinearity
    collinear = check_collinearity(bc_points)

    ax.set_xlim(-1, image_shape[1])
    ax.set_ylim(image_shape[0], -1)
    ax.set_aspect("equal")
    plt.title(f"Supports and Forces for {base_name} (colinear: {collinear})")
    handles, labels = ax.get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(
        by_label.values(),
        by_label.keys(),
        loc="center left",
        bbox_to_anchor=(1, 0.5),
    )
    plt.show()


# Run the function

data_path = "experiments/topology_optimisation/data/full/train"
file_names = find_flagged_files(data_path, flagged_compliances)

for file_name in file_names:
    # plot_strain_energy_field(file_name, data_path, (64, 64))
    plot_forces_and_normals(file_name, data_path, (65, 65))
