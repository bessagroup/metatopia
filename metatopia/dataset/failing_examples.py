import os

import matplotlib.pyplot as plt
import numpy as np


# Directory containing the compliance files
data_path = "dataset_big"


def find_flagged_files(data_path, flagged_files, suffix):
    file_names = []
    for file_name in os.listdir(data_path):
        if file_name.endswith(suffix):
            file_path = os.path.join(data_path, file_name)
            value = np.load(file_path)
            if any(
                np.isclose(value, flagged_value)
                for flagged_value in flagged_files
            ):
                base_name = file_name.replace(suffix, "")
                print(f"Flagged values found in file: {base_name}")

                file_names.append(base_name)

    return file_names


def get_properties(data_path, file_names, suffix):
    """
    Takes a list of file names and returns a list of numpy arrays containing the data
    corresponding to the suffix.
    """

    data = []
    for file_name in file_names:
        file_path = os.path.join(data_path, f"{file_name}{suffix}")
        value = np.load(file_path)
        data.append(value)

    return data


def plot_strain_energy_field(strain_energy):
    plt.imshow(strain_energy, cmap="viridis")
    plt.colorbar()
    plt.title("Strain Energy Field")
    plt.show()


# def check_collinearity(points):
#     """Check if any set of three points in the list are collinear using vector cross product."""
#     points = np.array(points)
#     if len(points) < 3:
#         return False, []
#     for i in range(len(points) - 2):
#         p1, p2, p3 = points[i], points[i + 1], points[i + 2]
#         # Create vectors
#         v1 = p2 - p1
#         v2 = p3 - p1
#         # Calculate the cross product (only z component needed for 2D)
#         cross_product = np.cross(v1, v2)
#         if np.abs(cross_product) < 1e-6:
#             return True
#     return False


# def plot_forces_and_normals(file_name, data_path, image_shape):
#     base_name = file_name.split("_reference_compliance.npy")[0]
#     forces_file = os.path.join(data_path, f"{base_name}_forces.npy")
#     normals_file = os.path.join(data_path, f"{base_name}_normals.npy")

#     if not os.path.exists(forces_file):
#         print(f"Force file {forces_file} not found.")
#         return

#     if not os.path.exists(normals_file):
#         print(f"Normal file {normals_file} not found.")
#         return

#     forces = np.load(forces_file)
#     normals = np.load(normals_file)

#     if forces.shape != (
#         image_shape[0],
#         image_shape[1],
#         2,
#     ) or normals.shape != (image_shape[0], image_shape[1], 2):
#         print(f"Unexpected shape for forces or normals in file: {base_name}")
#         return

#     fig, ax = plt.subplots()
#     ax.imshow(
#         np.zeros(image_shape[:2]), cmap="gray", alpha=0
#     )  # Background for visibility

#     # Plot forces
#     force_indices = np.argwhere(np.any(forces != 0, axis=2))
#     for y, x in force_indices:
#         fx, fy = forces[y, x]
#         print(f"Force at ({x}, {y}): ({fx}, {fy})")
#         ax.quiver(x, y, fx, fy, label="forces")

#     # Plot normals (supports)
#     normal_indices = np.argwhere(np.any(normals != 0, axis=2))
#     bc_points = []
#     for y, x in normal_indices:
#         bc_points.append([x, y])
#         if normals[y, x, 0] != 0 and normals[y, x, 1] != 0:
#             ax.plot(x, y, "yo", label="xy support")
#         elif normals[y, x, 0] != 0:
#             ax.plot(
#                 x, y, "go", label="x support"
#             )  # Green points for x-component of normals
#         elif normals[y, x, 1] != 0:
#             ax.plot(
#                 x, y, "bo", label="y support"
#             )  # Blue points for y-component of normals

#     # Check for collinearity
#     collinear = check_collinearity(bc_points)

#     ax.set_xlim(-1, image_shape[1])
#     ax.set_ylim(image_shape[0], -1)
#     ax.set_aspect("equal")
#     plt.title(f"Supports and Forces for {base_name} (colinear: {collinear})")
#     handles, labels = ax.get_legend_handles_labels()
#     by_label = dict(zip(labels, handles))
#     plt.legend(
#         by_label.values(),
#         by_label.keys(),
#         loc="center left",
#         bbox_to_anchor=(1, 0.5),
#     )
#     plt.show()


# def find_files_with_nan_strain_energy(data_path):
#     file_names = []

#     for file_name in os.listdir(data_path):
#         if file_name.endswith("_strain_energy.npy"):
#             file_path = os.path.join(data_path, file_name)
#             compliance_path = file_path.replace(
#                 "_strain_energy.npy", "_reference_compliance.npy"
#             )
#             strain_energy = np.load(file_path)
#             compliance = np.load(compliance_path)

#             if np.isnan(strain_energy).any():
#                 base_name = file_name.replace("_strain_energy.npy", "")
#                 print(f"NaN compliance value found in file: {base_name}")
#                 print(f"Reference compliance value: {compliance}")
#                 file_names.append(base_name)

#     return file_names


# Run the function


# file_names = ["problem_000002_reference_compliance.npy"]

# for file_name in file_names:
#     # plot_strain_energy_field(file_name, data_path, (64, 64))
#     plot_forces_and_normals(file_name, data_path, (65, 65))


if __name__ == "__main__":
    flagged_volumes = [
        0.48964778,
        0.14776757,
        0.48680061,
        0.24190257,
        0.34611178,
    ]
    data_path = "experiments/topology_optimisation/data/new/train"

    file_names = find_flagged_files(
        data_path, flagged_volumes, "_target_vf.npy"
    )

    strain_energies = get_properties(
        data_path, file_names, "_strain_energy.npy"
    )

    print(strain_energies)

    for strain_energy in strain_energies:
        plot_strain_energy_field(strain_energy)

    # file_names = find_files_with_nan_strain_energy(data_path)
    # print(f"Found {len(file_names)} files with NaN strain energy values:")
    # print(file_names)
