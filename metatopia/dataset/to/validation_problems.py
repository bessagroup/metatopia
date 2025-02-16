import numpy as np


Y=1
X=0

def mbb_beam(width, height, target_vf):
    normals = np.zeros((width + 1, height + 1, 2))
    normals[-1, -1, 1] = 1
    normals[0, :, 0] = 1
    forces = np.zeros((width + 1, height + 1, 2))
    forces[0, 0, 1] = -1

    return {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "id": 0,
        "reference_compliance": 1.0,
        "strain_energy": None,
    }


def cantilever_beam(width, height, target_vf, force_y=1):
    normals = np.zeros((width + 1, height + 1, 2))
    normals[0, :, :] = 1

    forces = np.zeros((width + 1, height + 1, 2))
    forces[-1, round((1 - force_y) * height), 1] = -1

    return {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "id": 0,
        "reference_compliance": 1.0,
        "strain_energy": None,
    }



def tensile(width, height, target_vf):
    normals = np.zeros((width + 1, height + 1, 2))
    normals[0, :, :] = 1

    forces = np.zeros((width + 1, height + 1, 2))
    forces[-1, round(0.5 * height), 0] = -1

    return {
        "normals": normals,
        "forces": forces,
        "target_vf": target_vf,
        "id": 0,
        "reference_compliance": 1.0,
        "strain_energy": None,
    }
