import numpy as np

from typing import NamedTuple


# from metatopia.dataset.generate_dataset import random_problem
import metatopia as mtp

p_edge = 100.0

random_vf = 0.5


class TopOptConfig(NamedTuple):
    Nx: int
    Ny: int
    Lx: float
    Ly: float
    young: float
    poisson: float
    young_min: float
    penalty: float
    r_min: float


def run_test(rx=0.0, ry=0.0):

    Nx = int(64 * 2**rx)
    Ny = int(64 * 2 ** ry)

    to_cfg = TopOptConfig(
        Nx=Nx,
        Ny=Ny,
        Lx=32.0,
        Ly=32.0,
        young=1.0,
        poisson=0.3,
        young_min=1e-9,
        penalty=3.0,
        r_min=2.0,
    )

    domain_shape = (Nx, Ny)
    print('Domain shape: ' + str(domain_shape))

    def validation_problem(Nx, Ny, force_dir='x'):
        normals = np.zeros((Ny + 1, Nx + 1, 2))

        normals[0, :, 0] = 1.0
        normals[0, :, 1] = 1.0

        forces = np.zeros((Ny + 1, Nx + 1, 2))

        if force_dir == 'x':
            forces[-1, :, 0] = 1.0
        elif force_dir == 'y':
            forces[-1, :, 1] = 1.0

        # forces = forces.#reshape(-1, 2)
        # normals = normals.#reshape(-1, 2)

        return {
            "normals": normals,
            "forces": forces,
            "target_vf": 0.5,
            "strain_energy": 100.0,
        }

    problem = validation_problem(Nx, Ny, force_dir='x')

    x = np.ones(domain_shape)
    forces = problem["forces"]
    normals = problem["normals"]
    normals = np.ravel(normals)
    forces = np.ravel(forces)
    fixdofs = np.flatnonzero(normals.ravel())
    alldofs = np.arange(2 * (to_cfg.Nx + 1) * (to_cfg.Ny + 1))
    freedofs = np.sort(list(set(alldofs) - set(fixdofs)))

    # H =  scale_y #= args['height'] / args['nely']
    # W = scale_x # args['width'] / args['nelx']

    ke = mtp.solver.fem_cvxopt.get_stiffness_matrix(
        to_cfg.young, to_cfg.poisson,
        scale_x=to_cfg.Nx/to_cfg.Lx,
        scale_y=to_cfg.Ny/to_cfg.Ly
    )

    u = mtp.solver.fem_cvxopt.displace_cvxopt(
        x,
        ke,
        forces,
        freedofs,
        fixdofs,
        penalty=to_cfg.penalty,
        E_min=to_cfg.young_min,
        E_0=to_cfg.young,
    )
    u = u.reshape((Nx+1, Ny+1, 2))
    print('Ux min: ' + str(np.min(u[:, :, 0])))
    print('Ux max: ' + str(np.max(u[:, :, 0])))
    print('Uy min: ' + str(np.min(u[:, :, 1])))
    print('Uy max: ' + str(np.max(u[:, :, 1])))


for i in range(3):
    print('Refinement level: {i}')

    run_test(i, i)

print('Done')
