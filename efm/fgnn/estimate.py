"""Material of one benchmark sequence from the trajectory of its visible surface: observation, harmonic fill, F-GNN and
the space-time weak-form solve."""
import time

import numpy as np
import torch

from ..observation import observe
from ..readout import WeakFormProblem, solve_lame
from ..simulators import DISCRETIZATIONS
from ..utils import lame_to_E_nu
from . import harmonic_fill, predict_interior_F


def estimate_material(clip, net, n_observed_frames, grid_dx, discretization="mpm", interior_field="fgnn"):
    """Young's modulus and Poisson's ratio of one sequence from the trajectory of its visible surface."""
    mesh = clip["mesh"]
    traj = clip["trajectory"][:n_observed_frames]
    surface = np.repeat(mesh.rest[None], len(traj), 0)
    surface[:, mesh.surface_nodes] = traj[:, mesh.surface_nodes]
    timing = {}

    t0 = time.perf_counter()
    visible = observe(surface, mesh, clip["cameras"], clip["projections"], clip["image_size"])
    filled = harmonic_fill(surface, visible, mesh)
    timing["fill"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    H = torch.tensor(filled, device="cuda", dtype=torch.float32)
    F_net, F_fill = predict_interior_F(net, mesh, H, torch.tensor(visible, device="cuda"))
    F = (F_net if interior_field == "fgnn" else F_fill).double()
    torch.cuda.synchronize()
    timing["fgnn"] = time.perf_counter() - t0

    t0 = time.perf_counter()
    problem = WeakFormProblem(mesh, filled, clip["frame_dt"], clip["density"])
    positions = torch.tensor(filled, device="cuda", dtype=torch.float64)
    mu, lam, relres = solve_lame(problem, DISCRETIZATIONS[discretization](), F, positions, grid_dx)
    torch.cuda.synchronize()
    timing["solve"] = time.perf_counter() - t0

    E, nu = lame_to_E_nu(mu, lam)
    return dict(mu=mu, lam=lam, E=E, nu=nu, relres=relres, time=timing)
