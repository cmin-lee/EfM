"""Material of a real capture from the tracked trajectory of its registered mesh, with the F-GNN and the space-time
weak-form solve of the benchmarks. The whole surface is observed, and the contact band uses the 12.5 mm grid of the
benchmark simulator."""
import numpy as np
import torch

from ..fgnn import harmonic_fill, predict_interior_F
from ..readout import WeakFormProblem, solve_lame
from ..simulators import DISCRETIZATIONS
from ..utils import lame_to_E_nu

GRID_DX = 0.0125
DENSITY = 1000.0


def estimate_material(net, mesh, traj, frame_dt):
    """E, nu and the relative residual from the mesh trajectory traj [T, N, 3]."""
    surface = np.repeat(mesh.rest[None], len(traj), 0)
    surface[:, mesh.surface_nodes] = traj[:, mesh.surface_nodes]
    vis = np.repeat(mesh.is_surface[None], len(traj), 0)
    filled = harmonic_fill(surface, vis, mesh)
    F, _ = predict_interior_F(net, mesh, torch.tensor(filled, device="cuda", dtype=torch.float32),
                              torch.tensor(vis, device="cuda"))
    problem = WeakFormProblem(mesh, traj, frame_dt, DENSITY)
    positions = torch.tensor(filled, device="cuda", dtype=torch.float64)
    mu, lam, relres = solve_lame(problem, DISCRETIZATIONS["mpm"](), F.double(), positions, GRID_DX, fit="feasible_grid")
    return lame_to_E_nu(mu, lam) + (relres,)
