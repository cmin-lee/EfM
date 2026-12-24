"""Material from tracked points with the point-based Transformer backbone and the space-time weak-form solve.

The points of the initial shape are the model's tokens and also the material points of the solve: each carries its
predicted position and F and an equal share of the volume of the initial shape, and the weak form is assembled on the
grid of the benchmark simulator. The initial state (frame 0) is known and observes every surface point.
"""
import numpy as np
import torch

from ..observation.points import surface_points
from ..readout import ParticleProblem, solve_lame
from ..simulators import DISCRETIZATIONS
from ..utils import lame_to_E_nu
from .canon import Canon

CONTACT_BAND = 2.5        # contact band height in grid layers above the floor layer


def volume(points):
    """Volume of the initial shape from its point cloud: occupancy of a grid of half the median point spacing (cells
    within half a spacing of a point), closed twice and hole-filled."""
    from scipy import ndimage
    from scipy.spatial import cKDTree
    X = np.asarray(points, np.float64)
    tree = cKDTree(X)
    h = float(np.median(tree.query(X, k=2)[0][:, 1]))
    s = 0.5 * h
    lo = X.min(0) - 2 * h
    dims = np.ceil((X.max(0) + 2 * h - lo) / s).astype(int)
    ii = np.stack(np.meshgrid(*[np.arange(d) for d in dims], indexing="ij"), -1).reshape(-1, 3)
    occ = (tree.query(lo + (ii + 0.5) * s, k=1)[0] < 0.5 * h).reshape(dims)
    occ = ndimage.binary_fill_holes(ndimage.binary_closing(occ, iterations=2))
    return float(occ.sum() * s ** 3)


@torch.no_grad()
def predict_all(net, rest, obs, vis, surface):
    """World positions [T, N, 3] and F [T, N, 3, 3] of the points `rest` at every frame."""
    canon = Canon(rest, obs, vis)
    canon.floor_y = float(obs[..., 1][vis].min())           # floor height: lowest observed point over the sequence
    xs, Fs = [], []
    for t in range(obs.shape[0]):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            x, F = net(canon, t, surface)
        xs.append(x.float())
        Fs.append(F.float())
    x, F = torch.stack(xs), torch.stack(Fs)
    x[0], F[0] = rest, torch.eye(3, device=F.device).expand_as(F[0])
    return x, F


@torch.no_grad()
def estimate_material(net, X0, obs, vis, frame_dt, density, gravity, grid_dx):
    """Young's modulus, Poisson's ratio and the relative residual of the solve.

    X0 [N, 3] initial points, obs [T, N, 3] observed positions, vis [T, N] observed flags (frame 0 is ignored: the
    initial state is known), grid_dx the grid spacing of the simulator the scene is compared with.
    """
    dev = "cuda"
    X0 = np.asarray(X0, np.float64)
    surf = surface_points(X0) | np.asarray(vis[1:]).any(0)
    vis = np.array(vis, copy=True)
    vis[0] = surf
    obs = np.array(obs, copy=True)
    obs[0] = X0
    rest = torch.tensor(X0, device=dev, dtype=torch.float32)
    vis_t = torch.tensor(vis, device=dev)
    x, F = predict_all(net, rest, torch.tensor(obs, device=dev, dtype=torch.float32), vis_t, torch.tensor(surf, device=dev))
    if not (torch.isfinite(F).all() and torch.isfinite(x).all()):
        return float("nan"), float("nan"), float("nan")
    x, F = x.double(), F.double()
    problem = ParticleProblem(x.cpu().numpy(), volume(X0) / len(X0), frame_dt, density, gravity, grid_dx)
    floor = float(x[vis_t][:, 1].min())                     # lowest predicted position of an observed point
    mu, lam, relres = solve_lame(problem, DISCRETIZATIONS["mpm"](), F, x, grid_dx, band=CONTACT_BAND, floor=floor,
                                 fit="feasible")
    E, nu = lame_to_E_nu(mu, lam)
    return E, nu, relres
