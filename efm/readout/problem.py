import numpy as np
import torch

from .windows import spatial_windows, temporal_windows


def _min_dihedral_deg(P):
    normals = []
    for a, b, c in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        n = torch.cross(P[:, b] - P[:, a], P[:, c] - P[:, a], dim=1)
        normals.append(n / (n.norm(dim=1, keepdim=True) + 1e-30))
    normals = torch.stack(normals, 1)
    m = torch.full((len(P),), 180., device=P.device, dtype=P.dtype)
    for i, j in ((0, 1), (0, 2), (1, 2), (0, 3), (1, 3), (2, 3)):
        m = torch.minimum(m, 180 - torch.rad2deg(torch.arccos((normals[:, i] * normals[:, j]).sum(1).clamp(-1, 1))))
    return m


class WeakFormProblem:
    """Everything the space-time weak form needs that does not depend on F: masses, windows and masks.

    positions [T, N, 3] are the filled positions of all nodes, whose first frame is the rest state. Elements that are slivers
    (smallest dihedral angle below `min_dihedral`) or invert in any frame are left out, and rows are
    written only at interior nodes.
    """

    def __init__(self, mesh, positions, frame_dt, density=1000.0, n_spatial=100, n_temporal=20,
                 radius_frac=0.3, min_dihedral=15.0, device="cuda"):
        dt = torch.float64
        self.mesh, self.frame_dt, self.density, self.device = mesh, float(frame_dt), float(density), device
        pos = torch.tensor(np.asarray(positions, np.float64), device=device, dtype=dt)
        self.n_frames = pos.shape[0]
        tet = torch.tensor(mesh.tet, device=device)
        self.tet = tet
        rest = pos[0]
        Dm = torch.stack([rest[tet[:, k]] - rest[tet[:, 0]] for k in (1, 2, 3)], 2)
        vol = torch.det(Dm) / 6.0
        mass = torch.zeros(mesh.n_nodes, device=device, dtype=dt)
        for k in range(4):
            mass.index_add_(0, tet[:, k], 1000.0 * vol.abs() / 4.0)
        self.mass = mass * (self.density / 1000.0)
        self.gravity = torch.tensor(mesh.gravity, device=device, dtype=dt)

        never_inverted = torch.ones(len(tet), dtype=torch.bool, device=device)
        for f in range(self.n_frames):
            p = pos[f]
            Ds = torch.stack([p[tet[:, k]] - p[tet[:, 0]] for k in (1, 2, 3)], 2)
            never_inverted &= torch.linalg.det(Ds) > 0
        self.valid = (_min_dihedral_deg(rest[tet]) > min_dihedral) & (vol.abs() > 1e-9) & never_inverted

        surface = torch.zeros(mesh.n_nodes, dtype=torch.bool, device=device)
        surface[torch.tensor(mesh.surface_faces.reshape(-1), device=device)] = True
        n_invalid = torch.zeros(mesh.n_nodes, device=device, dtype=dt)
        for k in range(4):
            n_invalid.index_add_(0, tet[:, k], (~self.valid).to(dt))
        self.interior = torch.nonzero((self.mass > 1e-12) & ~surface & (n_invalid <= 100)).squeeze(1)

        self.phi, self.phi_dd = temporal_windows(self.n_frames, self.frame_dt, n_temporal, radius_frac, device)
        self.psi = spatial_windows(rest[self.interior], n_spatial, radius_frac)


class ParticleProblem:
    """The weak form with points as material points, without a mesh (the Transformer backbone).

    Every point carries its own F, so no element-to-node averaging is needed, every point gets rows, and the grid
    uses the spacing `grid_dx` of the simulator the scene is compared with.
    """

    def __init__(self, positions, particle_volume, frame_dt, density, gravity, grid_dx, n_spatial=100, n_temporal=20,
                 radius_frac=0.3, device="cuda"):
        dt = torch.float64
        pos = torch.tensor(np.asarray(positions, np.float64), device=device, dtype=dt)
        self.frame_dt, self.density, self.device, self.grid_dx = float(frame_dt), float(density), device, float(grid_dx)
        self.n_frames, n = pos.shape[:2]
        self.tet = None
        self.mass = torch.full((n,), float(density) * float(particle_volume), device=device, dtype=dt)
        self.gravity = torch.tensor(np.asarray(gravity, np.float64), device=device, dtype=dt)
        self.interior = torch.arange(n, device=device)
        self.phi, self.phi_dd = temporal_windows(self.n_frames, self.frame_dt, n_temporal, radius_frac, device)
        self.psi = spatial_windows(pos[0][self.interior], n_spatial, radius_frac)
