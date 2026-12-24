import numpy as np
import scipy.sparse as sp
import torch


class TetMesh:
    """Tetrahedral mesh of an object in its rest state, with the quantities the F-GNN and the readout share."""

    def __init__(self, rest, tet, surface_faces, gravity=(0.0, -9.8, 0.0), device="cuda"):
        self.device = device
        self.rest = np.asarray(rest, dtype=np.float64)
        self.tet = np.asarray(tet, dtype=np.int64)
        self.surface_faces = np.asarray(surface_faces, dtype=np.int64)
        self.gravity = np.asarray(gravity, dtype=np.float64)
        self.n_nodes = len(self.rest)
        self.n_tets = len(self.tet)

        self.surface_nodes = np.unique(self.surface_faces)
        self.is_surface = np.zeros(self.n_nodes, bool)
        self.is_surface[self.surface_nodes] = True
        self.interior_nodes = np.nonzero(~self.is_surface)[0]

        edges = set()
        for t in self.tet:
            for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3)):
                edges.add((min(t[a], t[b]), max(t[a], t[b])))
        self.edges = np.array(sorted(edges))
        adj = sp.csr_matrix((np.ones(len(self.edges)), (self.edges[:, 0], self.edges[:, 1])),
                            shape=(self.n_nodes, self.n_nodes))
        adj = adj + adj.T
        self.laplacian = (sp.diags(np.asarray(adj.sum(1)).ravel()) - adj).tocsr()

        f32 = torch.float32
        self.tet_t = torch.tensor(self.tet, device=device)
        self.rest_t = torch.tensor(self.rest, device=device, dtype=f32)
        r = self.rest_t
        self.Dm = torch.stack([r[self.tet_t[:, k]] - r[self.tet_t[:, 0]] for k in (1, 2, 3)], 2)
        self.Dm_inv = torch.linalg.inv(self.Dm.double()).to(f32)
        self.rest_volume = (torch.det(self.Dm.double()).abs() / 6.0).to(f32)
        self.nondegenerate = self.rest_volume > self.rest_volume.median() * 0.05

        self.object_size = float((self.rest.max(0) - self.rest.min(0)).mean())
        self.rest_normalized = torch.tensor((self.rest - self.rest.mean(0)) / self.object_size, device=device, dtype=f32)
        corners = self.rest_t[self.tet_t]
        self.corner_offsets = (corners - corners.mean(1, keepdim=True)) / self.object_size
        self.log_rest_volume = torch.log(self.rest_volume.clamp_min(1e-12)).unsqueeze(1)

    @classmethod
    def load(cls, path, device="cuda"):
        m = np.load(path, allow_pickle=True)
        gravity = m["gravity"] if "gravity" in m.files else (0.0, -9.8, 0.0)
        return cls(m["positions"][0], m["tet_indices"], m["tet_surface_faces"], gravity, device)

    def deformation_gradient(self, positions):
        """positions [T, N, 3] -> per-element F [T, nT, 3, 3] relative to the rest state."""
        t = self.tet_t
        Ds = torch.stack([positions[:, t[:, k]] - positions[:, t[:, 0]] for k in (1, 2, 3)], 3)
        return torch.einsum("ftij,tjk->ftik", Ds, self.Dm_inv)
