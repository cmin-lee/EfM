import torch

from .model import WINDOW_HALF


def strain_scale(mesh, H):
    """Per-sequence strain scale s: root-mean-square Green strain of the harmonic fill H [T, N, 3]."""
    F = mesh.deformation_gradient(H)
    I = torch.eye(3, device=F.device, dtype=F.dtype)
    G = 0.5 * (torch.einsum("...ji,...jk->...ik", F, F) - I)[:, mesh.nondegenerate]
    return float(G.pow(2).sum((-1, -2)).mean().sqrt().clamp_min(1e-6))


def node_features(mesh, H, t, visible, s):
    """Rest position (3), visible/filled flag (2), displacement at frames t-2..t+2 divided by s (15)."""
    frames = [min(max(t + o, 0), H.shape[0] - 1) for o in range(-WINDOW_HALF, WINDOW_HALF + 1)]
    disp = torch.cat([(H[f] - mesh.rest_t) / mesh.object_size for f in frames], 1) / s
    flag = torch.stack([visible[t].float(), (~visible[t]).float()], 1)
    return torch.cat([mesh.rest_normalized, flag, disp], 1)


def fill_deformation_gradient(mesh, H, t):
    p, tet = H[t], mesh.tet_t
    Ds = torch.stack([p[tet[:, k]] - p[tet[:, 0]] for k in (1, 2, 3)], 2)
    return torch.einsum("tij,tjk->tik", Ds, mesh.Dm_inv)


def element_features(mesh, H, t, s):
    """Log rest volume (1) and F_fill - I divided by s (9)."""
    F_fill = fill_deformation_gradient(mesh, H, t)
    I = torch.eye(3, device=F_fill.device, dtype=F_fill.dtype)
    return torch.cat([mesh.log_rest_volume, (F_fill - I).reshape(-1, 9) / s], 1)


def incidence_features(mesh, H, t):
    """Offset of each corner from its element centroid in the rest and current configurations (3 + 3)."""
    cur = H[t][mesh.tet_t]
    return torch.cat([mesh.corner_offsets, (cur - cur.mean(1, keepdim=True)) / mesh.object_size], -1)
