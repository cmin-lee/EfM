"""Per-frame body frames of a partially observed point cloud.

For each frame, a rigid fit (Kabsch) of the observed points to their initial positions gives R_t, c_t. The network works
in that body frame, and its outputs are mapped back (x = R_t (X + u) + c_t, F = R_t F_body). Displacements are
normalized by a per-sequence displacement scale d, the RMS body-frame displacement of the observed points relative to the
object size, which is known at test time.
"""
import torch

MAX_LOG_STRETCH = 1.5
D_FLOOR = 1e-4


def kabsch(X, Y):
    """R, c with R X + c ~ Y (rows are points)."""
    cx, cy = X.mean(0), Y.mean(0)
    U, _, Vt = torch.linalg.svd((X - cx).T @ (Y - cy))
    d = torch.sign(torch.det(Vt.T @ U.T))
    R = Vt.T @ torch.diag(torch.stack([torch.ones_like(d), torch.ones_like(d), d])) @ U.T
    return R, cy - R @ cx


def rotation_6d(x):
    a, b = x[..., :3], x[..., 3:]
    b1 = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    b2 = b - (b1 * b).sum(-1, keepdim=True) * b1
    b2 = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.stack([b1, b2, torch.cross(b1, b2, -1)], -1)


def symmetric(x):
    """[n, 6] -> symmetric [n, 3, 3] (diagonal, then xy, xz, yz)."""
    S = torch.zeros(x.shape[0], 3, 3, device=x.device, dtype=x.dtype)
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = x[:, 0], x[:, 1], x[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = x[:, 3]
    S[:, 0, 2] = S[:, 2, 0] = x[:, 4]
    S[:, 1, 2] = S[:, 2, 1] = x[:, 5]
    return S


class Canon:
    """Per-frame rigid frames, body-frame displacements of the observed points, and the displacement scale d.

    rest [N, 3] initial positions, obs [T, N, 3] observed positions, vis [T, N] observed flags.
    """

    def __init__(self, rest, obs, vis):
        self.rest = rest
        self.center = rest.mean(0)
        self.size = float((rest.max(0).values - rest.min(0).values).max())
        R, c, body = [], [], []
        for t in range(obs.shape[0]):
            o = torch.nonzero(vis[t]).squeeze(1)
            if len(o) >= 3:
                Rt, ct = kabsch(rest[o].double(), obs[t][o].double())
            else:                                                     # too few observed points: keep the last frame
                Rt, ct = R[-1].double(), c[-1].double()
            R.append(Rt.float())
            c.append(ct.float())
            body.append((obs[t] - ct.float()) @ Rt.float())          # R^T (x - c), row form
        self.R, self.c = torch.stack(R), torch.stack(c)
        self.u_obs = (torch.stack(body) - rest[None]) / self.size     # [T, N, 3], relative to the object size
        m = vis[1:].float()[..., None]
        d = float(((self.u_obs[1:] ** 2) * m).sum() / (3 * m.sum()).clamp_min(1)) ** 0.5
        self.d = max(d, D_FLOOR)
        self.vis = vis

    def norm_pos(self, X):
        return (X - self.center) / self.size
