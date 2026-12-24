import numpy as np
import torch


def _kabsch(X, Y):
    cx, cy = X.mean(0), Y.mean(0)
    U, _, Vt = np.linalg.svd((X - cx).T @ (Y - cy))
    d = np.sign(np.linalg.det(Vt.T @ U.T))
    R = Vt.T @ np.diag([1, 1, d]) @ U.T
    return R, cy - R @ cx


def _batched_cg(laplacian, rest, targets, observed, tol=1e-12, maxit=20000):
    """Solve L_ff u_f = -L_fo u_o for all frames and axes at once; u = x - rest, observed nodes fixed."""
    dev = "cuda"
    L = torch.sparse_csr_tensor(torch.tensor(laplacian.indptr), torch.tensor(laplacian.indices),
                                torch.tensor(laplacian.data), size=laplacian.shape, dtype=torch.float64, device=dev)
    n_frames, n_nodes = observed.shape
    Xr = torch.tensor(rest, dtype=torch.float64, device=dev)
    T = torch.tensor(targets, dtype=torch.float64, device=dev)
    M = torch.tensor(observed, device=dev)
    free = (~M).double().T.repeat_interleave(3, 1)
    u = torch.where(M[..., None], T - Xr, torch.zeros_like(T)).permute(1, 0, 2).reshape(n_nodes, 3 * n_frames)
    r = -(L @ u) * free
    p = r.clone()
    rs = (r * r).sum(0)
    for _ in range(maxit):
        Ap = (L @ p) * free
        a = rs / (p * Ap).sum(0).clamp_min(1e-300)
        u = u + a * p
        r = r - a * Ap
        rn = (r * r).sum(0)
        if float(rn.max().sqrt()) < tol:
            break
        p = r + (rn / rs.clamp_min(1e-300)) * p
        rs = rn
    return (Xr[:, None, :] + u.reshape(n_nodes, n_frames, 3)).permute(1, 0, 2).cpu().numpy()


def harmonic_fill(trajectory, visible, mesh):
    """Fill every node that is not observed by harmonic interpolation with the visible nodes as boundary values.

    The interpolation is done in the body frame of the visible surface (a rigid Kabsch fit to the rest state),
    so that rigid motion does not produce strain. trajectory [T, N, 3] (only visible entries are used),
    visible [T, N] bool -> filled positions [T, N, 3].
    """
    out = trajectory.copy()
    transforms, body = [], []
    for f in range(len(trajectory)):
        ob = np.nonzero(visible[f])[0]
        R, t = _kabsch(mesh.rest[ob], trajectory[f][ob])
        transforms.append((R, t))
        body.append((trajectory[f] - t) @ R)
    X = _batched_cg(mesh.laplacian, mesh.rest, np.stack(body), visible)
    for f in range(len(trajectory)):
        hidden = ~visible[f]
        R, t = transforms[f]
        out[f][hidden] = X[f][hidden] @ R.T + t
        out[f][visible[f]] = trajectory[f][visible[f]]
    return out
