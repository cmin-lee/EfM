"""Registration of the frame-0 points to multi-view 2D tracks, frame by frame (mesh-free):

  surface points  union of the points visible from 32 directions by hidden point removal, plus the tracked points;
  deformation     per frame, rigid motion of the frame-0 surface points plus a residual smoothed by the Laplacian of
                  their k-nearest-neighbor graph;
  data            Cauchy reprojection error of the tracked points in the views where they are visible (pass 1: RANSAC
                  inlier views of the triangulation; pass 2: views that see the fitted point by hidden point removal).

The objective is minimized by Gauss-Newton (iteratively reweighted for the Cauchy loss), with the normal equations solved
by block-preconditioned conjugate gradients; the rigid part is re-estimated by Procrustes after each step. A tracked
point counts as observed at a frame if it agrees within AGREE_PX in at least two views that see it.
"""
import numpy as np
import scipy.sparse as sp
import torch
from scipy.spatial import cKDTree

from ..observation.points import hpr_visible, surface_points

SIGMA = 2.0          # px scale of the Cauchy reprojection loss
AGREE_PX = 3.0       # a tracked point is observed if it agrees within this in >= AGREE_MIN_VIEWS views
AGREE_MIN_VIEWS = 2
LAM = 10.0           # weight of the Laplacian smoothness of the non-rigid residual
PASSES = 2
GN_ITERS = 3


def procrustes(A, B):
    """R, c minimizing |R A + c - B| (rows are points)."""
    ma, mb = A.mean(0), B.mean(0)
    U, _, Vt = np.linalg.svd((B - mb).T @ (A - ma))
    D = np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))])
    R = U @ D @ Vt
    return R, mb - R @ ma


def triangulate(uv, P, thr=3.0):
    """uv [V, T, M, 2], P [V, 3, 4] (float64 torch) -> RANSAC inlier views [V, T, M] (best view pair, reprojection
    below thr px) and the points re-triangulated from the inliers [T, M, 3]."""
    V = len(P)
    rows = torch.stack([uv[..., 0:1] * P[:, None, None, 2] - P[:, None, None, 0],
                        uv[..., 1:2] * P[:, None, None, 2] - P[:, None, None, 1]], -2)       # [V, T, M, 2, 4]
    a, b = torch.triu_indices(V, V, 1, device=uv.device)
    A = torch.cat([rows[a], rows[b]], -2)                                                # [Q, T, M, 4, 4]
    AtA = A.transpose(-1, -2) @ A
    chunk = max(1, min(1024, 2_000_000 // max(1, AtA.shape[0] * AtA.shape[1])))      # batched eigh in chunks of points
    X = torch.cat([torch.linalg.eigh(c)[1][..., :, 0] for c in AtA.split(chunk, dim=2)], 2)
    X = X[..., :3] / X[..., 3:4]
    u = torch.einsum("vij,qtnj->qvtni", P, torch.cat([X, torch.ones_like(X[..., :1])], -1))
    inl = ((u[..., :2] / u[..., 2:3] - uv[None]).norm(dim=-1) < thr)                     # [Q, V, T, M]
    best = inl.sum(1).argmax(0)
    inl = torch.gather(inl, 0, best[None, None].expand(1, V, -1, -1))[0]
    Ai = (rows * inl[..., None, None]).permute(1, 2, 0, 3, 4).flatten(2, 3)
    X = torch.linalg.eigh(Ai.transpose(-1, -2) @ Ai)[1][..., :, 0]
    return inl, X[..., :3] / X[..., 3:4]


def knn_laplacian(X, k=8):
    """Random-walk Laplacian of the symmetrized k-nearest-neighbor graph, and the mean nearest-neighbor distance."""
    idx = cKDTree(X).query(X, k=k + 1)[1][:, 1:]
    n = len(X)
    A = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    deg = np.asarray(A.sum(1)).ravel()
    return (sp.eye(n) - sp.diags(1 / deg) @ A).tocoo(), float(cKDTree(X).query(X, k=2)[0][:, 1].mean())


def _pcg(apply_A, b, Minv, iters=60, tol=1e-3):
    """Preconditioned conjugate gradients for [M, 3] unknowns; Minv [M, 3, 3] block preconditioner."""
    x = torch.zeros_like(b)
    r = b - apply_A(x)
    z = torch.einsum("mij,mj->mi", Minv, r)
    p = z.clone()
    rz = (r * z).sum()
    b2 = (b * b).sum().clamp_min(1e-300)
    for i in range(iters):
        Ap = apply_A(p)
        a = rz / (p * Ap).sum().clamp_min(1e-300)
        x = x + a * p
        r = r - a * Ap
        if i % 10 == 9 and (r * r).sum() < tol ** 2 * b2:                 # check (GPU sync) every 10 iterations
            break
        z = torch.einsum("mij,mj->mi", Minv, r)
        rz_new = (r * z).sum()
        p = z + (rz_new / rz) * p
        rz = rz_new
    return x


def fit_points(X_all0, uv, P, sn, cams, gn_iters=GN_ITERS, passes=PASSES, device="cuda"):
    """X_all0 [N, 3] frame-0 points; uv [V, T, M, 2] tracks of the points sn [M]; P [V, 3, 4] projections; cams [V, 3]
    camera centers. Returns the fitted positions fit [T, N, 3] (points off the surface keep frame 0) and agree [T, M]."""
    dev = torch.device(device)
    V, T, M, _ = uv.shape
    S = np.union1d(np.nonzero(surface_points(X_all0))[0], sn)
    pos = {int(s): i for i, s in enumerate(S)}
    tS = np.array([pos[int(s)] for s in sn])
    X0 = X_all0[S]
    nS = len(S)
    Lc, h = knn_laplacian(X0)
    Lt = torch.sparse_coo_tensor(np.vstack([Lc.row, Lc.col]), Lc.data, Lc.shape, dtype=torch.float64, device=dev).coalesce()
    LtT = Lt.t().coalesce()
    Lcsr = Lc.tocsr()
    diagLtL = torch.tensor(np.asarray(Lcsr.multiply(Lcsr).sum(0)).ravel(), dtype=torch.float64, device=dev)
    mu = LAM / nS / h ** 2
    I3 = torch.eye(3, dtype=torch.float64, device=dev)

    def LtL(x):
        return torch.sparse.mm(LtT, torch.sparse.mm(Lt, x))

    Pt = torch.tensor(P, dtype=torch.float64, device=dev)
    uvt = torch.tensor(uv, dtype=torch.float64, device=dev)
    inl_t, Xtri_t = triangulate(uvt, Pt)
    best_in, Xtri = inl_t.cpu().numpy(), Xtri_t.cpu().numpy()
    X0t = torch.tensor(X0, dtype=torch.float64, device=dev)
    c0 = X0t.mean(0)
    tSt = torch.tensor(tS, device=dev)
    fit = np.repeat(X_all0[None], T, 0).astype(np.float64)
    agree = np.zeros((T, M), bool)
    R = torch.eye(3, dtype=torch.float64, device=dev)
    c = torch.zeros(3, dtype=torch.float64, device=dev)
    d = torch.zeros_like(X0t)
    for t in range(1, T):
        good = best_in[:, t].sum(0) >= 3
        if good.sum() >= 6:
            Rn, cn = procrustes(X0[tS[good]] - X0.mean(0), Xtri[t, good] - X0.mean(0))
            R = torch.tensor(Rn, dtype=torch.float64, device=dev)
            c = torch.tensor(cn, dtype=torch.float64, device=dev)
        mask = torch.tensor(best_in[:, t], dtype=torch.float64, device=dev)          # [V, M]
        X = (X0t - c0) @ R.T + c0 + c + d
        for _ in range(passes):
            for _ in range(gn_iters):
                Xh = torch.cat([X[tSt], torch.ones(M, 1, dtype=X.dtype, device=dev)], 1)
                u = torch.einsum("vij,nj->vni", Pt, Xh)                                 # [V, M, 3]
                pi = u[..., :2] / u[..., 2:3]
                r = pi - uvt[:, t]                                                      # [V, M, 2]
                J = (Pt[:, None, :2, :3] - pi[..., :, None] * Pt[:, None, 2:3, :3]) / u[..., 2:3, None]   # [V, M, 2, 3]
                w = mask / (SIGMA ** 2 + (r ** 2).sum(-1)) / max(float(mask.sum()), 1.0)
                H = torch.zeros(nS, 3, 3, dtype=X.dtype, device=dev).index_add_(0, tSt, torch.einsum("vm,vmai,vmaj->mij", w, J, J))
                g = torch.zeros(nS, 3, dtype=X.dtype, device=dev).index_add_(0, tSt, torch.einsum("vm,vmai,vma->mi", w, J, r))
                d = X - ((X0t - c0) @ R.T + c0 + c)
                g = g + mu * LtL(d)
                Minv = torch.linalg.inv(H + (mu * diagLtL + 1e-12)[:, None, None] * I3)
                X = X + _pcg(lambda x: torch.einsum("mij,mj->mi", H, x) + mu * LtL(x), -g, Minv)
                Rn, cn = procrustes(X0 - X0.mean(0), X.cpu().numpy() - X0.mean(0))      # re-split rigid + residual
                R = torch.tensor(Rn, dtype=torch.float64, device=dev)
                c = torch.tensor(cn, dtype=torch.float64, device=dev)
            Xn = X.cpu().numpy()
            vis = np.stack([hpr_visible(Xn, cams[v])[tS] for v in range(V)])
            uu = np.einsum("vij,nj->vni", P, np.c_[Xn[tS], np.ones(M)])
            rr = np.linalg.norm(uu[..., :2] / uu[..., 2:3] - uv[:, t], axis=-1)
            mask = torch.tensor(vis, dtype=torch.float64, device=dev)
        fit[t, S] = Xn
        agree[t] = (vis & (rr < AGREE_PX)).sum(0) >= AGREE_MIN_VIEWS
        d = X - ((X0t - c0) @ R.T + c0 + c)
    return fit, agree
