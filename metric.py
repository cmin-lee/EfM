"""Metrics of the paper: log10 error of Young's modulus, absolute error of Poisson's ratio and the Chamfer distance of the
re-simulated motion on the benchmarks, and the silhouette IoU of re-simulated particles against the real object masks in
the calibrated views."""
import numpy as np


def log_E_error(E, E_true):
    """|log10(E / E_true)|, NaN for a failed (non-positive or NaN) estimate."""
    return abs(np.log10(E / E_true)) if E == E and E > 0 else float("nan")


def nu_error(nu, nu_true):
    return abs(nu - nu_true)


def chamfer_distance(a, b, n_points=4096, seed=0):
    """Symmetric Chamfer distance (mean squared nearest-neighbour distance, averaged over both directions, in m^2)
    between two point sets [N, 3] and [M, 3], each subsampled to n_points with a fixed seed (Spring-Gaus protocol)."""
    import torch
    rng = np.random.RandomState(seed)
    A = torch.tensor(a[rng.choice(len(a), min(n_points, len(a)), replace=False)], device="cuda", dtype=torch.float32)
    B = torch.tensor(b[rng.choice(len(b), min(n_points, len(b)), replace=False)], device="cuda", dtype=torch.float32)
    d = torch.cdist(A, B) ** 2
    return float(0.5 * (d.min(1).values.mean() + d.min(0).values.mean()))


def rollout_chamfer(positions, reference, n_observed, n_frames):
    """Mean Chamfer distance in 10^3 mm^2 of a re-simulation [T, N, 3] against the ground truth [T', M, 3], on the
    observed frames [0, n_observed) (CD_rec) and the future frames [n_observed, n_frames) (CD_pred)."""
    k0 = min(n_observed, n_frames - 1)
    cd = [chamfer_distance(positions[min(k, len(positions) - 1)], reference[k]) for k in range(n_frames)]
    return float(np.mean(cd[:k0])) * 1e3, float(np.mean(cd[k0:])) * 1e3


def particle_mask(P, K, w2c, H, W, radius=2, close=9):
    """Particles P [N, 3] splatted as discs of `radius` px into one view, then closed with a `close` px ellipse."""
    import cv2
    Xc = P @ w2c[:3, :3].T + w2c[:3, 3]
    ok = Xc[:, 2] > 1e-6
    uv = (Xc[ok] / Xc[ok, 2:3]) @ K.T
    m = np.zeros((H, W), np.uint8)
    for u, v in np.round(uv[:, :2]).astype(int):
        if 0 <= u < W and 0 <= v < H:
            cv2.circle(m, (u, v), radius, 1, -1)
    if close > 1:
        m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (close, close)))
    return m > 0


def silhouette_iou(positions, masks, K, w2c):
    """positions [T, N, 3] simulated particles, masks [V, T, H, W] real masks -> IoU [T, V]."""
    V, T, H, W = masks.shape
    out = np.zeros((T, V))
    for t in range(T):
        P = positions[min(t, len(positions) - 1)]
        for v in range(V):
            a, b = particle_mask(P, K, w2c[v], H, W), masks[v, t]
            out[t, v] = (a & b).sum() / max(1, (a | b).sum())
    return out
