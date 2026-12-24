import numpy as np
import torch


def temporal_windows(n_frames, frame_dt, n_windows=20, radius_frac=0.3, device="cuda"):
    """phi_w and its second derivative at the observed frames, each [W, T]."""
    t = np.arange(n_frames) * frame_dt
    T = (n_frames - 1) * frame_dt
    r = radius_frac * T
    centers = np.linspace(r, T - r, n_windows)

    def phi(u):
        w = np.clip(1 - u ** 2, 0, None)
        return w ** 3 * (np.abs(u) <= 1)

    def phi_dd(u):
        w = np.clip(1 - u ** 2, 0, None)
        return -6 / r ** 2 * w * (1 - 5 * u ** 2) * (np.abs(u) <= 1)

    ph = torch.stack([torch.tensor(phi((t - c) / r), device=device, dtype=torch.float64) for c in centers])
    pdd = torch.stack([torch.tensor(phi_dd((t - c) / r), device=device, dtype=torch.float64) for c in centers])
    return ph, pdd


def _farthest_points(pts, m):
    idx = [0]
    d = torch.full((pts.shape[0],), 1e30, device=pts.device, dtype=pts.dtype)
    for _ in range(m - 1):
        d = torch.minimum(d, ((pts - pts[idx[-1]]) ** 2).sum(1))
        idx.append(int(d.argmax()))
    return torch.tensor(idx, device=pts.device)


def spatial_windows(points, n_windows=100, radius_frac=0.3):
    """Wendland C2 windows psi_m [n_points, M], centered at farthest-point samples of `points`."""
    m = min(n_windows, points.shape[0])
    centers = points[_farthest_points(points, m)]
    r = radius_frac * float((points.max(0).values - points.min(0).values).norm()) + 1e-9
    d = torch.cdist(points, centers)
    return torch.clamp(1 - d / r, 0, None) ** 4 * (4 * d / r + 1)
