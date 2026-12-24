"""Mesh-free visibility of a point cloud by hidden point removal (Katz et al. 2007)."""
import numpy as np
from scipy.spatial import ConvexHull

HPR_GAMMA = 2.0


def hpr_visible(points, viewpoint, gamma=HPR_GAMMA):
    """Points visible from `viewpoint` [N] bool (spherical flipping + convex hull)."""
    p = points - viewpoint
    nrm = np.linalg.norm(p, axis=1, keepdims=True) + 1e-12
    R = nrm.max() * 10 ** gamma
    flipped = p + 2 * (R - nrm) * p / nrm
    hull = ConvexHull(np.vstack([flipped, np.zeros(3)]))
    vis = np.zeros(len(points), bool)
    vis[hull.vertices[hull.vertices < len(points)]] = True
    return vis


def fibonacci_directions(n):
    i = np.arange(n) + 0.5
    phi, th = np.arccos(1 - 2 * i / n), np.pi * (1 + 5 ** 0.5) * i
    return np.stack([np.cos(th) * np.sin(phi), np.sin(th) * np.sin(phi), np.cos(phi)], 1)


def surface_points(X, n_dirs=32):
    """Surface flag [N] bool: points visible from n_dirs distant viewpoints around the cloud."""
    c = X.mean(0)
    r = np.linalg.norm(X - c, axis=1).max()
    vis = np.zeros(len(X), bool)
    for d in fibonacci_directions(n_dirs):
        vis |= hpr_visible(X, c + d * r * 10)
    return vis
