import numpy as np


def visible_nodes(positions, mesh, cameras, projections=None, image_size=None, eps=0.02):
    """Surface nodes seen by at least one camera at one frame (the set V^t of Eq. 1).

    A node is visible from a camera when a ray from the camera reaches it before any other part of the
    surface, and, if `projections` [K, 3, 4] and `image_size` (H, W) are given, when it also projects
    inside that camera's image.
    """
    import open3d as o3d

    scene = o3d.t.geometry.RaycastingScene()
    scene.add_triangles(o3d.core.Tensor(np.ascontiguousarray(positions, dtype=np.float32)),
                        o3d.core.Tensor(np.ascontiguousarray(mesh.surface_faces, dtype=np.uint32)))
    snode = mesh.surface_nodes
    pts = positions[snode]
    cameras = np.atleast_2d(cameras)
    if projections is not None:
        hom = np.concatenate([pts, np.ones((len(pts), 1))], 1)
        H, W = float(image_size[0]), float(image_size[1])
    seen = np.zeros(len(snode), bool)
    for k, cam in enumerate(cameras):
        d = pts - cam[None]
        dist = np.linalg.norm(d, axis=1, keepdims=True)
        rays = np.concatenate([np.repeat(np.asarray(cam, np.float32)[None], len(pts), 0),
                               (d / np.maximum(dist, 1e-12)).astype(np.float32)], 1)
        t_hit = scene.cast_rays(o3d.core.Tensor(np.ascontiguousarray(rays, dtype=np.float32)))["t_hit"].numpy()
        ok = t_hit >= dist[:, 0] * (1 - eps)
        if projections is not None:
            u = hom @ np.asarray(projections[k], float).T
            z = u[:, 2]
            uv = u[:, :2] / np.where(np.abs(z) < 1e-12, 1e-12, z)[:, None]
            ok &= (z > 0) & (uv[:, 0] >= 0) & (uv[:, 0] < W) & (uv[:, 1] >= 0) & (uv[:, 1] < H)
        seen |= ok
    mask = np.zeros(mesh.n_nodes, bool)
    mask[snode[seen]] = True
    return mask & mesh.is_surface


def observe(trajectory, mesh, cameras, projections=None, image_size=None):
    """Observation O: per-frame visibility mask [T, N] of the surface nodes."""
    return np.stack([visible_nodes(trajectory[t], mesh, cameras, projections, image_size) for t in range(len(trajectory))])
