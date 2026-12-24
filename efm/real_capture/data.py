"""A real capture of the Spring-Gaus real data in the EfM layout, one folder per object:

    video.npz             rgba [V, T, H, W, 4] uint8 (the frames the material is estimated from), K [3, 3],
                          w2c [V, 4, 4] (OpenCV world-to-camera)
    masks.npz             object masks of every frame, packed bits: packed, shape [V, T_all, H, W]
    mesh.npz              tetrahedral mesh registered to the first frame (positions [1, N, 3], tet_indices,
                          tet_surface_faces, gravity)
    gaussians.npz         static 3D Gaussians of the object in the world frame (xyz, rgb, opacity, scale) and the
                          control nodes of the tracker (tracking_nodes [P, 3])
    initial_particles.ply particles of the first frame for the re-simulation
    scene.json            frame_dt, initial_velocity (from the first two tracked frames), views
"""
import json
import os

import numpy as np

OBJECTS = ["burger", "pig", "bun", "dog", "potato"]


def read_ply_points(path):
    """Positions of a binary little-endian point cloud with float or double vertex properties."""
    b = open(path, "rb").read()
    h = b.index(b"end_header\n") + 11
    hdr = b[:h].decode()
    n = int([l for l in hdr.splitlines() if l.startswith("element vertex")][0].split()[-1])
    props = [l.split()[1:] for l in hdr.splitlines() if l.startswith("property")]
    dt = np.dtype([(f"p{i}", "<f8" if p[0] == "double" else "<f4") for i, p in enumerate(props)])
    A = np.frombuffer(b[h:h + n * dt.itemsize], dtype=dt)
    return np.stack([A["p0"], A["p1"], A["p2"]], 1).astype(np.float64)


def load_capture(folder, video=True):
    scene = json.load(open(os.path.join(folder, "scene.json")))
    out = dict(scene)
    if video:
        v = np.load(os.path.join(folder, "video.npz"))
        out.update(rgba=v["rgba"], K=v["K"].astype(np.float64), w2c=v["w2c"].astype(np.float64))
    g = np.load(os.path.join(folder, "gaussians.npz"))
    out["gaussians"] = {k: g[k] for k in ("xyz", "rgb", "opacity", "scale")}
    out["tracking_nodes"] = g["tracking_nodes"].astype(np.float64)
    return out


def load_masks(folder):
    m = np.load(os.path.join(folder, "masks.npz"))
    shape = tuple(m["shape"])
    return np.unpackbits(m["packed"], axis=-1)[..., :shape[-1]].astype(bool).reshape(shape)


def load_cameras(folder):
    v = np.load(os.path.join(folder, "video.npz"))
    return v["K"].astype(np.float64), v["w2c"].astype(np.float64)
