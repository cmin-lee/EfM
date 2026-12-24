"""Readers for the data released by the PAC-NeRF and Spring-Gaus authors (not redistributed here)."""
import glob
import json
import os

import numpy as np
import scipy.sparse as sp
import scipy.sparse.csgraph as csgraph
from scipy.spatial import Delaunay, cKDTree

_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])


def read_ply_points(path):
    """Positions of a binary little-endian point cloud with float or double vertex properties."""
    raw = open(path, "rb").read()
    end = raw.index(b"end_header\n") + 11
    header = raw[:end].decode()
    n = int([l for l in header.splitlines() if l.startswith("element vertex")][0].split()[-1])
    props = [l.split() for l in header.splitlines() if l.startswith("property")]
    dtype = np.float64 if props[0][1] == "double" else np.float32
    return np.frombuffer(raw[end:end + n * len(props) * np.dtype(dtype).itemsize], dtype=dtype).reshape(n, len(props))[:, :3].astype(np.float64)


def read_particle_sequence(directory, n_frames=0):
    files = sorted(glob.glob(os.path.join(directory, "*.ply")), key=lambda p: int(os.path.splitext(os.path.basename(p))[0]))
    if n_frames > 0:
        files = files[:n_frames]
    frames = [read_ply_points(f) for f in files]
    return [p for p in frames if len(p) == len(frames[0])]


def particle_mesh(particles, n_nodes, spacing_samples=20000):
    """Tetrahedral mesh whose nodes are a subset of the particles (about n_nodes of them).

    The particle spacing is estimated from the first `spacing_samples` particles (None: all).
    Returns (particle index of each node, node positions, tets, oriented surface faces, cell size h).
    """
    s = np.median(cKDTree(particles).query(particles[:spacing_samples], k=2)[0][:, 1])
    sf = 2.0 * s
    occ = len(np.unique(np.floor(particles / sf).astype(np.int64), axis=0))
    h = (occ * sf ** 3 / n_nodes) ** (1 / 3)
    _, inv = np.unique(np.floor(particles / h).astype(np.int64), axis=0, return_inverse=True)
    inv = inv.ravel()
    nv = inv.max() + 1
    cen = np.zeros((nv, 3))
    np.add.at(cen, inv, particles)
    cen /= np.bincount(inv, minlength=nv)[:, None]
    d2 = ((particles - cen[inv]) ** 2).sum(1)
    best = np.full(nv, -1)
    taken = np.zeros(nv, bool)
    for i in np.argsort(d2):
        if not taken[inv[i]]:
            taken[inv[i]] = True
            best[inv[i]] = i
    nodes = best[best >= 0]
    X = particles[nodes]
    tet = Delaunay(X).simplices
    Xt = X[tet]
    edges = np.stack([np.linalg.norm(Xt[:, a] - Xt[:, b], axis=1) for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))], 1)
    v6 = np.linalg.det(np.stack([Xt[:, 1] - Xt[:, 0], Xt[:, 2] - Xt[:, 0], Xt[:, 3] - Xt[:, 0]], 2))
    inside = cKDTree(particles).query(Xt.mean(1))[0]
    keep = (edges.max(1) <= 1.9 * h) & (inside <= 0.6 * h) & (np.abs(v6) / 6 > 0.01 * h ** 3)
    tet, v6 = tet[keep], v6[keep]
    tet[v6 < 0] = tet[v6 < 0][:, [0, 2, 1, 3]]

    ed = np.concatenate([tet[:, [a, b]] for a, b in ((0, 1), (0, 2), (0, 3), (1, 2), (1, 3), (2, 3))])
    A = sp.coo_matrix((np.ones(len(ed)), (ed[:, 0], ed[:, 1])), shape=(len(X), len(X)))
    _, lab = csgraph.connected_components(A, directed=False)
    tet = tet[(lab[tet] == np.bincount(lab).argmax()).all(1)]
    used = np.unique(tet)
    remap = -np.ones(len(X), np.int64)
    remap[used] = np.arange(len(used))
    tet, nodes, X = remap[tet], nodes[used], X[used]

    faces = np.concatenate([tet[:, [0, 2, 1]], tet[:, [0, 1, 3]], tet[:, [0, 3, 2]], tet[:, [1, 2, 3]]])
    _, idx, cnt = np.unique(np.sort(faces, 1), axis=0, return_index=True, return_counts=True)
    surf = faces[idx[cnt == 1]]
    opp = np.concatenate([tet[:, 3], tet[:, 2], tet[:, 1], tet[:, 0]])[idx[cnt == 1]]
    nrm = np.cross(X[surf[:, 1]] - X[surf[:, 0]], X[surf[:, 2]] - X[surf[:, 0]])
    flip = ((X[opp] - X[surf[:, 0]]) * nrm).sum(1) > 0
    surf[flip] = surf[flip][:, [0, 2, 1]]
    return nodes, X, tet, surf, h


def mesh_from_particles(particles, n_nodes=2500):
    """Particle mesh of frame-0 particles, saved in the EfM mesh format."""
    nodes, X, tet, surf, h = particle_mesh(particles, n_nodes, spacing_samples=None)
    mesh = dict(positions=X[None], tet_indices=tet.astype(np.int64), tet_surface_faces=surf.astype(np.int64),
                gravity=np.array([0.0, -9.8, 0.0]), particle_nodes=nodes.astype(np.int64), h=np.float64(h))
    return mesh, nodes


def projection(c2w, K):
    """3x4 projection of a camera given in the OpenGL convention (y up, looking along -z)."""
    c2w = np.vstack([np.asarray(c2w, float)[:3], [0, 0, 0, 1]]) @ _FLIP_YZ
    return np.asarray(K, float)[:3, :3] @ np.linalg.inv(c2w)[:3]


def rig(cameras):
    """cameras: list of (c2w, K) -> positions [K, 3], projections [K, 3, 4], image size (H, W)."""
    pos = np.array([np.asarray(c, float)[:3, 3] for c, _ in cameras])
    P = np.array([projection(c, K) for c, K in cameras])
    K0 = np.asarray(cameras[0][1], float)
    return pos, P, np.array([2 * K0[1, 2], 2 * K0[0, 2]])


def pacnerf_cameras(all_data_json):
    """The views of a PAC-NeRF sequence (one entry per view, ordered by view index)."""
    views = {}
    for f in json.load(open(all_data_json)):
        v = int(os.path.basename(f["file_path"])[2:].rsplit("_", 1)[0])
        views.setdefault(v, (f["c2w"], f["intrinsic"]))
    return rig([views[v] for v in sorted(views)])


def springgaus_cameras(camera_json):
    """Camera rig of a Spring-Gaus synthetic object (render/<object>/camera.json)."""
    return rig([(c["c2w"], c["K"]) for c in json.load(open(camera_json))])
