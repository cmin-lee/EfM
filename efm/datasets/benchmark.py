import json
import os

import numpy as np

from ..mesh import TetMesh


class Benchmark:
    """A benchmark directory in the EfM format.

        <root>/config.json        {"n_observed_frames": int, "grid_dx": float}
        <root>/clips/<clip>.npz   traj [T, N, 3], frame_dt, E, nu, density, mesh (name)
        <root>/meshes/<mesh>.npz  positions [1, N, 3], tet_indices, tet_surface_faces, gravity
        <root>/cameras.npz        <mesh>_positions [K, 3], <mesh>_P [K, 3, 4], <mesh>_hw [2]

    n_observed_frames is the fitting window, and grid_dx the grid spacing of the benchmark simulator,
    which sets the thickness of the contact band.
    """

    def __init__(self, root, device="cuda"):
        self.root, self.device = root, device
        with open(os.path.join(root, "config.json")) as f:
            self.config = json.load(f)
        self.n_observed_frames = int(self.config["n_observed_frames"])
        self.grid_dx = float(self.config["grid_dx"])
        self.cameras = dict(np.load(os.path.join(root, "cameras.npz")))
        self._meshes = {}

    def clips(self, names=None):
        all_names = sorted(f[:-4] for f in os.listdir(os.path.join(self.root, "clips")) if f.endswith(".npz"))
        return all_names if names is None else [n for n in names if n in all_names]

    def mesh(self, name):
        if name not in self._meshes:
            self._meshes[name] = TetMesh.load(os.path.join(self.root, "meshes", f"{name}.npz"), self.device)
        return self._meshes[name]

    def ground_truth(self, clip):
        """Young's modulus and Poisson's ratio of a sequence, without loading its mesh."""
        d = np.load(os.path.join(self.root, "clips", f"{clip}.npz"), allow_pickle=True)
        return float(d["E"]), float(d["nu"])

    def load(self, clip):
        d = np.load(os.path.join(self.root, "clips", f"{clip}.npz"), allow_pickle=True)
        mesh_name = str(d["mesh"])
        return dict(
            name=clip,
            trajectory=d["traj"].astype(np.float64),
            frame_dt=float(d["frame_dt"]),
            E=float(d["E"]),
            nu=float(d["nu"]),
            density=float(d["density"]),
            mesh=self.mesh(mesh_name),
            gravity=self.mesh(mesh_name).gravity,
            cameras=self.cameras[f"{mesh_name}_positions"],
            projections=self.cameras.get(f"{mesh_name}_P"),
            image_size=self.cameras.get(f"{mesh_name}_hw"),
        )
