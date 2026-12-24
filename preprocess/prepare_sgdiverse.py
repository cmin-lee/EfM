"""Build the Spring-Gaus-Diverse benchmark from the Spring-Gaus synthetic data (mpm_synthetic.zip of the Spring-Gaus
authors) and the per-sequence settings in configs/sgdiverse.json. Run from the repository root:

    python -m preprocess.prepare_sgdiverse --data_dir ./data/Spring-Gaus/mpm_synthetic \
        --output_dir ./data/benchmarks/sgdiverse [--simulate]

For every object it writes the source mesh (a tetrahedral mesh of the frame-0 particles of Spring-Gaus), the camera
rig of the Spring-Gaus renders, and the benchmark mesh, whose nodes are a subset of the simulation particles. The
ground-truth trajectories (clips/<sequence>.npz) are part of our download; --simulate regenerates them with the MLS-MPM
generator (efm/simulators/mls_mpm.py). Finally it writes the inputs of the re-simulation for the Chamfer distance
(rollout/<sequence>.npz: frame-0 particles, initial velocity and spin, floor height).
"""
import argparse
import json
import os
import zlib

import numpy as np

from efm.datasets.public import mesh_from_particles, particle_mesh, read_particle_sequence, springgaus_cameras
from efm.simulators import mls_mpm

MESH_KEYS = ("positions", "tet_indices", "tet_surface_faces", "gravity")


def simulation_particles(source, obj, sim):
    """Particles filling the source mesh, ppc per cell of size dx, with a fixed seed per object."""
    return mls_mpm.sample_particles(source["positions"][0].astype(np.float64), source["tet_indices"].astype(int),
                                    sim["dx"], sim["particles_per_cell"], seed=zlib.crc32(obj.encode()) % 100000)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True, help="the unzipped mpm_synthetic/ of mpm_synthetic.zip")
    parser.add_argument("--config", default="./configs/sgdiverse.json")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--simulate", action="store_true", help="regenerate the ground-truth trajectories")
    parser.add_argument("--sequences", nargs="*", default=None, help="subset of sequences (default: all)")
    args = parser.parse_args()
    cfg = json.load(open(args.config))
    sim, ev = cfg["simulation"], cfg["evaluation"]
    seqs = [s for s in cfg["sequences"] if args.sequences is None or s["sequence"] in args.sequences]
    for d in ("source_meshes", "meshes", "clips", "rollout"):
        os.makedirs(os.path.join(args.output_dir, d), exist_ok=True)

    cams, particles = {}, {}
    for obj in sorted({s["object"] for s in seqs}):
        frame0 = read_particle_sequence(os.path.join(args.data_dir, "simulation", obj), n_frames=1)[0]
        source, _ = mesh_from_particles(frame0, sim["n_nodes"])
        np.savez(os.path.join(args.output_dir, "source_meshes", f"{obj}.npz"), **source)
        cams[f"{obj}_positions"], cams[f"{obj}_P"], cams[f"{obj}_hw"] = springgaus_cameras(
            os.path.join(args.data_dir, "render", obj, "camera.json"))
        P, volume = simulation_particles(source, obj, sim)
        nodes, X, tet, surf, h = particle_mesh(P, sim["n_nodes"])
        np.savez(os.path.join(args.output_dir, "meshes", f"{obj}.npz"), positions=X[None],
                 tet_indices=tet.astype(np.int64), tet_surface_faces=surf.astype(np.int64),
                 gravity=np.array([0, -mls_mpm.GRAVITY, 0.0]), particle_nodes=nodes.astype(np.int64))
        particles[obj] = (P, volume, nodes, X)
        print(f"{obj}: {len(frame0)} Spring-Gaus particles, {len(P)} simulation particles, {len(nodes)} mesh nodes",
              flush=True)
    camera_file = os.path.join(args.output_dir, "cameras.npz")
    if os.path.exists(camera_file):                       # keep the rigs of objects not rebuilt now
        cams = {**dict(np.load(camera_file)), **cams}
    np.savez(camera_file, **cams)
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(dict(n_observed_frames=ev["n_observed_frames"], grid_dx=ev["grid_dx"],
                       resimulation=dict(dx=ev["resimulation_dx"], boundary=ev["resimulation_boundary"],
                                         offset=ev["resimulation_offset"], n_frames=ev["chamfer_frames"])), f, indent=1)

    for s in seqs:
        name, obj = s["sequence"], s["object"]
        P, volume, nodes, X = particles[obj]
        clip_file = os.path.join(args.output_dir, "clips", f"{name}.npz")
        if args.simulate:
            traj, dt = mls_mpm.simulate(P, volume, float(s["E"]), float(s["nu"]), np.array(s["velocity"], float),
                                        np.array(s["angular_velocity"], float), float(s["drop_height"]), nodes,
                                        1 / sim["fps"], sim["duration"], sim["dx"], sim["density"], sim["boundary"],
                                        sim["cfl"], sim["max_dt"])
            if traj is None:
                print(f"{name}: diverged", flush=True)
                continue
            traj = traj - (traj[0] - X.astype(np.float32))[None]      # in the frame of the mesh (before the drop)
            np.savez_compressed(clip_file, traj=traj, frame_dt=1 / sim["fps"], E=float(s["E"]), nu=float(s["nu"]),
                                density=sim["density"], mesh=obj)
            print(f"{name}: simulated {len(traj)} frames, time step {dt:.3g} s", flush=True)
        if not os.path.exists(clip_file):
            print(f"{name}: no trajectory (download clips/ or use --simulate), skipped", flush=True)
            continue
        traj = np.load(clip_file)["traj"]
        np.savez(os.path.join(args.output_dir, "rollout", f"{name}.npz"), particles=P,
                 velocity=np.array(s["velocity"], float), angular_velocity=np.array(s["angular_velocity"], float),
                 floor=float(traj[:, :, 1].min()) - 0.002)


if __name__ == "__main__":
    main()
