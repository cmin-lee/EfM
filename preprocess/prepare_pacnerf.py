"""Convert the public PAC-NeRF data (data.zip, simulation_data.zip, GT_table2.zip of the PAC-NeRF authors) into the EfM
benchmark format: the ground-truth particle trajectories of the mesh nodes, E and nu, and the cameras of the ten elastic
sequences, and the inputs of the re-simulation for the Chamfer distance (rollout/<sequence>.npz: frame-0 particles,
initial velocity, floor height, and the ground-truth particles of every frame). Run from the repository root:

    python -m preprocess.prepare_pacnerf --data_dir ./data/PAC-NeRF/data --simulation_dir ./data/PAC-NeRF/simulation_data \
        --gt_table ./data/PAC-NeRF/elastic.json --output_dir ./data/benchmarks/pacnerf
"""
import argparse
import json
import os

import numpy as np

from efm.datasets.public import mesh_from_particles, pacnerf_cameras, read_particle_sequence


def prepare_pacnerf(args):
    """PAC-NeRF elastic sequences -> EfM benchmark (particle trajectories of the mesh nodes, GT E and nu, cameras)."""
    gt = json.load(open(args.gt_table))
    for d in ("clips", "meshes", "rollout"):
        os.makedirs(os.path.join(args.output_dir, d), exist_ok=True)
    cams = {}
    for i in sorted(gt, key=int):
        name = f"elastic_{i}"
        frames = read_particle_sequence(os.path.join(args.simulation_dir, "elastic", i))
        mesh, nodes = mesh_from_particles(frames[0], args.n_nodes)
        np.savez(os.path.join(args.output_dir, "meshes", f"{name}.npz"), **mesh)
        traj = np.stack([p[nodes] for p in frames]).astype(np.float32)
        np.savez_compressed(os.path.join(args.output_dir, "clips", f"{name}.npz"), traj=traj, frame_dt=1.0 / 24.0,
                            E=float(gt[i]["E"]), nu=float(gt[i]["nu"]), density=1000.0, mesh=name)
        # initial velocity: mean particle velocity over the first frame interval, minus half a frame of gravity
        fdt = 1.0 / 24.0
        v0 = ((frames[1] - frames[0]) / fdt).mean(0) - 0.5 * np.array([0, -9.8, 0]) * fdt
        np.savez(os.path.join(args.output_dir, "rollout", f"{name}.npz"), particles=frames[0], velocity=v0,
                 angular_velocity=np.zeros(3), floor=float(traj[:, :, 1].min()) - 0.002,
                 reference=np.stack(frames).astype(np.float32))
        cams[f"{name}_positions"], cams[f"{name}_P"], cams[f"{name}_hw"] = pacnerf_cameras(
            os.path.join(args.data_dir, "elastic", i, "all_data.json"))
        print(f"{name}: {len(frames)} frames, {len(nodes)} nodes, E {gt[i]['E']:.0f}, nu {gt[i]['nu']:.3f}", flush=True)
    np.savez(os.path.join(args.output_dir, "cameras.npz"), **cams)
    with open(os.path.join(args.output_dir, "config.json"), "w") as f:
        json.dump(dict(n_observed_frames=11, grid_dx=0.02,
                       resimulation=dict(dx=0.02, boundary="sticky", offset=[0.5, 0.0, 0.5], n_frames=16)), f, indent=1)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True, help="the unzipped data/ of data.zip")
    parser.add_argument("--simulation_dir", required=True, help="the unzipped simulation_data/")
    parser.add_argument("--gt_table", required=True, help="elastic.json of GT_table2.zip")
    parser.add_argument("--n_nodes", type=int, default=2500)
    parser.add_argument("--output_dir", required=True)
    prepare_pacnerf(parser.parse_args())


if __name__ == "__main__":
    main()
