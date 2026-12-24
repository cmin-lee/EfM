"""Estimate Young's modulus and Poisson's ratio with EfM, and write <output_dir>/estimates.tsv (scored by eval.py).

    # benchmark sequences, F-GNN on the trajectory of the visible surface
    python estimate_material.py --data_dir ./data/benchmarks/pacnerf --output_dir ./output/estimate/pacnerf
    # benchmark sequences, point-based Transformer backbone on trajectories tracked from the videos
    python estimate_material.py --data_dir ./data/benchmarks/pacnerf --backbone transformer \
        --tracks_dir ./data/tracked/pacnerf --output_dir ./output/estimate/pacnerf_tracked
    # real captures, F-GNN on the dense tracks of frames 0-11
    python estimate_material.py --dataset real_captures --data_dir ./data/real_captures \
        --tracks_dir ./data/real_captures/dense_tracks --output_dir ./output/estimate/real_captures
"""
import argparse
import csv
import json
import os

import numpy as np

from efm.utils import setup_determinism  # noqa: F401  (sets the cuBLAS workspace before torch is used)
from efm.datasets.benchmark import Benchmark
from efm.simulators import DISCRETIZATIONS

CHECKPOINTS = {"fgnn": "./checkpoints/efm_fgnn.pt", "transformer": "./checkpoints/efm_transformer.pt"}


def write_tsv(path, fields, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fields, delimiter="\t")
        w.writeheader()
        w.writerows(rows)


def benchmark_fgnn(args, out):
    """F-GNN on the visible surface of every benchmark sequence."""
    from efm.fgnn import FGNN
    from efm.fgnn.estimate import estimate_material

    setup_determinism(0)
    bench = Benchmark(args.data_dir)
    net = FGNN.load(args.checkpoint)
    rows = []
    for name in bench.clips(args.sequences):
        clip = bench.load(name)
        r = estimate_material(clip, net, bench.n_observed_frames, bench.grid_dx, args.discretization, args.interior_field)
        rows.append(dict(sequence=name, E=r["E"], nu=r["nu"], mu=r["mu"], lam=r["lam"], relres=r["relres"],
                         time_fill=r["time"]["fill"], time_fgnn=r["time"]["fgnn"], time_solve=r["time"]["solve"]))
        write_tsv(out, list(rows[0]), rows)
        print(f"{name:20s} E {r['E']:10.4g} Pa (true {clip['E']:10.4g})  nu {r['nu']:.3f} (true {clip['nu']:.3f})  "
              f"{sum(r['time'].values()):.2f} s", flush=True)


def benchmark_transformer(args, out):
    """Point-based Transformer backbone on the trajectories tracked from the benchmark videos."""
    from efm.observation.tracked import tracked_observation
    from efm.transformer import PointTransformer, estimate_material

    bench = Benchmark(args.data_dir)
    net = PointTransformer.load(args.checkpoint)
    n = bench.n_observed_frames
    rows = []
    for name in bench.clips(args.sequences):
        path = os.path.join(args.tracks_dir, f"{name}.npz")
        if not os.path.exists(path):
            print(f"{name}: no tracks, skipped", flush=True)
            continue
        clip = bench.load(name)
        traj0 = clip["trajectory"][0]
        obs, vis = tracked_observation(np.load(path), traj0, n)
        setup_determinism(0)
        E, nu, relres = estimate_material(net, traj0, obs, vis, clip["frame_dt"], clip["density"], clip["gravity"],
                                          bench.grid_dx)
        rows.append(dict(sequence=name, E=E, nu=nu, relres=relres))
        write_tsv(out, list(rows[0]), rows)
        print(f"{name:20s} E {E:10.4g} Pa (true {clip['E']:10.4g})  nu {nu:.3f} (true {clip['nu']:.3f})", flush=True)


def real_captures(args, out):
    """F-GNN on the tracked trajectory of the registered mesh of every real capture (frames 0-11)."""
    from efm.fgnn import FGNN
    from efm.mesh import TetMesh
    from efm.real_capture.data import OBJECTS
    from efm.real_capture.estimate import estimate_material

    net = FGNN.load(args.checkpoint)
    lines = ["sequence\tE\tnu\trelres"]
    for o in args.sequences or OBJECTS:
        setup_determinism(0)
        folder = os.path.join(args.data_dir, o)
        m = np.load(os.path.join(folder, "mesh.npz"))
        mesh = TetMesh(m["positions"][0], m["tet_indices"], m["tet_surface_faces"], m["gravity"])
        traj = np.load(os.path.join(args.tracks_dir, f"{o}_mesh_trajectory.npz"))["trajectory"].astype(np.float64)
        frame_dt = json.load(open(os.path.join(folder, "scene.json")))["frame_dt"]
        E, nu, relres = estimate_material(net, mesh, traj, frame_dt)
        print(f"{o:7s} frames {len(traj)}  E {E:.5g} Pa  nu {nu:.3f}  relres {relres:.3f}", flush=True)
        lines.append(f"{o}\t{E:.6g}\t{nu:.4f}\t{relres:.4f}")
        open(out, "w").write("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="benchmark", choices=["benchmark", "real_captures"])
    parser.add_argument("--data_dir", required=True, help="a benchmark directory, or the real-capture directory")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--backbone", default="fgnn", choices=["fgnn", "transformer"],
                        help="transformer: benchmarks only, needs --tracks_dir")
    parser.add_argument("--checkpoint", default=None, help="default: ./checkpoints/efm_<backbone>.pt")
    parser.add_argument("--tracks_dir", default=None,
                        help="tracked trajectories: <sequence>.npz (benchmarks) or <object>_mesh_trajectory.npz (real)")
    parser.add_argument("--sequences", nargs="*", default=None, help="subset of sequences (default: all)")
    parser.add_argument("--interior_field", default="fgnn", choices=["fgnn", "harmonic"],
                        help="harmonic: the harmonic fill instead of the F-GNN (ablation without the network)")
    parser.add_argument("--discretization", default="mpm", choices=list(DISCRETIZATIONS))
    args = parser.parse_args()
    args.checkpoint = args.checkpoint or CHECKPOINTS[args.backbone]
    if (args.backbone == "transformer" or args.dataset == "real_captures") and args.tracks_dir is None:
        parser.error("--tracks_dir is required for the Transformer backbone and for the real captures")
    if args.dataset == "real_captures" and args.backbone != "fgnn":
        parser.error("the real captures use the F-GNN")

    os.makedirs(args.output_dir, exist_ok=True)
    out = os.path.join(args.output_dir, "estimates.tsv")
    if args.dataset == "real_captures":
        real_captures(args, out)
    elif args.backbone == "transformer":
        benchmark_transformer(args, out)
    else:
        benchmark_fgnn(args, out)
    print(f"estimates written to {out}")


if __name__ == "__main__":
    main()
