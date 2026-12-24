"""Re-simulate estimated materials with the MPM of PAC-NeRF (efm/simulators/pacnerf), and save the particle trajectories
(scored by eval.py).

    # benchmark sequences: roll out the estimated (E, nu) from the ground-truth initial state, for the Chamfer distance
    python simulate.py --data_dir ./data/benchmarks/pacnerf --estimates ./output/estimate/pacnerf/estimates.tsv \
        --output_dir ./output/sim/pacnerf
    # real captures: the estimated Young's modulus, and it made 10x stiffer and 10x softer
    python simulate.py --dataset real_captures --data_dir ./data/real_captures \
        --estimates ./output/estimate/real_captures/estimates.tsv --output_dir ./output/sim/real_captures

Benchmarks: every sequence starts from the frame-0 particles of the ground truth with its initial velocity and spin, on
the grid of the benchmark generator (config.json "resimulation": 20 mm and a sticky floor for PAC-NeRF, 12.5 mm and a
separating floor for Spring-Gaus-Diverse, 8 particles per cell), and writes <output_dir>/<sequence>.npz.
Real captures: every re-simulation adds the viscous damping eta = tau E_est (tau = 4.5 ms, E_est the estimated
modulus), which stays the same for the stiffer and softer materials, so that only Young's modulus differs between the
three. It writes <output_dir>/<object>/<label>.npz.
"""
import argparse
import json
import multiprocessing as mp
import os

import numpy as np

from efm.real_capture.data import OBJECTS, read_ply_points
from efm.simulators.pacnerf import cfl_dt, simulate_drop

DX = 0.0065               # grid spacing of the re-simulation [m]
DENSITY = 1000.0
SCALES = {"estimated": 1.0, "10x_stiffer": 10.0, "10x_softer": 0.1}


def resimulate(folder, E_est, nu, tau, scale, n_frames):
    scene = json.load(open(os.path.join(folder, "scene.json")))
    fdt = scene["frame_dt"]
    nu = min(max(nu, 0.0), 0.45)
    eta = tau * E_est
    E = E_est * scale
    dt = cfl_dt(E, nu, DX, DENSITY)
    if eta > 0:
        dt = min(dt, DENSITY * DX * DX / (30.0 * eta))
    fps = float(f"{1 / fdt:.4f}")
    frames = int(round((n_frames - 1) * fdt * fps)) + 1
    args = (read_ply_points(os.path.join(folder, "initial_particles.ply")), E, nu, scene["initial_velocity"], fps, frames,
            DX, dt, eta, 0.0, "separate", DENSITY)
    return run(simulate_drop, args)


def run(fn, args, kwargs=None):
    with mp.get_context("spawn").Pool(1) as pool:            # a fresh taichi runtime for every simulation
        return pool.apply(fn, args, kwargs or {})


def read_estimates(path):
    rows = [l.split("\t") for l in open(path).read().strip().split("\n")]
    col = {k: i for i, k in enumerate(rows[0])}
    return {r[0]: (float(r[col["E"]]), float(r[col["nu"]])) for r in rows[1:]}


def simulate_benchmark(args):
    cfg = json.load(open(os.path.join(args.data_dir, "config.json")))["resimulation"]
    est = read_estimates(args.estimates)
    os.makedirs(args.output_dir, exist_ok=True)
    for name in args.sequences or list(est):
        E, nu = est[name]
        if not (E == E and E > 0):
            print(f"{name:20s} no valid estimate, skipped", flush=True)
            continue
        nu = float(np.clip(nu, 0.0, 0.45))
        r = np.load(os.path.join(args.data_dir, "rollout", f"{name}.npz"))
        clip = np.load(os.path.join(args.data_dir, "clips", f"{name}.npz"))
        fdt = float(clip["frame_dt"])
        n_frames = min(cfg["n_frames"], len(clip["traj"]))
        pos, ok = run(simulate_drop, (r["particles"], E, nu, r["velocity"], 1 / fdt, n_frames, cfg["dx"],
                                      cfl_dt(E, nu, cfg["dx"], DENSITY), 0.0, float(r["floor"]), cfg["boundary"],
                                      DENSITY), dict(device_memory_GB=10.0, angular_velocity=r["angular_velocity"],
                                                     offset=cfg["offset"]))
        np.savez(os.path.join(args.output_dir, f"{name}.npz"), positions=pos, E=E, nu=nu, stable=bool(ok))
        print(f"{name:20s} E {E:10.4g} Pa  nu {nu:.3f}  {len(pos)} frames  {'stable' if ok else 'UNSTABLE'}", flush=True)


def simulate_real_captures(args):
    est = read_estimates(args.estimates)
    for o in args.sequences or OBJECTS:
        folder = os.path.join(args.data_dir, o)
        n_frames = int(np.load(os.path.join(folder, "masks.npz"))["shape"][1])     # every frame with a real mask
        os.makedirs(os.path.join(args.output_dir, o), exist_ok=True)
        E_est, nu = est[o]
        for label, scale in SCALES.items():
            pos, ok = resimulate(folder, E_est, nu, args.tau, scale, n_frames)
            np.savez_compressed(os.path.join(args.output_dir, o, f"{label}.npz"), positions=pos, E=E_est * scale, nu=nu,
                                stable=bool(ok), frame_dt=json.load(open(os.path.join(folder, "scene.json")))["frame_dt"])
            print(f"{o:7s} {label:12s} E {E_est * scale:10.4g} Pa  {len(pos)} frames  {'stable' if ok else 'UNSTABLE'}",
                  flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="benchmark", choices=["benchmark", "real_captures"])
    parser.add_argument("--data_dir", required=True, help="a benchmark directory, or the real-capture directory")
    parser.add_argument("--estimates", required=True, help="estimates.tsv of estimate_material.py")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sequences", nargs="*", default=None, help="subset of sequences (default: all)")
    parser.add_argument("--tau", type=float, default=4.5e-3,
                        help="real captures: damping time constant, eta = tau x estimated E")
    args = parser.parse_args()
    simulate_real_captures(args) if args.dataset == "real_captures" else simulate_benchmark(args)


if __name__ == "__main__":
    main()
