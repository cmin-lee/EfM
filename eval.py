"""Score the output of estimate_material.py and simulate.py, and write the per-sequence metrics next to it.

    # benchmarks: mean |log10 E error| and mean |nu error| of <output_path>/estimates.tsv, and the Chamfer distance of the
    # re-simulations in --sim_dir (simulate.py) to the ground truth on the observed and the future frames
    python eval.py --data_dir ./data/benchmarks/pacnerf --output_path ./output/estimate/pacnerf \
        --sim_dir ./output/sim/pacnerf
    # real captures: silhouette IoU of the re-simulations in <output_path> against the real object masks
    python eval.py --dataset real_captures --data_dir ./data/real_captures --output_path ./output/sim/real_captures
"""
import argparse
import csv
import json
import os

import numpy as np

from metric import log_E_error, nu_error, rollout_chamfer, silhouette_iou

LABELS = ["estimated", "10x_stiffer", "10x_softer"]       # written by simulate.py


def eval_benchmark(args):
    from efm.datasets.benchmark import Benchmark
    bench = Benchmark(args.data_dir, device="cpu")
    with open(os.path.join(args.output_path, "estimates.tsv")) as f:
        estimates = list(csv.DictReader(f, delimiter="\t"))
    chamfer = args.sim_dir is not None and os.path.isdir(args.sim_dir)
    if args.sim_dir is not None and not chamfer:
        print(f"no re-simulations in {args.sim_dir} (run simulate.py), Chamfer distance skipped")
    if chamfer:
        sim_cfg = bench.config["resimulation"]
    rows = []
    for r in estimates:
        name = r["sequence"]
        E_true, nu_true = bench.ground_truth(name)
        E, nu = float(r["E"]), float(r["nu"])
        row = dict(sequence=name, E=E, nu=nu, E_true=E_true, nu_true=nu_true,
                   log_E_error=log_E_error(E, E_true), nu_error=nu_error(nu, nu_true))
        line = f"{name:20s} |log10 E error| {row['log_E_error']:.3f}   |nu error| {row['nu_error']:.3f}"
        if chamfer:
            row["cd_rec"] = row["cd_pred"] = float("nan")
            sim_file = os.path.join(args.sim_dir, f"{name}.npz")
            if os.path.exists(sim_file):
                rollout = np.load(os.path.join(args.data_dir, "rollout", f"{name}.npz"))
                reference = rollout["reference"] if "reference" in rollout.files else \
                    np.load(os.path.join(args.data_dir, "clips", f"{name}.npz"))["traj"]
                n_frames = min(sim_cfg["n_frames"], len(reference))
                row["cd_rec"], row["cd_pred"] = rollout_chamfer(np.load(sim_file)["positions"], reference,
                                                                bench.n_observed_frames, n_frames)
            line += f"   CD_rec {row['cd_rec']:.3f}   CD_pred {row['cd_pred']:.3f}"
        rows.append(row)
        print(line, flush=True)
    with open(os.path.join(args.output_path, "metrics.tsv"), "w", newline="") as f:
        w = csv.DictWriter(f, list(rows[0]), delimiter="\t")
        w.writeheader()
        w.writerows(rows)
    le = np.array([r["log_E_error"] for r in rows])
    dn = np.array([r["nu_error"] for r in rows])
    print(f"\n{len(rows)} sequences   mean |log10 E error| {np.nanmean(le):.4f} (median {np.nanmedian(le):.4f})   "
          f"mean |nu error| {np.nanmean(dn):.4f}")
    if chamfer:
        cr = np.array([r["cd_rec"] for r in rows])
        cp = np.array([r["cd_pred"] for r in rows])
        print(f"{int(np.isfinite(cr).sum())} re-simulations   mean CD_rec {np.nanmean(cr):.3f}   "
              f"mean CD_pred {np.nanmean(cp):.3f}   (10^3 mm^2)")


def eval_real_captures(args):
    from efm.real_capture.data import OBJECTS, load_cameras, load_masks
    objects = args.sequences or [o for o in OBJECTS if os.path.isdir(os.path.join(args.output_path, o))]
    table, per_frame = {}, {}
    for o in objects:
        folder = os.path.join(args.data_dir, o)
        masks = load_masks(folder)
        K, w2c = load_cameras(folder)
        for label in LABELS:
            sim = np.load(os.path.join(args.output_path, o, f"{label}.npz"))
            iou = silhouette_iou(sim["positions"], masks, K, w2c).mean(1)       # mean over the views, per frame
            per_frame[f"{o}/{label}"] = dict(iou=iou.tolist(), E=float(sim["E"]), nu=float(sim["nu"]),
                                             stable=bool(sim["stable"]))
            table[o, label] = (iou[:args.n_fit].mean(), iou[args.n_fit:].mean())
            print(f"{o:7s} {label:12s} E {float(sim['E']):10.4g} Pa  IoU_rec {table[o, label][0]:.3f}  "
                  f"IoU_pred {table[o, label][1]:.3f}", flush=True)
    json.dump(per_frame, open(os.path.join(args.output_path, "metrics.json"), "w"), indent=1)
    names = [l.replace("_", " ") for l in LABELS]
    print("\n| object | " + " | ".join(f"{k} rec / pred" for k in names) + " |")
    print("|---|" + "---|" * len(LABELS))
    for o in objects:
        print(f"| {o} | " + " | ".join(f"{table[o, k][0]:.2f} / {table[o, k][1]:.2f}" for k in LABELS) + " |")
    print("| mean | " + " | ".join(f"{np.mean([table[o, k][0] for o in objects]):.3f} / "
                                   f"{np.mean([table[o, k][1] for o in objects]):.3f}" for k in LABELS) + " |")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dataset", default="benchmark", choices=["benchmark", "real_captures"])
    parser.add_argument("--data_dir", required=True, help="ground truth: a benchmark directory, or the real captures")
    parser.add_argument("--output_path", required=True, help="output folder of estimate_material.py or simulate.py")
    parser.add_argument("--sim_dir", default=None, help="benchmarks: re-simulations of simulate.py (Chamfer distance)")
    parser.add_argument("--sequences", nargs="*", default=None, help="real captures: subset of objects")
    parser.add_argument("--n_fit", type=int, default=12,
                        help="real captures: frames the material was estimated from (IoU_rec); the rest is IoU_pred")
    args = parser.parse_args()
    eval_real_captures(args) if args.dataset == "real_captures" else eval_benchmark(args)


if __name__ == "__main__":
    main()
