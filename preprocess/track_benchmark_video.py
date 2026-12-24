"""Front end for trajectories tracked from the benchmark videos: MV-TAP tracks of the frame-0 surface points in the
multi-view video, then a frame-by-frame registration of the frame-0 points to the tracks (efm.tracking.point_fit).
Writes <output_dir>/<sequence>.npz (fit [T, N, 3], agree [T, M], surf_nodes [M], and the 2D tracks), the input of
estimate_material.py --backbone transformer. Run from the repository root:

    python -m preprocess.track_benchmark_video --data_dir ./data/benchmarks/pacnerf \
        --video_dir ./data/videos/pacnerf --output_dir ./output/tracking/pacnerf --mvtap_dir <MV-TAP root>
"""
import argparse
import os
import time

import numpy as np

from efm.utils import setup_determinism
from efm.datasets.benchmark import Benchmark
from efm.tracking.multiview_tap import load_cameras, load_video, track_points
from efm.tracking.point_fit import fit_points


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True)
    parser.add_argument("--video_dir", help="<sequence>.npz multi-view videos (with --fit_only, only their cameras are read)")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--mvtap_dir", help="root of the MV-TAP repository")
    parser.add_argument("--mvtap_checkpoint")
    parser.add_argument("--fit_only", action="store_true",
                        help="reuse the 2D tracks in <output_dir>/<sequence>.npz (e.g. a copy of ./data/tracked/<benchmark>) "
                             "and only redo the registration")
    parser.add_argument("--sequences", nargs="*", default=None, help="subset of sequences (default: all)")
    parser.add_argument("--max_points", type=int, default=900, help="tracked surface points (evenly subsampled)")
    args = parser.parse_args()

    bench = Benchmark(args.data_dir)
    os.makedirs(args.output_dir, exist_ok=True)
    n = bench.n_observed_frames
    for name in bench.clips(args.sequences):
        clip = bench.load(name)
        X0 = clip["trajectory"][0]
        sn = clip["mesh"].surface_nodes
        if len(sn) > args.max_points:
            sn = sn[np.linspace(0, len(sn) - 1, args.max_points).astype(int)]
        out = os.path.join(args.output_dir, f"{name}.npz")
        t0 = time.time()
        if args.fit_only:
            z = np.load(out)
            coords, vis, conf, sn = z["coords"], z["vis"], z["conf"], z["surf_nodes"]
            if "K" in z.files:
                K, w2c = z["K"], z["w2c"]
            else:                                       # the released tracks leave out the cameras of the video
                K, w2c = load_cameras(os.path.join(args.video_dir, f"{name}.npz"))
        else:
            frames, K, c2w = load_video(os.path.join(args.video_dir, f"{name}.npz"))
            coords, vis, conf, w2c = track_points(frames, K, c2w, X0[sn], args.mvtap_dir, args.mvtap_checkpoint)
            del frames
        t_track = time.time() - t0
        setup_determinism(0)
        P = np.stack([K @ w[:3, :4] for w in w2c])
        cams = np.stack([np.linalg.inv(w)[:3, 3] for w in w2c])
        t0 = time.time()
        fit, agree = fit_points(X0, coords[:, :n].astype(np.float64), P, sn, cams)
        t_fit = time.time() - t0
        np.savez(out, fit=fit, agree=agree, surf_nodes=sn, coords=coords, vis=vis,
                 conf=conf, K=K, w2c=w2c)
        err = np.concatenate([np.linalg.norm(fit[t, sn[agree[t]]] - clip["trajectory"][t, sn[agree[t]]], axis=1)
                              for t in range(1, n)])
        print(f"{name:20s} tracking {t_track:5.1f} s, fit {t_fit:4.1f} s, observed {agree[1:].mean():.2f} of the tracked "
              f"points, RMS error {1000 * np.sqrt((err ** 2).mean()):.2f} mm", flush=True)


if __name__ == "__main__":
    main()
