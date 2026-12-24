"""Dense multi-view tracking of the first frames of every real capture (efm.real_capture.dense_tracking), and the
tracked motion carried to the nodes of the registered mesh. Writes <output_dir>/<object>_tracks.npz (fit [T, P, 3] of the
tracker's control nodes, surf_nodes, view counts) and <output_dir>/<object>_mesh_trajectory.npz (trajectory [T, N, 3]),
the input of estimate_material.py --dataset real_captures. Needs diff-gaussian-rasterization. Run from the repository root:

    python -m preprocess.track_real_capture --data_dir ./data/real_captures --output_dir ./output/tracking/real_captures
"""
import argparse
import os

import numpy as np

from efm.real_capture.data import OBJECTS, load_capture
from efm.real_capture.dense_tracking import track_capture, tracks_to_mesh


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", default="./data/real_captures")
    parser.add_argument("--output_dir", default="./output/tracking/real_captures")
    parser.add_argument("--sequences", nargs="*", default=OBJECTS, help="subset of objects (default: all)")
    parser.add_argument("--n_frames", type=int, default=12, help="frames the material is estimated from")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for o in args.sequences:
        folder = os.path.join(args.data_dir, o)
        cap = load_capture(folder)
        print(f"{o}: tracking frames 0-{args.n_frames - 1}", flush=True)
        fit, sid, cnt = track_capture(cap, args.n_frames)
        np.savez(os.path.join(args.output_dir, f"{o}_tracks.npz"), fit=fit, surf_nodes=sid, view_count=cnt)
        rest = np.load(os.path.join(folder, "mesh.npz"))["positions"][0].astype(np.float64)
        np.savez(os.path.join(args.output_dir, f"{o}_mesh_trajectory.npz"), trajectory=tracks_to_mesh(fit, rest))


if __name__ == "__main__":
    main()
