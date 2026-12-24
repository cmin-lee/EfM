"""Multi-view videos of the PAC-NeRF elastic sequences from the PAC-NeRF authors' data.zip, the input of the MV-TAP front
end (preprocess/track_benchmark_video.py). Writes <output_dir>/elastic_<i>.npz with rgba [V, T, H, W, 4] uint8,
K [3, 3], c2w [V, 4, 4] (OpenGL) and the image size W, H. The frame at t = -1 (before the first benchmark frame) is left
out. Run from the repository root:

    python -m preprocess.prepare_pacnerf_videos --data_dir ./data/PAC-NeRF/data --output_dir ./data/videos/pacnerf
"""
import argparse
import json
import os

import numpy as np
from PIL import Image


def homogeneous(M):
    M = np.array(M, dtype=np.float64)
    return np.vstack([M, [0, 0, 0, 1]]) if M.shape == (3, 4) else M


def build_video(folder):
    meta = json.load(open(os.path.join(folder, "all_data.json")))
    by_camera = {}
    for fr in meta:
        name = os.path.basename(fr["file_path"])
        by_camera.setdefault(int(name.split("_")[1]) if "_" in name else 0, []).append(fr)
    cams = sorted(by_camera)
    c2w = np.stack([homogeneous(by_camera[c][0]["c2w"]) for c in cams])
    Ks = np.stack([np.array(by_camera[c][0]["intrinsic"], dtype=np.float64) for c in cams])
    assert np.allclose(Ks, Ks[0], atol=1e-6), "one intrinsic matrix for all views expected"
    rgba = []
    for c in cams:
        frames = sorted((fr for fr in by_camera[c] if float(fr.get("time", 0)) >= -1e-9), key=lambda fr: fr["time"])
        rgba.append(np.stack([np.array(Image.open(os.path.join(folder, fr["file_path"])).convert("RGBA")) for fr in frames]))
    rgba = np.stack(rgba)
    return dict(rgba=rgba, K=Ks[0], c2w=c2w, W=rgba.shape[3], H=rgba.shape[2])


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True, help="the unzipped data/ of data.zip")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sequences", nargs="*", default=[str(i) for i in range(10)], help="elastic sequence indices")
    args = parser.parse_args()
    os.makedirs(args.output_dir, exist_ok=True)
    for i in args.sequences:
        v = build_video(os.path.join(args.data_dir, "elastic", i))
        np.savez(os.path.join(args.output_dir, f"elastic_{i}.npz"), **v)
        print(f"elastic_{i}: {v['rgba'].shape[0]} views, {v['rgba'].shape[1]} frames, {v['H']}x{v['W']}", flush=True)


if __name__ == "__main__":
    main()
