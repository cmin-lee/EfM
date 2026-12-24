"""Video and object masks of the real captures from the Spring-Gaus authors' real_capture.zip, in the layout of
efm/real_capture/data.py. For every object it writes <output_dir>/<object>/video.npz (the undistorted frames the material
is estimated from, with the undistorted object mask as alpha, K and the OpenCV world-to-camera matrices of the three
views) and <output_dir>/<object>/masks.npz (the object masks of every frame, as released, packed bits). The world frame
has gravity along -y (the calibration frame rotated by x' = x, y' = -z, z' = y). Run from the repository root:

    python -m preprocess.prepare_real_captures --data_dir ./data/Spring-Gaus/real_capture --output_dir ./data/real_captures
"""
import argparse
import json
import os

import cv2
import numpy as np
from PIL import Image

OBJECTS = ["burger", "pig", "bun", "dog", "potato"]
VIEWS = ["C0733", "C0787", "C0801"]
FLIP = np.diag([1.0, -1.0, -1.0, 1.0])                       # OpenGL camera <-> OpenCV camera
R_WORLD = np.array([[1, 0, 0], [0, 0, -1], [0, 1, 0]], dtype=np.float64)


def world_to_camera(cal):
    """OpenCV world-to-camera matrices [V, 4, 4] in our world frame (computed through the OpenGL camera-to-world matrix
    of the original pipeline, so that the values are identical)."""
    out = []
    for cn in VIEWS:
        R, _ = cv2.Rodrigues(np.array(cal[cn]["rvecs"], dtype=np.float64).reshape(3))
        M = np.eye(4)
        M[:3, :3] = R
        M[:3, 3] = np.array(cal[cn]["tvecs"], dtype=np.float64).reshape(3)
        M[:3, :3] = M[:3, :3] @ R_WORLD.T
        c2w = np.linalg.inv(M) @ FLIP
        out.append(np.linalg.inv(c2w @ FLIP))
    return np.stack(out)


def prepare(dyn, obj, n_video_frames, n_mask_frames):
    seq = json.load(open(os.path.join(dyn, "sequences", obj, "0.json")))
    cal = json.load(open(os.path.join(dyn, "cameras_calib.json")))
    K = np.array(cal["camera_matrix"])
    dist = np.array(cal["distortion_coefficient"]).ravel()

    def frame(cn, t, mask=False):
        f = seq[cn][t]
        path = os.path.join(dyn, "videos_masks" if mask else "videos_images", cn, f.replace(".jpg", ".png") if mask else f)
        return cv2.undistort(np.array(Image.open(path).convert("L" if mask else "RGB")), K, dist, None, K)

    H, W = 1080, 1920
    rgba = np.zeros((len(VIEWS), n_video_frames, H, W, 4), np.uint8)
    for v, cn in enumerate(VIEWS):
        for t in range(n_video_frames):
            rgba[v, t, ..., :3] = frame(cn, t)
            rgba[v, t, ..., 3] = (frame(cn, t, True) > 127).astype(np.uint8) * 255
    # colour zeroed in the 2x2 blocks the tracker masks out (it renders at half resolution)
    a = rgba[..., 3].astype(np.float32) / 255
    keep = a.reshape(len(VIEWS), n_video_frames, H // 2, 2, W // 2, 2).mean((3, 5)) > 0.5
    rgba[..., :3][~np.repeat(np.repeat(keep, 2, 2), 2, 3)] = 0
    video = dict(rgba=rgba, K=K.astype(np.float64), w2c=world_to_camera(cal))
    masks = np.stack([np.stack([cv2.imread(os.path.join(dyn, "videos_masks", cn, seq[cn][t].replace(".jpg", ".png")), 0) > 127
                                for t in range(n_mask_frames)]) for cn in VIEWS])
    return video, dict(packed=np.packbits(masks, axis=-1), shape=np.array(masks.shape))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data_dir", required=True, help="the unzipped real_capture/ of real_capture.zip")
    parser.add_argument("--output_dir", required=True)
    parser.add_argument("--sequences", nargs="*", default=OBJECTS, help="subset of objects (default: all)")
    parser.add_argument("--n_video_frames", type=int, default=12, help="frames the material is estimated from")
    parser.add_argument("--n_mask_frames", type=int, default=20, help="frames scored by the silhouette IoU")
    args = parser.parse_args()
    for o in args.sequences:
        video, masks = prepare(os.path.join(args.data_dir, "dynamic"), o, args.n_video_frames, args.n_mask_frames)
        os.makedirs(os.path.join(args.output_dir, o), exist_ok=True)
        np.savez_compressed(os.path.join(args.output_dir, o, "video.npz"), **video)
        np.savez_compressed(os.path.join(args.output_dir, o, "masks.npz"), **masks)
        print(f"{o}: video {video['rgba'].shape}, masks {tuple(masks['shape'])}", flush=True)


if __name__ == "__main__":
    main()
