"""2D tracks of known frame-0 surface points in calibrated multi-view videos with MV-TAP (Koo et al. 2026).

MV-TAP is an external dependency (https://github.com/cvlab-kaist/MV-TAP): pass its repository root and checkpoint.
Every query is the projection of a frame-0 surface point at frame 0, so each track belongs to a known point.
"""
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

_FLIP_YZ = np.diag([1.0, -1.0, -1.0, 1.0])       # OpenGL camera (y up, looking along -z) -> OpenCV


def load_video(path):
    """Multi-view video npz: rgb [V, T, H, W, 3] or rgba [V, T, H, W, 4] uint8, K [3, 3], c2w [V, 4, 4] (OpenGL)."""
    d = np.load(path, allow_pickle=True)
    frames = d["rgb"] if "rgb" in d.files else d["rgba"]
    return frames, d["K"].astype(np.float64), d["c2w"].astype(np.float64)


def load_cameras(path):
    """K [3, 3] and OpenCV world-to-camera matrices w2c [V, 4, 4] of a multi-view video npz, without reading the frames."""
    d = np.load(path, allow_pickle=True)
    return d["K"].astype(np.float64), world_to_camera(d["c2w"].astype(np.float64))


def world_to_camera(c2w):
    return np.stack([np.linalg.inv(c2w[v] @ _FLIP_YZ) for v in range(len(c2w))])


def track_points(frames, K, c2w, points, mvtap_dir, checkpoint, res=(384, 512), query_chunk=300, background=1.0,
                 device="cuda:0"):
    """frames [V, T, H, W, 3|4] uint8, K [3, 3], c2w [V, 4, 4], points [N, 3] frame-0 positions of the tracked points.

    Returns coords [V, T, N, 2] in pixels of the input video, MV-TAP visibility and confidence [V, T, N], and the
    OpenCV world-to-camera matrices w2c [V, 4, 4]. RGBA frames are composited over a white background.
    """
    sys.path.insert(0, mvtap_dir)
    from omegaconf import OmegaConf
    from models.mvtap import MVTAP

    V, T, H0, W0, _ = frames.shape
    RESH, RESW = res
    w2c = world_to_camera(c2w)
    sx, sy = RESW / W0, RESH / H0
    Kr = K.copy()
    Kr[0, 0] *= sx
    Kr[1, 1] *= sy
    Kr[0, 2] *= sx
    Kr[1, 2] *= sy
    queries = np.zeros((V, len(points), 3), np.float32)               # (frame, u, v), all queries at frame 0
    for v in range(V):
        Pc = (w2c[v, :3, :3] @ points.T).T + w2c[v, :3, 3]
        queries[v, :, 1] = Kr[0, 0] * Pc[:, 0] / Pc[:, 2] + Kr[0, 2]
        queries[v, :, 2] = Kr[1, 1] * Pc[:, 1] / Pc[:, 2] + Kr[1, 2]
    vs = []
    for v in range(V):
        fr = []
        for t in range(T):
            img = torch.from_numpy(np.ascontiguousarray(frames[v, t])).to(device).float() / 255.0
            if img.shape[-1] == 4:
                img = img[..., :3] * img[..., 3:4] + background * (1.0 - img[..., 3:4])
            fr.append(F.interpolate((img.permute(2, 0, 1) * 255.0)[None], size=(RESH, RESW), mode="bilinear",
                                    align_corners=False)[0].cpu())
        vs.append(torch.stack(fr, 0))
    video = torch.stack(vs, 0).unsqueeze(0).to(device)                           # [1, V, T, 3, H, W]
    q = torch.from_numpy(queries).unsqueeze(0).to(device)                        # [1, V, N, 3]
    Kt = torch.from_numpy(np.broadcast_to(Kr, (V, T, 3, 3)).copy()).float()[None].to(device)
    Et = torch.from_numpy(w2c).float()[:, None].expand(V, T, 4, 4)[None].to(device)

    cfg = OmegaConf.load(os.path.join(mvtap_dir, "configs", "model", "mvtap.yaml"))
    model = MVTAP(**{k: v for k, v in cfg.model.items() if k != "_target_"}).to(device).eval()
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)["state_dict"]
    model.load_state_dict({k[len("model."):]: v for k, v in state.items() if k.startswith("model.")}, strict=False)
    # no warm-up pass: it changes cuDNN's algorithm choice and with it the tracks
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True
    cc, vv, cf = [], [], []
    with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
        for s in range(0, len(points), query_chunk):
            co, vi, conf, _ = model(video, q[:, :, s:s + query_chunk], Kt, Et, iters=6)
            cc.append(co.float().cpu().numpy()[0])
            vv.append(vi.float().cpu().numpy()[0])
            cf.append(conf.float().cpu().numpy()[0])
            torch.cuda.empty_cache()
    coords = np.concatenate(cc, 2)
    coords[..., 0] /= sx
    coords[..., 1] /= sy
    return coords, np.concatenate(vv, 2), np.concatenate(cf, 2), w2c
