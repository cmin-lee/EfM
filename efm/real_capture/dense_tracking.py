"""Dense multi-view tracking of a real capture with dynamic 3D Gaussians (embedded deformation).

The Gaussians of the static capture (isotropic, colour, opacity and scale frozen after frame 0) are skinned to control
nodes. For every frame t = 1..T-1, the node positions and rotations are optimized, starting from the previous frame
extrapolated at constant velocity: first a global affine motion, then the per-node motion, against an L1 + D-SSIM
photometric loss and a rendered-alpha versus mask loss in every view, with local rigidity and rotation similarity with
respect to the previous frame, an as-rigid-as-possible term with respect to the rest shape, and a floor penalty.
Requires diff-gaussian-rasterization (https://github.com/graphdeco-inria/diff-gaussian-rasterization).
"""
import math
import time

import numpy as np
import torch
import torch.nn.functional as Fn
from scipy.spatial import cKDTree

from ..observation.points import surface_points

dev = "cuda"

# loss weights and optimization settings of the paper
W_IM, W_SEG, W_RIGID, W_ROT, W_ARAP, W_FLOOR = 1.0, 3.0, 0.5, 4.0, 2.0, 2.0
ITERS, ITERS_RIGID = 400, 150
LR_P, LR_R = 1e-3, 3e-3
K_SKIN, SKIN_SIGMA, K_GRAPH = 6, 1.0, 10
RES = 2                  # render at 1/RES of the video resolution
VIS_TOL = 0.004          # depth tolerance of the visibility test [m]


def rotvec2mat(r):
    th2 = (r * r).sum(-1, keepdim=True)
    th = torch.sqrt(th2 + 1e-12)
    A = torch.where(th2 < 1e-8, 1 - th2 / 6, torch.sin(th) / th)
    B = torch.where(th2 < 1e-8, 0.5 - th2 / 24, (1 - torch.cos(th)) / (th2 + 1e-12))
    z = torch.zeros_like(r[..., 0])
    K = torch.stack([z, -r[..., 2], r[..., 1], r[..., 2], z, -r[..., 0], -r[..., 1], r[..., 0], z], -1).reshape(*r.shape[:-1], 3, 3)
    I = torch.eye(3, device=r.device, dtype=r.dtype).expand_as(K)
    return I + A[..., None] * K + B[..., None] * (K @ K)


_WIN = None


def ssim(a, b):
    """SSIM of two images [3, H, W] (11 x 11 Gaussian window, sigma 1.5)."""
    global _WIN
    if _WIN is None:
        g = torch.exp(-((torch.arange(11) - 5) ** 2) / (2 * 1.5 * 1.5))
        g /= g.sum()
        _WIN = (g[:, None] @ g[None]).expand(3, 1, 11, 11).contiguous().to(dev)
    a, b = a[None], b[None]
    p = 5
    mu1, mu2 = Fn.conv2d(a, _WIN, padding=p, groups=3), Fn.conv2d(b, _WIN, padding=p, groups=3)
    s11 = Fn.conv2d(a * a, _WIN, padding=p, groups=3) - mu1 ** 2
    s22 = Fn.conv2d(b * b, _WIN, padding=p, groups=3) - mu2 ** 2
    s12 = Fn.conv2d(a * b, _WIN, padding=p, groups=3) - mu1 * mu2
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * mu1 * mu2 + C1) * (2 * s12 + C2)) / ((mu1 ** 2 + mu2 ** 2 + C1) * (s11 + s22 + C2))).mean()


_BOXES = {}


def box_of(m):
    """Crop box around a mask (30% margin, at least 16 px), cached per mask tensor."""
    k = (m.data_ptr(), m.shape)
    if k not in _BOXES:
        ys, xs = torch.nonzero(m > 0.5, as_tuple=True)
        y0, y1, x0, x1 = int(ys.min()), int(ys.max()), int(xs.min()), int(xs.max())
        mg = max(16, int(0.3 * max(y1 - y0, x1 - x0)))
        _BOXES[k] = (max(0, y0 - mg), min(m.shape[0], y1 + mg + 1), max(0, x0 - mg), min(m.shape[1], x1 + mg + 1))
    return _BOXES[k]


def imloss(rgb, a, img, m):
    """Photometric (0.8 L1 + 0.2 D-SSIM) and silhouette L1 losses on a crop around the mask."""
    y0, y1, x0, x1 = box_of(m)
    r, i_, a_, m_ = rgb[:, y0:y1, x0:x1], img[:, y0:y1, x0:x1], a[y0:y1, x0:x1], m[y0:y1, x0:x1]
    return 0.8 * (r - i_).abs().mean() + 0.2 * (1 - ssim(r, i_)), (a_ - m_).abs().mean()


class Camera:
    def __init__(self, K, w2c, W, H):
        self.W, self.H = int(W), int(H)
        fx, fy, cx, cy = K[0, 0], K[1, 1], K[0, 2], K[1, 2]
        n, f = 0.01, 100.0
        P = np.array([[2 * fx / W, 0, 2 * (cx + 0.5) / W - 1, 0], [0, 2 * fy / H, 2 * (cy + 0.5) / H - 1, 0],
                      [0, 0, f / (f - n), -f * n / (f - n)], [0, 0, 1, 0]])
        self.view = torch.tensor(w2c.T, dtype=torch.float32, device=dev).contiguous()
        self.full = torch.tensor((P @ w2c).T, dtype=torch.float32, device=dev).contiguous()
        self.campos = torch.tensor(np.linalg.inv(w2c)[:3, 3], dtype=torch.float32, device=dev)
        self.tx, self.ty = W / (2 * fx), H / (2 * fy)
        self.Rcw = torch.tensor(w2c[:3, :3], dtype=torch.float32, device=dev)
        self.tcw = torch.tensor(w2c[:3, 3], dtype=torch.float32, device=dev)
        self.K = torch.tensor(K, dtype=torch.float32, device=dev)

    def render(self, xyz, col, op, scale, bg=None):
        from diff_gaussian_rasterization import GaussianRasterizationSettings, GaussianRasterizer
        bg = torch.zeros(3, device=dev) if bg is None else bg
        st = GaussianRasterizationSettings(image_height=self.H, image_width=self.W, tanfovx=self.tx, tanfovy=self.ty, bg=bg,
                                           scale_modifier=1.0, viewmatrix=self.view, projmatrix=self.full, sh_degree=0,
                                           campos=self.campos, prefiltered=False, debug=False)
        m2 = torch.zeros_like(xyz, requires_grad=True)
        rot = torch.zeros(len(xyz), 4, device=dev)
        rot[:, 0] = 1
        img, _ = GaussianRasterizer(st)(means3D=xyz, means2D=m2, shs=None, colors_precomp=col, opacities=op,
                                        scales=scale[:, None].expand(-1, 3).contiguous(), rotations=rot, cov3D_precomp=None)
        return img

    def render_full(self, xyz, col, op, scale):
        """rgb [3, H, W] (black background), alpha [H, W], depth [H, W] (expected camera z)."""
        z = xyz @ self.Rcw[2] + self.tcw[2]
        aux = torch.stack([torch.ones_like(z), z, torch.zeros_like(z)], 1)
        rgb = self.render(xyz, col, op, scale)
        a2 = self.render(xyz, aux, op, scale)
        return rgb, a2[0], a2[1] / a2[0].clamp_min(1e-4)

    def project(self, X):
        Pc = X @ self.Rcw.T + self.tcw
        uv = Pc[:, :2] / Pc[:, 2:3] * torch.stack([self.K[0, 0], self.K[1, 1]]) + self.K[:2, 2]
        return uv, Pc[:, 2]


def cameras(K, w2c, W, H, res=RES):
    Kd = K.copy()
    Kd[:2] /= res
    Kd[0, 2] = (K[0, 2] + 0.5) / res - 0.5
    Kd[1, 2] = (K[1, 2] + 0.5) / res - 0.5
    return [Camera(Kd, w, W // res, H // res) for w in w2c]


def to_image(rgba, res=RES):
    """uint8 [H, W, 4] -> masked rgb [3, h, w] and alpha [h, w] at 1/res resolution."""
    x = torch.tensor(rgba, device=dev).float() / 255.0
    x = x.permute(2, 0, 1)[None]
    if res > 1:
        x = Fn.avg_pool2d(x, res)
    x = x[0]
    m = x[3]
    return x[:3] * (m > 0.5).float()[None], m


def refit_colors(G, cams, imgs, masks, iters=300, carve_px=1):
    """Frame 0 on the tracking views, geometry fixed: drop Gaussians that project outside any (dilated) mask, refit shared
    opacity, colour and scale with the mask loss (prune opacity < 0.05), then fit per-view colours (lighting, exposure)."""
    xyz, col0, op, sc = G
    keep = torch.ones(len(xyz), dtype=torch.bool, device=dev)
    for cm, m in zip(cams, masks):
        md = Fn.max_pool2d((m > 0.5).float()[None, None], 2 * carve_px + 1, 1, carve_px)[0, 0] > 0.5
        uv, z = cm.project(xyz)
        u, v = uv[:, 0].round().long().clamp(0, cm.W - 1), uv[:, 1].round().long().clamp(0, cm.H - 1)
        keep &= md[v, u]
    xyz, col0, op, sc = xyz[keep], col0[keep], op[keep], sc[keep]
    cl = torch.logit(col0.clamp(1e-3, 1 - 1e-3)).clone().requires_grad_(True)
    ol = torch.logit(op.clamp(1e-3, 1 - 1e-3)).clone().requires_grad_(True)
    sl = torch.log(sc).clone().requires_grad_(True)
    o = torch.optim.Adam([{"params": [cl], "lr": 2e-2}, {"params": [ol], "lr": 5e-2}, {"params": [sl], "lr": 5e-3}])
    for it in range(iters * 2):
        v = it % len(cams)
        rgb, a, _ = cams[v].render_full(xyz, torch.sigmoid(cl), torch.sigmoid(ol), torch.exp(sl))
        li, ls = imloss(rgb, a, imgs[v], masks[v])
        loss = li + W_SEG * ls
        o.zero_grad()
        loss.backward()
        o.step()
    op_new = torch.sigmoid(ol).detach()
    keep = op_new[:, 0] > 0.05
    xyz, col0, op, sc = xyz[keep], torch.sigmoid(cl).detach()[keep], op_new[keep], torch.exp(sl).detach()[keep]
    G[:] = [xyz, col0, op, sc]
    cols = []
    for v, cm in enumerate(cams):
        cl = torch.logit(col0.clamp(1e-3, 1 - 1e-3)).clone().requires_grad_(True)
        o = torch.optim.Adam([cl], lr=2e-2)
        for it in range(iters):
            rgb = cm.render(xyz, torch.sigmoid(cl), op, sc)
            loss = imloss(rgb, masks[v], imgs[v], masks[v])[0]
            o.zero_grad()
            loss.backward()
            o.step()
        cols.append(torch.sigmoid(cl).detach())
    return cols


def knn_graph(X, k):
    d, nb = cKDTree(X).query(X, k + 1)
    d, nb = d[:, 1:], nb[:, 1:]
    sp = np.median(d[:, 0])
    w = np.exp(-d ** 2 / (2 * (2 * sp) ** 2))
    return torch.tensor(nb, device=dev), torch.tensor(w, device=dev, dtype=torch.float32), sp


def track(G, cols, X0, cams, frames, floor_y=0.0, verbose=True):
    """G = [xyz, rgb, opacity, scale] Gaussians at frame 0, cols per-view colours, X0 [N, 3] control nodes,
    frames: list of (images [V], masks [V]) for t = 0..T-1. Returns node trajectories [T, N, 3], the skinning function
    and the node rotations."""
    xyz0, _, op, sc = G
    N = len(X0)
    X0t = torch.tensor(X0, device=dev, dtype=torch.float32)
    d, nb = cKDTree(X0).query(xyz0.cpu().numpy(), K_SKIN)
    sp_n = np.median(cKDTree(X0).query(X0, 2)[0][:, 1])
    w = np.exp(-d ** 2 / (2 * (SKIN_SIGMA * sp_n) ** 2))
    w /= w.sum(1, keepdims=True).clip(1e-12)
    snb, sw = torch.tensor(nb, device=dev), torch.tensor(w, device=dev, dtype=torch.float32)
    loc = xyz0[:, None, :] - X0t[snb]                                         # [G, K, 3]
    gnb, gw, sp = knn_graph(X0, K_GRAPH)
    drest = X0t[gnb] - X0t[:, None]

    def gauss_pos(p, R):
        return (sw[..., None] * (torch.einsum("gkij,gkj->gki", R[snb], loc) + p[snb])).sum(1)

    def floor_loss(xg):
        return W_FLOOR * (torch.relu(floor_y - xg[:, 1]) ** 2).mean() / sp ** 2

    P = [X0t.clone()]
    Rm = [torch.eye(3, device=dev).expand(N, 3, 3).clone()]
    for t in range(1, len(frames)):
        imgs, masks = frames[t]
        t0 = time.time()
        p_init = 2 * P[-1] - P[-2] if t >= 2 else P[-1].clone()
        R_prev = Rm[-1]
        # (A) global affine motion on top of the extrapolated previous state
        ctr = p_init.mean(0)
        gr = torch.zeros(3, device=dev, requires_grad=True)
        gt_ = torch.zeros(3, device=dev, requires_grad=True)
        gA = torch.zeros(3, 3, device=dev, requires_grad=True)
        o = torch.optim.Adam([{"params": [gr], "lr": 3e-3}, {"params": [gt_], "lr": 1e-3}, {"params": [gA], "lr": 2e-3}])
        for it in range(ITERS_RIGID):
            Rg = rotvec2mat(gr) + gA
            p = (p_init - ctr) @ Rg.T + ctr + gt_
            R = Rg @ R_prev
            xg = gauss_pos(p, R)
            loss = 0
            for v, cm in enumerate(cams):
                rgb, a, _ = cm.render_full(xg, cols[v], op, sc)
                li, ls = imloss(rgb, a, imgs[v], masks[v])
                loss = loss + W_IM * li + W_SEG * ls
            loss = loss + floor_loss(xg)
            o.zero_grad()
            loss.backward()
            o.step()
        with torch.no_grad():
            Rg = rotvec2mat(gr) + gA
            p_start = (p_init - ctr) @ Rg.T + ctr + gt_
            R_start = Rg @ R_prev
        # (B) per-node positions and rotation increments
        p = p_start.clone().requires_grad_(True)
        dr = torch.zeros(N, 3, device=dev, requires_grad=True)
        o = torch.optim.Adam([{"params": [p], "lr": LR_P}, {"params": [dr], "lr": LR_R}])
        sched = torch.optim.lr_scheduler.LambdaLR(o, lambda i: 0.1 ** (i / ITERS))
        dprev = p_start[gnb] - p_start[:, None]                              # offsets of the globally warped previous frame
        for it in range(ITERS):
            R = rotvec2mat(dr) @ R_start
            xg = gauss_pos(p, R)
            lim = lseg = 0
            for v, cm in enumerate(cams):
                rgb, a, _ = cm.render_full(xg, cols[v], op, sc)
                li, ls = imloss(rgb, a, imgs[v], masks[v])
                lim = lim + li
                lseg = lseg + ls
            Rrel = rotvec2mat(dr)                                            # rotation since the reference
            cur = p[gnb] - p[:, None]
            lrig = (gw[..., None] * (cur - torch.einsum("nij,nkj->nki", Rrel, dprev)) ** 2).sum(-1).mean() / sp ** 2
            lrot = (gw[..., None, None] * (Rrel[gnb] - Rrel[:, None]) ** 2).sum((-1, -2)).mean()
            larap = (gw[..., None] * (cur - torch.einsum("nij,nkj->nki", R, drest)) ** 2).sum(-1).mean() / sp ** 2
            loss = W_IM * lim + W_SEG * lseg + W_RIGID * lrig + W_ROT * lrot + W_ARAP * larap + floor_loss(xg)
            o.zero_grad()
            loss.backward()
            o.step()
            sched.step()
        with torch.no_grad():
            R = rotvec2mat(dr) @ R_start
            P.append(p.detach().clone())
            Rm.append(R.detach().clone())
            if verbose:
                xg = gauss_pos(P[-1], R)
                ious = []
                for v, cm in enumerate(cams):
                    _, a, _ = cm.render_full(xg, cols[v], op, sc)
                    A, M = a > 0.5, masks[v] > 0.5
                    ious.append(float((A & M).sum() / (A | M).sum().clamp_min(1)))
                print(f"  frame {t}: silhouette IoU {np.round(ious, 3)} ({time.time() - t0:.0f} s)", flush=True)
    return torch.stack(P).cpu().numpy().astype(np.float64), gauss_pos, torch.stack(Rm)


def visibility(fit, surf_ids, G, cams, gauss_pos, Rall, tol=VIS_TOL):
    """Number of views [T, M] in which each surface node is visible: it projects inside the image, the rendered alpha
    there is above 0.5 and its depth is within tol of the rendered depth."""
    xyz0, _, op, sc = G
    cnt = np.zeros((len(fit), len(surf_ids)), int)
    col = torch.ones(len(xyz0), 3, device=dev)
    with torch.no_grad():
        for t in range(len(fit)):
            p = torch.tensor(fit[t], device=dev, dtype=torch.float32)
            xg = gauss_pos(p, Rall[t])
            Xs = p[surf_ids]
            for cm in cams:
                _, a, dep = cm.render_full(xg, col, op, sc)
                uv, z = cm.project(Xs)
                u, v = uv[:, 0].round().long(), uv[:, 1].round().long()
                ok = (u >= 0) & (v >= 0) & (u < cm.W) & (v < cm.H) & (z > 0)
                u, v = u.clamp(0, cm.W - 1), v.clamp(0, cm.H - 1)
                ok &= (a[v, u] > 0.5) & (z <= dep[v, u] + tol)
                cnt[t] += ok.cpu().numpy().astype(int)
    return cnt


def track_capture(capture, n_frames=12, verbose=True):
    """Dense tracks of the control nodes of a real capture (efm.real_capture.data.load_capture) over frames 0..n_frames-1.
    Returns fit [T, N, 3], surf_nodes [M] and the number of views that see each surface node [T, M]."""
    _BOXES.clear()            # the memory of a freed mask can be reused by the next capture
    torch.manual_seed(0)
    np.random.seed(0)
    rgba = capture["rgba"][:, :n_frames]
    H, W = rgba.shape[2:4]
    cams = cameras(capture["K"], capture["w2c"], W, H)
    X0 = capture["tracking_nodes"]
    G = [torch.tensor(capture["gaussians"][k], dtype=torch.float32, device=dev) for k in ("xyz", "rgb", "opacity", "scale")]
    frames = []
    for t in range(n_frames):
        ims = [to_image(rgba[v, t]) for v in range(len(cams))]
        frames.append(([i[0] for i in ims], [i[1] for i in ims]))
    cols = refit_colors(G, cams, frames[0][0], frames[0][1])
    sid = np.nonzero(surface_points(X0))[0]
    fit, gauss_pos, Rall = track(G, cols, X0, cams, frames, verbose=verbose)
    cnt = visibility(fit, torch.tensor(sid, device=dev), G, cams, gauss_pos, Rall)
    return fit, sid, cnt


def tracks_to_mesh(fit, mesh_rest, k=4):
    """Carry the tracked displacements to the mesh nodes: each node moves with the inverse-distance weighted mean
    displacement of its k nearest tracked points at frame 0. fit [T, P, 3], mesh_rest [N, 3] -> [T, N, 3]."""
    d, nn = cKDTree(fit[0]).query(mesh_rest, k=k)
    w = 1 / (d + 1e-4)
    w /= w.sum(1, keepdims=True)
    return mesh_rest[None] + np.einsum("nk,tnkc->tnc", w, fit[:, nn] - fit[0][nn][None])
