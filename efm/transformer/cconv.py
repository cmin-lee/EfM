"""Continuous convolution of WorldParticle's tokenizer (LocalFeatureExtractor) in plain torch.

The official code calls Open3D-ML (`open3d.ml.torch.ops.continuous_conv`), which does not load with our torch. This
reimplements the same operator with the official settings: fixed-radius neighbors (radius = filter_extent / 2, the
query point excluded), poly6 window importance, ball_to_cube_volume_preserving coordinate mapping, align_corners,
linear interpolation into a 4x4x4 kernel lattice (x fastest), normalize=False, kernel init U(-0.05, 0.05), zero bias.
The coordinate mapping and interpolation follow Open3D's CoordinateTransformation.h line by line.
"""
import math

import torch
from torch import nn


def _sphere_to_cylinder(x, y, z):
    sq = x * x + y * y + z * z
    nrm = sq.sqrt()
    pole = 1.25 * z * z > x * x + y * y
    s_pole = torch.sqrt(3 * nrm / (nrm + z.abs()).clamp_min(1e-12))
    s_eq = nrm / torch.sqrt(x * x + y * y).clamp_min(1e-12)
    s = torch.where(pole, s_pole, s_eq)
    zc = torch.where(pole, torch.copysign(nrm, z), 1.5 * z)
    zero = sq < 1e-12
    return (torch.where(zero, 0.0, x * s), torch.where(zero, 0.0, y * s), torch.where(zero, 0.0, zc))


def _cylinder_to_cube(x, y, z):
    sq = x * x + y * y
    nxy = sq.sqrt()
    xdom = y.abs() <= x.abs()
    tx = torch.copysign(nxy, x)
    ty = torch.copysign(nxy, y)
    k = 4 / math.pi
    x_new = torch.where(xdom, tx, ty * k * torch.atan(x / torch.where(y == 0, 1e-12, y)))
    y_new = torch.where(xdom, tx * k * torch.atan(y / torch.where(x == 0, 1e-12, x)), ty)
    zero = sq < 1e-12
    return torch.where(zero, 0.0, x_new), torch.where(zero, 0.0, y_new), z


def filter_coordinates(rel, extent, size=4):
    """rel [..., 3] (input minus output position) -> lattice coordinates in [0, size-1] (ball_to_cube_volume_preserving,
    align_corners)."""
    p = rel * (2.0 / extent)
    x, y, z = _sphere_to_cylinder(p[..., 0], p[..., 1], p[..., 2])
    x, y, z = _cylinder_to_cube(x, y, z)
    return (torch.stack([x, y, z], -1) * 0.5 + 0.5) * (size - 1)


def lattice_weights(c, size=4):
    """Linear interpolation (Open3D LINEAR, clamped): c [..., 3] -> dense weights [..., size**3], index z*s*s + y*s + x."""
    i0 = c.floor().clamp(0, size - 1)
    i1 = (i0 + 1).clamp(max=size - 1)
    a = (c - i0).clamp(0, 1)
    out = c.new_zeros(*c.shape[:-1], size ** 3)
    for cz in (0, 1):
        for cy in (0, 1):
            for cx in (0, 1):
                ix = i1[..., 0] if cx else i0[..., 0]
                iy = i1[..., 1] if cy else i0[..., 1]
                iz = i1[..., 2] if cz else i0[..., 2]
                w = ((a[..., 0] if cx else 1 - a[..., 0]) * (a[..., 1] if cy else 1 - a[..., 1])
                     * (a[..., 2] if cz else 1 - a[..., 2]))
                idx = (iz * size * size + iy * size + ix).long()
                out.scatter_add_(-1, idx[..., None], w[..., None])
    return out


def radius_neighbors(inp, out, radius, max_neighbors, exclude_self):
    """Indices [M, k] of up to max_neighbors input points within `radius` of each output point, mask, and the
    poly6 window importance (1 - r^2/R^2)^3."""
    k = min(max_neighbors + int(exclude_self), inp.shape[0])
    d2, idx = (torch.cdist(out, inp) ** 2).topk(k, largest=False)
    if exclude_self:
        d2, idx = d2[:, 1:], idx[:, 1:]
    mask = d2 < radius * radius
    if exclude_self:
        mask &= d2 > 1e-12
    imp = torch.clamp(1 - d2 / (radius * radius), 0, 1) ** 3 * mask
    return idx, mask, imp


class ContinuousConv(nn.Module):
    def __init__(self, in_channels, filters, kernel_size=4):
        super().__init__()
        self.size = kernel_size
        self.kernel = nn.Parameter(torch.empty(kernel_size ** 3, in_channels, filters).uniform_(-0.05, 0.05))
        self.bias = nn.Parameter(torch.zeros(filters))

    def forward(self, feats, inp_pos, out_pos, extent, nbr):
        """feats [N, Cin] or [B, N, Cin] (B feature sets on the same points, e.g. several frames) -> [(B,) M, Cout]."""
        idx, mask, imp = nbr
        with torch.autocast("cuda", enabled=False):
            rel = inp_pos.float()[idx] - out_pos.float()[:, None]                # [M, k, 3]
            w = lattice_weights(filter_coordinates(rel, extent, self.size), self.size) * imp[..., None]
            g = torch.einsum("mkc,...mkf->...mcf", w, feats.float()[..., idx, :])  # [(B,) M, 64, Cin]
            return g.flatten(-2) @ self.kernel.flatten(0, 1) + self.bias
