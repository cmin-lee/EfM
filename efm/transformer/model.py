"""Point-based Transformer backbone of the interior field: per point, the deformation gradient F and a corrected position,
from partial, noisy observed displacements. No mesh, no connectivity.

The network is built from the official WorldParticle modules (efm.transformer.worldparticle, MIT) with the official
configuration: tokenizer = continuous convolutions (4x4x4 kernel, ball-to-cube volume-preserving mapping, poly6 window,
radius 0.5 x filter extent, filter extent = 1.5 x 6 x particle radius) over the points and over floor samples with their
normals, plus a dense layer on each point's own features, concatenated to 3 x 384 = 1152 channels; encoder =
CrossAttentionWeightedPoswithFeature (6 self-attention + token-merging layers, 16 heads, k-partite 2, 3D RoPE), which
halves the tokens 6 times into super-points; decoder = SuperParticleDecoder (8 layers: cross-attention from every point
to the super-points, self-attention among points, SwiGLU FFN 512, 12 heads, RoPE dim 48, RMSNorm, qk-norm); head =
4 x [Linear 512, ReLU, LayerNorm] + Linear.

Inverse-problem adaptations:
  - per point, the head predicts the displacement u and F at a target frame t (15 numbers: u, a 6D rotation and a
    symmetric log-stretch, F_body = R exp(S)) as corrections of the mesh-free scaffold (efm.transformer.scaffold):
    u = u_fill + d o_u, R = R(o_R) R_fill, S = S_fill + s o_S;
  - the positions that define neighborhoods, RoPE and token merging are the initial positions, so tracking noise does
    not move the geometry; observations enter as features: observed displacements and flags over a window of
    2 x window_half + 1 frames, the scaffold displacement and log-stretch, a surface flag, log d and log s;
  - frames are canonicalized (efm.transformer.canon.Canon), displacements are normalized by the sequence displacement
    scale d, and positions are scaled so that the point spacing is the official 2 x 0.012, so the official radii and
    RoPE frequencies apply unchanged;
  - the floor enters as boundary samples at point spacing in the body frame of frame t, with the floor normal as feature.
"""
import numpy as np
import torch
from torch import nn

from .canon import MAX_LOG_STRETCH, rotation_6d, symmetric
from .cconv import ContinuousConv, radius_neighbors
from .scaffold import attach_scaffold
from .worldparticle.cross_attn_feat import CrossAttentionWeightedPoswithFeature
from .worldparticle.decoder import SuperParticleDecoder
from .worldparticle.rope import ParticleRotaryEmbedding, freqs_to_cos_sin

TAIL_FEATS = 2 + 13                   # after the window: surface flag, log d, scaffold log-stretch / s (fine, coarse: 6 + 6), log s
PARTICLE_RADIUS = 0.012               # official configuration; positions are scaled so the point spacing is 2 x this


def n_feats(window_half):
    """[1, scaffold displacement (3), observed displacement (3) + flag (1) per window frame, tail]"""
    return 4 + (2 * window_half + 1) * 4 + TAIL_FEATS


def _sym6(S):
    return torch.stack([S[:, 0, 0], S[:, 1, 1], S[:, 2, 2], S[:, 0, 1], S[:, 0, 2], S[:, 1, 2]], 1)


class PointTransformer(nn.Module):
    def __init__(self, cconv_embedding_dim=384, kernel_size=4, radius_scale=1.5, max_neighbors=96,
                 slot_attn_iters=6, slot_attn_heads=16, k_partite=2, particle_position_rope_dim=48,
                 num_decoder_layers=8, decoder_attn_heads=12, decoder_attn_ffn_hidden_dim=512, decoder_attn_dropout=0.1,
                 output_hidden_dim=512, output_layers=5, output_scale=1.0, window_half=15):
        super().__init__()
        self.window_half = window_half
        C = cconv_embedding_dim
        dim = 3 * C
        self.k_partite, self.max_neighbors, self.output_scale = k_partite, max_neighbors, output_scale
        self.filter_extent = float(radius_scale * 6 * PARTICLE_RADIUS)
        # tokenizer
        self.conv0_obstacle = ContinuousConv(3, C, kernel_size)
        self.conv0_fluid = ContinuousConv(n_feats(window_half), C, kernel_size)
        self.dense0_fluid = nn.Linear(n_feats(window_half), C)
        # encoder, RoPE, decoder (official classes)
        self.super_particle_cross_attn_feat = CrossAttentionWeightedPoswithFeature(
            dim=dim, filter_extent=self.filter_extent, iters=slot_attn_iters, n_heads=slot_attn_heads, eps=1e-8)
        self.particle_rope = ParticleRotaryEmbedding(dim=particle_position_rope_dim)
        self.super_particle_rope = ParticleRotaryEmbedding(dim=particle_position_rope_dim)
        self.super_particle_decoder = SuperParticleDecoder(
            num_layers=num_decoder_layers, query_particle_feat_dim=dim, super_particle_feat_dim=dim,
            num_heads=decoder_attn_heads, ffn_hidden_dim=decoder_attn_ffn_hidden_dim, dropout=decoder_attn_dropout,
            bias=True, activation="swiglu", norm_type="rms_norm", qk_norm=True)
        layers, d_in = [], dim
        for _ in range(output_layers - 1):
            layers += [nn.Linear(d_in, output_hidden_dim), nn.ReLU(), nn.LayerNorm(output_hidden_dim)]
            d_in = output_hidden_dim
        layers.append(nn.Linear(d_in, 15))
        self.output_network = nn.Sequential(*layers)

    # ------------------------------------------------------------------ inputs
    def inputs(self, canon, t, surface):
        dev = surface.device
        if not hasattr(canon, "S_fill"):
            attach_scaffold(canon)
        T = canon.u_obs.shape[0]
        h = self.window_half
        frames = [min(max(t + o, 0), T - 1) for o in range(-h, h + 1)]
        vis = canon.vis[frames].to(dev).float()                             # (W, N)
        u = canon.u_obs[frames].to(dev) / canon.d * vis[..., None]           # (W, N, 3)
        win = torch.cat([u, vis[..., None]], -1).permute(1, 0, 2).reshape(u.shape[1], -1)
        n = win.shape[0]
        sym = torch.cat([_sym6(canon.S_fill[t].to(dev) / canon.s), _sym6(canon.S_coarse[t].to(dev) / canon.s)], 1)
        const = torch.tensor([float(np.log(canon.d)), float(np.log(canon.s))], device=dev).expand(n, 2)
        other = torch.cat([win, surface.float()[:, None], const[:, :1], sym, const[:, 1:]], 1)
        vel = canon.u_fill[t].to(dev) / canon.d                              # scaffold displacement at t (all points)
        feats = torch.cat([torch.ones(n, 1, device=dev), vel, other], 1)
        if not hasattr(canon, "unit"):
            # point spacing from the number density: (4/3) pi r_16^3 n = 16, spacing = n^(-1/3)
            p = canon.norm_pos(canon.rest.to(dev))
            r16 = torch.cdist(p, p).topk(17, largest=False).values[:, 16]
            h = float(r16.median()) * (4 * np.pi / (3 * 16)) ** (1 / 3)
            canon.unit = 2 * PARTICLE_RADIUS / h                             # normalized -> official units
            canon.spacing_world = h * canon.size
        rest = canon.rest.to(dev)
        pos = canon.norm_pos(rest) * canon.unit
        box = box_feats = None
        if getattr(canon, "floor_y", None) is not None:
            Rt, ct = canon.R[t].to(dev), canon.c[t].to(dev)
            xw = rest @ Rt.T + ct                                            # rigidly moved initial shape at t
            r = 0.5 * self.filter_extent / canon.unit * canon.size           # search radius in world units
            lo, hi = xw.min(0).values - r, xw.max(0).values + r
            h = canon.spacing_world
            gx = torch.arange(float(lo[0]), float(hi[0]) + h, h, device=pos.device)
            gz = torch.arange(float(lo[2]), float(hi[2]) + h, h, device=pos.device)
            gx, gz = torch.meshgrid(gx, gz, indexing="ij")
            fw = torch.stack([gx.flatten(), torch.full_like(gx.flatten(), canon.floor_y), gz.flatten()], 1)
            fw = fw[torch.cdist(fw, xw).min(1).values < r]
            if len(fw):
                box = canon.norm_pos((fw - ct) @ Rt) * canon.unit
                up = torch.tensor([0.0, 1.0, 0.0], device=pos.device) @ Rt     # R^T e_y, row form
                box_feats = up.expand(len(fw), 3)
        return pos, feats, box, box_feats

    # ------------------------------------------------------------------ network
    def features(self, pos, feats, boxes):
        """pos [N, 3] shared by the B frames, feats [B, N, C], boxes: B pairs (box, box_feats) or None."""
        r = 0.5 * self.filter_extent
        nbr = radius_neighbors(pos, pos, r, self.max_neighbors, exclude_self=True)
        fluid = self.conv0_fluid(feats, pos, pos, self.filter_extent, nbr)
        dense = self.dense0_fluid(feats)
        obstacle = []
        for box, box_feats in boxes:
            if box is not None:
                nb = radius_neighbors(box, pos, r, self.max_neighbors, exclude_self=False)
                obstacle.append(self.conv0_obstacle(box_feats, box, pos, self.filter_extent, nb))
            else:
                obstacle.append(self.conv0_obstacle.bias.expand(pos.shape[0], -1))
        return torch.cat([torch.stack(obstacle).to(dense.dtype), fluid.to(dense.dtype), dense], -1)

    def correction(self, pos, feats, boxes):
        x = self.features(pos, feats, boxes)                                 # [B, N, 1152]
        p = pos[None].expand(x.shape[0], -1, -1)
        sx, sp = self.super_particle_cross_attn_feat(inputs_feat_batch=x, input_pos_batch=p, k_partite=self.k_partite)
        hd = self.super_particle_decoder.head_dim
        rc, rs = freqs_to_cos_sin(self.particle_rope(p), head_dim=hd)
        sc, ss = freqs_to_cos_sin(self.super_particle_rope(sp), head_dim=hd)
        out = self.super_particle_decoder(super_particles_feat=sx, particles_feat=x, rope_cos=rc, rope_sin=rs,
                                          rope_ctx_cos=sc, rope_ctx_sin=ss)
        return self.output_network(out) * self.output_scale

    def forward(self, canon, t, surface):
        """World position and F of every point of `canon` (its rest set) at frame t (int: [N, 3], [N, 3, 3]) or at
        several frames of the same sequence in one batch (list: [B, N, 3], [B, N, 3, 3])."""
        ts = [t] if isinstance(t, int) else list(t)
        dev = surface.device
        ins = [self.inputs(canon, k, surface) for k in ts]
        o = self.correction(ins[0][0], torch.stack([i[1] for i in ins]), [(i[2], i[3]) for i in ins]).float()
        u_fill = canon.u_fill[ts].to(dev)
        S_fill, R_fill = canon.S_fill[ts].to(dev), canon.R_fill[ts].to(dev)
        rest = canon.rest.to(dev)
        u_body = (u_fill + o[..., :3] * canon.d) * canon.size                # residual on the scaffold displacement
        R = rotation_6d(o[..., 3:9] + torch.tensor([1., 0., 0., 0., 1., 0.], device=dev)) @ R_fill
        S = S_fill + canon.s * symmetric(o[..., 9:15].reshape(-1, 6)).reshape(*o.shape[:-1], 3, 3)
        nrm = torch.sqrt((S * S).sum((-1, -2), keepdim=True) + 1e-12)
        S = S * torch.clamp(MAX_LOG_STRETCH / nrm, max=1.0)
        F_body = R @ torch.matrix_exp(S)
        Rt, ct = canon.R[ts].to(dev), canon.c[ts].to(dev)                     # [B, 3, 3], [B, 3]
        x = torch.einsum("bij,bnj->bni", Rt, rest + u_body) + ct[:, None]
        F = Rt[:, None] @ F_body
        return (x[0], F[0]) if isinstance(t, int) else (x, F)

    @classmethod
    def load(cls, path, device="cuda"):
        ck = torch.load(path, map_location=device)
        net = cls(**ck["cfg"]).to(device)
        net.load_state_dict(ck["state"])
        return net.eval()
