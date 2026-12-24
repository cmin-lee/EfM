import numpy as np
import torch
import torch.nn as nn

WINDOW_HALF = 2                          # displacements at frames t-2..t+2
NODE_DIM = 3 + 2 + 3 * (2 * WINDOW_HALF + 1)
ELEM_DIM = 1 + 9
INCIDENCE_DIM = 3 + 3
MAX_LOG_STRETCH = 1.5
STRETCH_CAP = 20.0


def mlp(i, o, h=128, norm=True):
    layers = [nn.Linear(i, h), nn.SiLU(), nn.Linear(h, h), nn.SiLU(), nn.Linear(h, o)]
    return nn.Sequential(*layers, nn.LayerNorm(o)) if norm else nn.Sequential(*layers)


class _Gain(nn.Module):
    def __init__(self, g):
        super().__init__()
        self.g = float(g)

    def forward(self, x):
        return x * self.g


class FGNN(nn.Module):
    """Node-element hypergraph network (FEIH-GNN, Gao et al. 2024) that predicts one F per tetrahedron."""

    def __init__(self, hidden=128, rounds=10):
        super().__init__()
        self.hidden, self.rounds = hidden, rounds
        self.ne = mlp(NODE_DIM, hidden, hidden)
        self.ee_h = mlp(ELEM_DIM, hidden, hidden)
        self.ie_h = mlp(INCIDENCE_DIM, hidden, hidden)
        self.eu = nn.ModuleList([mlp(3 * hidden, hidden, hidden) for _ in range(rounds)])
        self.iu = nn.ModuleList([mlp(3 * hidden, hidden, hidden) for _ in range(rounds)])
        self.nu = nn.ModuleList([mlp(2 * hidden, hidden, hidden) for _ in range(rounds)])
        self.dec = nn.Sequential(nn.Linear(hidden, hidden), nn.SiLU(), nn.Linear(hidden, hidden), nn.SiLU(),
                                 nn.Linear(hidden, 12), _Gain(1.0))
        nn.init.zeros_(self.dec[-2].weight)
        nn.init.zeros_(self.dec[-2].bias)

    def forward(self, node_feat, elem_feat, incidence_feat, tet):
        n = self.ne(node_feat)
        e = self.ee_h(elem_feat)
        ie = self.ie_h(incidence_feat)
        flat = tet.reshape(-1)
        ones = torch.ones(flat.numel(), 1, device=n.device, dtype=n.dtype)
        for k in range(self.rounds):
            na = n[tet]
            e = e + self.eu[k](torch.cat([na, e[:, None, :].expand(-1, 4, -1), ie], -1)).sum(1)
            ie = ie + self.iu[k](torch.cat([na, e[:, None, :].expand(-1, 4, -1), ie], -1))
            agg = torch.zeros_like(n)
            cnt = torch.zeros(n.shape[0], 1, device=n.device, dtype=n.dtype)
            agg.index_add_(0, flat, ie.reshape(-1, self.hidden))
            cnt.index_add_(0, flat, ones)
            n = n + self.nu[k](torch.cat([n, agg / (cnt + 1e-9)], -1))
        return self.dec(e)

    @classmethod
    def load(cls, path, device="cuda"):
        net = cls().to(device)
        state = torch.load(path, map_location=device)
        net.load_state_dict({k: v for k, v in state.items() if not k.startswith("ndec.")})
        return net.eval()


_R6_BIAS = None


def _rotation_6d(x):
    a, b = x[..., :3], x[..., 3:]
    b1 = a / (a.norm(dim=-1, keepdim=True) + 1e-8)
    b2 = b - (b1 * b).sum(-1, keepdim=True) * b1
    b2 = b2 / (b2.norm(dim=-1, keepdim=True) + 1e-8)
    return torch.stack([b1, b2, torch.cross(b1, b2, -1)], -1)


def _sym(x):
    S = torch.zeros(x.shape[0], 3, 3, device=x.device, dtype=x.dtype)
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = x[:, 0], x[:, 1], x[:, 2]
    S[:, 0, 1] = S[:, 1, 0] = x[:, 3]
    S[:, 0, 2] = S[:, 2, 0] = x[:, 4]
    S[:, 1, 2] = S[:, 2, 1] = x[:, 5]
    return S


def decode_F(out, strain_scale):
    """Decoder output [nT, 12] -> R exp(s S): 6D rotation and a symmetric log-stretch in units of the strain scale s."""
    global _R6_BIAS
    if _R6_BIAS is None or _R6_BIAS.device != out.device:
        _R6_BIAS = torch.tensor([1., 0., 0., 0., 1., 0.], device=out.device)
    R = _rotation_6d(out[:, :6] + _R6_BIAS)
    v = out[:, 6:12]
    vn = torch.sqrt((v * v).sum(1, keepdim=True) + 1e-12)
    cap = min(STRETCH_CAP * strain_scale, MAX_LOG_STRETCH)
    S = strain_scale * v * torch.clamp(cap / (strain_scale * vn), max=1.0)
    return R @ torch.matrix_exp(_sym(S))
