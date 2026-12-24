import torch

from .features import element_features, incidence_features, node_features, strain_scale
from .fill import harmonic_fill
from .model import FGNN, decode_F


@torch.no_grad()
def predict_interior_F(net, mesh, H, visible):
    """Deformation gradient of every element at every frame [T, nT, 3, 3], as the residual G F_fill.

    H [T, N, 3] float32 filled positions, visible [T, N] bool observation mask.
    """
    s = strain_scale(mesh, H)
    F_fill = mesh.deformation_gradient(H)
    out = []
    for t in range(H.shape[0]):
        o = net(node_features(mesh, H, t, visible, s), element_features(mesh, H, t, s),
                incidence_features(mesh, H, t), mesh.tet_t)
        out.append(torch.einsum("tij,tjk->tik", decode_F(o, s), F_fill[t]))
    return torch.stack(out), F_fill
