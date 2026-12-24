"""Mesh-free scaffold: what the observations alone say about every point, which the network then corrects (the role the
harmonic fill plays for the F-GNN, here without a mesh).

  u_fill:   body-frame displacement of every point, harmonic interpolation of the observed displacements on the
            k-nearest-neighbor graph of the initial points (observed points fixed), per frame;
  F_fill:   deformation gradient of u_fill by a local affine (moving least squares) fit over the k nearest points,
            split into R_fill (rotation) and S_fill = log U (log-stretch);
  S_coarse: the same log-stretch from a wider fit (K_COARSE neighbors), less noisy, as a second input;
  s:        sequence strain unit, S_PER_D x d (d: RMS observed body-frame displacement relative to the object size).
            Network inputs are divided by s and the stretch correction is predicted in units of s, so that soft and
            stiff sequences look the same to the network. s is taken from the displacement scale rather than from the
            strain of F_fill, because strain differentiates the tracking noise.
"""
import numpy as np
import scipy.sparse as sp
import torch

from ..fgnn.fill import _batched_cg

K_GRAPH = 8
K_FIT = 16
K_COARSE = 64
S_PER_D = 3.18
_SERIES_RADIUS = 0.15


def log_stretch(F):
    """Symmetric log-strain log U = 1/2 log(F^T F), also when principal stretches coincide.

    log C = log(c) I + log(I + A) with c = tr C / 3; a matrix series is used when |A| is small and an
    eigendecomposition with a tiny jitter otherwise.
    """
    C = torch.einsum("...ji,...jk->...ik", F, F)
    I = torch.eye(3, device=F.device, dtype=F.dtype)
    c = (C[..., 0, 0] + C[..., 1, 1] + C[..., 2, 2])[..., None, None] / 3.0
    A = C / c - I
    small = (A.pow(2).sum((-1, -2)).sqrt() < _SERIES_RADIUS)[..., None, None]
    A2 = A @ A
    A3 = A2 @ A
    A4 = A3 @ A
    A5 = A4 @ A
    A6 = A5 @ A
    series = torch.log(c) * I + A - A2 / 2 + A3 / 3 - A4 / 4 + A5 / 5 - A6 / 6
    jitter = torch.tensor([1e-6, 2e-6, 3e-6], device=F.device, dtype=F.dtype)
    safe = torch.where(small, torch.diag(torch.tensor([1.0, 2.0, 3.0], device=F.device, dtype=F.dtype)).expand_as(C),
                       C + c * torch.diag(jitter))
    w, V = torch.linalg.eigh(safe)
    eig = torch.einsum("...ij,...j,...kj->...ik", V, w.clamp_min(1e-12).log(), V)
    return 0.5 * torch.where(small, series, eig)


def knn_laplacian(rest, k=K_GRAPH):
    """Graph Laplacian (uniform weights) of the symmetrized k-nearest-neighbor graph of the points rest [N, 3]."""
    X = torch.as_tensor(rest, dtype=torch.float32)
    idx = torch.cdist(X, X).topk(k + 1, largest=False).indices[:, 1:].cpu().numpy()
    n = len(X)
    A = sp.csr_matrix((np.ones(n * k), (np.repeat(np.arange(n), k), idx.ravel())), shape=(n, n))
    A = ((A + A.T) > 0).astype(np.float64)
    return (sp.diags(np.asarray(A.sum(1)).ravel()) - A).tocsr()


def affine_F(rest, x, k=K_FIT):
    """Moving-least-squares deformation gradient at every point: rest [N, 3], x [T, N, 3] -> [T, N, 3, 3]."""
    nb = torch.cdist(rest, rest).topk(k + 1, largest=False).indices[:, 1:]
    dX = rest[nb] - rest[:, None]                                        # [N, k, 3]
    h2 = (dX ** 2).sum(-1).mean(1, keepdim=True)
    w = torch.exp(-(dX ** 2).sum(-1) / h2)                                # [N, k]
    A = torch.einsum("nk,nki,nkj->nij", w, dX, dX)
    dx = x[:, nb] - x[:, :, None]                                        # [T, N, k, 3]
    B = torch.einsum("nk,tnki,nkj->tnij", w, dx, dX)
    return B @ torch.linalg.inv(A)[None]


def attach_scaffold(canon):
    """Adds u_fill [T, N, 3] (relative to the object size, like canon.u_obs), S_fill, R_fill, S_coarse [T, N, 3, 3] and
    the strain unit s to `canon` (efm.transformer.canon.Canon)."""
    dev = canon.rest.device
    rest = canon.rest.double()
    body = (rest[None] + canon.u_obs.double() * canon.size).cpu().numpy()
    filled = _batched_cg(knn_laplacian(canon.rest), rest.cpu().numpy(), body, canon.vis.cpu().numpy())
    x = torch.tensor(filled, device=dev, dtype=torch.float64)
    F = affine_F(rest, x)
    S = log_stretch(F)
    canon.S_coarse = log_stretch(affine_F(rest, x, K_COARSE)).float()
    R = F @ torch.linalg.matrix_exp(-S)
    canon.u_fill = ((x - rest[None]) / canon.size).float()
    canon.S_fill, canon.R_fill = S.float(), R.float()
    canon.s = S_PER_D * canon.d
    return canon
