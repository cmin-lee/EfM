import numpy as np
import torch

from ..utils import lame_to_E_nu


def kirchhoff_basis(F):
    """Neo-Hookean Kirchhoff stress tau = mu (F F^T - I) + lambda ln J I, split into its mu and lambda parts."""
    I = torch.eye(3, device=F.device, dtype=F.dtype)
    tau_mu = torch.einsum("ftij,ftkj->ftik", F, F) - I
    tau_lam = torch.log(torch.linalg.det(F).clamp_min(1e-6))[..., None, None] * I
    return tau_mu, tau_lam


def assemble(problem, disc, F, positions):
    """Rows of A [mu, lambda] and b of Eq. 4 (App. B.3), each [W, M, 3]."""
    fdt, idx, psi = problem.frame_dt, problem.interior, problem.psi
    tau_mu, tau_lam = kirchhoff_basis(F)
    f_mu = disc.nodal_forces(tau_mu, positions, problem)
    f_lam = disc.nodal_forces(tau_lam, positions, problem)
    A_mu = fdt * torch.einsum("wf,fmd->wmd", problem.phi, torch.einsum("fnd,nm->fmd", f_mu[:, idx], psi))
    A_lam = fdt * torch.einsum("wf,fmd->wmd", problem.phi, torch.einsum("fnd,nm->fmd", f_lam[:, idx], psi))
    m = problem.mass[idx]
    mx = m[None, :, None] * positions[:, idx]
    inertia = fdt * torch.einsum("wf,fnd->wnd", problem.phi_dd, mx)
    weight = problem.phi.sum(1)[:, None, None] * fdt * (m[:, None] * problem.gravity[None, :])[None]
    b = torch.einsum("nm,wnd->wmd", psi, inertia - weight)
    return A_mu, A_lam, b


def contact_columns(problem, positions, grid_dx, band=1.5, floor=None):
    """One unknown impulse per (node, frame) in the contact band, as columns [W*M, K] shared by the 3 axes.

    A node is in the band at frame f if its height is below (j_g + band) grid_dx, where j_g is the highest grid layer at
    or below the floor height (default: the lowest point of `positions`); the band is widened by one frame on each side.
    """
    idx = problem.interior
    floor = float(positions[:, :, 1].min()) if floor is None else float(floor)
    band_top = (int(np.floor((floor + 1e-6) / grid_dx)) + band) * grid_dx
    band = positions[:, idx, 1] < band_top
    band = band | torch.cat([band[1:], band[-1:]], 0) | torch.cat([band[:1], band[:-1]], 0)
    fk, nk = torch.nonzero(band, as_tuple=True)
    if len(fk) == 0:
        return None
    ph, psi = problem.phi, problem.psi
    return (problem.frame_dt * ph[:, fk][:, None, :] * psi[nk, :].T[None, :, :]).reshape(ph.shape[0] * psi.shape[1], len(fk))


def _range_basis(C, tau=1e-6):
    if not bool(torch.isfinite(C).all()):
        return None
    if C.shape[1] > C.shape[0]:
        # more contact columns than rows (points as material points): the same column space from the small Gram
        # matrix C C^T (same nonzero eigenvalues, orthonormal eigenvectors)
        Cc = C.cpu()
        ev, V = torch.linalg.eigh(Cc @ Cc.T)
        keep = ev > tau * ev.max()
        return V[:, keep].to(C.device) if int(keep.sum()) else None
    G = C.T @ C
    ev, V = torch.linalg.eigh(G.cpu())
    ev, V = ev.to(C.device), V.to(C.device)
    keep = ev > tau * ev.max()
    if int(keep.sum()) == 0:
        return None
    Q = (C @ V[:, keep]) / ev[keep].sqrt()[None, :]
    if not float((Q.T @ Q - torch.eye(Q.shape[1], device=Q.device, dtype=Q.dtype)).norm()) < 1e-6:
        U, S, _ = torch.linalg.svd(C.cpu(), full_matrices=False)
        Q = U[:, S > np.sqrt(tau) * S.max()].to(C.device)
    return Q


def _project_out(v, Q):
    if Q is None:
        return v
    out = v.clone()
    W, M = v.shape[:2]
    for d in range(3):
        x = v[:, :, d].reshape(W * M)
        out[:, :, d] = (x - Q @ (Q.T @ x)).reshape(W, M)
    return out


def range_fit(A, b, nu_range=(0.0, 0.45), E_range=(1e2, 1e9), n_grid=901):
    """Least squares subject to nu and E in the feasible range. E follows in closed form for each fixed nu."""
    nus = torch.linspace(nu_range[0], nu_range[1], n_grid, device=A.device, dtype=A.dtype)
    s_mu = 1.0 / (2 * (1 + nus))
    s_lam = nus / ((1 + nus) * (1 - 2 * nus))
    G = A[:, 0:1] * s_mu[None, :] + A[:, 1:2] * s_lam[None, :]
    E = ((G * b[:, None]).sum(0) / (G * G).sum(0).clamp_min(1e-300)).clamp(*E_range)
    res = ((G * E[None, :] - b[:, None]) ** 2).sum(0)
    i = int(res.argmin())
    return float(E[i] * s_mu[i]), float(E[i] * s_lam[i])


def constrained_fit(A, b, nu_range=(0.0, 0.45), E_range=(1e2, 1e9)):
    """Least squares in (mu, lambda) over the feasible set (nu in nu_range, E in E_range), in closed form.

    With two unknowns, the minimizer is the unconstrained least-squares solution if it is feasible, and otherwise lies on
    a boundary nu = nu_min or nu = nu_max, where E follows from one-dimensional least squares (clipped to E_range).
    """
    def from_nu(nu):
        s_mu, s_lam = 1.0 / (2 * (1 + nu)), nu / ((1 + nu) * (1 - 2 * nu))
        g = A[:, 0] * s_mu + A[:, 1] * s_lam
        E = float(((g * b).sum() / (g * g).sum().clamp_min(1e-300)).clamp(*E_range))
        return E * s_mu, E * s_lam
    sol = torch.linalg.lstsq(A, b[:, None]).solution.squeeze(1)
    E0, nu0 = lame_to_E_nu(float(sol[0]), float(sol[1]))
    if float(sol[0]) > 0 and E0 == E0 and E_range[0] <= E0 <= E_range[1] and nu_range[0] <= nu0 <= nu_range[1]:
        return float(sol[0]), float(sol[1])
    cands = [from_nu(nu) for nu in nu_range]
    res = [float(((A @ torch.tensor(c, device=A.device, dtype=A.dtype)) - b).pow(2).sum()) for c in cands]
    return cands[int(np.argmin(res))]


def solve_lame(problem, disc, F, positions, grid_dx, band=1.5, floor=None, fit="ols"):
    """(mu, lambda, relative residual) from the weak form with the ground contact eliminated (App. B.4-B.5).

    band, floor: the contact band (contact_columns). fit: "ols" least squares, with the feasible-range fit as fallback
    when the solution is not physical (the benchmarks); "feasible_grid" always the feasible-range fit on a grid of nu
    (the real captures); "feasible" the closed-form least squares over the feasible set (the Transformer backbone).
    """
    A_mu, A_lam, b = assemble(problem, disc, F, positions)
    C = contact_columns(problem, positions, grid_dx, band, floor)
    Q = _range_basis(C) if C is not None else None
    pA_mu, pA_lam, pb = _project_out(A_mu, Q), _project_out(A_lam, Q), _project_out(b, Q)
    A = torch.stack([pA_mu.reshape(-1), pA_lam.reshape(-1)], 1)
    bb = pb.reshape(-1)
    if fit == "feasible":
        mu, lam = constrained_fit(A, bb)
    elif fit == "feasible_grid":
        mu, lam = range_fit(A, bb)
    else:
        sol = torch.linalg.lstsq(A, bb[:, None]).solution.squeeze(1)
        mu, lam = float(sol[0]), float(sol[1])
        E, nu = lame_to_E_nu(mu, lam)
        if not (mu > 0 and E == E and E > 0 and -1.0 < nu < 0.5):
            mu, lam = range_fit(A, bb)
    sol = torch.tensor([mu, lam], device=A.device, dtype=A.dtype)
    return mu, lam, float((A @ sol - bb).norm() / b.norm())
