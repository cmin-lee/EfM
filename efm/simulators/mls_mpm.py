"""MLS-MPM free drop of a Neo-Hookean body, the generator of the Spring-Gaus-Diverse ground truth
(preprocess/prepare_sgdiverse.py --simulate). PyTorch, quadratic B-splines, APIC transfer, no damping."""
import numpy as np
import torch

GRAVITY = 9.8


def sample_particles(rest, tet, dx, ppc, seed):
    """Particles uniformly inside a tetrahedral mesh, ppc per grid cell of size dx."""
    Xt = rest[tet]
    vol = np.abs(np.linalg.det(np.stack([Xt[:, 1] - Xt[:, 0], Xt[:, 2] - Xt[:, 0], Xt[:, 3] - Xt[:, 0]], 2))) / 6
    n = int(round(vol.sum() / dx ** 3 * ppc))
    rng = np.random.RandomState(seed)
    ti = rng.choice(len(tet), n, p=vol / vol.sum())
    r = np.sort(rng.random((n, 3)), 1)
    b = np.stack([r[:, 0], r[:, 1] - r[:, 0], r[:, 2] - r[:, 1], 1 - r[:, 2]], 1)
    return np.einsum("ni,nij->nj", b, Xt[ti]), vol.sum()


_OFFSETS = [(i, j, k) for i in range(3) for j in range(3) for k in range(3)]


def simulate(particles, volume, E, nu, velocity, angular_velocity, drop_height, record, frame_dt, duration,
             dx, density=1000.0, boundary="sticky", cfl=0.3, max_dt=2e-4, device="cuda"):
    """MLS-MPM free drop of a Neo-Hookean body onto the ground y = 0 (the PAC-NeRF / Spring-Gaus generator).

    Kirchhoff stress tau = mu (F F^T - I) + lambda ln J I, quadratic B-splines, APIC transfer, no damping.
    boundary: sticky (ground grid velocity set to zero) or separate (only its downward component removed).
    Returns the positions of the particles `record` at every frame and the time step, or (None, dt) when the
    simulation diverges or leaves the grid.
    """
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    dt = min(max_dt, cfl * dx / np.sqrt((lam + 2 * mu) / density))
    N = len(particles)
    p_vol = volume / N
    p_mass = density * p_vol
    P = particles.copy()
    P[:, 1] -= P[:, 1].min() - drop_height
    com = P.mean(0)
    vel0 = velocity[None] + np.cross(angular_velocity[None], P - com[None])

    lo = np.array([P[:, 0].min() - 0.6, -3 * dx, P[:, 2].min() - 0.6])
    hi = np.array([P[:, 0].max() + 0.6, P[:, 1].max() + 0.5, P[:, 2].max() + 0.6])
    G = tuple(int(n) for n in (np.ceil((hi - lo) / dx).astype(int) + 3))
    NG = G[0] * G[1] * G[2]
    floor_i = int(round((0 - lo[1]) / dx))
    inv_dx = 1 / dx
    f32 = torch.float32
    x = torch.tensor(P - lo, device=device, dtype=f32)
    v = torch.tensor(vel0, device=device, dtype=f32)
    F = torch.eye(3, device=device).repeat(N, 1, 1)
    C = torch.zeros(N, 3, 3, device=device)
    g = torch.tensor([0., -GRAVITY, 0.], device=device)
    I3 = torch.eye(3, device=device)
    grid_y = (torch.arange(NG, device=device) // G[2]) % G[1]
    rec = torch.tensor(record, device=device)
    offs = torch.tensor(_OFFSETS, device=device, dtype=f32)

    def step():
        nonlocal x, v, F, C
        base = torch.floor(x * inv_dx - 0.5)
        fx = x * inv_dx - base
        w = torch.stack([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2], 1)
        bi = torch.stack([base[:, 0].clamp(0, G[0] - 3), base[:, 1].clamp(0, G[1] - 3), base[:, 2].clamp(0, G[2] - 3)], 1).long()
        J = torch.det(F)
        tau = mu * (F @ F.transpose(1, 2) - I3) + (lam * torch.log(J.clamp_min(1e-4)))[:, None, None] * I3
        affine = (-dt * p_vol * 4 * inv_dx * inv_dx) * tau + p_mass * C
        gv = torch.zeros(NG, 3, device=device)
        gm = torch.zeros(NG, device=device)
        stencil = []
        for o, (i, j, k) in enumerate(_OFFSETS):
            wgt = w[:, i, 0] * w[:, j, 1] * w[:, k, 2]
            dpos = (offs[o] - fx) * dx
            lin = ((bi[:, 0] + i) * G[1] + (bi[:, 1] + j)) * G[2] + (bi[:, 2] + k)
            stencil.append((wgt, dpos, lin))
            gv.index_add_(0, lin, wgt[:, None] * (p_mass * v + torch.einsum("nij,nj->ni", affine, dpos)))
            gm.index_add_(0, lin, wgt * p_mass)
        m = gm > 0
        gv[m] = gv[m] / gm[m][:, None] + dt * g
        ground = m & (grid_y <= floor_i)
        if boundary == "sticky":
            gv[ground] = 0.0
        else:
            gv[ground, 1] = torch.clamp(gv[ground, 1], min=0)
        nv = torch.zeros_like(v)
        nC = torch.zeros_like(C)
        for wgt, dpos, lin in stencil:
            gvn = gv[lin]
            nv += wgt[:, None] * gvn
            nC += (4 * inv_dx * inv_dx) * wgt[:, None, None] * torch.einsum("ni,nj->nij", gvn, dpos)
        v, C = nv, nC
        x = x + dt * v
        F = (I3 + dt * C) @ F

    def escaped():
        return (not torch.isfinite(x).all()) or (x.min() < 2 * dx) or bool((x > hi_t).any())

    n_steps = int(round(duration / dt))
    every = max(1, int(round(frame_dt / dt)))
    traj = [x[rec].cpu().numpy() + lo]
    hi_t = torch.tensor([(G[0] - 3) * dx, (G[1] - 3) * dx, (G[2] - 3) * dx], device=device)
    for n in range(1, n_steps + 1):
        step()
        if n % every == 0:
            traj.append(x[rec].cpu().numpy() + lo)
            if escaped():
                return None, dt
        elif n % 10 == 0 and escaped():
            return None, dt
    return np.stack(traj).astype(np.float32), dt
