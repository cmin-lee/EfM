import torch


class MPMDiscretization:
    """Space integral of the weak form on the MLS-MPM grid (App. B.3): mesh nodes act as material points.

    A per-element Kirchhoff stress is averaged to the nodes, transferred to a background grid with quadratic
    B-spline weights (P2G) and transferred back (G2P), which gives the internal force the simulator itself
    applies to each material point. Grid nodes at or below the ground layer are excluded, because the
    simulator overwrites their velocity with the boundary condition.
    """

    def __init__(self, spacing_factor=1.25):
        self.spacing_factor = spacing_factor

    def _element_to_node(self, basis, problem):
        tet, n = problem.tet, problem.mesh.n_nodes
        cnt = torch.zeros(n, device=basis.device, dtype=basis.dtype)
        for j in range(4):
            cnt.index_add_(0, tet[:, j], torch.ones(len(tet), device=basis.device, dtype=basis.dtype))
        out = torch.zeros(basis.shape[0], n, 3, 3, device=basis.device, dtype=basis.dtype)
        b = basis * problem.valid[None, :, None, None].to(basis.dtype)
        for j in range(4):
            out.index_add_(1, tet[:, j], b)
        return out / cnt.clamp_min(1)[None, :, None, None]

    def _grid(self, positions, problem):
        dt, dev = positions.dtype, positions.device
        mass = problem.mass.to(dt)
        vol = mass / problem.density
        dx = getattr(problem, "grid_dx", None) or float((vol.sum() / len(vol)) ** (1.0 / 3.0)) * self.spacing_factor
        allp = positions.reshape(-1, 3)
        lo = allp.min(0).values - 3 * dx
        hi = allp.max(0).values + 3 * dx
        dims = tuple(int(x) for x in torch.ceil((hi - lo) / dx).long().cpu().numpy() + 3)
        offs = torch.tensor([[i, j, k] for i in range(3) for j in range(3) for k in range(3)], device=dev, dtype=dt)
        floor_layer = int(round((float(allp[:, 1].min()) - float(lo[1])) / dx))
        return dict(dx=dx, vol=vol, mass=mass, lo=lo, dims=dims, n=dims[0] * dims[1] * dims[2],
                    offs=offs, floor_layer=floor_layer)

    def nodal_forces(self, tau, positions, problem):
        """tau [T, nT, 3, 3] per-element (or, without a mesh, per-point) Kirchhoff stress, positions [T, N, 3]
        -> nodal forces [T, N, 3]."""
        g = self._grid(positions, problem)
        tau_n = tau if problem.tet is None else self._element_to_node(tau, problem)
        dev, dt = positions.device, positions.dtype
        dx, dims, NG, offs = g["dx"], g["dims"], g["n"], g["offs"]
        inv_dx = 1.0 / dx
        T, N = positions.shape[:2]
        x = positions - g["lo"]
        base = torch.floor(x * inv_dx - 0.5)
        fx = x * inv_dx - base
        w = torch.stack([0.5 * (1.5 - fx) ** 2, 0.75 - (fx - 1) ** 2, 0.5 * (fx - 0.5) ** 2], 2)
        bi = torch.stack([base[..., 0].clamp(0, dims[0] - 3), base[..., 1].clamp(0, dims[1] - 3),
                          base[..., 2].clamp(0, dims[2] - 3)], 2).long()
        frame_off = (torch.arange(T, device=dev) * NG)[:, None]
        gm = torch.zeros(T * NG, device=dev, dtype=dt)
        gf = torch.zeros(T * NG, 3, device=dev, dtype=dt)
        coef = (-g["vol"] * 4 * inv_dx * inv_dx)[None, :]
        pm = g["mass"][None, :].expand(T, -1)

        def stencil(o):
            oi = offs[o]
            wg = w[:, :, int(oi[0]), 0] * w[:, :, int(oi[1]), 1] * w[:, :, int(oi[2]), 2]
            lin = (((bi[..., 0] + int(oi[0])) * dims[1] + (bi[..., 1] + int(oi[1]))) * dims[2]
                   + (bi[..., 2] + int(oi[2]))) + frame_off
            return oi, wg, lin

        for o in range(27):
            oi, wg, lin = stencil(o)
            dp = (oi - fx) * dx
            gm.index_add_(0, lin.reshape(-1), (wg * pm).reshape(-1))
            gf.index_add_(0, lin.reshape(-1), (wg[..., None] * (coef[..., None] * torch.einsum("fnij,fnj->fni", tau_n, dp))).reshape(-1, 3))
        inv = torch.zeros_like(gm)
        m = gm > 0
        inv[m] = 1.0 / gm[m]
        at_floor = ((torch.arange(NG, device=dev) // dims[2]) % dims[1]) <= g["floor_layer"]
        inv = inv * (~at_floor).to(dt).repeat(T)
        acc = torch.zeros(T, N, 3, device=dev, dtype=dt)
        for o in range(27):
            _, wg, lin = stencil(o)
            acc += wg[..., None] * gf[lin.reshape(-1)].reshape(T, N, 3) * inv[lin][..., None]
        return g["mass"][None, :, None] * acc
