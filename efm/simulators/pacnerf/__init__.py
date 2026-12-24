"""Forward simulation of a dropped elastic body with the MPM of PAC-NeRF (vendored, MIT), used to re-simulate an
estimated material: the benchmark sequences for the Chamfer distance, and the real captures for the silhouette IoU."""
import numpy as np


def cfl_dt(E, nu, dx, rho=1000.0, cap=1e-4, safety=0.3):
    """Time step from the elastic wave speed: safety x dx / c, at most `cap`."""
    mu = E / (2 * (1 + nu))
    lam = E * nu / ((1 + nu) * (1 - 2 * nu))
    c = float(np.sqrt((lam + 2 * mu) / rho))
    return float(min(cap, safety * dx / max(c, 1e-9)))


def simulate_drop(particles, E, nu, velocity, fps, n_frames, dx, dt, damping=0.0, floor=0.0, boundary="separate",
                  density=1000.0, device_memory_GB=3.0, angular_velocity=(0.0, 0.0, 0.0), offset=(0.0, 0.0, 0.0)):
    """Neo-Hookean body with Kelvin-Voigt damping (stress += damping sym(C) J) dropped onto the plane y = floor.

    particles [N, 3] initial positions (8 per cell of size dx assumed for the particle volume), velocity [3] initial
    velocity, angular_velocity [3] initial spin about the centre of mass, fps output frame rate, dt the substep (rounded
    so a frame is a whole number of substeps), offset [3] a translation into the simulation domain, undone on output.
    Returns the particle positions at every frame [n_frames, N, 3] (float32) and whether the run stayed stable.
    """
    import taichi as ti
    from .mpm_simulator import MPMSimulator

    off = np.asarray(offset, np.float64)
    P = np.asarray(particles, np.float64) + off
    N = len(P)
    mu, lam = E / (2 * (1 + nu)), E * nu / ((1 + nu) * (1 - 2 * nu))
    ti.init(arch=ti.cuda, fast_math=False, device_memory_GB=device_memory_GB, log_level=ti.ERROR)
    frame_dt = 1 / fps
    nsub = int(round(frame_dt / dt))
    dt = frame_dt / nsub
    npf = ti.field(ti.i32, shape=())
    npf[None] = N
    dxf = ti.field(ti.f32, shape=())
    idxf = ti.field(ti.f32, shape=())
    dxf[None] = dx
    idxf[None] = 1.0 / dx
    sim = MPMSimulator(dtype=ti.f32, dt=dt, frame_dt=frame_dt, particle_layout=ti.root.dense(ti.i, N), dx=dxf,
                       inv_dx=idxf, n_particles=npf, gravity=[0.0, -9.8, 0.0], material=MPMSimulator.elasticity,
                       cuda_chunk_size=4)
    sim.damping_coeff = float(damping)
    sim.p_vol[None] = (dx * 0.5) ** 3
    surface = {"sticky": MPMSimulator.surface_sticky, "slip": MPMSimulator.surface_slip,
               "separate": MPMSimulator.surface_separate}[boundary]
    sim.add_surface_collider([0.0, floor, 0.0], [0.0, 1.0, 0.0], surface)

    @ti.kernel
    def init_particles(x: ti.types.ndarray(), v: ti.types.ndarray(), mu_: ti.f32, lam_: ti.f32, pm: ti.f32):
        for p in range(npf[None]):
            sim.mu[p] = mu_
            sim.lam[p] = lam_
            sim.p_mass[p] = pm
            sim.F[p, 0] = ti.Matrix.identity(ti.f32, 3)
            sim.C[p, 0] = ti.Matrix.zero(ti.f32, 3, 3)
            for d in ti.static(range(3)):
                sim.x[p, 0][d] = x[p, d]
                sim.v[p, 0][d] = v[p, d]

    w = np.broadcast_to(np.asarray(angular_velocity, np.float64), (N, 3))
    V = (np.asarray(velocity, np.float64)[None] + np.cross(w, P - P.mean(0)[None])).astype(np.float32)
    init_particles(P.astype(np.float32), V, mu, lam, density * sim.p_vol[None])
    sim.cfl_satisfy[None] = 1
    buf = np.zeros((N, 3), dtype=np.float32)
    pos, ok = [], True
    for f in range(n_frames):
        if f > 0:
            sim.advance(f - 1)
            sim.cached_states.clear()
            if not sim.cfl_satisfy[None]:
                ok = False
                break
        sim.get_x(f, buf)
        pos.append((buf - off.astype(np.float32)).copy())
    return np.stack(pos), ok
