"""Surface tension (CSF) forces and coefficients (paper Sec 3.9)."""

import numpy as np
import pytest

from stflip import Params, STFLIPSolver, surface_tension


def _sphere_phase(n, r, cx=None):
    cx = cx if cx is not None else (n / 2.0)
    ax = np.arange(n) + 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    d = np.sqrt((x - cx) ** 2 + (y - cx) ** 2 + (z - cx) ** 2)
    return (d < r).astype(np.float32)


def test_smoothing_reduces_variance():
    rng = np.random.default_rng(0)
    noisy = rng.random((16, 16, 16)).astype(np.float32)
    smooth = surface_tension.smooth_phase(np, noisy, iters=3)
    assert smooth.var() < noisy.var()


def test_csf_force_points_inward_on_a_blob():
    """For a liquid sphere the CSF force must pull the interface inward
    (toward the centre), i.e. oppose the outward normal."""
    n = 32
    phi = _sphere_phase(n, r=9.0)
    F = surface_tension.cell_force(np, phi, dx=1.0, sigma=1.0, iters=2)
    c = n / 2.0
    ax = np.arange(n) + 0.5
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    rvec = np.stack([x - c, y - c, z - c], axis=-1)
    rnorm = np.linalg.norm(rvec, axis=-1, keepdims=True) + 1e-9
    outward = rvec / rnorm
    radial = (F * outward).sum(axis=-1)
    d = np.sqrt((rvec ** 2).sum(-1))
    shell = (d > 7) & (d < 11)  # the diffuse interface band
    assert radial[shell].mean() < 0, "surface tension should compress the blob"


def test_surface_tension_stays_finite():
    n = 16
    p = Params(resolution=(n, n, n), dx=1.0 / n, gravity=(0, 0, -9.81),
               frame_dt=1 / 24, cfl_target=4.0, seed=1, surface_tension=0.02,
               transfer="apic")
    s = STFLIPSolver(p, "cpu")
    m = np.zeros((n, n, n), bool)
    m[4:12, 4:12, 4:12] = True
    s.add_liquid_mask(m)
    for _ in range(3):
        s.step_frame()
    vel = s.be.to_numpy(s.vel)
    assert np.all(np.isfinite(vel))


def test_zero_sigma_is_a_noop():
    """sigma = 0 must be bitwise plain, even with the stabilizer enabled.

    The original form compared run(0.0) to run(0.0) -- a tautology that
    guarded nothing (roadmap CAP review).  The real guard: enabling
    st_implicit with zero surface tension must not perturb one bit.
    """
    def run(**st_kwargs):
        n = 16
        p = Params(resolution=(n, n, n), dx=1.0 / n, gravity=(0, 0, -9.81),
                   frame_dt=1 / 24, cfl_target=4.0, seed=2, **st_kwargs)
        s = STFLIPSolver(p, "cpu")
        m = np.zeros((n, n, n), bool)
        m[:n // 2, :, :n // 2] = True
        s.add_liquid_mask(m)
        for _ in range(3):
            s.step_frame()
        return s.be.to_numpy(s.pos)
    assert np.array_equal(
        run(), run(surface_tension=0.0, st_implicit=True))


def test_capillary_time_step_clamp():
    """With sigma > 0 the adaptive step must respect the Brackbill capillary
    limit dt <= sqrt(rho dx^3 / (4 pi sigma)) even when the velocity CFL
    would permit a far larger step (calm pool, large CFL target)."""
    import math
    n = 16
    sigma = 100.0
    p = Params(resolution=(n, n, n), dx=1.0 / n, gravity=(0, 0, -9.81),
               frame_dt=1 / 24, cfl_target=8.0, seed=0,
               surface_tension=sigma)
    s = STFLIPSolver(p, "cpu")
    m = np.zeros((n, n, n), bool)
    m[:, :, :n // 2] = True
    s.add_liquid_mask(m)
    stats = s.step_frame()
    dt_cap = math.sqrt(p.rho * p.dx ** 3 / (4.0 * math.pi * sigma))
    assert stats.steps > 1  # the clamp forced substepping of the calm frame
    assert max(stats.dt_values) <= dt_cap + 1e-9
    assert np.all(np.isfinite(s.be.to_numpy(s.vel)))


def test_unused_constant_b_removed():
    assert not hasattr(surface_tension, "_B")


def test_csf_zero_spurious_wall_currents_and_baffle_decoupling():
    """Wetted solid walls must extrapolate phi_c with neutral 90-degree
    contact angle and produce zero phantom wall repulsion or 1-cell bleed."""
    n = 16
    dx = 1.0 / n
    solid = np.zeros((n, n, n), dtype=bool)
    solid[:, :, :4] = True
    solid[:2, :, :] = True
    solid[-2:, :, :] = True
    solid[:, :2, :] = True
    solid[:, -2:, :] = True
    phi_c = np.zeros((n, n, n), dtype=np.float32)
    phi_c[2:-2, 2:-2, 4:10] = 1.0

    fu, fv, fw, st_mag = surface_tension.mac_face_force(
        np, phi_c, dx, sigma=30.0, iters=2, solid_c=solid)
    assert np.all(st_mag[solid] == 0.0)
    assert np.max(np.abs(fu)) == 0.0
    assert np.max(np.abs(fv)) == 0.0
    open_w = np.zeros((n, n, n + 1), dtype=bool)
    open_w[:, :, 1:-1] = ~(solid[:, :, 1:] | solid[:, :, :-1])
    assert np.all(fw[~open_w] == 0.0)

    # Full solver: resting pool in solid tank keeps negligible wall currents.
    p = Params(
        resolution=(n, n, n), dx=dx, gravity=(0.0, 0.0, 0.0),
        frame_dt=1.0 / 24.0, cfl_target=4.0, particles_per_cell=4,
        surface_tension=30.0, st_clamp_scale=4.0, st_implicit=True, seed=0)
    s = STFLIPSolver(p, "cpu")
    s.set_solid_sdf(np.where(solid, -dx, dx).astype(np.float32))
    s.add_liquid_mask(phi_c > 0.5)
    for _ in range(4):
        s.step_frame()
    speeds = np.linalg.norm(s.be.to_numpy(s.vel), axis=1)
    assert float(speeds.max()) < 0.04

    # 1-cell solid baffle separating liquid (x < 7) and air (x > 7) must not
    # bleed surface tension across the wall.
    baffle = np.zeros((n, n, n), dtype=bool)
    baffle[7, :, :] = True
    phi_baffle = np.zeros((n, n, n), dtype=np.float32)
    phi_baffle[:7, :, :] = 1.0
    fub, fvb, fwb, _ = surface_tension.mac_face_force(
        np, phi_baffle, dx, sigma=30.0, iters=2, solid_c=baffle)
    assert np.max(np.abs(fub)) == 0.0
    assert np.max(np.abs(fvb)) == 0.0
    assert np.max(np.abs(fwb)) == 0.0


def test_csf_balanced_laplace_jump_and_dx_scaled_threshold():
    """Balanced-force MAC CSF recovers Young-Laplace jump with low parasitic
    currents, and eps = 1e-3 / dx masks weak tail gradients."""
    from stflip import pressure
    from stflip.apertures import weighted_divergence

    n = 24
    dx = 1.0 / n
    sigma = 30.0
    radius = 0.3
    p = Params(
        resolution=(n, n, n), dx=dx, gravity=(0.0, 0.0, 0.0),
        frame_dt=1.0 / 24.0, cfl_target=4.0, particles_per_cell=4,
        surface_tension=sigma, st_clamp_scale=1.0, seed=1)
    s = STFLIPSolver(p, "cpu")
    ax = (np.arange(n) + 0.5) / n
    x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
    mask = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) <= radius
    s.add_liquid_mask(mask)
    s._collect_step_diagnostics = True
    for _ in range(2):
        s.step_frame()
    pr = s.be.to_numpy(s._last_pressure)
    r = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2)
    jump = float(pr[r < 0.5 * radius].mean())
    assert jump == pytest.approx(2.0 * sigma / radius, rel=0.25)
    vmax = float(np.linalg.norm(s.be.to_numpy(s.vel), axis=1).max())
    assert vmax < 0.12

    # Weak gradient <= 1e-3 / dx produces zero cell force (no 1/eps noise).
    phi_flat = np.full((8, 8, 8), 0.5, dtype=np.float32)
    phi_flat += np.arange(8, dtype=np.float32)[:, None, None] * 1e-4
    F_weak = surface_tension.cell_force(
        np, phi_flat, dx=1.0 / 8.0, sigma=1.0, iters=0)
    assert np.all(F_weak == 0.0)

    # Pure gradient on flat field produces balanced divergence-free zero velocity.
    alpha_u = np.ones((9, 8, 8), dtype=np.float32)
    alpha_v = np.ones((8, 9, 8), dtype=np.float32)
    alpha_w = np.ones((8, 8, 9), dtype=np.float32)
    assert weighted_divergence(
        np.zeros_like(alpha_u), np.zeros_like(alpha_v), np.zeros_like(alpha_w),
        alpha_u, alpha_v, alpha_w, 0.125).max() == 0.0
    assert pressure.diagonal(np, alpha_u, alpha_v, alpha_w, np.ones((8, 8, 8), bool)).min() > 0.0


def test_csf_brackbill_density_scaling_prevents_fringe_spikes():
    """Gas/fringe faces must use Brackbill density scaling rather than eps_rho,
    preventing 417x-1000x acceleration spikes on two-phase and single-phase runs."""
    n = 16
    dx = 1.0 / n
    sigma = 30.0
    for two_phase in (False, True):
        p = Params(
            resolution=(n, n, n), dx=dx, gravity=(0.0, 0.0, 0.0),
            frame_dt=1.0 / 24.0, cfl_target=4.0, particles_per_cell=4,
            surface_tension=sigma, st_clamp_scale=1.0,
            two_phase=two_phase, rho_gas=1.2, seed=4)
        s = STFLIPSolver(p, "cpu")
        ax = (np.arange(n) + 0.5) / n
        x, y, z = np.meshgrid(ax, ax, ax, indexing="ij")
        mask = np.sqrt((x - 0.5) ** 2 + (y - 0.5) ** 2 + (z - 0.5) ** 2) <= 0.25
        s.add_liquid_mask(mask)
        if two_phase:
            s.fill_gas()
        s.step_frame()
        vel = s.be.to_numpy(s.vel)
        assert np.all(np.isfinite(vel))
        assert float(np.linalg.norm(vel, axis=1).max()) < 1.5
