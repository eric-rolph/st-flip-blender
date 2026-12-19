"""Implicit viscosity (Stam-style diffusion)."""

import numpy as np
import pytest

from stflip import Params, STFLIPSolver
from stflip import viscosity as V


def test_diffuse_conserves_mean_and_smooths():
    rng = np.random.default_rng(0)
    u = rng.standard_normal((18, 14, 14)).astype(np.float32)
    fixed = np.zeros_like(u, dtype=bool)
    out = V.diffuse_component(np, u, coef=8.0, fixed=fixed, fixed_value=0.0)
    assert out.var() < u.var()                       # smooths
    assert abs(out.mean() - u.mean()) < 1e-4         # Neumann conserves mean
    assert np.all(np.isfinite(out))


def test_diffuse_unconditionally_stable_at_huge_coef():
    """The whole reason for an implicit solve: enormous coef stays bounded
    (an explicit step would diverge for coef > ~1/6)."""
    rng = np.random.default_rng(1)
    u = rng.standard_normal((16, 16, 16)).astype(np.float32)
    fixed = np.zeros_like(u, dtype=bool)
    out = V.diffuse_component(np, u, coef=1000.0, fixed=fixed, fixed_value=0.0)
    assert np.all(np.isfinite(out))
    assert out.var() < u.var() * 0.01                # nearly fully relaxed


def test_diffuse_zero_coef_is_identity():
    u = np.arange(24, dtype=np.float32).reshape(6, 2, 2)
    fixed = np.zeros_like(u, dtype=bool)
    out = V.diffuse_component(np, u, coef=0.0, fixed=fixed, fixed_value=0.0)
    assert np.array_equal(out, u)


def test_diffuse_dirichlet_solid_faces_held():
    """Fixed (solid) faces are held at the solid velocity; the field relaxes
    toward that no-slip boundary value."""
    u = np.ones((10, 6, 6), dtype=np.float32)
    fixed = np.zeros_like(u, dtype=bool)
    fixed[0] = True
    fixed[-1] = True
    out = V.diffuse_component(np, u, coef=50.0, fixed=fixed, fixed_value=0.0)
    assert np.allclose(out[0], 0.0) and np.allclose(out[-1], 0.0)
    # interior relaxes toward the 0 walls (below the initial 1.0)
    assert out[5].mean() < 1.0


def _blob(visc, n=20, frames=5, seed=2, cfl=8.0):
    p = Params(resolution=(n, n, n), dx=1.0 / n, gravity=(0, 0, -9.81),
               frame_dt=1 / 24, cfl_target=cfl, seed=seed, viscosity=visc)
    s = STFLIPSolver(p, "cpu")
    m = np.zeros((n, n, n), bool)
    m[6:14, 6:14, 8:16] = True
    s.add_liquid_mask(m)
    for _ in range(frames):
        s.step_frame()
    return s


def test_zero_viscosity_is_a_noop():
    a = _blob(0.0)
    b = _blob(0.0)
    assert np.array_equal(a.be.to_numpy(a.pos), b.be.to_numpy(b.pos))


def test_viscosity_dissipates_shear_and_preserves_galilean_invariance():
    """Uniform free-falling fluid (zero shear) must not lose momentum to air,
    while a shearing dam-break flow dissipates kinetic energy cleanly."""
    # Free-falling cube in mid-air (3 frames, before touching floor): Galilean
    # invariant -- zero shear means zero viscous drag against air faces.
    free_inv = _blob(0.0, frames=3)
    free_visc = _blob(0.06, frames=3)
    assert np.allclose(
        free_visc.be.to_numpy(free_visc.vel),
        free_inv.be.to_numpy(free_inv.vel),
        atol=1e-6,
    )

    # Collapsing dam break against the container floor has real shear.
    def dam(visc):
        n = 20
        p = Params(resolution=(n, n, n), dx=1.0 / n, gravity=(0, 0, -9.81),
                   frame_dt=1 / 24, cfl_target=8.0, seed=2, viscosity=visc)
        s = STFLIPSolver(p, "cpu")
        m = np.zeros((n, n, n), bool)
        m[: n // 3, :, : n // 2] = True
        s.add_liquid_mask(m)
        for _ in range(5):
            s.step_frame()
        return s

    inv = dam(0.0)
    visc = dam(0.06)
    vi = inv.be.to_numpy(inv.vel)
    vv = visc.be.to_numpy(visc.vel)
    ke_i = float((vi * vi).sum())
    ke_v = float((vv * vv).sum())
    assert np.all(np.isfinite(vv))                   # stable at CFL 8
    assert ke_v < ke_i                               # viscous dissipation
    assert visc.pos.shape[0] == inv.pos.shape[0]


def test_diffuse_component_galilean_invariance_with_valid_mask():
    """Gating edges to valid & open faces imposes free-surface zero-traction
    Neumann BCs (no air drag), while fixed solid faces keep no-slip BCs."""
    u = np.zeros((10, 10, 10), dtype=np.float32)
    valid = np.zeros_like(u, dtype=bool)
    valid[3:7, 3:7, 3:7] = True
    u[valid] = 3.5  # uniform droplet in zero-initialized air
    fixed = np.zeros_like(u, dtype=bool)

    out = V.diffuse_component(
        np, u, coef=10.0, fixed=fixed, fixed_value=0.0, valid=valid)
    np.testing.assert_allclose(out[valid], 3.5, atol=1e-6)
    assert np.all(out[~valid] == 0.0)

    # Adding a no-slip solid wall next to valid fluid imparts wall drag.
    fixed[2, 3:7, 3:7] = True
    out_wall = V.diffuse_component(
        np, u, coef=10.0, fixed=fixed, fixed_value=0.0, valid=valid)
    assert out_wall[3, 4, 4] < 3.5
    assert out_wall[2, 4, 4] == 0.0


@pytest.mark.parametrize("bad_value", [np.nan, np.inf])
def test_diffuse_nonfinite_input_exits_before_cg_iterations(
        monkeypatch, bad_value):
    u = np.ones((6, 6, 6), dtype=np.float32)
    u[2, 2, 2] = bad_value
    fixed = np.zeros_like(u, dtype=bool)
    laplacian_calls = 0
    real_laplacian = V._laplacian

    def counting_laplacian(xp, p):
        nonlocal laplacian_calls
        laplacian_calls += 1
        return real_laplacian(xp, p)

    monkeypatch.setattr(V, "_laplacian", counting_laplacian)

    with pytest.raises(V.ViscositySolveError, match="non-finite"):
        V.diffuse_component(
            np, u, coef=1.0, fixed=fixed, fixed_value=0.0, max_iter=200)

    # Initial b_norm check aborts before invoking _laplacian or CG iterations.
    assert laplacian_calls == 0


def test_diffuse_mid_iteration_nonfinite_breaks_at_check_every(monkeypatch):
    u = np.ones((6, 6, 6), dtype=np.float32)
    fixed = np.zeros_like(u, dtype=bool)
    laplacian_calls = 0
    real_laplacian = V._laplacian

    def corrupting_laplacian(xp, p):
        nonlocal laplacian_calls
        laplacian_calls += 1
        out = real_laplacian(xp, p)
        if laplacian_calls == 3:
            out = out.copy()
            out[2, 2, 2] = np.nan
        return out

    monkeypatch.setattr(V, "_laplacian", corrupting_laplacian)

    with pytest.raises(V.ViscositySolveError, match="non-finite") as exc:
        V.diffuse_component(
            np, u, coef=1.0, fixed=fixed, fixed_value=0.0,
            max_iter=200, check_every=8)

    assert exc.value.iterations == 8
    # 1 initial residual call + 8 CG iterations before check_every=8 abort.
    assert laplacian_calls == 9


def test_diffuse_rejects_invalid_check_every():
    u = np.ones((4, 4, 4), dtype=np.float32)
    fixed = np.zeros_like(u, dtype=bool)
    for bad in (0, -2, True):
        with pytest.raises(ValueError, match="check_every"):
            V.diffuse_component(
                np, u, coef=1.0, fixed=fixed, fixed_value=0.0,
                check_every=bad)
