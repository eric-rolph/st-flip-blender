"""Tests for the Phase R1 differentiable 3D ST-FLIP Warp core.

Skipped automatically when ``warp-lang`` is not installed (default CI).
Runs on CUDA when Warp detects a GPU and falls back cleanly to Warp CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from stflip.diff import (  # noqa: E402
    ParticleState,
    WarpConfig,
    compute_sobol_owen_xi,
    p2g,
    resolve_device,
    update_temporal_jitter,
)
from stflip.diff.validation_r1 import (  # noqa: E402
    run_gate_a_parity,
    run_gate_b_gradcheck,
)
from stflip.sampling import temporal_xi  # noqa: E402


def _test_device() -> str:
    return resolve_device("auto")


def test_sobol_owen_xi_matches_stflip_bit_exact():
    dev = _test_device()
    pids = np.arange(512, dtype=np.int64)
    for substep in (0, 1, 7, 31):
        ref = temporal_xi(np, pids, substep, seed=42)
        got = compute_sobol_owen_xi(
            wp.array(pids, dtype=wp.int64, device=dev), substep, 42, dev
        ).numpy()
        np.testing.assert_array_equal(got, ref)


def test_zero_velocity_guards_produce_finite_gradients():
    """R0 finding #4: exact-zero velocity must never produce NaN adjoints."""
    dev = _test_device()
    cfg = WarpConfig(
        resolution=(6, 6, 6), dx=1.0 / 6.0,
        st_enabled=True, jitter_strength=1.0,
        adaptive_gamma=True, exact_temporal_norm=True,
    )
    pos = np.array([[0.4, 0.4, 0.4], [0.5, 0.5, 0.5]], dtype=np.float32)
    vel = np.array([[0.0, 0.0, 0.0], [0.5, -0.2, 0.3]], dtype=np.float32)
    dt_r = np.array([0.001, -0.002], dtype=np.float32)
    pid = np.array([0, 1], dtype=np.int64)

    st = ParticleState.from_numpy(
        pos, vel, dt_r, pid, device=dev, requires_grad=True
    )
    xi = compute_sobol_owen_xi(st.particle_id, 0, 0, dev)
    tape = wp.Tape()
    with tape:
        res = p2g(st, cfg, 0.02, dev, requires_grad=True)
        da, dr = update_temporal_jitter(
            st.vel, st.dt_resid, xi, cfg, 0.02, dev, requires_grad=True
        )
    res.u.grad = wp.ones(res.u.shape, dtype=wp.float32, device=dev)
    res.u_phi.grad = wp.ones(res.u_phi.shape, dtype=wp.float32, device=dev)
    da.grad = wp.ones(da.shape, dtype=wp.float32, device=dev)
    dr.grad = wp.ones(dr.shape, dtype=wp.float32, device=dev)
    tape.backward()

    assert np.all(np.isfinite(st.pos.grad.numpy()))
    assert np.all(np.isfinite(st.vel.grad.numpy()))
    assert np.all(np.isfinite(st.dt_resid.grad.numpy()))


def test_r1_forward_parity_dam_break():
    """Forward statistics parity with stflip on a small 3D dam break (<< 2%)."""
    dev = _test_device()
    res = run_gate_a_parity(
        n=16, n_frames=6, cfl_target=8.0, ppc=8, pcg_tol=1e-4,
        seed=0, device=dev, ref_backend="cpu",
    )
    assert res["passed"] is True
    assert res["max_e_tot_rel_err_pct"] < 1.0
    assert res["max_ke_rel_self_err_pct"] < 1.0
    assert res["max_pe_rel_self_err_pct"] < 1.0
    assert res["max_front_x_p99_err_dx"] < 0.1


def test_r1_finite_difference_gradcheck_per_op_and_4step_unroll():
    """Gate (b): central FD gradcheck per op and through a 4-step unroll."""
    dev = _test_device()
    res = run_gate_b_gradcheck(device=dev, tol_per_op=1e-2, tol_unroll=1e-2)
    assert res["all_finite"] is True
    assert res["zero_vel_guards_finite"] is True
    assert res["passed"] is True
    assert res["per_op_max_rel_err"] <= 1e-2
    assert res["unroll_4step_dir_max_rel_err"] <= 1e-2
    assert res["unroll_4step_coord_l2_max_rel_err"] <= 1e-2
    flips = res["unroll_4step"]["topology_flips"]
    assert all(v == 0 for v in flips.values())
