"""Smoke and harness tests for Phase R2 inverse-control & CFL {1, 4, 16} study.

Skipped automatically when ``warp-lang`` is not installed (default CI).
Runs on CUDA when Warp detects a GPU and falls back cleanly to Warp CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from stflip.diff import resolve_device  # noqa: E402
from stflip.diff.validation_r2 import (  # noqa: E402
    build_basin_splash_problem,
    rollout_and_grad,
    rollout_forward_loss,
    run_gradient_snr_study,
    run_horizon_scaling_study,
    run_inverse_control_optimization,
    run_topology_and_smoothness_study,
)


def _test_device() -> str:
    return resolve_device("auto")


def test_r2_rollout_and_grad_matches_finite_differences():
    """Adjoint gradient through unrolled solver + dt_resid resync matches central FD."""
    dev = _test_device()
    prob = build_basin_splash_problem(
        resolution=(12, 8, 12),
        particles_per_cell=4,
        horizon=0.12,
        pcg_tol=1e-6,
    )
    dt_sched = [0.03, 0.03, 0.03, 0.03]
    res = rollout_and_grad(
        prob,
        prob.theta_init,
        cfl_target=4.0,
        horizon=0.12,
        seed=0,
        device=dev,
        dt_schedule=dt_sched,
        dt_prev_init=0.03,
        pcg_tol=1e-6,
        pcg_max_iter=500,
        check_every=1,
    )
    assert res["all_finite"] is True
    g = res["grad_theta"]
    gn = res["grad_norm"]
    assert gn > 1e-6

    direction = g / gn
    eps = 2e-4
    lp = rollout_forward_loss(
        prob,
        prob.theta_init + eps * direction,
        cfl_target=4.0,
        horizon=0.12,
        seed=0,
        device=dev,
        dt_schedule=dt_sched,
        dt_prev_init=0.03,
        pcg_tol=1e-6,
        pcg_max_iter=500,
        check_every=1,
    )["loss"]
    lm = rollout_forward_loss(
        prob,
        prob.theta_init - eps * direction,
        cfl_target=4.0,
        horizon=0.12,
        seed=0,
        device=dev,
        dt_schedule=dt_sched,
        dt_prev_init=0.03,
        pcg_tol=1e-6,
        pcg_max_iter=500,
        check_every=1,
    )["loss"]
    fd_dir = (lp - lm) / (2.0 * eps)
    rel = abs(gn - fd_dir) / max(abs(gn), abs(fd_dir), 1e-12)
    assert rel < 2e-2


def test_r2_inverse_control_objective_decreases_monotonically():
    """Fast 3D basin-splash smoke check: Adam reduces control loss monotonically."""
    dev = _test_device()
    prob = build_basin_splash_problem(
        resolution=(12, 8, 12),
        particles_per_cell=4,
        horizon=0.16,
        pcg_tol=1e-4,
    )
    run = run_inverse_control_optimization(
        prob,
        cfl_target=4.0,
        horizon=0.16,
        seed=0,
        n_iters=5,
        lr=0.20,
        device=dev,
        eval_cfl1_transfer=True,
    )
    assert run["all_finite"] is True
    losses = [h["loss"] for h in run["history"]]
    assert len(losses) == 5
    for prev, nxt in zip(losses, losses[1:]):
        assert nxt < prev, f"Expected monotonic loss decrease, got {losses}"
    assert run["loss_final"] < 0.85 * run["loss_initial"]
    assert run["cfl1_transfer"] is not None
    assert np.isfinite(run["cfl1_transfer"]["cfl1_ref_loss"])


def test_r2_gradient_snr_and_cfl_comparison_harness():
    """Gradient SNR, horizon scaling, and topology-flip harness runs at CFL {1, 4, 16}."""
    dev = _test_device()
    prob = build_basin_splash_problem(
        resolution=(12, 8, 12),
        particles_per_cell=4,
        horizon=0.16,
        pcg_tol=1e-4,
    )
    snr = run_gradient_snr_study(
        prob,
        prob.theta_init,
        cfl_values=(1.0, 4.0, 16.0),
        horizon=0.16,
        seeds=(0, 1, 2),
        delta_horizon=0.01,
        fixed_n16_steps=1,
        device=dev,
    )
    for key in ("cfl_1", "cfl_4", "cfl_16"):
        entry = snr["per_cfl"][key]
        for block_name in ("fixed_schedule_seed_snr", "adaptive_schedule_seed_snr"):
            blk = entry[block_name]
            assert -1.0001 <= blk["cos_mean"] <= 1.0001
            assert blk["vector_snr"] >= 0.0
            assert blk["grad_norm_mean"] > 0.0
            assert blk["mean_wall_ms"] > 0.0
        h_blk = entry["neighboring_horizon_snr"]
        assert -1.0001 <= h_blk["cos_mean_across_seeds"] <= 1.0001

    h_scale = run_horizon_scaling_study(
        prob,
        prob.theta_init,
        cfl_values=(1.0, 4.0, 16.0),
        horizons_and_n16=((0.16, 1),),
        seeds=(0, 1),
        device=dev,
    )
    assert len(h_scale["horizons"]) == 1
    assert set(h_scale["horizons"][0]["per_cfl"].keys()) == {"cfl_1", "cfl_4", "cfl_16"}

    topo = run_topology_and_smoothness_study(
        prob,
        prob.theta_init,
        cfl_values=(1.0, 4.0, 16.0),
        horizon=0.16,
        fixed_n16_steps=1,
        perturb_norm=0.05,
        fd_eps_values=(1e-3,),
        device=dev,
    )
    for key in ("cfl_1", "cfl_4", "cfl_16"):
        t_entry = topo["per_cfl"][key]
        assert t_entry["perturb_active_flip_frac_mean"] >= 0.0
        assert t_entry["perturb_valid_flip_frac_mean"] >= 0.0
        assert t_entry["seed_active_diff_frac_mean"] >= 0.0
        assert len(t_entry["ad_vs_fd"]) == 1
        assert np.isfinite(t_entry["ad_vs_fd"][0]["rel_err"])
