"""Unit and smoke tests for Phase R3 CFL-4 hybrid coarse ST-FLIP neural corrector.

Skipped automatically when ``warp-lang`` is not installed (default CI).
Runs on CUDA when Warp detects a GPU and falls back cleanly to Warp CPU.
"""

from __future__ import annotations

import numpy as np
import pytest

wp = pytest.importorskip("warp")

from stflip.diff import (  # noqa: E402
    WarpConfig,
    resolve_device,
)
from stflip.diff.r3_corrector import (  # noqa: E402
    PostProjectionCorrector3D,
    build_r3_scene_suite,
    compute_frame_statistics,
    compute_norm_scales,
    rollout_scene_forward,
    statistics_loss_and_grads,
    train_r3_corrector,
    unroll_window_and_grad,
)


def _test_device() -> str:
    return resolve_device("auto")


def test_r3_zero_init_identity_and_wall_bc():
    """Zero-initialized final layer is exact identity and preserves closed-wall BCs."""
    dev = _test_device()
    cfg = WarpConfig(resolution=(12, 8, 12), dx=1.0 / 12.0, cfl_target=4.0)
    nx, ny, nz = cfg.resolution
    rng = np.random.default_rng(0)

    u_p = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    v_p = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    w_p = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    u_p[0, :, :] = u_p[-1, :, :] = 0.0
    v_p[:, 0, :] = v_p[:, -1, :] = 0.0
    w_p[:, :, 0] = w_p[:, :, -1] = 0.0

    u_o = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    v_o = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    w_o = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    c_phi = rng.uniform(0.0, 1.0, size=(nx, ny, nz)).astype(np.float32)
    p_sol = rng.standard_normal((nx, ny, nz)).astype(np.float32) * 100.0
    u_val = np.ones((nx + 1, ny, nz), dtype=np.int32)
    v_val = np.ones((nx, ny + 1, nz), dtype=np.int32)
    w_val = np.ones((nx, ny, nz + 1), dtype=np.int32)

    corr = PostProjectionCorrector3D(hidden_channels=8, seed=0, device=dev)
    uc, vc, wc, _ = corr.apply(
        wp.array(u_p, device=dev),
        wp.array(v_p, device=dev),
        wp.array(w_p, device=dev),
        wp.array(u_o, device=dev),
        wp.array(v_o, device=dev),
        wp.array(w_o, device=dev),
        wp.array(c_phi, device=dev),
        wp.array(p_sol, device=dev),
        wp.array(u_val, device=dev),
        wp.array(v_val, device=dev),
        wp.array(w_val, device=dev),
        cfg,
        0.02,
        requires_grad=False,
    )
    np.testing.assert_array_equal(uc.numpy(), u_p)
    np.testing.assert_array_equal(vc.numpy(), v_p)
    np.testing.assert_array_equal(wc.numpy(), w_p)

    # Also verify full multi-frame rollout identity at epoch 0
    train_scenes, _ = build_r3_scene_suite()
    sc = train_scenes[0]
    r_unc = rollout_scene_forward(
        sc,
        resolution=(16, 8, 16),
        cfl_target=4.0,
        n_frames=4,
        frame_dt=0.04,
        particles_per_cell=4,
        corrector=None,
        device=dev,
    )
    r_zero = rollout_scene_forward(
        sc,
        resolution=(16, 8, 16),
        cfl_target=4.0,
        n_frames=4,
        frame_dt=0.04,
        particles_per_cell=4,
        corrector=corr,
        device=dev,
    )
    max_ke_diff = max(
        abs(a["ke"] - b["ke"])
        for a, b in zip(r_unc["frame_stats"], r_zero["frame_stats"])
    )
    assert max_ke_diff < 1e-5

    # Perturb w3 and verify closed-box wall faces remain strictly zero
    w = corr.to_numpy_dict()
    w["w3"] = (0.1 * rng.standard_normal(w["w3"].shape)).astype(np.float32)
    corr.load_numpy_dict(w)
    uc2, vc2, wc2, _ = corr.apply(
        wp.array(u_p, device=dev),
        wp.array(v_p, device=dev),
        wp.array(w_p, device=dev),
        wp.array(u_o, device=dev),
        wp.array(v_o, device=dev),
        wp.array(w_o, device=dev),
        wp.array(c_phi, device=dev),
        wp.array(p_sol, device=dev),
        wp.array(u_val, device=dev),
        wp.array(v_val, device=dev),
        wp.array(w_val, device=dev),
        cfg,
        0.02,
        requires_grad=False,
    )
    u2, v2, w2 = uc2.numpy(), vc2.numpy(), wc2.numpy()
    assert np.all(u2[0, :, :] == 0.0) and np.all(u2[-1, :, :] == 0.0)
    assert np.all(v2[:, 0, :] == 0.0) and np.all(v2[:, -1, :] == 0.0)
    assert np.all(w2[:, :, 0] == 0.0) and np.all(w2[:, :, -1] == 0.0)
    assert np.max(np.abs(u2 - u_p)) > 1e-4


def test_r3_z2_horizontal_reflection_equivariance():
    """Corrector strictly respects x -> -x and y -> -y reflection equivariance."""
    dev = _test_device()
    cfg = WarpConfig(resolution=(10, 8, 10), dx=0.1, cfl_target=4.0)
    nx, ny, nz = cfg.resolution
    rng = np.random.default_rng(123)

    corr = PostProjectionCorrector3D(hidden_channels=8, seed=2, device=dev)
    w = corr.to_numpy_dict()
    w["w3"] = (0.15 * rng.standard_normal(w["w3"].shape)).astype(np.float32)
    corr.load_numpy_dict(w)

    u_p = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    v_p = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    w_p = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    u_o = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    v_o = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    w_o = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    c_phi = rng.uniform(0.0, 1.0, size=(nx, ny, nz)).astype(np.float32)
    p_sol = rng.standard_normal((nx, ny, nz)).astype(np.float32) * 50.0
    u_val = np.ones((nx + 1, ny, nz), dtype=np.int32)
    v_val = np.ones((nx, ny + 1, nz), dtype=np.int32)
    w_val = np.ones((nx, ny, nz + 1), dtype=np.int32)

    def _run(up, vp, wp_, uo, vo, wo, phi, ps):
        uc, vc, wc, _ = corr.apply(
            wp.array(np.ascontiguousarray(up), device=dev),
            wp.array(np.ascontiguousarray(vp), device=dev),
            wp.array(np.ascontiguousarray(wp_), device=dev),
            wp.array(np.ascontiguousarray(uo), device=dev),
            wp.array(np.ascontiguousarray(vo), device=dev),
            wp.array(np.ascontiguousarray(wo), device=dev),
            wp.array(np.ascontiguousarray(phi), device=dev),
            wp.array(np.ascontiguousarray(ps), device=dev),
            wp.array(u_val, device=dev),
            wp.array(v_val, device=dev),
            wp.array(w_val, device=dev),
            cfg,
            0.02,
            requires_grad=False,
        )
        return uc.numpy(), vc.numpy(), wc.numpy()

    u0, v0, w0 = _run(u_p, v_p, w_p, u_o, v_o, w_o, c_phi, p_sol)

    # Reflect along x: u flips sign and reverses axis 0; v, w, phi, p reverse axis 0
    ux, vx, wx = _run(
        -u_p[::-1], v_p[::-1], w_p[::-1],
        -u_o[::-1], v_o[::-1], w_o[::-1],
        c_phi[::-1], p_sol[::-1],
    )
    assert float(np.max(np.abs(ux - (-u0[::-1])))) < 1e-5
    assert float(np.max(np.abs(vx - v0[::-1]))) < 1e-5
    assert float(np.max(np.abs(wx - w0[::-1]))) < 1e-5

    # Reflect along y: v flips sign and reverses axis 1; u, w, phi, p reverse axis 1
    uy, vy, wy = _run(
        u_p[:, ::-1], -v_p[:, ::-1], w_p[:, ::-1],
        u_o[:, ::-1], -v_o[:, ::-1], w_o[:, ::-1],
        c_phi[:, ::-1], p_sol[:, ::-1],
    )
    assert float(np.max(np.abs(uy - u0[:, ::-1]))) < 1e-5
    assert float(np.max(np.abs(vy - (-v0[:, ::-1])))) < 1e-5
    assert float(np.max(np.abs(wy - w0[:, ::-1]))) < 1e-5


def test_r3_statistics_loss_gradients_match_finite_differences():
    """Analytic statistics-loss gradients (KE, PE, Hx, PSD, KE spectra) match FD."""
    rng = np.random.default_rng(7)
    res = (16, 8, 16)
    dx = 1.0 / 16.0
    n = 160
    pos = rng.uniform([0.05, 0.05, 0.05], [0.95, 0.45, 0.95], size=(n, 3))
    vel = rng.standard_normal((n, 3))
    pos_t = rng.uniform([0.05, 0.05, 0.05], [0.95, 0.45, 0.95], size=(n, 3))
    vel_t = rng.standard_normal((n, 3))
    target = compute_frame_statistics(pos_t, vel_t, dx=dx, resolution=res)

    _, gp, gv, _ = statistics_loss_and_grads(pos, vel, target, dx=dx, resolution=res)
    dp = rng.standard_normal((n, 3))
    dv = rng.standard_normal((n, 3))
    scale = float(np.sqrt(np.sum(dp * dp) + np.sum(dv * dv)))
    dp /= scale
    dv /= scale

    eps = 1e-6
    lp, _, _, _ = statistics_loss_and_grads(
        pos + eps * dp, vel + eps * dv, target, dx=dx, resolution=res
    )
    lm, _, _, _ = statistics_loss_and_grads(
        pos - eps * dp, vel - eps * dv, target, dx=dx, resolution=res
    )
    fd = (lp - lm) / (2.0 * eps)
    ad = float(np.sum(gp.astype(np.float64) * dp) + np.sum(gv.astype(np.float64) * dv))
    rel = abs(ad - fd) / max(abs(ad), abs(fd), 1e-12)
    assert rel < 1e-5


def test_r3_backward_gradient_flow_through_cfl4_unroll():
    """Adjoint gradients flow cleanly through CFL-4 unroll into all corrector weights."""
    dev = _test_device()
    train_scenes, _ = build_r3_scene_suite()
    res = (16, 8, 16)
    ref = rollout_scene_forward(
        train_scenes[1],
        resolution=res,
        cfl_target=4.0,
        n_frames=4,
        frame_dt=0.04,
        particles_per_cell=4,
        pcg_tol=1e-6,
        device=dev,
    )
    ns = compute_norm_scales({train_scenes[1].name: ref}, [train_scenes[1].name])

    # Epoch-0 (zero-init w3): non-zero gradient on w3, finite everywhere
    corr = PostProjectionCorrector3D(hidden_channels=8, seed=1, device=dev)
    r_z = unroll_window_and_grad(
        train_scenes[0],
        ref["frame_stats"],
        corr,
        coarse_resolution=res,
        cfl_target=4.0,
        frame_dt=0.04,
        warmup_frames=1,
        unroll_frames=2,
        particles_per_cell=4,
        pcg_tol=1e-6,
        norm_scales=ns,
    )
    assert r_z["all_finite"] is True
    assert float(np.linalg.norm(r_z["grads"]["w3"])) > 1e-4

    # Non-zero w3: gradients flow into all active layers (w1, b1, w2, b2, w3) and match FD
    rng = np.random.default_rng(11)
    w0 = corr.to_numpy_dict()
    w0["w3"] = (0.02 * rng.standard_normal(w0["w3"].shape)).astype(np.float32)
    corr.load_numpy_dict(w0)

    r0 = unroll_window_and_grad(
        train_scenes[0],
        ref["frame_stats"],
        corr,
        coarse_resolution=res,
        cfl_target=4.0,
        frame_dt=0.04,
        warmup_frames=0,
        unroll_frames=2,
        particles_per_cell=4,
        pcg_tol=1e-6,
        norm_scales=ns,
    )
    assert r0["all_finite"] is True
    for name in ("w1", "b1", "w2", "b2", "w3"):
        assert float(np.linalg.norm(r0["grads"][name])) > 1e-5
    # b3 is masked to zero by design (no constant global anti-gravity offset)
    assert float(np.linalg.norm(r0["grads"]["b3"])) == 0.0

    gn = r0["grad_norm"]
    dirs = {k: (r0["grads"][k] / gn).astype(np.float32) for k in corr.param_names}
    eps = 2e-4

    def _loss(sign: float) -> float:
        corr.load_numpy_dict(
            {k: (w0[k] + sign * eps * dirs[k]).astype(np.float32) for k in corr.param_names}
        )
        return unroll_window_and_grad(
            train_scenes[0],
            ref["frame_stats"],
            corr,
            coarse_resolution=res,
            cfl_target=4.0,
            frame_dt=0.04,
            warmup_frames=0,
            unroll_frames=2,
            particles_per_cell=4,
            pcg_tol=1e-6,
            norm_scales=ns,
        )["loss"]

    fd = (_loss(+1.0) - _loss(-1.0)) / (2.0 * eps)
    rel = abs(gn - fd) / max(abs(gn), abs(fd), 1e-12)
    assert rel < 3e-2


def test_r3_training_loss_decreases_smoke():
    """Fast smoke test: no-gradient warm-up + CFL-4 unrolled Adam reduces statistics loss."""
    dev = _test_device()
    train_scenes, _ = build_r3_scene_suite()
    sc = train_scenes[0]
    coarse_res = (16, 8, 16)
    fine_res = (32, 16, 32)

    ref = rollout_scene_forward(
        sc,
        resolution=fine_res,
        cfl_target=2.0,
        n_frames=6,
        frame_dt=0.04,
        particles_per_cell=4,
        pcg_tol=1e-4,
        device=dev,
        eval_nx=coarse_res[0],
    )
    corr = PostProjectionCorrector3D(hidden_channels=8, max_accel=10.0, seed=0, device=dev)
    ps = corr.parameter_summary()
    assert ps["raw_tensor_params"] > 0
    assert ps["independent_equivariant_dof"] > 0
    assert ps["serialized_npz_compressed_kb"] < 50.0

    rep = train_r3_corrector(
        [sc],
        {sc.name: ref},
        corr,
        coarse_resolution=coarse_res,
        cfl_target=4.0,
        frame_dt=0.04,
        windows=((1, 4),),
        n_epochs=5,
        lr=4e-3,
        lr_min=1e-3,
        particles_per_cell=4,
        pcg_tol=1e-4,
    )
    assert all(h["all_finite"] for h in rep["history"])
    assert rep["loss_best"] < 0.85 * rep["loss_initial"]
