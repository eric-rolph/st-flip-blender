"""Unit and smoke tests for Phase R3.6 strictly energy-non-creating ST-FLIP corrector.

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
from stflip.diff.r3_5_multiscale import (  # noqa: E402
    build_r35_scene_suite,
    compute_r35_norm_scales,
)
from stflip.diff.r3_corrector import build_r3_scene_suite  # noqa: E402
from stflip.diff.r3_6_conservative import (  # noqa: E402
    ConservativeGyroCorrector3D,
    build_r36_scene_suite,
    rollout_scene_r36,
    train_r36_corrector,
    unroll_window_and_grad_r36,
)


def _test_device() -> str:
    return resolve_device("auto")


def test_r36_heldout_suite_identical_to_r3_and_r35():
    """Held-Out Family B must stay 100% identical to R3/R3.5; Train A-bal distinct."""
    _, r3_heldout = build_r3_scene_suite()
    _, r35_heldout = build_r35_scene_suite()
    r36_train, r36_heldout = build_r36_scene_suite()

    assert len(r36_train) == 4
    assert len(r36_heldout) == len(r3_heldout) == len(r35_heldout) == 3

    heldout_names = set()
    heldout_boxes = set()
    for a, b, c in zip(r3_heldout, r35_heldout, r36_heldout):
        assert a.name == b.name == c.name
        assert a.split == b.split == c.split == "heldout"
        assert a.boxes == b.boxes == c.boxes
        heldout_names.add(c.name)
        heldout_boxes.add(c.boxes)

    for sc in r36_train:
        assert sc.split == "train"
        assert sc.name not in heldout_names
        assert sc.boxes not in heldout_boxes


def test_r36_exact_energy_non_creation_random_weights():
    """Pointwise u · a_corr <= 1e-6 AND global MAC KE non-increasing for random weights."""
    dev = _test_device()
    cfg = WarpConfig(resolution=(12, 8, 12), dx=1.0 / 12.0, cfl_target=4.0)
    nx, ny, nz = cfg.resolution
    rng = np.random.default_rng(42)

    corr = ConservativeGyroCorrector3D(
        hidden_channels=8,
        dilation_mid=2,
        max_omega_pre=12.0,
        max_gamma_pre=5.0,
        max_omega_post=10.0,
        max_gamma_post=4.0,
        seed=7,
        device=dev,
    )
    # Assign large random non-zero weights & biases to ALL layers including w3, b3
    w = corr.to_numpy_dict()
    for k in w:
        w[k] = (0.8 * rng.standard_normal(w[k].shape)).astype(np.float32)
    corr.load_numpy_dict(w)

    u_p = (2.5 * rng.standard_normal((nx + 1, ny, nz))).astype(np.float32)
    v_p = (2.5 * rng.standard_normal((nx, ny + 1, nz))).astype(np.float32)
    w_p = (2.5 * rng.standard_normal((nx, ny, nz + 1))).astype(np.float32)
    u_o = (2.5 * rng.standard_normal((nx + 1, ny, nz))).astype(np.float32)
    v_o = (2.5 * rng.standard_normal((nx, ny + 1, nz))).astype(np.float32)
    w_o = (2.5 * rng.standard_normal((nx, ny, nz + 1))).astype(np.float32)
    c_phi = rng.uniform(0.0, 1.0, size=(nx, ny, nz)).astype(np.float32)
    p_sol = (120.0 * rng.standard_normal((nx, ny, nz))).astype(np.float32)
    # Non-uniform arbitrary valid masks (free surface + interior)
    u_val = (rng.uniform(size=(nx + 1, ny, nz)) > 0.25).astype(np.int32)
    v_val = (rng.uniform(size=(nx, ny + 1, nz)) > 0.25).astype(np.int32)
    w_val = (rng.uniform(size=(nx, ny, nz + 1)) > 0.25).astype(np.int32)

    dt = 0.025
    ke_in = 0.5 * (
        float(np.sum(u_p.astype(np.float64) ** 2))
        + float(np.sum(v_p.astype(np.float64) ** 2))
        + float(np.sum(w_p.astype(np.float64) ** 2))
    )

    # Pre-projection stage check
    up, vp, wp_, _, raw_pre, du_pre = corr.apply_pre(
        wp.array(u_p, device=dev),
        wp.array(v_p, device=dev),
        wp.array(w_p, device=dev),
        wp.array(c_phi, device=dev),
        wp.array(u_val, device=dev),
        wp.array(v_val, device=dev),
        wp.array(w_val, device=dev),
        cfg,
        dt,
        requires_grad=False,
        return_diagnostics=True,
    )
    diag_pre = corr.inspect_stage_fields_numpy(
        raw_pre, du_pre, u_p, v_p, w_p, u_val, v_val, w_val, stage="pre", dt=dt
    )
    assert np.all(diag_pre["gamma"] >= 0.0)
    assert float(np.max(diag_pre["power_inst"])) <= 1e-6
    assert float(np.max(diag_pre["power_eff"])) <= 1e-6
    assert float(np.max(np.abs(diag_pre["a_inst"]))) > 0.1  # non-trivial forcing!

    ke_pre = 0.5 * (
        float(np.sum(up.numpy().astype(np.float64) ** 2))
        + float(np.sum(vp.numpy().astype(np.float64) ** 2))
        + float(np.sum(wp_.numpy().astype(np.float64) ** 2))
    )
    assert ke_pre - ke_in <= 1e-5

    # Post-projection stage check
    uc, vc, wc, _, raw_post, du_post = corr.apply_post(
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
        dt,
        requires_grad=False,
        return_diagnostics=True,
    )
    diag_post = corr.inspect_stage_fields_numpy(
        raw_post, du_post, u_p, v_p, w_p, u_val, v_val, w_val, stage="post", dt=dt
    )
    assert np.all(diag_post["gamma"] >= 0.0)
    assert float(np.max(diag_post["power_inst"])) <= 1e-6
    assert float(np.max(diag_post["power_eff"])) <= 1e-6
    assert float(np.max(np.abs(diag_post["a_inst"]))) > 0.1

    ke_post = 0.5 * (
        float(np.sum(uc.numpy().astype(np.float64) ** 2))
        + float(np.sum(vc.numpy().astype(np.float64) ** 2))
        + float(np.sum(wc.numpy().astype(np.float64) ** 2))
    )
    assert ke_post - ke_in <= 1e-5

    # Pure gyroscopic check (max_gamma = 0): |u_c · (Omega x u_c)| == 0 identically!
    corr_gyro = ConservativeGyroCorrector3D(
        hidden_channels=8,
        dilation_mid=2,
        max_omega_pre=12.0,
        max_gamma_pre=0.0,
        max_omega_post=10.0,
        max_gamma_post=0.0,
        seed=7,
        device=dev,
    )
    corr_gyro.load_numpy_dict(w)
    ug, vg, wg, _, raw_g, du_g = corr_gyro.apply_pre(
        wp.array(u_p, device=dev),
        wp.array(v_p, device=dev),
        wp.array(w_p, device=dev),
        wp.array(c_phi, device=dev),
        wp.array(u_val, device=dev),
        wp.array(v_val, device=dev),
        wp.array(w_val, device=dev),
        cfg,
        dt,
        requires_grad=False,
        return_diagnostics=True,
    )
    diag_g = corr_gyro.inspect_stage_fields_numpy(
        raw_g, du_g, u_p, v_p, w_p, u_val, v_val, w_val, stage="pre", dt=dt
    )
    assert float(np.max(np.abs(diag_g["power_inst"]))) <= 1e-6
    # Cayley preserves |u_c'|^2 == |u_c|^2 identically when gamma == 0
    u_c_after = diag_g["u_c"] + du_g.numpy().astype(np.float64)
    u2_before = np.sum(diag_g["u_c"] ** 2, axis=0)
    u2_after = np.sum(u_c_after ** 2, axis=0)
    assert float(np.max(np.abs(u2_after - u2_before))) <= 1e-4
    ke_g = 0.5 * (
        float(np.sum(ug.numpy().astype(np.float64) ** 2))
        + float(np.sum(vg.numpy().astype(np.float64) ** 2))
        + float(np.sum(wg.numpy().astype(np.float64) ** 2))
    )
    assert ke_g - ke_in <= 1e-5


def test_r36_zero_init_identity_and_wall_bc():
    """Zero-initialized output layers give exact identity on both stages and full rollout."""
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

    corr = ConservativeGyroCorrector3D(hidden_channels=8, dilation_mid=2, seed=0, device=dev)

    up_out, vp_out, wp_out, _ = corr.apply_pre(
        wp.array(u_p, device=dev),
        wp.array(v_p, device=dev),
        wp.array(w_p, device=dev),
        wp.array(c_phi, device=dev),
        wp.array(u_val, device=dev),
        wp.array(v_val, device=dev),
        wp.array(w_val, device=dev),
        cfg,
        0.02,
        requires_grad=False,
    )
    np.testing.assert_array_equal(up_out.numpy(), u_p)
    np.testing.assert_array_equal(vp_out.numpy(), v_p)
    np.testing.assert_array_equal(wp_out.numpy(), w_p)

    uc, vc, wc, _ = corr.apply_post(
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

    # Multi-frame rollout identity at epoch 0
    train_scenes, _ = build_r36_scene_suite()
    sc = train_scenes[0]
    r_unc = rollout_scene_r36(
        sc,
        resolution=(16, 8, 16),
        cfl_target=4.0,
        n_frames=4,
        frame_dt=0.04,
        particles_per_cell=4,
        corrector=None,
        device=dev,
    )
    r_zero = rollout_scene_r36(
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

    # Perturb weights and verify closed-box wall faces stay strictly zero
    w = corr.to_numpy_dict()
    w["pre_w3"] = (0.2 * rng.standard_normal(w["pre_w3"].shape)).astype(np.float32)
    w["post_w3"] = (0.2 * rng.standard_normal(w["post_w3"].shape)).astype(np.float32)
    corr.load_numpy_dict(w)

    up2, vp2, wp2, _ = corr.apply_pre(
        wp.array(u_p, device=dev),
        wp.array(v_p, device=dev),
        wp.array(w_p, device=dev),
        wp.array(c_phi, device=dev),
        wp.array(u_val, device=dev),
        wp.array(v_val, device=dev),
        wp.array(w_val, device=dev),
        cfg,
        0.02,
        requires_grad=False,
    )
    u2_pre, v2_pre, w2_pre = up2.numpy(), vp2.numpy(), wp2.numpy()
    assert np.all(u2_pre[0, :, :] == 0.0) and np.all(u2_pre[-1, :, :] == 0.0)
    assert np.all(v2_pre[:, 0, :] == 0.0) and np.all(v2_pre[:, -1, :] == 0.0)
    assert np.all(w2_pre[:, :, 0] == 0.0) and np.all(w2_pre[:, :, -1] == 0.0)
    assert np.max(np.abs(u2_pre - u_p)) > 1e-4

    uc2, vc2, wc2, _ = corr.apply_post(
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


def test_r36_z2_pseudovector_equivariance_both_stages():
    """Verify exact Z2 x Z2 equivariance including pseudovector sign flips of Omega."""
    dev = _test_device()
    cfg = WarpConfig(resolution=(10, 8, 10), dx=0.1, cfl_target=4.0)
    nx, ny, nz = cfg.resolution
    rng = np.random.default_rng(123)

    corr = ConservativeGyroCorrector3D(hidden_channels=8, dilation_mid=2, seed=2, device=dev)
    w = corr.to_numpy_dict()
    w["pre_w3"] = (0.25 * rng.standard_normal(w["pre_w3"].shape)).astype(np.float32)
    w["pre_b3"] = (0.25 * rng.standard_normal(w["pre_b3"].shape)).astype(np.float32)
    w["post_w3"] = (0.25 * rng.standard_normal(w["post_w3"].shape)).astype(np.float32)
    w["post_b3"] = (0.25 * rng.standard_normal(w["post_b3"].shape)).astype(np.float32)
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

    def _run_pre(up, vp, wp_, phi):
        uc, vc, wc, _, raw, du = corr.apply_pre(
            wp.array(np.ascontiguousarray(up), device=dev),
            wp.array(np.ascontiguousarray(vp), device=dev),
            wp.array(np.ascontiguousarray(wp_), device=dev),
            wp.array(np.ascontiguousarray(phi), device=dev),
            wp.array(u_val, device=dev),
            wp.array(v_val, device=dev),
            wp.array(w_val, device=dev),
            cfg,
            0.02,
            requires_grad=False,
            return_diagnostics=True,
        )
        diag = corr.inspect_stage_fields_numpy(
            raw, du, up, vp, wp_, u_val, v_val, w_val, stage="pre", dt=0.02
        )
        return uc.numpy(), vc.numpy(), wc.numpy(), diag["omega"], diag["gamma"]

    def _run_post(up, vp, wp_, uo, vo, wo, phi, ps):
        uc, vc, wc, _, raw, du = corr.apply_post(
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
            return_diagnostics=True,
        )
        diag = corr.inspect_stage_fields_numpy(
            raw, du, up, vp, wp_, u_val, v_val, w_val, stage="post", dt=0.02
        )
        return uc.numpy(), vc.numpy(), wc.numpy(), diag["omega"], diag["gamma"]

    # --- Pre-stage x-reflection: Omega -> (+Ox, -Oy, -Oz), gamma -> +gamma
    pu0, pv0, pw0, pom0, pgam0 = _run_pre(u_p, v_p, w_p, c_phi)
    pux, pvx, pwx, pomx, pgamx = _run_pre(-u_p[::-1], v_p[::-1], w_p[::-1], c_phi[::-1])
    assert float(np.max(np.abs(pomx[0] - (+pom0[0, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pomx[1] - (-pom0[1, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pomx[2] - (-pom0[2, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pgamx - pgam0[::-1]))) < 1e-5
    assert float(np.max(np.abs(pux - (-pu0[::-1])))) < 1e-5
    assert float(np.max(np.abs(pvx - pv0[::-1]))) < 1e-5
    assert float(np.max(np.abs(pwx - pw0[::-1]))) < 1e-5

    # --- Pre-stage y-reflection: Omega -> (-Ox, +Oy, -Oz), gamma -> +gamma
    puy, pvy, pwy, pomy, pgamy = _run_pre(
        u_p[:, ::-1], -v_p[:, ::-1], w_p[:, ::-1], c_phi[:, ::-1]
    )
    assert float(np.max(np.abs(pomy[0] - (-pom0[0, :, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pomy[1] - (+pom0[1, :, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pomy[2] - (-pom0[2, :, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pgamy - pgam0[:, ::-1]))) < 1e-5
    assert float(np.max(np.abs(puy - pu0[:, ::-1]))) < 1e-5
    assert float(np.max(np.abs(pvy - (-pv0[:, ::-1])))) < 1e-5
    assert float(np.max(np.abs(pwy - pw0[:, ::-1]))) < 1e-5

    # --- Post-stage x-reflection: Omega -> (+Ox, -Oy, -Oz), gamma -> +gamma
    u0, v0, w0, om0, gam0 = _run_post(u_p, v_p, w_p, u_o, v_o, w_o, c_phi, p_sol)
    ux, vx, wx, omx, gamx = _run_post(
        -u_p[::-1], v_p[::-1], w_p[::-1],
        -u_o[::-1], v_o[::-1], w_o[::-1],
        c_phi[::-1], p_sol[::-1],
    )
    assert float(np.max(np.abs(omx[0] - (+om0[0, ::-1])))) < 1e-5
    assert float(np.max(np.abs(omx[1] - (-om0[1, ::-1])))) < 1e-5
    assert float(np.max(np.abs(omx[2] - (-om0[2, ::-1])))) < 1e-5
    assert float(np.max(np.abs(gamx - gam0[::-1]))) < 1e-5
    assert float(np.max(np.abs(ux - (-u0[::-1])))) < 1e-5
    assert float(np.max(np.abs(vx - v0[::-1]))) < 1e-5
    assert float(np.max(np.abs(wx - w0[::-1]))) < 1e-5

    # --- Post-stage y-reflection: Omega -> (-Ox, +Oy, -Oz), gamma -> +gamma
    uy, vy, wy, omy, gamy = _run_post(
        u_p[:, ::-1], -v_p[:, ::-1], w_p[:, ::-1],
        u_o[:, ::-1], -v_o[:, ::-1], w_o[:, ::-1],
        c_phi[:, ::-1], p_sol[:, ::-1],
    )
    assert float(np.max(np.abs(omy[0] - (-om0[0, :, ::-1])))) < 1e-5
    assert float(np.max(np.abs(omy[1] - (+om0[1, :, ::-1])))) < 1e-5
    assert float(np.max(np.abs(omy[2] - (-om0[2, :, ::-1])))) < 1e-5
    assert float(np.max(np.abs(gamy - gam0[:, ::-1]))) < 1e-5
    assert float(np.max(np.abs(uy - u0[:, ::-1]))) < 1e-5
    assert float(np.max(np.abs(vy - (-v0[:, ::-1])))) < 1e-5
    assert float(np.max(np.abs(wy - w0[:, ::-1]))) < 1e-5


def test_r36_gradient_flow_through_cfl4_unroll():
    """Adjoint gradients flow cleanly through both conservative stages & match FD."""
    dev = _test_device()
    train_scenes, _ = build_r36_scene_suite()
    res = (16, 8, 16)
    ref = rollout_scene_r36(
        train_scenes[1],
        resolution=res,
        cfl_target=4.0,
        n_frames=4,
        frame_dt=0.04,
        particles_per_cell=4,
        pcg_tol=1e-6,
        device=dev,
    )
    ns = compute_r35_norm_scales({train_scenes[1].name: ref}, [train_scenes[1].name])

    # Epoch-0 (zero-init pre_w3 & post_w3): non-zero gradient on BOTH output layers
    corr = ConservativeGyroCorrector3D(hidden_channels=8, dilation_mid=2, seed=1, device=dev)
    r_z = unroll_window_and_grad_r36(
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
    assert float(np.linalg.norm(r_z["grads"]["pre_w3"])) > 1e-4
    assert float(np.linalg.norm(r_z["grads"]["post_w3"])) > 1e-4
    # Pseudovector biases b3[0..2] strictly masked to 0; scalar damping bias b3[3] active!
    assert float(np.linalg.norm(r_z["grads"]["pre_b3"][:3])) == 0.0
    assert float(np.linalg.norm(r_z["grads"]["post_b3"][:3])) == 0.0
    assert abs(float(r_z["grads"]["pre_b3"][3])) > 1e-5
    assert abs(float(r_z["grads"]["post_b3"][3])) > 1e-5

    # Non-zero weights (positive damping bias so _nonneg_tanh is smooth for FD check)
    rng = np.random.default_rng(11)
    w0 = corr.to_numpy_dict()
    w0["pre_w3"] = (0.04 * rng.standard_normal(w0["pre_w3"].shape)).astype(np.float32)
    w0["post_w3"] = (0.04 * rng.standard_normal(w0["post_w3"].shape)).astype(np.float32)
    w0["pre_b3"] = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)
    w0["post_b3"] = np.array([0.0, 0.0, 0.0, 0.5], dtype=np.float32)
    corr.load_numpy_dict(w0)

    r0 = unroll_window_and_grad_r36(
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
    for name in (
        "pre_w1", "pre_b1", "pre_w2", "pre_b2", "pre_w3",
        "post_w1", "post_b1", "post_w2", "post_b2", "post_w3",
    ):
        assert float(np.linalg.norm(r0["grads"][name])) > 1e-5, f"Missing grad for {name}"
    assert float(np.linalg.norm(r0["grads"]["pre_b3"][:3])) == 0.0
    assert float(np.linalg.norm(r0["grads"]["post_b3"][:3])) == 0.0

    # Directional finite-difference check across the joint 2-stage parameter vector
    gn = r0["grad_norm"]
    dirs = {k: (r0["grads"][k] / gn).astype(np.float32) for k in corr.param_names}
    eps = 2e-4

    def _loss(sign: float) -> float:
        corr.load_numpy_dict(
            {k: (w0[k] + sign * eps * dirs[k]).astype(np.float32) for k in corr.param_names}
        )
        return unroll_window_and_grad_r36(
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


def test_r36_training_loss_decreases_smoke():
    """Fast smoke test: conservative corrector trains cleanly and lowers loss."""
    dev = _test_device()
    train_scenes, _ = build_r36_scene_suite()
    sc = train_scenes[3]  # cross_basin_slosh (collision scene)
    coarse_res = (16, 8, 16)
    fine_res = (32, 16, 32)

    ref = rollout_scene_r36(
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
    corr = ConservativeGyroCorrector3D(
        hidden_channels=8,
        dilation_mid=2,
        seed=0,
        device=dev,
    )
    ps = corr.parameter_summary()
    assert ps["raw_tensor_params"] > 0
    assert ps["independent_equivariant_dof"] > 0
    assert ps["receptive_field_cells"] == 9
    assert ps["serialized_npz_compressed_kb"] < 100.0

    rep = train_r36_corrector(
        [sc],
        {sc.name: ref},
        corr,
        coarse_resolution=coarse_res,
        cfl_target=4.0,
        frame_dt=0.04,
        windows=((1, 4),),
        n_epochs=8,
        lr=3.0e-3,
        lr_min=3e-4,
        particles_per_cell=4,
        pcg_tol=1e-4,
    )
    assert all(h["all_finite"] for h in rep["history"])
    assert all(h["pre_grad_norm_mean"] > 0.0 for h in rep["history"])
    assert all(h["post_grad_norm_mean"] > 0.0 for h in rep["history"])
    assert rep["loss_best"] < 0.90 * rep["loss_initial"]

    # Verify trained corrector STILL satisfies exact MAC energy non-creation on rollout
    chk = rollout_scene_r36(
        sc,
        resolution=coarse_res,
        cfl_target=4.0,
        n_frames=6,
        frame_dt=0.04,
        particles_per_cell=4,
        pcg_tol=1e-4,
        corrector=corr,
        device=dev,
        track_stage_energy=True,
    )
    assert chk["max_stage_rel_mac_dke"] <= 1e-5
