"""Phase R1 scientific validation runners for the Warp differentiable ST-FLIP core.

Implements the three quantitative gates/checks from
``docs/design/differentiable-stflip-research-plan.md``:

- **Gate (a):** 32^3 dam-break forward parity against ``stflip.STFLIPSolver``
  at the statistics level (kinetic/potential/total energy traces within 2%
  and qualitative/quantitative free-surface statistics).
- **Gate (b):** Central finite-difference gradcheck per operator (P2G,
  Jacobi-CG pressure projection with IFT adjoint, velocity extrapolation,
  G2P, temporal jitter carryover, RK3 advection) AND through a 4-step
  unrolled ST-FLIP rollout.
- **Kill check:** Steady-state per-step wall-time comparison at 64^3
  (forward-only and forward+backward vs ``stflip``; kill threshold > 5x).
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from ..backend import cuda_available, cuda_device_name
from ..solver import FrameStats, Params, STFLIPSolver
from .warp_core import (
    ParticleState,
    WarpConfig,
    WarpSTFLIPSolver,
    advect_rk3,
    compute_sobol_owen_xi,
    extrapolate_valid_faces,
    g2p,
    p2g,
    pressure_solve_ift,
    resolve_device,
    update_temporal_jitter,
)


def _dam_break_initial_state(
    n: int,
    *,
    cfl_target: float = 8.0,
    ppc: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    ref_backend: str = "cpu",
):
    """Build a canonical dam-break initial particle state via ``STFLIPSolver``."""
    p = Params(
        resolution=(n, n, n),
        dx=1.0 / n,
        gravity=(0.0, 0.0, -9.81),
        frame_dt=1.0 / 24.0,
        cfl_target=cfl_target,
        particles_per_cell=ppc,
        flip_blend=0.98,
        st_enabled=True,
        jitter_strength=1.0,
        adaptive_gamma=True,
        exact_temporal_norm=True,
        temporal_sampling="sobol_owen",
        pcg_tol=pcg_tol,
        seed=seed,
    )
    ref = STFLIPSolver(p, ref_backend)
    mask = np.zeros((n, n, n), dtype=bool)
    mask[: max(1, n // 3), :, : max(1, n // 2)] = True
    ref.add_liquid_mask(mask)
    pos0 = ref.be.to_numpy(ref.pos).copy()
    vel0 = ref.be.to_numpy(ref.vel).copy()
    dt_r0 = ref.be.to_numpy(ref.dt_resid).copy()
    pid0 = ref.be.to_numpy(ref.particle_id).copy()
    return p, ref, pos0, vel0, dt_r0, pid0


def _frame_energy_and_surface(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    rho: float,
    dx: float,
    ppc: int,
    g_mag: float,
    nx: int,
) -> dict[str, Any]:
    """Compute particle energy (KE, PE, E_tot) and free-surface statistics."""
    pos64 = np.asarray(pos, dtype=np.float64)
    vel64 = np.asarray(vel, dtype=np.float64)
    m_p = float(rho) * (float(dx) ** 3) / float(ppc)
    speed_sq = np.sum(vel64 * vel64, axis=1)
    ke = 0.5 * m_p * float(np.sum(speed_sq))
    pe = m_p * float(g_mag) * float(np.sum(pos64[:, 2]))
    etot = ke + pe

    com = np.mean(pos64, axis=0)
    x_p99 = float(np.percentile(pos64[:, 0], 99.0))
    z_p95 = float(np.percentile(pos64[:, 2], 95.0))
    z_max = float(np.max(pos64[:, 2]))
    z_mean = float(np.mean(pos64[:, 2]))

    # 1D x-binned free-surface height profile (95th percentile z per occupied column).
    ix = np.clip((pos64[:, 0] / dx).astype(np.int32), 0, nx - 1)
    profile = np.zeros((nx,), dtype=np.float64)
    for col in range(nx):
        sel = pos64[ix == col, 2]
        if sel.size > 0:
            profile[col] = float(np.percentile(sel, 95.0))

    return {
        "ke": ke,
        "pe": pe,
        "e_tot": etot,
        "com": [float(com[0]), float(com[1]), float(com[2])],
        "x_p99": x_p99,
        "z_mean": z_mean,
        "z_p95": z_p95,
        "z_max": z_max,
        "speed_rms": float(np.sqrt(np.mean(speed_sq))),
        "speed_max": float(np.sqrt(np.max(speed_sq))),
        "height_profile": profile,
    }


def run_gate_a_parity(
    *,
    n: int = 32,
    n_frames: int = 24,
    cfl_target: float = 8.0,
    ppc: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    device: str = "auto",
    ref_backend: str = "auto",
) -> dict[str, Any]:
    """Gate (a): 32^3 dam-break forward parity vs ``stflip.STFLIPSolver``."""
    dev = resolve_device(device)
    p, ref, pos0, vel0, dt_r0, pid0 = _dam_break_initial_state(
        n, cfl_target=cfl_target, ppc=ppc, pcg_tol=pcg_tol,
        seed=seed, ref_backend=ref_backend,
    )
    cfg = WarpConfig.from_params(p)
    ws = WarpSTFLIPSolver(cfg, device=dev)
    ws.set_particles(pos0, vel0, dt_r0, pid0, requires_grad=False)

    g_mag = abs(float(p.gravity[2]))
    m0_ref = _frame_energy_and_surface(
        pos0, vel0, rho=p.rho, dx=p.dx, ppc=ppc, g_mag=g_mag, nx=n
    )
    e0 = max(m0_ref["e_tot"], 1e-12)

    frames: list[dict[str, Any]] = []
    ke_rel_e0_errs: list[float] = []
    pe_rel_e0_errs: list[float] = []
    etot_rel_errs: list[float] = []
    ke_rel_self_errs: list[float] = []
    pe_rel_self_errs: list[float] = []
    x_p99_errs: list[float] = []
    z_p95_errs: list[float] = []
    profile_rmses: list[float] = []

    for frame in range(1, n_frames + 1):
        s_ref = ref.step_frame()
        s_wp = ws.step_frame()
        pos_r, vel_r = ref.get_render_particles()
        pos_w, vel_w = ws.get_render_particles()

        mr = _frame_energy_and_surface(
            pos_r, vel_r, rho=p.rho, dx=p.dx, ppc=ppc, g_mag=g_mag, nx=n
        )
        mw = _frame_energy_and_surface(
            pos_w, vel_w, rho=p.rho, dx=p.dx, ppc=ppc, g_mag=g_mag, nx=n
        )

        etot_rel = abs(mw["e_tot"] - mr["e_tot"]) / max(mr["e_tot"], 1e-12)
        ke_rel_e0 = abs(mw["ke"] - mr["ke"]) / e0
        pe_rel_e0 = abs(mw["pe"] - mr["pe"]) / e0
        ke_rel_self = (
            abs(mw["ke"] - mr["ke"]) / mr["ke"] if mr["ke"] > 1e-6 * e0 else 0.0
        )
        pe_rel_self = abs(mw["pe"] - mr["pe"]) / max(mr["pe"], 1e-12)
        x_p99_err = abs(mw["x_p99"] - mr["x_p99"])
        z_p95_err = abs(mw["z_p95"] - mr["z_p95"])
        prof_rmse = float(
            np.sqrt(np.mean((mw["height_profile"] - mr["height_profile"]) ** 2))
        )

        etot_rel_errs.append(etot_rel)
        ke_rel_e0_errs.append(ke_rel_e0)
        pe_rel_e0_errs.append(pe_rel_e0)
        ke_rel_self_errs.append(ke_rel_self)
        pe_rel_self_errs.append(pe_rel_self)
        x_p99_errs.append(x_p99_err)
        z_p95_errs.append(z_p95_err)
        profile_rmses.append(prof_rmse)

        frames.append({
            "frame": frame,
            "time_s": float(ref.time),
            "ref_steps": int(s_ref.steps),
            "warp_steps": int(s_wp.steps),
            "ref_ke": mr["ke"],
            "warp_ke": mw["ke"],
            "ref_pe": mr["pe"],
            "warp_pe": mw["pe"],
            "ref_e_tot": mr["e_tot"],
            "warp_e_tot": mw["e_tot"],
            "e_tot_rel_err_pct": 100.0 * etot_rel,
            "ke_rel_e0_err_pct": 100.0 * ke_rel_e0,
            "ke_rel_self_err_pct": 100.0 * ke_rel_self,
            "pe_rel_self_err_pct": 100.0 * pe_rel_self,
            "ref_x_p99": mr["x_p99"],
            "warp_x_p99": mw["x_p99"],
            "ref_z_p95": mr["z_p95"],
            "warp_z_p95": mw["z_p95"],
            "height_profile_rmse_dx": prof_rmse / p.dx,
        })

    max_etot_pct = 100.0 * max(etot_rel_errs)
    mean_etot_pct = 100.0 * float(np.mean(etot_rel_errs))
    max_ke_e0_pct = 100.0 * max(ke_rel_e0_errs)
    max_ke_self_pct = 100.0 * max(ke_rel_self_errs)
    max_pe_self_pct = 100.0 * max(pe_rel_self_errs)
    max_x_p99_dx = max(x_p99_errs) / p.dx
    max_z_p95_dx = max(z_p95_errs) / p.dx
    max_prof_rmse_dx = max(profile_rmses) / p.dx

    passed = (
        max_etot_pct <= 2.0
        and max_ke_e0_pct <= 2.0
        and max_pe_self_pct <= 2.0
        and max_ke_self_pct <= 2.0
    )
    return {
        "gate": "gate_a_32_dam_break_parity",
        "passed": bool(passed),
        "threshold_pct": 2.0,
        "resolution": [n, n, n],
        "n_frames": int(n_frames),
        "n_particles": int(pos0.shape[0]),
        "cfl_target": float(cfl_target),
        "pcg_tol": float(pcg_tol),
        "warp_device": dev,
        "ref_backend": ref.be.name,
        "initial_total_energy": e0,
        "max_e_tot_rel_err_pct": max_etot_pct,
        "mean_e_tot_rel_err_pct": mean_etot_pct,
        "max_ke_rel_e0_err_pct": max_ke_e0_pct,
        "max_ke_rel_self_err_pct": max_ke_self_pct,
        "max_pe_rel_self_err_pct": max_pe_self_pct,
        "max_front_x_p99_err_dx": max_x_p99_dx,
        "max_surface_z_p95_err_dx": max_z_p95_dx,
        "max_height_profile_rmse_dx": max_prof_rmse_dx,
        "frames": frames,
    }


# ============================================================ Gate (b) helpers


def _rel_err(ad: float, fd: float, floor: float = 1e-6) -> float:
    return abs(ad - fd) / max(abs(ad), abs(fd), floor)


def _weighted_sum_loss(arrays: list[wp.array], weights: list[np.ndarray]) -> float:
    total = 0.0
    for arr, w in zip(arrays, weights):
        total += float(np.sum(arr.numpy().astype(np.float64) * w.astype(np.float64)))
    return total


def _set_output_grads(arrays: list[wp.array], weights: list[np.ndarray], device: str) -> None:
    for arr, w in zip(arrays, weights):
        arr.grad = wp.array(w.astype(np.float32), dtype=arr.dtype, device=device)


def _check_directional_and_coords(
    eval_loss,
    base_inputs: dict[str, np.ndarray],
    ad_grads: dict[str, np.ndarray],
    eps_by_name: dict[str, float],
    rng: np.random.Generator,
    *,
    eps_dir_by_name: dict[str, float] | None = None,
    n_coords_per_input: int = 8,
    n_rademacher_dirs: int = 2,
    dir_mask_by_name: dict[str, np.ndarray] | None = None,
) -> dict[str, Any]:
    """Compare AD gradients against central finite differences (directional & coord).

    Uses L_inf-scaled perturbation directions (gradient-aligned + independent
    Rademacher {-1, +1} probes) so every perturbed element moves by O(eps)
    rather than shrinking by 1/sqrt(N) into float32 roundoff, plus coordinate
    checks on top-sensitivity active DOFs.
    """
    per_input: dict[str, Any] = {}
    max_rel = 0.0
    max_dir_rel = 0.0
    max_coord_l2_rel = 0.0
    all_finite = True

    for name, grad in ad_grads.items():
        if not bool(np.all(np.isfinite(grad))):
            all_finite = False
        g64 = grad.astype(np.float64)
        flat_g = g64.ravel()
        base = base_inputs[name]
        eps_coord = float(eps_by_name[name])
        eps_dir = float(
            eps_dir_by_name[name]
            if (eps_dir_by_name is not None and name in eps_dir_by_name)
            else eps_coord
        )
        g_norm = float(np.linalg.norm(flat_g))
        g_max = max(float(np.max(np.abs(flat_g))), 1e-12)
        d_mask = None if dir_mask_by_name is None else dir_mask_by_name.get(name)

        # 1. Directional checks: full-array gradient-aligned + Rademacher probes.
        dirs: list[np.ndarray] = [g64 / g_max]
        attempts = 0
        while len(dirs) < 1 + n_rademacher_dirs and attempts < 20:
            attempts += 1
            d = rng.choice([-1.0, 1.0], size=base.shape)
            if d_mask is not None:
                d = d * d_mask
            d_norm = float(np.linalg.norm(d))
            if d_norm == 0.0:
                break
            # Avoid accidental near-orthogonal draws in float32 cancellation regime.
            align = abs(float(np.sum(g64 * d))) / max(g_norm * d_norm, 1e-12)
            if align >= 0.05 or attempts >= 15:
                dirs.append(d)

        dir_rels: list[float] = []
        for d in dirs:
            p_plus = dict(base_inputs)
            p_minus = dict(base_inputs)
            p_plus[name] = (base.astype(np.float64) + eps_dir * d).astype(np.float32)
            p_minus[name] = (base.astype(np.float64) - eps_dir * d).astype(np.float32)
            actual_diff = (
                p_plus[name].astype(np.float64) - p_minus[name].astype(np.float64)
            )
            l_plus = eval_loss(p_plus)
            l_minus = eval_loss(p_minus)
            fd_val = l_plus - l_minus
            ad_val = float(np.sum(g64 * actual_diff))
            rel = _rel_err(ad_val, fd_val, floor=1e-7 * max(abs(l_plus), 1.0))
            dir_rels.append(rel)
            max_rel = max(max_rel, rel)
            max_dir_rel = max(max_dir_rel, rel)

        # 2. Coordinate checks on top-sensitivity active DOFs (|g_i| >= 5% of max).
        abs_g = np.abs(flat_g)
        if d_mask is not None:
            eligible = np.nonzero((abs_g >= 0.05 * g_max) & (d_mask.ravel() > 0.0))[0]
        else:
            eligible = np.nonzero(abs_g >= 0.05 * g_max)[0]
        if eligible.size == 0:
            chosen = np.arange(min(n_coords_per_input, flat_g.size))
        else:
            top_k = eligible[np.argsort(abs_g[eligible])[::-1][: min(4, eligible.size)]]
            rem = np.setdiff1d(eligible, top_k)
            extra = (
                rng.choice(
                    rem,
                    size=min(n_coords_per_input - top_k.size, rem.size),
                    replace=False,
                )
                if rem.size > 0 and n_coords_per_input > top_k.size
                else np.array([], dtype=np.int64)
            )
            chosen = np.concatenate([top_k, extra])

        ad_vec = []
        fd_vec = []
        coord_rels = []
        for idx in chosen:
            p_plus = {k: v.copy() for k, v in base_inputs.items()}
            p_minus = {k: v.copy() for k, v in base_inputs.items()}
            p_plus[name].ravel()[idx] = np.float32(float(base.ravel()[idx]) + eps_coord)
            p_minus[name].ravel()[idx] = np.float32(float(base.ravel()[idx]) - eps_coord)
            actual_h = float(p_plus[name].ravel()[idx]) - float(p_minus[name].ravel()[idx])
            if actual_h == 0.0:
                continue
            l_plus = eval_loss(p_plus)
            l_minus = eval_loss(p_minus)
            fd_c = (l_plus - l_minus) / actual_h
            ad_c = float(flat_g[idx])
            ad_vec.append(ad_c)
            fd_vec.append(fd_c)
            rel = _rel_err(ad_c, fd_c, floor=1e-4 * g_max)
            coord_rels.append(rel)
            max_rel = max(max_rel, rel)

        ad_arr = np.asarray(ad_vec, dtype=np.float64)
        fd_arr = np.asarray(fd_vec, dtype=np.float64)
        coord_l2_rel = (
            float(np.linalg.norm(ad_arr - fd_arr) / max(np.linalg.norm(fd_arr), 1e-12))
            if ad_arr.size > 0
            else 0.0
        )
        max_coord_l2_rel = max(max_coord_l2_rel, coord_l2_rel)

        per_input[name] = {
            "grad_norm": g_norm,
            "all_finite": bool(np.all(np.isfinite(grad))),
            "eps_dir": eps_dir,
            "eps_coord": eps_coord,
            "directional_max_rel_err": max(dir_rels, default=0.0),
            "coord_l2_rel_err": coord_l2_rel,
            "coord_median_rel_err": float(np.median(coord_rels)) if coord_rels else 0.0,
            "coord_max_rel_err": max(coord_rels, default=0.0),
            "coord_checked": len(coord_rels),
        }

    return {
        "all_finite": all_finite,
        "max_rel_err": max_rel,
        "max_dir_rel_err": max_dir_rel,
        "max_coord_l2_rel_err": max_coord_l2_rel,
        "per_input": per_input,
    }


def _gradcheck_p2g(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    nx = ny = nz = 8
    dx = 1.0 / nx
    cfg = WarpConfig(
        resolution=(nx, ny, nz), dx=dx, particles_per_cell=8,
        st_enabled=True, jitter_strength=0.8, adaptive_gamma=True,
        exact_temporal_norm=True, eta_phi=0.5,
    )
    dt_prev = 0.02
    # Seed a dense 3x3x3 particle block (216 particles) so every occupied face
    # is multi-particle sampled (no isolated-particle validity-mask flip) while
    # keeping particle positions away from half-cell empty-face edges.
    p_ref = Params(resolution=(nx, ny, nz), dx=dx, particles_per_cell=8, seed=11)
    s_seed = STFLIPSolver(p_ref, "cpu")
    mask = np.zeros((nx, ny, nz), dtype=bool)
    mask[2:5, 2:5, 2:5] = True
    s_seed.add_liquid_mask(mask)
    pos0 = s_seed.be.to_numpy(s_seed.pos).copy()
    n_p = pos0.shape[0]
    vel0 = rng.uniform(-1.5, 1.5, size=(n_p, 3)).astype(np.float32)
    vel0[0] = 0.0  # R0 finding #4: exact-zero velocity guard check
    dt_r0 = rng.uniform(-0.35 * dt_prev, 0.35 * dt_prev, size=(n_p,)).astype(np.float32)
    pid0 = np.arange(n_p, dtype=np.int64)

    probe = p2g(
        ParticleState.from_numpy(pos0, vel0, dt_r0, pid0, device=dev),
        cfg, dt_prev, dev, requires_grad=False,
    )
    outs_probe = [probe.u, probe.v, probe.w, probe.u_phi, probe.v_phi, probe.w_phi, probe.c_phi]
    weights = [rng.standard_normal(a.shape).astype(np.float32) for a in outs_probe]
    # Weight only well-sampled faces/cells away from the m=eps_m validity flip
    # and the phi=1.0 saturation kink (both documented as frozen/C0 in R0).
    for idx_v, m_arr in enumerate((probe.accumulators[0], probe.accumulators[2], probe.accumulators[4])):
        m_np = m_arr.numpy()
        weights[idx_v] = np.where(m_np > 0.25, weights[idx_v], 0.0).astype(np.float32)
    for idx_phi, a in enumerate(outs_probe[3:], start=3):
        vals = a.numpy()
        weights[idx_phi] = np.where(
            (vals > 0.15) & (vals < 0.90), weights[idx_phi], 0.0
        ).astype(np.float32)

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        st = ParticleState.from_numpy(
            inp["pos"], inp["vel"], inp["dt_resid"], pid0, device=dev
        )
        res = p2g(st, cfg, dt_prev, dev, requires_grad=False)
        outs = [res.u, res.v, res.w, res.u_phi, res.v_phi, res.w_phi, res.c_phi]
        return _weighted_sum_loss(outs, weights)

    st_ad = ParticleState.from_numpy(
        pos0, vel0, dt_r0, pid0, device=dev, requires_grad=True
    )
    tape = wp.Tape()
    with tape:
        res_ad = p2g(st_ad, cfg, dt_prev, dev, requires_grad=True)
    outs_ad = [res_ad.u, res_ad.v, res_ad.w, res_ad.u_phi, res_ad.v_phi, res_ad.w_phi, res_ad.c_phi]
    _set_output_grads(outs_ad, weights, dev)
    tape.backward()

    ad_grads = {
        "pos": st_ad.pos.grad.numpy().copy(),
        "vel": st_ad.vel.grad.numpy().copy(),
        "dt_resid": st_ad.dt_resid.grad.numpy().copy(),
    }
    report = _check_directional_and_coords(
        eval_loss,
        {"pos": pos0, "vel": vel0, "dt_resid": dt_r0},
        ad_grads,
        {"pos": 2e-4, "vel": 2e-3, "dt_resid": 5e-5},
        rng,
    )
    report["zero_vel_guard_finite"] = bool(np.all(np.isfinite(ad_grads["vel"][0])))
    return report


def _gradcheck_projection_ift(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    nx = ny = nz = 8
    cfg = WarpConfig(
        resolution=(nx, ny, nz), dx=1.0 / nx,
        pcg_tol=1e-6, adj_pcg_tol=1e-6, pcg_max_iter=600, adj_pcg_max_iter=600,
        check_every=1,
    )
    active_np = np.zeros((nx, ny, nz), dtype=np.int32)
    active_np[1:6, 1:6, 1:5] = 1
    active_wp = wp.array(active_np, dtype=wp.int32, device=dev)

    rhs0 = (rng.standard_normal((nx, ny, nz)) * active_np).astype(np.float32)
    kx0 = np.zeros((nx + 1, ny, nz), dtype=np.float32)
    ky0 = np.zeros((nx, ny + 1, nz), dtype=np.float32)
    kz0 = np.zeros((nx, ny, nz + 1), dtype=np.float32)
    kx0[1:-1] = rng.uniform(0.5, 2.0, size=(nx - 1, ny, nz)).astype(np.float32)
    ky0[:, 1:-1] = rng.uniform(0.5, 2.0, size=(nx, ny - 1, nz)).astype(np.float32)
    kz0[:, :, 1:-1] = rng.uniform(0.5, 2.0, size=(nx, ny, nz - 1)).astype(np.float32)
    w_p = (rng.standard_normal((nx, ny, nz)) * active_np).astype(np.float32)

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        p_out, _, _, _ = pressure_solve_ift(
            wp.array(inp["rhs"], dtype=wp.float32, device=dev),
            wp.array(inp["kx2"], dtype=wp.float32, device=dev),
            wp.array(inp["ky2"], dtype=wp.float32, device=dev),
            wp.array(inp["kz2"], dtype=wp.float32, device=dev),
            active_wp, cfg, dev,
        )
        return _weighted_sum_loss([p_out], [w_p])

    rhs_wp = wp.array(rhs0, dtype=wp.float32, device=dev, requires_grad=True)
    kx_wp = wp.array(kx0, dtype=wp.float32, device=dev, requires_grad=True)
    ky_wp = wp.array(ky0, dtype=wp.float32, device=dev, requires_grad=True)
    kz_wp = wp.array(kz0, dtype=wp.float32, device=dev, requires_grad=True)

    adj_diag: list[tuple[int, float]] = []
    tape = wp.Tape()
    with tape:
        p_wp, _, fwd_iters, fwd_rel = pressure_solve_ift(
            rhs_wp, kx_wp, ky_wp, kz_wp, active_wp, cfg, dev,
            tape=tape, adj_diag_out=adj_diag,
        )
    p_wp.grad = wp.array(w_p, dtype=wp.float32, device=dev)
    tape.backward()

    ad_grads = {
        "rhs": rhs_wp.grad.numpy().copy(),
        "kx2": kx_wp.grad.numpy().copy(),
        "ky2": ky_wp.grad.numpy().copy(),
        "kz2": kz_wp.grad.numpy().copy(),
    }
    report = _check_directional_and_coords(
        eval_loss,
        {"rhs": rhs0, "kx2": kx0, "ky2": ky0, "kz2": kz0},
        ad_grads,
        {"rhs": 5e-3, "kx2": 3e-3, "ky2": 3e-3, "kz2": 3e-3},
        rng,
    )
    report["fwd_pcg_iters"] = fwd_iters
    report["fwd_pcg_rel_res"] = fwd_rel
    report["adj_pcg_iters"] = adj_diag[0][0] if adj_diag else 0
    report["adj_pcg_rel_res"] = adj_diag[0][1] if adj_diag else 0.0
    return report


def _gradcheck_extrapolate(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    nx = ny = nz = 8
    cfg = WarpConfig(resolution=(nx, ny, nz), dx=1.0 / nx)
    u0 = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    v0 = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    w0 = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    uo0 = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    vo0 = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    wo0 = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    u_val = np.zeros((nx + 1, ny, nz), dtype=np.int32)
    v_val = np.zeros((nx, ny + 1, nz), dtype=np.int32)
    w_val = np.zeros((nx, ny, nz + 1), dtype=np.int32)
    u_val[2:6, 2:6, 2:6] = 1
    v_val[2:6, 2:6, 2:6] = 1
    w_val[2:6, 2:6, 2:6] = 1
    u_val_wp = wp.array(u_val, dtype=wp.int32, device=dev)
    v_val_wp = wp.array(v_val, dtype=wp.int32, device=dev)
    w_val_wp = wp.array(w_val, dtype=wp.int32, device=dev)

    weights = [rng.standard_normal(a.shape).astype(np.float32)
               for a in (u0, v0, w0, uo0, vo0, wo0)]

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        ue, ve, we, uoe, voe, woe, _ = extrapolate_valid_faces(
            wp.array(inp["u"], dtype=wp.float32, device=dev),
            wp.array(inp["v"], dtype=wp.float32, device=dev),
            wp.array(inp["w"], dtype=wp.float32, device=dev),
            wp.array(inp["u_old"], dtype=wp.float32, device=dev),
            wp.array(inp["v_old"], dtype=wp.float32, device=dev),
            wp.array(inp["w_old"], dtype=wp.float32, device=dev),
            u_val_wp, v_val_wp, w_val_wp, cfg, dev, layers=3, requires_grad=False,
        )
        return _weighted_sum_loss([ue, ve, we, uoe, voe, woe], weights)

    arrs = {
        k: wp.array(v, dtype=wp.float32, device=dev, requires_grad=True)
        for k, v in (("u", u0), ("v", v0), ("w", w0),
                     ("u_old", uo0), ("v_old", vo0), ("w_old", wo0))
    }
    tape = wp.Tape()
    with tape:
        ue, ve, we, uoe, voe, woe, _keep = extrapolate_valid_faces(
            arrs["u"], arrs["v"], arrs["w"],
            arrs["u_old"], arrs["v_old"], arrs["w_old"],
            u_val_wp, v_val_wp, w_val_wp, cfg, dev, layers=3, requires_grad=True,
        )
    _set_output_grads([ue, ve, we, uoe, voe, woe], weights, dev)
    tape.backward()

    return _check_directional_and_coords(
        eval_loss,
        {"u": u0, "v": v0, "w": w0, "u_old": uo0, "v_old": vo0, "w_old": wo0},
        {k: a.grad.numpy().copy() for k, a in arrs.items()},
        {"u": 5e-3, "v": 5e-3, "w": 5e-3, "u_old": 5e-3, "v_old": 5e-3, "w_old": 5e-3},
        rng,
    )


def _gradcheck_g2p(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    nx = ny = nz = 8
    cfg = WarpConfig(resolution=(nx, ny, nz), dx=1.0 / nx, flip_blend=0.95)
    n_p = 48
    pos0 = rng.uniform(0.15, 0.85, size=(n_p, 3)).astype(np.float32)
    vel0 = rng.standard_normal((n_p, 3)).astype(np.float32)
    u0 = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    v0 = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    w0 = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    uo0 = rng.standard_normal((nx + 1, ny, nz)).astype(np.float32)
    vo0 = rng.standard_normal((nx, ny + 1, nz)).astype(np.float32)
    wo0 = rng.standard_normal((nx, ny, nz + 1)).astype(np.float32)
    w_out = rng.standard_normal((n_p, 3)).astype(np.float32)

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        vn = g2p(
            wp.array(inp["pos"], dtype=wp.vec3f, device=dev),
            wp.array(inp["vel"], dtype=wp.vec3f, device=dev),
            wp.array(inp["u"], dtype=wp.float32, device=dev),
            wp.array(inp["v"], dtype=wp.float32, device=dev),
            wp.array(inp["w"], dtype=wp.float32, device=dev),
            wp.array(inp["u_old"], dtype=wp.float32, device=dev),
            wp.array(inp["v_old"], dtype=wp.float32, device=dev),
            wp.array(inp["w_old"], dtype=wp.float32, device=dev),
            cfg, dev, requires_grad=False,
        )
        return _weighted_sum_loss([vn], [w_out])

    pos_wp = wp.array(pos0, dtype=wp.vec3f, device=dev, requires_grad=True)
    vel_wp = wp.array(vel0, dtype=wp.vec3f, device=dev, requires_grad=True)
    u_wp = wp.array(u0, dtype=wp.float32, device=dev, requires_grad=True)
    v_wp = wp.array(v0, dtype=wp.float32, device=dev, requires_grad=True)
    w_wp = wp.array(w0, dtype=wp.float32, device=dev, requires_grad=True)
    uo_wp = wp.array(uo0, dtype=wp.float32, device=dev, requires_grad=True)
    vo_wp = wp.array(vo0, dtype=wp.float32, device=dev, requires_grad=True)
    wo_wp = wp.array(wo0, dtype=wp.float32, device=dev, requires_grad=True)

    tape = wp.Tape()
    with tape:
        vn_wp = g2p(pos_wp, vel_wp, u_wp, v_wp, w_wp, uo_wp, vo_wp, wo_wp,
                    cfg, dev, requires_grad=True)
    vn_wp.grad = wp.array(w_out, dtype=wp.vec3f, device=dev)
    tape.backward()

    return _check_directional_and_coords(
        eval_loss,
        {"pos": pos0, "vel": vel0, "u": u0, "v": v0, "w": w0,
         "u_old": uo0, "v_old": vo0, "w_old": wo0},
        {
            "pos": pos_wp.grad.numpy().copy(),
            "vel": vel_wp.grad.numpy().copy(),
            "u": u_wp.grad.numpy().copy(),
            "v": v_wp.grad.numpy().copy(),
            "w": w_wp.grad.numpy().copy(),
            "u_old": uo_wp.grad.numpy().copy(),
            "v_old": vo_wp.grad.numpy().copy(),
            "w_old": wo_wp.grad.numpy().copy(),
        },
        {"pos": 2e-4, "vel": 5e-3, "u": 5e-3, "v": 5e-3, "w": 5e-3,
         "u_old": 5e-3, "v_old": 5e-3, "w_old": 5e-3},
        rng,
    )


def _gradcheck_jitter(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    cfg = WarpConfig(
        resolution=(8, 8, 8), dx=0.125,
        st_enabled=True, jitter_strength=0.9, adaptive_gamma=True,
    )
    dt = 0.02
    n_p = 48
    vel0 = rng.uniform(-2.5, 2.5, size=(n_p, 3)).astype(np.float32)
    vel0[0] = 0.0  # R0 finding #4: exact-zero velocity guard check
    dt_r0 = rng.uniform(-0.3 * dt, 0.3 * dt, size=(n_p,)).astype(np.float32)
    pid0 = np.arange(n_p, dtype=np.int64)
    xi_wp = compute_sobol_owen_xi(
        wp.array(pid0, dtype=wp.int64, device=dev), 3, 7, dev
    )
    w_act = rng.standard_normal((n_p,)).astype(np.float32)
    w_res = rng.standard_normal((n_p,)).astype(np.float32)

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        da, dr = update_temporal_jitter(
            wp.array(inp["vel"], dtype=wp.vec3f, device=dev),
            wp.array(inp["dt_resid"], dtype=wp.float32, device=dev),
            xi_wp, cfg, dt, dev, requires_grad=False,
        )
        return _weighted_sum_loss([da, dr], [w_act, w_res])

    vel_wp = wp.array(vel0, dtype=wp.vec3f, device=dev, requires_grad=True)
    dr_wp = wp.array(dt_r0, dtype=wp.float32, device=dev, requires_grad=True)
    tape = wp.Tape()
    with tape:
        da_wp, drn_wp = update_temporal_jitter(
            vel_wp, dr_wp, xi_wp, cfg, dt, dev, requires_grad=True
        )
    _set_output_grads([da_wp, drn_wp], [w_act, w_res], dev)
    tape.backward()

    ad_vel = vel_wp.grad.numpy().copy()
    report = _check_directional_and_coords(
        eval_loss,
        {"vel": vel0, "dt_resid": dt_r0},
        {"vel": ad_vel, "dt_resid": dr_wp.grad.numpy().copy()},
        {"vel": 2e-3, "dt_resid": 5e-5},
        rng,
    )
    report["zero_vel_guard_finite"] = bool(np.all(np.isfinite(ad_vel[0])))
    return report


def _gradcheck_rk3_advect(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    nx = ny = nz = 8
    dx = 1.0 / nx
    cfg = WarpConfig(resolution=(nx, ny, nz), dx=dx, cfl_local=1.0)
    n_p = 48
    pos0 = rng.uniform(0.25, 0.75, size=(n_p, 3)).astype(np.float32)

    # Smooth swirling 3D MAC velocity field (representative of fluid flow, without
    # white-noise cell-face slope jumps) so multi-substep RK3 (nsub >= 2) stays
    # smooth under +/- eps probes.
    xu, yu, zu = np.meshgrid(
        np.arange(nx + 1) * dx, (np.arange(ny) + 0.5) * dx, (np.arange(nz) + 0.5) * dx,
        indexing="ij",
    )
    xv, yv, zv = np.meshgrid(
        (np.arange(nx) + 0.5) * dx, np.arange(ny + 1) * dx, (np.arange(nz) + 0.5) * dx,
        indexing="ij",
    )
    xw, yw, zw = np.meshgrid(
        (np.arange(nx) + 0.5) * dx, (np.arange(ny) + 0.5) * dx, np.arange(nz + 1) * dx,
        indexing="ij",
    )
    u0 = (0.9 * np.sin(np.pi * xu) * np.cos(np.pi * yu) * np.cos(0.5 * np.pi * zu)).astype(np.float32)
    v0 = (-0.9 * np.cos(np.pi * xv) * np.sin(np.pi * yv) * np.cos(0.5 * np.pi * zv)).astype(np.float32)
    w0 = (0.7 * np.sin(np.pi * xw) * np.sin(np.pi * yw) * np.sin(np.pi * zw)).astype(np.float32)
    dt_act0 = rng.uniform(0.10, 0.22, size=(n_p,)).astype(np.float32)
    w_out = rng.standard_normal((n_p, 3)).astype(np.float32)

    # Freeze nsub at forward values (R0: nsub is DISCRETE-FREEZE).
    _, keep0 = advect_rk3(
        wp.array(pos0, dtype=wp.vec3f, device=dev),
        wp.array(u0, dtype=wp.float32, device=dev),
        wp.array(v0, dtype=wp.float32, device=dev),
        wp.array(w0, dtype=wp.float32, device=dev),
        wp.array(dt_act0, dtype=wp.float32, device=dev),
        cfg, dev, requires_grad=True,
    )
    nsub_frozen = keep0[0]
    max_n_frozen = int(np.max(nsub_frozen.numpy()))

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        pn, _ = advect_rk3(
            wp.array(inp["pos"], dtype=wp.vec3f, device=dev),
            wp.array(inp["u"], dtype=wp.float32, device=dev),
            wp.array(inp["v"], dtype=wp.float32, device=dev),
            wp.array(inp["w"], dtype=wp.float32, device=dev),
            wp.array(inp["dt_act"], dtype=wp.float32, device=dev),
            cfg, dev, requires_grad=False,
            nsub_override=nsub_frozen, max_n_override=max_n_frozen,
        )
        return _weighted_sum_loss([pn], [w_out])

    pos_wp = wp.array(pos0, dtype=wp.vec3f, device=dev, requires_grad=True)
    u_wp = wp.array(u0, dtype=wp.float32, device=dev, requires_grad=True)
    v_wp = wp.array(v0, dtype=wp.float32, device=dev, requires_grad=True)
    w_wp = wp.array(w0, dtype=wp.float32, device=dev, requires_grad=True)
    dt_wp = wp.array(dt_act0, dtype=wp.float32, device=dev, requires_grad=True)

    tape = wp.Tape()
    with tape:
        pn_wp, _keep = advect_rk3(
            pos_wp, u_wp, v_wp, w_wp, dt_wp, cfg, dev, requires_grad=True,
            nsub_override=nsub_frozen, max_n_override=max_n_frozen,
        )
    pn_wp.grad = wp.array(w_out, dtype=wp.vec3f, device=dev)
    tape.backward()

    report = _check_directional_and_coords(
        eval_loss,
        {"pos": pos0, "u": u0, "v": v0, "w": w0, "dt_act": dt_act0},
        {
            "pos": pos_wp.grad.numpy().copy(),
            "u": u_wp.grad.numpy().copy(),
            "v": v_wp.grad.numpy().copy(),
            "w": w_wp.grad.numpy().copy(),
            "dt_act": dt_wp.grad.numpy().copy(),
        },
        {"pos": 2e-4, "u": 3e-3, "v": 3e-3, "w": 3e-3, "dt_act": 5e-4},
        rng,
    )
    report["max_rk3_substeps"] = max_n_frozen
    return report


def _gradcheck_4step_unroll(dev: str, rng: np.random.Generator) -> dict[str, Any]:
    """Full 4-step differentiable ST-FLIP unroll gradcheck (pos, vel, dt_resid).

    Tests the complete 4-step chained tape (P2G with W_T & mu(gamma) ->
    gravity -> Jacobi-CG IFT projection -> extrapolation -> FLIP G2P ->
    temporal jitter & dt_resid carryover -> RK3 advection) against central
    finite differences, tracking both active-cell and valid-face topology flips
    per R0 finding #3.
    """
    nx = ny = nz = 8
    dx = 1.0 / nx
    cfg = WarpConfig(
        resolution=(nx, ny, nz),
        dx=dx,
        gravity=(0.0, 0.0, -9.81),
        cfl_target=2.0,
        particles_per_cell=8,
        flip_blend=0.95,
        st_enabled=True,
        jitter_strength=0.8,
        adaptive_gamma=True,
        exact_temporal_norm=True,
        pcg_tol=1e-6,
        adj_pcg_tol=1e-6,
        pcg_max_iter=600,
        adj_pcg_max_iter=600,
        check_every=1,
        seed=7,
    )
    solver = WarpSTFLIPSolver(cfg, device=dev)

    p_ref = Params(resolution=(nx, ny, nz), dx=dx, particles_per_cell=8, seed=7)
    s_seed = STFLIPSolver(p_ref, "cpu")
    mask = np.zeros((nx, ny, nz), dtype=bool)
    mask[2:5, 2:5, 2:5] = True
    s_seed.add_liquid_mask(mask, velocity=(0.5, -0.3, -0.4))
    pos0 = s_seed.be.to_numpy(s_seed.pos).copy()
    vel0 = s_seed.be.to_numpy(s_seed.vel).copy()
    vel0 += (0.2 * rng.standard_normal(vel0.shape)).astype(np.float32)
    dt_schedule = [0.008, 0.008, 0.008, 0.008]
    dt_prev_init = 0.008
    dt_r0 = rng.uniform(
        -0.25 * dt_prev_init, 0.25 * dt_prev_init, size=(pos0.shape[0],)
    ).astype(np.float32)
    pid0 = s_seed.be.to_numpy(s_seed.particle_id).copy()

    n_p = pos0.shape[0]
    w_pos = rng.standard_normal((n_p, 3)).astype(np.float32)
    w_vel = rng.standard_normal((n_p, 3)).astype(np.float32)
    w_dtr = (rng.standard_normal((n_p,)) * 10.0).astype(np.float32)

    # Record reference discrete topology masks across all 4 steps.
    ref_masks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    probe_cur = ParticleState.from_numpy(pos0, vel0, dt_r0, pid0, device=dev)
    dtp0 = dt_prev_init
    for step_idx, dt in enumerate(dt_schedule):
        pr = p2g(probe_cur, cfg, dtp0, dev, requires_grad=False)
        ref_masks.append((
            pr.active.numpy(),
            pr.u_valid.numpy(),
            pr.v_valid.numpy(),
            pr.w_valid.numpy(),
        ))
        probe_cur, _, _, _ = solver.step_substep(
            probe_cur, dt, dtp0, substep_index=step_idx, requires_grad=False
        )
        dtp0 = dt

    flip_counts = [0, 0, 0, 0]  # active, u_valid, v_valid, w_valid

    def eval_loss(inp: dict[str, np.ndarray]) -> float:
        cur = ParticleState.from_numpy(
            inp["pos"], inp["vel"], inp["dt_resid"], pid0,
            device=dev, requires_grad=False,
        )
        dt_prev = dt_prev_init
        for step_idx, dt in enumerate(dt_schedule):
            pr = p2g(cur, cfg, dt_prev, dev, requires_grad=False)
            r_act, r_uv, r_vv, r_wv = ref_masks[step_idx]
            flip_counts[0] += int(np.sum(pr.active.numpy() != r_act))
            flip_counts[1] += int(np.sum(pr.u_valid.numpy() != r_uv))
            flip_counts[2] += int(np.sum(pr.v_valid.numpy() != r_vv))
            flip_counts[3] += int(np.sum(pr.w_valid.numpy() != r_wv))
            cur, _, _, _ = solver.step_substep(
                cur, dt, dt_prev, substep_index=step_idx, requires_grad=False
            )
            dt_prev = dt
        return _weighted_sum_loss(
            [cur.pos, cur.vel, cur.dt_resid], [w_pos, w_vel, w_dtr]
        )

    st_ad = ParticleState.from_numpy(
        pos0, vel0, dt_r0, pid0, device=dev, requires_grad=True
    )
    tape = wp.Tape()
    with tape:
        final_ad, _, infos, _keep = solver.unroll_differentiable(
            st_ad, dt_schedule, dt_prev_init, tape=tape
        )
    _set_output_grads(
        [final_ad.pos, final_ad.vel, final_ad.dt_resid],
        [w_pos, w_vel, w_dtr],
        dev,
    )
    tape.backward()

    ad_grads = {
        "pos": st_ad.pos.grad.numpy().copy(),
        "vel": st_ad.vel.grad.numpy().copy(),
        "dt_resid": st_ad.dt_resid.grad.numpy().copy(),
    }

    # For Rademacher/coord probes on pos and dt_resid, restrict to particles
    # inset from the outer block edge so +/- eps does not flip free-surface
    # c_phi >= 0.5 or empty-face m > eps_m discrete masks (R0 finding #3).
    # Note: the gradient-aligned directional probe still perturbs ALL 216
    # particles (interior + free surface) simultaneously.
    lo_in = (2.0 + 0.15) * dx
    hi_in = (5.0 - 0.15) * dx
    interior_p = np.all((pos0 >= lo_in) & (pos0 <= hi_in), axis=1)
    pos_mask = np.repeat(interior_p[:, None].astype(np.float64), 3, axis=1)
    dtr_mask = interior_p.astype(np.float64)

    report = _check_directional_and_coords(
        eval_loss,
        {"pos": pos0, "vel": vel0, "dt_resid": dt_r0},
        ad_grads,
        {"pos": 2e-4, "vel": 2e-3, "dt_resid": 1e-4},
        rng,
        eps_dir_by_name={"pos": 5e-5, "vel": 5e-4, "dt_resid": 2e-5},
        n_coords_per_input=6,
        n_rademacher_dirs=2,
        dir_mask_by_name={"pos": pos_mask, "dt_resid": dtr_mask},
    )
    report["n_steps"] = len(dt_schedule)
    report["n_particles"] = int(n_p)
    report["interior_particles_for_pos_rademacher"] = int(np.sum(interior_p))
    report["dt_schedule"] = dt_schedule
    report["topology_flips"] = {
        "active": int(flip_counts[0]),
        "u_valid": int(flip_counts[1]),
        "v_valid": int(flip_counts[2]),
        "w_valid": int(flip_counts[3]),
    }
    report["fwd_pcg_iters"] = [info.pcg_iters for info in infos]
    report["fwd_pcg_rel_residuals"] = [info.pcg_rel_residual for info in infos]
    return report


def run_gate_b_gradcheck(
    *,
    device: str = "auto",
    seed: int = 123,
    tol_per_op: float = 1e-2,
    tol_unroll: float = 1e-2,
) -> dict[str, Any]:
    """Gate (b): Finite-difference gradcheck per op and through a 4-step unroll."""
    dev = resolve_device(device)
    rng = np.random.default_rng(seed)

    ops = {
        "p2g": _gradcheck_p2g(dev, rng),
        "projection_ift": _gradcheck_projection_ift(dev, rng),
        "extrapolate": _gradcheck_extrapolate(dev, rng),
        "g2p": _gradcheck_g2p(dev, rng),
        "temporal_jitter": _gradcheck_jitter(dev, rng),
        "rk3_advection": _gradcheck_rk3_advect(dev, rng),
    }
    unroll = _gradcheck_4step_unroll(dev, rng)

    per_op_max = max(v["max_rel_err"] for v in ops.values())
    unroll_dir_max = unroll["max_dir_rel_err"]
    unroll_coord_l2_max = unroll["max_coord_l2_rel_err"]
    unroll_max = unroll["max_rel_err"]
    all_finite = all(v["all_finite"] for v in ops.values()) and unroll["all_finite"]
    guards_ok = (
        ops["p2g"]["zero_vel_guard_finite"]
        and ops["temporal_jitter"]["zero_vel_guard_finite"]
    )
    passed = (
        all_finite
        and guards_ok
        and per_op_max <= tol_per_op
        and unroll_dir_max <= tol_unroll
        and unroll_coord_l2_max <= tol_unroll
    )
    return {
        "gate": "gate_b_finite_difference_gradcheck",
        "passed": bool(passed),
        "device": dev,
        "dtype": "float32",
        "tol_per_op": float(tol_per_op),
        "tol_unroll": float(tol_unroll),
        "all_finite": bool(all_finite),
        "zero_vel_guards_finite": bool(guards_ok),
        "per_op_max_rel_err": float(per_op_max),
        "unroll_4step_dir_max_rel_err": float(unroll_dir_max),
        "unroll_4step_coord_l2_max_rel_err": float(unroll_coord_l2_max),
        "unroll_4step_max_rel_err": float(unroll_max),
        "ops": ops,
        "unroll_4step": unroll,
    }


def run_kill_check_64_timing(
    *,
    n: int = 64,
    n_warmup: int = 2,
    n_timed_steps: int = 6,
    cfl_target: float = 8.0,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    device: str = "auto",
) -> dict[str, Any]:
    """Kill check: steady-state per-step wall time at 64^3 vs ``stflip`` (kill > 5x)."""
    dev = resolve_device(device)
    has_cupy = cuda_available()
    ref_backend = "cuda" if (dev.startswith("cuda") and has_cupy) else "cpu"

    p, ref, pos0, vel0, dt_r0, pid0 = _dam_break_initial_state(
        n, cfl_target=cfl_target, ppc=8, pcg_tol=pcg_tol,
        seed=seed, ref_backend=ref_backend,
    )
    cfg = WarpConfig.from_params(p)
    ws = WarpSTFLIPSolver(cfg, device=dev)
    ws.set_particles(pos0, vel0, dt_r0, pid0, requires_grad=False)

    dt_step = 0.02

    # --- 1. Reference stflip timing ---
    for _ in range(n_warmup):
        ref._step(dt_step, FrameStats())
    ref.be.synchronize()
    ref_stats = FrameStats()
    t0 = time.perf_counter()
    for _ in range(n_timed_steps):
        ref._step(dt_step, ref_stats)
    ref.be.synchronize()
    ref_total_s = time.perf_counter() - t0
    ref_ms_per_step = 1000.0 * ref_total_s / n_timed_steps

    # --- 2. Warp forward-only timing ---
    ws.set_particles(pos0, vel0, dt_r0, pid0, requires_grad=False)
    for _ in range(n_warmup):
        ws.state, _, _, _ = ws.step_substep(
            ws.state, dt_step, ws.dt_prev, substep_index=ws.substep_index,
            requires_grad=False,
        )
        ws.dt_prev = dt_step
        ws.substep_index += 1
    ws.synchronize()
    wp_fwd_pcg = []
    t0 = time.perf_counter()
    for _ in range(n_timed_steps):
        ws.state, info, _, _ = ws.step_substep(
            ws.state, dt_step, ws.dt_prev, substep_index=ws.substep_index,
            requires_grad=False,
        )
        ws.dt_prev = dt_step
        ws.substep_index += 1
        wp_fwd_pcg.append(info.pcg_iters)
    ws.synchronize()
    wp_fwd_total_s = time.perf_counter() - t0
    wp_fwd_ms_per_step = 1000.0 * wp_fwd_total_s / n_timed_steps

    # --- 3. Warp forward + backward (full differentiable step w/ IFT adjoint) ---
    rng_bwd = np.random.default_rng(seed + 999)
    seed_vel_grad = rng_bwd.standard_normal(vel0.shape).astype(np.float32)
    seed_pos_grad = rng_bwd.standard_normal(pos0.shape).astype(np.float32)
    state_w = ParticleState.from_numpy(
        pos0, vel0, dt_r0, pid0, device=dev, requires_grad=True
    )
    for w_i in range(n_warmup):
        tape = wp.Tape()
        with tape:
            nxt, _, _, _keep = ws.step_substep(
                state_w, dt_step, dt_step, substep_index=w_i, tape=tape,
                requires_grad=True,
            )
        nxt.vel.grad = wp.array(seed_vel_grad, dtype=wp.vec3f, device=dev)
        nxt.pos.grad = wp.array(seed_pos_grad, dtype=wp.vec3f, device=dev)
        tape.backward()
        tape.reset()
        state_w = ParticleState.from_numpy(
            nxt.pos.numpy(), nxt.vel.numpy(), nxt.dt_resid.numpy(), pid0,
            device=dev, requires_grad=True,
        )
    ws.synchronize()

    bwd_times_s = []
    fwd_bwd_times_s = []
    wp_adj_pcg = []
    for t_i in range(n_timed_steps):
        state_t = ParticleState.from_numpy(
            state_w.pos.numpy(), state_w.vel.numpy(), state_w.dt_resid.numpy(),
            pid0, device=dev, requires_grad=True,
        )
        g_vel_t = wp.array(seed_vel_grad, dtype=wp.vec3f, device=dev)
        g_pos_t = wp.array(seed_pos_grad, dtype=wp.vec3f, device=dev)
        ws.synchronize()
        t_start = time.perf_counter()
        tape = wp.Tape()
        with tape:
            nxt, info_b, _, _keep = ws.step_substep(
                state_t, dt_step, dt_step, substep_index=n_warmup + t_i,
                tape=tape, requires_grad=True,
            )
        ws.synchronize()
        t_mid = time.perf_counter()
        nxt.vel.grad = g_vel_t
        nxt.pos.grad = g_pos_t
        tape.backward()
        ws.synchronize()
        t_end = time.perf_counter()
        wp_adj_pcg.append(int(info_b.adj_pcg_iters[0]) if info_b.adj_pcg_iters else 0)
        tape.reset()
        fwd_bwd_times_s.append(t_end - t_start)
        bwd_times_s.append(t_end - t_mid)
        state_w = nxt

    wp_fwd_bwd_ms = 1000.0 * float(np.mean(fwd_bwd_times_s))
    wp_bwd_only_ms = 1000.0 * float(np.mean(bwd_times_s))

    fwd_ratio = wp_fwd_ms_per_step / max(ref_ms_per_step, 1e-9)
    fwd_bwd_ratio = wp_fwd_bwd_ms / max(ref_ms_per_step, 1e-9)
    kill_triggered = (fwd_ratio > 5.0) or (fwd_bwd_ratio > 5.0)

    return {
        "check": "kill_check_64_timing",
        "passed": bool(not kill_triggered),
        "kill_threshold_ratio": 5.0,
        "resolution": [n, n, n],
        "n_particles": int(pos0.shape[0]),
        "n_warmup": int(n_warmup),
        "n_timed_steps": int(n_timed_steps),
        "dt_step": float(dt_step),
        "pcg_tol": float(pcg_tol),
        "warp_device": dev,
        "ref_backend": ref.be.name,
        "gpu_name": cuda_device_name() if has_cupy else None,
        "stflip_ms_per_step": ref_ms_per_step,
        "stflip_pcg_iters": [int(x) for x in ref_stats.pcg_iters],
        "warp_fwd_ms_per_step": wp_fwd_ms_per_step,
        "warp_fwd_pcg_iters": [int(x) for x in wp_fwd_pcg],
        "warp_adj_pcg_iters": wp_adj_pcg,
        "warp_bwd_only_ms_per_step": wp_bwd_only_ms,
        "warp_fwd_bwd_ms_per_step": wp_fwd_bwd_ms,
        "ratio_warp_fwd_to_stflip": fwd_ratio,
        "ratio_warp_fwd_bwd_to_stflip": fwd_bwd_ratio,
    }


def run_all_r1_validation(
    *,
    device: str = "auto",
    output_path: str | Path | None = None,
) -> dict[str, Any]:
    """Run Gate (a), Gate (b), and the 64^3 timing kill check and return JSON report."""
    dev = resolve_device(device)
    wp_dev = wp.get_device(dev)
    device_info = {
        "warp_version": str(wp.__version__),
        "warp_device": dev,
        "warp_device_name": str(getattr(wp_dev, "name", dev)),
        "warp_cuda_available": bool(wp.is_cuda_available()),
        "cupy_cuda_available": bool(cuda_available()),
        "cupy_device_name": cuda_device_name() if cuda_available() else None,
    }

    gate_a = run_gate_a_parity(device=dev)
    gate_b = run_gate_b_gradcheck(device=dev)
    kill_64 = run_kill_check_64_timing(device=dev)

    overall_passed = bool(
        gate_a["passed"] and gate_b["passed"] and kill_64["passed"]
    )
    report = {
        "phase": "R1",
        "overall_passed": overall_passed,
        "verdict": "GATE PASSED" if overall_passed else "GATE FAILED",
        "device_info": device_info,
        "gate_a_parity": gate_a,
        "gate_b_gradcheck": gate_b,
        "kill_check_64_timing": kill_64,
    }
    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all_r1_validation(output_path="validation/r1_diff_core.json")
    print(f"Verdict: {res['verdict']}")
    ga = res["gate_a_parity"]
    print(
        f"Gate (a) 32^3 parity: passed={ga['passed']} "
        f"max_Etot={ga['max_e_tot_rel_err_pct']:.6f}% "
        f"max_KE_self={ga['max_ke_rel_self_err_pct']:.6f}% "
        f"max_PE_self={ga['max_pe_rel_self_err_pct']:.6f}% "
        f"max_front_err={ga['max_front_x_p99_err_dx']:.6f}dx"
    )
    gb = res["gate_b_gradcheck"]
    print(
        f"Gate (b) gradcheck: passed={gb['passed']} "
        f"per_op_max={gb['per_op_max_rel_err']:.3e} "
        f"4step_unroll_max={gb['unroll_4step_max_rel_err']:.3e}"
    )
    for op_name, op_res in gb["ops"].items():
        print(
            f"  op {op_name:16s}: max_rel={op_res['max_rel_err']:.3e} "
            f"finite={op_res['all_finite']}"
        )
    u4 = gb["unroll_4step"]
    print(
        f"  op {'unroll_4step':16s}: dir_max={u4['max_dir_rel_err']:.3e} "
        f"coord_l2_max={u4['max_coord_l2_rel_err']:.3e} "
        f"coord_max={u4['max_rel_err']:.3e} "
        f"finite={u4['all_finite']} flips={u4['topology_flips']}"
    )
    kc = res["kill_check_64_timing"]
    print(
        f"Kill check 64^3: passed={kc['passed']} "
        f"stflip({kc['ref_backend']})={kc['stflip_ms_per_step']:.2f}ms "
        f"warp_fwd={kc['warp_fwd_ms_per_step']:.2f}ms ({kc['ratio_warp_fwd_to_stflip']:.3f}x) "
        f"warp_fwd+bwd={kc['warp_fwd_bwd_ms_per_step']:.2f}ms ({kc['ratio_warp_fwd_bwd_to_stflip']:.3f}x)"
    )
