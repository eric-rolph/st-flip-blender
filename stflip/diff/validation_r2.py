"""Phase R2 scientific validation: first inverse problem + CFL {1, 4, 16} study.

Implements the pre-registered R2 experiment from
``docs/design/differentiable-stflip-research-plan.md`` on the R1 Warp
differentiable ST-FLIP core (``stflip.diff.warp_core``):

- **Task:** Initial-velocity control of a 3D rectangular basin splash via
  gradient descent (Adam) through the unrolled differentiable ST-FLIP solver
  (including differentiable ``dt_resid`` render-resync per R0 finding #2 and
  frozen forward ``dt`` schedules per R0 finding #1).
- **Headline comparison across CFL ``{1, 4, 16}`` at matched physical horizon
  ``T``:**
  - (a) Control loss reduction, component target errors, and CFL-1 reference
    transfer loss across multiple Owen-scrambled Sobol jitter seeds;
  - (b) Gradient signal-to-noise ratio (pairwise cosine similarity and vector
    SNR across distinct Owen jitter seeds, across neighboring horizons
    ``T +/- dT``, and across a multi-horizon sweep);
  - (c) Gradient norm stability / conditioning, AD-vs-FD directional smoothness,
    and discrete topology-flip fractions (``active`` cells and ``u/v/w_valid``
    faces) across unrolled steps;
  - (d) Wall-clock time per optimization iteration and total time to
    convergence.

All verdicts are computed programmatically from the measured telemetry against
the pre-registered Gate and Kill criteria -- never fabricated or cherry-picked.
"""

from __future__ import annotations

import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from ..backend import cuda_available, cuda_device_name
from ..solver import Params, STFLIPSolver
from .warp_core import (
    ParticleState,
    WarpConfig,
    WarpSTFLIPSolver,
    advect_rk3,
    p2g,
    resolve_device,
)


@dataclass
class BasinSplashProblem:
    """Small 3D basin-splash initial-velocity inverse-control problem."""

    resolution: tuple[int, int, int]
    dx: float
    pool_cells_z: int
    particles_per_cell: int
    horizon: float
    pos0: np.ndarray          # (N, 3) float32
    pid0: np.ndarray          # (N,) int64
    basis_centers: np.ndarray # (K, 3) float32
    basis_sigma: float
    phi: np.ndarray           # (N, K) float32, row-normalized Gaussian weights
    theta_init: np.ndarray    # (K, 3) float64
    target_com: np.ndarray    # (3,) float64
    target_crest: float       # smooth LogSumExp(z, beta) target
    crest_beta: float
    target_zone_center: np.ndarray  # (3,) float64
    target_zone_radius: float
    target_zone_mass: float
    target_ke: float
    w_com: float = 10.0
    w_crest: float = 10.0
    w_zone: float = 20.0
    w_ke: float = 0.5
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    flip_blend: float = 0.98
    pcg_tol: float = 1e-4
    pcg_max_iter: int = 400
    seed_init: int = 0

    @property
    def n_particles(self) -> int:
        return int(self.pos0.shape[0])

    @property
    def n_basis(self) -> int:
        return int(self.phi.shape[1])

    @property
    def n_params(self) -> int:
        return int(self.theta_init.size)

    def initial_velocity(self, theta: np.ndarray) -> np.ndarray:
        th = np.asarray(theta, dtype=np.float32).reshape(self.n_basis, 3)
        return np.ascontiguousarray(self.phi @ th, dtype=np.float32)

    def make_config(
        self,
        cfl_target: float,
        *,
        horizon: float | None = None,
        seed: int = 0,
        pcg_tol: float | None = None,
        pcg_max_iter: int | None = None,
        check_every: int = 8,
    ) -> WarpConfig:
        tol = self.pcg_tol if pcg_tol is None else float(pcg_tol)
        max_it = self.pcg_max_iter if pcg_max_iter is None else int(pcg_max_iter)
        return WarpConfig(
            resolution=self.resolution,
            dx=self.dx,
            gravity=self.gravity,
            frame_dt=float(self.horizon if horizon is None else horizon),
            cfl_target=float(cfl_target),
            particles_per_cell=self.particles_per_cell,
            flip_blend=self.flip_blend,
            st_enabled=True,
            jitter_strength=1.0,
            adaptive_gamma=True,
            exact_temporal_norm=True,
            pcg_tol=tol,
            adj_pcg_tol=tol,
            pcg_max_iter=max_it,
            adj_pcg_max_iter=max_it,
            check_every=int(check_every),
            seed=int(seed),
        )


def build_basin_splash_problem(
    resolution: tuple[int, int, int] = (32, 16, 32),
    *,
    pool_fraction_z: float = 0.25,
    particles_per_cell: int = 8,
    horizon: float = 0.48,
    pcg_tol: float = 1e-4,
    seed_init: int = 0,
) -> BasinSplashProblem:
    """Build the canonical 3D basin-splash initial-velocity control problem.

    The basin starts with a quiescent liquid pool occupying the bottom
    ``pool_fraction_z`` of ``[0, 1] x [0, ny/nx] x [0, nz/nx]``.  Six smooth
    3D Gaussian velocity-impulse stations (18 continuous DOFs) initialize a
    miss-directed leftward splash at iteration 0; the inverse problem must
    steer the splash into an elevated rightward plume hitting target centroid,
    smooth crest height, elevated catch-zone mass, and specific kinetic energy
    at physical horizon ``horizon``.
    """
    nx, ny, nz = (int(resolution[0]), int(resolution[1]), int(resolution[2]))
    dx = 1.0 / float(nx)
    ly = ny * dx
    pool_cells_z = max(2, int(round(pool_fraction_z * nz)))

    p = Params(
        resolution=(nx, ny, nz),
        dx=dx,
        particles_per_cell=particles_per_cell,
        seed=seed_init,
    )
    seeder = STFLIPSolver(p, "cpu")
    mask = np.zeros((nx, ny, nz), dtype=bool)
    mask[:, :, :pool_cells_z] = True
    seeder.add_liquid_mask(mask)
    pos0 = np.ascontiguousarray(seeder.be.to_numpy(seeder.pos), dtype=np.float32)
    pid0 = np.ascontiguousarray(seeder.be.to_numpy(seeder.particle_id), dtype=np.int64)

    z_station = 0.80 * (pool_cells_z * dx)
    centers = np.array(
        [
            [0.25, 0.33 * ly, z_station],
            [0.50, 0.33 * ly, z_station],
            [0.75, 0.33 * ly, z_station],
            [0.25, 0.67 * ly, z_station],
            [0.50, 0.67 * ly, z_station],
            [0.75, 0.67 * ly, z_station],
        ],
        dtype=np.float32,
    )
    sigma = 0.14
    diff = pos0[:, None, :] - centers[None, :, :]
    phi_raw = np.exp(-0.5 * np.sum(diff * diff, axis=2) / (sigma * sigma)).astype(
        np.float32
    )
    row_max = max(float(np.max(np.sum(phi_raw, axis=1))), 1.0)
    phi = np.ascontiguousarray(phi_raw / row_max, dtype=np.float32)

    # Miss-directed initial guess: splashes leftward with moderate speed (~3.1 m/s)
    # so CFL {1, 4, 16} immediately operate in their true CFL regimes from iter 0
    # and never sit at exact-zero velocity.
    theta_init = np.array(
        [
            [-1.5, 0.1, 3.0],
            [-1.0, 0.0, 2.2],
            [-0.5, -0.1, 1.2],
            [-1.5, -0.1, 3.0],
            [-1.0, 0.0, 2.2],
            [-0.5, 0.1, 1.2],
        ],
        dtype=np.float64,
    )

    return BasinSplashProblem(
        resolution=(nx, ny, nz),
        dx=dx,
        pool_cells_z=pool_cells_z,
        particles_per_cell=particles_per_cell,
        horizon=float(horizon),
        pos0=pos0,
        pid0=pid0,
        basis_centers=centers,
        basis_sigma=sigma,
        phi=phi,
        theta_init=theta_init,
        target_com=np.array([0.60, 0.5 * ly, 0.195], dtype=np.float64),
        target_crest=0.38,
        crest_beta=5.0,
        target_zone_center=np.array([0.70, 0.5 * ly, 0.38], dtype=np.float64),
        target_zone_radius=0.16,
        target_zone_mass=0.14,
        target_ke=0.90,
        pcg_tol=float(pcg_tol),
        seed_init=int(seed_init),
    )


def evaluate_control_objective(
    pos_np: np.ndarray,
    vel_np: np.ndarray,
    problem: BasinSplashProblem,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    """Compute differentiable basin-splash terminal objective and exact (dL/dx, dL/dv)."""
    pos64 = np.asarray(pos_np, dtype=np.float64)
    vel64 = np.asarray(vel_np, dtype=np.float64)
    n_p = float(pos64.shape[0])

    # 1. Center of mass target
    com = np.mean(pos64, axis=0)
    d_com = com - problem.target_com
    l_com = problem.w_com * float(np.sum(d_com * d_com))
    g_pos = np.broadcast_to(
        (2.0 * problem.w_com / n_p) * d_com, pos64.shape
    ).copy()

    # 2. Smooth splash crest height via LogSumExp(z, beta)
    z = pos64[:, 2]
    z_max = float(np.max(z))
    beta = problem.crest_beta
    exp_z = np.exp(beta * (z - z_max))
    sum_ez = float(np.sum(exp_z))
    z_crest = z_max + math.log(sum_ez / n_p) / beta
    d_crest = z_crest - problem.target_crest
    l_crest = problem.w_crest * (d_crest * d_crest)
    g_pos[:, 2] += (2.0 * problem.w_crest * d_crest) * (exp_z / sum_ez)

    # 3. Soft elevated target catch-zone mass concentration
    dz = pos64 - problem.target_zone_center[None, :]
    r2 = np.sum(dz * dz, axis=1)
    inv_2r2 = 0.5 / (problem.target_zone_radius * problem.target_zone_radius)
    w_zone = np.exp(-r2 * inv_2r2)
    m_zone = float(np.mean(w_zone))
    d_zone = m_zone - problem.target_zone_mass
    l_zone = problem.w_zone * (d_zone * d_zone)
    g_pos += (2.0 * problem.w_zone * d_zone / n_p) * (-2.0 * inv_2r2) * (
        w_zone[:, None] * dz
    )

    # 4. Specific kinetic energy target
    ke = 0.5 * float(np.mean(np.sum(vel64 * vel64, axis=1)))
    d_ke = ke - problem.target_ke
    l_ke = problem.w_ke * (d_ke * d_ke)
    g_vel = (2.0 * problem.w_ke * d_ke / n_p) * vel64

    total = float(l_com + l_crest + l_zone + l_ke)
    metrics = {
        "loss": total,
        "l_com": float(l_com),
        "l_crest": float(l_crest),
        "l_zone": float(l_zone),
        "l_ke": float(l_ke),
        "com_x": float(com[0]),
        "com_y": float(com[1]),
        "com_z": float(com[2]),
        "com_err": float(np.linalg.norm(d_com)),
        "z_crest": float(z_crest),
        "z_p95": float(np.percentile(z, 95.0)),
        "crest_err": float(abs(d_crest)),
        "m_zone": float(m_zone),
        "zone_err": float(abs(d_zone)),
        "ke": float(ke),
        "ke_err": float(abs(d_ke)),
    }
    return total, g_pos.astype(np.float32), g_vel.astype(np.float32), metrics


def rollout_forward_loss(
    problem: BasinSplashProblem,
    theta: np.ndarray,
    cfl_target: float,
    *,
    horizon: float | None = None,
    seed: int = 0,
    device: str = "auto",
    dt_schedule: list[float] | None = None,
    dt_prev_init: float | None = None,
    pcg_tol: float | None = None,
    pcg_max_iter: int | None = None,
    check_every: int = 8,
) -> dict[str, Any]:
    """Forward-only evaluation returning loss, metrics, schedule, and realized CFL."""
    dev = resolve_device(device)
    h = float(problem.horizon if horizon is None else horizon)
    cfg = problem.make_config(
        cfl_target,
        horizon=h,
        seed=seed,
        pcg_tol=pcg_tol,
        pcg_max_iter=pcg_max_iter,
        check_every=check_every,
    )
    ws = WarpSTFLIPSolver(cfg, device=dev)
    if dt_prev_init is not None:
        ws.dt_prev = float(dt_prev_init)
    vel0 = problem.initial_velocity(theta)
    ws.set_particles(
        problem.pos0,
        vel0,
        np.zeros((problem.n_particles,), dtype=np.float32),
        problem.pid0,
        requires_grad=False,
    )
    ws.synchronize()
    t0 = time.perf_counter()
    st_f = ws.step_frame(dt_schedule=dt_schedule)
    pos_r, vel_r = ws.get_render_particles()
    ws.synchronize()
    wall_s = time.perf_counter() - t0

    loss, _, _, metrics = evaluate_control_objective(pos_r, vel_r, problem)
    cfls = st_f.particle_cfl_actual_values or [0.0]
    return {
        "loss": loss,
        "metrics": metrics,
        "dt_schedule": [float(d) for d in st_f.dt_values],
        "n_substeps": int(st_f.steps),
        "realized_cfl_mean": float(np.mean(cfls)),
        "realized_cfl_max": float(np.max(cfls)),
        "pcg_fwd_iters_mean": float(np.mean(st_f.pcg_iters)) if st_f.pcg_iters else 0.0,
        "wall_s": float(wall_s),
    }


def rollout_and_grad(
    problem: BasinSplashProblem,
    theta: np.ndarray,
    cfl_target: float,
    *,
    horizon: float | None = None,
    seed: int = 0,
    device: str = "auto",
    dt_schedule: list[float] | None = None,
    dt_prev_init: float | None = None,
    pcg_tol: float | None = None,
    pcg_max_iter: int | None = None,
    check_every: int = 8,
    solver: WarpSTFLIPSolver | None = None,
) -> dict[str, Any]:
    """Single-pass differentiable rollout + exact adjoint gradient w.r.t. ``theta``.

    When ``dt_schedule`` is ``None``, executes ST-FLIP's adaptive CFL controller
    on the fly during the forward tape pass (R0 finding #1: ``max_particle_speed``
    runs with ``record_tape=False`` and the even-subdivision ``dt`` is exact
    almost everywhere).  The terminal loss is evaluated on differentiably
    render-resynced positions ``advect_rk3(..., dt_resid)`` (R0 finding #2).
    """
    dev = resolve_device(device)
    h = float(problem.horizon if horizon is None else horizon)
    cfg = problem.make_config(
        cfl_target,
        horizon=h,
        seed=seed,
        pcg_tol=pcg_tol,
        pcg_max_iter=pcg_max_iter,
        check_every=check_every,
    )
    ws = solver if solver is not None else WarpSTFLIPSolver(cfg, device=dev)
    if solver is not None:
        ws.cfg = cfg

    vel0 = problem.initial_velocity(theta)
    st0 = ParticleState.from_numpy(
        problem.pos0,
        vel0,
        np.zeros((problem.n_particles,), dtype=np.float32),
        problem.pid0,
        device=dev,
        requires_grad=True,
    )

    dt_prev = (
        float(dt_prev_init)
        if dt_prev_init is not None
        else float(cfg.frame_dt / max(cfg.cfl_target, 1.0))
    )
    dt_used: list[float] = []
    cfl_actual: list[float] = []
    infos = []
    keep_all: list = []

    ws.synchronize()
    t0 = time.perf_counter()
    tape = wp.Tape()
    cur = st0
    grids = None
    with tape:
        if dt_schedule is not None:
            for s_idx, dt in enumerate(dt_schedule):
                dt_f = float(dt)
                cur, info, grids, keep = ws.step_substep(
                    cur,
                    dt_f,
                    dt_prev,
                    substep_index=s_idx,
                    tape=tape,
                    requires_grad=True,
                )
                keep_all.extend(keep)
                infos.append(info)
                dt_used.append(dt_f)
                vmax_after = ws.max_particle_speed(cur.vel)
                cfl_actual.append(vmax_after * dt_f / cfg.dx)
                dt_prev = dt_f
        else:
            t_rem = h
            s_idx = 0
            vmax = ws.max_particle_speed(cur.vel)
            while t_rem > 1e-9 * h:
                dt_raw = min(cfg.cfl_target * cfg.dx / max(vmax, 1e-6), t_rem)
                dt_f = t_rem / math.ceil(t_rem / dt_raw)
                cur, info, grids, keep = ws.step_substep(
                    cur,
                    dt_f,
                    dt_prev,
                    substep_index=s_idx,
                    tape=tape,
                    requires_grad=True,
                )
                keep_all.extend(keep)
                infos.append(info)
                dt_used.append(dt_f)
                dt_prev = dt_f
                s_idx += 1
                t_rem -= dt_f
                vmax = ws.max_particle_speed(cur.vel)
                cfl_actual.append(vmax * dt_f / cfg.dx)

        assert grids is not None
        pos_res, res_keep = advect_rk3(
            cur.pos,
            grids[0],
            grids[1],
            grids[2],
            cur.dt_resid,
            cfg,
            dev,
            requires_grad=True,
        )
        keep_all.extend(res_keep)

    loss, gp, gv, metrics = evaluate_control_objective(
        pos_res.numpy(), cur.vel.numpy(), problem
    )
    pos_res.grad = wp.array(gp, dtype=wp.vec3f, device=dev)
    cur.vel.grad = wp.array(gv, dtype=wp.vec3f, device=dev)
    tape.backward()
    ws.synchronize()
    wall_s = time.perf_counter() - t0

    g_vel0 = st0.vel.grad.numpy().copy()
    g_theta = (problem.phi.T @ g_vel0).astype(np.float64)
    all_finite = bool(np.all(np.isfinite(g_theta)) and math.isfinite(loss))
    grad_norm = float(np.linalg.norm(g_theta))
    adj_iters = [inf.adj_pcg_iters[0] for inf in infos if inf.adj_pcg_iters]
    fwd_iters = [inf.pcg_iters for inf in infos]
    tape.reset()

    return {
        "loss": float(loss),
        "metrics": metrics,
        "grad_theta": g_theta,
        "grad_norm": grad_norm,
        "all_finite": all_finite,
        "dt_schedule": dt_used,
        "n_substeps": len(dt_used),
        "realized_cfl_mean": float(np.mean(cfl_actual)) if cfl_actual else 0.0,
        "realized_cfl_max": float(np.max(cfl_actual)) if cfl_actual else 0.0,
        "pcg_fwd_iters_mean": float(np.mean(fwd_iters)) if fwd_iters else 0.0,
        "pcg_adj_iters_mean": float(np.mean(adj_iters)) if adj_iters else 0.0,
        "wall_s": float(wall_s),
    }


def _pairwise_cosine_stats(vecs: list[np.ndarray]) -> dict[str, float]:
    """Compute pairwise cosine similarity and vector SNR across gradient samples."""
    arr = np.stack([np.asarray(v, dtype=np.float64).ravel() for v in vecs], axis=0)
    norms = np.linalg.norm(arr, axis=1)
    cos_vals: list[float] = []
    for i in range(arr.shape[0]):
        for j in range(i + 1, arr.shape[0]):
            denom = max(float(norms[i] * norms[j]), 1e-18)
            cos_vals.append(float(np.dot(arr[i], arr[j]) / denom))

    mean_g = np.mean(arr, axis=0)
    signal = float(np.linalg.norm(mean_g))
    diffs = arr - mean_g[None, :]
    noise_rms = float(math.sqrt(float(np.mean(np.sum(diffs * diffs, axis=1)))))
    vector_snr = signal / max(noise_rms, 1e-18)
    norm_mean = float(np.mean(norms))
    norm_std = float(np.std(norms))

    return {
        "n_samples": int(arr.shape[0]),
        "n_pairs": len(cos_vals),
        "cos_mean": float(np.mean(cos_vals)) if cos_vals else 1.0,
        "cos_std": float(np.std(cos_vals)) if cos_vals else 0.0,
        "cos_min": float(np.min(cos_vals)) if cos_vals else 1.0,
        "cos_max": float(np.max(cos_vals)) if cos_vals else 1.0,
        "vector_snr": float(vector_snr),
        "grad_norm_mean": norm_mean,
        "grad_norm_std": norm_std,
        "grad_norm_cv": float(norm_std / max(norm_mean, 1e-18)),
        "grad_norm_min": float(np.min(norms)),
        "grad_norm_max": float(np.max(norms)),
    }


def run_inverse_control_optimization(
    problem: BasinSplashProblem,
    cfl_target: float,
    *,
    horizon: float | None = None,
    seed: int = 0,
    n_iters: int = 35,
    lr: float = 0.35,
    beta1: float = 0.9,
    beta2: float = 0.999,
    eps: float = 1e-8,
    grad_clip_norm: float = 50.0,
    theta_clip: float = 8.0,
    device: str = "auto",
    eval_cfl1_transfer: bool = True,
) -> dict[str, Any]:
    """Optimize initial splash velocity via Adam through the unrolled ST-FLIP solver."""
    dev = resolve_device(device)
    h = float(problem.horizon if horizon is None else horizon)
    cfg = problem.make_config(cfl_target, horizon=h, seed=seed)
    ws = WarpSTFLIPSolver(cfg, device=dev)

    theta = problem.theta_init.copy()
    m = np.zeros_like(theta)
    v = np.zeros_like(theta)

    best_loss = float("inf")
    best_iter = 0
    best_theta = theta.copy()
    best_metrics: dict[str, float] = {}

    history: list[dict[str, Any]] = []
    cum_wall_s = 0.0
    loss_initial: float | None = None
    iters_to_80pct: int | None = None
    wall_s_to_80pct: float | None = None
    iters_to_90pct: int | None = None
    wall_s_to_90pct: float | None = None
    n_clipped = 0
    all_finite = True

    for it in range(1, int(n_iters) + 1):
        res = rollout_and_grad(
            problem,
            theta,
            cfl_target,
            horizon=h,
            seed=seed,
            device=dev,
            solver=ws,
        )
        cum_wall_s += res["wall_s"]
        loss = res["loss"]
        if loss_initial is None:
            loss_initial = loss
        if loss < best_loss:
            best_loss = loss
            best_iter = it
            best_theta = theta.copy()
            best_metrics = dict(res["metrics"])

        red_frac = 1.0 - (loss / max(loss_initial, 1e-12))
        if iters_to_80pct is None and red_frac >= 0.80:
            iters_to_80pct = it
            wall_s_to_80pct = cum_wall_s
        if iters_to_90pct is None and red_frac >= 0.90:
            iters_to_90pct = it
            wall_s_to_90pct = cum_wall_s

        g = res["grad_theta"].copy()
        gn = res["grad_norm"]
        if not res["all_finite"]:
            all_finite = False
            g = np.zeros_like(g)
        clipped = False
        if gn > grad_clip_norm:
            g = g * (grad_clip_norm / gn)
            clipped = True
            n_clipped += 1

        history.append(
            {
                "iter": it,
                "loss": loss,
                "loss_reduction_pct": 100.0 * red_frac,
                "l_com": res["metrics"]["l_com"],
                "l_crest": res["metrics"]["l_crest"],
                "l_zone": res["metrics"]["l_zone"],
                "l_ke": res["metrics"]["l_ke"],
                "com_err": res["metrics"]["com_err"],
                "crest_err": res["metrics"]["crest_err"],
                "zone_err": res["metrics"]["zone_err"],
                "ke_err": res["metrics"]["ke_err"],
                "grad_norm": gn,
                "grad_clipped": clipped,
                "n_substeps": res["n_substeps"],
                "realized_cfl_mean": res["realized_cfl_mean"],
                "realized_cfl_max": res["realized_cfl_max"],
                "pcg_fwd_iters_mean": res["pcg_fwd_iters_mean"],
                "pcg_adj_iters_mean": res["pcg_adj_iters_mean"],
                "iter_wall_s": res["wall_s"],
                "cum_wall_s": cum_wall_s,
            }
        )

        # Adam update
        m = beta1 * m + (1.0 - beta1) * g
        v = beta2 * v + (1.0 - beta2) * (g * g)
        m_hat = m / (1.0 - beta1**it)
        v_hat = v / (1.0 - beta2**it)
        theta = np.clip(
            theta - lr * m_hat / (np.sqrt(v_hat) + eps),
            -theta_clip,
            theta_clip,
        )

    assert loss_initial is not None
    gnorms = np.array([h_i["grad_norm"] for h_i in history], dtype=np.float64)
    iter_times = np.array([h_i["iter_wall_s"] for h_i in history], dtype=np.float64)
    substeps = np.array([h_i["n_substeps"] for h_i in history], dtype=np.float64)
    cfl_means = np.array([h_i["realized_cfl_mean"] for h_i in history], dtype=np.float64)
    cfl_maxes = np.array([h_i["realized_cfl_max"] for h_i in history], dtype=np.float64)

    transfer_info: dict[str, Any] | None = None
    if eval_cfl1_transfer:
        tr = rollout_forward_loss(
            problem, best_theta, 1.0, horizon=h, seed=seed, device=dev
        )
        transfer_info = {
            "cfl1_ref_loss": tr["loss"],
            "cfl1_ref_metrics": tr["metrics"],
        }

    med_g = float(np.median(gnorms))
    mean_g = float(np.mean(gnorms))
    return {
        "cfl_target": float(cfl_target),
        "seed": int(seed),
        "horizon": h,
        "optimizer": {
            "name": "Adam",
            "n_iters": int(n_iters),
            "lr": float(lr),
            "beta1": float(beta1),
            "beta2": float(beta2),
            "eps": float(eps),
            "grad_clip_norm": float(grad_clip_norm),
            "theta_clip": float(theta_clip),
        },
        "loss_initial": float(loss_initial),
        "loss_best": float(best_loss),
        "loss_final": float(history[-1]["loss"]),
        "best_iter": int(best_iter),
        "loss_reduction_best_pct": 100.0 * (1.0 - best_loss / max(loss_initial, 1e-12)),
        "loss_reduction_final_pct": float(history[-1]["loss_reduction_pct"]),
        "best_metrics": best_metrics,
        "best_theta": best_theta.tolist(),
        "cfl1_transfer": transfer_info,
        "iters_to_80pct": iters_to_80pct,
        "wall_s_to_80pct": wall_s_to_80pct,
        "iters_to_90pct": iters_to_90pct,
        "wall_s_to_90pct": wall_s_to_90pct,
        "total_wall_s": float(cum_wall_s),
        "mean_iter_ms": 1000.0 * float(np.mean(iter_times)),
        "median_iter_ms": 1000.0 * float(np.median(iter_times)),
        "mean_substeps": float(np.mean(substeps)),
        "mean_ms_per_substep": 1000.0 * float(np.sum(iter_times) / max(np.sum(substeps), 1.0)),
        "realized_cfl_mean": float(np.mean(cfl_means)),
        "realized_cfl_max": float(np.max(cfl_maxes)),
        "grad_norm_median": med_g,
        "grad_norm_mean": mean_g,
        "grad_norm_max": float(np.max(gnorms)),
        "grad_norm_max_over_median": float(np.max(gnorms) / max(med_g, 1e-18)),
        "grad_norm_cv": float(np.std(gnorms) / max(mean_g, 1e-18)),
        "grad_clip_fraction": float(n_clipped / max(int(n_iters), 1)),
        "all_finite": bool(all_finite),
        "history": history,
    }


def run_gradient_snr_study(
    problem: BasinSplashProblem,
    theta: np.ndarray,
    *,
    cfl_values: tuple[float, ...] = (1.0, 4.0, 16.0),
    horizon: float | None = None,
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    delta_horizon: float = 0.02,
    fixed_n16_steps: int = 3,
    device: str = "auto",
) -> dict[str, Any]:
    """Measure gradient SNR across Owen jitter seeds and neighboring horizons.

    Reports BOTH:
      1. **Fixed matched step schedule** (exact ``16:4:1`` step counts across
         CFL ``{1, 4, 16}``, isolating pure Owen temporal-jitter variance from
         substep-count boundary jumps);
      2. **Adaptive CFL controller schedule** (authentic ST-FLIP deployment);
      3. **Neighboring-horizon consistency** across ``T - dT, T, T + dT``
         (averaged across Owen seeds).
    """
    dev = resolve_device(device)
    h = float(problem.horizon if horizon is None else horizon)
    per_cfl: dict[str, Any] = {}

    for cfl in cfl_values:
        key = f"cfl_{int(round(cfl))}"
        # 1. Fixed matched schedule (exact 16/cfl ratio)
        n_fixed = max(1, int(round(fixed_n16_steps * (16.0 / float(cfl)))))
        dt_fixed = h / float(n_fixed)
        sched_fixed = [dt_fixed] * n_fixed

        fixed_grads: list[np.ndarray] = []
        fixed_losses: list[float] = []
        fixed_cfls: list[float] = []
        fixed_times: list[float] = []
        for sd in seeds:
            r = rollout_and_grad(
                problem,
                theta,
                cfl,
                horizon=h,
                seed=sd,
                device=dev,
                dt_schedule=sched_fixed,
                dt_prev_init=dt_fixed,
            )
            fixed_grads.append(r["grad_theta"])
            fixed_losses.append(r["loss"])
            fixed_cfls.append(r["realized_cfl_mean"])
            fixed_times.append(r["wall_s"])
        fixed_stats = _pairwise_cosine_stats(fixed_grads)
        fixed_stats.update(
            {
                "n_substeps": n_fixed,
                "dt": dt_fixed,
                "realized_cfl_mean": float(np.mean(fixed_cfls)),
                "loss_mean": float(np.mean(fixed_losses)),
                "loss_std": float(np.std(fixed_losses)),
                "mean_wall_ms": 1000.0 * float(np.mean(fixed_times)),
            }
        )

        # 2. Adaptive CFL schedule across seeds
        adapt_grads: list[np.ndarray] = []
        adapt_losses: list[float] = []
        adapt_steps: list[int] = []
        adapt_cfls: list[float] = []
        adapt_times: list[float] = []
        for sd in seeds:
            r = rollout_and_grad(
                problem, theta, cfl, horizon=h, seed=sd, device=dev
            )
            adapt_grads.append(r["grad_theta"])
            adapt_losses.append(r["loss"])
            adapt_steps.append(r["n_substeps"])
            adapt_cfls.append(r["realized_cfl_mean"])
            adapt_times.append(r["wall_s"])
        adapt_stats = _pairwise_cosine_stats(adapt_grads)
        adapt_stats.update(
            {
                "n_substeps_per_seed": adapt_steps,
                "realized_cfl_mean": float(np.mean(adapt_cfls)),
                "loss_mean": float(np.mean(adapt_losses)),
                "loss_std": float(np.std(adapt_losses)),
                "mean_wall_ms": 1000.0 * float(np.mean(adapt_times)),
            }
        )

        # 3. Neighboring-horizon cosine similarity (T - dT, T, T + dT)
        h_triplets = [h - delta_horizon, h, h + delta_horizon]
        per_seed_h_cos: list[float] = []
        for sd_idx, sd in enumerate(seeds[:3]):
            g_m = rollout_and_grad(
                problem,
                theta,
                cfl,
                horizon=h_triplets[0],
                seed=sd,
                device=dev,
                dt_schedule=[h_triplets[0] / n_fixed] * n_fixed,
                dt_prev_init=h_triplets[0] / n_fixed,
            )["grad_theta"]
            g_0 = fixed_grads[sd_idx]
            g_p = rollout_and_grad(
                problem,
                theta,
                cfl,
                horizon=h_triplets[2],
                seed=sd,
                device=dev,
                dt_schedule=[h_triplets[2] / n_fixed] * n_fixed,
                dt_prev_init=h_triplets[2] / n_fixed,
            )["grad_theta"]
            per_seed_h_cos.append(_pairwise_cosine_stats([g_m, g_0, g_p])["cos_mean"])

        per_cfl[key] = {
            "cfl_target": float(cfl),
            "fixed_schedule_seed_snr": fixed_stats,
            "adaptive_schedule_seed_snr": adapt_stats,
            "neighboring_horizon_snr": {
                "horizons": h_triplets,
                "delta_horizon": float(delta_horizon),
                "cos_mean_across_seeds": float(np.mean(per_seed_h_cos)),
                "cos_min_across_seeds": float(np.min(per_seed_h_cos)),
                "per_seed_cos_mean": per_seed_h_cos,
            },
        }

    return {
        "horizon": h,
        "seeds": list(seeds),
        "fixed_n16_steps": int(fixed_n16_steps),
        "per_cfl": per_cfl,
    }


def run_horizon_scaling_study(
    problem: BasinSplashProblem,
    theta: np.ndarray,
    *,
    cfl_values: tuple[float, ...] = (1.0, 4.0, 16.0),
    horizons_and_n16: tuple[tuple[float, int], ...] = (
        (0.32, 2),
        (0.48, 3),
        (0.80, 5),
        (1.12, 7),
    ),
    seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    device: str = "auto",
) -> dict[str, Any]:
    """Sweep physical horizon ``T`` at matched 16:4:1 step ratios across CFLs."""
    dev = resolve_device(device)
    rows: list[dict[str, Any]] = []
    for h, n16 in horizons_and_n16:
        entry: dict[str, Any] = {"horizon": float(h), "n16_steps": int(n16), "per_cfl": {}}
        for cfl in cfl_values:
            n_steps = max(1, int(round(n16 * (16.0 / float(cfl)))))
            dt = float(h) / float(n_steps)
            sched = [dt] * n_steps
            grads: list[np.ndarray] = []
            losses: list[float] = []
            cfls: list[float] = []
            times: list[float] = []
            for sd in seeds:
                r = rollout_and_grad(
                    problem,
                    theta,
                    cfl,
                    horizon=h,
                    seed=sd,
                    device=dev,
                    dt_schedule=sched,
                    dt_prev_init=dt,
                )
                grads.append(r["grad_theta"])
                losses.append(r["loss"])
                cfls.append(r["realized_cfl_mean"])
                times.append(r["wall_s"])
            stats = _pairwise_cosine_stats(grads)
            stats.update(
                {
                    "n_substeps": n_steps,
                    "dt": dt,
                    "realized_cfl_mean": float(np.mean(cfls)),
                    "loss_mean": float(np.mean(losses)),
                    "mean_wall_ms": 1000.0 * float(np.mean(times)),
                }
            )
            entry["per_cfl"][f"cfl_{int(round(cfl))}"] = stats
        rows.append(entry)
    return {"seeds": list(seeds), "horizons": rows}


def _collect_rollout_topology(
    problem: BasinSplashProblem,
    theta: np.ndarray,
    cfl_target: float,
    dt_schedule: list[float],
    dt_prev_init: float,
    *,
    seed: int,
    device: str,
) -> list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]]:
    """Record discrete (active, u_valid, v_valid, w_valid) masks at every substep."""
    cfg = problem.make_config(cfl_target, horizon=sum(dt_schedule), seed=seed)
    ws = WarpSTFLIPSolver(cfg, device=device)
    vel0 = problem.initial_velocity(theta)
    cur = ParticleState.from_numpy(
        problem.pos0,
        vel0,
        np.zeros((problem.n_particles,), dtype=np.float32),
        problem.pid0,
        device=device,
        requires_grad=False,
    )
    dt_prev = float(dt_prev_init)
    masks: list[tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]] = []
    for s_idx, dt in enumerate(dt_schedule):
        pr = p2g(cur, cfg, dt_prev, device, requires_grad=False)
        masks.append(
            (
                pr.active.numpy().copy(),
                pr.u_valid.numpy().copy(),
                pr.v_valid.numpy().copy(),
                pr.w_valid.numpy().copy(),
            )
        )
        cur, _, _, _ = ws.step_substep(
            cur,
            float(dt),
            dt_prev,
            substep_index=s_idx,
            requires_grad=False,
        )
        dt_prev = float(dt)
    return masks


def run_topology_and_smoothness_study(
    problem: BasinSplashProblem,
    theta: np.ndarray,
    *,
    cfl_values: tuple[float, ...] = (1.0, 4.0, 16.0),
    horizon: float | None = None,
    fixed_n16_steps: int = 3,
    perturb_norm: float = 0.05,
    fd_eps_values: tuple[float, ...] = (1e-4, 1e-2),
    device: str = "auto",
) -> dict[str, Any]:
    """Measure discrete topology-flip fractions and AD-vs-FD smoothness per CFL.

    For each CFL at matched physical horizon ``T`` and exact ``16:4:1`` step
    counts:
      - ``perturb_active_flip_frac`` & ``perturb_valid_flip_frac``: mean
        per-step fraction of active cells / valid faces flipped by a
        gradient-aligned parameter step of norm ``perturb_norm``;
      - ``seed_active_diff_frac``: mean per-step fraction of active cells
        differing between Owen jitter seed 0 and seed 1;
      - ``temporal_active_churn_frac``: mean step-to-step active-cell turnover
        within a single rollout;
      - ``ad_vs_fd``: directional central finite-difference agreement along the
        normalized AD gradient at ``fd_eps_values`` (exposing discrete step
        jumps when the frozen-topology assumption breaks down).
    """
    dev = resolve_device(device)
    h = float(problem.horizon if horizon is None else horizon)
    per_cfl: dict[str, Any] = {}

    for cfl in cfl_values:
        key = f"cfl_{int(round(cfl))}"
        n_steps = max(1, int(round(fixed_n16_steps * (16.0 / float(cfl)))))
        dt = h / float(n_steps)
        sched = [dt] * n_steps

        ad_res = rollout_and_grad(
            problem,
            theta,
            cfl,
            horizon=h,
            seed=0,
            device=dev,
            dt_schedule=sched,
            dt_prev_init=dt,
            pcg_tol=1e-5,
            check_every=2,
        )
        g = ad_res["grad_theta"].ravel()
        gn = float(np.linalg.norm(g))
        direction = (g / max(gn, 1e-18)).reshape(theta.shape)

        base_masks = _collect_rollout_topology(
            problem, theta, cfl, sched, dt, seed=0, device=dev
        )
        pert_masks = _collect_rollout_topology(
            problem,
            theta + perturb_norm * direction,
            cfl,
            sched,
            dt,
            seed=0,
            device=dev,
        )
        seed1_masks = _collect_rollout_topology(
            problem, theta, cfl, sched, dt, seed=1, device=dev
        )

        act_flip_fracs: list[float] = []
        val_flip_fracs: list[float] = []
        seed_act_fracs: list[float] = []
        for (a0, u0, v0, w0), (a1, u1, v1, w1), (as1, _, _, _) in zip(
            base_masks, pert_masks, seed1_masks
        ):
            n_act = max(int(np.sum(a0)), 1)
            n_val = max(int(np.sum(u0) + np.sum(v0) + np.sum(w0)), 1)
            act_flip_fracs.append(float(np.sum(a0 != a1)) / n_act)
            val_flips = int(
                np.sum(u0 != u1) + np.sum(v0 != v1) + np.sum(w0 != w1)
            )
            val_flip_fracs.append(float(val_flips) / n_val)
            seed_act_fracs.append(float(np.sum(a0 != as1)) / n_act)

        churn_fracs: list[float] = []
        for k in range(len(base_masks) - 1):
            ak = base_masks[k][0]
            ak1 = base_masks[k + 1][0]
            churn_fracs.append(
                float(np.sum(ak != ak1)) / max(int(np.sum(ak)), 1)
            )

        # AD-vs-FD directional probe along normalized AD gradient
        ad_vs_fd: list[dict[str, float]] = []
        ad_dir = gn
        for eps in fd_eps_values:
            lp = rollout_forward_loss(
                problem,
                theta + eps * direction,
                cfl,
                horizon=h,
                seed=0,
                device=dev,
                dt_schedule=sched,
                dt_prev_init=dt,
                pcg_tol=1e-5,
                check_every=2,
            )["loss"]
            lm = rollout_forward_loss(
                problem,
                theta - eps * direction,
                cfl,
                horizon=h,
                seed=0,
                device=dev,
                dt_schedule=sched,
                dt_prev_init=dt,
                pcg_tol=1e-5,
                check_every=2,
            )["loss"]
            fd_dir = (lp - lm) / (2.0 * float(eps))
            rel = abs(ad_dir - fd_dir) / max(abs(ad_dir), abs(fd_dir), 1e-12)
            ad_vs_fd.append(
                {
                    "eps": float(eps),
                    "ad_dir": float(ad_dir),
                    "fd_dir": float(fd_dir),
                    "rel_err": float(rel),
                    "same_sign": bool(ad_dir * fd_dir > 0.0),
                }
            )

        per_cfl[key] = {
            "cfl_target": float(cfl),
            "n_substeps": n_steps,
            "perturb_norm": float(perturb_norm),
            "perturb_active_flip_frac_mean": float(np.mean(act_flip_fracs)),
            "perturb_active_flip_frac_max": float(np.max(act_flip_fracs)),
            "perturb_valid_flip_frac_mean": float(np.mean(val_flip_fracs)),
            "seed_active_diff_frac_mean": float(np.mean(seed_act_fracs)),
            "seed_active_diff_frac_final": float(seed_act_fracs[-1]),
            "temporal_active_churn_frac_mean": (
                float(np.mean(churn_fracs)) if churn_fracs else 0.0
            ),
            "ad_vs_fd": ad_vs_fd,
        }

    return {
        "horizon": h,
        "fixed_n16_steps": int(fixed_n16_steps),
        "per_cfl": per_cfl,
    }


def _summarize_control_runs(runs: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate multi-seed inverse-control runs for one CFL target."""
    loss_init = [r["loss_initial"] for r in runs]
    loss_best = [r["loss_best"] for r in runs]
    loss_final = [r["loss_final"] for r in runs]
    red_best = [r["loss_reduction_best_pct"] for r in runs]
    cfl1_tr = [
        r["cfl1_transfer"]["cfl1_ref_loss"]
        for r in runs
        if r["cfl1_transfer"] is not None
    ]
    iter_ms = [r["mean_iter_ms"] for r in runs]
    tot_s = [r["total_wall_s"] for r in runs]
    substeps = [r["mean_substeps"] for r in runs]
    cfl_m = [r["realized_cfl_mean"] for r in runs]
    cfl_x = [r["realized_cfl_max"] for r in runs]
    g_med = [r["grad_norm_median"] for r in runs]
    g_max = [r["grad_norm_max"] for r in runs]
    g_rat = [r["grad_norm_max_over_median"] for r in runs]
    g_clip = [r["grad_clip_fraction"] for r in runs]
    it80 = [r["iters_to_80pct"] for r in runs if r["iters_to_80pct"] is not None]
    w80 = [r["wall_s_to_80pct"] for r in runs if r["wall_s_to_80pct"] is not None]
    it90 = [r["iters_to_90pct"] for r in runs if r["iters_to_90pct"] is not None]
    w90 = [r["wall_s_to_90pct"] for r in runs if r["wall_s_to_90pct"] is not None]

    return {
        "n_seeds": len(runs),
        "all_finite": all(r["all_finite"] for r in runs),
        "loss_initial_mean": float(np.mean(loss_init)),
        "loss_best_mean": float(np.mean(loss_best)),
        "loss_best_std": float(np.std(loss_best)),
        "loss_final_mean": float(np.mean(loss_final)),
        "loss_reduction_best_pct_mean": float(np.mean(red_best)),
        "loss_reduction_best_pct_min": float(np.min(red_best)),
        "cfl1_transfer_loss_mean": float(np.mean(cfl1_tr)) if cfl1_tr else None,
        "cfl1_transfer_loss_std": float(np.std(cfl1_tr)) if cfl1_tr else None,
        "seeds_reaching_80pct": len(it80),
        "iters_to_80pct_mean": float(np.mean(it80)) if it80 else None,
        "wall_s_to_80pct_mean": float(np.mean(w80)) if w80 else None,
        "seeds_reaching_90pct": len(it90),
        "iters_to_90pct_mean": float(np.mean(it90)) if it90 else None,
        "wall_s_to_90pct_mean": float(np.mean(w90)) if w90 else None,
        "mean_iter_ms": float(np.mean(iter_ms)),
        "total_wall_s_mean": float(np.mean(tot_s)),
        "mean_substeps": float(np.mean(substeps)),
        "realized_cfl_mean": float(np.mean(cfl_m)),
        "realized_cfl_max": float(np.max(cfl_x)),
        "grad_norm_median_mean": float(np.mean(g_med)),
        "grad_norm_max_overall": float(np.max(g_max)),
        "grad_norm_max_over_median_mean": float(np.mean(g_rat)),
        "grad_clip_fraction_mean": float(np.mean(g_clip)),
        "best_target_errors_mean": {
            "com_err": float(np.mean([r["best_metrics"]["com_err"] for r in runs])),
            "crest_err": float(np.mean([r["best_metrics"]["crest_err"] for r in runs])),
            "zone_err": float(np.mean([r["best_metrics"]["zone_err"] for r in runs])),
            "ke_err": float(np.mean([r["best_metrics"]["ke_err"] for r in runs])),
        },
    }


def run_all_r2_validation(
    *,
    device: str = "auto",
    output_path: str | Path | None = None,
    resolution: tuple[int, int, int] = (32, 16, 32),
    horizon: float = 0.48,
    n_iters: int = 35,
    lr: float = 0.35,
    opt_seeds: tuple[int, ...] = (0, 1, 2),
    snr_seeds: tuple[int, ...] = (0, 1, 2, 3, 4),
    cfl_values: tuple[float, ...] = (1.0, 4.0, 16.0),
) -> dict[str, Any]:
    """Run the complete pre-registered Phase R2 study and emit JSON telemetry."""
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

    problem = build_basin_splash_problem(
        resolution=resolution,
        horizon=horizon,
    )

    # --- (a) & (d) Inverse-control optimization across CFL {1, 4, 16} & Owen seeds ---
    control_runs: dict[str, list[dict[str, Any]]] = {}
    control_summary: dict[str, dict[str, Any]] = {}
    for cfl in cfl_values:
        key = f"cfl_{int(round(cfl))}"
        runs_for_cfl: list[dict[str, Any]] = []
        for sd in opt_seeds:
            runs_for_cfl.append(
                run_inverse_control_optimization(
                    problem,
                    cfl,
                    horizon=horizon,
                    seed=sd,
                    n_iters=n_iters,
                    lr=lr,
                    device=dev,
                    eval_cfl1_transfer=True,
                )
            )
        control_runs[key] = runs_for_cfl
        control_summary[key] = _summarize_control_runs(runs_for_cfl)

    # Pick mid-trajectory parameter point from CFL-1 seed-0 best solution for a
    # second SNR evaluation point (verifying SNR behavior is not an artifact of theta_0).
    theta_ref_opt = np.asarray(
        control_runs["cfl_1"][0]["best_theta"], dtype=np.float64
    )
    theta_mid = 0.5 * (problem.theta_init + theta_ref_opt)

    # --- (b) Gradient SNR across Owen seeds & neighboring horizons ---
    snr_at_init = run_gradient_snr_study(
        problem,
        problem.theta_init,
        cfl_values=cfl_values,
        horizon=horizon,
        seeds=snr_seeds,
        delta_horizon=0.02,
        fixed_n16_steps=3,
        device=dev,
    )
    snr_at_mid = run_gradient_snr_study(
        problem,
        theta_mid,
        cfl_values=cfl_values,
        horizon=horizon,
        seeds=snr_seeds,
        delta_horizon=0.02,
        fixed_n16_steps=3,
        device=dev,
    )
    horizon_scaling = run_horizon_scaling_study(
        problem,
        problem.theta_init,
        cfl_values=cfl_values,
        horizons_and_n16=((0.32, 2), (0.48, 3), (0.80, 5), (1.12, 7)),
        seeds=snr_seeds,
        device=dev,
    )

    # --- (c) Topology-flip fraction & AD-vs-FD landscape smoothness ---
    topology_smoothness = run_topology_and_smoothness_study(
        problem,
        problem.theta_init,
        cfl_values=cfl_values,
        horizon=horizon,
        fixed_n16_steps=3,
        perturb_norm=0.05,
        fd_eps_values=(1e-4, 1e-2),
        device=dev,
    )

    # --- Pre-registered R2 Gate & Kill evaluation (strictly programmatic) ---
    s1 = control_summary["cfl_1"]
    s4 = control_summary["cfl_4"]
    s16 = control_summary["cfl_16"]

    snr_init_1 = snr_at_init["per_cfl"]["cfl_1"]["fixed_schedule_seed_snr"]["cos_mean"]
    snr_init_4 = snr_at_init["per_cfl"]["cfl_4"]["fixed_schedule_seed_snr"]["cos_mean"]
    snr_init_16 = snr_at_init["per_cfl"]["cfl_16"]["fixed_schedule_seed_snr"]["cos_mean"]

    snr_adapt_1 = snr_at_init["per_cfl"]["cfl_1"]["adaptive_schedule_seed_snr"]["cos_mean"]
    snr_adapt_4 = snr_at_init["per_cfl"]["cfl_4"]["adaptive_schedule_seed_snr"]["cos_mean"]
    snr_adapt_16 = snr_at_init["per_cfl"]["cfl_16"]["adaptive_schedule_seed_snr"]["cos_mean"]

    snr_mid_1 = snr_at_mid["per_cfl"]["cfl_1"]["fixed_schedule_seed_snr"]["cos_mean"]
    snr_mid_4 = snr_at_mid["per_cfl"]["cfl_4"]["fixed_schedule_seed_snr"]["cos_mean"]
    snr_mid_16 = snr_at_mid["per_cfl"]["cfl_16"]["fixed_schedule_seed_snr"]["cos_mean"]

    hcos_1 = snr_at_init["per_cfl"]["cfl_1"]["neighboring_horizon_snr"]["cos_mean_across_seeds"]
    hcos_4 = snr_at_init["per_cfl"]["cfl_4"]["neighboring_horizon_snr"]["cos_mean_across_seeds"]
    hcos_16 = snr_at_init["per_cfl"]["cfl_16"]["neighboring_horizon_snr"]["cos_mean_across_seeds"]

    cfl16_solved = (
        s16["seeds_reaching_90pct"] == len(opt_seeds)
        and s16["cfl1_transfer_loss_mean"] is not None
        and s1["cfl1_transfer_loss_mean"] is not None
        and s16["cfl1_transfer_loss_mean"] <= 1.5 * s1["cfl1_transfer_loss_mean"]
    )
    cfl16_faster_than_cfl1 = (
        cfl16_solved
        and s16["wall_s_to_90pct_mean"] is not None
        and s1["wall_s_to_90pct_mean"] is not None
        and s16["wall_s_to_90pct_mean"] < s1["wall_s_to_90pct_mean"]
    )
    cfl16_snr_beats_cfl1 = bool(
        (snr_init_16 > snr_init_1)
        and (snr_adapt_16 > snr_adapt_1)
        and (snr_mid_16 > snr_mid_1)
        and (hcos_16 > hcos_1)
    )
    kill_triggered = bool((not cfl16_snr_beats_cfl1) or (not cfl16_solved))

    cfl4_solved = (
        s4["seeds_reaching_90pct"] == len(opt_seeds)
        and s4["cfl1_transfer_loss_mean"] is not None
        and s1["cfl1_transfer_loss_mean"] is not None
        and s4["cfl1_transfer_loss_mean"] <= 1.5 * s1["cfl1_transfer_loss_mean"]
    )
    cfl4_faster_than_cfl1 = bool(
        cfl4_solved
        and s4["wall_s_to_90pct_mean"] is not None
        and s1["wall_s_to_90pct_mean"] is not None
        and s4["wall_s_to_90pct_mean"] < s1["wall_s_to_90pct_mean"]
    )

    if (not kill_triggered) and cfl16_faster_than_cfl1:
        verdict = "GATE PASSED"
    elif kill_triggered and cfl4_faster_than_cfl1:
        verdict = "KILL TRIGGERED AT CFL 16 (HEADLINE THESIS REFUTED; CFL 4 SWEET SPOT MEASURED)"
    else:
        verdict = "KILL TRIGGERED AT CFL 16"

    gate_evaluation = {
        "verdict": verdict,
        "cfl16_gate_passed": bool((not kill_triggered) and cfl16_faster_than_cfl1),
        "cfl16_kill_triggered": kill_triggered,
        "cfl16_control_solved": cfl16_solved,
        "cfl16_faster_than_cfl1": cfl16_faster_than_cfl1,
        "cfl16_snr_beats_cfl1": cfl16_snr_beats_cfl1,
        "cfl4_control_solved": cfl4_solved,
        "cfl4_faster_than_cfl1": cfl4_faster_than_cfl1,
        "cfl4_speedup_vs_cfl1_per_iter": float(
            s1["mean_iter_ms"] / max(s4["mean_iter_ms"], 1e-9)
        ),
        "cfl4_speedup_vs_cfl1_to_90pct": (
            float(s1["wall_s_to_90pct_mean"] / max(s4["wall_s_to_90pct_mean"], 1e-9))
            if (s1["wall_s_to_90pct_mean"] and s4["wall_s_to_90pct_mean"])
            else None
        ),
        "cfl16_speedup_vs_cfl1_per_iter": float(
            s1["mean_iter_ms"] / max(s16["mean_iter_ms"], 1e-9)
        ),
        "headline_snr_comparison": {
            "init_fixed_cos": {"cfl_1": snr_init_1, "cfl_4": snr_init_4, "cfl_16": snr_init_16},
            "init_adaptive_cos": {"cfl_1": snr_adapt_1, "cfl_4": snr_adapt_4, "cfl_16": snr_adapt_16},
            "mid_fixed_cos": {"cfl_1": snr_mid_1, "cfl_4": snr_mid_4, "cfl_16": snr_mid_16},
            "neighboring_horizon_cos": {"cfl_1": hcos_1, "cfl_4": hcos_4, "cfl_16": hcos_16},
        },
    }

    report = {
        "phase": "R2",
        "verdict": verdict,
        "device_info": device_info,
        "problem": {
            "name": "3d_basin_splash_initial_velocity_control",
            "resolution": list(problem.resolution),
            "dx": problem.dx,
            "pool_cells_z": problem.pool_cells_z,
            "particles_per_cell": problem.particles_per_cell,
            "n_particles": problem.n_particles,
            "n_basis_modes": problem.n_basis,
            "n_control_params": problem.n_params,
            "basis_sigma": problem.basis_sigma,
            "basis_centers": problem.basis_centers.tolist(),
            "horizon_s": problem.horizon,
            "gravity": list(problem.gravity),
            "flip_blend": problem.flip_blend,
            "pcg_tol": problem.pcg_tol,
            "targets": {
                "com": problem.target_com.tolist(),
                "z_crest_lse_beta5": problem.target_crest,
                "zone_center": problem.target_zone_center.tolist(),
                "zone_radius": problem.target_zone_radius,
                "zone_mass": problem.target_zone_mass,
                "specific_ke": problem.target_ke,
            },
            "weights": {
                "w_com": problem.w_com,
                "w_crest": problem.w_crest,
                "w_zone": problem.w_zone,
                "w_ke": problem.w_ke,
            },
            "theta_init": problem.theta_init.tolist(),
        },
        "gate_evaluation": gate_evaluation,
        "control_summary": control_summary,
        "gradient_snr_at_init": snr_at_init,
        "gradient_snr_at_mid": snr_at_mid,
        "horizon_scaling_snr": horizon_scaling,
        "topology_and_smoothness": topology_smoothness,
        "control_runs": control_runs,
    }

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


if __name__ == "__main__":
    res = run_all_r2_validation(output_path="validation/r2_cfl_control.json")
    print(f"Verdict: {res['verdict']}")
    for k in ("cfl_1", "cfl_4", "cfl_16"):
        s = res["control_summary"][k]
        print(
            f"  {k:6s}: L0={s['loss_initial_mean']:.4f} -> L_best={s['loss_best_mean']:.4f} "
            f"(red={s['loss_reduction_best_pct_mean']:.1f}%, "
            f"CFL1_tr={s['cfl1_transfer_loss_mean']:.4f}), "
            f"90%_seeds={s['seeds_reaching_90pct']}/{s['n_seeds']} "
            f"(t90={s['wall_s_to_90pct_mean']}), "
            f"ms/it={s['mean_iter_ms']:.1f}, steps={s['mean_substeps']:.1f}, "
            f"cfl={s['realized_cfl_mean']:.2f}, |g|_max/med={s['grad_norm_max_over_median_mean']:.2f}"
        )
    print("Headline SNR comparison:", res["gate_evaluation"]["headline_snr_comparison"])
