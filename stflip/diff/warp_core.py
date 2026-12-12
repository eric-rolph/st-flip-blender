"""Minimal differentiable 3D ST-FLIP core in NVIDIA Warp (Phase R1).

Implements only R1's declared research scope from
``docs/design/differentiable-stflip-research-plan.md``:

- Slab-integrated P2G with one-sided temporal kernel ``W_T`` and exact
  temporal normalization ``mu(gamma)``, tracking ``dt_resid`` as
  differentiable per-particle state (R0 finding #2).
- Variable-coefficient Jacobi-preconditioned CG pressure projection with an
  implicit-function-theorem (IFT) adjoint at convergence, conditioned on
  frozen active/valid topology (R0 finding #3).
- Half-band velocity extrapolation (frozen per-layer frontier masks),
  trilinear FLIP/PIC G2P, sub-stepped RK3 (Ralston) advection, and gravity.
- Frozen forward ``dt`` schedule (R0 finding #1), guarded norms/sqrts
  (R0 finding #4), and stateless Owen-scrambled Sobol temporal deviates
  recomputed on demand.

Out of R1 scope by design: reflection, two-phase gas coupling, surface
tension, viscosity, art-directable forces, cut-cell solids, outflows,
inflows, and sparse active windows.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field

import numpy as np
import warp as wp

from ..solver import FrameStats, Params

_NORM_1D = 35.0 / 32.0
_NORM_T = 35.0 / 16.0
_SAFE_NORM_EPS_SQ = 1.0e-24
_PHI_SQRT_EPS = 1.0e-12


def resolve_device(device: str | None = None) -> str:
    """Initialize Warp and resolve ``'auto'``/``None`` to a concrete device."""
    wp.init()
    if device is None or device == "auto":
        return "cuda:0" if wp.is_cuda_available() else "cpu"
    return str(device)


@dataclass
class WarpConfig:
    """Configuration for the R1 differentiable Warp ST-FLIP core."""

    resolution: tuple[int, int, int] = (32, 32, 32)
    dx: float = 1.0 / 32.0
    gravity: tuple[float, float, float] = (0.0, 0.0, -9.81)
    rho: float = 1000.0
    frame_dt: float = 1.0 / 24.0
    cfl_target: float = 8.0
    particles_per_cell: int = 8
    flip_blend: float = 0.98
    st_enabled: bool = True
    jitter_strength: float = 1.0
    adaptive_gamma: bool = True
    exact_temporal_norm: bool = True
    eta_phi: float = 0.5
    eps_m: float = 1e-9
    eps_rho_rel: float = 1e-3
    pcg_tol: float = 1e-4
    pcg_max_iter: int = 400
    adj_pcg_tol: float | None = None
    adj_pcg_max_iter: int | None = None
    check_every: int = 8
    cfl_local: float = 1.0
    transfer: str = "flip"  # "flip" or "pic"
    seed: int = 0

    @property
    def m0(self) -> float:
        return float(self.particles_per_cell)

    @property
    def eps_rho(self) -> float:
        return float(self.eps_rho_rel * self.rho)

    @property
    def size(self) -> tuple[float, float, float]:
        nx, ny, nz = self.resolution
        return (nx * self.dx, ny * self.dx, nz * self.dx)

    @property
    def clamp_lo(self) -> tuple[float, float, float]:
        eps = 1e-3 * self.dx
        return (eps, eps, eps)

    @property
    def clamp_hi(self) -> tuple[float, float, float]:
        eps = 1e-3 * self.dx
        sx, sy, sz = self.size
        return (sx - eps, sy - eps, sz - eps)

    @property
    def extrap_layers(self) -> int:
        return math.ceil(2.0 * self.cfl_target) + 2

    @classmethod
    def from_params(cls, params: Params, **overrides) -> WarpConfig:
        data = {
            "resolution": tuple(params.resolution),
            "dx": float(params.dx),
            "gravity": tuple(float(v) for v in params.gravity),
            "rho": float(params.rho),
            "frame_dt": float(params.frame_dt),
            "cfl_target": float(params.cfl_target),
            "particles_per_cell": int(params.particles_per_cell),
            "flip_blend": float(params.flip_blend),
            "st_enabled": bool(params.st_enabled),
            "jitter_strength": float(params.jitter_strength),
            "adaptive_gamma": bool(params.adaptive_gamma),
            "exact_temporal_norm": bool(params.exact_temporal_norm),
            "eta_phi": float(params.eta_phi),
            "eps_m": float(params.eps_m),
            "eps_rho_rel": float(params.eps_rho_rel),
            "pcg_tol": float(params.pcg_tol),
            "pcg_max_iter": int(params.pcg_max_iter),
            "cfl_local": float(params.cfl_local),
            "transfer": str(params.transfer),
            "seed": int(params.seed),
        }
        data.update(overrides)
        if data["transfer"] not in ("flip", "pic"):
            raise ValueError("R1 WarpConfig supports transfer='flip' or 'pic'")
        return cls(**data)


@dataclass
class ParticleState:
    """Per-particle differentiable state on a Warp device."""

    pos: wp.array         # (N,) wp.vec3f
    vel: wp.array         # (N,) wp.vec3f
    dt_resid: wp.array    # (N,) wp.float32
    particle_id: wp.array # (N,) wp.int64 (non-differentiable identity)

    @property
    def count(self) -> int:
        return int(self.pos.shape[0])

    @classmethod
    def from_numpy(
        cls,
        pos: np.ndarray,
        vel: np.ndarray,
        dt_resid: np.ndarray | None = None,
        particle_id: np.ndarray | None = None,
        *,
        device: str = "cpu",
        requires_grad: bool = False,
    ) -> ParticleState:
        pos_np = np.ascontiguousarray(pos, dtype=np.float32)
        vel_np = np.ascontiguousarray(vel, dtype=np.float32)
        n = int(pos_np.shape[0])
        if dt_resid is None:
            dt_resid_np = np.zeros((n,), dtype=np.float32)
        else:
            dt_resid_np = np.ascontiguousarray(dt_resid, dtype=np.float32)
        if particle_id is None:
            pid_np = np.arange(n, dtype=np.int64)
        else:
            pid_np = np.ascontiguousarray(particle_id, dtype=np.int64)
        return cls(
            pos=wp.array(pos_np, dtype=wp.vec3f, device=device,
                         requires_grad=requires_grad),
            vel=wp.array(vel_np, dtype=wp.vec3f, device=device,
                         requires_grad=requires_grad),
            dt_resid=wp.array(dt_resid_np, dtype=wp.float32, device=device,
                              requires_grad=requires_grad),
            particle_id=wp.array(pid_np, dtype=wp.int64, device=device,
                                 requires_grad=False),
        )

    def to_numpy(self) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return (
            self.pos.numpy().copy(),
            self.vel.numpy().copy(),
            self.dt_resid.numpy().copy(),
        )


@dataclass
class P2GResult:
    """Outputs of slab-integrated P2G deposition."""

    u: wp.array
    v: wp.array
    w: wp.array
    u_old: wp.array
    v_old: wp.array
    w_old: wp.array
    u_phi: wp.array
    v_phi: wp.array
    w_phi: wp.array
    c_phi: wp.array
    u_valid: wp.array
    v_valid: wp.array
    w_valid: wp.array
    active: wp.array
    # Retained so tape backward passes keep live references to accumulators.
    accumulators: tuple[wp.array, ...] = ()


@dataclass
class StepInfo:
    """Diagnostics for a single substep."""

    dt: float
    dt_prev: float
    pcg_iters: int
    pcg_rel_residual: float
    adj_pcg_iters: list[int] = field(default_factory=list)
    adj_pcg_rel_residuals: list[float] = field(default_factory=list)


class CGWorkspace:
    """Reusable scratch arrays for Jacobi-CG pressure solves."""

    def __init__(self, shape: tuple[int, int, int], device: str):
        self.shape = shape
        self.device = device
        self.inv_diag = wp.zeros(shape, dtype=wp.float32, device=device)
        self.r = wp.zeros(shape, dtype=wp.float32, device=device)
        self.z = wp.zeros(shape, dtype=wp.float32, device=device)
        self.s = wp.zeros(shape, dtype=wp.float32, device=device)
        self.As = wp.zeros(shape, dtype=wp.float32, device=device)
        self.sigma = wp.zeros(1, dtype=wp.float32, device=device)
        self.sigma_new = wp.zeros(1, dtype=wp.float32, device=device)
        self.sAs = wp.zeros(1, dtype=wp.float32, device=device)
        self.rr = wp.zeros(1, dtype=wp.float32, device=device)


# ===================================================================== Warp ops


@wp.func
def _w6(r: wp.float32) -> wp.float32:
    q = wp.max(1.0 - r * r, 0.0)
    return q * q * q


@wp.func
def _w_spatial_1d(r: wp.float32) -> wp.float32:
    return wp.float32(_NORM_1D) * _w6(r)


@wp.func
def _w_temporal(tau: wp.float32) -> wp.float32:
    if tau <= 0.5:
        return wp.float32(_NORM_T) * _w6(tau - 0.5)
    return 0.0


@wp.func
def _safe_norm(v: wp.vec3f) -> wp.float32:
    # R0 finding #4: guard sqrt against exact-zero velocity (NaN adjoint).
    return wp.sqrt(wp.dot(v, v) + wp.float32(_SAFE_NORM_EPS_SQ))


@wp.func
def _smoothstep01(x: wp.float32) -> wp.float32:
    s = wp.clamp(x, 0.0, 1.0)
    return s * s * (3.0 - 2.0 * s)


@wp.func
def _w_temporal_mean(gamma: wp.float32) -> wp.float32:
    g2 = gamma * gamma
    return (((-5.0 * g2 - 21.0) * g2 + 105.0) * g2 + 945.0) / 1024.0


@wp.func
def _particle_gamma(
    v: wp.vec3f,
    dt: wp.float32,
    dx: wp.float32,
    jitter_strength: wp.float32,
    adaptive_gamma: wp.int32,
) -> wp.float32:
    if adaptive_gamma != 0:
        speed = _safe_norm(v)
        return jitter_strength * _smoothstep01(speed * dt / dx)
    return jitter_strength


@wp.func
def _phase_from_mass(m: wp.float32, inv_scale: wp.float32) -> wp.float32:
    # R0 finding #4: guard sqrt(x) as x -> 0+ to prevent inf*0 NaN adjoints.
    x = m * inv_scale
    if x >= 1.0:
        return 1.0
    elif x > wp.float32(_PHI_SQRT_EPS):
        return wp.sqrt(x)
    else:
        return 0.0


@wp.func
def _sample_grid_3d(
    arr: wp.array3d(dtype=wp.float32),
    gp: wp.vec3f,
    ox: wp.float32,
    oy: wp.float32,
    oz: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
) -> wp.float32:
    fx = gp[0] - ox
    fy = gp[1] - oy
    fz = gp[2] - oz
    bx = wp.int32(wp.floor(fx))
    by = wp.int32(wp.floor(fy))
    bz = wp.int32(wp.floor(fz))
    tx = fx - wp.float32(bx)
    ty = fy - wp.float32(by)
    tz = fz - wp.float32(bz)

    i0 = wp.clamp(bx, 0, nx - 1)
    i1 = wp.clamp(bx + 1, 0, nx - 1)
    j0 = wp.clamp(by, 0, ny - 1)
    j1 = wp.clamp(by + 1, 0, ny - 1)
    k0 = wp.clamp(bz, 0, nz - 1)
    k1 = wp.clamp(bz + 1, 0, nz - 1)

    wx0 = 1.0 - tx
    wx1 = tx
    wy0 = 1.0 - ty
    wy1 = ty
    wz0 = 1.0 - tz
    wz1 = tz

    c000 = arr[i0, j0, k0]
    c001 = arr[i0, j0, k1]
    c010 = arr[i0, j1, k0]
    c011 = arr[i0, j1, k1]
    c100 = arr[i1, j0, k0]
    c101 = arr[i1, j0, k1]
    c110 = arr[i1, j1, k0]
    c111 = arr[i1, j1, k1]

    return (
        wx0 * wy0 * wz0 * c000
        + wx0 * wy0 * wz1 * c001
        + wx0 * wy1 * wz0 * c010
        + wx0 * wy1 * wz1 * c011
        + wx1 * wy0 * wz0 * c100
        + wx1 * wy0 * wz1 * c101
        + wx1 * wy1 * wz0 * c110
        + wx1 * wy1 * wz1 * c111
    )


@wp.func
def _sample_mac_vel(
    u: wp.array3d(dtype=wp.float32),
    v: wp.array3d(dtype=wp.float32),
    w: wp.array3d(dtype=wp.float32),
    gp: wp.vec3f,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
) -> wp.vec3f:
    ux = _sample_grid_3d(u, gp, 0.0, 0.5, 0.5, nx + 1, ny, nz)
    vy = _sample_grid_3d(v, gp, 0.5, 0.0, 0.5, nx, ny + 1, nz)
    wz = _sample_grid_3d(w, gp, 0.5, 0.5, 0.0, nx, ny, nz + 1)
    return wp.vec3f(ux, vy, wz)


# ----------------------------------------------------------------- P2G kernels


@wp.kernel
def _p2g_scatter_kernel(
    pos: wp.array(dtype=wp.vec3f),
    vel: wp.array(dtype=wp.vec3f),
    dt_resid: wp.array(dtype=wp.float32),
    inv_dx: wp.float32,
    dx: wp.float32,
    dt_prev: wp.float32,
    inv_dt_prev: wp.float32,
    st_enabled: wp.int32,
    exact_temporal_norm: wp.int32,
    jitter_strength: wp.float32,
    adaptive_gamma: wp.int32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    u_m: wp.array3d(dtype=wp.float32),
    u_p: wp.array3d(dtype=wp.float32),
    v_m: wp.array3d(dtype=wp.float32),
    v_p: wp.array3d(dtype=wp.float32),
    w_m: wp.array3d(dtype=wp.float32),
    w_p: wp.array3d(dtype=wp.float32),
    c_m: wp.array3d(dtype=wp.float32),
):
    p = wp.tid()
    vp = vel[p]
    gp = pos[p] * inv_dx

    wt = wp.float32(1.0)
    if st_enabled != 0:
        theta = -dt_resid[p] * inv_dt_prev
        wt = _w_temporal(theta)
        if exact_temporal_norm != 0:
            gamma = _particle_gamma(
                vp, dt_prev, dx, jitter_strength, adaptive_gamma
            )
            wt = wt / _w_temporal_mean(gamma)

    # --- u grid: (nx+1, ny, nz), offset (0.0, 0.5, 0.5)
    ux = gp[0]
    uy = gp[1] - 0.5
    uz = gp[2] - 0.5
    bx = wp.int32(wp.floor(ux))
    by = wp.int32(wp.floor(uy))
    bz = wp.int32(wp.floor(uz))
    fx = ux - wp.float32(bx)
    fy = uy - wp.float32(by)
    fz = uz - wp.float32(bz)
    wx0 = _w_spatial_1d(fx)
    wx1 = _w_spatial_1d(fx - 1.0)
    wy0 = _w_spatial_1d(fy)
    wy1 = _w_spatial_1d(fy - 1.0)
    wz0 = _w_spatial_1d(fz)
    wz1 = _w_spatial_1d(fz - 1.0)
    vx_val = vp[0]
    for di in range(2):
        ii = bx + di
        if ii >= 0 and ii < nx + 1:
            wx = wx0 if di == 0 else wx1
            for dj in range(2):
                jj = by + dj
                if jj >= 0 and jj < ny:
                    wxy = wx * (wy0 if dj == 0 else wy1)
                    for dk in range(2):
                        kk = bz + dk
                        if kk >= 0 and kk < nz:
                            w = wxy * (wz0 if dk == 0 else wz1) * wt
                            wp.atomic_add(u_m, ii, jj, kk, w)
                            wp.atomic_add(u_p, ii, jj, kk, w * vx_val)

    # --- v grid: (nx, ny+1, nz), offset (0.5, 0.0, 0.5)
    vx = gp[0] - 0.5
    vy = gp[1]
    vz = gp[2] - 0.5
    bx = wp.int32(wp.floor(vx))
    by = wp.int32(wp.floor(vy))
    bz = wp.int32(wp.floor(vz))
    fx = vx - wp.float32(bx)
    fy = vy - wp.float32(by)
    fz = vz - wp.float32(bz)
    wx0 = _w_spatial_1d(fx)
    wx1 = _w_spatial_1d(fx - 1.0)
    wy0 = _w_spatial_1d(fy)
    wy1 = _w_spatial_1d(fy - 1.0)
    wz0 = _w_spatial_1d(fz)
    wz1 = _w_spatial_1d(fz - 1.0)
    vy_val = vp[1]
    for di in range(2):
        ii = bx + di
        if ii >= 0 and ii < nx:
            wx = wx0 if di == 0 else wx1
            for dj in range(2):
                jj = by + dj
                if jj >= 0 and jj < ny + 1:
                    wxy = wx * (wy0 if dj == 0 else wy1)
                    for dk in range(2):
                        kk = bz + dk
                        if kk >= 0 and kk < nz:
                            w = wxy * (wz0 if dk == 0 else wz1) * wt
                            wp.atomic_add(v_m, ii, jj, kk, w)
                            wp.atomic_add(v_p, ii, jj, kk, w * vy_val)

    # --- w grid: (nx, ny, nz+1), offset (0.5, 0.5, 0.0)
    wx_c = gp[0] - 0.5
    wy_c = gp[1] - 0.5
    wz_c = gp[2]
    bx = wp.int32(wp.floor(wx_c))
    by = wp.int32(wp.floor(wy_c))
    bz = wp.int32(wp.floor(wz_c))
    fx = wx_c - wp.float32(bx)
    fy = wy_c - wp.float32(by)
    fz = wz_c - wp.float32(bz)
    wx0 = _w_spatial_1d(fx)
    wx1 = _w_spatial_1d(fx - 1.0)
    wy0 = _w_spatial_1d(fy)
    wy1 = _w_spatial_1d(fy - 1.0)
    wz0 = _w_spatial_1d(fz)
    wz1 = _w_spatial_1d(fz - 1.0)
    vz_val = vp[2]
    for di in range(2):
        ii = bx + di
        if ii >= 0 and ii < nx:
            wx = wx0 if di == 0 else wx1
            for dj in range(2):
                jj = by + dj
                if jj >= 0 and jj < ny:
                    wxy = wx * (wy0 if dj == 0 else wy1)
                    for dk in range(2):
                        kk = bz + dk
                        if kk >= 0 and kk < nz + 1:
                            w = wxy * (wz0 if dk == 0 else wz1) * wt
                            wp.atomic_add(w_m, ii, jj, kk, w)
                            wp.atomic_add(w_p, ii, jj, kk, w * vz_val)

    # --- c grid: (nx, ny, nz), offset (0.5, 0.5, 0.5)
    cx = gp[0] - 0.5
    cy = gp[1] - 0.5
    cz = gp[2] - 0.5
    bx = wp.int32(wp.floor(cx))
    by = wp.int32(wp.floor(cy))
    bz = wp.int32(wp.floor(cz))
    fx = cx - wp.float32(bx)
    fy = cy - wp.float32(by)
    fz = cz - wp.float32(bz)
    wx0 = _w_spatial_1d(fx)
    wx1 = _w_spatial_1d(fx - 1.0)
    wy0 = _w_spatial_1d(fy)
    wy1 = _w_spatial_1d(fy - 1.0)
    wz0 = _w_spatial_1d(fz)
    wz1 = _w_spatial_1d(fz - 1.0)
    for di in range(2):
        ii = bx + di
        if ii >= 0 and ii < nx:
            wx = wx0 if di == 0 else wx1
            for dj in range(2):
                jj = by + dj
                if jj >= 0 and jj < ny:
                    wxy = wx * (wy0 if dj == 0 else wy1)
                    for dk in range(2):
                        kk = bz + dk
                        if kk >= 0 and kk < nz:
                            w = wxy * (wz0 if dk == 0 else wz1) * wt
                            wp.atomic_add(c_m, ii, jj, kk, w)


@wp.kernel
def _p2g_finalize_face_kernel(
    m_grid: wp.array3d(dtype=wp.float32),
    p_grid: wp.array3d(dtype=wp.float32),
    eps_m: wp.float32,
    inv_eta_m0: wp.float32,
    vel_out: wp.array3d(dtype=wp.float32),
    vel_old_out: wp.array3d(dtype=wp.float32),
    phi_out: wp.array3d(dtype=wp.float32),
    valid_out: wp.array3d(dtype=wp.int32),
):
    i, j, k = wp.tid()
    m = m_grid[i, j, k]
    if m > eps_m:
        v = p_grid[i, j, k] / m
        vel_out[i, j, k] = v
        vel_old_out[i, j, k] = v
        valid_out[i, j, k] = 1
    else:
        vel_out[i, j, k] = 0.0
        vel_old_out[i, j, k] = 0.0
        valid_out[i, j, k] = 0
    phi_out[i, j, k] = _phase_from_mass(m, inv_eta_m0)


@wp.kernel
def _p2g_finalize_cell_kernel(
    c_m: wp.array3d(dtype=wp.float32),
    inv_eta_m0: wp.float32,
    c_phi: wp.array3d(dtype=wp.float32),
    active: wp.array3d(dtype=wp.int32),
):
    i, j, k = wp.tid()
    phi = _phase_from_mass(c_m[i, j, k], inv_eta_m0)
    c_phi[i, j, k] = phi
    active[i, j, k] = 1 if phi >= 0.5 else 0


# ------------------------------------------------------- Gravity + PPE kernels


@wp.kernel
def _prep_face_kernel(
    u_in: wp.array3d(dtype=wp.float32),
    phi_in: wp.array3d(dtype=wp.float32),
    g_dt: wp.float32,
    rho: wp.float32,
    eps_rho: wp.float32,
    dt_over_dx2: wp.float32,
    axis: wp.int32,
    n_axis: wp.int32,
    u_star: wp.array3d(dtype=wp.float32),
    inv_rho_out: wp.array3d(dtype=wp.float32),
    k2_out: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord > 0 and coord < n_axis:
        u_star[i, j, k] = u_in[i, j, k] + g_dt
        rho_f = rho * phi_in[i, j, k]
        inv_rho = (1.0 / rho_f) if rho_f > eps_rho else (1.0 / eps_rho)
        inv_rho_out[i, j, k] = inv_rho
        k2_out[i, j, k] = dt_over_dx2 * inv_rho
    else:
        u_star[i, j, k] = 0.0
        inv_rho_out[i, j, k] = 0.0
        k2_out[i, j, k] = 0.0


@wp.kernel
def _build_rhs_kernel(
    u_star: wp.array3d(dtype=wp.float32),
    v_star: wp.array3d(dtype=wp.float32),
    w_star: wp.array3d(dtype=wp.float32),
    active: wp.array3d(dtype=wp.int32),
    inv_dx: wp.float32,
    rhs: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if active[i, j, k] != 0:
        div = (
            (u_star[i + 1, j, k] - u_star[i, j, k])
            + (v_star[i, j + 1, k] - v_star[i, j, k])
            + (w_star[i, j, k + 1] - w_star[i, j, k])
        ) * inv_dx
        rhs[i, j, k] = -div
    else:
        rhs[i, j, k] = 0.0


# --------------------------------------------------------- Jacobi-CG + IFT ops


@wp.kernel
def _cg_setup_kernel(
    rhs: wp.array3d(dtype=wp.float32),
    kx2: wp.array3d(dtype=wp.float32),
    ky2: wp.array3d(dtype=wp.float32),
    kz2: wp.array3d(dtype=wp.float32),
    active: wp.array3d(dtype=wp.int32),
    solvable: wp.array3d(dtype=wp.int32),
    inv_diag: wp.array3d(dtype=wp.float32),
    p: wp.array3d(dtype=wp.float32),
    r: wp.array3d(dtype=wp.float32),
    z: wp.array3d(dtype=wp.float32),
    s: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    p[i, j, k] = 0.0
    if active[i, j, k] != 0:
        d = (
            kx2[i + 1, j, k] + kx2[i, j, k]
            + ky2[i, j + 1, k] + ky2[i, j, k]
            + kz2[i, j, k + 1] + kz2[i, j, k]
        )
        if d > 0.0:
            solvable[i, j, k] = 1
            inv_d = 1.0 / d
            inv_diag[i, j, k] = inv_d
            r0 = rhs[i, j, k]
            r[i, j, k] = r0
            z0 = inv_d * r0
            z[i, j, k] = z0
            s[i, j, k] = z0
            return
    solvable[i, j, k] = 0
    inv_diag[i, j, k] = 0.0
    r[i, j, k] = 0.0
    z[i, j, k] = 0.0
    s[i, j, k] = 0.0


@wp.kernel
def _cg_apply_laplacian_kernel(
    s: wp.array3d(dtype=wp.float32),
    kx2: wp.array3d(dtype=wp.float32),
    ky2: wp.array3d(dtype=wp.float32),
    kz2: wp.array3d(dtype=wp.float32),
    solvable: wp.array3d(dtype=wp.int32),
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    As: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if solvable[i, j, k] == 0:
        As[i, j, k] = 0.0
        return
    pc = s[i, j, k]
    acc = wp.float32(0.0)
    if i > 0:
        acc += kx2[i, j, k] * (pc - s[i - 1, j, k])
    if i + 1 < nx:
        acc += kx2[i + 1, j, k] * (pc - s[i + 1, j, k])
    if j > 0:
        acc += ky2[i, j, k] * (pc - s[i, j - 1, k])
    if j + 1 < ny:
        acc += ky2[i, j + 1, k] * (pc - s[i, j + 1, k])
    if k > 0:
        acc += kz2[i, j, k] * (pc - s[i, j, k - 1])
    if k + 1 < nz:
        acc += kz2[i, j, k + 1] * (pc - s[i, j, k + 1])
    As[i, j, k] = acc


@wp.kernel
def _cg_update_prz_kernel(
    p: wp.array3d(dtype=wp.float32),
    r: wp.array3d(dtype=wp.float32),
    z: wp.array3d(dtype=wp.float32),
    s: wp.array3d(dtype=wp.float32),
    As: wp.array3d(dtype=wp.float32),
    inv_diag: wp.array3d(dtype=wp.float32),
    solvable: wp.array3d(dtype=wp.int32),
    sigma: wp.array(dtype=wp.float32),
    sAs: wp.array(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if solvable[i, j, k] == 0:
        return
    denom = sAs[0]
    alpha = (sigma[0] / denom) if wp.abs(denom) > 1.0e-30 else wp.float32(0.0)
    p[i, j, k] = p[i, j, k] + alpha * s[i, j, k]
    rn = r[i, j, k] - alpha * As[i, j, k]
    r[i, j, k] = rn
    z[i, j, k] = inv_diag[i, j, k] * rn


@wp.kernel
def _cg_update_s_kernel(
    s: wp.array3d(dtype=wp.float32),
    z: wp.array3d(dtype=wp.float32),
    solvable: wp.array3d(dtype=wp.int32),
    sigma: wp.array(dtype=wp.float32),
    sigma_new: wp.array(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if solvable[i, j, k] == 0:
        return
    denom = sigma[0]
    beta = (sigma_new[0] / denom) if wp.abs(denom) > 1.0e-30 else wp.float32(0.0)
    s[i, j, k] = z[i, j, k] + beta * s[i, j, k]


@wp.kernel
def _ift_accum_rhs_grad_kernel(
    lam: wp.array3d(dtype=wp.float32),
    solvable: wp.array3d(dtype=wp.int32),
    rhs_grad: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    if solvable[i, j, k] != 0:
        rhs_grad[i, j, k] = rhs_grad[i, j, k] + lam[i, j, k]


@wp.kernel
def _ift_accum_k_grad_kernel(
    p: wp.array3d(dtype=wp.float32),
    lam: wp.array3d(dtype=wp.float32),
    axis: wp.int32,
    n_axis: wp.int32,
    k_grad: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord <= 0 or coord >= n_axis:
        return
    if axis == 0:
        dp = p[i, j, k] - p[i - 1, j, k]
        dl = lam[i, j, k] - lam[i - 1, j, k]
    elif axis == 1:
        dp = p[i, j, k] - p[i, j - 1, k]
        dl = lam[i, j, k] - lam[i, j - 1, k]
    else:
        dp = p[i, j, k] - p[i, j, k - 1]
        dl = lam[i, j, k] - lam[i, j, k - 1]
    k_grad[i, j, k] = k_grad[i, j, k] - dl * dp


# -------------------------------------------------------- Pressure apply + Ext


@wp.kernel
def _apply_pressure_face_kernel(
    u_star: wp.array3d(dtype=wp.float32),
    p: wp.array3d(dtype=wp.float32),
    inv_rho: wp.array3d(dtype=wp.float32),
    dt_over_dx: wp.float32,
    axis: wp.int32,
    n_axis: wp.int32,
    u_proj: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord > 0 and coord < n_axis:
        if axis == 0:
            dp = p[i, j, k] - p[i - 1, j, k]
        elif axis == 1:
            dp = p[i, j, k] - p[i, j - 1, k]
        else:
            dp = p[i, j, k] - p[i, j, k - 1]
        u_proj[i, j, k] = u_star[i, j, k] - dt_over_dx * inv_rho[i, j, k] * dp
    else:
        u_proj[i, j, k] = 0.0


@wp.kernel
def _mask_open_valid_kernel(
    valid_in: wp.array3d(dtype=wp.int32),
    axis: wp.int32,
    n_axis: wp.int32,
    valid_out: wp.array3d(dtype=wp.int32),
):
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord > 0 and coord < n_axis and valid_in[i, j, k] != 0:
        valid_out[i, j, k] = 1
    else:
        valid_out[i, j, k] = 0


@wp.kernel
def _extrap_mask_step_kernel(
    valid_in: wp.array3d(dtype=wp.int32),
    axis: wp.int32,
    n_axis: wp.int32,
    sx: wp.int32,
    sy: wp.int32,
    sz: wp.int32,
    valid_out: wp.array3d(dtype=wp.int32),
    changed: wp.array(dtype=wp.int32),
):
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord <= 0 or coord >= n_axis:
        valid_out[i, j, k] = 0
        return
    if valid_in[i, j, k] != 0:
        valid_out[i, j, k] = 1
        return
    c = wp.int32(0)
    if i > 0:
        c += valid_in[i - 1, j, k]
    if i + 1 < sx:
        c += valid_in[i + 1, j, k]
    if j > 0:
        c += valid_in[i, j - 1, k]
    if j + 1 < sy:
        c += valid_in[i, j + 1, k]
    if k > 0:
        c += valid_in[i, j, k - 1]
    if k + 1 < sz:
        c += valid_in[i, j, k + 1]
    if c > 0:
        valid_out[i, j, k] = 1
        wp.atomic_add(changed, 0, 1)
    else:
        valid_out[i, j, k] = 0


@wp.kernel
def _extrap_values_pair_kernel(
    u_in: wp.array3d(dtype=wp.float32),
    u_old_in: wp.array3d(dtype=wp.float32),
    valid_in: wp.array3d(dtype=wp.int32),
    axis: wp.int32,
    n_axis: wp.int32,
    sx: wp.int32,
    sy: wp.int32,
    sz: wp.int32,
    u_out: wp.array3d(dtype=wp.float32),
    u_old_out: wp.array3d(dtype=wp.float32),
):
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord <= 0 or coord >= n_axis:
        u_out[i, j, k] = 0.0
        u_old_out[i, j, k] = 0.0
        return
    if valid_in[i, j, k] != 0:
        u_out[i, j, k] = u_in[i, j, k]
        u_old_out[i, j, k] = u_old_in[i, j, k]
        return
    c = wp.int32(0)
    su = wp.float32(0.0)
    so = wp.float32(0.0)
    if i > 0 and valid_in[i - 1, j, k] != 0:
        c += 1
        su += u_in[i - 1, j, k]
        so += u_old_in[i - 1, j, k]
    if i + 1 < sx and valid_in[i + 1, j, k] != 0:
        c += 1
        su += u_in[i + 1, j, k]
        so += u_old_in[i + 1, j, k]
    if j > 0 and valid_in[i, j - 1, k] != 0:
        c += 1
        su += u_in[i, j - 1, k]
        so += u_old_in[i, j - 1, k]
    if j + 1 < sy and valid_in[i, j + 1, k] != 0:
        c += 1
        su += u_in[i, j + 1, k]
        so += u_old_in[i, j + 1, k]
    if k > 0 and valid_in[i, j, k - 1] != 0:
        c += 1
        su += u_in[i, j, k - 1]
        so += u_old_in[i, j, k - 1]
    if k + 1 < sz and valid_in[i, j, k + 1] != 0:
        c += 1
        su += u_in[i, j, k + 1]
        so += u_old_in[i, j, k + 1]
    if c > 0:
        inv_c = 1.0 / wp.float32(c)
        u_out[i, j, k] = su * inv_c
        u_old_out[i, j, k] = so * inv_c
    else:
        u_out[i, j, k] = u_in[i, j, k]
        u_old_out[i, j, k] = u_old_in[i, j, k]


# ------------------------------------------------------- G2P, Jitter, RK3 ops


@wp.kernel
def _g2p_kernel(
    pos: wp.array(dtype=wp.vec3f),
    vel: wp.array(dtype=wp.vec3f),
    u: wp.array3d(dtype=wp.float32),
    v: wp.array3d(dtype=wp.float32),
    w: wp.array3d(dtype=wp.float32),
    u_old: wp.array3d(dtype=wp.float32),
    v_old: wp.array3d(dtype=wp.float32),
    w_old: wp.array3d(dtype=wp.float32),
    inv_dx: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    flip_blend: wp.float32,
    use_pic: wp.int32,
    vel_next: wp.array(dtype=wp.vec3f),
):
    p = wp.tid()
    gp = pos[p] * inv_dx
    u_new = _sample_mac_vel(u, v, w, gp, nx, ny, nz)
    if use_pic != 0:
        vel_next[p] = u_new
    else:
        u_old_p = _sample_mac_vel(u_old, v_old, w_old, gp, nx, ny, nz)
        vel_next[p] = (
            flip_blend * (vel[p] + (u_new - u_old_p))
            + (1.0 - flip_blend) * u_new
        )


@wp.func
def _splitmix64(x: wp.uint64) -> wp.uint64:
    x = x + wp.uint64(0x9E3779B97F4A7C15)
    x = (x ^ (x >> wp.uint64(30))) * wp.uint64(0xBF58476D1CE4E5B9)
    x = (x ^ (x >> wp.uint64(27))) * wp.uint64(0x94D049BB133111EB)
    return x ^ (x >> wp.uint64(31))


@wp.func
def _reverse_bits32(v: wp.uint32) -> wp.uint32:
    v = ((v >> wp.uint32(1)) & wp.uint32(0x55555555)) | (
        (v & wp.uint32(0x55555555)) << wp.uint32(1)
    )
    v = ((v >> wp.uint32(2)) & wp.uint32(0x33333333)) | (
        (v & wp.uint32(0x33333333)) << wp.uint32(2)
    )
    v = ((v >> wp.uint32(4)) & wp.uint32(0x0F0F0F0F)) | (
        (v & wp.uint32(0x0F0F0F0F)) << wp.uint32(4)
    )
    v = ((v >> wp.uint32(8)) & wp.uint32(0x00FF00FF)) | (
        (v & wp.uint32(0x00FF00FF)) << wp.uint32(8)
    )
    return (v >> wp.uint32(16)) | (v << wp.uint32(16))


@wp.func
def _laine_karras_perm(v: wp.uint32, key: wp.uint32) -> wp.uint32:
    v = v ^ (v * wp.uint32(0x3D20ADEA))
    v = v + key
    v = v * ((key >> wp.uint32(16)) | wp.uint32(1))
    v = v ^ (v * wp.uint32(0x05526C56))
    v = v ^ (v * wp.uint32(0x53A22864))
    return v


@wp.kernel
def _sobol_owen_xi_kernel(
    particle_id: wp.array(dtype=wp.int64),
    substep_index: wp.uint32,
    salted_point: wp.uint64,
    salted_shuffle: wp.uint64,
    xi_out: wp.array(dtype=wp.float32),
):
    p = wp.tid()
    pid = wp.uint64(particle_id[p])
    key_point = wp.uint32(_splitmix64(pid ^ salted_point) >> wp.uint64(32))
    key_shuffle = wp.uint32(_splitmix64(pid ^ salted_shuffle) >> wp.uint64(32))
    shuffled = _reverse_bits32(
        _laine_karras_perm(_reverse_bits32(substep_index), key_shuffle)
    )
    scrambled = _laine_karras_perm(shuffled, key_point)
    bits = _reverse_bits32(scrambled)
    xi_out[p] = wp.float32(
        wp.float64(bits) * wp.float64(2.3283064365386963e-10) - wp.float64(0.5)
    )


@wp.kernel
def _jitter_update_kernel(
    vel_next: wp.array(dtype=wp.vec3f),
    dt_resid: wp.array(dtype=wp.float32),
    xi: wp.array(dtype=wp.float32),
    dt: wp.float32,
    dx: wp.float32,
    jitter_strength: wp.float32,
    st_enabled: wp.int32,
    adaptive_gamma: wp.int32,
    dt_act_out: wp.array(dtype=wp.float32),
    dt_resid_next: wp.array(dtype=wp.float32),
):
    p = wp.tid()
    jit = wp.float32(0.0)
    if st_enabled != 0 and jitter_strength > 0.0:
        gamma = _particle_gamma(
            vel_next[p], dt, dx, jitter_strength, adaptive_gamma
        )
        jit = gamma * xi[p] * dt
    raw = dt + dt_resid[p] + jit
    act = wp.clamp(raw, 0.0, 2.0 * dt)
    dt_act_out[p] = act
    dt_resid_next[p] = dt + dt_resid[p] - act


@wp.kernel
def _grid_abs_max_kernel(
    arr: wp.array3d(dtype=wp.float32),
    out_max: wp.array(dtype=wp.float32),
    slot: wp.int32,
):
    i, j, k = wp.tid()
    wp.atomic_max(out_max, slot, wp.abs(arr[i, j, k]))


@wp.kernel
def _vel_max_speed_kernel(
    vel: wp.array(dtype=wp.vec3f),
    out_max: wp.array(dtype=wp.float32),
):
    p = wp.tid()
    v = vel[p]
    spd = wp.sqrt(wp.dot(v, v))
    wp.atomic_max(out_max, 0, spd)


@wp.kernel
def _compute_nsub_kernel(
    dt_act: wp.array(dtype=wp.float32),
    scale: wp.float32,
    nsub_out: wp.array(dtype=wp.int32),
    max_nsub_out: wp.array(dtype=wp.int32),
):
    p = wp.tid()
    n = wp.int32(wp.ceil(scale * wp.abs(dt_act[p])))
    if n < 1:  # noqa: PLR1730
        n = 1
    nsub_out[p] = n
    wp.atomic_max(max_nsub_out, 0, n)


@wp.kernel
def _rk3_substep_kernel(
    pos_in: wp.array(dtype=wp.vec3f),
    u: wp.array3d(dtype=wp.float32),
    v: wp.array3d(dtype=wp.float32),
    w: wp.array3d(dtype=wp.float32),
    dt_act: wp.array(dtype=wp.float32),
    nsub: wp.array(dtype=wp.int32),
    step_idx: wp.int32,
    inv_dx: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    clamp_lo: wp.vec3f,
    clamp_hi: wp.vec3f,
    pos_out: wp.array(dtype=wp.vec3f),
):
    p = wp.tid()
    p0 = pos_in[p]
    if step_idx < nsub[p]:
        h = dt_act[p] / wp.float32(nsub[p])
        k1 = _sample_mac_vel(u, v, w, p0 * inv_dx, nx, ny, nz)
        k2 = _sample_mac_vel(
            u, v, w, (p0 + 0.5 * h * k1) * inv_dx, nx, ny, nz
        )
        k3 = _sample_mac_vel(
            u, v, w, (p0 + 0.75 * h * k2) * inv_dx, nx, ny, nz
        )
        p1 = p0 + h * (2.0 * k1 + 3.0 * k2 + 4.0 * k3) * (1.0 / 9.0)
    else:
        p1 = p0
    pos_out[p] = wp.vec3f(
        wp.clamp(p1[0], clamp_lo[0], clamp_hi[0]),
        wp.clamp(p1[1], clamp_lo[1], clamp_hi[1]),
        wp.clamp(p1[2], clamp_lo[2], clamp_hi[2]),
    )


# ============================================================ Python wrappers


def _active_tape(tape: wp.Tape | None) -> wp.Tape | None:
    if tape is not None:
        return tape
    return wp._src.context.runtime.tape


def p2g(
    state: ParticleState,
    cfg: WarpConfig,
    dt_prev: float,
    device: str,
    *,
    requires_grad: bool = False,
) -> P2GResult:
    """Slab-integrated 4D->3D P2G deposition with temporal kernel W_T."""
    nx, ny, nz = cfg.resolution
    su = (nx + 1, ny, nz)
    sv = (nx, ny + 1, nz)
    sw = (nx, ny, nz + 1)
    sc = (nx, ny, nz)

    u_m = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    u_p = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_m = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_p = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_m = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_p = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)
    c_m = wp.zeros(sc, dtype=wp.float32, device=device, requires_grad=requires_grad)

    dt_prev_safe = max(float(dt_prev), 1e-12)
    if state.count > 0:
        wp.launch(
            _p2g_scatter_kernel,
            dim=state.count,
            inputs=[
                state.pos,
                state.vel,
                state.dt_resid,
                float(1.0 / cfg.dx),
                float(cfg.dx),
                float(dt_prev),
                float(1.0 / dt_prev_safe),
                1 if cfg.st_enabled else 0,
                1 if cfg.exact_temporal_norm else 0,
                float(cfg.jitter_strength),
                1 if cfg.adaptive_gamma else 0,
                nx,
                ny,
                nz,
            ],
            outputs=[u_m, u_p, v_m, v_p, w_m, w_p, c_m],
            device=device,
        )

    u = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    u_old = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    u_phi = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    u_valid = wp.zeros(su, dtype=wp.int32, device=device, requires_grad=False)

    v = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_old = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_phi = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_valid = wp.zeros(sv, dtype=wp.int32, device=device, requires_grad=False)

    w = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_old = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_phi = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_valid = wp.zeros(sw, dtype=wp.int32, device=device, requires_grad=False)

    c_phi = wp.zeros(sc, dtype=wp.float32, device=device, requires_grad=requires_grad)
    active = wp.zeros(sc, dtype=wp.int32, device=device, requires_grad=False)

    inv_eta_m0 = float(1.0 / (cfg.eta_phi * cfg.m0))
    eps_m = float(cfg.eps_m)

    for sh, m_g, p_g, vel_g, old_g, phi_g, val_g in (
        (su, u_m, u_p, u, u_old, u_phi, u_valid),
        (sv, v_m, v_p, v, v_old, v_phi, v_valid),
        (sw, w_m, w_p, w, w_old, w_phi, w_valid),
    ):
        wp.launch(
            _p2g_finalize_face_kernel,
            dim=sh,
            inputs=[m_g, p_g, eps_m, inv_eta_m0],
            outputs=[vel_g, old_g, phi_g, val_g],
            device=device,
        )

    wp.launch(
        _p2g_finalize_cell_kernel,
        dim=sc,
        inputs=[c_m, inv_eta_m0],
        outputs=[c_phi, active],
        device=device,
    )

    return P2GResult(
        u=u,
        v=v,
        w=w,
        u_old=u_old,
        v_old=v_old,
        w_old=w_old,
        u_phi=u_phi,
        v_phi=v_phi,
        w_phi=w_phi,
        c_phi=c_phi,
        u_valid=u_valid,
        v_valid=v_valid,
        w_valid=w_valid,
        active=active,
        accumulators=(u_m, u_p, v_m, v_p, w_m, w_p, c_m),
    )


def apply_gravity_and_build_ppe(
    u: wp.array,
    v: wp.array,
    w: wp.array,
    u_phi: wp.array,
    v_phi: wp.array,
    w_phi: wp.array,
    active: wp.array,
    cfg: WarpConfig,
    dt: float,
    device: str,
    *,
    requires_grad: bool = False,
):
    """Apply gravity, enforce closed-box walls, and assemble PPE (k2, rhs)."""
    nx, ny, nz = cfg.resolution
    su = (nx + 1, ny, nz)
    sv = (nx, ny + 1, nz)
    sw = (nx, ny, nz + 1)
    sc = (nx, ny, nz)

    u_star = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_star = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_star = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)

    inv_rho_u = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    inv_rho_v = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    inv_rho_w = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)

    kx2 = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    ky2 = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    kz2 = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)

    dt_over_dx2 = float(dt / (cfg.dx * cfg.dx))
    rho = float(cfg.rho)
    eps_rho = float(cfg.eps_rho)
    gx, gy, gz = cfg.gravity

    for axis, n_ax, sh, vel_in, phi_in, g_comp, vel_out, inv_out, k_out in (
        (0, nx, su, u, u_phi, gx, u_star, inv_rho_u, kx2),
        (1, ny, sv, v, v_phi, gy, v_star, inv_rho_v, ky2),
        (2, nz, sw, w, w_phi, gz, w_star, inv_rho_w, kz2),
    ):
        wp.launch(
            _prep_face_kernel,
            dim=sh,
            inputs=[
                vel_in,
                phi_in,
                float(g_comp * dt),
                rho,
                eps_rho,
                dt_over_dx2,
                axis,
                n_ax,
            ],
            outputs=[vel_out, inv_out, k_out],
            device=device,
        )

    rhs = wp.zeros(sc, dtype=wp.float32, device=device, requires_grad=requires_grad)
    wp.launch(
        _build_rhs_kernel,
        dim=sc,
        inputs=[u_star, v_star, w_star, active, float(1.0 / cfg.dx)],
        outputs=[rhs],
        device=device,
    )
    return u_star, v_star, w_star, inv_rho_u, inv_rho_v, inv_rho_w, kx2, ky2, kz2, rhs


def _jacobi_cg_solve(
    rhs: wp.array,
    kx2: wp.array,
    ky2: wp.array,
    kz2: wp.array,
    active: wp.array,
    p_out: wp.array,
    solvable_out: wp.array,
    *,
    tol: float,
    max_iter: int,
    check_every: int,
    device: str,
    workspace: CGWorkspace | None = None,
) -> tuple[int, float]:
    """Matrix-free Jacobi-PCG on the frozen active mask (never recorded on tape)."""
    nx, ny, nz = rhs.shape
    sc = (nx, ny, nz)
    ws = workspace if (workspace is not None and workspace.shape == sc) else CGWorkspace(sc, device)

    wp.launch(
        _cg_setup_kernel,
        dim=sc,
        inputs=[rhs, kx2, ky2, kz2, active],
        outputs=[solvable_out, ws.inv_diag, p_out, ws.r, ws.z, ws.s],
        device=device,
        record_tape=False,
    )

    b_sq = float(wp.utils.array_inner(ws.r, ws.r))
    b_norm = math.sqrt(max(b_sq, 0.0))
    if b_norm < 1e-30:
        return 0, 0.0

    wp.utils.array_inner(ws.z, ws.r, out=ws.sigma)
    sigma_cur = ws.sigma
    sigma_nxt = ws.sigma_new

    rel = 1.0
    it = 0
    for it in range(1, max_iter + 1):
        wp.launch(
            _cg_apply_laplacian_kernel,
            dim=sc,
            inputs=[ws.s, kx2, ky2, kz2, solvable_out, nx, ny, nz],
            outputs=[ws.As],
            device=device,
            record_tape=False,
        )
        wp.utils.array_inner(ws.s, ws.As, out=ws.sAs)
        wp.launch(
            _cg_update_prz_kernel,
            dim=sc,
            inputs=[
                p_out, ws.r, ws.z, ws.s, ws.As, ws.inv_diag,
                solvable_out, sigma_cur, ws.sAs,
            ],
            device=device,
            record_tape=False,
        )
        wp.utils.array_inner(ws.z, ws.r, out=sigma_nxt)
        wp.launch(
            _cg_update_s_kernel,
            dim=sc,
            inputs=[ws.s, ws.z, solvable_out, sigma_cur, sigma_nxt],
            device=device,
            record_tape=False,
        )
        sigma_cur, sigma_nxt = sigma_nxt, sigma_cur

        if it % check_every == 0 or it == max_iter:
            r_sq = float(wp.utils.array_inner(ws.r, ws.r))
            rel = math.sqrt(max(r_sq, 0.0)) / b_norm
            if rel <= tol or not math.isfinite(rel):
                break

    return it, rel


def pressure_solve_ift(
    rhs: wp.array,
    kx2: wp.array,
    ky2: wp.array,
    kz2: wp.array,
    active: wp.array,
    cfg: WarpConfig,
    device: str,
    *,
    tape: wp.Tape | None = None,
    workspace: CGWorkspace | None = None,
    adj_diag_out: list[tuple[int, float]] | StepInfo | None = None,
) -> tuple[wp.array, wp.array, int, float]:
    """Solve A(k) p = rhs via Jacobi-CG and register its exact IFT adjoint.

    Given upstream cotangent ``p_bar = dL/dp``, solves the symmetric system
    ``A(k) lam = p_bar * solvable`` and accumulates:
      - ``rhs.grad += lam``
      - ``k_e.grad -= (lam_+ - lam_-) * (p_+ - p_-)`` on every interior face.
    """
    sc = rhs.shape
    nx, ny, nz = sc
    need_grad = bool(
        rhs.requires_grad
        or kx2.requires_grad
        or ky2.requires_grad
        or kz2.requires_grad
    )
    p = wp.zeros(sc, dtype=wp.float32, device=device, requires_grad=need_grad)
    solvable = wp.zeros(sc, dtype=wp.int32, device=device, requires_grad=False)

    iters, rel = _jacobi_cg_solve(
        rhs, kx2, ky2, kz2, active, p, solvable,
        tol=float(cfg.pcg_tol),
        max_iter=int(cfg.pcg_max_iter),
        check_every=int(cfg.check_every),
        device=device,
        workspace=workspace,
    )

    t = _active_tape(tape)
    if t is not None and need_grad:
        adj_tol = float(cfg.adj_pcg_tol if cfg.adj_pcg_tol is not None else cfg.pcg_tol)
        adj_max_iter = int(
            cfg.adj_pcg_max_iter if cfg.adj_pcg_max_iter is not None else cfg.pcg_max_iter
        )
        su = kx2.shape
        sv = ky2.shape
        sw = kz2.shape

        def _backward():
            lam = wp.zeros(sc, dtype=wp.float32, device=device, requires_grad=False)
            solv_adj = wp.zeros(sc, dtype=wp.int32, device=device, requires_grad=False)
            a_iters, a_rel = _jacobi_cg_solve(
                p.grad, kx2, ky2, kz2, solvable, lam, solv_adj,
                tol=adj_tol,
                max_iter=adj_max_iter,
                check_every=int(cfg.check_every),
                device=device,
                workspace=workspace,
            )
            if adj_diag_out is not None:
                if isinstance(adj_diag_out, StepInfo):
                    adj_diag_out.adj_pcg_iters.append(a_iters)
                    adj_diag_out.adj_pcg_rel_residuals.append(a_rel)
                else:
                    adj_diag_out.append((a_iters, a_rel))
            if rhs.grad is not None:
                wp.launch(
                    _ift_accum_rhs_grad_kernel,
                    dim=sc,
                    inputs=[lam, solvable],
                    outputs=[rhs.grad],
                    device=device,
                    record_tape=False,
                )
            if kx2.grad is not None:
                wp.launch(
                    _ift_accum_k_grad_kernel,
                    dim=su,
                    inputs=[p, lam, 0, nx],
                    outputs=[kx2.grad],
                    device=device,
                    record_tape=False,
                )
            if ky2.grad is not None:
                wp.launch(
                    _ift_accum_k_grad_kernel,
                    dim=sv,
                    inputs=[p, lam, 1, ny],
                    outputs=[ky2.grad],
                    device=device,
                    record_tape=False,
                )
            if kz2.grad is not None:
                wp.launch(
                    _ift_accum_k_grad_kernel,
                    dim=sw,
                    inputs=[p, lam, 2, nz],
                    outputs=[kz2.grad],
                    device=device,
                    record_tape=False,
                )

        tracked = [a for a in (rhs, kx2, ky2, kz2, p) if a.requires_grad]
        t.record_func(_backward, tracked)

    return p, solvable, iters, rel


def apply_pressure(
    u_star: wp.array,
    v_star: wp.array,
    w_star: wp.array,
    p: wp.array,
    inv_rho_u: wp.array,
    inv_rho_v: wp.array,
    inv_rho_w: wp.array,
    cfg: WarpConfig,
    dt: float,
    device: str,
    *,
    requires_grad: bool = False,
) -> tuple[wp.array, wp.array, wp.array]:
    """Subtract dt / rho_f * grad(p) on interior faces; zero closed walls."""
    nx, ny, nz = cfg.resolution
    su = (nx + 1, ny, nz)
    sv = (nx, ny + 1, nz)
    sw = (nx, ny, nz + 1)
    u_proj = wp.zeros(su, dtype=wp.float32, device=device, requires_grad=requires_grad)
    v_proj = wp.zeros(sv, dtype=wp.float32, device=device, requires_grad=requires_grad)
    w_proj = wp.zeros(sw, dtype=wp.float32, device=device, requires_grad=requires_grad)
    dt_over_dx = float(dt / cfg.dx)

    for axis, n_ax, sh, us, ir, up in (
        (0, nx, su, u_star, inv_rho_u, u_proj),
        (1, ny, sv, v_star, inv_rho_v, v_proj),
        (2, nz, sw, w_star, inv_rho_w, w_proj),
    ):
        wp.launch(
            _apply_pressure_face_kernel,
            dim=sh,
            inputs=[us, p, ir, dt_over_dx, axis, n_ax],
            outputs=[up],
            device=device,
        )

    return u_proj, v_proj, w_proj


def _extrapolate_component_pair(
    u_init: wp.array,
    u_old_init: wp.array,
    valid_init: wp.array,
    axis: int,
    n_axis: int,
    layers: int,
    device: str,
    *,
    requires_grad: bool,
) -> tuple[wp.array, wp.array, list[wp.array]]:
    """Layered neighbor-averaging extrapolation of (u, u_old) on one MAC axis."""
    sh = u_init.shape
    sx, sy, sz = sh
    valid_cur = wp.zeros(sh, dtype=wp.int32, device=device, requires_grad=False)
    wp.launch(
        _mask_open_valid_kernel,
        dim=sh,
        inputs=[valid_init, axis, n_axis],
        outputs=[valid_cur],
        device=device,
        record_tape=False,
    )
    if layers <= 0:
        return u_init, u_old_init, [valid_cur]

    changed = wp.zeros(1, dtype=wp.int32, device=device, requires_grad=False)
    keep: list[wp.array] = [valid_cur]

    if requires_grad:
        u_cur = u_init
        o_cur = u_old_init
        for _ in range(layers):
            changed.zero_()
            valid_nxt = wp.zeros(sh, dtype=wp.int32, device=device, requires_grad=False)
            wp.launch(
                _extrap_mask_step_kernel,
                dim=sh,
                inputs=[valid_cur, axis, n_axis, sx, sy, sz],
                outputs=[valid_nxt, changed],
                device=device,
                record_tape=False,
            )
            if int(changed.numpy()[0]) == 0:
                break
            u_nxt = wp.zeros(sh, dtype=wp.float32, device=device, requires_grad=True)
            o_nxt = wp.zeros(sh, dtype=wp.float32, device=device, requires_grad=True)
            wp.launch(
                _extrap_values_pair_kernel,
                dim=sh,
                inputs=[u_cur, o_cur, valid_cur, axis, n_axis, sx, sy, sz],
                outputs=[u_nxt, o_nxt],
                device=device,
            )
            keep.extend([u_nxt, o_nxt, valid_nxt])
            u_cur, o_cur, valid_cur = u_nxt, o_nxt, valid_nxt
        return u_cur, o_cur, keep

    # Forward-only ping-pong without mutating caller inputs u_init / u_old_init.
    u_src, o_src = u_init, u_old_init
    u_a = wp.zeros(sh, dtype=wp.float32, device=device)
    u_b = wp.zeros(sh, dtype=wp.float32, device=device)
    o_a = wp.zeros(sh, dtype=wp.float32, device=device)
    o_b = wp.zeros(sh, dtype=wp.float32, device=device)
    v_a, v_b = valid_cur, wp.zeros(sh, dtype=wp.int32, device=device)
    ran = False
    for _ in range(layers):
        changed.zero_()
        wp.launch(
            _extrap_mask_step_kernel,
            dim=sh,
            inputs=[v_a, axis, n_axis, sx, sy, sz],
            outputs=[v_b, changed],
            device=device,
            record_tape=False,
        )
        if int(changed.numpy()[0]) == 0:
            break
        wp.launch(
            _extrap_values_pair_kernel,
            dim=sh,
            inputs=[u_src, o_src, v_a, axis, n_axis, sx, sy, sz],
            outputs=[u_a, o_a],
            device=device,
            record_tape=False,
        )
        ran = True
        u_src, u_a, u_b = u_a, u_b, u_a
        o_src, o_a, o_b = o_a, o_b, o_a
        v_a, v_b = v_b, v_a
    return (u_src, o_src, []) if ran else (u_init, u_old_init, [])


def extrapolate_valid_faces(
    u: wp.array,
    v: wp.array,
    w: wp.array,
    u_old: wp.array,
    v_old: wp.array,
    w_old: wp.array,
    u_valid: wp.array,
    v_valid: wp.array,
    w_valid: wp.array,
    cfg: WarpConfig,
    device: str,
    *,
    layers: int | None = None,
    requires_grad: bool = False,
):
    """Extrapolate projected velocities and FLIP baselines into invalid faces."""
    nx, ny, nz = cfg.resolution
    n_layers = cfg.extrap_layers if layers is None else int(layers)
    u_e, uo_e, ku = _extrapolate_component_pair(
        u, u_old, u_valid, 0, nx, n_layers, device, requires_grad=requires_grad
    )
    v_e, vo_e, kv = _extrapolate_component_pair(
        v, v_old, v_valid, 1, ny, n_layers, device, requires_grad=requires_grad
    )
    w_e, wo_e, kw = _extrapolate_component_pair(
        w, w_old, w_valid, 2, nz, n_layers, device, requires_grad=requires_grad
    )
    return u_e, v_e, w_e, uo_e, vo_e, wo_e, (ku + kv + kw)


def g2p(
    pos: wp.array,
    vel: wp.array,
    u: wp.array,
    v: wp.array,
    w: wp.array,
    u_old: wp.array,
    v_old: wp.array,
    w_old: wp.array,
    cfg: WarpConfig,
    device: str,
    *,
    requires_grad: bool = False,
) -> wp.array:
    """Trilinear MAC G2P transfer (FLIP/PIC blend or pure PIC)."""
    nx, ny, nz = cfg.resolution
    n = int(pos.shape[0])
    vel_next = wp.zeros(n, dtype=wp.vec3f, device=device, requires_grad=requires_grad)
    if n > 0:
        wp.launch(
            _g2p_kernel,
            dim=n,
            inputs=[
                pos,
                vel,
                u,
                v,
                w,
                u_old,
                v_old,
                w_old,
                float(1.0 / cfg.dx),
                nx,
                ny,
                nz,
                float(cfg.flip_blend),
                1 if cfg.transfer == "pic" else 0,
            ],
            outputs=[vel_next],
            device=device,
        )
    return vel_next


def compute_sobol_owen_xi(
    particle_id: wp.array,
    substep_index: int,
    seed: int,
    device: str,
) -> wp.array:
    """Stateless Owen-scrambled Sobol dim-0 deviates in [-1/2, 1/2).

    Bit-exact with ``stflip.sampling.temporal_xi``.
    """
    n = int(particle_id.shape[0])
    xi = wp.zeros(n, dtype=wp.float32, device=device, requires_grad=False)
    if n == 0:
        return xi
    point_salt = 0x9E3779B97F4A7C15
    shuffle_salt = 0xD6E8FEB86659FD93
    salted_point = (int(seed) ^ point_salt) & 0xFFFFFFFFFFFFFFFF
    salted_shuffle = (int(seed) ^ shuffle_salt) & 0xFFFFFFFFFFFFFFFF
    wp.launch(
        _sobol_owen_xi_kernel,
        dim=n,
        inputs=[
            particle_id,
            wp.uint32(int(substep_index) & 0xFFFFFFFF),
            wp.uint64(salted_point),
            wp.uint64(salted_shuffle),
        ],
        outputs=[xi],
        device=device,
        record_tape=False,
    )
    return xi


def update_temporal_jitter(
    vel_next: wp.array,
    dt_resid: wp.array,
    xi: wp.array,
    cfg: WarpConfig,
    dt: float,
    device: str,
    *,
    requires_grad: bool = False,
) -> tuple[wp.array, wp.array]:
    """Compute jittered per-particle advection time ``dt_act`` and carryover ``dt_resid``."""
    n = int(vel_next.shape[0])
    dt_act = wp.zeros(n, dtype=wp.float32, device=device, requires_grad=requires_grad)
    dt_resid_next = wp.zeros(n, dtype=wp.float32, device=device, requires_grad=requires_grad)
    if n > 0:
        wp.launch(
            _jitter_update_kernel,
            dim=n,
            inputs=[
                vel_next,
                dt_resid,
                xi,
                float(dt),
                float(cfg.dx),
                float(cfg.jitter_strength),
                1 if cfg.st_enabled else 0,
                1 if cfg.adaptive_gamma else 0,
            ],
            outputs=[dt_act, dt_resid_next],
            device=device,
        )
    return dt_act, dt_resid_next


def _grid_speed_bound(u: wp.array, v: wp.array, w: wp.array, device: str) -> float:
    max_buf = wp.zeros(3, dtype=wp.float32, device=device, requires_grad=False)
    wp.launch(_grid_abs_max_kernel, dim=u.shape, inputs=[u, max_buf, 0],
              device=device, record_tape=False)
    wp.launch(_grid_abs_max_kernel, dim=v.shape, inputs=[v, max_buf, 1],
              device=device, record_tape=False)
    wp.launch(_grid_abs_max_kernel, dim=w.shape, inputs=[w, max_buf, 2],
              device=device, record_tape=False)
    vals = max_buf.numpy()
    return math.sqrt(
        float(vals[0]) ** 2 + float(vals[1]) ** 2 + float(vals[2]) ** 2
    )


def advect_rk3(
    pos: wp.array,
    u: wp.array,
    v: wp.array,
    w: wp.array,
    dt_act: wp.array,
    cfg: WarpConfig,
    device: str,
    *,
    requires_grad: bool = False,
    nsub_override: wp.array | None = None,
    max_n_override: int | None = None,
) -> tuple[wp.array, list[wp.array]]:
    """Sub-stepped RK3 (Ralston) advection through MAC face grids."""
    n = int(pos.shape[0])
    if n == 0:
        return pos, []
    nx, ny, nz = cfg.resolution
    inv_dx = float(1.0 / cfg.dx)
    lo = wp.vec3f(*cfg.clamp_lo)
    hi = wp.vec3f(*cfg.clamp_hi)

    if nsub_override is not None and max_n_override is not None:
        nsub = nsub_override
        max_n = int(max_n_override)
    else:
        speed_bound = _grid_speed_bound(u, v, w, device)
        scale = float(speed_bound / (cfg.dx * cfg.cfl_local))
        nsub = wp.zeros(n, dtype=wp.int32, device=device, requires_grad=False)
        max_nsub = wp.zeros(1, dtype=wp.int32, device=device, requires_grad=False)
        wp.launch(
            _compute_nsub_kernel,
            dim=n,
            inputs=[dt_act, scale],
            outputs=[nsub, max_nsub],
            device=device,
            record_tape=False,
        )
        max_n = int(max_nsub.numpy()[0])

    if max_n <= 0:
        return pos, []

    keep: list[wp.array] = [nsub]
    if requires_grad:
        cur = pos
        for s in range(max_n):
            nxt = wp.zeros(n, dtype=wp.vec3f, device=device, requires_grad=True)
            wp.launch(
                _rk3_substep_kernel,
                dim=n,
                inputs=[cur, u, v, w, dt_act, nsub, s, inv_dx, nx, ny, nz, lo, hi],
                outputs=[nxt],
                device=device,
            )
            keep.append(nxt)
            cur = nxt
        return cur, keep

    # Forward-only ping-pong without mutating the caller's ``pos`` array.
    src = pos
    dst = wp.zeros(n, dtype=wp.vec3f, device=device, requires_grad=False)
    alt = wp.zeros(n, dtype=wp.vec3f, device=device, requires_grad=False)
    for s in range(max_n):
        wp.launch(
            _rk3_substep_kernel,
            dim=n,
            inputs=[src, u, v, w, dt_act, nsub, s, inv_dx, nx, ny, nz, lo, hi],
            outputs=[dst],
            device=device,
            record_tape=False,
        )
        src, dst, alt = dst, alt, dst
    return src, []


# =============================================================== Solver class


class WarpSTFLIPSolver:
    """Minimal differentiable 3D ST-FLIP solver in NVIDIA Warp (Phase R1)."""

    def __init__(self, cfg: WarpConfig, device: str = "auto"):
        self.cfg = cfg
        self.device = resolve_device(device)
        self.state = ParticleState.from_numpy(
            np.zeros((0, 3), dtype=np.float32),
            np.zeros((0, 3), dtype=np.float32),
            device=self.device,
            requires_grad=False,
        )
        self.dt_prev: float = cfg.frame_dt / max(cfg.cfl_target, 1.0)
        self.substep_index: int = 0
        self.time: float = 0.0
        self._cg_ws = CGWorkspace(cfg.resolution, self.device)
        self._last_grids: tuple[wp.array, wp.array, wp.array] | None = None

    def set_particles(
        self,
        pos: np.ndarray,
        vel: np.ndarray,
        dt_resid: np.ndarray | None = None,
        particle_id: np.ndarray | None = None,
        *,
        requires_grad: bool = False,
    ) -> None:
        self.state = ParticleState.from_numpy(
            pos, vel, dt_resid, particle_id,
            device=self.device,
            requires_grad=requires_grad,
        )
        self._last_grids = None

    def max_particle_speed(self, vel: wp.array | None = None) -> float:
        v = self.state.vel if vel is None else vel
        if int(v.shape[0]) == 0:
            return 0.0
        out = wp.zeros(1, dtype=wp.float32, device=self.device, requires_grad=False)
        wp.launch(
            _vel_max_speed_kernel,
            dim=int(v.shape[0]),
            inputs=[v],
            outputs=[out],
            device=self.device,
            record_tape=False,
        )
        return float(out.numpy()[0])

    def step_substep(
        self,
        state: ParticleState,
        dt: float,
        dt_prev: float,
        *,
        substep_index: int = 0,
        xi: wp.array | None = None,
        tape: wp.Tape | None = None,
        requires_grad: bool = False,
    ) -> tuple[ParticleState, StepInfo, tuple[wp.array, wp.array, wp.array], list]:
        """Execute one ST-FLIP substep (differentiable when ``requires_grad=True``)."""
        cfg = self.cfg
        dev = self.device
        keep: list = []

        p2g_res = p2g(state, cfg, dt_prev, dev, requires_grad=requires_grad)
        keep.append(p2g_res)

        (
            u_star, v_star, w_star,
            inv_rho_u, inv_rho_v, inv_rho_w,
            kx2, ky2, kz2, rhs,
        ) = apply_gravity_and_build_ppe(
            p2g_res.u, p2g_res.v, p2g_res.w,
            p2g_res.u_phi, p2g_res.v_phi, p2g_res.w_phi,
            p2g_res.active, cfg, dt, dev,
            requires_grad=requires_grad,
        )
        keep.extend([
            u_star, v_star, w_star,
            inv_rho_u, inv_rho_v, inv_rho_w,
            kx2, ky2, kz2, rhs,
        ])

        info = StepInfo(
            dt=float(dt),
            dt_prev=float(dt_prev),
            pcg_iters=0,
            pcg_rel_residual=0.0,
        )
        p_sol, solvable, pcg_iters, pcg_rel = pressure_solve_ift(
            rhs, kx2, ky2, kz2, p2g_res.active, cfg, dev,
            tape=tape,
            workspace=self._cg_ws,
            adj_diag_out=info,
        )
        info.pcg_iters = pcg_iters
        info.pcg_rel_residual = pcg_rel
        keep.extend([p_sol, solvable])

        u_proj, v_proj, w_proj = apply_pressure(
            u_star, v_star, w_star, p_sol,
            inv_rho_u, inv_rho_v, inv_rho_w,
            cfg, dt, dev,
            requires_grad=requires_grad,
        )
        keep.extend([u_proj, v_proj, w_proj])

        u_ext, v_ext, w_ext, uo_ext, vo_ext, wo_ext, ext_keep = extrapolate_valid_faces(
            u_proj, v_proj, w_proj,
            p2g_res.u_old, p2g_res.v_old, p2g_res.w_old,
            p2g_res.u_valid, p2g_res.v_valid, p2g_res.w_valid,
            cfg, dev,
            requires_grad=requires_grad,
        )
        keep.extend([u_ext, v_ext, w_ext, uo_ext, vo_ext, wo_ext])
        keep.extend(ext_keep)

        vel_next = g2p(
            state.pos, state.vel,
            u_ext, v_ext, w_ext,
            uo_ext, vo_ext, wo_ext,
            cfg, dev,
            requires_grad=requires_grad,
        )

        if xi is None:
            xi_arr = compute_sobol_owen_xi(
                state.particle_id, substep_index, cfg.seed, dev
            )
        else:
            xi_arr = xi
        keep.append(xi_arr)

        dt_act, dt_resid_next = update_temporal_jitter(
            vel_next, state.dt_resid, xi_arr, cfg, dt, dev,
            requires_grad=requires_grad,
        )
        keep.extend([dt_act, dt_resid_next])

        pos_next, adv_keep = advect_rk3(
            state.pos, u_ext, v_ext, w_ext, dt_act, cfg, dev,
            requires_grad=requires_grad,
        )
        keep.extend(adv_keep)

        next_state = ParticleState(
            pos=pos_next,
            vel=vel_next,
            dt_resid=dt_resid_next,
            particle_id=state.particle_id,
        )
        return next_state, info, (u_ext, v_ext, w_ext), keep

    def step_frame(self, *, dt_schedule: list[float] | None = None) -> FrameStats:
        """Advance one frame forward (non-differentiable), matching ``STFLIPSolver.step_frame``."""
        cfg = self.cfg
        stats = FrameStats()
        if self.state.count == 0:
            self.time += cfg.frame_dt
            stats.inactive_time_s = cfg.frame_dt
            return stats

        if dt_schedule is not None:
            for dt in dt_schedule:
                vmax_est = self.max_particle_speed()
                stats.particle_cfl_estimated_values.append(vmax_est * dt / cfg.dx)
                self.state, info, grids, _ = self.step_substep(
                    self.state, dt, self.dt_prev,
                    substep_index=self.substep_index,
                    requires_grad=False,
                )
                self._last_grids = grids
                self.dt_prev = dt
                self.substep_index += 1
                self.time += dt
                vmax = self.max_particle_speed()
                stats.particle_cfl_actual_values.append(vmax * dt / cfg.dx)
                stats.pcg_iters.append(info.pcg_iters)
                stats.pcg_rel_residuals.append(info.pcg_rel_residual)
                stats.steps += 1
                stats.dt_values.append(dt)
            stats.n_particles = self.state.count
            stats.max_speed = self.max_particle_speed()
            return stats

        t_rem = cfg.frame_dt
        vmax = self.max_particle_speed()
        while t_rem > 1e-9 * cfg.frame_dt:
            dt = min(cfg.cfl_target * cfg.dx / max(vmax, 1e-6), t_rem)
            dt = t_rem / math.ceil(t_rem / dt)
            stats.particle_cfl_estimated_values.append(vmax * dt / cfg.dx)
            self.state, info, grids, _ = self.step_substep(
                self.state, dt, self.dt_prev,
                substep_index=self.substep_index,
                requires_grad=False,
            )
            self._last_grids = grids
            self.dt_prev = dt
            self.substep_index += 1
            self.time += dt
            vmax = self.max_particle_speed()
            stats.particle_cfl_actual_values.append(vmax * dt / cfg.dx)
            stats.pcg_iters.append(info.pcg_iters)
            stats.pcg_rel_residuals.append(info.pcg_rel_residual)
            stats.steps += 1
            stats.dt_values.append(dt)
            t_rem -= dt
        stats.n_particles = self.state.count
        stats.max_speed = vmax
        return stats

    def unroll_differentiable(
        self,
        initial_state: ParticleState,
        dt_schedule: list[float],
        dt_prev_init: float,
        *,
        start_substep_index: int = 0,
        xi_list: list[wp.array] | None = None,
        tape: wp.Tape | None = None,
    ) -> tuple[ParticleState, list[ParticleState], list[StepInfo], list]:
        """Unroll ``len(dt_schedule)`` substeps on a frozen ``dt`` schedule."""
        cur = initial_state
        dt_prev = float(dt_prev_init)
        states: list[ParticleState] = [cur]
        infos: list[StepInfo] = []
        keep_all: list = []

        for idx, dt in enumerate(dt_schedule):
            xi = None if xi_list is None else xi_list[idx]
            cur, info, grids, keep = self.step_substep(
                cur,
                float(dt),
                dt_prev,
                substep_index=start_substep_index + idx,
                xi=xi,
                tape=tape,
                requires_grad=True,
            )
            self._last_grids = grids
            states.append(cur)
            infos.append(info)
            keep_all.extend(keep)
            dt_prev = float(dt)

        return cur, states, infos, keep_all

    def get_render_particles(self) -> tuple[np.ndarray, np.ndarray]:
        """Positions re-synchronised to global time by advecting ``dt_resid``."""
        if self.state.count == 0 or self._last_grids is None:
            return self.state.pos.numpy().copy(), self.state.vel.numpy().copy()
        u, v, w = self._last_grids
        resynced, _ = advect_rk3(
            self.state.pos, u, v, w, self.state.dt_resid,
            self.cfg, self.device, requires_grad=False,
        )
        return resynced.numpy().copy(), self.state.vel.numpy().copy()

    def synchronize(self) -> None:
        wp.synchronize_device(self.device)
