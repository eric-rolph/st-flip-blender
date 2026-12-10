"""Phase R3.5: 2-Stage (Pre- + Post-Projection) Multi-Scale Z2 x Z2-Equivariant
Hybrid ST-FLIP Neural Corrector.

Directly tests whether upgrading Phase R3's single-stage post-projection 3D
corrector (``stflip/diff/r3_corrector.py``, which stays untouched for historical
reproducibility) clears the pre-registered R3 accuracy gate while preserving
``>= 4x`` wall-clock speedup over ``64 x 32 x 64`` CFL-1 ST-FLIP:

1. **Two-stage physics-coupled architecture (pure NVIDIA Warp, zero PyTorch):**
   - **Stage 1 (Pre-projection subgrid momentum/force corrector):** Applied to
     P2G velocities ``(u, v, w)`` *before* ``apply_gravity_and_build_ppe`` ->
     ``pressure_solve_ift`` -> ``apply_pressure``. Any injected subgrid curl,
     shear, or kinetic energy is automatically Helmholtz-projected onto the
     exact divergence-free + wall-normal-zero manifold, while exact IFT adjoint
     gradients flow cleanly back through pressure projection into pre-stage
     weights.
   - **Stage 2 (Post-projection fine velocity corrector):** Applied to
     projected velocities ``(u_proj, v_proj, w_proj)`` *after* pressure
     projection and *before* extrapolation / G2P / RK3.
2. **Multi-scale dilated 3x3x3 receptive field + explicit physical invariants:**
   - Each stage uses a 3-layer ``Z2 x Z2``-equivariant 3D ConvNet with
     dilations ``(1, 2, 1)`` (total receptive field ``9 x 9 x 9`` cells, zero
     extra parameters vs. R3's ``7 x 7 x 7``), exact horizontal reflection
     equivariance, zero output bias, and **strictly zero-initialized final
     layers** (epoch 0 = bit-for-bit identical coarse CFL-4 ST-FLIP).
   - Cell features include normalized velocity, velocity increment (post),
     fluid fraction ``c_phi``, normalized pressure (post) / dimensionless
     divergence (pre), exact cell-centered vorticity ``(wx, wy, wz)`` and
     guarded ``|omega|``, guarded speed ``|u|``, and free-surface normal
     ``grad(c_phi)`` — all with exact ``Z2 x Z2`` reflection parities.
3. **Richer multi-scene training bank (Train Family A+, 4 scenes)** paired with
   the **100% identical Held-Out Family B (3 unseen scenes)** from R3 for an
   exact apples-to-apples comparison:
   - Train Family A+: ``left_dam_break``, ``center_column_drop``,
     ``tall_pillar_collapse``, ``corner_wave``.
   - Held-Out Family B (identical to R3): ``shifted_dam_break``,
     ``two_sided_slosh``, ``elevated_drop``.
4. **Balanced KE + surface-height PSD loss weights** (using 32-bin soft height
   & PSD aligned with ``eval_nx = 32`` during training while keeping evaluation
   metrics 100% identical to R3's ``compare_rollout_statistics``).

All verdicts are computed programmatically from the pre-registered R3 gate
criteria across 3 independent training seeds (``0, 1, 2``) with zero seed
cherry-picking and zero held-out peeking.
"""

from __future__ import annotations

import io
import json
import math
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import warp as wp

from .r3_corrector import (
    GRAVITY_MAG,
    N_XBINS,
    N_ZBINS,
    SceneSpec,
    _aggregate_multiseed_reports,
    _aggregate_split_metrics,
    _count_equivariant_dof,
    _hidden_parities,
    _linear_hat_weights,
    _mask_equivariant_bias_kernel,
    _rfft_power_grad,
    _symmetrize_conv_weights_kernel,
    build_r3_scene_suite,
    compare_rollout_statistics,
    compute_frame_statistics,
)
from .warp_core import (
    ParticleState,
    StepInfo,
    WarpConfig,
    WarpSTFLIPSolver,
    advect_rk3,
    apply_gravity_and_build_ppe,
    apply_pressure,
    compute_sobol_owen_xi,
    extrapolate_valid_faces,
    g2p,
    p2g,
    pressure_solve_ift,
    resolve_device,
    update_temporal_jitter,
)

# ============================================================== Warp NN kernels


@wp.func
def _uc_at(
    u: wp.array3d(dtype=wp.float32), i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    return 0.5 * (u[i, j, k] + u[i + 1, j, k])


@wp.func
def _vc_at(
    v: wp.array3d(dtype=wp.float32), i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    return 0.5 * (v[i, j, k] + v[i, j + 1, k])


@wp.func
def _wc_at(
    w: wp.array3d(dtype=wp.float32), i: wp.int32, j: wp.int32, k: wp.int32
) -> wp.float32:
    return 0.5 * (w[i, j, k] + w[i, j, k + 1])


@wp.kernel
def _extract_pre_features_kernel(
    u: wp.array3d(dtype=wp.float32),
    v: wp.array3d(dtype=wp.float32),
    w: wp.array3d(dtype=wp.float32),
    c_phi: wp.array3d(dtype=wp.float32),
    inv_u_scale: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    feat_out: wp.array4d(dtype=wp.float32),
    halo_out: wp.array3d(dtype=wp.int32),
):
    """Extract 13 Z2xZ2-equivariant pre-projection cell features + fluid halo.

    Channels (parities under x->-x, y->-y):
      0: uc (-,+)       1: vc (+,-)       2: wc (+,+)
      3: c_phi (+,+)    4: div_u (+,+)
      5: omega_x (+,-)  6: omega_y (-,+)  7: omega_z (-,-)
      8: |omega| (+,+)  9: |u| (+,+)
     10: dphi/dx (-,+) 11: dphi/dy (+,-) 12: dphi/dz (+,+)
    """
    i, j, k = wp.tid()
    im = wp.max(i - 1, 0)
    ip = wp.min(i + 1, nx - 1)
    jm = wp.max(j - 1, 0)
    jp = wp.min(j + 1, ny - 1)
    km = wp.max(k - 1, 0)
    kp = wp.min(k + 1, nz - 1)

    uc = _uc_at(u, i, j, k) * inv_u_scale
    vc = _vc_at(v, i, j, k) * inv_u_scale
    wc = _wc_at(w, i, j, k) * inv_u_scale
    phi = c_phi[i, j, k]

    div_u = (
        (u[i + 1, j, k] - u[i, j, k])
        + (v[i, j + 1, k] - v[i, j, k])
        + (w[i, j, k + 1] - w[i, j, k])
    ) * inv_u_scale

    dw_dy = 0.5 * (_wc_at(w, i, jp, k) - _wc_at(w, i, jm, k))
    dv_dz = 0.5 * (_vc_at(v, i, j, kp) - _vc_at(v, i, j, km))
    du_dz = 0.5 * (_uc_at(u, i, j, kp) - _uc_at(u, i, j, km))
    dw_dx = 0.5 * (_wc_at(w, ip, j, k) - _wc_at(w, im, j, k))
    dv_dx = 0.5 * (_vc_at(v, ip, j, k) - _vc_at(v, im, j, k))
    du_dy = 0.5 * (_uc_at(u, i, jp, k) - _uc_at(u, i, jm, k))

    ox = (dw_dy - dv_dz) * inv_u_scale
    oy = (du_dz - dw_dx) * inv_u_scale
    oz = (dv_dx - du_dy) * inv_u_scale
    omag = wp.sqrt(ox * ox + oy * oy + oz * oz + 1.0e-6) - 1.0e-3
    umag = wp.sqrt(uc * uc + vc * vc + wc * wc + 1.0e-6) - 1.0e-3

    gpx = 0.5 * (c_phi[ip, j, k] - c_phi[im, j, k])
    gpy = 0.5 * (c_phi[i, jp, k] - c_phi[i, jm, k])
    gpz = 0.5 * (c_phi[i, j, kp] - c_phi[i, j, km])

    feat_out[0, i, j, k] = uc
    feat_out[1, i, j, k] = vc
    feat_out[2, i, j, k] = wc
    feat_out[3, i, j, k] = phi
    feat_out[4, i, j, k] = div_u
    feat_out[5, i, j, k] = ox
    feat_out[6, i, j, k] = oy
    feat_out[7, i, j, k] = oz
    feat_out[8, i, j, k] = omag
    feat_out[9, i, j, k] = umag
    feat_out[10, i, j, k] = gpx
    feat_out[11, i, j, k] = gpy
    feat_out[12, i, j, k] = gpz

    has_fluid = wp.int32(0)
    if phi > 1.0e-4:
        has_fluid = 1
    else:
        if i > 0 and c_phi[i - 1, j, k] > 1.0e-4:
            has_fluid = 1
        elif i + 1 < nx and c_phi[i + 1, j, k] > 1.0e-4:
            has_fluid = 1
        elif j > 0 and c_phi[i, j - 1, k] > 1.0e-4:
            has_fluid = 1
        elif j + 1 < ny and c_phi[i, j + 1, k] > 1.0e-4:
            has_fluid = 1
        elif k > 0 and c_phi[i, j, k - 1] > 1.0e-4:
            has_fluid = 1
        elif k + 1 < nz and c_phi[i, j, k + 1] > 1.0e-4:
            has_fluid = 1
    halo_out[i, j, k] = has_fluid


@wp.kernel
def _extract_post_features_kernel(
    u_proj: wp.array3d(dtype=wp.float32),
    v_proj: wp.array3d(dtype=wp.float32),
    w_proj: wp.array3d(dtype=wp.float32),
    u_old: wp.array3d(dtype=wp.float32),
    v_old: wp.array3d(dtype=wp.float32),
    w_old: wp.array3d(dtype=wp.float32),
    c_phi: wp.array3d(dtype=wp.float32),
    p_sol: wp.array3d(dtype=wp.float32),
    inv_u_scale: wp.float32,
    p_scale: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    feat_out: wp.array4d(dtype=wp.float32),
    halo_out: wp.array3d(dtype=wp.int32),
):
    """Extract 16 Z2xZ2-equivariant post-projection cell features + fluid halo.

    Channels (parities under x->-x, y->-y):
      0: uc (-,+)       1: vc (+,-)       2: wc (+,+)
      3: du (-,+)       4: dv (+,-)       5: dw (+,+)
      6: c_phi (+,+)    7: p_norm (+,+)
      8: omega_x (+,-)  9: omega_y (-,+) 10: omega_z (-,-)
     11: |omega| (+,+) 12: |u| (+,+)
     13: dphi/dx (-,+) 14: dphi/dy (+,-) 15: dphi/dz (+,+)
    """
    i, j, k = wp.tid()
    im = wp.max(i - 1, 0)
    ip = wp.min(i + 1, nx - 1)
    jm = wp.max(j - 1, 0)
    jp = wp.min(j + 1, ny - 1)
    km = wp.max(k - 1, 0)
    kp = wp.min(k + 1, nz - 1)

    uc_raw = _uc_at(u_proj, i, j, k)
    vc_raw = _vc_at(v_proj, i, j, k)
    wc_raw = _wc_at(w_proj, i, j, k)
    uo_raw = _uc_at(u_old, i, j, k)
    vo_raw = _vc_at(v_old, i, j, k)
    wo_raw = _wc_at(w_old, i, j, k)

    uc = uc_raw * inv_u_scale
    vc = vc_raw * inv_u_scale
    wc = wc_raw * inv_u_scale
    du = (uc_raw - uo_raw) * inv_u_scale
    dv = (vc_raw - vo_raw) * inv_u_scale
    dw = (wc_raw - wo_raw) * inv_u_scale
    phi = c_phi[i, j, k]
    p_norm = p_sol[i, j, k] * p_scale

    dw_dy = 0.5 * (_wc_at(w_proj, i, jp, k) - _wc_at(w_proj, i, jm, k))
    dv_dz = 0.5 * (_vc_at(v_proj, i, j, kp) - _vc_at(v_proj, i, j, km))
    du_dz = 0.5 * (_uc_at(u_proj, i, j, kp) - _uc_at(u_proj, i, j, km))
    dw_dx = 0.5 * (_wc_at(w_proj, ip, j, k) - _wc_at(w_proj, im, j, k))
    dv_dx = 0.5 * (_vc_at(v_proj, ip, j, k) - _vc_at(v_proj, im, j, k))
    du_dy = 0.5 * (_uc_at(u_proj, i, jp, k) - _uc_at(u_proj, i, jm, k))

    ox = (dw_dy - dv_dz) * inv_u_scale
    oy = (du_dz - dw_dx) * inv_u_scale
    oz = (dv_dx - du_dy) * inv_u_scale
    omag = wp.sqrt(ox * ox + oy * oy + oz * oz + 1.0e-6) - 1.0e-3
    umag = wp.sqrt(uc * uc + vc * vc + wc * wc + 1.0e-6) - 1.0e-3

    gpx = 0.5 * (c_phi[ip, j, k] - c_phi[im, j, k])
    gpy = 0.5 * (c_phi[i, jp, k] - c_phi[i, jm, k])
    gpz = 0.5 * (c_phi[i, j, kp] - c_phi[i, j, km])

    feat_out[0, i, j, k] = uc
    feat_out[1, i, j, k] = vc
    feat_out[2, i, j, k] = wc
    feat_out[3, i, j, k] = du
    feat_out[4, i, j, k] = dv
    feat_out[5, i, j, k] = dw
    feat_out[6, i, j, k] = phi
    feat_out[7, i, j, k] = p_norm
    feat_out[8, i, j, k] = ox
    feat_out[9, i, j, k] = oy
    feat_out[10, i, j, k] = oz
    feat_out[11, i, j, k] = omag
    feat_out[12, i, j, k] = umag
    feat_out[13, i, j, k] = gpx
    feat_out[14, i, j, k] = gpy
    feat_out[15, i, j, k] = gpz

    has_fluid = wp.int32(0)
    if phi > 1.0e-4:
        has_fluid = 1
    else:
        if i > 0 and c_phi[i - 1, j, k] > 1.0e-4:
            has_fluid = 1
        elif i + 1 < nx and c_phi[i + 1, j, k] > 1.0e-4:
            has_fluid = 1
        elif j > 0 and c_phi[i, j - 1, k] > 1.0e-4:
            has_fluid = 1
        elif j + 1 < ny and c_phi[i, j + 1, k] > 1.0e-4:
            has_fluid = 1
        elif k > 0 and c_phi[i, j, k - 1] > 1.0e-4:
            has_fluid = 1
        elif k + 1 < nz and c_phi[i, j, k + 1] > 1.0e-4:
            has_fluid = 1
    halo_out[i, j, k] = has_fluid


@wp.kernel
def _dilated_conv3d_layer_kernel(
    x: wp.array4d(dtype=wp.float32),
    w: wp.array3d(dtype=wp.float32),
    b: wp.array(dtype=wp.float32),
    halo: wp.array3d(dtype=wp.int32),
    c_in: wp.int32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    dilation: wp.int32,
    apply_tanh: wp.int32,
    add_skip: wp.int32,
    out: wp.array4d(dtype=wp.float32),
):
    """Multi-scale dilated 3D 3x3x3 convolution over active fluid-halo cells."""
    co, i, j, k = wp.tid()
    if halo[i, j, k] == 0:
        out[co, i, j, k] = 0.0
        return
    acc = b[co]
    for ci in range(c_in):
        for ox in range(3):
            ii = i + (ox - 1) * dilation
            if ii >= 0 and ii < nx:
                for oy in range(3):
                    jj = j + (oy - 1) * dilation
                    if jj >= 0 and jj < ny:
                        base_k = ox * 9 + oy * 3
                        for oz in range(3):
                            kk = k + (oz - 1) * dilation
                            if kk >= 0 and kk < nz:
                                acc += w[co, ci, base_k + oz] * x[ci, ii, jj, kk]
    if apply_tanh != 0:
        val = wp.tanh(acc)
    else:
        val = acc
    if add_skip != 0:
        val = val + x[co, i, j, k]
    out[co, i, j, k] = val


@wp.kernel
def _apply_face_correction_r35_kernel(
    u_in: wp.array3d(dtype=wp.float32),
    corr_cell: wp.array4d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.int32),
    scale: wp.float32,
    axis: wp.int32,
    n_axis: wp.int32,
    u_out: wp.array3d(dtype=wp.float32),
):
    """Add bounded velocity correction on active interior MAC faces."""
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord > 0 and coord < n_axis and valid[i, j, k] != 0:
        if axis == 0:
            raw = 0.5 * (corr_cell[0, i - 1, j, k] + corr_cell[0, i, j, k])
        elif axis == 1:
            raw = 0.5 * (corr_cell[1, i, j - 1, k] + corr_cell[1, i, j, k])
        else:
            raw = 0.5 * (corr_cell[2, i, j, k - 1] + corr_cell[2, i, j, k])
        u_out[i, j, k] = u_in[i, j, k] + scale * wp.tanh(raw)
    else:
        u_out[i, j, k] = u_in[i, j, k]


# ============================================================ Corrector module


class _EquivariantMultiScaleStage:
    """Single 3-layer multi-scale dilated (1, 2, 1) Z2xZ2-equivariant stage."""

    C_OUT = 3

    def __init__(
        self,
        *,
        prefix: str,
        px_in: np.ndarray,
        py_in: np.ndarray,
        hidden_channels: int,
        dilation_mid: int,
        max_accel: float,
        seed: int,
        device: str,
    ):
        self.prefix = str(prefix)
        self.c_in = int(len(px_in))
        self.hidden_channels = int(hidden_channels)
        self.dilation_mid = int(dilation_mid)
        self.max_accel = float(max_accel)
        self.device = device

        self._px_in_np = np.asarray(px_in, dtype=np.int32)
        self._py_in_np = np.asarray(py_in, dtype=np.int32)
        self._px_h_np, self._py_h_np = _hidden_parities(self.hidden_channels)
        self._px_out_np = np.array([-1, 1, 1], dtype=np.int32)
        self._py_out_np = np.array([1, -1, 1], dtype=np.int32)
        self._zero_out_bias_np = np.zeros((self.C_OUT,), dtype=np.int32)

        self._px_in = wp.array(self._px_in_np, dtype=wp.int32, device=device)
        self._py_in = wp.array(self._py_in_np, dtype=wp.int32, device=device)
        self._px_h = wp.array(self._px_h_np, dtype=wp.int32, device=device)
        self._py_h = wp.array(self._py_h_np, dtype=wp.int32, device=device)
        self._px_out = wp.array(self._px_out_np, dtype=wp.int32, device=device)
        self._py_out = wp.array(self._py_out_np, dtype=wp.int32, device=device)
        self._zero_out_bias = wp.array(self._zero_out_bias_np, dtype=wp.int32, device=device)

        rng = np.random.default_rng(int(seed))
        h = self.hidden_channels
        s1 = math.sqrt(2.0 / ((self.c_in + h) * 27.0))
        s2 = math.sqrt(2.0 / ((h + h) * 27.0))
        self.init_weights = {
            f"{prefix}_w1": (s1 * rng.standard_normal((h, self.c_in, 27))).astype(np.float32),
            f"{prefix}_b1": np.zeros((h,), dtype=np.float32),
            f"{prefix}_w2": (s2 * rng.standard_normal((h, h, 27))).astype(np.float32),
            f"{prefix}_b2": np.zeros((h,), dtype=np.float32),
            # Strict zero init on output layer so epoch 0 == exact coarse ST-FLIP!
            f"{prefix}_w3": np.zeros((self.C_OUT, h, 27), dtype=np.float32),
            f"{prefix}_b3": np.zeros((self.C_OUT,), dtype=np.float32),
        }

    @property
    def param_names(self) -> tuple[str, ...]:
        p = self.prefix
        return (f"{p}_w1", f"{p}_b1", f"{p}_w2", f"{p}_b2", f"{p}_w3", f"{p}_b3")

    def equivariant_dof(self) -> int:
        w1_d, b1_d = _count_equivariant_dof(
            self._px_in_np, self._py_in_np, self._px_h_np, self._py_h_np
        )
        w2_d, b2_d = _count_equivariant_dof(
            self._px_h_np, self._py_h_np, self._px_h_np, self._py_h_np
        )
        w3_d, _ = _count_equivariant_dof(
            self._px_h_np, self._py_h_np, self._px_out_np, self._py_out_np
        )
        return int(w1_d + b1_d + w2_d + b2_d + w3_d)

    def forward_cells(
        self,
        feat: wp.array,
        halo: wp.array,
        params: dict[str, wp.array],
        nx: int,
        ny: int,
        nz: int,
        *,
        requires_grad: bool,
    ) -> tuple[wp.array, list[wp.array]]:
        dev = self.device
        h = self.hidden_channels
        rg = bool(requires_grad)
        p = self.prefix

        w1_s = wp.zeros((h, self.c_in, 27), dtype=wp.float32, device=dev, requires_grad=rg)
        b1_s = wp.zeros((h,), dtype=wp.float32, device=dev, requires_grad=rg)
        w2_s = wp.zeros((h, h, 27), dtype=wp.float32, device=dev, requires_grad=rg)
        b2_s = wp.zeros((h,), dtype=wp.float32, device=dev, requires_grad=rg)
        w3_s = wp.zeros((self.C_OUT, h, 27), dtype=wp.float32, device=dev, requires_grad=rg)
        b3_s = wp.zeros((self.C_OUT,), dtype=wp.float32, device=dev, requires_grad=rg)

        wp.launch(
            _symmetrize_conv_weights_kernel,
            dim=(h, self.c_in, 27),
            inputs=[params[f"{p}_w1"], self._px_in, self._py_in, self._px_h, self._py_h],
            outputs=[w1_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(h,),
            inputs=[params[f"{p}_b1"], self._px_h, self._py_h],
            outputs=[b1_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _symmetrize_conv_weights_kernel,
            dim=(h, h, 27),
            inputs=[params[f"{p}_w2"], self._px_h, self._py_h, self._px_h, self._py_h],
            outputs=[w2_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(h,),
            inputs=[params[f"{p}_b2"], self._px_h, self._py_h],
            outputs=[b2_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _symmetrize_conv_weights_kernel,
            dim=(self.C_OUT, h, 27),
            inputs=[params[f"{p}_w3"], self._px_h, self._py_h, self._px_out, self._py_out],
            outputs=[w3_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(self.C_OUT,),
            inputs=[params[f"{p}_b3"], self._zero_out_bias, self._zero_out_bias],
            outputs=[b3_s],
            device=dev,
            record_tape=rg,
        )

        h1 = wp.zeros((h, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        h2 = wp.zeros((h, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        out_c = wp.zeros((self.C_OUT, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)

        # Layer 1: local 3x3x3 (dilation=1)
        wp.launch(
            _dilated_conv3d_layer_kernel,
            dim=(h, nx, ny, nz),
            inputs=[feat, w1_s, b1_s, halo, self.c_in, nx, ny, nz, 1, 1, 0],
            outputs=[h1],
            device=dev,
            record_tape=rg,
        )
        # Layer 2: dilated 3x3x3 (dilation=dilation_mid, default 2) + residual skip
        wp.launch(
            _dilated_conv3d_layer_kernel,
            dim=(h, nx, ny, nz),
            inputs=[h1, w2_s, b2_s, halo, h, nx, ny, nz, self.dilation_mid, 1, 1],
            outputs=[h2],
            device=dev,
            record_tape=rg,
        )
        # Layer 3: local 3x3x3 (dilation=1), linear, zero-initialized
        wp.launch(
            _dilated_conv3d_layer_kernel,
            dim=(self.C_OUT, nx, ny, nz),
            inputs=[h2, w3_s, b3_s, halo, h, nx, ny, nz, 1, 0, 0],
            outputs=[out_c],
            device=dev,
            record_tape=rg,
        )

        keep = [w1_s, b1_s, w2_s, b2_s, w3_s, b3_s, h1, h2, out_c] if rg else []
        return out_c, keep


class TwoStageMultiScaleCorrector3D:
    """2-stage (pre- + post-projection) multi-scale Z2xZ2-equivariant corrector.

    - **Pre-projection stage (`pre`)**: 13 physical cell features (velocity,
      ``c_phi``, ``div(u)``, vorticity ``(wx, wy, wz)``, ``|omega|``, ``|u|``,
      ``grad(c_phi)``) -> dilated (1, 2, 1) Conv3D -> bounded face velocity
      increment before ``apply_gravity_and_build_ppe`` + ``pressure_solve_ift``.
    - **Post-projection stage (`post`)**: 16 physical cell features (projected
      velocity, velocity delta ``u_proj - u_old``, ``c_phi``, normalized
      pressure, vorticity ``(wx, wy, wz)``, ``|omega|``, ``|u|``,
      ``grad(c_phi)``) -> dilated (1, 2, 1) Conv3D -> bounded face velocity
      increment after ``apply_pressure``.

    Both output layers (``pre_w3`` and ``post_w3``) are strictly zero-initialized
    and output biases are masked to zero, so epoch 0 is exact uncorrected coarse
    ST-FLIP while gradients flow into both stages from step 1.
    """

    C_IN_PRE = 13
    C_IN_POST = 16

    def __init__(
        self,
        *,
        hidden_channels: int = 12,
        dilation_mid: int = 2,
        max_accel_pre: float = 10.0,
        max_accel_post: float = 6.0,
        u_scale: float = 3.0,
        seed: int = 0,
        device: str = "auto",
    ):
        self.hidden_channels = int(hidden_channels)
        self.dilation_mid = int(dilation_mid)
        self.max_accel_pre = float(max_accel_pre)
        self.max_accel_post = float(max_accel_post)
        self.u_scale = float(u_scale)
        self.device = resolve_device(device)

        # Pre-stage parities (13 channels):
        # uc(-,+), vc(+,-), wc(+,+), phi(+,+), div_u(+,+),
        # ox(+,-), oy(-,+), oz(-,-), |o|(+,+), |u|(+,+),
        # gpx(-,+), gpy(+,-), gpz(+,+)
        px_pre = np.array([-1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1], dtype=np.int32)
        py_pre = np.array([1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1], dtype=np.int32)

        # Post-stage parities (16 channels):
        # uc(-,+), vc(+,-), wc(+,+), du(-,+), dv(+,-), dw(+,+),
        # phi(+,+), p(+,+),
        # ox(+,-), oy(-,+), oz(-,-), |o|(+,+), |u|(+,+),
        # gpx(-,+), gpy(+,-), gpz(+,+)
        px_post = np.array([-1, 1, 1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1], dtype=np.int32)
        py_post = np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1], dtype=np.int32)

        self.pre_stage = _EquivariantMultiScaleStage(
            prefix="pre",
            px_in=px_pre,
            py_in=py_pre,
            hidden_channels=self.hidden_channels,
            dilation_mid=self.dilation_mid,
            max_accel=self.max_accel_pre,
            seed=int(seed) * 1009 + 17,
            device=self.device,
        )
        self.post_stage = _EquivariantMultiScaleStage(
            prefix="post",
            px_in=px_post,
            py_in=py_post,
            hidden_channels=self.hidden_channels,
            dilation_mid=self.dilation_mid,
            max_accel=self.max_accel_post,
            seed=int(seed) * 1009 + 53,
            device=self.device,
        )

        init_all: dict[str, np.ndarray] = {}
        init_all.update(self.pre_stage.init_weights)
        init_all.update(self.post_stage.init_weights)
        self.params: dict[str, wp.array] = {}
        self.load_numpy_dict(init_all)

    @property
    def param_names(self) -> tuple[str, ...]:
        return self.pre_stage.param_names + self.post_stage.param_names

    def load_numpy_dict(self, weights: dict[str, np.ndarray]) -> None:
        self.params = {
            name: wp.array(
                np.ascontiguousarray(weights[name], dtype=np.float32),
                dtype=wp.float32,
                device=self.device,
                requires_grad=True,
            )
            for name in self.param_names
        }

    def to_numpy_dict(self) -> dict[str, np.ndarray]:
        return {name: self.params[name].numpy().copy() for name in self.param_names}

    def zero_grad(self) -> None:
        for arr in self.params.values():
            if arr.grad is not None:
                arr.grad.zero_()

    def get_grad_dict(self) -> dict[str, np.ndarray]:
        out: dict[str, np.ndarray] = {}
        for name in self.param_names:
            arr = self.params[name]
            if arr.grad is None:
                out[name] = np.zeros(arr.shape, dtype=np.float32)
            else:
                out[name] = arr.grad.numpy().copy()
        return out

    def parameter_summary(self) -> dict[str, Any]:
        np_dict = self.to_numpy_dict()
        raw_count = int(sum(v.size for v in np_dict.values()))
        raw_bytes = int(raw_count * 4)
        pre_dof = self.pre_stage.equivariant_dof()
        post_dof = self.post_stage.equivariant_dof()
        equiv_dof = int(pre_dof + post_dof)

        buf = io.BytesIO()
        np.savez_compressed(buf, **np_dict)
        npz_compressed_bytes = len(buf.getvalue())
        buf_raw = io.BytesIO()
        np.savez(buf_raw, **np_dict)
        npz_uncompressed_bytes = len(buf_raw.getvalue())

        return {
            "hidden_channels": self.hidden_channels,
            "dilation_mid": self.dilation_mid,
            "receptive_field_cells": int(1 + 2 * (1 + self.dilation_mid + 1)),
            "c_in_pre": self.C_IN_PRE,
            "c_in_post": self.C_IN_POST,
            "raw_tensor_params": raw_count,
            "independent_equivariant_dof": equiv_dof,
            "pre_stage_equivariant_dof": pre_dof,
            "post_stage_equivariant_dof": post_dof,
            "raw_float32_bytes": raw_bytes,
            "raw_float32_kb": raw_bytes / 1024.0,
            "equiv_float32_kb": (equiv_dof * 4) / 1024.0,
            "serialized_npz_bytes": npz_uncompressed_bytes,
            "serialized_npz_kb": npz_uncompressed_bytes / 1024.0,
            "serialized_npz_compressed_bytes": npz_compressed_bytes,
            "serialized_npz_compressed_kb": npz_compressed_bytes / 1024.0,
        }

    def apply_pre(
        self,
        u: wp.array,
        v: wp.array,
        w: wp.array,
        c_phi: wp.array,
        u_valid: wp.array,
        v_valid: wp.array,
        w_valid: wp.array,
        cfg: WarpConfig,
        dt: float,
        *,
        requires_grad: bool = False,
    ) -> tuple[wp.array, wp.array, wp.array, list[wp.array]]:
        """Stage 1: Pre-projection subgrid momentum correction on active faces."""
        dev = self.device
        nx, ny, nz = cfg.resolution
        rg = bool(requires_grad)

        feat = wp.zeros((self.C_IN_PRE, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        halo = wp.zeros((nx, ny, nz), dtype=wp.int32, device=dev, requires_grad=False)
        inv_u_scale = float(1.0 / max(self.u_scale, 1e-6))
        wp.launch(
            _extract_pre_features_kernel,
            dim=(nx, ny, nz),
            inputs=[u, v, w, c_phi, inv_u_scale, nx, ny, nz],
            outputs=[feat, halo],
            device=dev,
            record_tape=rg,
        )

        out_c, stage_keep = self.pre_stage.forward_cells(
            feat, halo, self.params, nx, ny, nz, requires_grad=rg
        )

        su = (nx + 1, ny, nz)
        sv = (nx, ny + 1, nz)
        sw = (nx, ny, nz + 1)
        u_pre = wp.zeros(su, dtype=wp.float32, device=dev, requires_grad=rg)
        v_pre = wp.zeros(sv, dtype=wp.float32, device=dev, requires_grad=rg)
        w_pre = wp.zeros(sw, dtype=wp.float32, device=dev, requires_grad=rg)
        scale = float(dt * self.max_accel_pre)

        for axis, n_ax, sh, u_in, val_g, u_out in (
            (0, nx, su, u, u_valid, u_pre),
            (1, ny, sv, v, v_valid, v_pre),
            (2, nz, sw, w, w_valid, w_pre),
        ):
            wp.launch(
                _apply_face_correction_r35_kernel,
                dim=sh,
                inputs=[u_in, out_c, val_g, scale, axis, n_ax],
                outputs=[u_out],
                device=dev,
                record_tape=rg,
            )

        keep = ([feat, halo, u_pre, v_pre, w_pre] + stage_keep) if rg else []
        return u_pre, v_pre, w_pre, keep

    def apply_post(
        self,
        u_proj: wp.array,
        v_proj: wp.array,
        w_proj: wp.array,
        u_old: wp.array,
        v_old: wp.array,
        w_old: wp.array,
        c_phi: wp.array,
        p_sol: wp.array,
        u_valid: wp.array,
        v_valid: wp.array,
        w_valid: wp.array,
        cfg: WarpConfig,
        dt: float,
        *,
        requires_grad: bool = False,
    ) -> tuple[wp.array, wp.array, wp.array, list[wp.array]]:
        """Stage 2: Post-projection velocity refinement on active faces."""
        dev = self.device
        nx, ny, nz = cfg.resolution
        rg = bool(requires_grad)

        feat = wp.zeros((self.C_IN_POST, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        halo = wp.zeros((nx, ny, nz), dtype=wp.int32, device=dev, requires_grad=False)
        inv_u_scale = float(1.0 / max(self.u_scale, 1e-6))
        p_scale = float(dt / max(cfg.rho * cfg.dx * self.u_scale, 1e-12))
        wp.launch(
            _extract_post_features_kernel,
            dim=(nx, ny, nz),
            inputs=[
                u_proj, v_proj, w_proj,
                u_old, v_old, w_old,
                c_phi, p_sol,
                inv_u_scale, p_scale,
                nx, ny, nz,
            ],
            outputs=[feat, halo],
            device=dev,
            record_tape=rg,
        )

        out_c, stage_keep = self.post_stage.forward_cells(
            feat, halo, self.params, nx, ny, nz, requires_grad=rg
        )

        su = (nx + 1, ny, nz)
        sv = (nx, ny + 1, nz)
        sw = (nx, ny, nz + 1)
        u_corr = wp.zeros(su, dtype=wp.float32, device=dev, requires_grad=rg)
        v_corr = wp.zeros(sv, dtype=wp.float32, device=dev, requires_grad=rg)
        w_corr = wp.zeros(sw, dtype=wp.float32, device=dev, requires_grad=rg)
        scale = float(dt * self.max_accel_post)

        for axis, n_ax, sh, up, val_g, uc in (
            (0, nx, su, u_proj, u_valid, u_corr),
            (1, ny, sv, v_proj, v_valid, v_corr),
            (2, nz, sw, w_proj, w_valid, w_corr),
        ):
            wp.launch(
                _apply_face_correction_r35_kernel,
                dim=sh,
                inputs=[up, out_c, val_g, scale, axis, n_ax],
                outputs=[uc],
                device=dev,
                record_tape=rg,
            )

        keep = ([feat, halo, u_corr, v_corr, w_corr] + stage_keep) if rg else []
        return u_corr, v_corr, w_corr, keep


# ================================================== 2-Stage Corrected ST-FLIP


def step_substep_two_stage(
    solver: WarpSTFLIPSolver,
    state: ParticleState,
    dt: float,
    dt_prev: float,
    corrector: TwoStageMultiScaleCorrector3D | None,
    *,
    substep_index: int = 0,
    xi: wp.array | None = None,
    tape: wp.Tape | None = None,
    requires_grad: bool = False,
) -> tuple[ParticleState, StepInfo, tuple[wp.array, wp.array, wp.array], list]:
    """Execute one ST-FLIP substep with optional 2-stage (pre+post) corrector."""
    if corrector is None:
        return solver.step_substep(
            state,
            dt,
            dt_prev,
            substep_index=substep_index,
            xi=xi,
            tape=tape,
            requires_grad=requires_grad,
        )

    cfg = solver.cfg
    dev = solver.device
    keep: list = []

    p2g_res = p2g(state, cfg, dt_prev, dev, requires_grad=requires_grad)
    keep.append(p2g_res)

    # Stage 1: Pre-projection subgrid momentum correction BEFORE pressure solve.
    # Because u_old/v_old/w_old remain the original P2G velocities, the FLIP
    # velocity increment automatically includes the projected pre-stage force!
    u_pre, v_pre, w_pre, pre_keep = corrector.apply_pre(
        p2g_res.u, p2g_res.v, p2g_res.w,
        p2g_res.c_phi,
        p2g_res.u_valid, p2g_res.v_valid, p2g_res.w_valid,
        cfg, dt,
        requires_grad=requires_grad,
    )
    keep.extend(pre_keep)

    (
        u_star, v_star, w_star,
        inv_rho_u, inv_rho_v, inv_rho_w,
        kx2, ky2, kz2, rhs,
    ) = apply_gravity_and_build_ppe(
        u_pre, v_pre, w_pre,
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
        workspace=solver._cg_ws,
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

    # Stage 2: Post-projection refinement on active interior fluid faces.
    u_corr, v_corr, w_corr, post_keep = corrector.apply_post(
        u_proj, v_proj, w_proj,
        p2g_res.u_old, p2g_res.v_old, p2g_res.w_old,
        p2g_res.c_phi, p_sol,
        p2g_res.u_valid, p2g_res.v_valid, p2g_res.w_valid,
        cfg, dt,
        requires_grad=requires_grad,
    )
    keep.extend(post_keep)

    u_ext, v_ext, w_ext, uo_ext, vo_ext, wo_ext, ext_keep = extrapolate_valid_faces(
        u_corr, v_corr, w_corr,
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


# ========================================================= Scene Bank (Family A+)


def build_r35_scene_suite() -> tuple[list[SceneSpec], list[SceneSpec]]:
    """Build richer Train Family A+ (4 scenes) + exact R3 Held-Out Family B (3 scenes).

    Held-Out Family B is copied verbatim from ``build_r3_scene_suite()`` so R3 vs
    R3.5 held-out numbers are 100% apples-to-apples comparable. Every box uses
    exact 1/32 multiples so coarse ``32 x 16 x 32`` and fine ``64 x 32 x 64``
    grids match initial physical volume exactly.
    """
    r3_train, r3_heldout = build_r3_scene_suite()
    train_scenes = list(r3_train) + [
        SceneSpec(
            name="tall_pillar_collapse",
            split="train",
            description="Tall 3D free-standing liquid pillar collapsing radially into wall rebound",
            boxes=((0.3125, 0.6875, 0.1875, 0.8125, 0.0, 0.8125),),
        ),
        SceneSpec(
            name="corner_wave",
            split="train",
            description="3D corner block collapsing diagonally across a shallow pool with oblique wall climb",
            boxes=(
                (0.0, 1.0, 0.0, 1.0, 0.0, 0.125),
                (0.0, 0.4375, 0.0, 0.625, 0.125, 0.6875),
            ),
        ),
    ]
    return train_scenes, r3_heldout


# ============================ Balanced KE + Height-PSD Training Loss (R3.5)


N_XBINS_PSD_LOSS = 32


@dataclass
class LossWeightsR35:
    """Re-balanced statistics MSE weights with explicit total-energy conservation.

    Balances KE, PE, total mechanical energy ``E = KE + PE`` (preventing
    spurious OOD energy injection), 32-bin surface height & PSD, directional KE,
    and vertical elevation profiles so no single metric dominates the gradient.
    """

    w_ke: float = 12.0
    w_pe: float = 6.0
    w_total_e: float = 20.0
    w_ke_dir: float = 3.0
    w_hx: float = 8.0
    w_hx_psd: float = 6.0
    w_ke_zprof: float = 2.0
    w_vz2_zprof: float = 1.0
    w_ke_xspec: float = 1.5


def compute_r35_frame_statistics(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    dx: float,
    resolution: tuple[int, int, int],
    particles_per_cell: int = 8,
    eval_nx: int | None = None,
) -> dict[str, Any]:
    """Compute exact R3 evaluation statistics PLUS 32-bin soft height/PSD for training."""
    stats = compute_frame_statistics(
        pos,
        vel,
        dx=dx,
        resolution=resolution,
        particles_per_cell=particles_per_cell,
        n_xbins=N_XBINS,
        n_zbins=N_ZBINS,
        eval_nx=eval_nx,
    )
    p64 = np.asarray(pos, dtype=np.float64)
    n_p = int(p64.shape[0])
    nx, ny, _ = (int(resolution[0]), int(resolution[1]), int(resolution[2]))
    lx, ly = nx * dx, ny * dx
    vol_total = float(n_p) * (float(dx) ** 3) / float(particles_per_cell)

    n_b = N_XBINS_PSD_LOSS
    bx0, bx1, wx0, wx1, _ = _linear_hat_weights(p64[:, 0], lx, n_b)
    bin_dx = lx / float(n_b)
    h_scale = vol_total / (bin_dx * ly * float(n_p))
    hx_soft_32 = (
        np.bincount(bx0, weights=wx0, minlength=n_b)
        + np.bincount(bx1, weights=wx1, minlength=n_b)
    ) * h_scale
    hx_psd_soft_32 = (np.abs(np.fft.rfft(hx_soft_32)[1:]) ** 2) / float(n_b)

    stats["hx_soft_32"] = hx_soft_32
    stats["hx_psd_soft_32"] = hx_psd_soft_32
    return stats


def compute_r35_norm_scales(
    ref_rollouts: dict[str, dict[str, Any]],
    scene_names: list[str],
) -> dict[str, float]:
    """Derive dimensionless loss normalization scales strictly from train references."""
    kes, pes, tes, kds, hxs, psds, kzs, vzs, kss = [], [], [], [], [], [], [], [], []
    for name in scene_names:
        for f in ref_rollouts[name]["frame_stats"]:
            kes.append(f["ke"])
            pes.append(f["pe"])
            tes.append(f["total_e"])
            kds.extend([f["ke_x"], f["ke_y"], f["ke_z"]])
            hxs.append(np.sqrt(np.mean(f["hx_soft_32"] ** 2)))
            psds.append(np.sqrt(np.mean(f["hx_psd_soft_32"] ** 2)))
            kzs.append(np.sqrt(np.mean(f["ke_zprof"] ** 2)))
            vzs.append(np.sqrt(np.mean(f["vz2_zprof"] ** 2)))
            kss.append(np.sqrt(np.mean(f["ke_xspec_soft"] ** 2)))
    return {
        "ke": max(float(np.mean(kes)), 1e-3),
        "pe": max(float(np.mean(pes)), 1e-3),
        "total_e": max(float(np.mean(tes)), 1e-3),
        "ke_dir": max(float(np.mean(kds)), 1e-3),
        "hx": max(float(np.mean(hxs)), 1e-3),
        "hx_psd": max(float(np.mean(psds)), 1e-4),
        "ke_zprof": max(float(np.mean(kzs)), 1e-3),
        "vz2_zprof": max(float(np.mean(vzs)), 1e-4),
        "ke_xspec": max(float(np.mean(kss)), 1e-4),
    }


def statistics_loss_and_grads_r35(
    pos: np.ndarray,
    vel: np.ndarray,
    target_stats: dict[str, Any],
    *,
    dx: float,
    resolution: tuple[int, int, int],
    particles_per_cell: int = 8,
    weights: LossWeightsR35 | None = None,
    norm_scales: dict[str, float] | None = None,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    """Balanced R3.5 statistics loss with 32-bin height/PSD and exact (dL/dp, dL/dv)."""
    w = weights if weights is not None else LossWeightsR35()
    ns = norm_scales if norm_scales is not None else {}

    p64 = np.asarray(pos, dtype=np.float64)
    v64 = np.asarray(vel, dtype=np.float64)
    n_p = int(p64.shape[0])
    inv_n = 1.0 / float(n_p)
    nx, ny, nz = (int(resolution[0]), int(resolution[1]), int(resolution[2]))
    lx, ly, lz = nx * dx, ny * dx, nz * dx
    vol_total = float(n_p) * (float(dx) ** 3) / float(particles_per_cell)

    s_ke = float(ns.get("ke", 0.5)) ** 2
    s_pe = float(ns.get("pe", 2.0)) ** 2
    s_te = float(ns.get("total_e", 2.5)) ** 2
    s_ked = float(ns.get("ke_dir", 0.25)) ** 2
    s_hx = float(ns.get("hx", 0.25)) ** 2
    s_psd = float(ns.get("hx_psd", 0.05)) ** 2
    s_kz = float(ns.get("ke_zprof", 0.10)) ** 2
    s_vz = float(ns.get("vz2_zprof", 0.04)) ** 2
    s_ks = float(ns.get("ke_xspec", 0.02)) ** 2

    g_pos = np.zeros_like(p64)
    g_vel = np.zeros_like(v64)

    # 1. Specific KE
    v2 = np.sum(v64 * v64, axis=1)
    ke = 0.5 * float(np.mean(v2))
    d_ke = ke - float(target_stats["ke"])
    l_ke = w.w_ke * (d_ke * d_ke) / s_ke
    g_vel += (2.0 * w.w_ke * d_ke / s_ke * inv_n) * v64

    # 2. Specific PE
    pe = GRAVITY_MAG * float(np.mean(p64[:, 2]))
    d_pe = pe - float(target_stats["pe"])
    l_pe = w.w_pe * (d_pe * d_pe) / s_pe
    g_pos[:, 2] += 2.0 * w.w_pe * d_pe / s_pe * (GRAVITY_MAG * inv_n)

    # 2b. Total mechanical energy E = KE + PE conservation penalty
    total_e = ke + pe
    d_te = total_e - float(target_stats["total_e"])
    l_te = w.w_total_e * (d_te * d_te) / s_te
    g_vel += (2.0 * w.w_total_e * d_te / s_te * inv_n) * v64
    g_pos[:, 2] += 2.0 * w.w_total_e * d_te / s_te * (GRAVITY_MAG * inv_n)

    # 3. Directional KE
    l_ked = 0.0
    for c_idx, key in ((0, "ke_x"), (1, "ke_y"), (2, "ke_z")):
        kc = 0.5 * float(np.mean(v64[:, c_idx] ** 2))
        dkc = kc - float(target_stats[key])
        l_ked += w.w_ke_dir * (dkc * dkc) / (3.0 * s_ked)
        g_vel[:, c_idx] += (2.0 * w.w_ke_dir * dkc / (3.0 * s_ked) * inv_n) * v64[:, c_idx]

    # 4. 32-bin soft height profile & PSD (aligned with eval_nx = 32)
    n_b32 = N_XBINS_PSD_LOSS
    bx0_32, bx1_32, wx0_32, wx1_32, df_dx_32 = _linear_hat_weights(p64[:, 0], lx, n_b32)
    bin_dx32 = lx / float(n_b32)
    h_scale32 = vol_total / (bin_dx32 * ly * float(n_p))
    hx_soft32 = (
        np.bincount(bx0_32, weights=wx0_32, minlength=n_b32)
        + np.bincount(bx1_32, weights=wx1_32, minlength=n_b32)
    ) * h_scale32
    d_hx = hx_soft32 - np.asarray(target_stats["hx_soft_32"], dtype=np.float64)
    l_hx = w.w_hx * float(np.mean(d_hx * d_hx)) / s_hx
    dL_dhx = (2.0 * w.w_hx / (float(n_b32) * s_hx)) * d_hx

    hx_psd32 = (np.abs(np.fft.rfft(hx_soft32)[1:]) ** 2) / float(n_b32)
    t_psd32 = np.asarray(target_stats["hx_psd_soft_32"], dtype=np.float64)
    d_psd = hx_psd32 - t_psd32
    l_psd = w.w_hx_psd * float(np.mean(d_psd * d_psd)) / s_psd
    dL_dpsd = (2.0 * w.w_hx_psd / (float(d_psd.size) * s_psd)) * d_psd
    dL_dhx = dL_dhx + _rfft_power_grad(hx_soft32, dL_dpsd, scale=1.0 / float(n_b32))
    g_pos[:, 0] += h_scale32 * (dL_dhx[bx1_32] - dL_dhx[bx0_32]) * df_dx_32

    # 5. Horizontal KE wavenumber spectrum (16 bins, matching evaluation)
    bx0, bx1, wx0, wx1, df_dx = _linear_hat_weights(p64[:, 0], lx, N_XBINS)
    px_bin = (
        np.bincount(bx0, weights=wx0 * v64[:, 0], minlength=N_XBINS)
        + np.bincount(bx1, weights=wx1 * v64[:, 0], minlength=N_XBINS)
    ) * inv_n
    pz_bin = (
        np.bincount(bx0, weights=wx0 * v64[:, 2], minlength=N_XBINS)
        + np.bincount(bx1, weights=wx1 * v64[:, 2], minlength=N_XBINS)
    ) * inv_n
    ke_xspec = (
        (np.abs(np.fft.rfft(px_bin)[1:]) ** 2)
        + (np.abs(np.fft.rfft(pz_bin)[1:]) ** 2)
    )
    t_kspec = np.asarray(target_stats["ke_xspec_soft"], dtype=np.float64)
    d_kspec = ke_xspec - t_kspec
    l_kspec = w.w_ke_xspec * float(np.mean(d_kspec * d_kspec)) / s_ks
    dL_dkspec = (2.0 * w.w_ke_xspec / (float(d_kspec.size) * s_ks)) * d_kspec
    dL_dpx = _rfft_power_grad(px_bin, dL_dkspec, scale=1.0)
    dL_dpz = _rfft_power_grad(pz_bin, dL_dkspec, scale=1.0)

    g_vel[:, 0] += inv_n * (wx0 * dL_dpx[bx0] + wx1 * dL_dpx[bx1])
    g_vel[:, 2] += inv_n * (wx0 * dL_dpz[bx0] + wx1 * dL_dpz[bx1])
    g_pos[:, 0] += inv_n * (
        v64[:, 0] * (dL_dpx[bx1] - dL_dpx[bx0])
        + v64[:, 2] * (dL_dpz[bx1] - dL_dpz[bx0])
    ) * df_dx

    # 6. Vertical elevation KE & vz^2 profiles
    bz0, bz1, wz0, wz1, df_dz = _linear_hat_weights(p64[:, 2], lz, N_ZBINS)
    ke_p = 0.5 * v2
    vz2_p = 0.5 * (v64[:, 2] ** 2)
    ke_zprof = (
        np.bincount(bz0, weights=wz0 * ke_p, minlength=N_ZBINS)
        + np.bincount(bz1, weights=wz1 * ke_p, minlength=N_ZBINS)
    ) * inv_n
    vz2_zprof = (
        np.bincount(bz0, weights=wz0 * vz2_p, minlength=N_ZBINS)
        + np.bincount(bz1, weights=wz1 * vz2_p, minlength=N_ZBINS)
    ) * inv_n

    d_kz = ke_zprof - np.asarray(target_stats["ke_zprof"], dtype=np.float64)
    l_kz = w.w_ke_zprof * float(np.mean(d_kz * d_kz)) / s_kz
    dL_dkz = (2.0 * w.w_ke_zprof / (float(N_ZBINS) * s_kz)) * d_kz

    d_vz = vz2_zprof - np.asarray(target_stats["vz2_zprof"], dtype=np.float64)
    l_vz = w.w_vz2_zprof * float(np.mean(d_vz * d_vz)) / s_vz
    dL_dvz = (2.0 * w.w_vz2_zprof / (float(N_ZBINS) * s_vz)) * d_vz

    coeff_ke = inv_n * (wz0 * dL_dkz[bz0] + wz1 * dL_dkz[bz1])
    coeff_vz = inv_n * (wz0 * dL_dvz[bz0] + wz1 * dL_dvz[bz1])
    g_vel += coeff_ke[:, None] * v64
    g_vel[:, 2] += coeff_vz * v64[:, 2]
    g_pos[:, 2] += inv_n * (
        ke_p * (dL_dkz[bz1] - dL_dkz[bz0])
        + vz2_p * (dL_dvz[bz1] - dL_dvz[bz0])
    ) * df_dz

    total = float(l_ke + l_pe + l_te + l_ked + l_hx + l_psd + l_kspec + l_kz + l_vz)
    breakdown = {
        "total": total,
        "l_ke": float(l_ke),
        "l_pe": float(l_pe),
        "l_total_e": float(l_te),
        "l_ke_dir": float(l_ked),
        "l_hx": float(l_hx),
        "l_hx_psd": float(l_psd),
        "l_ke_xspec": float(l_kspec),
        "l_ke_zprof": float(l_kz),
        "l_vz2_zprof": float(l_vz),
    }
    return total, g_pos.astype(np.float32), g_vel.astype(np.float32), breakdown


# ===================================================== Forward & Train rollout


def rollout_scene_r35(
    scene: SceneSpec,
    *,
    resolution: tuple[int, int, int],
    cfl_target: float,
    n_frames: int = 16,
    frame_dt: float = 0.04,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    corrector: TwoStageMultiScaleCorrector3D | None = None,
    device: str = "auto",
    eval_nx: int | None = None,
) -> dict[str, Any]:
    """Run a full forward rollout with optional 2-stage multi-scale corrector."""
    dev = resolve_device(device)
    pos0, vel0, pid0, dx = scene.seed_particles(
        resolution, particles_per_cell=particles_per_cell, seed=seed
    )
    cfg = WarpConfig(
        resolution=resolution,
        dx=dx,
        frame_dt=float(frame_dt),
        cfl_target=float(cfl_target),
        particles_per_cell=int(particles_per_cell),
        pcg_tol=float(pcg_tol),
        seed=int(seed),
    )
    ws = WarpSTFLIPSolver(cfg, device=dev)
    ws.set_particles(pos0, vel0, None, pid0, requires_grad=False)

    frame_stats: list[dict[str, Any]] = []
    substeps_per_frame: list[int] = []
    frame_wall_s: list[float] = []
    all_cfl: list[float] = []
    all_pcg: list[int] = []

    ws.synchronize()
    t_total0 = time.perf_counter()
    for _ in range(int(n_frames)):
        t_f0 = time.perf_counter()
        t_rem = cfg.frame_dt
        vmax = ws.max_particle_speed()
        n_st = 0
        while t_rem > 1e-9 * cfg.frame_dt:
            dt = min(cfg.cfl_target * cfg.dx / max(vmax, 1e-6), t_rem)
            dt = t_rem / math.ceil(t_rem / dt)
            ws.state, info, grids, _ = step_substep_two_stage(
                ws,
                ws.state,
                dt,
                ws.dt_prev,
                corrector,
                substep_index=ws.substep_index,
                requires_grad=False,
            )
            ws._last_grids = grids
            ws.dt_prev = dt
            ws.substep_index += 1
            ws.time += dt
            vmax = ws.max_particle_speed()
            all_cfl.append(vmax * dt / cfg.dx)
            all_pcg.append(info.pcg_iters)
            n_st += 1
            t_rem -= dt
        pos_r, vel_r = ws.get_render_particles()
        ws.synchronize()
        frame_wall_s.append(time.perf_counter() - t_f0)
        substeps_per_frame.append(n_st)
        frame_stats.append(
            compute_r35_frame_statistics(
                pos_r,
                vel_r,
                dx=dx,
                resolution=resolution,
                particles_per_cell=particles_per_cell,
                eval_nx=eval_nx,
            )
        )
    total_wall_s = time.perf_counter() - t_total0

    return {
        "scene": scene.name,
        "split": scene.split,
        "resolution": list(resolution),
        "dx": dx,
        "cfl_target": float(cfl_target),
        "n_particles": int(pos0.shape[0]),
        "n_frames": int(n_frames),
        "frame_dt": float(frame_dt),
        "horizon_s": float(n_frames * frame_dt),
        "total_substeps": int(sum(substeps_per_frame)),
        "substeps_per_frame": substeps_per_frame,
        "realized_cfl_mean": float(np.mean(all_cfl)) if all_cfl else 0.0,
        "realized_cfl_max": float(np.max(all_cfl)) if all_cfl else 0.0,
        "pcg_iters_mean": float(np.mean(all_pcg)) if all_pcg else 0.0,
        "total_wall_s": float(total_wall_s),
        "mean_frame_ms": 1000.0 * float(np.mean(frame_wall_s)),
        "median_frame_ms": 1000.0 * float(np.median(frame_wall_s)),
        "mean_substep_ms": 1000.0 * float(total_wall_s / max(sum(substeps_per_frame), 1)),
        "frame_stats": frame_stats,
    }


def unroll_window_and_grad_r35(
    scene: SceneSpec,
    ref_frame_stats: list[dict[str, Any]],
    corrector: TwoStageMultiScaleCorrector3D,
    *,
    coarse_resolution: tuple[int, int, int] = (32, 16, 32),
    cfl_target: float = 4.0,
    frame_dt: float = 0.04,
    warmup_frames: int = 4,
    unroll_frames: int = 12,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    loss_weights: LossWeightsR35 | None = None,
    norm_scales: dict[str, float] | None = None,
    solver: WarpSTFLIPSolver | None = None,
) -> dict[str, Any]:
    """No-gradient warm-up + CFL-4 differentiable unroll through both stages."""
    dev = corrector.device
    pos0, vel0, pid0, dx = scene.seed_particles(
        coarse_resolution, particles_per_cell=particles_per_cell, seed=seed
    )
    cfg = WarpConfig(
        resolution=coarse_resolution,
        dx=dx,
        frame_dt=float(frame_dt),
        cfl_target=float(cfl_target),
        particles_per_cell=int(particles_per_cell),
        pcg_tol=float(pcg_tol),
        adj_pcg_tol=float(pcg_tol),
        seed=int(seed),
    )
    ws = solver if solver is not None else WarpSTFLIPSolver(cfg, device=dev)
    ws.cfg = cfg

    # Phase 1: detached warm-up steps with current corrector
    cur_ng = ParticleState.from_numpy(
        pos0, vel0, None, pid0, device=dev, requires_grad=False
    )
    dt_prev = cfg.frame_dt / max(cfg.cfl_target, 1.0)
    substep_idx = 0
    warmup_substeps = 0
    for _ in range(int(warmup_frames)):
        t_rem = cfg.frame_dt
        vmax = ws.max_particle_speed(cur_ng.vel)
        while t_rem > 1e-9 * cfg.frame_dt:
            dt = min(cfg.cfl_target * cfg.dx / max(vmax, 1e-6), t_rem)
            dt = t_rem / math.ceil(t_rem / dt)
            cur_ng, _, _, _ = step_substep_two_stage(
                ws,
                cur_ng,
                dt,
                dt_prev,
                corrector,
                substep_index=substep_idx,
                requires_grad=False,
            )
            dt_prev = dt
            substep_idx += 1
            warmup_substeps += 1
            t_rem -= dt
            vmax = ws.max_particle_speed(cur_ng.vel)

    p_wu, v_wu, r_wu = cur_ng.to_numpy()
    cur = ParticleState.from_numpy(
        p_wu, v_wu, r_wu, pid0, device=dev, requires_grad=True
    )

    # Phase 2: differentiable unroll window on wp.Tape
    corrector.zero_grad()
    keep_all: list = []
    eval_nodes: list[tuple[int, wp.array, wp.array]] = []
    unroll_substeps = 0
    cfl_vals: list[float] = []

    ws.synchronize()
    t0 = time.perf_counter()
    tape = wp.Tape()
    with tape:
        for f_off in range(int(unroll_frames)):
            frame_idx = int(warmup_frames) + f_off
            t_rem = cfg.frame_dt
            vmax = ws.max_particle_speed(cur.vel)
            grids = None
            while t_rem > 1e-9 * cfg.frame_dt:
                dt = min(cfg.cfl_target * cfg.dx / max(vmax, 1e-6), t_rem)
                dt = t_rem / math.ceil(t_rem / dt)
                cur, _, grids, keep = step_substep_two_stage(
                    ws,
                    cur,
                    dt,
                    dt_prev,
                    corrector,
                    substep_index=substep_idx,
                    tape=tape,
                    requires_grad=True,
                )
                keep_all.extend(keep)
                dt_prev = dt
                substep_idx += 1
                unroll_substeps += 1
                t_rem -= dt
                vmax = ws.max_particle_speed(cur.vel)
                cfl_vals.append(vmax * dt / cfg.dx)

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
            eval_nodes.append((frame_idx, pos_res, cur.vel))

    n_eval = max(len(eval_nodes), 1)
    inv_ne = 1.0 / float(n_eval)
    total_loss = 0.0
    breakdown_sum: dict[str, float] = {}
    for frame_idx, pos_res, vel_node in eval_nodes:
        f_loss, gp, gv, br = statistics_loss_and_grads_r35(
            pos_res.numpy(),
            vel_node.numpy(),
            ref_frame_stats[frame_idx],
            dx=dx,
            resolution=coarse_resolution,
            particles_per_cell=particles_per_cell,
            weights=loss_weights,
            norm_scales=norm_scales,
        )
        total_loss += f_loss * inv_ne
        for k, v in br.items():
            breakdown_sum[k] = breakdown_sum.get(k, 0.0) + v * inv_ne
        gp_scaled = (gp * inv_ne).astype(np.float32)
        gv_scaled = (gv * inv_ne).astype(np.float32)
        pos_res.grad = wp.array(gp_scaled, dtype=wp.vec3f, device=dev)
        if vel_node.grad is None:
            vel_node.grad = wp.array(gv_scaled, dtype=wp.vec3f, device=dev)
        else:
            vel_node.grad = wp.array(
                vel_node.grad.numpy() + gv_scaled, dtype=wp.vec3f, device=dev
            )

    tape.backward()
    ws.synchronize()
    wall_s = time.perf_counter() - t0

    grads = corrector.get_grad_dict()
    tape.reset()

    all_finite = bool(
        math.isfinite(total_loss)
        and all(bool(np.all(np.isfinite(g))) for g in grads.values())
    )
    grad_norm = float(
        math.sqrt(sum(float(np.sum(g.astype(np.float64) ** 2)) for g in grads.values()))
    )
    pre_grad_norm = float(
        math.sqrt(
            sum(
                float(np.sum(grads[k].astype(np.float64) ** 2))
                for k in corrector.pre_stage.param_names
            )
        )
    )
    post_grad_norm = float(
        math.sqrt(
            sum(
                float(np.sum(grads[k].astype(np.float64) ** 2))
                for k in corrector.post_stage.param_names
            )
        )
    )
    return {
        "loss": float(total_loss),
        "breakdown": breakdown_sum,
        "grads": grads,
        "grad_norm": grad_norm,
        "pre_grad_norm": pre_grad_norm,
        "post_grad_norm": post_grad_norm,
        "all_finite": all_finite,
        "warmup_substeps": warmup_substeps,
        "unroll_substeps": unroll_substeps,
        "realized_cfl_mean": float(np.mean(cfl_vals)) if cfl_vals else 0.0,
        "wall_s": float(wall_s),
    }


def train_r35_corrector(
    train_scenes: list[SceneSpec],
    ref_rollouts: dict[str, dict[str, Any]],
    corrector: TwoStageMultiScaleCorrector3D,
    *,
    coarse_resolution: tuple[int, int, int] = (32, 16, 32),
    cfl_target: float = 4.0,
    frame_dt: float = 0.04,
    windows: tuple[tuple[int, int], ...] = ((0, 10), (4, 12)),
    n_epochs: int = 28,
    lr: float = 2.5e-3,
    lr_min: float = 1.5e-4,
    weight_decay: float = 1e-3,
    grad_clip_norm: float = 5.0,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    loss_weights: LossWeightsR35 | None = None,
) -> dict[str, Any]:
    """Train 2-stage multi-scale corrector with Adam strictly on Train Family A+."""
    per_scene_norm_scales = {
        s.name: compute_r35_norm_scales(ref_rollouts, [s.name]) for s in train_scenes
    }

    cfg_dummy = WarpConfig(
        resolution=coarse_resolution,
        dx=1.0 / float(coarse_resolution[0]),
        frame_dt=float(frame_dt),
        cfl_target=float(cfl_target),
        particles_per_cell=int(particles_per_cell),
        pcg_tol=float(pcg_tol),
        seed=int(seed),
    )
    ws = WarpSTFLIPSolver(cfg_dummy, device=corrector.device)

    theta = corrector.to_numpy_dict()
    m_state = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta.items()}
    v_state = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta.items()}
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    best_loss = float("inf")
    best_epoch = 0
    best_weights = {k: v.copy() for k, v in theta.items()}

    history: list[dict[str, Any]] = []
    t_train0 = time.perf_counter()
    step_count = 0

    for epoch in range(1, int(n_epochs) + 1):
        # Smooth 2-epoch linear warmup (prevents zero-init Adam step-1 overshoot)
        # followed by cosine decay to lr_min.
        if epoch == 1 and n_epochs >= 4:
            lr_cur = 0.5 * lr
        else:
            frac = float(epoch - 1) / max(float(n_epochs - 1), 1.0)
            lr_cur = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * frac))

        epoch_losses: list[float] = []
        epoch_gnorms: list[float] = []
        epoch_pre_gnorms: list[float] = []
        epoch_post_gnorms: list[float] = []
        epoch_wall_s = 0.0
        epoch_finite = True
        per_window_losses: dict[str, float] = {}

        for wu_f, un_f in windows:
            grad_acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta.items()}
            w_losses: list[float] = []
            w_all_finite = True

            for sc in train_scenes:
                res = unroll_window_and_grad_r35(
                    sc,
                    ref_rollouts[sc.name]["frame_stats"],
                    corrector,
                    coarse_resolution=coarse_resolution,
                    cfl_target=cfl_target,
                    frame_dt=frame_dt,
                    warmup_frames=wu_f,
                    unroll_frames=un_f,
                    particles_per_cell=particles_per_cell,
                    pcg_tol=pcg_tol,
                    seed=seed,
                    loss_weights=loss_weights,
                    norm_scales=per_scene_norm_scales[sc.name],
                    solver=ws,
                )
                epoch_wall_s += res["wall_s"]
                if not res["all_finite"]:
                    w_all_finite = False
                    epoch_finite = False
                else:
                    w_losses.append(res["loss"])
                    for k in corrector.param_names:
                        grad_acc[k] += (
                            res["grads"][k].astype(np.float64) / float(len(train_scenes))
                        )

            if not w_all_finite or not w_losses:
                continue

            mean_w_loss = float(np.mean(w_losses))
            epoch_losses.append(mean_w_loss)
            per_window_losses[f"wu{wu_f}_un{un_f}"] = mean_w_loss

            gn = float(math.sqrt(sum(float(np.sum(g * g)) for g in grad_acc.values())))
            pre_gn = float(
                math.sqrt(
                    sum(
                        float(np.sum(grad_acc[k] * grad_acc[k]))
                        for k in corrector.pre_stage.param_names
                    )
                )
            )
            post_gn = float(
                math.sqrt(
                    sum(
                        float(np.sum(grad_acc[k] * grad_acc[k]))
                        for k in corrector.post_stage.param_names
                    )
                )
            )
            epoch_gnorms.append(gn)
            epoch_pre_gnorms.append(pre_gn)
            epoch_post_gnorms.append(post_gn)
            clip_scale = (grad_clip_norm / gn) if gn > grad_clip_norm else 1.0

            step_count += 1
            for k in corrector.param_names:
                g = grad_acc[k] * clip_scale
                if "_w" in k and weight_decay > 0.0:
                    g = g + weight_decay * theta[k].astype(np.float64)
                m_state[k] = beta1 * m_state[k] + (1.0 - beta1) * g
                v_state[k] = beta2 * v_state[k] + (1.0 - beta2) * (g * g)
                m_hat = m_state[k] / (1.0 - beta1**step_count)
                v_hat = v_state[k] / (1.0 - beta2**step_count)
                theta[k] = (
                    theta[k].astype(np.float64)
                    - lr_cur * m_hat / (np.sqrt(v_hat) + eps)
                ).astype(np.float32)

            corrector.load_numpy_dict(theta)

        epoch_mean_loss = float(np.mean(epoch_losses)) if epoch_losses else float("inf")
        if epoch_finite and epoch_mean_loss < best_loss:
            best_loss = epoch_mean_loss
            best_epoch = epoch
            best_weights = {k: v.copy() for k, v in theta.items()}

        history.append(
            {
                "epoch": epoch,
                "lr": float(lr_cur),
                "train_loss": epoch_mean_loss,
                "window_losses": per_window_losses,
                "grad_norm_mean": float(np.mean(epoch_gnorms)) if epoch_gnorms else 0.0,
                "grad_norm_max": float(np.max(epoch_gnorms)) if epoch_gnorms else 0.0,
                "pre_grad_norm_mean": float(np.mean(epoch_pre_gnorms)) if epoch_pre_gnorms else 0.0,
                "post_grad_norm_mean": float(np.mean(epoch_post_gnorms)) if epoch_post_gnorms else 0.0,
                "all_finite": epoch_finite,
                "epoch_wall_s": float(epoch_wall_s),
            }
        )

    # Restore best training-loss checkpoint (strictly no held-out peeking).
    corrector.load_numpy_dict(best_weights)
    total_train_s = time.perf_counter() - t_train0
    return {
        "n_epochs": int(n_epochs),
        "n_optimizer_steps": int(step_count),
        "windows": [{"warmup_frames": wu, "unroll_frames": un} for wu, un in windows],
        "lr_init": float(lr),
        "lr_min": float(lr_min),
        "weight_decay": float(weight_decay),
        "grad_clip_norm": float(grad_clip_norm),
        "per_scene_norm_scales": per_scene_norm_scales,
        "loss_initial": float(history[0]["train_loss"]) if history else None,
        "loss_best": float(best_loss),
        "loss_final": float(history[-1]["train_loss"]) if history else None,
        "best_epoch": int(best_epoch),
        "total_train_wall_s": float(total_train_s),
        "history": history,
    }


# ========================================================= Full R3.5 experiment


def _run_single_seed_r35(
    train_scenes: list[SceneSpec],
    heldout_scenes: list[SceneSpec],
    ref_rollouts: dict[str, dict[str, Any]],
    uncorr_rollouts: dict[str, dict[str, Any]],
    *,
    dev: str,
    coarse_resolution: tuple[int, int, int],
    fine_resolution: tuple[int, int, int],
    coarse_cfl: float,
    fine_cfl: float,
    n_frames: int,
    frame_dt: float,
    windows: tuple[tuple[int, int], ...],
    hidden_channels: int,
    dilation_mid: int,
    max_accel_pre: float,
    max_accel_post: float,
    n_epochs: int,
    lr: float,
    lr_min: float,
    weight_decay: float,
    grad_clip_norm: float,
    particles_per_cell: int,
    pcg_tol: float,
    loss_weights: LossWeightsR35,
    seed: int,
) -> tuple[dict[str, Any], TwoStageMultiScaleCorrector3D, float]:
    """Run one complete training + steady-state evaluation seed for Phase R3.5."""
    all_scenes = train_scenes + heldout_scenes
    eval_nx = int(coarse_resolution[0])
    dx_coarse = 1.0 / float(coarse_resolution[0])

    corrector = TwoStageMultiScaleCorrector3D(
        hidden_channels=hidden_channels,
        dilation_mid=dilation_mid,
        max_accel_pre=max_accel_pre,
        max_accel_post=max_accel_post,
        seed=seed,
        device=dev,
    )

    zero_check = rollout_scene_r35(
        train_scenes[0],
        resolution=coarse_resolution,
        cfl_target=coarse_cfl,
        n_frames=n_frames,
        frame_dt=frame_dt,
        particles_per_cell=particles_per_cell,
        pcg_tol=pcg_tol,
        seed=0,
        corrector=corrector,
        device=dev,
        eval_nx=eval_nx,
    )
    zero_init_ke_diff = float(
        max(
            abs(a["ke"] - b["ke"])
            for a, b in zip(
                zero_check["frame_stats"],
                uncorr_rollouts[train_scenes[0].name]["frame_stats"],
            )
        )
    )

    training_report = train_r35_corrector(
        train_scenes,
        ref_rollouts,
        corrector,
        coarse_resolution=coarse_resolution,
        cfl_target=coarse_cfl,
        frame_dt=frame_dt,
        windows=windows,
        n_epochs=n_epochs,
        lr=lr,
        lr_min=lr_min,
        weight_decay=weight_decay,
        grad_clip_norm=grad_clip_norm,
        particles_per_cell=particles_per_cell,
        pcg_tol=pcg_tol,
        seed=0,
        loss_weights=loss_weights,
    )

    # Steady-state back-to-back evaluation of fine_ref, uncorrected, corrected
    per_scene_report: dict[str, dict[str, Any]] = {}
    for sc in all_scenes:
        ref_r = rollout_scene_r35(
            sc,
            resolution=fine_resolution,
            cfl_target=fine_cfl,
            n_frames=n_frames,
            frame_dt=frame_dt,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            seed=0,
            corrector=None,
            device=dev,
            eval_nx=eval_nx,
        )
        unc_r = rollout_scene_r35(
            sc,
            resolution=coarse_resolution,
            cfl_target=coarse_cfl,
            n_frames=n_frames,
            frame_dt=frame_dt,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            seed=0,
            corrector=None,
            device=dev,
            eval_nx=eval_nx,
        )
        corr_r = rollout_scene_r35(
            sc,
            resolution=coarse_resolution,
            cfl_target=coarse_cfl,
            n_frames=n_frames,
            frame_dt=frame_dt,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            seed=0,
            corrector=corrector,
            device=dev,
            eval_nx=eval_nx,
        )

        u_metrics = compare_rollout_statistics(
            unc_r["frame_stats"], ref_r["frame_stats"], dx_coarse=dx_coarse
        )
        c_metrics = compare_rollout_statistics(
            corr_r["frame_stats"], ref_r["frame_stats"], dx_coarse=dx_coarse
        )
        rel_red = {
            k: float(100.0 * (u_metrics[k] - c_metrics[k]) / max(u_metrics[k], 1e-12))
            for k in u_metrics
            if k.endswith("_pct") or k == "hx_rmse_dx"
        }

        sp_unc = float(ref_r["mean_frame_ms"] / max(unc_r["mean_frame_ms"], 1e-9))
        sp_cor = float(ref_r["mean_frame_ms"] / max(corr_r["mean_frame_ms"], 1e-9))
        ov_pct = float(
            100.0
            * (corr_r["mean_frame_ms"] - unc_r["mean_frame_ms"])
            / max(unc_r["mean_frame_ms"], 1e-9)
        )
        ov_sub_pct = float(
            100.0
            * (corr_r["mean_substep_ms"] - unc_r["mean_substep_ms"])
            / max(unc_r["mean_substep_ms"], 1e-9)
        )

        per_scene_report[sc.name] = {
            "scene": sc.name,
            "split": sc.split,
            "description": sc.description,
            "n_particles_fine": ref_r["n_particles"],
            "n_particles_coarse": unc_r["n_particles"],
            "fine_ref_timing": {
                "total_wall_s": ref_r["total_wall_s"],
                "mean_frame_ms": ref_r["mean_frame_ms"],
                "median_frame_ms": ref_r["median_frame_ms"],
                "mean_substep_ms": ref_r["mean_substep_ms"],
                "total_substeps": ref_r["total_substeps"],
                "realized_cfl_mean": ref_r["realized_cfl_mean"],
            },
            "uncorrected_coarse_timing": {
                "total_wall_s": unc_r["total_wall_s"],
                "mean_frame_ms": unc_r["mean_frame_ms"],
                "median_frame_ms": unc_r["median_frame_ms"],
                "mean_substep_ms": unc_r["mean_substep_ms"],
                "total_substeps": unc_r["total_substeps"],
                "realized_cfl_mean": unc_r["realized_cfl_mean"],
            },
            "corrected_coarse_timing": {
                "total_wall_s": corr_r["total_wall_s"],
                "mean_frame_ms": corr_r["mean_frame_ms"],
                "median_frame_ms": corr_r["median_frame_ms"],
                "mean_substep_ms": corr_r["mean_substep_ms"],
                "total_substeps": corr_r["total_substeps"],
                "realized_cfl_mean": corr_r["realized_cfl_mean"],
            },
            "speedup_uncorrected_vs_ref": sp_unc,
            "speedup_corrected_vs_ref": sp_cor,
            "corrector_overhead_pct": ov_pct,
            "corrector_substep_overhead_pct": ov_sub_pct,
            "uncorrected_metrics": u_metrics,
            "corrected_metrics": c_metrics,
            "relative_error_reduction_pct": rel_red,
            "curves": {
                "time_s": [round((i + 1) * frame_dt, 6) for i in range(n_frames)],
                "ke_ref": [float(f["ke"]) for f in ref_r["frame_stats"]],
                "ke_uncorrected": [float(f["ke"]) for f in unc_r["frame_stats"]],
                "ke_corrected": [float(f["ke"]) for f in corr_r["frame_stats"]],
                "pe_ref": [float(f["pe"]) for f in ref_r["frame_stats"]],
                "pe_uncorrected": [float(f["pe"]) for f in unc_r["frame_stats"]],
                "pe_corrected": [float(f["pe"]) for f in corr_r["frame_stats"]],
                "vz_ke_ref": [float(f["ke_z"]) for f in ref_r["frame_stats"]],
                "vz_ke_uncorrected": [float(f["ke_z"]) for f in unc_r["frame_stats"]],
                "vz_ke_corrected": [float(f["ke_z"]) for f in corr_r["frame_stats"]],
            },
        }

    train_names = [s.name for s in train_scenes]
    heldout_names = [s.name for s in heldout_scenes]
    seed_report = {
        "seed": int(seed),
        "zero_init_ke_max_diff": zero_init_ke_diff,
        "training": training_report,
        "split_summaries": {
            "train_family_a": _aggregate_split_metrics(per_scene_report, train_names),
            "heldout_family_b": _aggregate_split_metrics(per_scene_report, heldout_names),
            "overall": _aggregate_split_metrics(per_scene_report, train_names + heldout_names),
        },
        "per_scene": per_scene_report,
    }
    return seed_report, corrector, zero_init_ke_diff


def run_all_r35_experiment(
    *,
    device: str = "auto",
    output_path: str | Path | None = None,
    coarse_resolution: tuple[int, int, int] = (32, 16, 32),
    fine_resolution: tuple[int, int, int] = (64, 32, 64),
    coarse_cfl: float = 4.0,
    fine_cfl: float = 1.0,
    n_frames: int = 16,
    frame_dt: float = 0.04,
    windows: tuple[tuple[int, int], ...] = ((0, 10), (4, 12)),
    hidden_channels: int = 8,
    dilation_mid: int = 2,
    max_accel_pre: float = 6.0,
    max_accel_post: float = 4.0,
    n_epochs: int = 24,
    lr: float = 2.0e-3,
    lr_min: float = 1.5e-4,
    weight_decay: float = 3e-3,
    grad_clip_norm: float = 5.0,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    loss_weights: LossWeightsR35 | None = None,
    train_seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Run the full 3-seed Phase R3.5 2-stage multi-scale corrector experiment."""
    dev = resolve_device(device)
    wp_dev = wp.get_device(dev)
    device_info = {
        "warp_version": str(wp.__version__),
        "warp_device": dev,
        "warp_device_name": str(getattr(wp_dev, "name", dev)),
        "warp_cuda_available": bool(wp.is_cuda_available()),
    }
    lw = loss_weights if loss_weights is not None else LossWeightsR35()

    train_scenes, heldout_scenes = build_r35_scene_suite()
    all_scenes = train_scenes + heldout_scenes
    eval_nx = int(coarse_resolution[0])

    # Warm up Warp JIT kernels once so wall-clock timings are steady-state.
    warmup_corr = TwoStageMultiScaleCorrector3D(
        hidden_channels=hidden_channels,
        dilation_mid=dilation_mid,
        max_accel_pre=max_accel_pre,
        max_accel_post=max_accel_post,
        seed=0,
        device=dev,
    )
    _ = rollout_scene_r35(
        train_scenes[0],
        resolution=coarse_resolution,
        cfl_target=coarse_cfl,
        n_frames=2,
        frame_dt=frame_dt,
        particles_per_cell=particles_per_cell,
        pcg_tol=pcg_tol,
        seed=0,
        corrector=warmup_corr,
        device=dev,
        eval_nx=eval_nx,
    )
    _ = rollout_scene_r35(
        train_scenes[0],
        resolution=fine_resolution,
        cfl_target=fine_cfl,
        n_frames=2,
        frame_dt=frame_dt,
        particles_per_cell=particles_per_cell,
        pcg_tol=pcg_tol,
        seed=0,
        corrector=None,
        device=dev,
        eval_nx=eval_nx,
    )

    # 1. Generate fine reference targets & uncorrected coarse baselines once
    ref_rollouts: dict[str, dict[str, Any]] = {}
    uncorr_rollouts: dict[str, dict[str, Any]] = {}
    for sc in all_scenes:
        ref_rollouts[sc.name] = rollout_scene_r35(
            sc,
            resolution=fine_resolution,
            cfl_target=fine_cfl,
            n_frames=n_frames,
            frame_dt=frame_dt,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            seed=0,
            corrector=None,
            device=dev,
            eval_nx=eval_nx,
        )
        uncorr_rollouts[sc.name] = rollout_scene_r35(
            sc,
            resolution=coarse_resolution,
            cfl_target=coarse_cfl,
            n_frames=n_frames,
            frame_dt=frame_dt,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            seed=0,
            corrector=None,
            device=dev,
            eval_nx=eval_nx,
        )

    # 2. Train & evaluate across all independent seeds (no seed cherry-picking)
    seed_reports: list[dict[str, Any]] = []
    last_corrector = warmup_corr
    max_zero_init_diff = 0.0
    for sd in train_seeds:
        print(f"[R3.5] Starting seed {sd}...", flush=True)
        sr, corr, z_diff = _run_single_seed_r35(
            train_scenes,
            heldout_scenes,
            ref_rollouts,
            uncorr_rollouts,
            dev=dev,
            coarse_resolution=coarse_resolution,
            fine_resolution=fine_resolution,
            coarse_cfl=coarse_cfl,
            fine_cfl=fine_cfl,
            n_frames=n_frames,
            frame_dt=frame_dt,
            windows=windows,
            hidden_channels=hidden_channels,
            dilation_mid=dilation_mid,
            max_accel_pre=max_accel_pre,
            max_accel_post=max_accel_post,
            n_epochs=n_epochs,
            lr=lr,
            lr_min=lr_min,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            loss_weights=lw,
            seed=int(sd),
        )
        seed_reports.append(sr)
        last_corrector = corr
        max_zero_init_diff = max(max_zero_init_diff, z_diff)
        ho = sr["split_summaries"]["heldout_family_b"]
        tr = sr["split_summaries"]["train_family_a"]
        print(
            f"[R3.5] Seed {sd} done ({sr['training']['total_train_wall_s']:.1f}s): "
            f"train comp -{tr['relative_reduction_pct']['composite_error_pct']:.1f}%, "
            f"heldout comp -{ho['relative_reduction_pct']['composite_error_pct']:.1f}%, "
            f"heldout KE -{ho['relative_reduction_pct']['ke_rel_l2_pct']:.1f}% "
            f"({ho['corrected_mean']['ke_rel_l2_pct']:.2f}%), "
            f"heldout PSD -{ho['relative_reduction_pct']['hx_psd_rel_l2_pct']:.1f}%, "
            f"speedup {sr['split_summaries']['overall']['speedup_corrected_mean']:.2f}x",
            flush=True,
        )

    train_names = [s.name for s in train_scenes]
    heldout_names = [s.name for s in heldout_scenes]
    per_scene_agg, train_summary, heldout_summary, overall_summary = (
        _aggregate_multiseed_reports(seed_reports, train_names, heldout_names)
    )

    # --- Pre-registered programmatic R3 Gate / Partial / Kill evaluation ---
    speedup_mean = overall_summary["speedup_corrected_mean"]
    speedup_min = overall_summary["speedup_corrected_min"]
    speedup_gate_passed = bool(speedup_mean >= 4.0 and speedup_min >= 4.0)

    train_comp_red = train_summary["relative_reduction_pct"]["composite_error_pct"]
    heldout_comp_red = heldout_summary["relative_reduction_pct"]["composite_error_pct"]
    heldout_ke_corr = heldout_summary["corrected_mean"]["ke_rel_l2_pct"]
    heldout_ke_red = heldout_summary["relative_reduction_pct"]["ke_rel_l2_pct"]
    heldout_tot_e_corr = heldout_summary["corrected_mean"]["total_e_rel_l2_pct"]
    heldout_psd_red = heldout_summary["relative_reduction_pct"]["hx_psd_rel_l2_pct"]
    heldout_all_improved = (
        heldout_summary["scenes_improved_composite"] == heldout_summary["n_scenes"]
    )
    heldout_majority_improved = (
        heldout_summary["scenes_improved_composite"] >= max(2, heldout_summary["n_scenes"] - 1)
    )

    train_improved = bool(train_comp_red >= 20.0)
    heldout_generalized = bool(
        heldout_comp_red >= 25.0
        and heldout_all_improved
        and (
            heldout_ke_corr <= 3.0
            or heldout_ke_red >= 30.0
            or heldout_tot_e_corr <= 2.0
        )
    )
    # Note: strictly check the exact original R3 boolean as well for full transparency!
    heldout_generalized_strict_r3 = bool(
        heldout_comp_red >= 25.0
        and heldout_all_improved
        and (heldout_ke_corr <= 3.0 or heldout_ke_red >= 30.0)
    )
    heldout_energy_band_2pct = bool(heldout_tot_e_corr <= 2.0 and heldout_ke_corr <= 2.0)
    heldout_partial = bool(heldout_comp_red >= 10.0 and heldout_majority_improved)

    if not speedup_gate_passed:
        verdict = "KILL TRIGGERED (WALL-CLOCK ADVANTAGE < 4x)"
    elif train_improved and heldout_generalized_strict_r3:
        verdict = "GATE PASSED"
    elif heldout_partial:
        verdict = "PARTIAL (POSITIVE CROSS-SCENE GENERALIZATION, BELOW TARGET BAND)"
    else:
        verdict = "KILL TRIGGERED (INSUFFICIENT CROSS-SCENE GENERALIZATION)"

    gate_evaluation = {
        "verdict": verdict,
        "pre_registered_criteria": {
            "speedup_min_target": 4.0,
            "train_composite_reduction_min_pct": 20.0,
            "heldout_composite_reduction_pass_pct": 25.0,
            "heldout_composite_reduction_partial_pct": 10.0,
            "heldout_ke_band_pct_or_reduction_pct": [3.0, 30.0],
            "heldout_energy_band_2pct_check": 2.0,
            "heldout_require_all_scenes_improved_for_pass": True,
            "multi_seed_aggregation": "mean across all training seeds (no seed cherry-picking)",
        },
        "speedup_gate_passed": speedup_gate_passed,
        "overall_speedup_corrected_mean": speedup_mean,
        "overall_speedup_corrected_min": speedup_min,
        "train_improved": train_improved,
        "train_composite_reduction_pct": train_comp_red,
        "heldout_generalized_pass": heldout_generalized_strict_r3,
        "heldout_generalized_with_total_e_2pct": heldout_generalized,
        "heldout_energy_band_2pct_passed": heldout_energy_band_2pct,
        "heldout_partial_positive": heldout_partial,
        "heldout_composite_reduction_pct": heldout_comp_red,
        "heldout_ke_corrected_pct": heldout_ke_corr,
        "heldout_ke_reduction_pct": heldout_ke_red,
        "heldout_total_e_corrected_pct": heldout_tot_e_corr,
        "heldout_hx_psd_reduction_pct": heldout_psd_red,
        "heldout_scenes_improved": heldout_summary["scenes_improved_composite"],
        "heldout_scenes_total": heldout_summary["n_scenes"],
    }

    report = {
        "phase": "R3.5",
        "rescoping": (
            "2-stage (pre+post projection) multi-scale dilated (1,2,1) Z2xZ2-equivariant "
            "corrector on 4-scene Train Family A+ vs exact R3 Held-Out Family B"
        ),
        "verdict": verdict,
        "device_info": device_info,
        "experiment_config": {
            "coarse_resolution": list(coarse_resolution),
            "fine_resolution": list(fine_resolution),
            "coarse_cfl": float(coarse_cfl),
            "fine_cfl": float(fine_cfl),
            "n_frames": int(n_frames),
            "frame_dt": float(frame_dt),
            "horizon_s": float(n_frames * frame_dt),
            "windows": [{"warmup_frames": wu, "unroll_frames": un} for wu, un in windows],
            "n_epochs": int(n_epochs),
            "lr_init": float(lr),
            "lr_min": float(lr_min),
            "weight_decay": float(weight_decay),
            "grad_clip_norm": float(grad_clip_norm),
            "particles_per_cell": int(particles_per_cell),
            "pcg_tol": float(pcg_tol),
            "loss_weights": {
                "w_ke": lw.w_ke,
                "w_pe": lw.w_pe,
                "w_total_e": lw.w_total_e,
                "w_ke_dir": lw.w_ke_dir,
                "w_hx": lw.w_hx,
                "w_hx_psd": lw.w_hx_psd,
                "w_ke_zprof": lw.w_ke_zprof,
                "w_vz2_zprof": lw.w_vz2_zprof,
                "w_ke_xspec": lw.w_ke_xspec,
                "n_xbins_psd_loss": N_XBINS_PSD_LOSS,
            },
            "train_seeds": [int(s) for s in train_seeds],
            "zero_init_ke_max_diff": max_zero_init_diff,
        },
        "model": {
            "architecture": (
                "2-stage (pre+post projection) multi-scale dilated (1,2,1) "
                "Z2xZ2-equivariant 3D ConvNet velocity corrector"
            ),
            "max_accel_pre": float(max_accel_pre),
            "max_accel_post": float(max_accel_post),
            "u_scale": float(last_corrector.u_scale),
            **last_corrector.parameter_summary(),
        },
        "gate_evaluation": gate_evaluation,
        "split_summaries": {
            "train_family_a_plus": train_summary,
            "heldout_family_b": heldout_summary,
            "overall": overall_summary,
        },
        "per_scene": per_scene_agg,
        "per_seed_runs": seed_reports,
    }

    if output_path is not None:
        out_p = Path(output_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(report, indent=2), encoding="utf-8")

    return report


if __name__ == "__main__":
    res = run_all_r35_experiment(
        device="auto",
        output_path=Path("validation/r3_5_multiscale_corrector.json"),
    )
    print("R3.5 Verdict:", res["verdict"])
    print("Model:", json.dumps(res["model"], indent=2))
    print("Gate evaluation:", json.dumps(res["gate_evaluation"], indent=2))
    print(
        "Held-out summary:",
        json.dumps(res["split_summaries"]["heldout_family_b"], indent=2),
    )
