"""Phase R3.6: Strictly Energy-Non-Creating Skew-Symmetric (Gyroscopic + Passive
Damping) Multi-Scale Z2 x Z2-Equivariant Hybrid ST-FLIP Corrector.

Directly tests the decisive R3.5 post-mortem hypothesis without modifying
``stflip/diff/r3_corrector.py`` or ``stflip/diff/r3_5_multiscale.py`` (keeping
all prior phase artifacts 100% bit-for-bit reproducible):

1. **Strictly energy-non-creating inductive bias (pure NVIDIA Warp, zero PyTorch):**
   - Each stage predicts a 3-component **axial rotation vector** ``Omega(x)``
     (pseudovector with exact ``Z2 x Z2`` parities ``(+,-), (-,+), (-,-)``) and
     a **non-negative scalar damping rate** ``gamma(x) >= 0`` (true scalar with
     parity ``(+,+)``).
   - The instantaneous cell-centered acceleration is:
     ``a_corr = Omega x u - gamma * u``
     which satisfies ``u · a_corr = -gamma * |u|^2 <= 0`` **identically** at
     every point (mathematically incapable of creating kinetic energy even on
     extreme out-of-distribution head-on wave collisions).
   - For finite CFL-4 timesteps ``dt``, the cell velocity update uses the exact
     skew-symmetric **Cayley rotation** + implicit passive damping:
     ``r = 0.5 * dt * Omega``
     ``u_rot = u_c + (2 / (1 + |r|^2)) * (r x u_c + r x (r x u_c))``
     ``u_c'  = u_rot / (1 + dt * gamma)``
     where ``|u_rot|^2 == |u_c|^2`` identically and ``|u_c'|^2 <= |u_c|^2``.
   - Mapping to staggered MAC faces via the exact transpose ``M P^T`` of the
     masked cell-averaging operator ``P M`` (``u_c = P M u_face``) guarantees
     by discrete adjointness + Jensen's inequality that the **global staggered
     MAC grid kinetic energy is strictly non-increasing**:
     ``0.5 * ||u_face + M P^T du_c||^2 <= 0.5 * ||u_face||^2``
     for ANY ``Omega(x)``, ANY ``gamma(x) >= 0``, ANY ``dt > 0``, and ANY
     network weights.
   - Output weights and biases are **strictly zero-initialized**, so epoch 0 is
     bit-for-bit identical to the uncorrected coarse CFL-4 ST-FLIP baseline
     while maintaining exact non-zero gradient flow into all 4 output channels
     from step 1.
2. **2-stage (pre- + post-projection) multi-scale dilated ``(1, 2, 1)`` Conv3D:**
   - Pre-projection stage redirects momentum via ``Omega x u - gamma * u``
     before ``apply_gravity_and_build_ppe -> pressure_solve_ift -> apply_pressure``
     so rotated flow is Helmholtz-projected onto the exact divergence-free +
     wall-normal-zero manifold.
   - Post-projection stage refines projected velocities before extrapolation /
     G2P / RK3, also strictly energy-non-creating.
3. **Balanced multi-scene training bank (Train Family A-bal, 4 scenes):**
   - Spans BOTH dissipative collapse/drop scenes (``left_dam_break``,
     ``center_column_drop``) AND head-on / oblique collision-slosh scenes
     (``symmetric_pool_collision``, ``cross_basin_slosh``), all distinct from
     Held-Out Family B.
   - **Held-Out Family B is 100% identical to R3 and R3.5**
     (``shifted_dam_break``, ``two_sided_slosh``, ``elevated_drop``) and never
     inspected during training or checkpoint selection.

All verdicts are computed programmatically from the identical pre-registered
R3/R3.5 gate criteria across 3 independent training seeds (``0, 1, 2``).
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

from .r3_5_multiscale import (
    N_XBINS_PSD_LOSS,
    LossWeightsR35,
    _dilated_conv3d_layer_kernel,
    _extract_post_features_kernel,
    _extract_pre_features_kernel,
    compute_r35_frame_statistics,
    compute_r35_norm_scales,
    statistics_loss_and_grads_r35,
)
from .r3_corrector import (
    SceneSpec,
    _aggregate_multiseed_reports,
    _aggregate_split_metrics,
    _count_equivariant_dof,
    _hidden_parities,
    _mask_equivariant_bias_kernel,
    _symmetrize_conv_weights_kernel,
    build_r3_scene_suite,
    compare_rollout_statistics,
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
def _nonneg_tanh(z: wp.float32) -> wp.float32:
    """Strictly non-negative bounded activation with exact zero at z=0.

    Returns ``tanh(z)`` for ``z >= 0`` and ``0.0`` for ``z < 0``.
    At ``z == 0`` (zero-initialized epoch 0), forward output is exactly ``0.0``
    while the Warp backward pass evaluates the ``z >= 0`` branch with exact
    right-derivative ``sech^2(0) = 1.0``, enabling immediate gradient flow into
    the damping channel when training wants positive dissipation while clamping
    any energy-injecting push (``z < 0``) to strictly zero.
    """
    if z >= 0.0:
        return wp.tanh(z)
    return 0.0


@wp.kernel
def _compute_conservative_cell_delta_kernel(
    u_in: wp.array3d(dtype=wp.float32),
    v_in: wp.array3d(dtype=wp.float32),
    w_in: wp.array3d(dtype=wp.float32),
    u_valid: wp.array3d(dtype=wp.int32),
    v_valid: wp.array3d(dtype=wp.int32),
    w_valid: wp.array3d(dtype=wp.int32),
    raw_out: wp.array4d(dtype=wp.float32),
    max_omega: wp.float32,
    max_gamma: wp.float32,
    dt: wp.float32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    du_cell: wp.array4d(dtype=wp.float32),
):
    """Compute strictly energy-non-creating cell velocity increment via Cayley + passive damping.

    Uses masked cell-centered velocity ``u_c = P M u_face`` (exact adjoint of
    ``M P^T``) so that applying ``M P^T du_cell`` to MAC faces strictly obeys
    ``||u_face + M P^T du_cell||^2 <= ||u_face||^2``.
    """
    i, j, k = wp.tid()

    u_lo = u_in[i, j, k] if (i > 0 and u_valid[i, j, k] != 0) else 0.0
    u_hi = u_in[i + 1, j, k] if (i + 1 < nx and u_valid[i + 1, j, k] != 0) else 0.0
    v_lo = v_in[i, j, k] if (j > 0 and v_valid[i, j, k] != 0) else 0.0
    v_hi = v_in[i, j + 1, k] if (j + 1 < ny and v_valid[i, j + 1, k] != 0) else 0.0
    w_lo = w_in[i, j, k] if (k > 0 and w_valid[i, j, k] != 0) else 0.0
    w_hi = w_in[i, j, k + 1] if (k + 1 < nz and w_valid[i, j, k + 1] != 0) else 0.0

    ux = 0.5 * (u_lo + u_hi)
    uy = 0.5 * (v_lo + v_hi)
    uz = 0.5 * (w_lo + w_hi)

    ox = max_omega * wp.tanh(raw_out[0, i, j, k])
    oy = max_omega * wp.tanh(raw_out[1, i, j, k])
    oz = max_omega * wp.tanh(raw_out[2, i, j, k])
    gam = max_gamma * _nonneg_tanh(raw_out[3, i, j, k])

    # Exact skew-symmetric Cayley transform: r = 0.5 * dt * Omega
    rx = 0.5 * dt * ox
    ry = 0.5 * dt * oy
    rz = 0.5 * dt * oz
    r2 = rx * rx + ry * ry + rz * rz
    inv_denom = 2.0 / (1.0 + r2)

    # c1 = r x u
    c1x = ry * uz - rz * uy
    c1y = rz * ux - rx * uz
    c1z = rx * uy - ry * ux

    # c2 = r x (r x u)
    c2x = ry * c1z - rz * c1y
    c2y = rz * c1x - rx * c1z
    c2z = rx * c1y - ry * c1x

    # Exact orthogonal rotation: |u_rot|^2 == |u_c|^2 identically
    urx = ux + inv_denom * (c1x + c2x)
    ury = uy + inv_denom * (c1y + c2y)
    urz = uz + inv_denom * (c1z + c2z)

    # Passive implicit damping: beta in (0, 1] => |u_c'|^2 <= |u_c|^2 identically
    beta = 1.0 / (1.0 + dt * gam)
    du_cell[0, i, j, k] = beta * urx - ux
    du_cell[1, i, j, k] = beta * ury - uy
    du_cell[2, i, j, k] = beta * urz - uz


@wp.kernel
def _apply_conservative_face_delta_kernel(
    u_in: wp.array3d(dtype=wp.float32),
    du_cell: wp.array4d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.int32),
    axis: wp.int32,
    n_axis: wp.int32,
    u_out: wp.array3d(dtype=wp.float32),
):
    """Apply exact adjoint face projection ``u_out = u_in + M P^T du_cell``."""
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord > 0 and coord < n_axis and valid[i, j, k] != 0:
        if axis == 0:
            du = 0.5 * (du_cell[0, i - 1, j, k] + du_cell[0, i, j, k])
        elif axis == 1:
            du = 0.5 * (du_cell[1, i, j - 1, k] + du_cell[1, i, j, k])
        else:
            du = 0.5 * (du_cell[2, i, j, k - 1] + du_cell[2, i, j, k])
        u_out[i, j, k] = u_in[i, j, k] + du
    else:
        u_out[i, j, k] = u_in[i, j, k]


# ============================================================ Corrector module


class _ConservativeMultiScaleStage:
    """Single 3-layer multi-scale dilated (1, 2, 1) Z2xZ2-equivariant gyroscopic stage.

    Outputs 4 channels per cell:
      0: Omega_x (+, -)  [pseudovector x-component]
      1: Omega_y (-, +)  [pseudovector y-component]
      2: Omega_z (-, -)  [pseudovector z-component]
      3: gamma   (+, +)  [non-negative scalar damping rate]
    """

    C_OUT = 4

    def __init__(
        self,
        *,
        prefix: str,
        px_in: np.ndarray,
        py_in: np.ndarray,
        hidden_channels: int,
        dilation_mid: int,
        max_omega: float,
        max_gamma: float,
        seed: int,
        device: str,
    ):
        self.prefix = str(prefix)
        self.c_in = int(len(px_in))
        self.hidden_channels = int(hidden_channels)
        self.dilation_mid = int(dilation_mid)
        self.max_omega = float(max_omega)
        self.max_gamma = float(max_gamma)
        self.device = device

        self._px_in_np = np.asarray(px_in, dtype=np.int32)
        self._py_in_np = np.asarray(py_in, dtype=np.int32)
        self._px_h_np, self._py_h_np = _hidden_parities(self.hidden_channels)
        # Exact Z2 x Z2 pseudovector parities for Omega = (Ox, Oy, Oz) + scalar gamma:
        # Under x -> -x (det = -1): Omega -> (+Ox, -Oy, -Oz), gamma -> +gamma
        # Under y -> -y (det = -1): Omega -> (-Ox, +Oy, -Oz), gamma -> +gamma
        self._px_out_np = np.array([1, -1, -1, 1], dtype=np.int32)
        self._py_out_np = np.array([-1, 1, -1, 1], dtype=np.int32)

        self._px_in = wp.array(self._px_in_np, dtype=wp.int32, device=device)
        self._py_in = wp.array(self._py_in_np, dtype=wp.int32, device=device)
        self._px_h = wp.array(self._px_h_np, dtype=wp.int32, device=device)
        self._py_h = wp.array(self._py_h_np, dtype=wp.int32, device=device)
        self._px_out = wp.array(self._px_out_np, dtype=wp.int32, device=device)
        self._py_out = wp.array(self._py_out_np, dtype=wp.int32, device=device)

        rng = np.random.default_rng(int(seed))
        h = self.hidden_channels
        s1 = math.sqrt(2.0 / ((self.c_in + h) * 27.0))
        s2 = math.sqrt(2.0 / ((h + h) * 27.0))
        self.init_weights = {
            f"{prefix}_w1": (s1 * rng.standard_normal((h, self.c_in, 27))).astype(np.float32),
            f"{prefix}_b1": np.zeros((h,), dtype=np.float32),
            f"{prefix}_w2": (s2 * rng.standard_normal((h, h, 27))).astype(np.float32),
            f"{prefix}_b2": np.zeros((h,), dtype=np.float32),
            # Strict zero init on output layer so epoch 0 == exact coarse CFL-4 ST-FLIP!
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
        w3_d, b3_d = _count_equivariant_dof(
            self._px_h_np, self._py_h_np, self._px_out_np, self._py_out_np
        )
        return int(w1_d + b1_d + w2_d + b2_d + w3_d + b3_d)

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
        # Equivariance mask automatically zeroes b3[0..2] (Omega) while keeping
        # b3[3] (scalar damping threshold, zero-initialized).
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(self.C_OUT,),
            inputs=[params[f"{p}_b3"], self._px_out, self._py_out],
            outputs=[b3_s],
            device=dev,
            record_tape=rg,
        )

        h1 = wp.zeros((h, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        h2 = wp.zeros((h, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        out_c = wp.zeros((self.C_OUT, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)

        wp.launch(
            _dilated_conv3d_layer_kernel,
            dim=(h, nx, ny, nz),
            inputs=[feat, w1_s, b1_s, halo, self.c_in, nx, ny, nz, 1, 1, 0],
            outputs=[h1],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _dilated_conv3d_layer_kernel,
            dim=(h, nx, ny, nz),
            inputs=[h1, w2_s, b2_s, halo, h, nx, ny, nz, self.dilation_mid, 1, 1],
            outputs=[h2],
            device=dev,
            record_tape=rg,
        )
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


class ConservativeGyroCorrector3D:
    """2-stage strictly energy-non-creating gyroscopic + passive damping corrector.

    Both pre-projection and post-projection stages apply:
      - Instantaneous acceleration ``a_corr = Omega(x) x u - gamma(x) * u``
        with ``gamma(x) >= 0``, so ``u · a_corr = -gamma * |u|^2 <= 0``
        pointwise everywhere.
      - Exact discrete-time skew-symmetric Cayley rotation + implicit passive
        damping projected onto active interior MAC faces via the exact adjoint
        ``M P^T``, guaranteeing ``||u_new||_MAC^2 <= ||u_old||_MAC^2``.
      - Exact ``Z2 x Z2`` horizontal reflection equivariance (respecting the
        pseudovector sign flips of ``Omega``).
      - Strict zero-init output layers so epoch 0 == exact coarse CFL-4 ST-FLIP.
    """

    C_IN_PRE = 13
    C_IN_POST = 16

    def __init__(
        self,
        *,
        hidden_channels: int = 8,
        dilation_mid: int = 2,
        max_omega_pre: float = 10.0,
        max_gamma_pre: float = 4.0,
        max_omega_post: float = 8.0,
        max_gamma_post: float = 3.0,
        u_scale: float = 3.0,
        seed: int = 0,
        device: str = "auto",
    ):
        self.hidden_channels = int(hidden_channels)
        self.dilation_mid = int(dilation_mid)
        self.max_omega_pre = float(max_omega_pre)
        self.max_gamma_pre = float(max_gamma_pre)
        self.max_omega_post = float(max_omega_post)
        self.max_gamma_post = float(max_gamma_post)
        self.u_scale = float(u_scale)
        self.device = resolve_device(device)

        px_pre = np.array([-1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1], dtype=np.int32)
        py_pre = np.array([1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1], dtype=np.int32)
        px_post = np.array([-1, 1, 1, -1, 1, 1, 1, 1, 1, -1, -1, 1, 1, -1, 1, 1], dtype=np.int32)
        py_post = np.array([1, -1, 1, 1, -1, 1, 1, 1, -1, 1, -1, 1, 1, 1, -1, 1], dtype=np.int32)

        self.pre_stage = _ConservativeMultiScaleStage(
            prefix="pre",
            px_in=px_pre,
            py_in=py_pre,
            hidden_channels=self.hidden_channels,
            dilation_mid=self.dilation_mid,
            max_omega=self.max_omega_pre,
            max_gamma=self.max_gamma_pre,
            seed=int(seed) * 1009 + 17,
            device=self.device,
        )
        self.post_stage = _ConservativeMultiScaleStage(
            prefix="post",
            px_in=px_post,
            py_in=py_post,
            hidden_channels=self.hidden_channels,
            dilation_mid=self.dilation_mid,
            max_omega=self.max_omega_post,
            max_gamma=self.max_gamma_post,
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
            "c_out_per_stage": _ConservativeMultiScaleStage.C_OUT,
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

    def _apply_stage_update(
        self,
        u_in: wp.array,
        v_in: wp.array,
        w_in: wp.array,
        u_valid: wp.array,
        v_valid: wp.array,
        w_valid: wp.array,
        raw_out: wp.array,
        max_omega: float,
        max_gamma: float,
        cfg: WarpConfig,
        dt: float,
        *,
        requires_grad: bool,
    ) -> tuple[wp.array, wp.array, wp.array, wp.array, list[wp.array]]:
        dev = self.device
        nx, ny, nz = cfg.resolution
        rg = bool(requires_grad)

        du_cell = wp.zeros((3, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        wp.launch(
            _compute_conservative_cell_delta_kernel,
            dim=(nx, ny, nz),
            inputs=[
                u_in, v_in, w_in,
                u_valid, v_valid, w_valid,
                raw_out,
                float(max_omega), float(max_gamma), float(dt),
                nx, ny, nz,
            ],
            outputs=[du_cell],
            device=dev,
            record_tape=rg,
        )

        su = (nx + 1, ny, nz)
        sv = (nx, ny + 1, nz)
        sw = (nx, ny, nz + 1)
        u_out = wp.zeros(su, dtype=wp.float32, device=dev, requires_grad=rg)
        v_out = wp.zeros(sv, dtype=wp.float32, device=dev, requires_grad=rg)
        w_out = wp.zeros(sw, dtype=wp.float32, device=dev, requires_grad=rg)

        for axis, n_ax, sh, ui, val_g, uo in (
            (0, nx, su, u_in, u_valid, u_out),
            (1, ny, sv, v_in, v_valid, v_out),
            (2, nz, sw, w_in, w_valid, w_out),
        ):
            wp.launch(
                _apply_conservative_face_delta_kernel,
                dim=sh,
                inputs=[ui, du_cell, val_g, axis, n_ax],
                outputs=[uo],
                device=dev,
                record_tape=rg,
            )

        keep = [du_cell, u_out, v_out, w_out] if rg else []
        return u_out, v_out, w_out, du_cell, keep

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
        return_diagnostics: bool = False,
    ) -> tuple[Any, ...]:
        """Stage 1: Strictly energy-non-creating pre-projection gyroscopic + damping update."""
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

        raw_out, stage_keep = self.pre_stage.forward_cells(
            feat, halo, self.params, nx, ny, nz, requires_grad=rg
        )
        u_pre, v_pre, w_pre, du_cell, upd_keep = self._apply_stage_update(
            u, v, w, u_valid, v_valid, w_valid,
            raw_out, self.max_omega_pre, self.max_gamma_pre, cfg, dt,
            requires_grad=rg,
        )

        keep = ([feat, halo] + stage_keep + upd_keep) if rg else []
        if return_diagnostics:
            return u_pre, v_pre, w_pre, keep, raw_out, du_cell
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
        return_diagnostics: bool = False,
    ) -> tuple[Any, ...]:
        """Stage 2: Strictly energy-non-creating post-projection gyroscopic + damping update."""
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

        raw_out, stage_keep = self.post_stage.forward_cells(
            feat, halo, self.params, nx, ny, nz, requires_grad=rg
        )
        u_corr, v_corr, w_corr, du_cell, upd_keep = self._apply_stage_update(
            u_proj, v_proj, w_proj, u_valid, v_valid, w_valid,
            raw_out, self.max_omega_post, self.max_gamma_post, cfg, dt,
            requires_grad=rg,
        )

        keep = ([feat, halo] + stage_keep + upd_keep) if rg else []
        if return_diagnostics:
            return u_corr, v_corr, w_corr, keep, raw_out, du_cell
        return u_corr, v_corr, w_corr, keep

    def inspect_stage_fields_numpy(
        self,
        raw_out: wp.array,
        du_cell: wp.array,
        u_in: np.ndarray,
        v_in: np.ndarray,
        w_in: np.ndarray,
        u_valid: np.ndarray,
        v_valid: np.ndarray,
        w_valid: np.ndarray,
        *,
        stage: str,
        dt: float,
    ) -> dict[str, np.ndarray]:
        """Compute exact Omega, gamma, u_c, a_inst = Omega x u - gamma*u, and a_eff."""
        raw = raw_out.numpy().astype(np.float64)
        du = du_cell.numpy().astype(np.float64)
        max_o = self.max_omega_pre if stage == "pre" else self.max_omega_post
        max_g = self.max_gamma_pre if stage == "pre" else self.max_gamma_post

        omega = max_o * np.tanh(raw[:3])  # (3, nx, ny, nz)
        gamma = max_g * np.where(raw[3] >= 0.0, np.tanh(raw[3]), 0.0)  # (nx, ny, nz)

        nx, ny, nz = gamma.shape
        u_m = u_in.astype(np.float64) * (u_valid != 0)
        u_m[0, :, :] = 0.0
        u_m[-1, :, :] = 0.0
        v_m = v_in.astype(np.float64) * (v_valid != 0)
        v_m[:, 0, :] = 0.0
        v_m[:, -1, :] = 0.0
        w_m = w_in.astype(np.float64) * (w_valid != 0)
        w_m[:, :, 0] = 0.0
        w_m[:, :, -1] = 0.0

        uc = np.stack(
            [
                0.5 * (u_m[:-1, :, :] + u_m[1:, :, :]),
                0.5 * (v_m[:, :-1, :] + v_m[:, 1:, :]),
                0.5 * (w_m[:, :, :-1] + w_m[:, :, 1:]),
            ],
            axis=0,
        )
        # Instantaneous acceleration: a_inst = Omega x u_c - gamma * u_c
        cross = np.stack(
            [
                omega[1] * uc[2] - omega[2] * uc[1],
                omega[2] * uc[0] - omega[0] * uc[2],
                omega[0] * uc[1] - omega[1] * uc[0],
            ],
            axis=0,
        )
        a_inst = cross - gamma[None, :, :, :] * uc
        a_eff = du / max(float(dt), 1e-12)
        power_inst = np.sum(uc * a_inst, axis=0)
        power_eff = np.sum(uc * a_eff, axis=0)
        return {
            "omega": omega,
            "gamma": gamma,
            "u_c": uc,
            "a_inst": a_inst,
            "a_eff": a_eff,
            "power_inst": power_inst,
            "power_eff": power_eff,
        }


# ============================================== Conservative Corrected ST-FLIP


def step_substep_conservative(
    solver: WarpSTFLIPSolver,
    state: ParticleState,
    dt: float,
    dt_prev: float,
    corrector: ConservativeGyroCorrector3D | None,
    *,
    substep_index: int = 0,
    xi: wp.array | None = None,
    tape: wp.Tape | None = None,
    requires_grad: bool = False,
    track_mac_dke: list[float] | None = None,
) -> tuple[ParticleState, StepInfo, tuple[wp.array, wp.array, wp.array], list]:
    """Execute one ST-FLIP substep with strictly energy-non-creating 2-stage corrector."""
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

    # Stage 1: Strictly energy-non-creating pre-projection gyroscopic + damping update
    u_pre, v_pre, w_pre, pre_keep = corrector.apply_pre(
        p2g_res.u, p2g_res.v, p2g_res.w,
        p2g_res.c_phi,
        p2g_res.u_valid, p2g_res.v_valid, p2g_res.w_valid,
        cfg, dt,
        requires_grad=requires_grad,
    )
    keep.extend(pre_keep)

    if track_mac_dke is not None:
        ke_before = 0.5 * (
            float(np.sum(p2g_res.u.numpy().astype(np.float64) ** 2))
            + float(np.sum(p2g_res.v.numpy().astype(np.float64) ** 2))
            + float(np.sum(p2g_res.w.numpy().astype(np.float64) ** 2))
        )
        ke_after = 0.5 * (
            float(np.sum(u_pre.numpy().astype(np.float64) ** 2))
            + float(np.sum(v_pre.numpy().astype(np.float64) ** 2))
            + float(np.sum(w_pre.numpy().astype(np.float64) ** 2))
        )
        track_mac_dke.append((ke_after - ke_before) / max(ke_before, 1e-12))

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

    # Stage 2: Strictly energy-non-creating post-projection gyroscopic + damping update
    u_corr, v_corr, w_corr, post_keep = corrector.apply_post(
        u_proj, v_proj, w_proj,
        p2g_res.u_old, p2g_res.v_old, p2g_res.w_old,
        p2g_res.c_phi, p_sol,
        p2g_res.u_valid, p2g_res.v_valid, p2g_res.w_valid,
        cfg, dt,
        requires_grad=requires_grad,
    )
    keep.extend(post_keep)

    if track_mac_dke is not None:
        ke_before = 0.5 * (
            float(np.sum(u_proj.numpy().astype(np.float64) ** 2))
            + float(np.sum(v_proj.numpy().astype(np.float64) ** 2))
            + float(np.sum(w_proj.numpy().astype(np.float64) ** 2))
        )
        ke_after = 0.5 * (
            float(np.sum(u_corr.numpy().astype(np.float64) ** 2))
            + float(np.sum(v_corr.numpy().astype(np.float64) ** 2))
            + float(np.sum(w_corr.numpy().astype(np.float64) ** 2))
        )
        track_mac_dke.append((ke_after - ke_before) / max(ke_before, 1e-12))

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


# ============================================== Balanced Scene Bank (Family A-bal)


def build_r36_scene_suite() -> tuple[list[SceneSpec], list[SceneSpec]]:
    """Build Balanced Train Family A-bal (4 scenes) + exact R3/R3.5 Held-Out Family B.

    Train Family A-bal spans BOTH dissipative collapses/drops AND colliding /
    sloshing wave impacts while remaining strictly distinct from Held-Out Family B:
      - ``left_dam_break``: single-front dam collapse & wall climb (from R3).
      - ``center_column_drop``: central column drop into shallow pool (from R3).
      - ``symmetric_pool_collision``: symmetric narrow twin wall blocks collapsing
        into a central head-on collision over a wet shallow pool (distinct from
        Held-Out ``two_sided_slosh``'s dry-bed full-width asymmetric twin dams).
      - ``cross_basin_slosh``: diagonally opposed 3D corner blocks colliding
        obliquely across the basin into 3D wall slosh.

    Held-Out Family B is copied verbatim from ``build_r3_scene_suite()`` so R3,
    R3.5, and R3.6 held-out metrics are 100% apples-to-apples comparable. Every
    coordinate sits on exact 1/32 (x, z) and 1/16 (y) cell multiples.
    """
    r3_train, r3_heldout = build_r3_scene_suite()
    train_scenes = list(r3_train) + [
        SceneSpec(
            name="symmetric_pool_collision",
            split="train",
            description=(
                "Symmetric narrow twin blocks on opposite walls collapsing into a "
                "head-on central wave collision above a shallow wet pool"
            ),
            boxes=(
                (0.0, 1.0, 0.0, 1.0, 0.0, 0.125),
                (0.0, 0.1875, 0.125, 0.875, 0.125, 0.6875),
                (0.8125, 1.0, 0.125, 0.875, 0.125, 0.6875),
            ),
        ),
        SceneSpec(
            name="cross_basin_slosh",
            split="train",
            description=(
                "Diagonally opposed 3D corner blocks collapsing across the basin "
                "into an oblique central collision and 3D wall slosh"
            ),
            boxes=(
                (0.0, 0.3125, 0.0, 0.50, 0.0, 0.5625),
                (0.6875, 1.0, 0.50, 1.0, 0.0, 0.5625),
            ),
        ),
    ]
    return train_scenes, r3_heldout


# ============================================== Loss weights & Forward / Train


@dataclass
class LossWeightsR36(LossWeightsR35):
    """Balanced R3.6 statistics loss weights (reuses exact R3.5 FD-verified loss)."""

    w_ke: float = 14.0
    w_pe: float = 8.0
    w_total_e: float = 8.0
    w_ke_dir: float = 3.0
    w_hx: float = 8.0
    w_hx_psd: float = 6.0
    w_ke_zprof: float = 2.0
    w_vz2_zprof: float = 1.5
    w_ke_xspec: float = 1.5


def rollout_scene_r36(
    scene: SceneSpec,
    *,
    resolution: tuple[int, int, int],
    cfl_target: float,
    n_frames: int = 16,
    frame_dt: float = 0.04,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    corrector: ConservativeGyroCorrector3D | None = None,
    device: str = "auto",
    eval_nx: int | None = None,
    track_stage_energy: bool = False,
) -> dict[str, Any]:
    """Run a full forward rollout with optional strictly energy-non-creating corrector."""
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
    stage_mac_dke: list[float] | None = [] if track_stage_energy else None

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
            ws.state, info, grids, _ = step_substep_conservative(
                ws,
                ws.state,
                dt,
                ws.dt_prev,
                corrector,
                substep_index=ws.substep_index,
                requires_grad=False,
                track_mac_dke=stage_mac_dke,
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

    out: dict[str, Any] = {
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
    if stage_mac_dke is not None:
        out["max_stage_rel_mac_dke"] = float(max(stage_mac_dke)) if stage_mac_dke else 0.0
        out["min_stage_rel_mac_dke"] = float(min(stage_mac_dke)) if stage_mac_dke else 0.0
    return out


def unroll_window_and_grad_r36(
    scene: SceneSpec,
    ref_frame_stats: list[dict[str, Any]],
    corrector: ConservativeGyroCorrector3D,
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
    """No-gradient warm-up + CFL-4 differentiable unroll through conservative stages."""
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
            cur_ng, _, _, _ = step_substep_conservative(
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

    # Phase 2: differentiable CFL-4 unroll window on wp.Tape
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
                cur, _, grids, keep = step_substep_conservative(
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
    lw = loss_weights if loss_weights is not None else LossWeightsR36()
    for frame_idx, pos_res, vel_node in eval_nodes:
        f_loss, gp, gv, br = statistics_loss_and_grads_r35(
            pos_res.numpy(),
            vel_node.numpy(),
            ref_frame_stats[frame_idx],
            dx=dx,
            resolution=coarse_resolution,
            particles_per_cell=particles_per_cell,
            weights=lw,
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


def train_r36_corrector(
    train_scenes: list[SceneSpec],
    ref_rollouts: dict[str, dict[str, Any]],
    corrector: ConservativeGyroCorrector3D,
    *,
    coarse_resolution: tuple[int, int, int] = (32, 16, 32),
    cfl_target: float = 4.0,
    frame_dt: float = 0.04,
    windows: tuple[tuple[int, int], ...] = ((0, 10), (4, 12)),
    n_epochs: int = 24,
    lr: float = 2.5e-3,
    lr_min: float = 1.5e-4,
    weight_decay: float = 1e-3,
    grad_clip_norm: float = 5.0,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    loss_weights: LossWeightsR35 | None = None,
) -> dict[str, Any]:
    """Train conservative corrector with Adam strictly on Balanced Train Family A-bal."""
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
                res = unroll_window_and_grad_r36(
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


# ========================================================= Full R3.6 experiment


def _per_frame_delta(vals: list[float]) -> list[float]:
    if len(vals) < 2:
        return []
    return [float(vals[i] - vals[i - 1]) for i in range(1, len(vals))]


def _run_single_seed_r36(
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
    max_omega_pre: float,
    max_gamma_pre: float,
    max_omega_post: float,
    max_gamma_post: float,
    n_epochs: int,
    lr: float,
    lr_min: float,
    weight_decay: float,
    grad_clip_norm: float,
    particles_per_cell: int,
    pcg_tol: float,
    loss_weights: LossWeightsR35,
    seed: int,
) -> tuple[dict[str, Any], ConservativeGyroCorrector3D, float]:
    """Run one complete training + steady-state evaluation seed for Phase R3.6."""
    all_scenes = train_scenes + heldout_scenes
    eval_nx = int(coarse_resolution[0])
    dx_coarse = 1.0 / float(coarse_resolution[0])

    corrector = ConservativeGyroCorrector3D(
        hidden_channels=hidden_channels,
        dilation_mid=dilation_mid,
        max_omega_pre=max_omega_pre,
        max_gamma_pre=max_gamma_pre,
        max_omega_post=max_omega_post,
        max_gamma_post=max_gamma_post,
        seed=seed,
        device=dev,
    )

    zero_check = rollout_scene_r36(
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

    training_report = train_r36_corrector(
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
        ref_r = rollout_scene_r36(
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
        unc_r = rollout_scene_r36(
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
        corr_r = rollout_scene_r36(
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
            track_stage_energy=False,
        )
        # Separate untimed check verifying exact MAC grid energy non-creation
        # across every substep on this scene (keeps steady-state timing clean!)
        dke_check = rollout_scene_r36(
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
            track_stage_energy=True,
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

        te_ref = [float(f["total_e"]) for f in ref_r["frame_stats"]]
        te_unc = [float(f["total_e"]) for f in unc_r["frame_stats"]]
        te_cor = [float(f["total_e"]) for f in corr_r["frame_stats"]]
        dte_ref = _per_frame_delta(te_ref)
        dte_unc = _per_frame_delta(te_unc)
        dte_cor = _per_frame_delta(te_cor)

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
            "energy_diagnostics": {
                "max_stage_rel_mac_dke": float(dke_check["max_stage_rel_mac_dke"]),
                "min_stage_rel_mac_dke": float(dke_check["min_stage_rel_mac_dke"]),
                "max_frame_delta_total_e_ref": float(max(dte_ref)) if dte_ref else 0.0,
                "max_frame_delta_total_e_uncorrected": float(max(dte_unc)) if dte_unc else 0.0,
                "max_frame_delta_total_e_corrected": float(max(dte_cor)) if dte_cor else 0.0,
                "net_total_e_change_ref": float(te_ref[-1] - te_ref[0]),
                "net_total_e_change_uncorrected": float(te_unc[-1] - te_unc[0]),
                "net_total_e_change_corrected": float(te_cor[-1] - te_cor[0]),
            },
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
                "total_e_ref": te_ref,
                "total_e_uncorrected": te_unc,
                "total_e_corrected": te_cor,
                "delta_total_e_ref": dte_ref,
                "delta_total_e_uncorrected": dte_unc,
                "delta_total_e_corrected": dte_cor,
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


def run_all_r36_experiment(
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
    max_omega_pre: float = 10.0,
    max_gamma_pre: float = 4.0,
    max_omega_post: float = 8.0,
    max_gamma_post: float = 3.0,
    n_epochs: int = 24,
    lr: float = 2.5e-3,
    lr_min: float = 1.5e-4,
    weight_decay: float = 1e-3,
    grad_clip_norm: float = 5.0,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    loss_weights: LossWeightsR35 | None = None,
    train_seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Run the full 3-seed Phase R3.6 strictly energy-non-creating corrector experiment."""
    dev = resolve_device(device)
    wp_dev = wp.get_device(dev)
    device_info = {
        "warp_version": str(wp.__version__),
        "warp_device": dev,
        "warp_device_name": str(getattr(wp_dev, "name", dev)),
        "warp_cuda_available": bool(wp.is_cuda_available()),
    }
    lw = loss_weights if loss_weights is not None else LossWeightsR36()

    train_scenes, heldout_scenes = build_r36_scene_suite()
    all_scenes = train_scenes + heldout_scenes
    eval_nx = int(coarse_resolution[0])

    # Warm up Warp JIT kernels once so wall-clock timings are steady-state.
    warmup_corr = ConservativeGyroCorrector3D(
        hidden_channels=hidden_channels,
        dilation_mid=dilation_mid,
        max_omega_pre=max_omega_pre,
        max_gamma_pre=max_gamma_pre,
        max_omega_post=max_omega_post,
        max_gamma_post=max_gamma_post,
        seed=0,
        device=dev,
    )
    _ = rollout_scene_r36(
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
    _ = rollout_scene_r36(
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
        ref_rollouts[sc.name] = rollout_scene_r36(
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
        uncorr_rollouts[sc.name] = rollout_scene_r36(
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

    # 2. Train & evaluate across all 3 independent seeds (no seed cherry-picking)
    seed_reports: list[dict[str, Any]] = []
    last_corrector = warmup_corr
    max_zero_init_diff = 0.0
    for sd in train_seeds:
        print(f"[R3.6] Starting seed {sd}...", flush=True)
        sr, corr, z_diff = _run_single_seed_r36(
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
            max_omega_pre=max_omega_pre,
            max_gamma_pre=max_gamma_pre,
            max_omega_post=max_omega_post,
            max_gamma_post=max_gamma_post,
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
        slosh = sr["per_scene"]["two_sided_slosh"]
        print(
            f"[R3.6] Seed {sd} done ({sr['training']['total_train_wall_s']:.1f}s): "
            f"train comp -{tr['relative_reduction_pct']['composite_error_pct']:.1f}%, "
            f"heldout comp -{ho['relative_reduction_pct']['composite_error_pct']:.1f}%, "
            f"heldout KE -{ho['relative_reduction_pct']['ke_rel_l2_pct']:.1f}% "
            f"({ho['corrected_mean']['ke_rel_l2_pct']:.2f}%), "
            f"heldout PSD -{ho['relative_reduction_pct']['hx_psd_rel_l2_pct']:.1f}%, "
            f"slosh comp {slosh['corrected_metrics']['composite_error_pct']:.2f}% "
            f"(KE {slosh['corrected_metrics']['ke_rel_l2_pct']:.2f}%, "
            f"max_mac_dke {slosh['energy_diagnostics']['max_stage_rel_mac_dke']:.2e}), "
            f"speedup {sr['split_summaries']['overall']['speedup_corrected_mean']:.2f}x",
            flush=True,
        )

    train_names = [s.name for s in train_scenes]
    heldout_names = [s.name for s in heldout_scenes]
    per_scene_agg, train_summary, heldout_summary, overall_summary = (
        _aggregate_multiseed_reports(seed_reports, train_names, heldout_names)
    )

    # Aggregate energy diagnostics across seeds per scene
    for name in train_names + heldout_names:
        ed_list = [sr["per_scene"][name]["energy_diagnostics"] for sr in seed_reports]
        per_scene_agg[name]["energy_diagnostics"] = {
            "max_stage_rel_mac_dke_across_seeds": float(
                max(e["max_stage_rel_mac_dke"] for e in ed_list)
            ),
            "min_stage_rel_mac_dke_across_seeds": float(
                min(e["min_stage_rel_mac_dke"] for e in ed_list)
            ),
            "max_frame_delta_total_e_ref": float(ed_list[0]["max_frame_delta_total_e_ref"]),
            "max_frame_delta_total_e_uncorrected": float(
                ed_list[0]["max_frame_delta_total_e_uncorrected"]
            ),
            "max_frame_delta_total_e_corrected_mean": float(
                np.mean([e["max_frame_delta_total_e_corrected"] for e in ed_list])
            ),
            "max_frame_delta_total_e_corrected_max": float(
                max(e["max_frame_delta_total_e_corrected"] for e in ed_list)
            ),
        }

    # --- Pre-registered programmatic R3/R3.5/R3.6 Gate / Partial / Kill evaluation ---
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

    max_mac_dke_all = float(
        max(
            per_scene_agg[n]["energy_diagnostics"]["max_stage_rel_mac_dke_across_seeds"]
            for n in train_names + heldout_names
        )
    )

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
        "heldout_energy_band_2pct_passed": heldout_energy_band_2pct,
        "heldout_partial_positive": heldout_partial,
        "heldout_composite_reduction_pct": heldout_comp_red,
        "heldout_ke_corrected_pct": heldout_ke_corr,
        "heldout_ke_reduction_pct": heldout_ke_red,
        "heldout_total_e_corrected_pct": heldout_tot_e_corr,
        "heldout_hx_psd_reduction_pct": heldout_psd_red,
        "heldout_scenes_improved": heldout_summary["scenes_improved_composite"],
        "heldout_scenes_total": heldout_summary["n_scenes"],
        "max_stage_rel_mac_dke_all_scenes": max_mac_dke_all,
    }

    report = {
        "phase": "R3.6",
        "rescoping": (
            "Strictly energy-non-creating 2-stage (pre+post projection) skew-symmetric "
            "gyroscopic (Omega x u) + passive damping (-gamma * u, gamma >= 0) "
            "multi-scale dilated (1,2,1) Z2xZ2-equivariant corrector on Balanced "
            "4-scene Train Family A-bal vs exact R3/R3.5 Held-Out Family B"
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
                "2-stage strictly energy-non-creating Cayley gyroscopic (Omega x u) + "
                "passive damping (-gamma * u, gamma >= 0) multi-scale dilated (1,2,1) "
                "Z2xZ2-equivariant 3D ConvNet with exact adjoint M P^T MAC projection"
            ),
            "max_omega_pre": float(max_omega_pre),
            "max_gamma_pre": float(max_gamma_pre),
            "max_omega_post": float(max_omega_post),
            "max_gamma_post": float(max_gamma_post),
            "u_scale": float(last_corrector.u_scale),
            **last_corrector.parameter_summary(),
        },
        "gate_evaluation": gate_evaluation,
        "split_summaries": {
            "train_family_a_bal": train_summary,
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
    res = run_all_r36_experiment(
        device="auto",
        output_path=Path("validation/r3_6_conservative_corrector.json"),
    )
    print("R3.6 Verdict:", res["verdict"])
    print("Model:", json.dumps(res["model"], indent=2))
    print("Gate evaluation:", json.dumps(res["gate_evaluation"], indent=2))
    print(
        "Held-out summary:",
        json.dumps(res["split_summaries"]["heldout_family_b"], indent=2),
    )
