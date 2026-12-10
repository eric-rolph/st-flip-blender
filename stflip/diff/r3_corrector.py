"""Phase R3: Hybrid Coarse ST-FLIP + Post-Projection 3D Neural Corrector.

Re-scoped around the R2-proven **CFL 4** differentiation sweet spot (unroll
windows ``T = 0.40-0.48 s`` where gradient cosine SNR is ``0.95-0.997`` and
wall-clock per optimization step is ``~4.4x`` faster than CFL 1).

Architecture & training protocol:

- **Coarse solver:** ``32 x 16 x 32`` differentiable Warp ST-FLIP at CFL 4.
- **Fine reference:** ``64 x 32 x 64`` (2x linear / 8x particle-count finer)
  ST-FLIP at CFL 1 producing ground-truth resolution-independent **statistics
  targets** (specific kinetic & potential energy curves, x-binned free-surface
  height profiles & PSD, vertical velocity energy, vertical elevation KE
  profile, and 1D horizontal KE wavenumber spectrum).
- **Additive post-projection 3D neural corrector:** Compact 3-layer local
  ``3x3x3`` convolutional network implemented natively in NVIDIA Warp with
  exact ``Z2 x Z2`` horizontal reflection equivariance (respecting Navier-Stokes
  symmetry under vertical gravity ``(0, 0, -g)``), zero-initialized final layer
  (epoch 0 = exact uncorrected coarse ST-FLIP), applied post-projection on
  active interior fluid velocity faces before extrapolation / G2P / RK3.
- **Solver-in-the-loop training:** Combines **no-gradient warm-up steps**
  (running the current corrector detached for distribution-shift exposure) with
  **unrolled CFL-4 gradient windows** (``T = 0.40-0.48 s``) backpropagated
  through ``wp.Tape`` from multi-frame statistics losses into corrector weights.
- **Strict cross-scene generalization split (R3 Kill Criterion):**
  - Train Family A: ``left_dam_break``, ``center_column_drop``.
  - Held-Out Family B (strictly out-of-sample): ``shifted_dam_break``,
    ``two_sided_slosh``, ``elevated_drop``.

All verdicts are computed programmatically from pre-registered criteria --
never adjusted post-hoc.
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

from ..metrics import particle_height_map
from ..solver import FrameStats, Params, STFLIPSolver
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


@wp.kernel
def _symmetrize_conv_weights_kernel(
    w_raw: wp.array3d(dtype=wp.float32),
    px_in: wp.array(dtype=wp.int32),
    py_in: wp.array(dtype=wp.int32),
    px_out: wp.array(dtype=wp.int32),
    py_out: wp.array(dtype=wp.int32),
    w_sym: wp.array3d(dtype=wp.float32),
):
    """Project raw 3x3x3 conv weights onto exact Z2 x Z2 equivariant subspace."""
    co, ci, kidx = wp.tid()
    ox = kidx // 9
    rem = kidx - ox * 9
    oy = rem // 3
    oz = rem - oy * 3

    px = wp.float32(px_in[ci] * px_out[co])
    py = wp.float32(py_in[ci] * py_out[co])

    idx_00 = kidx
    idx_10 = (2 - ox) * 9 + oy * 3 + oz
    idx_01 = ox * 9 + (2 - oy) * 3 + oz
    idx_11 = (2 - ox) * 9 + (2 - oy) * 3 + oz

    w_sym[co, ci, kidx] = 0.25 * (
        w_raw[co, ci, idx_00]
        + px * w_raw[co, ci, idx_10]
        + py * w_raw[co, ci, idx_01]
        + (px * py) * w_raw[co, ci, idx_11]
    )


@wp.kernel
def _mask_equivariant_bias_kernel(
    b_raw: wp.array(dtype=wp.float32),
    px_out: wp.array(dtype=wp.int32),
    py_out: wp.array(dtype=wp.int32),
    b_sym: wp.array(dtype=wp.float32),
):
    """Zero biases for channels with odd x or y reflection parity."""
    co = wp.tid()
    if px_out[co] > 0 and py_out[co] > 0:
        b_sym[co] = b_raw[co]
    else:
        b_sym[co] = 0.0


@wp.kernel
def _extract_cell_features_kernel(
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
    """Gather 8 local normalized physical features per cell + 1-cell fluid halo."""
    i, j, k = wp.tid()
    uc = 0.5 * (u_proj[i, j, k] + u_proj[i + 1, j, k])
    vc = 0.5 * (v_proj[i, j, k] + v_proj[i, j + 1, k])
    wc = 0.5 * (w_proj[i, j, k] + w_proj[i, j, k + 1])

    uo = 0.5 * (u_old[i, j, k] + u_old[i + 1, j, k])
    vo = 0.5 * (v_old[i, j, k] + v_old[i, j + 1, k])
    wo = 0.5 * (w_old[i, j, k] + w_old[i, j, k + 1])

    phi = c_phi[i, j, k]
    p_norm = p_sol[i, j, k] * p_scale

    feat_out[0, i, j, k] = uc * inv_u_scale
    feat_out[1, i, j, k] = vc * inv_u_scale
    feat_out[2, i, j, k] = wc * inv_u_scale
    feat_out[3, i, j, k] = (uc - uo) * inv_u_scale
    feat_out[4, i, j, k] = (vc - vo) * inv_u_scale
    feat_out[5, i, j, k] = (wc - wo) * inv_u_scale
    feat_out[6, i, j, k] = phi
    feat_out[7, i, j, k] = p_norm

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
def _conv3d_layer_kernel(
    x: wp.array4d(dtype=wp.float32),
    w: wp.array3d(dtype=wp.float32),
    b: wp.array(dtype=wp.float32),
    halo: wp.array3d(dtype=wp.int32),
    c_in: wp.int32,
    nx: wp.int32,
    ny: wp.int32,
    nz: wp.int32,
    apply_tanh: wp.int32,
    add_skip: wp.int32,
    out: wp.array4d(dtype=wp.float32),
):
    """3D 3x3x3 convolution over active fluid-halo cells."""
    co, i, j, k = wp.tid()
    if halo[i, j, k] == 0:
        out[co, i, j, k] = 0.0
        return
    acc = b[co]
    for ci in range(c_in):
        for ox in range(3):
            ii = i + ox - 1
            if ii >= 0 and ii < nx:
                for oy in range(3):
                    jj = j + oy - 1
                    if jj >= 0 and jj < ny:
                        base_k = ox * 9 + oy * 3
                        for oz in range(3):
                            kk = k + oz - 1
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
def _apply_face_correction_kernel(
    u_proj: wp.array3d(dtype=wp.float32),
    corr_cell: wp.array4d(dtype=wp.float32),
    valid: wp.array3d(dtype=wp.int32),
    scale: wp.float32,
    axis: wp.int32,
    n_axis: wp.int32,
    u_corr: wp.array3d(dtype=wp.float32),
):
    """Add bounded post-projection velocity correction on active interior faces."""
    i, j, k = wp.tid()
    coord = i if axis == 0 else (j if axis == 1 else k)
    if coord > 0 and coord < n_axis and valid[i, j, k] != 0:
        if axis == 0:
            raw = 0.5 * (corr_cell[0, i - 1, j, k] + corr_cell[0, i, j, k])
        elif axis == 1:
            raw = 0.5 * (corr_cell[1, i, j - 1, k] + corr_cell[1, i, j, k])
        else:
            raw = 0.5 * (corr_cell[2, i, j, k - 1] + corr_cell[2, i, j, k])
        u_corr[i, j, k] = u_proj[i, j, k] + scale * wp.tanh(raw)
    else:
        u_corr[i, j, k] = u_proj[i, j, k]


# ============================================================ Corrector module


def _hidden_parities(hidden_channels: int) -> tuple[np.ndarray, np.ndarray]:
    """Split hidden channels evenly across the 4 Z2 x Z2 reflection irreps."""
    if hidden_channels < 4 or hidden_channels % 4 != 0:
        raise ValueError("hidden_channels must be a positive multiple of 4")
    q = hidden_channels // 4
    px = np.array([1] * q + [-1] * q + [1] * q + [-1] * q, dtype=np.int32)
    py = np.array([1] * q + [1] * q + [-1] * q + [-1] * q, dtype=np.int32)
    return px, py


def _count_equivariant_dof(
    px_in: np.ndarray,
    py_in: np.ndarray,
    px_out: np.ndarray,
    py_out: np.ndarray,
) -> tuple[int, int]:
    """Exact independent weight & bias DOF after Z2 x Z2 projection."""
    w_dof = 0
    for co in range(len(px_out)):
        for ci in range(len(px_in)):
            nx_dof = 2 if (px_in[ci] * px_out[co]) > 0 else 1
            ny_dof = 2 if (py_in[ci] * py_out[co]) > 0 else 1
            w_dof += nx_dof * ny_dof * 3
    b_dof = int(np.sum((px_out > 0) & (py_out > 0)))
    return w_dof, b_dof


class PostProjectionCorrector3D:
    """Compact Z2 x Z2-equivariant 3D ConvNet post-projection corrector in Warp.

    Architecture:
      - Input (8 local physical channels): ``(uc, vc, wc, du, dv, dw, c_phi, p_norm)``
      - Layer 1: ``3x3x3`` equivariant conv ``8 -> H`` + ``tanh``
      - Layer 2: ``3x3x3`` equivariant conv ``H -> H`` + ``tanh`` + residual skip
      - Layer 3: ``3x3x3`` equivariant conv ``H -> 3`` (**zero-initialized**)
      - Face projection: averaged onto active interior MAC faces and scaled by
        ``dt * max_accel * tanh(raw)``.

    Zero-initializing Layer 3 guarantees epoch 0 is bit-for-bit identical to the
    uncorrected coarse ST-FLIP solver while maintaining non-zero gradient flow
    at step 1 (since ``tanh'(0) = 1`` and Layer 1/2 activations are non-zero).
    """

    C_IN = 8
    C_OUT = 3

    def __init__(
        self,
        *,
        hidden_channels: int = 12,
        max_accel: float = 25.0,
        u_scale: float = 3.0,
        seed: int = 0,
        device: str = "auto",
    ):
        self.hidden_channels = int(hidden_channels)
        self.max_accel = float(max_accel)
        self.u_scale = float(u_scale)
        self.device = resolve_device(device)

        # Input parities: uc(-,+), vc(+,-), wc(+,+), du(-,+), dv(+,-), dw(+,+), phi(+,+), p(+,+)
        self._px_in_np = np.array([-1, 1, 1, -1, 1, 1, 1, 1], dtype=np.int32)
        self._py_in_np = np.array([1, -1, 1, 1, -1, 1, 1, 1], dtype=np.int32)
        self._px_h_np, self._py_h_np = _hidden_parities(self.hidden_channels)
        # Output parities: ax(-,+), ay(+,-), az(+,+)
        self._px_out_np = np.array([-1, 1, 1], dtype=np.int32)
        self._py_out_np = np.array([1, -1, 1], dtype=np.int32)
        # Output bias is strictly zero (no unphysical constant global acceleration).
        self._zero_out_bias_np = np.zeros((self.C_OUT,), dtype=np.int32)

        self._px_in = wp.array(self._px_in_np, dtype=wp.int32, device=self.device)
        self._py_in = wp.array(self._py_in_np, dtype=wp.int32, device=self.device)
        self._px_h = wp.array(self._px_h_np, dtype=wp.int32, device=self.device)
        self._py_h = wp.array(self._py_h_np, dtype=wp.int32, device=self.device)
        self._px_out = wp.array(self._px_out_np, dtype=wp.int32, device=self.device)
        self._py_out = wp.array(self._py_out_np, dtype=wp.int32, device=self.device)
        self._zero_out_bias = wp.array(self._zero_out_bias_np, dtype=wp.int32, device=self.device)

        rng = np.random.default_rng(int(seed))
        h = self.hidden_channels
        # Xavier-scaled init for layers 1 and 2; strict zero init for layer 3.
        s1 = math.sqrt(2.0 / ((self.C_IN + h) * 27.0))
        s2 = math.sqrt(2.0 / ((h + h) * 27.0))
        w1_np = (s1 * rng.standard_normal((h, self.C_IN, 27))).astype(np.float32)
        b1_np = np.zeros((h,), dtype=np.float32)
        w2_np = (s2 * rng.standard_normal((h, h, 27))).astype(np.float32)
        b2_np = np.zeros((h,), dtype=np.float32)
        w3_np = np.zeros((self.C_OUT, h, 27), dtype=np.float32)
        b3_np = np.zeros((self.C_OUT,), dtype=np.float32)

        self.params: dict[str, wp.array] = {}
        self.load_numpy_dict(
            {
                "w1": w1_np,
                "b1": b1_np,
                "w2": w2_np,
                "b2": b2_np,
                "w3": w3_np,
                "b3": b3_np,
            }
        )

    @property
    def param_names(self) -> tuple[str, ...]:
        return ("w1", "b1", "w2", "b2", "w3", "b3")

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
        """Return exact parameter counts and serialized sizes in bytes/KB."""
        np_dict = self.to_numpy_dict()
        raw_count = int(sum(v.size for v in np_dict.values()))
        raw_bytes = int(raw_count * 4)

        w1_d, b1_d = _count_equivariant_dof(
            self._px_in_np, self._py_in_np, self._px_h_np, self._py_h_np
        )
        w2_d, b2_d = _count_equivariant_dof(
            self._px_h_np, self._py_h_np, self._px_h_np, self._py_h_np
        )
        w3_d, _ = _count_equivariant_dof(
            self._px_h_np, self._py_h_np, self._px_out_np, self._py_out_np
        )
        equiv_dof = int(w1_d + b1_d + w2_d + b2_d + w3_d)

        buf = io.BytesIO()
        np.savez_compressed(buf, **np_dict)
        npz_compressed_bytes = len(buf.getvalue())
        buf_raw = io.BytesIO()
        np.savez(buf_raw, **np_dict)
        npz_uncompressed_bytes = len(buf_raw.getvalue())

        return {
            "hidden_channels": self.hidden_channels,
            "raw_tensor_params": raw_count,
            "independent_equivariant_dof": equiv_dof,
            "raw_float32_bytes": raw_bytes,
            "raw_float32_kb": raw_bytes / 1024.0,
            "equiv_float32_kb": (equiv_dof * 4) / 1024.0,
            "serialized_npz_bytes": npz_uncompressed_bytes,
            "serialized_npz_kb": npz_uncompressed_bytes / 1024.0,
            "serialized_npz_compressed_bytes": npz_compressed_bytes,
            "serialized_npz_compressed_kb": npz_compressed_bytes / 1024.0,
        }

    def apply(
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
        """Apply additive post-projection velocity correction on active faces."""
        dev = self.device
        nx, ny, nz = cfg.resolution
        h = self.hidden_channels
        rg = bool(requires_grad)

        # 1. Symmetrize weights & biases for exact Z2 x Z2 horizontal equivariance.
        w1_s = wp.zeros((h, self.C_IN, 27), dtype=wp.float32, device=dev, requires_grad=rg)
        b1_s = wp.zeros((h,), dtype=wp.float32, device=dev, requires_grad=rg)
        w2_s = wp.zeros((h, h, 27), dtype=wp.float32, device=dev, requires_grad=rg)
        b2_s = wp.zeros((h,), dtype=wp.float32, device=dev, requires_grad=rg)
        w3_s = wp.zeros((self.C_OUT, h, 27), dtype=wp.float32, device=dev, requires_grad=rg)
        b3_s = wp.zeros((self.C_OUT,), dtype=wp.float32, device=dev, requires_grad=rg)

        wp.launch(
            _symmetrize_conv_weights_kernel,
            dim=(h, self.C_IN, 27),
            inputs=[self.params["w1"], self._px_in, self._py_in, self._px_h, self._py_h],
            outputs=[w1_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(h,),
            inputs=[self.params["b1"], self._px_h, self._py_h],
            outputs=[b1_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _symmetrize_conv_weights_kernel,
            dim=(h, h, 27),
            inputs=[self.params["w2"], self._px_h, self._py_h, self._px_h, self._py_h],
            outputs=[w2_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(h,),
            inputs=[self.params["b2"], self._px_h, self._py_h],
            outputs=[b2_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _symmetrize_conv_weights_kernel,
            dim=(self.C_OUT, h, 27),
            inputs=[self.params["w3"], self._px_h, self._py_h, self._px_out, self._py_out],
            outputs=[w3_s],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _mask_equivariant_bias_kernel,
            dim=(self.C_OUT,),
            inputs=[self.params["b3"], self._zero_out_bias, self._zero_out_bias],
            outputs=[b3_s],
            device=dev,
            record_tape=rg,
        )

        # 2. Extract cell-centered features & 1-cell active-fluid halo.
        feat = wp.zeros((self.C_IN, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        halo = wp.zeros((nx, ny, nz), dtype=wp.int32, device=dev, requires_grad=False)
        inv_u_scale = float(1.0 / max(self.u_scale, 1e-6))
        p_scale = float(dt / max(cfg.rho * cfg.dx * self.u_scale, 1e-12))
        wp.launch(
            _extract_cell_features_kernel,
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

        # 3. 3-layer 3x3x3 equivariant ConvNet.
        h1 = wp.zeros((h, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        h2 = wp.zeros((h, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)
        out_c = wp.zeros((self.C_OUT, nx, ny, nz), dtype=wp.float32, device=dev, requires_grad=rg)

        wp.launch(
            _conv3d_layer_kernel,
            dim=(h, nx, ny, nz),
            inputs=[feat, w1_s, b1_s, halo, self.C_IN, nx, ny, nz, 1, 0],
            outputs=[h1],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _conv3d_layer_kernel,
            dim=(h, nx, ny, nz),
            inputs=[h1, w2_s, b2_s, halo, h, nx, ny, nz, 1, 1],
            outputs=[h2],
            device=dev,
            record_tape=rg,
        )
        wp.launch(
            _conv3d_layer_kernel,
            dim=(self.C_OUT, nx, ny, nz),
            inputs=[h2, w3_s, b3_s, halo, h, nx, ny, nz, 0, 0],
            outputs=[out_c],
            device=dev,
            record_tape=rg,
        )

        # 4. Additive bounded correction on active interior MAC faces.
        su = (nx + 1, ny, nz)
        sv = (nx, ny + 1, nz)
        sw = (nx, ny, nz + 1)
        u_corr = wp.zeros(su, dtype=wp.float32, device=dev, requires_grad=rg)
        v_corr = wp.zeros(sv, dtype=wp.float32, device=dev, requires_grad=rg)
        w_corr = wp.zeros(sw, dtype=wp.float32, device=dev, requires_grad=rg)
        scale = float(dt * self.max_accel)

        for axis, n_ax, sh, up, val_g, uc in (
            (0, nx, su, u_proj, u_valid, u_corr),
            (1, ny, sv, v_proj, v_valid, v_corr),
            (2, nz, sw, w_proj, w_valid, w_corr),
        ):
            wp.launch(
                _apply_face_correction_kernel,
                dim=sh,
                inputs=[up, out_c, val_g, scale, axis, n_ax],
                outputs=[uc],
                device=dev,
                record_tape=rg,
            )

        keep = (
            [w1_s, b1_s, w2_s, b2_s, w3_s, b3_s, feat, halo, h1, h2, out_c, u_corr, v_corr, w_corr]
            if rg
            else []
        )
        return u_corr, v_corr, w_corr, keep


# ===================================================== Corrected ST-FLIP step


def step_substep_corrected(
    solver: WarpSTFLIPSolver,
    state: ParticleState,
    dt: float,
    dt_prev: float,
    corrector: PostProjectionCorrector3D | None,
    *,
    substep_index: int = 0,
    xi: wp.array | None = None,
    tape: wp.Tape | None = None,
    requires_grad: bool = False,
) -> tuple[ParticleState, StepInfo, tuple[wp.array, wp.array, wp.array], list]:
    """Execute one ST-FLIP substep with optional post-projection NN corrector."""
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

    # Post-projection additive neural corrector on active interior fluid faces.
    u_corr, v_corr, w_corr, corr_keep = corrector.apply(
        u_proj, v_proj, w_proj,
        p2g_res.u_old, p2g_res.v_old, p2g_res.w_old,
        p2g_res.c_phi, p_sol,
        p2g_res.u_valid, p2g_res.v_valid, p2g_res.w_valid,
        cfg, dt,
        requires_grad=requires_grad,
    )
    keep.extend(corr_keep)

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


# ========================================================= Scene definitions


@dataclass
class SceneSpec:
    """Resolution-independent 3D free-surface scene specification."""

    name: str
    split: str  # "train" or "heldout"
    description: str
    boxes: tuple[tuple[float, float, float, float, float, float], ...]
    # Each box is (x0, x1, y0, y1, z0, z1) in fractional [0, 1] of domain size.

    def seed_particles(
        self,
        resolution: tuple[int, int, int],
        *,
        particles_per_cell: int = 8,
        seed: int = 0,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, float]:
        nx, ny, nz = (int(resolution[0]), int(resolution[1]), int(resolution[2]))
        dx = 1.0 / float(nx)
        params = Params(
            resolution=(nx, ny, nz),
            dx=dx,
            particles_per_cell=int(particles_per_cell),
            seed=int(seed),
        )
        seeder = STFLIPSolver(params, "cpu")
        mask = np.zeros((nx, ny, nz), dtype=bool)
        for x0, x1, y0, y1, z0, z1 in self.boxes:
            ix0, ix1 = int(round(x0 * nx)), int(round(x1 * nx))
            iy0, iy1 = int(round(y0 * ny)), int(round(y1 * ny))
            iz0, iz1 = int(round(z0 * nz)), int(round(z1 * nz))
            mask[ix0:ix1, iy0:iy1, iz0:iz1] = True
        seeder.add_liquid_mask(mask)
        pos = np.ascontiguousarray(seeder.be.to_numpy(seeder.pos), dtype=np.float32)
        vel = np.ascontiguousarray(seeder.be.to_numpy(seeder.vel), dtype=np.float32)
        pid = np.ascontiguousarray(seeder.be.to_numpy(seeder.particle_id), dtype=np.int64)
        return pos, vel, pid, dx


def build_r3_scene_suite() -> tuple[list[SceneSpec], list[SceneSpec]]:
    """Build strict Train Family A and Held-Out Family B scene suites.

    Every box coordinate is chosen on exact 1/32 multiples so coarse
    ``32 x 16 x 32`` and fine ``64 x 32 x 64`` grids represent the exact same
    initial physical liquid volume.
    """
    train_scenes = [
        SceneSpec(
            name="left_dam_break",
            split="train",
            description="Left-wall dam break collapsing rightward into impact & climb",
            boxes=((0.0, 0.375, 0.0, 1.0, 0.0, 0.625),),
        ),
        SceneSpec(
            name="center_column_drop",
            split="train",
            description="Central liquid column dropping into a shallow quiescent pool",
            boxes=(
                (0.0, 1.0, 0.0, 1.0, 0.0, 0.1875),
                (0.34375, 0.65625, 0.1875, 0.8125, 0.3125, 0.8125),
            ),
        ),
    ]
    heldout_scenes = [
        SceneSpec(
            name="shifted_dam_break",
            split="heldout",
            description="Wider/lower right-wall dam break flowing leftward (unseen geometry & direction)",
            boxes=((0.50, 1.0, 0.0, 1.0, 0.0, 0.50),),
        ),
        SceneSpec(
            name="two_sided_slosh",
            split="heldout",
            description="Asymmetric twin columns collapsing from opposite walls into head-on collision",
            boxes=(
                (0.0, 0.25, 0.0, 1.0, 0.0, 0.625),
                (0.75, 1.0, 0.0, 1.0, 0.0, 0.50),
            ),
        ),
        SceneSpec(
            name="elevated_drop",
            split="heldout",
            description="Off-center high-altitude block dropping into shallow pool (higher impact speed)",
            boxes=(
                (0.0, 1.0, 0.0, 1.0, 0.0, 0.1875),
                (0.1875, 0.4375, 0.125, 0.875, 0.4375, 0.875),
            ),
        ),
    ]
    return train_scenes, heldout_scenes


# ============================================ Differentiable & hard statistics


N_XBINS = 16
N_ZBINS = 8
GRAVITY_MAG = 9.81


def _linear_hat_weights(
    coord: np.ndarray,
    length: float,
    n_bins: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, float]:
    """Smooth piecewise-linear hat binning across ``[0, length]`` (partition of unity)."""
    bin_w = float(length) / float(n_bins)
    u = coord / bin_w - 0.5
    u_clamped = np.clip(u, 0.0, float(n_bins - 1) - 1e-9)
    b0 = np.floor(u_clamped).astype(np.int64)
    b1 = np.minimum(b0 + 1, n_bins - 1)
    f = u_clamped - b0
    w0 = 1.0 - f
    w1 = f
    in_slope = ((u > 0.0) & (u < float(n_bins - 1) - 1e-9)).astype(np.float64)
    df_dc = in_slope / bin_w
    return b0, b1, w0, w1, df_dc


def compute_frame_statistics(
    pos: np.ndarray,
    vel: np.ndarray,
    *,
    dx: float,
    resolution: tuple[int, int, int],
    particles_per_cell: int = 8,
    n_xbins: int = N_XBINS,
    n_zbins: int = N_ZBINS,
    eval_nx: int | None = None,
) -> dict[str, Any]:
    """Compute resolution-independent differentiable AND hard evaluation statistics."""
    p64 = np.asarray(pos, dtype=np.float64)
    v64 = np.asarray(vel, dtype=np.float64)
    n_p = int(p64.shape[0])
    nx, ny, nz = (int(resolution[0]), int(resolution[1]), int(resolution[2]))
    lx, ly, lz = nx * dx, ny * dx, nz * dx
    vol_total = float(n_p) * (float(dx) ** 3) / float(particles_per_cell)

    v2 = np.sum(v64 * v64, axis=1)
    ke = 0.5 * float(np.mean(v2))
    pe = GRAVITY_MAG * float(np.mean(p64[:, 2]))
    ke_x = 0.5 * float(np.mean(v64[:, 0] ** 2))
    ke_y = 0.5 * float(np.mean(v64[:, 1] ** 2))
    ke_z = 0.5 * float(np.mean(v64[:, 2] ** 2))

    # Smooth x-binned free-surface height profile & momentum spectrum
    bx0, bx1, wx0, wx1, _ = _linear_hat_weights(p64[:, 0], lx, n_xbins)
    bin_dx = lx / float(n_xbins)
    h_scale = vol_total / (bin_dx * ly * float(n_p))
    hx_soft = (
        np.bincount(bx0, weights=wx0, minlength=n_xbins)
        + np.bincount(bx1, weights=wx1, minlength=n_xbins)
    ) * h_scale

    hx_fft = np.fft.rfft(hx_soft)
    hx_psd_soft = (np.abs(hx_fft[1:]) ** 2) / float(n_xbins)

    px_bin = (
        np.bincount(bx0, weights=wx0 * v64[:, 0], minlength=n_xbins)
        + np.bincount(bx1, weights=wx1 * v64[:, 0], minlength=n_xbins)
    ) / float(n_p)
    pz_bin = (
        np.bincount(bx0, weights=wx0 * v64[:, 2], minlength=n_xbins)
        + np.bincount(bx1, weights=wx1 * v64[:, 2], minlength=n_xbins)
    ) / float(n_p)
    ke_xspec_soft = (
        (np.abs(np.fft.rfft(px_bin)[1:]) ** 2)
        + (np.abs(np.fft.rfft(pz_bin)[1:]) ** 2)
    )

    # Smooth z-binned vertical KE & vertical-velocity-squared profiles
    bz0, bz1, wz0, wz1, _ = _linear_hat_weights(p64[:, 2], lz, n_zbins)
    ke_p = 0.5 * v2
    vz2_p = 0.5 * (v64[:, 2] ** 2)
    ke_zprof = (
        np.bincount(bz0, weights=wz0 * ke_p, minlength=n_zbins)
        + np.bincount(bz1, weights=wz1 * ke_p, minlength=n_zbins)
    ) / float(n_p)
    vz2_zprof = (
        np.bincount(bz0, weights=wz0 * vz2_p, minlength=n_zbins)
        + np.bincount(bz1, weights=wz1 * vz2_p, minlength=n_zbins)
    ) / float(n_p)

    # Hard evaluation height map using stflip.metrics.particle_height_map
    hmap = particle_height_map(
        p64, dx=dx, resolution=resolution, particles_per_cell=particles_per_cell
    )
    hx_full = np.mean(hmap, axis=1)  # (nx,)
    target_nx = nx if eval_nx is None else int(eval_nx)
    if target_nx < nx and nx % target_nx == 0:
        factor = nx // target_nx
        hx_hard = hx_full.reshape(target_nx, factor).mean(axis=1)
    else:
        hx_hard = hx_full
    hx_psd_hard = (np.abs(np.fft.rfft(hx_hard)[1:]) ** 2) / float(hx_hard.shape[0])

    return {
        "ke": ke,
        "pe": pe,
        "total_e": ke + pe,
        "ke_x": ke_x,
        "ke_y": ke_y,
        "ke_z": ke_z,
        "hx_soft": hx_soft,
        "hx_psd_soft": hx_psd_soft,
        "ke_xspec_soft": ke_xspec_soft,
        "ke_zprof": ke_zprof,
        "vz2_zprof": vz2_zprof,
        "hx_hard": hx_hard,
        "hx_psd_hard": hx_psd_hard,
    }


def _rfft_power_grad(signal: np.ndarray, d_psd: np.ndarray, scale: float) -> np.ndarray:
    """Exact real gradient of ``sum_k d_psd[k] * scale * |RFFT(signal)[k+1]|^2``."""
    n = int(signal.shape[0])
    spec = np.fft.rfft(signal)
    g_spec = np.zeros_like(spec)
    # Wirtinger derivative of |F_k|^2 = F_k * conj(F_k):
    # For real input, irfft(g) = (1/n) * sum_m c_m Re(g_m e^{i w_m t}) where
    # c_0 = 1, c_{n/2} = 1 (even n), interior modes have c_m = 2.
    # For real loss L = sum_{k=1..K} w_k |F_k|^2, dL/ds_j = 2 * sum_{k=1..K} w_k Re(F_k e^{i 2pi k j / n}) * (2 if interior else 1 for Nyquist? Wait: no!)
    # Exact check: |F_k|^2 = sum_{a,b} s_a s_b cos(2pi k (a-b)/n), so
    # d|F_k|^2/ds_j = 2 * Re(F_k * e^{+i 2pi k j / n}).
    # Meanwhile np.fft.irfft(G, n=n)[j] = (1/n) * [G_0 + 2*sum_{1<=k<n/2} Re(G_k e^{+i 2pi k j / n}) + G_{n/2} (-1)^j].
    # Therefore setting G_k = n * (w_k * scale) * F_k for interior 1<=k<n/2, and
    # G_{n/2} = 2 * n * (w_{n/2} * scale) * F_{n/2} (for even n) gives EXACT dL/ds!
    g_spec[1:] = (float(n) * float(scale)) * d_psd * spec[1:]
    if n % 2 == 0:
        g_spec[-1] *= 2.0
    return np.fft.irfft(g_spec, n=n)


@dataclass
class LossWeights:
    """Weights on per-scene normalized statistics MSE terms."""

    w_ke: float = 5.0
    w_pe: float = 2.0
    w_ke_dir: float = 2.0
    w_hx: float = 4.0
    w_hx_psd: float = 2.5
    w_ke_zprof: float = 2.0
    w_vz2_zprof: float = 2.0
    w_ke_xspec: float = 1.5


def statistics_loss_and_grads(
    pos: np.ndarray,
    vel: np.ndarray,
    target_stats: dict[str, Any],
    *,
    dx: float,
    resolution: tuple[int, int, int],
    particles_per_cell: int = 8,
    weights: LossWeights | None = None,
    norm_scales: dict[str, float] | None = None,
    n_xbins: int = N_XBINS,
    n_zbins: int = N_ZBINS,
) -> tuple[float, np.ndarray, np.ndarray, dict[str, float]]:
    """Compute differentiable statistics loss and exact ``(dL/dpos, dL/dvel)``."""
    w = weights if weights is not None else LossWeights()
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

    # 3. Directional KE (kx, ky, kz) -- captures vertical splash vs horizontal surge
    l_ked = 0.0
    for c_idx, key in ((0, "ke_x"), (1, "ke_y"), (2, "ke_z")):
        kc = 0.5 * float(np.mean(v64[:, c_idx] ** 2))
        dkc = kc - float(target_stats[key])
        l_ked += w.w_ke_dir * (dkc * dkc) / (3.0 * s_ked)
        g_vel[:, c_idx] += (2.0 * w.w_ke_dir * dkc / (3.0 * s_ked) * inv_n) * v64[:, c_idx]

    # 4. Soft x-binned height profile & its PSD
    bx0, bx1, wx0, wx1, df_dx = _linear_hat_weights(p64[:, 0], lx, n_xbins)
    bin_dx = lx / float(n_xbins)
    h_scale = vol_total / (bin_dx * ly * float(n_p))
    hx_soft = (
        np.bincount(bx0, weights=wx0, minlength=n_xbins)
        + np.bincount(bx1, weights=wx1, minlength=n_xbins)
    ) * h_scale
    d_hx = hx_soft - np.asarray(target_stats["hx_soft"], dtype=np.float64)
    l_hx = w.w_hx * float(np.mean(d_hx * d_hx)) / s_hx
    dL_dhx = (2.0 * w.w_hx / (float(n_xbins) * s_hx)) * d_hx

    # 4b. Surface-height PSD
    hx_psd = (np.abs(np.fft.rfft(hx_soft)[1:]) ** 2) / float(n_xbins)
    t_psd = np.asarray(target_stats["hx_psd_soft"], dtype=np.float64)
    d_psd = hx_psd - t_psd
    l_psd = w.w_hx_psd * float(np.mean(d_psd * d_psd)) / s_psd
    dL_dpsd = (2.0 * w.w_hx_psd / (float(d_psd.size) * s_psd)) * d_psd
    dL_dhx = dL_dhx + _rfft_power_grad(hx_soft, dL_dpsd, scale=1.0 / float(n_xbins))

    g_pos[:, 0] += h_scale * (dL_dhx[bx1] - dL_dhx[bx0]) * df_dx

    # 5. Horizontal KE wavenumber spectrum from x-binned momentum (Px, Pz)
    px_bin = (
        np.bincount(bx0, weights=wx0 * v64[:, 0], minlength=n_xbins)
        + np.bincount(bx1, weights=wx1 * v64[:, 0], minlength=n_xbins)
    ) * inv_n
    pz_bin = (
        np.bincount(bx0, weights=wx0 * v64[:, 2], minlength=n_xbins)
        + np.bincount(bx1, weights=wx1 * v64[:, 2], minlength=n_xbins)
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

    # 6. Vertical elevation KE & vertical-velocity-squared profiles
    bz0, bz1, wz0, wz1, df_dz = _linear_hat_weights(p64[:, 2], lz, n_zbins)
    ke_p = 0.5 * v2
    vz2_p = 0.5 * (v64[:, 2] ** 2)
    ke_zprof = (
        np.bincount(bz0, weights=wz0 * ke_p, minlength=n_zbins)
        + np.bincount(bz1, weights=wz1 * ke_p, minlength=n_zbins)
    ) * inv_n
    vz2_zprof = (
        np.bincount(bz0, weights=wz0 * vz2_p, minlength=n_zbins)
        + np.bincount(bz1, weights=wz1 * vz2_p, minlength=n_zbins)
    ) * inv_n

    d_kz = ke_zprof - np.asarray(target_stats["ke_zprof"], dtype=np.float64)
    l_kz = w.w_ke_zprof * float(np.mean(d_kz * d_kz)) / s_kz
    dL_dkz = (2.0 * w.w_ke_zprof / (float(n_zbins) * s_kz)) * d_kz

    d_vz = vz2_zprof - np.asarray(target_stats["vz2_zprof"], dtype=np.float64)
    l_vz = w.w_vz2_zprof * float(np.mean(d_vz * d_vz)) / s_vz
    dL_dvz = (2.0 * w.w_vz2_zprof / (float(n_zbins) * s_vz)) * d_vz

    coeff_ke = inv_n * (wz0 * dL_dkz[bz0] + wz1 * dL_dkz[bz1])
    coeff_vz = inv_n * (wz0 * dL_dvz[bz0] + wz1 * dL_dvz[bz1])
    g_vel += coeff_ke[:, None] * v64
    g_vel[:, 2] += coeff_vz * v64[:, 2]
    g_pos[:, 2] += inv_n * (
        ke_p * (dL_dkz[bz1] - dL_dkz[bz0])
        + vz2_p * (dL_dvz[bz1] - dL_dvz[bz0])
    ) * df_dz

    total = float(l_ke + l_pe + l_ked + l_hx + l_psd + l_kspec + l_kz + l_vz)
    breakdown = {
        "total": total,
        "l_ke": float(l_ke),
        "l_pe": float(l_pe),
        "l_ke_dir": float(l_ked),
        "l_hx": float(l_hx),
        "l_hx_psd": float(l_psd),
        "l_ke_xspec": float(l_kspec),
        "l_ke_zprof": float(l_kz),
        "l_vz2_zprof": float(l_vz),
    }
    return total, g_pos.astype(np.float32), g_vel.astype(np.float32), breakdown


def compare_rollout_statistics(
    coarse_frames: list[dict[str, Any]],
    ref_frames: list[dict[str, Any]],
    *,
    dx_coarse: float,
) -> dict[str, float]:
    """Compare coarse vs fine-reference rollout statistics across all frames."""
    def _rel_l2_pct(key: str) -> float:
        a = np.stack([np.asarray(f[key], dtype=np.float64) for f in coarse_frames], axis=0)
        b = np.stack([np.asarray(f[key], dtype=np.float64) for f in ref_frames], axis=0)
        return float(100.0 * np.linalg.norm(a - b) / max(np.linalg.norm(b), 1e-12))

    ke_c = np.array([f["ke"] for f in coarse_frames], dtype=np.float64)
    ke_r = np.array([f["ke"] for f in ref_frames], dtype=np.float64)
    pe_c = np.array([f["pe"] for f in coarse_frames], dtype=np.float64)
    pe_r = np.array([f["pe"] for f in ref_frames], dtype=np.float64)
    hx_c = np.stack([f["hx_hard"] for f in coarse_frames], axis=0)
    hx_r = np.stack([f["hx_hard"] for f in ref_frames], axis=0)

    ke_err = _rel_l2_pct("ke")
    pe_err = _rel_l2_pct("pe")
    tot_e_err = _rel_l2_pct("total_e")
    hx_err = _rel_l2_pct("hx_hard")
    hx_psd_err = _rel_l2_pct("hx_psd_hard")
    vz_ke_err = _rel_l2_pct("ke_z")
    ke_zprof_err = _rel_l2_pct("ke_zprof")
    vz2_zprof_err = _rel_l2_pct("vz2_zprof")
    ke_xspec_err = _rel_l2_pct("ke_xspec_soft")

    hx_rmse_dx = float(np.sqrt(np.mean((hx_c - hx_r) ** 2)) / dx_coarse)
    ke_max_rel_pct = float(
        100.0 * np.max(np.abs(ke_c - ke_r)) / max(float(np.max(ke_r)), 1e-12)
    )
    pe_max_rel_pct = float(
        100.0 * np.max(np.abs(pe_c - pe_r)) / max(float(np.max(pe_r)), 1e-12)
    )
    composite = (
        ke_err
        + pe_err
        + hx_err
        + hx_psd_err
        + 0.5 * (vz_ke_err + ke_zprof_err)
    ) / 5.0

    return {
        "ke_rel_l2_pct": ke_err,
        "ke_max_rel_pct": ke_max_rel_pct,
        "pe_rel_l2_pct": pe_err,
        "pe_max_rel_pct": pe_max_rel_pct,
        "total_e_rel_l2_pct": tot_e_err,
        "hx_rel_l2_pct": hx_err,
        "hx_rmse_dx": hx_rmse_dx,
        "hx_psd_rel_l2_pct": hx_psd_err,
        "vz_ke_rel_l2_pct": vz_ke_err,
        "ke_zprof_rel_l2_pct": ke_zprof_err,
        "vz2_zprof_rel_l2_pct": vz2_zprof_err,
        "ke_xspec_rel_l2_pct": ke_xspec_err,
        "composite_error_pct": float(composite),
        "ke_mean_coarse": float(np.mean(ke_c)),
        "ke_mean_ref": float(np.mean(ke_r)),
    }


# ===================================================== Forward & Train rollout


def rollout_scene_forward(
    scene: SceneSpec,
    *,
    resolution: tuple[int, int, int],
    cfl_target: float,
    n_frames: int = 16,
    frame_dt: float = 0.04,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    corrector: PostProjectionCorrector3D | None = None,
    device: str = "auto",
    eval_nx: int | None = None,
) -> dict[str, Any]:
    """Run a full forward rollout (reference, uncorrected coarse, or corrected coarse)."""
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
            ws.state, info, grids, _ = step_substep_corrected(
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
            compute_frame_statistics(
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


def unroll_window_and_grad(
    scene: SceneSpec,
    ref_frame_stats: list[dict[str, Any]],
    corrector: PostProjectionCorrector3D,
    *,
    coarse_resolution: tuple[int, int, int] = (32, 16, 32),
    cfl_target: float = 4.0,
    frame_dt: float = 0.04,
    warmup_frames: int = 4,
    unroll_frames: int = 12,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    loss_weights: LossWeights | None = None,
    norm_scales: dict[str, float] | None = None,
    solver: WarpSTFLIPSolver | None = None,
) -> dict[str, Any]:
    """No-gradient warm-up + CFL-4 differentiable unroll on statistics losses.

    Phase 1 (warm-up, ``requires_grad=False``): advances ``warmup_frames`` with
    the **current corrector** detached from the tape so the corrector trains on
    its own rollout distribution (solver-in-the-loop distribution shift).
    Phase 2 (unrolled CFL-4 window, ``requires_grad=True``): advances
    ``unroll_frames`` frames on a single ``wp.Tape``, accumulating multi-frame
    statistics losses on render-resynced states and backpropagating exact
    gradients into ``corrector.params``.
    """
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

    # --- Phase 1: No-gradient warm-up steps (detached distribution-shift exposure)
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
            cur_ng, _, _, _ = step_substep_corrected(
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

    # Detach into fresh leaf arrays for the differentiable unroll window.
    p_wu, v_wu, r_wu = cur_ng.to_numpy()
    cur = ParticleState.from_numpy(
        p_wu, v_wu, r_wu, pid0, device=dev, requires_grad=True
    )

    # --- Phase 2: Differentiable CFL-4 unroll window on wp.Tape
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
                cur, _, grids, keep = step_substep_corrected(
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

    # Compute exact multi-frame statistics loss & inject frame cotangents.
    n_eval = max(len(eval_nodes), 1)
    inv_ne = 1.0 / float(n_eval)
    total_loss = 0.0
    breakdown_sum: dict[str, float] = {}
    for frame_idx, pos_res, vel_node in eval_nodes:
        f_loss, gp, gv, br = statistics_loss_and_grads(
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
    return {
        "loss": float(total_loss),
        "breakdown": breakdown_sum,
        "grads": grads,
        "grad_norm": grad_norm,
        "all_finite": all_finite,
        "warmup_substeps": warmup_substeps,
        "unroll_substeps": unroll_substeps,
        "realized_cfl_mean": float(np.mean(cfl_vals)) if cfl_vals else 0.0,
        "wall_s": float(wall_s),
    }


def compute_norm_scales(
    ref_rollouts: dict[str, dict[str, Any]],
    train_names: list[str],
) -> dict[str, float]:
    """Derive dimensionless loss normalization scales strictly from train references."""
    kes, pes, kds, hxs, psds, kzs, vzs, kss = [], [], [], [], [], [], [], []
    for name in train_names:
        for f in ref_rollouts[name]["frame_stats"]:
            kes.append(f["ke"])
            pes.append(f["pe"])
            kds.extend([f["ke_x"], f["ke_y"], f["ke_z"]])
            hxs.append(np.sqrt(np.mean(f["hx_soft"] ** 2)))
            psds.append(np.sqrt(np.mean(f["hx_psd_soft"] ** 2)))
            kzs.append(np.sqrt(np.mean(f["ke_zprof"] ** 2)))
            vzs.append(np.sqrt(np.mean(f["vz2_zprof"] ** 2)))
            kss.append(np.sqrt(np.mean(f["ke_xspec_soft"] ** 2)))
    return {
        "ke": max(float(np.mean(kes)), 1e-3),
        "pe": max(float(np.mean(pes)), 1e-3),
        "ke_dir": max(float(np.mean(kds)), 1e-3),
        "hx": max(float(np.mean(hxs)), 1e-3),
        "hx_psd": max(float(np.mean(psds)), 1e-4),
        "ke_zprof": max(float(np.mean(kzs)), 1e-3),
        "vz2_zprof": max(float(np.mean(vzs)), 1e-4),
        "ke_xspec": max(float(np.mean(kss)), 1e-4),
    }


def train_r3_corrector(
    train_scenes: list[SceneSpec],
    ref_rollouts: dict[str, dict[str, Any]],
    corrector: PostProjectionCorrector3D,
    *,
    coarse_resolution: tuple[int, int, int] = (32, 16, 32),
    cfl_target: float = 4.0,
    frame_dt: float = 0.04,
    windows: tuple[tuple[int, int], ...] = ((0, 10), (4, 12)),
    n_epochs: int = 32,
    lr: float = 3e-3,
    lr_min: float = 2e-4,
    weight_decay: float = 2e-4,
    grad_clip_norm: float = 5.0,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    seed: int = 0,
    loss_weights: LossWeights | None = None,
) -> dict[str, Any]:
    """Train the post-projection 3D neural corrector with Adam on Train Family A.

    Each training scene is normalized by its own reference RMS scales so scenes
    with different kinetic-energy magnitudes contribute equally to the gradient.
    Model selection uses strictly the lowest training-set loss (never peeking
    at held-out Family B).
    """
    per_scene_norm_scales = {
        s.name: compute_norm_scales(ref_rollouts, [s.name]) for s in train_scenes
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
        # Cosine learning rate schedule
        frac = float(epoch - 1) / max(float(n_epochs - 1), 1.0)
        lr_cur = lr_min + 0.5 * (lr - lr_min) * (1.0 + math.cos(math.pi * frac))

        epoch_losses: list[float] = []
        epoch_gnorms: list[float] = []
        epoch_wall_s = 0.0
        epoch_finite = True
        per_window_losses: dict[str, float] = {}

        for w_idx, (wu_f, un_f) in enumerate(windows):
            grad_acc = {k: np.zeros_like(v, dtype=np.float64) for k, v in theta.items()}
            w_losses: list[float] = []
            w_all_finite = True

            for sc in train_scenes:
                res = unroll_window_and_grad(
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
                        grad_acc[k] += res["grads"][k].astype(np.float64) / float(len(train_scenes))

            if not w_all_finite or not w_losses:
                continue

            mean_w_loss = float(np.mean(w_losses))
            epoch_losses.append(mean_w_loss)
            per_window_losses[f"wu{wu_f}_un{un_f}"] = mean_w_loss

            gn = float(
                math.sqrt(sum(float(np.sum(g * g)) for g in grad_acc.values()))
            )
            epoch_gnorms.append(gn)
            clip_scale = (grad_clip_norm / gn) if gn > grad_clip_norm else 1.0

            step_count += 1
            for k in corrector.param_names:
                g = grad_acc[k] * clip_scale
                if k.startswith("w") and weight_decay > 0.0:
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


# ========================================================= Full R3 experiment


def _aggregate_split_metrics(
    per_scene: dict[str, dict[str, Any]],
    scene_names: list[str],
) -> dict[str, Any]:
    """Aggregate uncorrected vs corrected error metrics across a scene split."""
    keys = (
        "ke_rel_l2_pct",
        "ke_max_rel_pct",
        "pe_rel_l2_pct",
        "pe_max_rel_pct",
        "total_e_rel_l2_pct",
        "hx_rel_l2_pct",
        "hx_rmse_dx",
        "hx_psd_rel_l2_pct",
        "vz_ke_rel_l2_pct",
        "ke_zprof_rel_l2_pct",
        "vz2_zprof_rel_l2_pct",
        "ke_xspec_rel_l2_pct",
        "composite_error_pct",
    )
    uncorr_means: dict[str, float] = {}
    corr_means: dict[str, float] = {}
    rel_red_pct: dict[str, float] = {}

    for k in keys:
        u_vals = [per_scene[n]["uncorrected_metrics"][k] for n in scene_names]
        c_vals = [per_scene[n]["corrected_metrics"][k] for n in scene_names]
        um = float(np.mean(u_vals))
        cm = float(np.mean(c_vals))
        uncorr_means[k] = um
        corr_means[k] = cm
        rel_red_pct[k] = float(100.0 * (um - cm) / max(um, 1e-12))

    speedups_uncorr = [per_scene[n]["speedup_uncorrected_vs_ref"] for n in scene_names]
    speedups_corr = [per_scene[n]["speedup_corrected_vs_ref"] for n in scene_names]
    overhead_pct = [per_scene[n]["corrector_overhead_pct"] for n in scene_names]
    scenes_improved = sum(
        1
        for n in scene_names
        if per_scene[n]["corrected_metrics"]["composite_error_pct"]
        < per_scene[n]["uncorrected_metrics"]["composite_error_pct"]
    )
    return {
        "n_scenes": len(scene_names),
        "scene_names": list(scene_names),
        "scenes_improved_composite": int(scenes_improved),
        "uncorrected_mean": uncorr_means,
        "corrected_mean": corr_means,
        "relative_reduction_pct": rel_red_pct,
        "speedup_uncorrected_mean": float(np.mean(speedups_uncorr)),
        "speedup_corrected_mean": float(np.mean(speedups_corr)),
        "speedup_corrected_min": float(np.min(speedups_corr)),
        "corrector_overhead_pct_mean": float(np.mean(overhead_pct)),
    }


def _strip_numpy(stats_list: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for f in stats_list:
        out.append(
            {
                k: (v.tolist() if isinstance(v, np.ndarray) else float(v))
                for k, v in f.items()
            }
        )
    return out


def _aggregate_multiseed_reports(
    seed_reports: list[dict[str, Any]],
    train_names: list[str],
    heldout_names: list[str],
) -> tuple[dict[str, Any], dict[str, Any], dict[str, Any], dict[str, Any]]:
    """Aggregate per-scene and split summaries across multiple training seeds."""
    all_names = train_names + heldout_names
    metric_keys = (
        "ke_rel_l2_pct",
        "ke_max_rel_pct",
        "pe_rel_l2_pct",
        "pe_max_rel_pct",
        "total_e_rel_l2_pct",
        "hx_rel_l2_pct",
        "hx_rmse_dx",
        "hx_psd_rel_l2_pct",
        "vz_ke_rel_l2_pct",
        "ke_zprof_rel_l2_pct",
        "vz2_zprof_rel_l2_pct",
        "ke_xspec_rel_l2_pct",
        "composite_error_pct",
    )

    per_scene_agg: dict[str, Any] = {}
    for name in all_names:
        s0 = seed_reports[0]["per_scene"][name]
        u_metrics = s0["uncorrected_metrics"]
        c_mean: dict[str, float] = {}
        c_std: dict[str, float] = {}
        red_mean: dict[str, float] = {}
        for k in metric_keys:
            vals = [sr["per_scene"][name]["corrected_metrics"][k] for sr in seed_reports]
            cm = float(np.mean(vals))
            c_mean[k] = cm
            c_std[k] = float(np.std(vals))
            red_mean[k] = float(100.0 * (u_metrics[k] - cm) / max(u_metrics[k], 1e-12))

        sp_cor_vals = [sr["per_scene"][name]["speedup_corrected_vs_ref"] for sr in seed_reports]
        sp_unc_vals = [sr["per_scene"][name]["speedup_uncorrected_vs_ref"] for sr in seed_reports]
        ov_frame_vals = [sr["per_scene"][name]["corrector_overhead_pct"] for sr in seed_reports]
        ov_sub_vals = [sr["per_scene"][name]["corrector_substep_overhead_pct"] for sr in seed_reports]
        ref_f_ms = [sr["per_scene"][name]["fine_ref_timing"]["mean_frame_ms"] for sr in seed_reports]
        unc_f_ms = [sr["per_scene"][name]["uncorrected_coarse_timing"]["mean_frame_ms"] for sr in seed_reports]
        cor_f_ms = [sr["per_scene"][name]["corrected_coarse_timing"]["mean_frame_ms"] for sr in seed_reports]
        unc_s_ms = [sr["per_scene"][name]["uncorrected_coarse_timing"]["mean_substep_ms"] for sr in seed_reports]
        cor_s_ms = [sr["per_scene"][name]["corrected_coarse_timing"]["mean_substep_ms"] for sr in seed_reports]

        per_scene_agg[name] = {
            "scene": name,
            "split": s0["split"],
            "description": s0["description"],
            "n_particles_fine": s0["n_particles_fine"],
            "n_particles_coarse": s0["n_particles_coarse"],
            "fine_ref_mean_frame_ms": float(np.mean(ref_f_ms)),
            "uncorrected_mean_frame_ms": float(np.mean(unc_f_ms)),
            "corrected_mean_frame_ms": float(np.mean(cor_f_ms)),
            "uncorrected_mean_substep_ms": float(np.mean(unc_s_ms)),
            "corrected_mean_substep_ms": float(np.mean(cor_s_ms)),
            "speedup_uncorrected_vs_ref": float(np.mean(sp_unc_vals)),
            "speedup_corrected_vs_ref": float(np.mean(sp_cor_vals)),
            "corrector_overhead_pct": float(np.mean(ov_frame_vals)),
            "corrector_substep_overhead_pct": float(np.mean(ov_sub_vals)),
            "uncorrected_metrics": u_metrics,
            "corrected_metrics": c_mean,
            "corrected_metrics_std": c_std,
            "relative_error_reduction_pct": red_mean,
            "seeds_improved_composite": int(
                sum(
                    1
                    for sr in seed_reports
                    if sr["per_scene"][name]["corrected_metrics"]["composite_error_pct"]
                    < sr["per_scene"][name]["uncorrected_metrics"]["composite_error_pct"]
                )
            ),
        }

    train_sum = _aggregate_split_metrics(per_scene_agg, train_names)
    heldout_sum = _aggregate_split_metrics(per_scene_agg, heldout_names)
    overall_sum = _aggregate_split_metrics(per_scene_agg, all_names)

    # Add across-seed std for composite & KE on each split
    for split_key, split_sum in (
        ("train_family_a", train_sum),
        ("heldout_family_b", heldout_sum),
        ("overall", overall_sum),
    ):
        comp_reds = [
            sr["split_summaries"][split_key]["relative_reduction_pct"]["composite_error_pct"]
            for sr in seed_reports
        ]
        ke_reds = [
            sr["split_summaries"][split_key]["relative_reduction_pct"]["ke_rel_l2_pct"]
            for sr in seed_reports
        ]
        split_sum["per_seed_composite_reduction_pct"] = [float(x) for x in comp_reds]
        split_sum["composite_reduction_pct_std_across_seeds"] = float(np.std(comp_reds))
        split_sum["per_seed_ke_reduction_pct"] = [float(x) for x in ke_reds]
        split_sum["ke_reduction_pct_std_across_seeds"] = float(np.std(ke_reds))
        sub_ovs = [
            per_scene_agg[n]["corrector_substep_overhead_pct"]
            for n in split_sum["scene_names"]
        ]
        split_sum["corrector_substep_overhead_pct_mean"] = float(np.mean(sub_ovs))

    return per_scene_agg, train_sum, heldout_sum, overall_sum


def _run_single_seed_r3(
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
    max_accel: float,
    n_epochs: int,
    lr: float,
    lr_min: float,
    weight_decay: float,
    grad_clip_norm: float,
    particles_per_cell: int,
    pcg_tol: float,
    seed: int,
) -> tuple[dict[str, Any], PostProjectionCorrector3D, float]:
    """Run one complete training + steady-state evaluation seed for Phase R3."""
    all_scenes = train_scenes + heldout_scenes
    eval_nx = int(coarse_resolution[0])
    dx_coarse = 1.0 / float(coarse_resolution[0])

    corrector = PostProjectionCorrector3D(
        hidden_channels=hidden_channels,
        max_accel=max_accel,
        seed=seed,
        device=dev,
    )

    zero_check = rollout_scene_forward(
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

    training_report = train_r3_corrector(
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
    )

    # Steady-state back-to-back evaluation of fine_ref, uncorrected, corrected
    per_scene_report: dict[str, dict[str, Any]] = {}
    for sc in all_scenes:
        ref_r = rollout_scene_forward(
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
        unc_r = rollout_scene_forward(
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
        corr_r = rollout_scene_forward(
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


def run_all_r3_experiment(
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
    hidden_channels: int = 12,
    max_accel: float = 10.0,
    n_epochs: int = 24,
    lr: float = 2.5e-3,
    lr_min: float = 2e-4,
    weight_decay: float = 1e-3,
    grad_clip_norm: float = 5.0,
    particles_per_cell: int = 8,
    pcg_tol: float = 1e-4,
    train_seeds: tuple[int, ...] = (0, 1, 2),
) -> dict[str, Any]:
    """Run the full multi-seed re-scoped Phase R3 CFL-4 hybrid corrector experiment."""
    dev = resolve_device(device)
    wp_dev = wp.get_device(dev)
    device_info = {
        "warp_version": str(wp.__version__),
        "warp_device": dev,
        "warp_device_name": str(getattr(wp_dev, "name", dev)),
        "warp_cuda_available": bool(wp.is_cuda_available()),
    }

    train_scenes, heldout_scenes = build_r3_scene_suite()
    all_scenes = train_scenes + heldout_scenes
    eval_nx = int(coarse_resolution[0])

    # Warm up Warp JIT kernels once so wall-clock timings are completely steady-state.
    warmup_corr = PostProjectionCorrector3D(
        hidden_channels=hidden_channels,
        max_accel=max_accel,
        seed=0,
        device=dev,
    )
    _ = rollout_scene_forward(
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
    _ = rollout_scene_forward(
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
        ref_rollouts[sc.name] = rollout_scene_forward(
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
        uncorr_rollouts[sc.name] = rollout_scene_forward(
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
        sr, corr, z_diff = _run_single_seed_r3(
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
            max_accel=max_accel,
            n_epochs=n_epochs,
            lr=lr,
            lr_min=lr_min,
            weight_decay=weight_decay,
            grad_clip_norm=grad_clip_norm,
            particles_per_cell=particles_per_cell,
            pcg_tol=pcg_tol,
            seed=int(sd),
        )
        seed_reports.append(sr)
        last_corrector = corr
        max_zero_init_diff = max(max_zero_init_diff, z_diff)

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
        and (heldout_ke_corr <= 3.0 or heldout_ke_red >= 30.0)
    )
    heldout_partial = bool(heldout_comp_red >= 10.0 and heldout_majority_improved)

    if not speedup_gate_passed:
        verdict = "KILL TRIGGERED (WALL-CLOCK ADVANTAGE < 4x)"
    elif train_improved and heldout_generalized:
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
            "heldout_require_all_scenes_improved_for_pass": True,
            "multi_seed_aggregation": "mean across all training seeds (no seed cherry-picking)",
        },
        "speedup_gate_passed": speedup_gate_passed,
        "overall_speedup_corrected_mean": speedup_mean,
        "overall_speedup_corrected_min": speedup_min,
        "train_improved": train_improved,
        "train_composite_reduction_pct": train_comp_red,
        "heldout_generalized_pass": heldout_generalized,
        "heldout_partial_positive": heldout_partial,
        "heldout_composite_reduction_pct": heldout_comp_red,
        "heldout_ke_corrected_pct": heldout_ke_corr,
        "heldout_ke_reduction_pct": heldout_ke_red,
        "heldout_scenes_improved": heldout_summary["scenes_improved_composite"],
        "heldout_scenes_total": heldout_summary["n_scenes"],
    }

    report = {
        "phase": "R3",
        "rescoping": "CFL 4 sweet spot (re-scoped from R2 finding; T_unroll = 0.40-0.48 s)",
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
            "train_seeds": [int(s) for s in train_seeds],
            "zero_init_ke_max_diff": max_zero_init_diff,
        },
        "model": {
            "architecture": "Z2xZ2-equivariant 3-layer 3x3x3 Conv3D post-projection velocity corrector",
            "max_accel": float(max_accel),
            "u_scale": float(last_corrector.u_scale),
            **last_corrector.parameter_summary(),
        },
        "gate_evaluation": gate_evaluation,
        "split_summaries": {
            "train_family_a": train_summary,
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
    res = run_all_r3_experiment(
        device="auto",
        output_path=Path("validation/r3_hybrid_corrector.json"),
    )
    print("R3 Verdict:", res["verdict"])
    print("Model:", res["model"])
    print("Train summary:", json.dumps(res["split_summaries"]["train_family_a"], indent=2))
    print("Held-out summary:", json.dumps(res["split_summaries"]["heldout_family_b"], indent=2))
