"""Differentiable ST-FLIP core (Phase R1, NVIDIA Warp).

Optional subpackage requiring ``warp-lang`` (install via ``pip install
st-flip-blender[diff]``).  Importing the top-level ``stflip`` package does
not import this subpackage, so default NumPy/CuPy installations remain
unaffected when ``warp-lang`` is not installed.
"""

from __future__ import annotations

__all__ = [
    "CGWorkspace",
    "P2GResult",
    "ParticleState",
    "StepInfo",
    "WarpConfig",
    "WarpSTFLIPSolver",
    "advect_rk3",
    "apply_gravity_and_build_ppe",
    "apply_pressure",
    "compute_sobol_owen_xi",
    "extrapolate_valid_faces",
    "g2p",
    "p2g",
    "pressure_solve_ift",
    "resolve_device",
    "update_temporal_jitter",
]


def __getattr__(name: str):
    if name in __all__:
        from . import warp_core

        return getattr(warp_core, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
