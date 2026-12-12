"""stflip: bpy-free ST-FLIP liquid solver (NumPy / CuPy).

Implementation of "Spatiotemporal FLIP for Fast Free-Surface and Two-Phase
Simulation With Very Large Time Steps", Braun et al., ACM TOG 45(4), 2026.
"""

from . import benchmarks, paper_validation, surface_tension, tiles, whitewater
from .backend import (
    Backend,
    cuda_available,
    cuda_device_name,
    cuda_diagnostics,
    get_backend,
)
from .pressure import PressureSolveError
from .solver import FrameStats, Params, STFLIPSolver
from .surface import SurfaceReconstruction, reconstruct_surface
from .velocity import SolidBodyRotation, UniformVelocity

__version__ = "0.44.0"

__all__ = [
    "Backend",
    "FrameStats",
    "Params",
    "PressureSolveError",
    "STFLIPSolver",
    "SolidBodyRotation",
    "SurfaceReconstruction",
    "UniformVelocity",
    "__version__",
    "benchmarks",
    "cuda_available",
    "cuda_device_name",
    "cuda_diagnostics",
    "get_backend",
    "paper_validation",
    "reconstruct_surface",
    "surface_tension",
    "tiles",
    "whitewater",
]
