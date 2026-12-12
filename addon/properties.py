"""Property groups for scenes (simulation settings) and objects (roles)."""

import bpy
from bpy.props import (
    BoolProperty,
    EnumProperty,
    FloatProperty,
    FloatVectorProperty,
    IntProperty,
    PointerProperty,
    StringProperty,
)

from ..stflip.experiments import PROFILE_ENUM_ITEMS

_VELOCITY_MODE_ITEMS = [
    ("UNIFORM", "Uniform", "Use one world-space velocity vector"),
    (
        "SOLID_BODY",
        "Solid Body Rotation",
        "Use linear velocity plus a world-space rigid rotation",
    ),
]


class STFLIPObjectSettings(bpy.types.PropertyGroup):
    role: EnumProperty(
        name="Role",
        items=[
            ("NONE", "None", "Not part of the simulation"),
            ("LIQUID", "Liquid", "Initial liquid volume (closed mesh)"),
            (
                "INFLOW",
                "Inflow",
                ("Emits liquid from a closed mesh, optionally over a frame "
                "range"),
            ),
            (
                "OUTFLOW",
                "Outflow",
                "Removes liquid through a closed-mesh outlet volume",
            ),
            ("OBSTACLE", "Obstacle", "Solid obstacle (closed mesh)"),
            ("FORCE", "Force Field",
             "Art-directable body force (wind/vortex/turbulence)"),
        ],
        default="NONE",
    )
    inflow_velocity: FloatVectorProperty(
        name="Inflow Velocity", subtype="VELOCITY", size=3,
        default=(0.0, 0.0, 0.0),
        description="World-space linear velocity for particles emitted by "
                    "this inflow; in Solid Body mode it is superposed on "
                    "the rotational velocity",
    )
    inflow_velocity_mode: EnumProperty(
        name="Inflow Velocity Mode",
        items=_VELOCITY_MODE_ITEMS,
        default="UNIFORM",
    )
    inflow_is_gas: BoolProperty(
        name="Emit Gas", default=False,
        description="Emit gas particles instead of liquid (two-phase only)",
    )
    force_type: EnumProperty(
        name="Force Type",
        items=[
            ("DIRECTIONAL", "Directional (Wind)",
             "Uniform push along the object's local +Z axis"),
            ("VORTEX", "Vortex",
             "Swirl about the object's local +Z axis through its origin"),
            ("TURBULENCE", "Turbulence",
             "Divergence-free curl noise for chaotic detail"),
            ("CONFINEMENT", "Vorticity Confinement",
             ("Re-energize the flow's own swirls (liveliness look control; "
             "injects energy, so keep it off when judging physics)")),
        ],
        default="TURBULENCE",
    )
    force_strength: FloatProperty(
        name="Force Strength", default=5.0, soft_min=-50.0, soft_max=50.0,
        unit="ACCELERATION",
        description="Acceleration magnitude of the force field; Blender's "
                    "scene-unit display is converted to internal units",
    )
    force_scale: FloatProperty(
        name="Turbulence Scale", default=0.5, min=0.01, soft_max=10.0,
        subtype="DISTANCE",
        description="Coarsest turbulence wavelength in scene units",
    )
    force_radius: FloatProperty(
        name="Vortex Radius", default=1.0, min=0.01, soft_max=50.0,
        subtype="DISTANCE",
        description="Radial falloff distance of the vortex swirl in scene "
                    "units",
    )
    obstacle_animated: BoolProperty(
        name="Animated (Moving Wall)", default=False,
        description="Re-voxelize this obstacle every output frame and drive "
                    "the fluid with its rigid motion. Slower; enable only for "
                    "moving solids",
    )
    inflow_use_frame_range: BoolProperty(
        name="Limit Active Frames",
        default=False,
        description="Emit into evolved output frames from inclusive Start "
                    "through End; the initial cache frame is a pre-step "
                    "snapshot. Disable for the whole bake and extensions",
    )
    inflow_start_frame: IntProperty(
        name="Start Frame",
        default=1,
        min=-1_048_574,
        max=1_048_574,
        soft_min=1,
        soft_max=250,
        description="First evolved output frame receiving this inflow "
                    "(inclusive)",
    )
    inflow_end_frame: IntProperty(
        name="End Frame",
        default=250,
        min=-1_048_574,
        max=1_048_574,
        soft_min=1,
        soft_max=250,
        description="Last evolved output frame receiving this inflow "
                    "(inclusive)",
    )
    initial_velocity: FloatVectorProperty(
        name="Initial Velocity", subtype="VELOCITY", size=3,
        default=(0.0, 0.0, 0.0),
        description="World-space linear starting velocity for particles "
                    "seeded from this liquid volume; in Solid Body mode it "
                    "is superposed on the rotational velocity",
    )
    initial_velocity_mode: EnumProperty(
        name="Initial Velocity Mode",
        items=_VELOCITY_MODE_ITEMS,
        default="UNIFORM",
    )
    rotation_center_world: FloatVectorProperty(
        name="Rotation Center (World)",
        subtype="TRANSLATION",
        size=3,
        default=(0.0, 0.0, 0.0),
        description="Rotation center in Blender world coordinates; it is "
                    "not transformed with the source object",
    )
    rotation_axis_world: FloatVectorProperty(
        name="Rotation Axis (World)",
        subtype="DIRECTION",
        size=3,
        default=(0.0, 0.0, 1.0),
        description="World-space rotation axis; normalized when baking and "
                    "not transformed with the source object",
    )
    angular_speed: FloatProperty(
        name="Angular Speed (rad/s)",
        default=0.1,
        soft_min=-10.0,
        soft_max=10.0,
        precision=4,
        description="Signed angular speed in radians per scene second; "
                    "positive values follow the right-hand rule",
    )
    outflow_mode: EnumProperty(
        name="Outflow Mode",
        items=[
            (
                "VOLUME",
                "Volume Sink",
                ("Delete particles inside this volume; this is a geometric "
                "sink, not a pressure boundary"),
            ),
            (
                "PRESSURE",
                "Pressure Outlet",
                ("Open covered exterior domain faces at atmospheric pressure "
                "and remove particles after they cross those faces; the mesh "
                "must intersect a domain boundary"),
            ),
        ],
        default="VOLUME",
    )


class STFLIPSettings(bpy.types.PropertyGroup):
    experiment_profile: EnumProperty(
        name="Experiment Profile",
        items=PROFILE_ENUM_ITEMS,
        default="CUSTOM",
        description="Paper-inspired parameter snapshot; profiles do not "
                    "replace the scene geometry or unsupported baselines",
    )
    collect_metrics: BoolProperty(
        name="Record Frame Metrics", default=False,
        description="Write strict per-frame diagnostics to the bake cache",
    )
    collect_enstrophy: BoolProperty(
        name="Compute Enstrophy", default=False,
        description="Compute the paper's vorticity diagnostic from the MAC "
                    "grid; adds grid-wide work and GPU synchronization",
    )
    domain: PointerProperty(
        name="Domain", type=bpy.types.Object,
        description="Axis-aligned box defining the simulation region",
    )
    resolution: IntProperty(
        name="Resolution", default=64, min=8, soft_max=128, max=512,
        description="Grid cells along the longest domain axis. Above ~128 "
                    "scene voxelization becomes slow; bake setup estimates "
                    "RAM/VRAM and blocks settings that cannot fit safely",
    )
    cfl_target: FloatProperty(
        name="Target CFL", default=8.0, min=0.5, max=30.0,
        description="Time-step size in grid cells travelled per step. "
                    "Standard FLIP uses 1-2; ST-FLIP stays coherent at 8-15+",
    )
    particles_per_cell: IntProperty(
        name="Particles / Cell", default=8, min=1, max=64,
        description="Initial samples per occupied cell. The paper sweeps "
                    "1-16 against a 50-particle reference; higher values "
                    "increase RAM/VRAM use",
    )
    seed: IntProperty(
        name="Random Seed", default=0, min=0, max=2_147_483_647,
        description="Seed for deterministic particle placement and temporal "
                    "jitter; use the same value for comparable reruns",
    )
    flip_blend: FloatProperty(
        name="FLIP Fraction", default=0.98, min=0.0, max=1.0,
        description="FLIP/PIC blend factor (1 = pure FLIP)",
    )
    st_enabled: BoolProperty(
        name="Spatiotemporal Sampling", default=True,
        description="Enable ST-FLIP temporal weighting and jitter. Disable "
                    "for an instantaneous-P2G ablation, not a full "
                    "standard-FLIP/GFM baseline",
    )
    jitter_strength: FloatProperty(
        name="Jitter Strength", default=1.0, min=0.0, max=1.0,
        description="Base temporal jitter strength (gamma)",
    )
    adaptive_gamma: BoolProperty(
        name="Adaptive Attenuation", default=True,
        description="Reduce jitter noise on calm surfaces (paper Sec. 3.10)",
    )
    eta_phi: FloatProperty(
        name="Interface Steepness", default=0.5, min=0.1, max=2.0,
        description="Phase-field eta (paper Eq. 13): smaller steepens the "
                    "transition and levels sampling wells more aggressively; "
                    "larger preserves more detail but also more noise",
    )
    transfer: EnumProperty(
        name="Transfer",
        items=[
            ("flip", "FLIP", "FLIP/PIC blend (detail-preserving, noisier)"),
            ("apic", "APIC", "Affine PIC (low dissipation, smooth, stable)"),
            ("pic", "PIC", "Pure PIC (very smooth, dissipative)"),
        ],
        default="flip",
        description="Particle-grid velocity transfer scheme (paper Sec. 3.9)",
    )
    pressure_solver: EnumProperty(
        name="Pressure Solver",
        items=[
            ("jacobi", "Jacobi-PCG",
             "Diagonal-preconditioned conjugate gradient (default)"),
            ("multigrid", "Multigrid-PCG",
             ("Geometric multigrid V-cycle preconditioner: far fewer "
             "iterations at high resolution, transparently falls back to "
             "Jacobi on small grids")),
        ],
        default="jacobi",
        description="Preconditioner for the pressure projection. Multigrid "
                    "makes the iteration count nearly grid-independent, a large "
                    "win at production resolutions",
    )
    two_phase: BoolProperty(
        name="Two-Phase (Gas)", default=False,
        description="Couple a light gas phase to the liquid so air can drive "
                    "splashes and rising bubbles (glugging). Fills the domain "
                    "with gas particles; not combined with the sparse grid",
    )
    rho_gas: FloatProperty(
        name="Gas Density", default=1.2, min=1e-3, soft_max=100.0,
        description="Physical gas density in kg/m^3 (air ~ 1.2); converted "
                    "through Scene Unit Scale at bake setup",
    )
    gas_particles_per_cell: IntProperty(
        name="Gas Particles / Cell", default=8, min=1, max=64,
    )
    surface_tension: FloatProperty(
        name="Surface Tension", default=0.0, min=0.0, soft_max=1.0,
        description="CSF surface-tension coefficient sigma in N/m. 0 "
                    "disables. "
                    "Small-scale effect; needs high resolution (paper Sec 3.9)",
    )
    st_clamp_scale: FloatProperty(
        name="Capillary Clamp Scale", default=1.0, min=1.0, max=16.0,
        description="Relax the surface-tension time-step clamp by this "
                    "factor. 1 = paper-faithful stability limit; 2-4 trades "
                    "capillary accuracy for fewer substeps (pair with the "
                    "Kick Limiter). Higher values risk interface chatter",
    )
    st_max_dv_cells: FloatProperty(
        name="Capillary Kick Limiter", default=0.0, min=0.0, soft_max=2.0,
        description="Clip the surface-tension kick so one substep displaces "
                    "at most this many cells. 0 disables. Keeps a relaxed "
                    "clamp from blowing up; may leave bounded grid-scale "
                    "chatter on calm surfaces instead",
    )
    st_implicit: BoolProperty(
        name="Implicit Capillary Stabilizer", default=False,
        description="Damp stiff capillary waves with an implicit "
                    "interface solve so the Clamp Scale can be raised "
                    "(4-16 for droplets and glugging) without chatter; "
                    "adds three small CG solves per substep",
    )
    viscosity: FloatProperty(
        name="Viscosity", default=0.0, min=0.0, soft_max=1.0, precision=4,
        description="Physical kinematic viscosity in m^2/s. 0 = inviscid; "
                    "converted through Scene Unit Scale and solved "
                    "implicitly so large time steps stay stable",
    )
    sheeting: FloatProperty(
        name="Sheeting", default=0.0, min=0.0, soft_max=2.0,
        description="Anti-clumping strength: spreads over-dense particle "
                    "clumps to keep thin splashes and sheets intact. "
                    "Position-only, so it adds no energy",
    )
    sparse: BoolProperty(
        name="Sparse Grid", default=False,
        description="Crop the solver to the active fluid region each step. "
                    "Large speed/memory win for localized free-surface flows; "
                    "disengages when outflows or cut-cell solids are present",
    )
    reflection: BoolProperty(
        name="Advection Reflection", default=False,
        description="Advect through freshly projected fields with a "
                    "mid-step reflected momentum update, roughly halving "
                    "the splitting scheme's energy loss. Enable Reflection "
                    "when raising Target CFL: reflection at double the CFL "
                    "costs about the same grid work as plain stepping; "
                    "pairs well with the Multigrid pressure solver",
    )
    advection_bound: EnumProperty(
        name="Advection Bound",
        items=[
            ("global", "Global",
             ("Size every particle's advection sub-steps from the "
             "domain-wide maximum speed (matches earlier releases "
             "bit-for-bit)")),
            ("local", "Local",
             ("Local per-particle sub-step bound: faster in mixed "
             "calm/fast scenes because calm regions stop paying the "
             "splash region's sub-step count, under the same strict "
             "local-CFL displacement contract")),
        ],
        default="global",
        description="Speed bound used to size sub-stepped particle "
                    "advection; Local is recommended alongside high "
                    "Target CFL",
    )
    whitewater: BoolProperty(
        name="Whitewater", default=False,
        description="Emit foam/spray/bubble secondary particles from "
                    "energetic interface regions. With Two-Phase enabled, "
                    "spray and bubbles are driven by the simulated air field",
    )
    whitewater_rate: FloatProperty(
        name="Whitewater Rate", default=1.0, min=0.0, soft_max=10.0,
        description="Scales trapped-air and wave-crest emission rates",
    )
    whitewater_max: IntProperty(
        name="Max Whitewater", default=500_000, min=1000, max=5_000_000,
        description="Hard cap on live secondary particles (oldest dropped)",
    )
    density: FloatProperty(
        name="Liquid Density", default=1000.0, min=1e-6,
        soft_max=5000.0,
        description="Physical liquid density in kg/m^3 used by the "
                    "variable-density pressure projection; converted "
                    "through Scene Unit Scale at bake setup",
    )
    local_cfl: FloatProperty(
        name="Local Advection CFL", default=1.0, min=0.05, max=4.0,
        description="Maximum particle travel in grid cells per local "
                    "advection substep; independent of Target CFL",
    )
    pcg_tolerance: FloatProperty(
        name="PCG Tolerance", default=1e-4, min=1e-8, max=1e-1,
        precision=6,
        description="Relative residual tolerance for the pressure solve",
    )
    pcg_max_iterations: IntProperty(
        name="PCG Max Iterations", default=400, min=1, max=10000,
        description="Maximum pressure-solver iterations per simulation step",
    )
    density_floor_relative: FloatProperty(
        name="Relative Density Floor", default=1e-3, min=1e-8, max=1.0,
        precision=6,
        description="Minimum face density as a fraction of Liquid Density; "
                    "prevents singular projection coefficients",
    )
    backend: EnumProperty(
        name="Compute Backend",
        items=[
            ("auto", "Auto", "Use CUDA GPU when available, else CPU"),
            ("cpu", "CPU (NumPy)", "Portable CPU backend"),
            ("cuda", "GPU (CUDA)", ("NVIDIA GPU via compute-tested CuPy; "
                                     "falls back to CPU with a warning")),
        ],
        default="auto",
    )
    cache_dir: StringProperty(
        name="Cache Directory", subtype="DIR_PATH", default="//stflip_cache",
    )
    create_surface: BoolProperty(
        name="Create Surface", default=True,
        description="Create either the fast Geometry Nodes preview or the "
                    "paper-style reconstructed surface",
    )
    surface_method: EnumProperty(
        name="Surface Method",
        items=[
            (
                "FAST_PREVIEW",
                "Fast Preview",
                ("Deterministic Geometry Nodes points-to-volume preview; "
                "interactive, but not the paper's MCF reconstruction"),
            ),
            (
                "PAPER_MCF",
                "Paper MCF",
                ("Paper-style dense reconstruction and mean-curvature-flow "
                "iterations followed by CPU OpenVDB meshing"),
            ),
        ],
        default="FAST_PREVIEW",
    )
    # Keys must stay in sync with mesher._FLUID_MATERIAL_SPECS.
    fluid_material: EnumProperty(
        name="Fluid Material",
        items=[
            ("WATER", "Water", "Clear blue-tinted refractive water"),
            ("CLEAR", "Clear", "Colorless refractive liquid / glass"),
            ("HONEY", "Honey", "Thick amber translucent honey"),
            ("JUICE", "Juice", "Orange translucent fruit juice"),
            ("MILK", "Milk", "Opaque white milk (subsurface)"),
            ("LAVA", "Lava", "Molten rock: dark body, glowing emission"),
        ],
        default="WATER",
        description="Shading of the reconstructed fluid surface. Refractive "
                    "types need raytracing — use Setup Studio Look, or enable "
                    "scene EEVEE raytracing yourself",
    )
    particle_radius: FloatProperty(
        name="Particle Radius", default=0.5, min=0.1, max=2.0,
        description="Surfacing sphere radius in cell widths",
    )
    surface_voxel: FloatProperty(
        name="Surface Voxel", default=0.5, min=0.1, max=2.0,
        description="Surfacing voxel size in cell widths",
    )
    surface_smoothing: BoolProperty(
        name="Geometric Smoothing", default=False,
        description="Apply Blender's Laplacian Smooth modifier to the "
                    "display mesh; this is post-process geometry smoothing, "
                    "not the paper's MCF reconstruction",
    )
    surface_smoothing_iterations: IntProperty(
        name="Smoothing Iterations", default=2, min=1, max=50,
        description="Iterations for Blender's Laplacian Smooth modifier",
    )
    surface_smoothing_factor: FloatProperty(
        name="Smoothing Factor", default=0.35, min=-2.0, max=2.0,
        description="Lambda factor for Blender's Laplacian Smooth modifier",
    )
    paper_mcf_iterations: IntProperty(
        name="MCF Iterations",
        default=30,
        min=1,
        max=100,
        description="Mean-curvature-flow reconstruction iterations; the "
                    "paper uses 30",
    )
    paper_calm_smoothing_iterations: IntProperty(
        name="Calm Smoothing",
        default=0,
        min=0,
        max=100,
        description="Extra calm-region smoothing passes on the paper "
                    "surface, band-clamped so the surface moves less than "
                    "one voxel; render-time only, zero disables",
    )
    paper_mesh_adaptivity: FloatProperty(
        name="OpenVDB Mesh Adaptivity",
        default=0.0,
        min=0.0,
        max=1.0,
        subtype="FACTOR",
        description="CPU OpenVDB polygon reduction; 0 preserves the full "
                    "isosurface and matches the paper-facing default",
    )
    paper_max_reconstruction_voxels: IntProperty(
        name="Max Reconstruction Voxels",
        default=16_777_216,
        min=262_144,
        max=268_435_456,
        soft_max=134_217_728,
        description="Hard field-size cap for dense paper reconstruction; a "
                    "separate conservative preflight estimates temporary, "
                    "particle, OpenVDB, and live-solver memory",
    )
    bake_status: StringProperty(name="Bake Status", default="")
    bake_state: EnumProperty(
        name="Bake State",
        items=[
            ("IDLE", "Idle", "No bake is active"),
            ("RUNNING", "Running", "A bake is currently running"),
            ("COMPLETE", "Complete", "The requested frame range was baked"),
            ("CANCELLED", "Cancelled", "The bake was stopped by the user"),
            ("FAILED", "Failed", "The bake stopped because of an error"),
        ],
        default="IDLE",
    )
    bake_error: StringProperty(name="Bake Error", default="")
    bake_progress: FloatProperty(
        name="Bake Progress", default=0.0, min=0.0, max=1.0,
        subtype="FACTOR",
    )
    cache_id: StringProperty(
        name="Cache Owner ID", default="", options={"HIDDEN"},
        description="Persistent scene identifier used to prevent cache "
                    "ownership collisions",
    )
    # Robust bindings to the bake outputs (survive renames; null on delete).
    particle_object: PointerProperty(type=bpy.types.Object)
    whitewater_object: PointerProperty(type=bpy.types.Object)
    surface_object: PointerProperty(type=bpy.types.Object)


def register():
    bpy.utils.register_class(STFLIPObjectSettings)
    bpy.utils.register_class(STFLIPSettings)
    bpy.types.Scene.stflip = PointerProperty(type=STFLIPSettings)
    bpy.types.Object.stflip = PointerProperty(type=STFLIPObjectSettings)


def unregister():
    del bpy.types.Object.stflip
    del bpy.types.Scene.stflip
    bpy.utils.unregister_class(STFLIPSettings)
    bpy.utils.unregister_class(STFLIPObjectSettings)
