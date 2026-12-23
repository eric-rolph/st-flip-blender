# Paper coverage and implementation notes

This add-on is an independent implementation of ST-FLIP:

> Bernhard Braun, Rene Winchenbach, Jan Bender, Nils Thuerey.
> *Spatiotemporal FLIP for Fast Free-Surface and Two-Phase Simulation With
> Very Large Time Steps.* ACM Transactions on Graphics 45(4), Article 76,
> SIGGRAPH 2026. <https://doi.org/10.1145/3811289>

It is not a full reproduction of the paper. This page says what is implemented,
what is only approximate and what is missing. For using the add-on, start with the
[user guide](README.md). For the evidence, see
[validation artifacts](../validation/README.md).

- [Why ST-FLIP](#why-st-flip)
- [Coverage by method](#coverage-by-method)
- [Coverage by experiment](#coverage-by-experiment)
- [What is implemented](#what-is-implemented)
- [Not implemented](#not-implemented)
- [Known limitations and precision](#known-limitations-and-precision)
- [Experiment profiles and diagnostics](#experiment-profiles-and-diagnostics)

## Why ST-FLIP

Hybrid FLIP solvers can remain numerically stable when particles cross several
grid cells in one step, but stability is not fidelity. The paper shows that
instantaneous particle-to-grid deposition leaves gaps in space-time coverage;
pressure projection amplifies the resulting temporal aliasing into unphysical
surface waves, often becoming visually objectionable above roughly CFL 2–3.

ST-FLIP treats particles as **Monte Carlo samples in 4D space-time**. Each
particle carries a bounded temporal residual, deposition uses a separable
spatial × temporal kernel, and the accumulated weights become a space-time
phase field for variable-coefficient pressure projection. This is more than
naively randomizing advection times: the tracked residual and temporal kernel
keep particle state and deposited mass/momentum consistent. Locally sub-stepped
RK3 advection still enforces collision-safe travel; the larger global step
reduces expensive P2G/projection updates rather than eliminating all substeps.

The paper reports benchmark-dependent **2×–8×** wall-clock improvements at
high effective resolutions and target CFL values through 30. Its often-quoted
`≈ O(n⁴)` observation is a resolution-scaling argument for 3D CFL-conforming
simulations—`n³` cells plus about `n` times as many steps—not a universal
complexity guarantee.

The authors' sparse/adaptive CPU implementation and multi-billion-particle
scenes also do not directly predict this add-on's CPU or CUDA performance.

This solver remains dense inside an optional active window. It does not yet
have fully tiled sparse storage.

The algorithm is lightweight, not free: the paper adds one particle-time
attribute and changes advection/P2G/interface handling, while avoiding extra
grids, linear solves, or particle passes in its host architecture. One reported
comparison measured 3.7% additional peak memory. This repository is a
standalone solver, not a binary drop-in patch for Mantaflow or FLIP Fluids.

## Coverage by method

The current source extends the free-surface ST-FLIP core with **two-phase
gas coupling, APIC/PIC transfers, CSF surface tension, animated and deforming
moving-wall boundaries, a dense active-window crop, and solver-independent
tiled-storage primitives**.

It is still not a full reproduction of the paper's production examples.

| Paper capability | Status in this add-on |
|---|---|
| One-sided temporal kernel, slab P2G, residual jitter, phase field, variable-coefficient projection | Implemented |
| Large target CFL and instantaneous-P2G temporal ablation | Implemented; target CFL 0.5–30 |
| Reproducible reruns over paper-inspired CFL, particle-count, and FLIP/PIC parameter matrices | ST-FLIP-side profiles, auditable frame diagnostics, a matched four-case batch validator, and compact Kleefsman/glug reference scenes are implemented; no true FLIP/GFM branches |
| Single-phase liquid scenes with static mesh obstacles, inflows, and outflows | Implemented; inflows support uniform/rotational fields and active frame ranges; outflows support volume sinks and exterior atmospheric-pressure faces |
| Fractional solid face apertures in Eq. 14–17 | Implemented; a moving-wall solid-velocity flux term `div((1-alpha) u_solid)` couples animated obstacles into the same projection |
| Paper render reconstruction (`0.5Δx` spheres, 2× grid, feature mask, MCF, `0.5` iso) | Implemented as an opt-in, versioned derived mesh cache; the paper does not prescribe the subvoxel rasterizer, so this implementation records its linear one-voxel coverage ramp explicitly |
| Two-phase liquid/gas coupling | Implemented (v0.9): deposited liquid-volume-fraction phase field, variable-density projection over both phases, gas seeding (`fill_gas`/`add_gas_mask`) |
| APIC / PIC transfers | Implemented (v0.9): per-particle affine matrix with the same temporal weighting, MAC-grid `B·D⁻¹` reconstruction; implicit-density-projection comparison solver still not implemented |
| Surface tension (CSF) | Implemented (v0.9): curvature from a cubic-B-spline-smoothed phase field, `σ·κ·∇φ` face acceleration |
| Sparse/adaptive grids | Partial: a block-aligned dense active-window crop is integrated. Phase-1 deterministic tile layout/table, core+halo activation, 6/26-neighbour lookup, dense-boundary pack/unpack, packed halo exchange, and callable sparsity telemetry are tested but not connected to a solver step. Tiled operators and billion-particle scale are not implemented |
| Appendix B mean-curvature-flow output reconstruction | Implemented with default `kψ=30`; OpenVDB extracts the render mesh and Fast Preview remains a separate approximation |
| Animated/deforming obstacle boundary conditions | Implemented for rigid transforms and stable-topology deformation: unchanged-transform deformation uses nearest evaluated-vertex displacement; combined transform/deformation uses rigid velocity, and topology changes are unsupported for deformation velocity |

## Coverage by experiment

Experiment-level coverage is narrower than method-level coverage:

| Paper experiment | Reproduction level |
|---|---|
| Laminar/standard dam breaks over large CFL values | Partial: parameter profiles, qualitative setup, and raw diagnostics, without exact geometry, GFM/APIC baselines, or the paper's unspecified normalization |
| Static-obstacle wake and thin-obstacle inflow jet | Partial: an explicitly approximate High-CFL Jet Preview exercises a scheduled high-speed inflow, thin stationary cut-cell obstacle, and pressure outlet; the paper's exact geometry and jet parameters are unpublished |
| Particle-count and FLIP-blend studies | ST-FLIP-side parameter profiles, deterministic seed, and enstrophy diagnostic are available; true FLIP/GFM branches, SDF RMSE, and batch-sweep tooling are not |
| Kleefsman obstacle validation | Published geometry, an atmospheric-pressure roof, plus seeded H2/H4 water-height sampling are executable. Experimental comparison requires an external attributable CSV; none is bundled |
| MCF reconstruction study | MCF is implemented; the paper's reference surfaces and normal-RMSE evaluation dataset are unavailable |
| Whirlpool, rotational fields, and outflow scenes | Partial: published rotation and pipe/domain dimensions are available in an approximate preview with a pressure outlet; exact fill height, timing, production scale, and rendering remain unpublished/unreproduced |
| Two-phase glugging/discharge and production-scale scenes | Partial: two-phase coupling, an air-entraining Blender pour demo, and a paper-constrained glug CLI scene are implemented. Unpublished layout choices are recorded; PF-FLIP equivalence and fully tiled production scale are not reproduced |

## What is implemented

- MAC-grid FLIP/PIC with separable poly6 spatial kernel (Eq. 18) and
  one-sided temporal kernel (Eq. 19)
- 4D→3D slab-integrated P2G with weight-accumulator phase field (Eq. 8–13)
- Variational variable-coefficient pressure projection, matrix-free
  Jacobi-PCG (Eq. 14–17), including node-SDF-derived fractional solid face
  apertures, `div(alpha * u)`, and aperture-weighted PPE coefficients;
  non-finite or above-tolerance terminal residuals raise an explicit pressure
  solve error instead of silently committing a bad step
- Gain-gated pressure-system crops: one or more tight active boxes when the
  projected reduction is worthwhile, including splits at empty lattice planes
- Temporal jitter with residual carryover and the Appendix A boundedness
  guarantee (tested), adaptive γ attenuation
- Globally adaptive time stepping with even frame subdivision and strict
  grid-advector-bounded RK3 substeps (local CFL defaults to 1)
- Particle re-synchronisation (un-jittering) at output frames
- Appendix-B render reconstruction with a twice-resolution cropped density,
  fixed Gaussian/self-quotient feature mask, 30-iteration default level-set
  mean-curvature flow, strict derived mesh caches, and OpenVDB `0.5` isosurface
- Stationary solid obstacles via cell/node-sampled voxelised SDF, fractional
  face apertures, and particle push-back; scheduled inflows start at their
  exact solver time and occupancy-refill before each active global step
- Uniform and right-handed solid-body liquid/inflow velocity fields, sampled
  at actual jittered particle positions with deterministic CPU/CUDA setup
- Interior volume sinks and exterior half-cell atmospheric-pressure outlets,
  including synchronized particle-state removal and auditable metrics
- Scene-owned caches with missing/foreign-cache reconciliation, explicit bake
  lifecycle/progress/cancellation, stale-output clearing, and strict resumable
  per-frame solver checkpoints
- **Two-phase gas coupling** (v0.9, §3.1/3.6–3.7): liquid volume-fraction phase
  field, variable-density projection over both phases, gas seeding — glugging,
  rising bubbles, air-driven spray
- **APIC and PIC transfers** (v0.9, §3.9): per-particle affine matrix with the
  same temporal weighting; batched analytic 3×3 inverse (no `cupy.linalg`)
- **Viscosity** (v0.13): implicit (unconditionally stable) diffusion solve for
  oil/honey/lava — thickness that survives ST-FLIP's large time steps
- **Surface tension** (v0.9, §3.9): CSF from a B-spline-smoothed phase field
- **Animated moving-wall obstacles** (v0.9): per-cell solid velocity enters the
  projection as a `(1-alpha) u_solid` flux; near-wall particles shed only the
  penetrating normal velocity, so walls push yet fluid still separates.
  Stable-topology deformation is supported when the object transform is fixed
- **Whitewater** (v0.10): foam/spray/bubble secondary particles emitted from
  energetic interface regions; with Two-Phase on, spray and bubbles are driven
  by the simulated air velocity field -- the paper's stated purpose for
  two-phase simulation (§4.9). Streams to a `STFLIP Whitewater` point cloud
  with `velocity`/`ww_kind`/`ww_life` attributes
- **Vectorized voxelization** (v0.10): masks via NumPy ray-parity and obstacle
  SDFs exact in a narrow surface band (256³ masks in seconds instead of
  minutes); the BVH loop remains as an automatic fallback
- **Dense active-window crop** (v0.9): every step can crop to a block-aligned
  window around fluid plus its extrapolation band; it disengages for outflows
  or cut-cell node-SDF solids and is not tiled sparse storage
- **Tiled-storage Phase 1**: deterministic core/halo tile layouts, a dense
  coarse tile table, face/diagonal neighbours, arbitrary cell-field
  pack/unpack from/to dense fields, packed one-cell halo exchange, and callable
  bbox/tile telemetry. This is a tested standalone NumPy representation; no
  simulation path uses it yet
- **Shading attributes** on the particle point cloud: `velocity`, `speed`,
  `age` (seconds since seeding), and `source` (per-source id) for age-fade,
  speed-driven effects, and per-source colouring in shaders/Geometry Nodes
- **Alembic / USD export** of the baked liquid surface (and optionally the
  particle/whitewater clouds) as an animated cache for render farms and
  other DCCs, from the ST-FLIP > Downstream Export panel or
  `bpy.ops.stflip.export_cache(filepath=...)` headless
- **Motion blur setup**: one click enables render motion blur and samples
  per-particle velocity onto the topology-changing surface (Geometry Nodes)
  so the surface and point clouds motion-blur; surface deformation blur
  needs Cycles
- **Force fields / guides** (introduced v0.16; Empty guides in v0.23.1): a mesh
  or Empty role adds directional, vortex, or curl-noise turbulence body forces.
  Directional uses +Z, vortex uses origin/+Z, and turbulence is domain-wide
- **Particle sheeting / anti-clumping** (v0.17): a position-only nudge that
  spreads genuinely over-dense clumps (density-gated so it never inflates
  the free surface) to keep thin splashes and sheets intact; adds no energy
- **Vorticity confinement** (as a Force Field type): a look control that injects
  energy, so keep it off when judging physical accuracy
- **Implicit capillary stabilizer** (v0.38): lets the surface-tension time-step
  clamp be relaxed; see the [settings guide](settings-guide.md#surface-tension)
- **Advection-reflection** and a **per-particle advection speed bound**, both off
  by default; see the [scheme](design/advection-reflection.md) and the
  [study](design/local-speed-advection.md)
- NumPy CPU + CuPy CUDA backends sharing one code path
- Paper-inspired parameter profiles plus strict JSONL frame diagnostics and
  atomic CSV/JSON export; optional discrete MAC-grid enstrophy
- Matched four-case ST/instantaneous CFL 1/16 validation with observed-CFL,
  quality, state-hash, residual, and separately scoped timing evidence
- Compact reproducible Kleefsman and paper-constrained glug benchmark CLI with
  strict JSON artifacts; attributable external gauge CSVs are hashed before
  Kleefsman error metrics are computed
- Installed-extension CI smoke in a pinned/checksummed Blender 4.2 release
  archive from an NLUUG mirror, including a tiny real CPU step, Geometry Nodes,
  a two-iteration Paper reconstruction, and strict bundled-OpenVDB
  polygonization; real core CUDA parity is a separate manual job on a labelled
  self-hosted NVIDIA runner
- Atomic playback-only downstream handoff with a strict manifest and explicit
  absence declarations for IDs, foam/spray labels, inferred detail, and AI

## Not implemented

Not (yet) implemented from the paper: the standard-FLIP/GFM,
implicit-density-projection, or PF-FLIP comparison baselines; tiled solver
operators/integration; and billion-particle production-scale scenes. The
standalone Phase-1 tile representation is not evidence for those claims.

## Known limitations and precision

Known limitations: two-phase and the Sparse Grid toggle do not combine
usefully because gas fills the domain. The active window also disengages for
outflows or cut-cell node-SDF obstacles.

Checkpoint schema v3 persists primary-fluid phase tags, APIC affine state,
shading attributes and stable particle ids. Blender Resume accepts only schema v3
from the same add-on version; the core cache reader can still read v1 and v2, but
those are not Blender-resume compatible.

Whitewater positions, lifetimes and RNG state are not checkpointed. Whitewater
therefore restarts after Resume even though primary two-phase/APIC state resumes
continuously.

Animated obstacles are re-voxelized every output frame. Rigid motion uses
transform differencing; unchanged-transform, stable-topology deformation uses
nearest evaluated-vertex displacement.

Combined rigid and deforming velocity uses the rigid path, while topology
changes have no deformation velocity. Resume re-samples animated motion from
the current frame and may differ slightly from an uninterrupted bake.

Source, outlet and static-obstacle geometry is voxelized once at the first
frame. Vectorized ray-parity and banded SDF passes use Morton-ordered triangle
prefilters, with Blender BVH as a fallback.

Temporal-jitter randoms are drawn on the host, so seeded initial random state
matches across CPU and CUDA. Evolved results are numerically close, not
guaranteed bitwise-identical across backends.

Playback positions remain float32 world coordinates. Paper MCF reconstructs in
the Domain-local coordinate frame and places the resulting mesh by object
translation. New frames store a synchronized solver-local attribute when the
origin-versus-voxel precision test says world float32 would be insufficient.
When a legacy cache lacks that required attribute, rebuild fails closed and
asks for a simulation rebake; it does not silently reconstruct from lossy
coordinates. Near-origin legacy caches can still use a float64 subtraction
fallback.

Primary-solver checkpoints are uncompressed and can be much larger than
playback frames. Paper surfacing uses a dense cropped grid with `O(kψ V)` work;
it is output-only and guarded by a field-size cap and memory preflight.

## Experiment profiles and diagnostics

The **Experiment Diagnostics** panel provides parameter-only, paper-inspired
profiles. They apply reproducible solver settings to the current Blender
scene; they do **not** recreate the paper's geometry, reference solvers, or
surface-error evaluation datasets:

- Laminar dam break (§4.1): target CFL 1, 3, 5, 10, or 20.
- Standard dam break (§4.3): target CFL 1, 2, 4, 8, or 16, plus explicitly
  labeled instantaneous-P2G ablations at CFL 1 and 16 that are not standard
  FLIP/GFM.
- Enstrophy (§4.4): ST-FLIP analogs for `(CFL, FLIP)` pairs `(1, .99)`,
  `(5, .99)`, `(10, .99)`, `(1, .95)`, and `(1, .90)`. The paper's CFL 1
  comparison curves use the unavailable standard-FLIP/GFM solver.
- Particle count (§4.5): the ST-FLIP/CFL 10 branch at 1, 2, 4, 8, or 16
  particles/cell plus the 50-PPC reference. The paper's standard-FLIP/CFL 1
  branch is unavailable.

Enable **Record Frame Metrics** before baking to append strict schema-v3
records to `stflip_metrics.jsonl` in the cache. The export button produces an
atomic, self-contained CSV or JSON file. Evolved output frames record
solver-only wall time, particle-free idle time, time-step and observed
particle-CFL summaries, PCG
iteration/residual summaries, particle and outflow-removal counts, speed,
center of mass, momentum,
and equal-particle-mass kinetic-energy and volume estimates. **Compute
Enstrophy** additionally records
`0.5 * integral(|curl(u)|^2) dV` and a `phi >= 0.5` phase-threshold volume
estimate from the MAC grid.

Distances and derived quantities remain in raw Blender/solver units; the
scene unit system, scale, and SI-control conversion boundary are saved
alongside them. Particle-volume and
phase-threshold volume are explicitly estimates, not the paper's unspecified
volume estimator or normalization. The observed CFL fields use this solver's
maximum particle speed and are therefore not labeled as paper-equivalent grid
CFL. Enstrophy adds an O(grid) diagnostic and synchronization, but it is timed
outside the reported solver-only wall time.
