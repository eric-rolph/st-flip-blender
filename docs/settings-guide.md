# Settings guide

This page answers "which knob do I turn?" The [full settings table](#all-settings)
is at the end.

## The two you always set

- **Resolution** — cells along the Domain's longest axis. This is your single
  biggest quality/cost lever. Double it for finer detail and ~8× the work (grid
  is 3-D). Start low while you block out motion, raise it for the final bake.
- **Target CFL** — how far the fluid may move per step. ST-FLIP is built for
  **large** steps; 8 is a good default, and the paper uses values up to 30.
  Higher CFL = fewer, bigger steps (faster) but coarser time accuracy; lower
  CFL trades speed for accuracy.

## Final / Paper Fidelity preset

Use **Final / Paper Fidelity** when moving from look-dev to a paper-facing
configuration. This curated mixed preset resets **Experiment Profile** to
Custom, then sets CFL 8, 8 particles/cell, seed 0, ST sampling with `γ=1`,
adaptive attenuation, `ηφ=0.5`, FLIP 0.98, local CFL 1, pressure tolerance
`1e-4`, and Paper MCF with 30 iterations and zero mesh adaptivity. It changes
settings only and preserves cache files; normal fingerprint checks tell you
whether the simulation needs a rebake or only the derived surface needs a
rebuild.

This is not a complete or uniquely paper-mandated production configuration.
Geometry, resolution, FPS, backend, pressure-solver choice/iteration limit,
density, two-phase controls, reconstruction memory cap, and other unlisted
settings remain unchanged.

## Scene units and physical controls

Let `s = Unit Scale`, in metres per Blender unit. Blender already stores mesh
coordinates, velocity properties, and scene gravity in internal Blender units,
so those values pass through unchanged. The add-on converts only controls
authored explicitly in SI:

- liquid/gas density: multiply `kg/m³` by `s³`;
- kinematic viscosity: divide `m²/s` by `s²`;
- surface tension: unchanged (`N/m = kg/s²`).

Changing Unit Scale alone changes display conversion; it does not resize
objects or rewrite existing velocity/gravity values. The boundary policy and
scale are recorded in bake metadata.

## Detail vs. smoothness — Transfer

- **FLIP** — most energetic and detailed, but noisier. Good for violent
  splashes. Pair with **FLIP Fraction** (default 0.98) to dial in a little PIC
  smoothing.
- **APIC** — low-dissipation *and* smooth/stable. The best default for most
  swirly, coherent motion (vortices, coils). Used by the Viscous Pour preset.
- **PIC** — very smooth and dissipative; rarely what you want except for
  deliberately calm fluid.

## Making a thicker fluid — Viscosity

Raise **Viscosity** for oil, honey, lava, paint. It is solved implicitly
(backward-Euler), so it stays stable even at high CFL and high viscosity. `0`
is inviscid water. Try `0.05–0.1` for honey-like coiling.

## Foam and spray — Whitewater

Enable **Whitewater** to emit foam/spray/bubble secondary particles from
energetic interface regions, and scale emission with **Whitewater Rate**. With
**Two-Phase** on, spray and bubbles are driven by the actual simulated air
field instead of a heuristic.

## Simulating air — Two-Phase (Gas)

Enable **Two-Phase (Gas)** so air is a real second phase that can drive
splashes and rise as bubbles (glugging). Set **Gas Density** (air ≈ 1.2) and
**Gas Particles / Cell**. Note: Two-Phase fills the whole domain with gas, so
it does **not** combine with the Sparse grid.

## Keeping thin sheets alive — Sheeting

**Sheeting** is anti-clumping: it spreads over-dense particle clusters so thin
splash sheets and crowns do not tear into blobs. It is position-only (adds no
energy) and density-gated, so it will not inflate the free surface. Try
`0.3–0.6` for splashy scenes.

## Surface tension

**Surface Tension (σ)** adds a CSF surface-tension force for beading and thin
filaments. It is a *small-scale* effect and needs high resolution to show —
don't expect droplets to bead on a coarse grid.

Any σ > 0 also activates a capillary stability clamp on the time step
(independent of Target CFL, and much stricter at fine resolution), so
surface-tension scenes can quietly run many more substeps per frame than the
CFL alone would need. Two dials trade capillary accuracy for that time back:

- **Capillary Clamp Scale** relaxes the clamp by a bounded factor. 1 is the
  paper-faithful stability limit; 2–4 is a reasonable robustness trade that
  cuts clamp-bound substeps by the same factor. Above the true limit the
  explicit force is no longer provably stable — pair anything over 1 with
  the limiter below, and treat 8–16 as experimental.
- **Capillary Kick Limiter** clips the per-substep surface-tension kick so it
  can displace at most this many cells per step (0 disables). It converts a
  potential blow-up into bounded, grid-scale interface chatter — robustness
  insurance, not accuracy. If a calm surface shows persistent fine chatter
  with a relaxed clamp, lower the Clamp Scale rather than the limiter.
- **Implicit Capillary Stabilizer** (v0.38+) is the principled companion to
  the Clamp Scale: an interface-concentrated implicit solve that damps the
  stiff capillary-wave feedback instead of merely clipping it. With it
  enabled, Clamp Scale 4–16 is workable for droplet and glugging scenes
  (measured: a droplet at scale 8 that blows up explicitly stays bounded
  with the stabilizer, at three small extra CG solves per substep).
  Expect some capillary overdamping at high scales — that is the
  accuracy-for-speed trade, and the clamp is scaled, never removed.

Recommended Clamp Scale per scene class (with the stabilizer on; validated
by the physics suite — Laplace jump within 25 percent at scale 8, Rayleigh
droplet period within 30 percent at scale 4, parasitic currents at scale 8
below the scale-1 reference):

| scene class | Clamp Scale | note |
| --- | --- | --- |
| droplets, glugging | 8-16 | capillary dynamics overdamped but stable |
| thin sheets | 4-8 | expect delayed breakup at the high end |
| crown splashes | 2-4 | rim detail is period-sensitive; stay low |


## Pressure solver (speed at high resolution)

**Pressure Solver** chooses the preconditioner for the pressure projection:

- **Jacobi-PCG** (default) — fine at low/medium resolution.
- **Multigrid-PCG** — a geometric multigrid V-cycle whose iteration count is
  nearly independent of resolution. At production resolutions this is a large
  speed-up; on small grids it transparently falls back to Jacobi, so it is safe
  to leave on. Turn it on when your grid is large (roughly ≥ 64³) and the
  pressure solve dominates the step time.

Both choices solve the same discretized PPE to the configured tolerance.
Different reduction order and iteration paths can produce small roundoff-level
differences, which may eventually separate chaotic trajectories.

The tolerance is a contract, not a hint. If the terminal relative residual is
non-finite or still above tolerance at the iteration limit, the solver raises
an explicit pressure-convergence error and the bake fails instead of committing
that step as valid. There is no automatic fallback solve. Increase the
iteration limit only after checking scene scale, density ratio, and resolution;
do not hide a non-finite solve by loosening tolerance.

Both use one or more tight active boxes when the projected reduction is
worthwhile; otherwise they solve the full grid. Empty lattice planes may split
independent boxes. This is separate from the **Sparse Grid** toggle.

## Faster localized flows — Sparse Grid

**Sparse Grid** crops the solver each step to the active fluid region — a big
speed/memory win when the fluid occupies a small part of a large domain (a
splash in a big room). It disengages automatically when it cannot help (outflows
or cut-cell solids present, or Two-Phase filling the domain).

This remains dense storage inside the active window. A standalone Phase-1
tiled representation now provides deterministic core/halo tile layouts, a
dense coarse lookup table, neighbour slots, dense-field pack/unpack, packed
halo exchange, and callable sparsity telemetry for future work, but no solver
step uses it yet. The toggle is therefore not a fully tiled sparse grid.

## Reproducibility — Random Seed

**Random Seed** fixes particle placement, temporal jitter and force randomness.
With the same backend and software environment, it supports comparable reruns.
CPU and CUDA evolved results are close, not guaranteed bitwise-identical.

## A sensible starting point

| Goal | Transfer | CFL | Notable toggles |
|---|---|---|---|
| General water | FLIP | 8 | — |
| Swirls / vortices | APIC | 8 | — |
| Honey / lava | APIC | 6–8 | Viscosity 0.05–0.1 |
| Big splash | FLIP | 8 | Whitewater, Sheeting 0.5 |
| Bubbling / glug | FLIP | 6 | Two-Phase |
| Large final bake | (as above) | 8 | Multigrid, GPU |

## All settings

"Paper ref" points to the section or equation in the
[ST-FLIP paper](https://doi.org/10.1145/3811289).

| Setting | Paper ref | Meaning |
|---|---|---|
| Target CFL | Algorithm 1, §4 | Global step target from 0.5–30; paper examples use values through 30 |
| Particles / Cell | §4.5 | Initial samples per occupied cell, 1–64; paper sweeps 1–16 against a 50-particle reference |
| Spatiotemporal Sampling | §3 | Disable temporal weighting and jitter for an instantaneous-P2G ablation; this is not a full standard-FLIP/GFM baseline |
| Jitter Strength (γ) | Eq. 10 | Base temporal jitter amplitude; 1 permits full-slab jitter before adaptive attenuation |
| Adaptive Attenuation | §3.10 | Less jitter noise on calm surfaces |
| Interface Steepness (η) | Eq. 13 | Lower = steeper/stronger leveling; higher = finer detail/noise |
| Transfer | §3.9 | Velocity transfer: FLIP (detail, noisier), APIC (low-dissipation, smooth), PIC (very smooth) |
| FLIP Fraction | §4 | FLIP/PIC blend (default 0.98); FLIP transfer only |
| Two-Phase (Gas) + Gas Density | §3.1, 3.6 | Couple a light gas so air drives splashes and rising bubbles (glugging) |
| Surface Tension (σ) | §3.9 | CSF surface tension; small-scale, needs high resolution |
| Sparse Grid | — | Use a block-aligned dense active-window crop for localized flows; this is not tiled sparse storage |
| Whitewater | §4.9 | Foam/spray/bubble secondaries; with Two-Phase, spray and bubbles ride the simulated air field |
| Random Seed | §3.10 | Reproducible particle placement, temporal jitter, and force randomness; seed 0 is an add-on default, not a published paper value |
| Initial / Inflow Velocity | §4.8 | Liquid and inflow sources can use uniform or solid-body rotational fields; inflows can be limited to an inclusive scene-frame range |
| Outflow Mode | §4.8 | Interior particle-removal volume or exterior half-cell `p=0` pressure outlet |
| Advanced Solver | §3.3, §3.7 | Liquid density, local advection CFL, PCG tolerance/limit, and relative density floor |
| Pressure Solver | §3.6–3.7 | Jacobi-PCG (default) or geometric multigrid; both use one or more tight active boxes when the projected reduction is worthwhile, including splits at empty lattice planes; multigrid falls back to Jacobi on grids too small to coarsen |
| Materials & Look | — | One-click fluid materials (water, clear, honey, juice, milk, lava) plus a Studio Look setup (EEVEE Next raytracing + sky world + sun) so a bake renders with real refraction immediately |
| Paper MCF Surface | Appendix B | Fixed radius/voxel `0.5Δx`, Gaussian `σ=2Δx`, feature mask `θ=2, ζ=5`, and `0.5` isovalue; `kψ` defaults to 30 |
| Final / Paper Fidelity | §3, §4, Appendix B | Curated settings-only preset: resets Experiment Profile to Custom, then applies CFL 8, 8 PPC, seed 0, ST sampling, `γ=1`, adaptive attenuation, `ηφ=0.5`, FLIP 0.98, local CFL 1, PPE tolerance `1e-4`, Paper MCF 30, and zero mesh adaptivity. It preserves existing cache files and leaves unlisted scene/solver controls unchanged |
| Viscosity | — | Kinematic viscosity in m²/s, solved implicitly; 0 is inviscid |
| Capillary Clamp Scale, Kick Limiter and Implicit Stabilizer | — | Active when Surface Tension is above 0. They trade capillary accuracy for fewer substeps; see [Surface tension](#surface-tension) |
| Sheeting | — | Position-only anti-clumping strength; 0 (default) is off |
| Advection Reflection | — | Off by default. Advects through freshly projected fields with a mid-step reflected momentum update, to lose less energy at high CFL. See the [scheme and measurements](design/advection-reflection.md) |
| Advection Bound | — | Global (default) sizes every particle's advection sub-steps from the domain-wide maximum speed. Local uses a per-particle bound, which is faster in mixed calm/fast scenes. See the [study](design/local-speed-advection.md) |
| Compute Backend | — | Auto uses a CUDA GPU when available, else the CPU. CPU (NumPy) and GPU (CUDA) force one; GPU falls back to the CPU with a warning |
| Calm Smoothing | — | Extra Paper MCF passes on calm regions, limited to less than one voxel of movement; 0 (default) is off |

### Where the controls live

The Blender UI exposes these inputs for the implemented solver:
resolution, target CFL, particles/cell, `γ`, adaptive attenuation, `η`,
FLIP/PIC blend, seed, backend, gravity, frame rate/range, per-source uniform
or solid-body velocity (linear velocity, world center/axis, and signed angular
speed), optional inflow active frames, both outflow modes, density,
local CFL, PCG controls, and the relative density floor. Surface controls
include deterministic Geometry Nodes preview settings plus a paper-MCF mode
with iterations, OpenVDB adaptivity, a dense-grid voxel guard, cancellable
full-cache rebuild, and live cached-frame refresh. Blender Laplacian smoothing
remains preview-only and is deliberately not labeled as paper MCF. Every
bake records these settings in its cache metadata. The solver's Python
`Params` API additionally exposes liquid density, pressure tolerance/iteration
limit, local advection CFL, the under-sampling threshold, and the relative
density floor. Paper-stated defaults include `γ = 1`, `ηφ = 0.5`,
`αFLIP = 0.98`, local CFL `= 1`, and PPE tolerance `= 1e-4`; the add-on also
uses `ρ = 1000` and a 400-iteration PCG limit. Paper MCF defaults to `kψ=30`.
The Solver panel additionally exposes the velocity transfer scheme
(FLIP/APIC/PIC), two-phase gas coupling with gas density and gas particles/cell,
the surface-tension coefficient, and the sparse-grid toggle; inflows gain an
"Emit Gas" option in two-phase mode. Obstacles gain an "Animated (Moving Wall)"
toggle for rigid motion and stable-topology deformation, also scriptable via
`set_solid_sdf(..., solid_vel=...)`.
