# Recipes

Concrete scenes. The four scene-building **Presets** (in the *ST-FLIP →
Presets* sub-panel) build these for you in one click; each section below also
shows how to build the same thing by hand so you can adapt it. **Final / Paper
Fidelity** in the same panel is a settings-only preset, not a fifth scene.

Every scene-building preset builds a fresh Domain and objects, sets a sensible
frame range, and configures exactly the solver features it needs — switching
scene presets resets feature settings so a viscous pour never leaves a later
fountain sticky.

## What the add-on suits

| Workflow | Practical support | Boundary |
|---|---|---|
| Cropped environment puddles and standing water | GPU/CPU bakes, cut-cell obstacles, resumable primary-fluid caches, high global CFL, and Blender surfacing | Dense storage inside the active window and Python scene voxelization make full landscapes impractical; build a shot-sized interaction domain |
| Rain, leaks, and jets | Scheduled inflows support uniform or solid-body velocity; viscosity, CSF surface tension, and two-phase air are optional | Refill is occupancy based, not a prescribed flow-rate or pressure/head boundary; droplet distributions and wetting are not modeled |
| Vortex and sci-fi prop look development | Initial rotation, force fields, and prescribed Animated Moving Wall obstacles can drive vortices, rotors, and mixers | No torque or two-way rigid-body/FSI solve; solid motion is authored, not solved from fluid forces |
| Moving tire or mechanism interaction | Animated obstacles support rigid transforms and stable-topology deformation sampled at output frames | Combined transform-plus-deformation uses the rigid-velocity path; topology-changing deformation has no deformation velocity; Resume re-samples motion |
| AI/procedural detail enhancement | A portable playback handoff exports committed world-space particle positions, velocities, settings, units, timing, hashes, and optional metrics | No stable particle IDs, foam/spray labels, training pairs, inference model, or generated microdetail; temporal AI consistency remains a downstream responsibility |

---

## Viscous Pour (honey, lava, thick paint)

**Preset:** *Viscous Pour*. A downward **Inflow** of thick fluid piling onto a
floor and folding over itself (coiling).

Build it by hand:

1. Domain box; an **Inflow** near the top with a downward velocity.
2. **Solver → Transfer = APIC** (low dissipation keeps the coil crisp).
3. **Viscosity** ≈ `0.05–0.1` for honey; higher for lava/tar. Viscosity is
   solved implicitly, so it stays stable even at high CFL.

Coiling and folding need resolution — expect to raise **Resolution** for a
clean rope of fluid.

---

## Stormy Pool (choppy water, wind-driven surface)

**Preset:** *Stormy Pool*. A **Liquid** pool agitated by a **Turbulence**
force, throwing spray.

Build it by hand:

1. Domain box; a **Liquid** slab filling the lower third.
2. Add an Empty or mesh as a **Force Field**, set **Force Type = Turbulence**,
   raise **Strength** (~8), and set a **Scale** for the eddy size.
3. Enable **Whitewater** for spray/foam on the crests.
4. A little **Sheeting** (~0.5) keeps thin splash sheets from tearing into
   blobs.

---

## Two-Phase Glug (air-entraining pour demo)

**Preset:** *Two-Phase Glug*. The shipped scene is a falling liquid stream into
a pool. Simulated air is entrained as bubbles; it is not a bottle-discharge
reproduction.

Build it by hand:

1. Domain box, a **Liquid** pool, and a downward liquid **Inflow**.
2. Enable **Two-Phase (Gas)** in the Solver panel. This fills the empty domain
   with gas particles.
3. Enable **Whitewater** if you want visible bubble/spray secondaries.

A bottle-style glug additionally needs suitable container, neck and outlet
geometry. **Emit as gas** can inject air, but it does not create that boundary
geometry for you.

For a fixed-seed research-facing geometry, the bpy-free paper-constrained
glug runner uses the ST-FLIP paper's published container/connector ratios and
records every unpublished layout choice as an assumption:

```bash
python tools/run_paper_validation.py --case glug --output validation/glug.json
```

That artifact is a two-phase regression, not a PF-FLIP-equivalence result and
not a claim that unpublished production geometry was recovered.

Two-Phase does **not** combine with the Sparse grid (gas fills the whole
domain, so there is no localized active region to crop to).

---

## Fountain (jet + drain)

**Preset:** *Fountain*. An upward **Inflow** jet with a **Volume Outflow** at
the base so the domain reaches a steady state instead of overflowing.

Build it by hand:

1. Domain box; an **Inflow** at the bottom with a strong upward velocity.
2. A **Volume Outflow** around the base to recycle the water that falls back.
3. Enable **Whitewater** for the spray plume.

The drain keeps this continuous source from filling the box. A finite scheduled
inflow may not need an outflow if the Domain has enough unused capacity.

---

## Whirlpool / draining vortex

Use the built-in **Whirlpool Preview** button (an *approximate*, low-resolution
preview constrained by the paper's published dimensions and `0.1 rad/s` initial
rotation, with a pressure outlet). It sets domain,
rotation, and a `p = 0` drain for you.

To approximate one by hand: a **Liquid** pool given a **solid-body rotation**
initial velocity about the vertical axis, plus a **Pressure Outflow** at the
centre of the floor. Because a true production whirlpool is huge, treat this as
a look-dev preview rather than a reproduction — see
[performance-and-scaling](performance-and-scaling.md).

---

## Where to go next

- Not enough detail, or the wrong *feel*? → [settings-guide](settings-guide.md)
- Bake too slow? → [performance-and-scaling](performance-and-scaling.md)
- Water looks like blobs, not a surface? → [rendering-and-export](rendering-and-export.md)
