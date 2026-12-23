# ST-FLIP for Blender — User Guide

Task-oriented guides for the ST-FLIP fluid add-on. The top-level
[README](../README.md) covers what the add-on is and how to install it; the pages
here walk you through *doing* things.

## Start here

1. **[Getting started](getting-started.md)** — install, enable the add-on,
   optionally install GPU support, and bake your first splash in five minutes.
2. **[Object roles](object-roles.md)** — how the Domain, Liquid, Inflow,
   Outflow, Obstacle, and Force roles fit together to define a scene.
3. **[Recipes](recipes.md)** — the one-click Presets explained, plus
   step-by-step builds for pours, fountains, air entrainment, viscous fluids,
   and whirlpools.

## Go deeper

4. **[Settings guide](settings-guide.md)** — what to actually turn when you
   want more detail, a thicker fluid, foam, air, or a faster bake. The full
   settings table is at the end.
5. **[Performance and scaling](performance-and-scaling.md)** — resolution vs.
   cost, GPU acceleration, the multigrid pressure solver, the sparse grid,
   headless baking, and cloud-rendering options.
6. **[Rendering and export](rendering-and-export.md)** — surface
   reconstruction modes, shading the water, motion blur, and exporting an
   Alembic/USD cache to another DCC.
7. **[Troubleshooting](troubleshooting.md)** — the failures you are most likely
   to hit, and how to fix each one.
8. **[Paper coverage](paper-coverage.md)** — what is implemented from the ST-FLIP
   paper, what is approximate or missing, and the experiment profiles.
9. **[Validation artifacts](../validation/README.md)** — the matched evidence run,
   the reproducible Kleefsman/glug scenes, and how to attach attributable
   water-height reference data.

## Design notes

- **[Tiled sparse grid](design/tiled-sparse-grid.md)** — the architecture for
  true tiled sparsity, the shipped standalone Phase-1 tile representation, and
  the active-box/axis-separable pressure crops already used by the solver.
- **[Fidelity roadmap](design/fidelity-roadmap.md)** — milestone acceptance
  status and the explicit boundary between shipped research-facing behavior
  and unclaimed PF-FLIP/production-scale work.
- **[Paper-limitations roadmap](design/paper-limitations-roadmap.md)** — the plan
  that the studies below belong to.

## Research studies

Each page keeps its gates, its numbers and its verdict, including the negative ones.

| Study | Verdict on the page |
|---|---|
| [Advection-reflection](design/advection-reflection.md) | Implemented, off by default |
| [Local speed bound](design/local-speed-advection.md) | Ship, off by default |
| [Goal-directed splash](design/goal-directed-splash.md) | Ship as experimental. It missed its 30-minute budget |
| [Two time levels: estimator](design/temporal-levels-study.md) | Go, with scope caveats |
| [Two time levels: in the solver](design/temporal-levels.md) | Keep experimental, no add-on control |
| [Low-discrepancy sampling](design/sampling-ab.md) | Keep experimental, no add-on control |
| [Deformation-aware jitter](design/calm-m4-deformation.md) | Missed all three gates. Off by default and not advised |
| [Error-aware step control](design/error-aware-step-control.md) | Collapsed. The controller work was cancelled |
| [Differentiable solver](design/differentiable-stflip-research-plan.md) | Closed, not for the add-on. The main claim at CFL 16 was refuted |

## One-paragraph mental model

ST-FLIP is a FLIP fluid solver built to take **large time steps** (high CFL).
You mark a box as the **Domain**, assign scene objects their **roles**, pick a
**Resolution** and **Target CFL**, and **Bake**. Each baked frame writes both a
compressed playback frame and a primary-solver checkpoint to the **Cache
Directory**. Resume requires the same add-on version and matching simulation
inputs; whitewater state is not checkpointed.

Playback is driven by a frame-change handler. Rendering uses either a fast
Geometry-Nodes preview or the paper's mean-curvature-flow reconstruction.
