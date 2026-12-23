# ST-FLIP Fluid for Blender

Simulate splashing liquid in Blender. This add-on is built to take larger time steps than a usual
fluid solver, and it can run on your processor or on an NVIDIA graphics card.

[![Foaming water surging around two white cylinders and a white block, with spray at the edges, rendered in Blender](https://img.youtube.com/vi/F-bWhAN1jF4/maxresdefault.jpg)](https://youtu.be/F-bWhAN1jF4)

*A dam break simulated with this add-on. [Watch the video](https://youtu.be/F-bWhAN1jF4).*

**[Download the latest release](https://github.com/eric-rolph/st-flip-blender/releases/latest)** ·
[Install](#install) · [Getting started](docs/getting-started.md) · [User guide](docs/README.md)

| | You need |
| --- | --- |
| **Blender** | 4.2 or later (tested on 5.1) |
| **Graphics card** | Optional. NVIDIA with a current driver. AMD acceleration is not integrated |
| **No NVIDIA card** | The same features run on the processor, usually more slowly at high resolution |

This is an independent implementation of ST-FLIP, a method published at SIGGRAPH 2026. It is
[not a full reproduction of the paper](#paper-coverage).

## Install

1. Download `st_flip-<version>.zip` from the
   [latest release](https://github.com/eric-rolph/st-flip-blender/releases/latest). Don't use
   GitHub's source ZIP. Blender can't install it, because of its extra top-level folder and
   development files.
2. In Blender, open *Edit → Preferences → Get Extensions → Install from Disk…* and pick the ZIP.
3. Enable **ST-FLIP Fluid**. A **ST-FLIP** tab appears in the 3D Viewport sidebar. Press
   <kbd>N</kbd> to open the sidebar.

> [!IMPORTANT]
> Finish any bake you want to resume before you update the add-on. Resume only works with the same
> add-on version that started the bake.

## Your first splash

1. **Save the `.blend` file.** The default cache sits next to it, so an unsaved file is refused. Or
   choose an absolute **Cache Directory**.
2. In the **ST-FLIP** tab, press **Quick Dam-Break Setup**.
3. Press **Bake Simulation**. Frames are written to disk as they finish.
4. Scrub the timeline to play it back.

> [!WARNING]
> The one-click setups replace objects made by an earlier setup and delete this scene's bake. Undo
> can't bring back deleted cache files. They may also change the scene's units, gravity, FPS and
> frame range. Use a new scene if those matter. Blender asks first when a bake exists.

The **Presets** panel has four more ready-to-bake scenes: **Viscous Pour**, **Stormy Pool**,
**Two-Phase Glug** and **Fountain**. Two more buttons build approximate previews of scenes in the
paper: **Whirlpool Preview** and **High-CFL Jet Preview**.

**To build your own scene**, use a box as the **Domain**, which sets the simulated space. Then give
other closed meshes a role: **Liquid**, **Inflow**, **Outflow** or **Obstacle**. A mesh or Empty can
be a **Force Field**. Gravity comes from the scene and frame rate from the render settings.
[Object roles](docs/object-roles.md) explains each one.

**To continue a bake** that was cancelled, failed or finished, extend the scene's End frame and press
**Resume**. [Getting started](docs/getting-started.md#5-resume-cancel-and-free) lists what may change
in between.

## What it can do

| Area | What you get |
| --- | --- |
| **Liquids** | Water, honey-like and lava-like thickness, surface tension, and simulated air for bubbles and glugging |
| **Spray** | Foam, spray and bubble particles |
| **Scene parts** | Sources with a start and end frame, drains, fixed and moving obstacles, wind, vortex and turbulence |
| **Surface** | A fast preview for scrubbing, or the paper's smoother reconstruction (**Paper MCF**) for final frames |
| **Look** | One-click materials (water, clear, honey, juice, milk, lava), a studio light setup and motion blur |
| **Export** | Alembic or USD for other programs, and a ZIP of particle positions and velocities |

A bake makes two objects: **STFLIP Particles**, a point cloud with velocity, and **STFLIP Liquid
Surface**, the mesh you render.

## Solver settings

Start with these. The [settings guide](docs/settings-guide.md) covers the rest, with a
[full table](docs/settings-guide.md#all-settings).

| What you want | Setting | Where to start |
| --- | --- | --- |
| More detail | **Resolution** | 64. This is the number of cells along the longest side of the Domain. Doubling it is about 8 times the work |
| Faster, or more accurate | **Target CFL** | 8. This is how many cells the fluid may cross in one step, from 0.5 to 30. Higher may mean fewer steps. Lower is generally more accurate |
| More particles, for more memory | **Particles / Cell** | 8 |
| Thicker liquid | **Viscosity** | 0 is like water. Try 0.05 to 0.1 for honey |
| Foam and spray | **Whitewater** | Off. It restarts after Resume |
| Air and bubbles | **Two-Phase (Gas)** | Off. It fills the whole Domain with gas particles |
| Faster large grids | **Pressure Solver** | Jacobi. Try Multigrid from about 64³ |

Press **Final / Paper Fidelity** in the Presets panel for a set of settings close to the paper's. It
changes settings only and keeps existing cache files.

## GPU acceleration

Open *ST-FLIP → Solver* and press **Install GPU Support (CUDA)**. It downloads about 1.1 GB and takes
about 1.5 GB on disk. You need a current NVIDIA driver, but not a separate CUDA toolkit. RTX 50xx
cards are supported.

The add-on installs a pinned version of CuPy, a GPU library for Python, in its own folder in your
Blender user files. It enables the GPU only after a set of compute checks pass. The size is for the
preferred CUDA 13 bundle. It tries a CUDA 12 version only if the check fails.

AMD acceleration is not integrated. CuPy's ROCm support is experimental on Linux, and recent CuPy
versions have no official ROCm wheels. The add-on uses the processor unless you supply a compatible
custom build. A vendor-neutral wgpu backend is on the roadmap.

## Limits

- **Keep the Domain shot-sized.** The solver stores a full grid inside the active area, so whole
  landscapes are impractical.
- **Obstacles are not pushed by the fluid.** You animate them. There is no two-way rigid-body
  simulation.
- **Inflows are not metered.** They refill cells that run low, and don't give an exact flow rate.
- **Two-Phase and Sparse Grid don't work usefully together**, because gas fills the Domain. Sparse Grid
  also switches off with outflows and some obstacles.
- **Caches can be large.** The checkpoints needed for Resume are uncompressed.
- **Processor and GPU results are close, not identical.**

[Recipes](docs/recipes.md#what-the-add-on-suits) says which kinds of shot the add-on suits.
[Known limitations](docs/paper-coverage.md#known-limitations-and-precision) has the exact rules.

## Guides

| I want to | Read |
| --- | --- |
| Install it and bake a first scene | [Getting started](docs/getting-started.md) |
| Set up sources, drains and obstacles | [Object roles](docs/object-roles.md) |
| Build a pour, fountain or whirlpool | [Recipes](docs/recipes.md) |
| Know which setting to change | [Settings guide](docs/settings-guide.md) |
| Make a bake faster | [Performance and scaling](docs/performance-and-scaling.md) |
| Render or export the result | [Rendering and export](docs/rendering-and-export.md) |
| Fix a problem | [Troubleshooting](docs/troubleshooting.md) |

## How it works

FLIP is a common way to simulate liquid: particles carry the fluid, and a grid keeps it from
compressing. Steps get expensive as the grid gets finer. Taking larger steps saves work, but in
ordinary FLIP it adds false surface waves, often objectionable above roughly CFL 2–3.

ST-FLIP spreads the particles over time as well as space within each step, to reduce the
gaps that cause those waves. The paper reports **2×–8×** faster wall-clock times, depending on the
benchmark, at high effective resolutions and target CFL values through 30.

Those are the authors' numbers, from their own sparse processor code. They don't directly predict
this add-on's speed.

## Paper coverage

Implemented: the ST-FLIP core, two-phase gas, FLIP, APIC and PIC transfers, surface tension, moving
obstacles and the paper's surface reconstruction.

Not implemented: the paper's comparison solvers (standard FLIP/GFM, implicit density projection and
PF-FLIP), a tiled sparse grid in the solver, and billion-particle scenes. The Whirlpool and Jet
previews are approximate, because the paper doesn't publish every dimension.

[Paper coverage](docs/paper-coverage.md) goes through each method and experiment.

### What the checks show

One test asks how far the result drifts when the step is raised from CFL 1 to CFL 16. It runs ST-FLIP
and the same solver without its temporal sampling, on a small dam break with three random seeds. The
second solver is this add-on's own ablation, not standard FLIP.

| Average of three seeds | ST-FLIP | Without it |
| --- | --- | --- |
| Phase-field error, lower is better | 0.07880 | 0.08574 |
| Liquid shape overlap (IoU), higher is better | 0.92829 | 0.92175 |
| Raw deposited-mass error, lower is better | 0.23379 | 0.23034 |

ST-FLIP was better on the first two in all three seeds. The mass result is inconclusive: ST-FLIP was
better in only one of the three.

This supports the method inside this add-on. It is not a reproduction of the paper. The run was made
with v0.23.1 on a processor and has not been repeated for later versions.
[Validation](validation/README.md) has the full method, the result file and two scenes with the
paper's and Kleefsman's published dimensions.

Later experiments, including the ones that failed or were cancelled, are listed under
[Research studies](docs/README.md#research-studies).

## Headless / scripted baking

`bpy.ops.stflip.bake()` runs the bake to the end before it returns, so it works from scripts and
`blender -b`:

```bash
blender -b scene.blend --python-expr "import bpy; bpy.ops.stflip.bake()"
```

`bpy.ops.stflip.resume_bake()` continues a bake the same way. It needs a checkpoint that belongs to
this scene and was made by the same add-on version, unchanged simulation inputs and backend, and a
Scene End later than the last finished frame.

To record diagnostics, set `scene.stflip.collect_metrics = True` before the bake, and optionally
`collect_enstrophy = True`. The record stays usable after an interrupted bake: malformed or partial
entries are ignored, and exports include only frames with valid cache files.
[Experiment profiles and diagnostics](docs/paper-coverage.md#experiment-profiles-and-diagnostics)
explains what is recorded.

## Development

Build the installable ZIP into `dist/`:

```bash
python tools/build_extension.py
```

Run the tests:

```bash
# CPU tests
uv run --no-project --with pytest --with numpy pytest tests -v
# GPU parity test (NVIDIA GPU required)
uv run --no-project --with pytest --with numpy --with "cupy-cuda13x[ctk]==14.1.1" pytest tests -m gpu -v

# Compact paper-reference scenes (CPU by default)
python tools/run_paper_validation.py --case kleefsman --output validation/kleefsman.json
python tools/run_paper_validation.py --case glug --output validation/glug.json

# Explicit CUDA compute/parity smoke (fails if real CUDA work cannot run)
python tools/cuda_smoke.py --require-gpu --output cuda-smoke.json
```

Pull requests also install the built add-on in Blender 4.2 and check that it can make a surface. CUDA
is only tested by a manual workflow, `.github/workflows/cuda-smoke.yml`, on a self-hosted NVIDIA machine.
[What CI proves, and what it doesn't](docs/performance-and-scaling.md#what-ci-performance-coverage-doesand-does-notprove)
has the details.

The solver (`stflip/`) doesn't need Blender, so you can use it on its own:

```python
from stflip import Params, STFLIPSolver
import numpy as np

p = Params(resolution=(64, 64, 64), dx=1/64, cfl_target=10.0)
s = STFLIPSolver(p, "auto")          # "cpu" | "cuda" | "auto"
mask = np.zeros((64, 64, 64), bool)
mask[:20, :, :32] = True
s.add_liquid_mask(mask)
for frame in range(48):
    s.step_frame()
    pos, vel = s.get_render_particles()
```

## Credit and license

The method is from this paper:

> Bernhard Braun, Rene Winchenbach, Jan Bender, Nils Thuerey.
> *Spatiotemporal FLIP for Fast Free-Surface and Two-Phase Simulation With
> Very Large Time Steps.* ACM Transactions on Graphics 45(4), Article 76,
> SIGGRAPH 2026. <https://doi.org/10.1145/3811289>

This add-on is under the [MIT License](LICENSE). The paper is CC-BY 4.0. This repository is an
independent implementation of the published method.
