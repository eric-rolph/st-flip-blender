# Rendering and export

A bake produces **particles**. To render water you turn those particles into a
**surface**, then shade it. This page covers both, plus motion blur and
exporting to other applications.

The bake produces two objects:

- **STFLIP Particles** — a point cloud with a `velocity` point attribute
  (usable for motion blur or Geometry Nodes).
- **STFLIP Liquid Surface** — choose **Fast Preview** for deterministic
  Geometry Nodes points → volume → mesh output, or **Paper MCF** for the
  Appendix-B `0.5Δx` sphere union, 2× scalar grid, fixed feature mask, and
  level-set mean-curvature flow before OpenVDB polygonization. Paper MCF uses
  `kψ = 30` by default; the dense scalar stage follows the selected NumPy/CuPy
  backend while OpenVDB meshing is CPU-only.

## Surface reconstruction methods

Set **Surface Method** (in the surface panel):

- **Fast Preview** — a deterministic Geometry-Nodes points-to-volume surface.
  Interactive and cheap; regenerates as you scrub. Use it for look-dev, layout,
  and checking motion. It is *not* the paper's reconstruction.
- **Paper MCF** — the paper's Appendix-B pipeline: a dense union-of-spheres
  reconstruction, mean-curvature-flow smoothing, then CPU OpenVDB meshing. This
  is the high-quality, feature-preserving surface for final frames. It is
  heavier (dense grid + OpenVDB), so it is output-only and guarded by size
  caps. A rebuild covers every committed frame, so plan the bake range first.

**Fast Preview controls:**

- **Particle Radius** — the surfacing sphere radius in cell widths. Larger =
  smoother, more "filled"; smaller = more detail and more gaps.
- **Surface Voxel** — surfacing voxel size in cell widths. Smaller = finer mesh
  and more cost.
- **Geometric Smoothing** — an optional Laplacian-smooth modifier pass on top.

**Paper MCF controls:** sphere radius and voxel size stay fixed at `0.5Δx`.
Tune MCF iterations, OpenVDB adaptivity and the reconstruction-voxel cap.

Paper MCF is cached per frame. **Rebuild Paper Surface Cache** regenerates every
committed frame after a Paper setting changes.

**Refresh Surface** applies Fast Preview changes or reloads an already matching
Paper cache; it does not rebuild.

Playback positions are still stored as float32 world coordinates. Paper MCF,
however, reconstructs in the Domain-local frame and places the mesh in world
space by object translation. When an origin-versus-voxel precision check says
world float32 is inadequate, a current bake also stores synchronized
solver-local positions for the derived rebuild.

Older particle caches may contain only world-space positions. Near the origin,
the rebuild can subtract the origin in float64. If a large-world legacy cache
has already lost Paper-scale detail to float32 quantization, the rebuild fails
closed and requests a fresh simulation bake with the current add-on; it never
silently produces a lower-fidelity Paper mesh.

### How the Paper surface cache works

Paper surfaces are derived cache entries, separate from restart checkpoints.
When selected before a simulation bake, each committed output frame receives a
matching surface mesh. **Rebuild Paper Surface Cache** regenerates every
committed particle frame after changing MCF/adaptivity settings, is cancellable
between frames, and activates the new configuration only after the full range
finishes. A conservative preflight budgets the configured field cap, dense
temporaries, particle copies, OpenVDB work, and any live solver. If the combined
CUDA allocation is unsafe but host RAM is sufficient, the simulation remains
on CUDA while the entire derived surface configuration is pinned to CPU—frames
are never mixed across reconstruction backends. The voxel setting is a hard
field-size cap, not by itself a memory guarantee. **Fast Preview** remains the
recommended interactive/scrubbing mode.
Each derived mesh is bound to the exact source-position hash, reconstruction
configuration hash, frame number, and its own mesh hash.

Surface reconstruction is not part of the authoritative solver transaction. A
runtime OpenVDB, allocation, or derived-cache failure is recorded as a failed
Paper cache while particle frames and primary-solver checkpoints continue to
commit. Resume follows the current Surface Method; it never revives an old
Paper configuration after the user switches to Fast Preview or disables
surfacing. A missing, failed, changed, or memory-unsafe Paper configuration is
left inactive and can be regenerated over all committed frames with **Rebuild
Paper Surface Cache**.

## Shading the water — the fast path

Open **ST-FLIP → Materials & Look**:

1. Pick a **Fluid Material** — Water, Clear, Honey, Juice, Milk, or Lava — and
   press **Apply Fluid Material**. The add-on builds a physically-tuned shader
   and assigns it to the managed surface object (it persists across the
   per-frame surface rebuild).
2. Press **Setup Studio Look**. This configures EEVEE Next raytracing, a sky
   world, and a sun so the fluid renders with real refraction immediately —
   no hand-built node graph or lighting needed. It is safe to run more than
   once, and there is an option to drop in a neutral ground plane.

The refractive materials (Water, Clear, Honey, Juice) need scene raytracing,
which **Setup Studio Look** turns on; the panel reminds you when the selected
material is refractive. Milk uses subsurface scattering; Lava is emissive and
glows on its own. Presets pick a matching material automatically (for example
Viscous Pour selects Honey).

## Shading the water — by hand

If you would rather build your own shader, assign a glass/water material to the
managed surface object (so it survives the per-frame rebuild): a
transmissive/refractive Principled BSDF with a light base-colour tint,
`IOR ≈ 1.33`, low roughness, and `use_raytrace_refraction` enabled, plus
`scene.eevee.use_raytracing = True`. EEVEE Next raytraced refraction traces
screen buffers, so tint via the Base Color rather than a Volume Absorption node
(which is unreliable through refraction on the thin per-frame surface).

## Motion blur

Fluid moves fast, so motion blur matters. Use **Set Up Motion Blur** to
configure the scene and the surface object for velocity-based blur, so fast
splashes streak correctly instead of strobing.

## Exporting to another application

Use **Export Cache (Alembic/USD)** to write an animated mesh cache for Houdini,
Maya, Unreal, etc.:

- **Alembic (`.abc`)** — a widely supported animated-mesh cache.
- **USD (`.usdc`)** — Universal Scene Description cache.

Export bakes the reconstructed surface across the frame range into a single
animated cache file, decoupling downstream rendering from Blender and from the
solver cache.

### Playback handoff for other tools

The open **Downstream Export** panel exposes **Export Playback Handoff**, which
writes an atomic ZIP for downstream procedural or AI-assisted enhancement. It
contains only committed, validated playback NPZ
frames (`positions`, `velocities`), a strict versioned manifest, per-frame
SHA-256 hashes and counts, Blender world-space/unit/timing declarations,
sanitized solver settings, and validated metrics when available. Raw resume
checkpoints are deliberately excluded. The manifest explicitly declares that
stable particle IDs, foam/spray labels, inferred microdetail, and an AI model
are absent, so consumers cannot mistake a transport package for a turnkey
detail generator.

## A clean final-frame workflow

1. Press **Final / Paper Fidelity**, then bake the simulation (see
   [performance-and-scaling](performance-and-scaling.md)). The preset preserves
   existing cache files, so rebake when its solver settings differ from the
   committed bake.
2. Confirm **Surface Method = Paper MCF** and **Rebuild Paper Surface
   Cache** for the render range.
3. In **Materials & Look**, pick a Fluid Material, **Apply** it, and press
   **Setup Studio Look**. Add **Motion Blur** if the fluid moves fast.
4. Render — or **Export** an Alembic/USD cache and render elsewhere.

Keep the solver cache: you can re-surface and re-render endlessly without
re-baking.
