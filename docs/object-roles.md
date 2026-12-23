# Object roles

A scene is defined by a **Domain** plus objects carrying **Roles** in *ST-FLIP
→ Active Object*. Domain, Liquid, Inflow, Outflow and Obstacle are mesh-only;
Force Field accepts a mesh or Empty.

## Domain

A box that defines the simulation volume and the grid. Everything the solver
does happens inside it; fluid that leaves is gone. **Resolution** counts cells
along the Domain's longest axis, and the other axes get proportional cell
counts, so the Domain's proportions set the grid's proportions.

Only one Domain is used. Changing the Domain size, resolution, or scene FPS
after a bake invalidates resume (the grid would no longer match the checkpoint).

## Liquid

A closed mesh that is **filled with fluid at frame one**. Use it for a starting
body of water — a pool, a block for a dam-break, a sphere to drop.

Liquid objects can be given an **initial velocity**:

- **Uniform** — one velocity vector for the whole volume.
- **Linear / solid-body rotation** — a rotational field about an axis (set the
  centre, axis, and angular speed) for swirls and spinning volumes.

## Inflow

A closed mesh that **emits fluid over time** — a faucet, a jet, a hose. Before
each active **global simulation step**, an occupancy-based source checks its
cells; a cell below half the target particle count receives one full PPC
packet. This is not an RK-substep refill and does not prescribe a volumetric
flow rate or guarantee exact target occupancy.

Key options:

- **Inflow velocity** — uniform or solid-body, same as Liquid. A downward
  velocity makes a pour; an upward velocity makes a fountain jet.
- **Frame range** — limit emission to an inclusive `[start, end]` scene-frame
  window so a source turns on and off. A start inside an output-frame interval
  splits the global time step at the exact scheduled start; it is not delayed
  to the next output frame.
- **Emit as gas** — only visible with **Two-Phase** enabled; emits air instead
  of liquid (used for bubbling/glugging).

## Outflow

A closed mesh that **removes fluid**. Two modes:

- **Volume** — deletes any particle that enters the mesh volume. A simple
  interior drain. It is *not* a pressure boundary.
- **Pressure** — opens the simulation-domain faces it intersects to
  atmospheric pressure (`p = 0` half a cell outside). This is the physically
  correct open boundary for a drain/outlet; it must touch a Domain boundary.

Use **Volume** for "make this fluid disappear here"; use **Pressure** for "the
tank has a real hole to the outside". The pressure outlet opens only the covered
exterior Domain faces, and removes particles after they cross. It is the closer
analog for the bottom drain in the paper's whirlpool.

## Obstacle

A closed mesh the fluid **flows around**. Obstacles are voxelised into the grid
as solids with cut-cell face apertures, so partially covered cells behave
correctly rather than blocking a whole cell.

- **Animated (Moving Wall)** — re-voxelizes the obstacle once per output frame.
  Rigid transforms use transform differencing. Stable-topology deformation uses
  nearest evaluated-vertex displacement when the object transform is unchanged.

Combined transform-plus-deformation uses the rigid-velocity path. Topology
changes have no deformation velocity. Resume re-samples animated motion and may
differ slightly from an uninterrupted bake.

Moving walls are prescribed kinematic boundaries, not two-way rigid-body/FSI.
They are sampled once per output frame; raise scene FPS when fast mechanisms
need finer boundary-motion sampling.

## Force Field

An **art-directed body force** applied to the fluid. Use a mesh or Empty as the
guide; its geometry is not voxelized. Set **Force Type**:

- **Directional** — a constant push (wind) along the object's local +Z.
- **Vortex** — swirl about the object's +Z axis, within a **radius**.
- **Turbulence** — divergence-free curl-noise for chop and churn, with a
  spatial **scale**.
- **Vorticity Confinement** — a liveliness dial that re-energizes the
  flow's own swirls where large time steps and transfers smooth them away.

Directional uses local **+Z**. Vortex uses the origin as its centre and local
**+Z** as its axis. **Strength** scales the effect.

Turbulence is domain-wide and uses **Strength**, **Scale**, and the simulation
seed; the guide transform does not localize it. Forces are how the *Stormy
Pool* preset gets its agitation.

Vorticity Confinement is also domain-wide (the guide transform is ignored)
and reads only **Strength**. Be aware of what it is: it *injects* energy to
counteract the look of numerical dissipation, it does not restore the energy
physics lost — so keep it off when comparing solver settings or judging
physical accuracy, and dial it in as a final look pass. Accelerations are
capped at ten gravities per cell, so any slider value is safe.

## How roles combine

A typical scene: one **Domain**, one **Liquid** pool or one **Inflow** source,
optional **Obstacles** to interact with, an optional **Outflow** so the domain
does not simply fill up, and optional **Force Fields** for art direction. The
[recipes](recipes.md) page shows concrete combinations.

## Source velocity fields in detail

For each **Liquid** or **Inflow** object, choose **Solid Body Rotation** to
sample the actual jittered particles with
`u(x) = v_linear + omega × (x - center)`. The center and axis are entered in
Blender world coordinates. The axis is normalized, the signed angular speed
is in radians per scene second, and positive speed follows the right-hand
rule. The linear velocity is superposed on the rotation. Field sampling uses
a deterministic host-float32 path, so a fixed seed produces the same initial
particle positions and velocities on CPU and CUDA.

An inflow may also be restricted to inclusive evolved **Start Frame / End
Frame** outputs. The cache's first frame is a pre-step snapshot; subsequent
frames receive emission during their preceding simulation interval. Scheduling
is checkpoint-safe because it is derived from the restored solver clock. The
solver splits a global step at an inflow's exact start time, including a start
inside an output-frame interval, and checks each active source before every
global simulation step. A cell below half its target PPC receives a full PPC
packet. Refill does not occur at each RK advection substep and does not turn the
source into a prescribed volume-flow or pressure/head boundary.

With the paper's vertical axis mapped through Blender's world origin, its
whirlpool initialization is represented by center `(0, 0, 0)`, axis `+Z`,
zero linear velocity, and angular speed `0.1 rad/s`. This reproduces the
published initial velocity field. Version 0.7 also provides an approximate
whirlpool preview with the published `200 x 200 x 80 m` domain proportions
and an authored `20 m` diameter by `10 m` bottom outlet mesh. The solver uses
the mesh's circular boundary footprint; its displayed `10 m` length is
reference geometry, not a simulated conduit. Fill height, resolution,
duration, and unpublished production details are explicit preview choices,
so this is not presented as an exact reproduction.
