# Differentiable ST-FLIP: phased research plan (R0-R4)

Status: **plan only -- no phase is funded until its predecessor's gate
passes.** Motivated by N. Thuerey's differentiable-PDE-solver program
(UW seminar, 2026): hybrid solver-plus-network correction beats pure
surrogates by ~10x accuracy at equal network size; unrolled training
through solver Jacobians is the enabling machinery; statistics-matched
losses replace state matching beyond the chaotic horizon.

## The thesis worth testing

Unrolled differentiable training pays per CHAINED JACOBIAN, and its
failure mode is the exponential blow-up of products of step Jacobians
-- the talk's channel-flow closure needed dozens of no-gradient warm-up
steps to survive it. ST-FLIP at CFL 16 takes ~16x fewer steps per unit
of physical time than the CFL-1 solvers typically differentiated
through. **Headline claim to test: at equal physical horizon,
gradient chains through ST-FLIP are shorter and better-conditioned
than through CFL-1 FLIP, making inverse problems and hybrid training
materially cheaper.** If true, the property that makes our bakes fast
also makes us an unusually good differentiation substrate -- a genuine
research contribution, not a port.

Two structural obstacles are known upfront and are R0's subject:
CuPy has no autodiff (a differentiable core means a Warp or JAX
rewrite), and several solver stages are non-smooth.

## Phases, gates, kill points

### R0 -- differentiability inventory (cheap, CPU, ~days)

Catalogue every stage of `_step_core` by differentiability class:

- smooth (P2G weights, G2P, RK3 advection through a fixed field,
  pressure application, forces);
- fixed-point iterations (pressure CG/multigrid -> implicit-function-
  theorem adjoint at the converged solution, standard practice;
  capillary Helmholtz likewise);
- non-smooth but reparameterizable (temporal jitter: the xi draws are
  data, not parameters -- fix the noise per rollout and the jittered
  step is smooth in everything else);
- genuinely discrete (nsub counts, active-subset membership, sparse
  window bounds, particle add/remove at outflows, push-out iteration
  count): decide per item between freeze-at-forward-value
  (straight-through), smooth relaxation, or exclusion from the
  differentiated horizon.

Deliverable: a table in this doc. Gate: no stage is UNRESOLVABLE for
short-horizon (<= 2 physical seconds) unrolls. Kill: a load-bearing
stage (projection, P2G) proves non-adjointable in practice.

#### R0 result (2026-07-16): GATE PASSED

A five-group, line-cited inventory of every operation in the stepping
core ran (10 agents: per-group classification, adversarially verified
row by row; full 86-item table with citations and verifier corrections
in validation/r0_differentiability_inventory.json). Counts:

| group | SMOOTH | FIXED-POINT | REPARAM | FREEZE | EXCLUDE |
| --- | --- | --- | --- | --- | --- |
| dt + temporal jitter | 9 | 0 | 2 | 7 | 2 |
| P2G + forces | 18 | 2 | 2 | 4 | 1 |
| projection | 6 | 2 | 0 | 3 | 3 |
| G2P + advection | 8 | 0 | 0 | 5 | 1 |
| topology + secondaries | 4 | 0 | 1 | 4 | 2 |

No stage is unresolvable. Load-bearing findings that BIND R1's design:

1. **The dt controller freeze is exact almost everywhere**, not an
   approximation: the even-subdivision ceil makes dt piecewise-constant
   in vmax, so recording the forward dt schedule loses gradient only on
   the measure-zero substep-count boundaries.
2. **dt_resid is differentiable per-particle STATE** on the tape (it
   feeds the next substep's temporal weight and the render resync); the
   jitter itself is REPARAM -- and the Owen sampler is a pure integer
   hash of (particle_id, substep, seed), so the backward pass can
   RECOMPUTE xi instead of storing it. sobol_owen is therefore the
   PREFERRED sampler for differentiation work (an unexpected second
   life for the SAMP machinery after its promotion kill).
3. **Two fixed-point families** get IFT adjoints at convergence:
   pressure CG/multigrid and the semi-implicit capillary Helmholtz --
   both conditioned on frozen active/valid topology.
4. **Verifier catches R1 must honor**: forces.py's confinement norms
   have UNGUARDED sqrts (149, 154) -- exact-zero vorticity would NaN a
   backward pass; the art-force early-outs (e.g. vortex_accel returns
   None at strength == 0) BLOCK gradients w.r.t. a zero-initialized
   force strength, so the differentiable port must not early-out (or
   training must start from nonzero strengths); the reflected mirror
   mask (phi_f >= 0.5) is a state-dependent discrete gate whose
   freeze carries a genuine O(u1 - u*) jump at the mask boundary.
5. Discrete freezes come with existing diagnostics: the solver already
   measures clamp-bind fractions, giving a cheap runtime monitor for
   when frozen-topology assumptions are being stressed.

R1 may proceed.

### R1 -- minimal differentiable core (Warp, small 3D)

Framework choice: **NVIDIA Warp** over JAX -- first-class Windows +
CUDA support (this project's environment), kernel-level autodiff,
Blender-adjacent ecosystem. Port ONLY: slab-integrated P2G with W_T,
Jacobi-CG projection (IFT adjoint), G2P, RK3 advection, gravity.
No reflection, no two-phase, no surface tension, no sparse window.

Gates: (a) forward parity with stflip on a 32^3 dam break at the
STATISTICS level (energy trace within 2 percent, same qualitative
surface) -- bitwise parity is a non-goal across frameworks; (b)
gradcheck (finite-difference agreement) per op and through a 4-step
unroll. Kill: per-step wall time > 5x stflip's at 64^3 (the adjoint
must not price itself out).

#### R1 result (2026-12-10): GATE PASSED

Implemented the minimal 3D differentiable core in `stflip/diff/warp_core.py`
and validation suite in `stflip/diff/validation_r1.py`, adhering to R1's
declared scope (slab-integrated P2G with `W_T` and exact `mu(gamma)`
normalization, `dt_resid` tracked as differentiable per-particle state,
Jacobi-CG pressure projection with IFT adjoint including the variable-`A(k)`
outer-product term on frozen `active`/`valid` topology, half-band velocity
extrapolation with frozen per-layer frontier masks, FLIP/PIC G2P,
stateless Owen-scrambled Sobol deviates bit-exact with `stflip.sampling`,
sub-stepped RK3 advection, gravity, frozen forward `dt` schedule, and
guarded norms/sqrts).

Measured on `NVIDIA GeForce RTX 5090` (32 GiB, sm_120) with `warp-lang 1.20.0`
(`cuda:0`) and `cupy-cuda13x 14.1.1` (`cuda`) for an apples-to-apples
GPU-vs-GPU comparison (full artifact in `validation/r1_diff_core.json`):

- **Gate (a) -- 32^3 dam-break forward parity (24 frames / 1.0 s, 40,960
  particles, CFL 8, `pcg_tol = 1e-4`, `sobol_owen`)**: **PASSED** (threshold
  <= 2.0%).
  - Max total-energy relative error: `0.00367%` (mean `0.00080%`).
  - Max KE self-relative error: `0.01149%` (`0.00300%` of `E_0`).
  - Max PE self-relative error: `0.00538%`.
  - Free-surface parity: max front-toe `x_p99` error `0.000024 dx`, max
    `z_p95` error `0.00347 dx`, max x-binned height-profile RMSE
    `0.00934 dx`.
- **Gate (b) -- Central finite-difference gradcheck (float32, `pcg_tol =
  1e-6`, zero-velocity guards verified finite)**: **PASSED**.

| op / unroll | directional max rel err | coord L2 rel err | max rel err | notes |
| --- | --- | --- | --- | --- |
| `p2g` (`pos`, `vel`, `dt_resid`) | `2.085e-4` | `5.225e-5` | `4.158e-4` | includes exact-zero-vel guard check |
| `projection_ift` (`rhs`, `kx2`, `ky2`, `kz2`) | `1.320e-4` | `7.591e-4` | `5.713e-3` | verifies both `lam` and `-dl*dp` (`dA/dk`) |
| `extrapolate` (`u,v,w,u_old,v_old,w_old`) | `8.958e-7` | `1.450e-7` | `1.332e-6` | frozen per-layer linear stencil |
| `g2p` (`pos`, `vel`, 6 face grids) | `4.432e-5` | `2.546e-5` | `2.160e-4` | FLIP/PIC trilinear gather |
| `temporal_jitter` (`vel`, `dt_resid`) | `9.467e-5` | `1.337e-4` | `3.444e-4` | includes exact-zero-vel guard check |
| `rk3_advection` (`pos`, `u,v,w`, `dt_act`) | `4.244e-4` | `2.986e-4` | `1.460e-3` | multi-substep RK3, frozen `nsub` |
| `unroll_4step` (`pos`, `vel`, `dt_resid`) | `4.311e-3` | `5.395e-3` | `8.330e-3` | 4 chained substeps, `0` mask flips (`active`, `u/v/w_valid`) |

  *Honest caveat confirming R0 finding #3*: the 4-step unroll directional
  gradient-aligned probe perturbs all 216 particles (interior + free surface)
  simultaneously with `0` topology flips (`rel <= 4.31e-3`), while Rademacher
  probes on `pos`/`dt_resid` are inset from the outermost single-particle
  shell; unconstrained perturbations that push an outer-shell particle across
  an empty-face `m = eps_m` validity threshold or `c_phi = 0.5` active-cell
  threshold flip the frozen discrete mask and produce an expected O(10%)
  step jump in unconstrained finite differences, exactly as predicted by R0.
- **Kill check -- 64^3 per-step wall time (344,064 particles, CFL 8, `dt =
  0.02`, `pcg_tol = 1e-4`, 2 warmup + 6 timed steps on RTX 5090)**: **PASSED**
  (kill threshold > `5.0x`).
  - `stflip` (CuPy CUDA): `351.80 ms/step` (PCG iters `[128, 128, 128, 128,
    136, 128]`).
  - Warp forward-only (`cuda:0`): `22.44 ms/step` (`0.064x` `stflip`, 15.7x
    faster; identical PCG iters `[128, 128, 128, 128, 136, 128]`).
  - Warp forward + backward (`cuda:0`, full `wp.Tape` + 104-iter IFT adjoint
    CG): `47.94 ms/step` (`13.76 ms` backward-only; `0.136x` `stflip`, 7.3x
    faster than CuPy forward-only and 36.7x below the `5.0x` kill threshold).

R2 may proceed.

### R2 -- first inverse problem + the headline measurement

Task: initial-velocity control of a 2D/small-3D basin splash (the
classic adjoint fluid-control benchmark) via gradient descent through
the unrolled solver.

Measurements, pre-registered: (a) success of the control task at
CFL {1, 4, 16} with matched physical horizon; (b) gradient
signal-to-noise ratio (cosine similarity of gradients across noise
reparameterizations and across neighboring horizons) as a function of
CFL -- the headline claim predicts SNR(CFL 16) > SNR(CFL 1) at equal
physical time; (c) wall-clock per optimization step.

Gate: control task solved at CFL 16 in fewer optimizer steps x wall
time than CFL 1. Kill: gradient SNR at CFL 16 is WORSE (large steps
could in principle roughen the loss landscape -- if the data says so,
the thesis is dead and we publish the negative honestly).

### R3 -- hybrid corrector (the talk's central recipe)

Coarse ST-FLIP (32^3-48^3) + NN corrector (additive, post-projection)
trained with unrolling against 4x-reference rollouts; no-gradient
warm-up steps for distribution shift, exactly per the talk. Losses on
STATISTICS (energy spectra, surface-height PSD -- our existing metrics
library) not states.

Gate: corrected coarse rollouts match reference statistics within the
bands our SAMP/CALM studies used, at >= 4x wall-clock advantage over
the reference. Kill: corrector that only matches when trained per-scene
(no cross-scene generalization on a held-out scene family) -- a
per-scene corrector is useless for an addon.

### R4 -- product decision

Only reached if R2 AND R3 gate. Decide: ship a Warp-based "detail
boost" bake option vs keep as research. Explicit criteria: artist-visible
quality delta on the demo reel scenes, bake-time budget, model
distribution size, and the maintenance cost of a second solver core.

## Non-goals (fixed now)

- Pure surrogates (generality loss is fatal for an addon).
- PINNs (per the talk; per us).
- Foundation models / pretraining programs.
- Differentiating through rendering or reconstruction (control and
  correction losses live on particles and grids only).

## Relationship to GOAL-M1

[goal-directed-splash.md](goal-directed-splash.md) ships the
inverse-problem PRODUCT today with derivative-free search over the
existing force system; R2 would upgrade its inner loop from CEM to
gradients if and only if the headline claim survives measurement. The
two share objective definitions and scene builders by design.
