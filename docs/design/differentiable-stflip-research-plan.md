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

#### R2 result (2026-12-10): KILL TRIGGERED AT CFL 16 (HEADLINE THESIS REFUTED; CFL 4 SWEET SPOT MEASURED)

Implemented the pre-registered 3D basin-splash initial-velocity inverse-control
benchmark and CFL `{1, 4, 16}` telemetry harness in
`stflip/diff/validation_r2.py` on the R1 Warp differentiable core
(`stflip/diff/warp_core.py`, `NVIDIA GeForce RTX 5090`, `cuda:0`,
`warp-lang 1.20.0`; full raw and summary artifact in
`validation/r2_cfl_control.json`).

**Setup:** `32 x 16 x 32` 3D basin (`dx = 1/32`, `32,768` particles in a
`0.25 m` pool, `ppc = 8`, `flip_blend = 0.98`, `pcg_tol = 1e-4`,
`sobol_owen` temporal jitter), `18` continuous initial-velocity parameters
(`6` smooth 3D Gaussian impulse stations), physical horizon `T = 0.48 s`,
differentiable terminal objective on render-resynced positions
(`advect_rk3(..., dt_resid)` per R0 finding #2) + velocities combining
splash centroid, smooth LogSumExp crest height (`beta = 5`), soft elevated
catch-zone mass, and specific kinetic energy.  Optimized with Adam
(`lr = 0.35`, `beta1 = 0.9`, `beta2 = 0.999`, `grad_clip_norm = 50.0`,
`theta_clip = [-8, 8]`, `35` iterations) across `3` independent Owen jitter
seeds (`0, 1, 2`); gradient SNR measured across `5` Owen jitter seeds
(`0..4`, `10` pairs) and neighboring horizons `T +/- 0.02 s`.

- **(a) & (d) Inverse-control convergence & wall-clock cost (`T = 0.48 s`, 3 Owen seeds, 35 Adam iters):**

| CFL target | mean steps (realized CFL) | L0 -> L_best (reduction) | CFL-1 ref transfer loss | 90% solved seeds (iters / wall time) | ms / iter | 35-iter wall | `|g|` med / max (`max/med`) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **CFL 1** | `87.9` (`0.97`, max `1.45`) | `1.3380 -> 0.0608` (`95.5%`) | `0.0608 +/- 0.0121` | `3/3` (`24.0` it / `43.56 s`) | `1837.0 ms` | `64.29 s` | `0.0794` / `0.348` (`3.05x`) |
| **CFL 4** | `16.0` (`3.52`, max `6.71`) | `1.3861 -> 0.0618` (`95.5%`) | `0.0528 +/- 0.0060` | `3/3` (`27.3` it / `11.00 s`) | `417.4 ms` | `14.61 s` | `0.0994` / `0.607` (`4.34x`) |
| **CFL 16** | `4.2` (`12.93`, max `46.51`) | `1.4102 -> 0.8209` (`41.7%`) | `0.7897 +/- 0.3555` | `0/3` (not reached) | `187.4 ms` | `6.56 s` | `0.5278` / `6.05e8` (`2.49e8x`) |

- **(b) Gradient SNR (pairwise cosine similarity & vector SNR across 5 Owen seeds and neighboring horizons `T = 0.46, 0.48, 0.50 s`):**

| metric | CFL 1 | CFL 4 | CFL 16 |
| --- | --- | --- | --- |
| `theta_0` fixed-schedule seed cos (vec SNR) | `0.9924` (`8.85`) | `0.9967` (`18.59`) | `0.1694` (`0.57`) |
| `theta_0` adaptive-schedule seed cos (vec SNR) | `0.9902` (`9.99`) | `0.9499` (`4.59`) | `0.0259` (`0.47`) |
| `theta_mid` fixed-schedule seed cos (vec SNR) | `0.9978` (`21.95`) | `0.9964` (`16.74`) | `0.1507` (`0.66`) |
| `theta_0` neighboring-horizon cos (`dT = 0.02 s`) | `0.9861` | `0.9943` | `0.2279` |

- **(b2) Horizon-scaling sweep (`T in {0.32, 0.48, 0.80, 1.12} s`, matched fixed `16:4:1` step ratios, 5 Owen seeds at `theta_0`):**

| horizon `T` (steps 1/4/16) | CFL 1 cos (`|g|`) | CFL 4 cos (`|g|`) | CFL 16 cos (`|g|`) |
| --- | --- | --- | --- |
| `0.32 s` (`32 / 8 / 2`) | `0.9988` (`0.0606`) | `0.9979` (`0.0651`) | `0.9855` (`0.0976`) |
| `0.48 s` (`48 / 12 / 3`) | `0.9924` (`0.0511`) | `0.9967` (`0.0671`) | `0.1698` (`0.1688`) |
| `0.80 s` (`80 / 20 / 5`) | `0.9694` (`0.0636`) | `0.7950` (`0.0498`) | `-0.0019` (`2.88`) |
| `1.12 s` (`112 / 28 / 7`) | `0.9341` (`0.0702`) | `0.6017` (`0.0394`) | `0.0125` (`782.4`, max `2882.7`) |

- **(c) Topology-flip & conditioning diagnostics (`T = 0.48 s`, fixed `48 / 12 / 3` steps, perturbation `||dtheta|| = 0.05`):**
  - Perturbation `active`-cell flip fraction (mean / max): CFL 1 `0.36% / 0.76%`, CFL 4 `0.39% / 0.80%`, CFL 16 `0.56% / 1.21%`.
  - Cross-seed `active`-cell difference at final step (seed 0 vs 1): CFL 1 `0.25%`, CFL 4 `1.06%` (`4.2x`), CFL 16 `4.65%` (`18.3x`).
  - Step-to-step temporal `active`-cell churn within a rollout: CFL 1 `0.99%`, CFL 4 `3.82%`, CFL 16 `27.24%` (`27.5x`).
  - During optimization (`35` iters x `3` seeds), CFL 1 and CFL 4 required `0%` gradient clipping (`|g|` stayed `<= 0.61`), while CFL 16 suffered `6.05e8` gradient blow-up spikes (`2.86%` clipped).

- **Honest verdict & root-cause diagnosis:**
  1. **Pre-registered CFL 16 headline thesis is REFUTED (Kill triggered).**
     At CFL 16, gradient SNR is strictly WORSE than CFL 1 on every single metric
     (`0.026`–`0.228` vs `0.986`–`0.998` at `T = 0.48 s`, collapsing to
     `cos ~ 0` with `> 10,000x` gradient blow-up by `T = 1.12 s`), and the
     control task fails (`0/3` seeds reach 80% or 90% reduction; CFL-1 transfer
     loss `0.7897` is `13.0x` worse than CFL 1's `0.0608`).  The failure
     mechanism is structural, not an AD bug (verified against central finite
     differences): (i) Owen temporal jitter displacement scales as
     `O(gamma * xi * dt)`, scrambling free-surface topology `18.3x` more across
     seeds at CFL 16; (ii) large macro-steps do NOT shorten the inner RK3
     advection Jacobian chain (`cfl_local = 1.0` still chains `~16-32` RK3
     substeps through a frozen extrapolated velocity field, amplifying shear
     and wall-impact sensitivity); and (iii) `27.2%` of active cells turn over
     per step, invalidating the frozen-topology linear neighborhood at
     optimizer step scales.  Meanwhile, CFL-1 FLIP did not exhibit Jacobian
     blow-up over `T <= 1.12 s` (`112` steps, `|g| = 0.05-0.07`,
     `cos >= 0.934`).
  2. **Measured CFL 4 sweet spot (honest secondary finding).**  Moderate
     large-step differentiation at **CFL 4** solved the identical 3D control
     problem on `3/3` seeds (`95.5%` reduction, CFL-1 reference transfer loss
     `0.0528` vs CFL 1's `0.0608`) in **`11.00 s` vs `43.56 s` (`3.96x` faster
     wall-clock to 90% convergence, `4.40x` faster per iteration)** with
     `0.95`–`0.997` gradient cosine SNR and zero gradient clipping at
     `T = 0.48 s` (before jitter-driven SNR decay appears past `T >= 0.80 s`).
  3. **Governance consequence:** Per the pre-registered kill rule, **R3 is
     HOLD / NOT FUNDED under the original CFL-16 thesis.**  Any future
     re-opening of R3 must explicitly re-scope around the measured `CFL ~ 4`
     differentiation envelope (up to `~0.5 s` unroll windows) and justify its
     `~4x` speedup against the maintenance cost of a second solver core.

### R3 -- hybrid corrector (the talk's central recipe)

*Re-scoping authorization (2026-12-10):* Following R2's CFL-16 kill and
secondary measurement of the **CFL 4** differentiation sweet spot (`cos =
0.95-0.997` and `4.4x` per-step speedup over CFL 1 up to `T ~ 0.48 s`), R3 is
explicitly re-scoped from the refuted CFL-16 regime to **coarse ST-FLIP at CFL
4** with `T = 0.40-0.48 s` unroll windows, tested against a `2x` finer linear
(`8x` particle-count) CFL-1 reference under a strict cross-scene
generalization split.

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

#### R3 result (2026-12-10): PARTIAL (POSITIVE CROSS-SCENE GENERALIZATION, BELOW TARGET BAND)

Implemented the re-scoped CFL-4 hybrid coarse ST-FLIP + post-projection 3D
neural corrector and multi-seed validation harness in
`stflip/diff/r3_corrector.py` natively in NVIDIA Warp (`NVIDIA GeForce RTX
5090`, `cuda:0`, `warp-lang 1.20.0`; full raw and summary artifact in
`validation/r3_hybrid_corrector.json`).

**Setup:**
- **Coarse solver:** `32 x 16 x 32` (`dx = 1/32`, `30,720`–`37,376` particles,
  `ppc = 8`, `pcg_tol = 1e-4`, `sobol_owen`) at **CFL 4**.
- **Fine reference:** `64 x 32 x 64` (`dx = 1/64`, `2x` linear / `8x`
  particle-count finer: `245,760`–`299,008` particles) at **CFL 1** over `16`
  frames (`frame_dt = 0.04 s`, `T = 0.64 s`), producing resolution-independent
  **statistics targets** (specific KE & PE curves, directional KE, x-binned
  free-surface height profile & PSD via `stflip.metrics.particle_height_map`,
  vertical velocity energy `KE_z`, vertical-elevation KE & `v_z^2` profiles,
  and 1D horizontal KE wavenumber spectrum).
- **Additive post-projection 3D neural corrector (`PostProjectionCorrector3D`):**
  Compact 3-layer `3x3x3` Conv3D network in pure Warp (`8` local normalized
  physical features `[uc, vc, wc, du, dv, dw, c_phi, p_norm]` -> `H = 12` ->
  `H = 12` residual -> `3` face-averaged velocity corrections bounded by
  `dt * max_accel * tanh(raw)` with `max_accel = 10.0 m/s^2`) applied
  post-projection on active interior fluid faces before extrapolation / G2P /
  RK3. Enforces exact `Z2 x Z2` horizontal reflection equivariance (respecting
  Navier-Stokes symmetry under vertical gravity), zero output bias (no
  constant anti-gravity offset), and strict **zero-initialized final layer**
  (verified epoch-0 identity max KE diff `1.08e-7`).
  - **Model footprint:** `7,479` raw float32 tensor entries (`1,869`
    independent `Z2 x Z2`-equivariant DOFs), `29.2 KB` raw float32 (`27.3 KB`
    compressed `.npz`, zero PyTorch dependency).
- **Training protocol (3 independent training seeds `{0, 1, 2}`, no seed
  cherry-picking, checkpoint selected strictly by lowest Train Family A loss):**
  `24` Adam epochs (`lr = 2.5e-3 -> 2e-4` cosine, `weight_decay = 1e-3`,
  `grad_clip_norm = 5.0`, `~69.4 s/seed` on RTX 5090) alternating two CFL-4
  unroll windows inside R2's proven envelope: `(warmup=0, unroll=10 frames /
  0.40 s)` and `(warmup=4 detached corrector frames / 0.16 s, unroll=12 frames
  / 0.48 s)`.
- **Strict Cross-Scene Generalization Split:**
  - **Train Family A (2 scenes):** `left_dam_break`, `center_column_drop`.
  - **Strictly Held-Out Family B (3 unseen scenes):** `shifted_dam_break`
    (wider/lower right-to-left dam break), `two_sided_slosh` (asymmetric twin
    columns colliding head-on), `elevated_drop` (off-center high-altitude drop
    into a shallow pool).

- **(a) Split-level statistics errors vs. `64 x 32 x 64` CFL-1 fine reference (3-seed mean across all 16 frames):**

| metric | Train A uncorr -> corr (red %) | Held-Out B uncorr -> corr (red %) |
| --- | --- | --- |
| **Composite statistics error** | `7.26% -> 5.81%` (**`-20.1% +/- 2.8%`**) | `11.45% -> 9.17%` (**`-19.9% +/- 1.0%`**) |
| Specific KE rel L2 (`max rel`) | `4.63% -> 4.96%` (`-7.2%`; max `6.55% -> 5.96%`) | `6.99% -> 6.08%` (**`-13.1%`**; max `8.06% -> 7.24%`) |
| Specific PE rel L2 | `3.95% -> 2.22%` (**`-43.7%`**) | `3.78% -> 2.75%` (**`-27.1%`**) |
| Total energy `E = KE + PE` rel L2 | `3.89% -> 2.06%` (**`-47.1%`**) | `3.48% -> 2.37%` (**`-32.0%`**) |
| x-binned surface height `Hx` rel L2 (`RMSE`) | `6.69% -> 5.31%` (**`-20.6%`**, `0.65 -> 0.52 dx`) | `10.91% -> 9.11%` (**`-16.5%`**, `1.08 -> 0.90 dx`) |
| Surface-height PSD rel L2 | `8.51% -> 7.60%` (**`-10.7%`**) | `10.95% -> 10.71%` (`-2.2%`) |
| Vertical velocity energy `KE_z` rel L2 | `10.73% -> 7.01%` (**`-34.7%`**) | `13.91% -> 10.37%` (**`-25.4%`**) |
| Vertical elevation KE profile rel L2 | `14.34% -> 10.87%` (**`-24.2%`**) | `35.32% -> 24.02%` (**`-32.0%`**) |
| Vertical `v_z^2` elevation profile rel L2 | `28.92% -> 18.89%` (**`-34.7%`**) | `48.40% -> 33.79%` (**`-30.2%`**) |
| 1D horizontal KE wavenumber spectrum | `13.67% -> 8.43%` (**`-38.4%`**) | `15.57% -> 12.96%` (**`-16.7%`**) |

- **(b) Per-scene breakdown & steady-state wall-clock speedup (back-to-back warm RTX 5090 timing, 3-seed mean +/- std):**

| scene (split) | fine / uncorr / corr (`ms/f`) | speedup vs fine | seeds improved | composite uncorr -> corr (red %) | KE uncorr -> corr | PE uncorr -> corr | Hx uncorr -> corr |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `left_dam_break` (train) | `276.2 / 31.5 / 38.6` | **`7.18x`** | `3/3` | `8.01% -> 6.14 +/- 0.33%` (`-23.3%`) | `4.55% -> 4.52%` | `2.71% -> 1.82%` | `9.17% -> 6.01%` |
| `center_column_drop` (train) | `153.1 / 18.2 / 22.2` | **`7.05x`** | `3/3` | `6.52% -> 5.47 +/- 0.11%` (`-16.1%`) | `4.70% -> 5.40%` | `5.19% -> 2.63%` | `4.21% -> 4.62%` |
| `shifted_dam_break` (held-out) | `249.2 / 31.5 / 32.1` | **`7.73x`** | `3/3` | `7.93% -> 6.88 +/- 0.28%` (`-13.2%`) | `5.76% -> 4.48%` | `2.36% -> 1.72%` | `7.10% -> 6.65%` |
| `two_sided_slosh` (held-out) | `318.8 / 28.4 / 32.6` | **`10.00x`** | `3/3` | `16.18% -> 12.59 +/- 0.39%` (`-22.2%`) | `8.68% -> 6.51%` | `3.36% -> 2.57%` | `13.24% -> 11.19%` |
| `elevated_drop` (held-out) | `218.5 / 24.4 / 24.4` | **`8.95x`** | `3/3` | `10.24% -> 8.03 +/- 0.60%` (`-21.6%`) | `6.53% -> 7.24%` | `5.60% -> 3.96%` | `12.40% -> 9.48%` |
| **Overall mean (min)** | `243.2 / 26.8 / 30.0` | **`8.18x` (`7.05x`)** | `15/15` | train `-20.1%` / held-out `-19.9%` | — | — | — |

- **Honest verdict & scientific diagnosis:**
  1. **Wall-clock gate (`>= 4.0x`) PASSED cleanly:** `coarse (32x16x32, CFL 4) +
     corrector` runs **`8.18x` faster** than `fine (64x32x64, CFL 1)` on average
     (`7.05x` minimum across all 5 scenes), with only `+5.9%` mean per-frame
     corrector overhead on held-out scenes (`+1.4%` per substep; `+23.2%` on
     train primarily from adaptive-CFL substep-count shifts) and a `27.3 KB`
     model footprint.
  2. **Cross-scene generalization Kill criterion SURVIVED:** The corrector is
     genuinely NOT a per-scene memorizer. Across `3/3` independent training
     seeds, held-out composite statistics error dropped **`-19.9% +/- 1.0%`**
     (virtually identical to Train Family A's `-20.1% +/- 2.8%`), improving all
     `3/3` unseen scenes (`9/9` held-out scene-seed pairs) and all `13/13`
     aggregate held-out metrics. Exact `Z2 x Z2` equivariance, zero output bias,
     and conservative acceleration bounding (`max_accel = 10.0 m/s^2`,
     `weight_decay = 1e-3`) were load-bearing: an earlier unbounded-strength
     diagnostic (`max_accel = 25.0 m/s^2`) suffered occasional out-of-distribution
     energy injection on `two_sided_slosh` head-on wave collisions (`KE 8.7% ->
     26.7%`).
  3. **Target accuracy band MISSED -> Honest `PARTIAL` verdict:** Despite real
     zero-gap cross-scene generalization at `8.18x` speedup, the corrected coarse
     solver does NOT reach the SAMP/CALM `<= 2%` energy band or the
     pre-registered `>= 25%` held-out composite / `>= 30%` held-out KE
     reduction gate (`KE` remains `6.08%` held-out and regresses slightly on
     drop-impact scenes `center_column_drop` `4.70% -> 5.40%` and
     `elevated_drop` `6.53% -> 7.24%`; held-out height PSD drops only `-2.2%`,
     with `shifted_dam_break` and `two_sided_slosh` PSD slightly worse).
  4. **Governance consequence for R4:** Under the plan's gating rule, **R4 does
     NOT auto-proceed to productization.** R3 demonstrates that CFL-4
     solver-in-the-loop hybrid correction in pure Warp is viable, tiny
     (`27.3 KB`), fast (`8.18x`), and genuinely generalizes across unseen 3D
     free-surface geometries — but a `~20%` statistics error reduction (still
     `~6%` KE and `~9%` height-profile error) does not yet clear the
     quality-delta bar needed to justify maintaining a second Warp solver core
     in the Blender addon. Re-opening R4 requires a larger training-scene
     distribution and stronger inductive bias (e.g., divergence-free curl-potential
     corrections or coupled surface-reconstruction refinement) that pushes
     held-out KE/height errors into the `<= 2-3%` band without sacrificing the
     `>= 4x` speedup.

#### R3.5 result (2026-12-10): KILL TRIGGERED (2-STAGE PRE+POST OVERFITS DISSIPATIVE TRAIN BANK; OOD ENERGY INJECTION ON HEAD-ON COLLISIONS; R4 REMAINS HELD)

Implemented and evaluated Phase R3.5 in `stflip/diff/r3_5_multiscale.py`
(keeping `stflip/diff/r3_corrector.py` untouched so R3 stays bit-for-bit
reproducible; full raw and summary artifact in
`validation/r3_5_multiscale_corrector.json`, measured on `NVIDIA GeForce RTX
5090`, `cuda:0`, `warp-lang 1.20.0`).

**Upgrades tested vs. R3:**
- **2-stage (pre-projection + post-projection) multi-scale `Z2 x Z2`-equivariant
  corrector (`TwoStageMultiScaleCorrector3D`, pure Warp, zero PyTorch):**
  - Stage 1 (`pre`): applied to P2G velocities before
    `apply_gravity_and_build_ppe` -> `pressure_solve_ift` -> `apply_pressure`,
    so injected subgrid momentum/curl is Helmholtz-projected onto the exact
    divergence-free manifold and trained via exact IFT adjoints. Uses `13`
    local physical features (`uc, vc, wc, c_phi, div(u), omega_x, omega_y,
    omega_z, |omega|, |u|, grad(c_phi)` with guarded norms and exact `Z2 x Z2`
    parities).
  - Stage 2 (`post`): applied post-projection using `16` features (`uc, vc, wc,
    du, dv, dw, c_phi, p_norm, omega, |omega|, |u|, grad(c_phi)`).
  - Both stages use a 3-layer dilated `(1, 2, 1)` `3x3x3` Conv3D backbone
    (`9x9x9` receptive field, zero output bias, strictly zero-initialized final
    layers; verified epoch-0 identity max KE diff `<= 3.05e-7`).
- **Richer 4-scene Train Family A+:** `left_dam_break`, `center_column_drop`,
  `tall_pillar_collapse` (free-standing 3D pillar radial collapse), and
  `corner_wave` (3D diagonal corner block over shallow pool).
- **Strictly Held-Out Family B (100% identical to R3):** `shifted_dam_break`,
  `two_sided_slosh`, `elevated_drop`, evaluated with R3's exact metrics and
  pre-registered gate across `3` independent training seeds (`0, 1, 2`;
  checkpoint selected strictly by lowest Train A+ loss, zero held-out peeking).
- **Explicit KE + 32-bin surface-height PSD loss rebalancing** across two
  3-seed configurations (both reported transparently without cherry-picking):
  - **R3.5a (unconstrained `H = 12`):** `19,170` raw params (`4,791`
    equivariant DOFs, `70.2 KB` compressed `.npz`), `max_accel_pre = 10.0`,
    `max_accel_post = 6.0`, `wd = 1e-3`, `w_ke = 24, w_pe = 14, w_hx = 10,
    w_hx_psd = 9`, `26` epochs (`~169.6 s/seed`).
  - **R3.5b (R3-budget-matched `H = 8` + explicit `E = KE + PE` conservation):**
    `11,054` raw params (`2,762` equivariant DOFs, `41.0 KB` compressed `.npz`),
    `max_accel_pre = 6.0`, `max_accel_post = 4.0` (total `10.0 m/s^2` matching
    R3), `wd = 3e-3`, `w_total_e = 20, w_ke = 12, w_pe = 6, w_hx = 8,
    w_hx_psd = 6`, `24` epochs (`~147.5 s/seed`).

- **(a) Direct R3 vs. R3.5 comparison on strictly identical Held-Out Family B (3-seed mean across all 16 frames, uncorrected baseline identical):**

| metric | Uncorr B | **R3** (1-stage, 2 train, `27.3 KB`) | **R3.5a** (2-stage `H=12`, 4 train, `70.2 KB`) | **R3.5b** (2-stage `H=8` + E-cons, 4 train, `41.0 KB`) |
| --- | --- | --- | --- | --- |
| **Pre-registered verdict** | — | **PARTIAL** | **KILL** | **KILL** |
| **Speedup vs fine mean (min)** | `9.11x` | **`8.18x` (`7.05x`)** | **`8.29x` (`6.68x`)** | **`8.40x` (`6.10x`)** |
| **Train composite reduction** | — | `-20.1% +/- 2.8%` | **`-33.1%`** | **`-29.6% +/- 2.7%`** |
| **Held-Out composite error (red %)** | `11.45%` | **`9.17%` (`-19.9% +/- 1.0%`)** | `11.47%` (`+0.2% +/- 4.7%` worse) | `10.48%` (`-8.5% +/- 4.1%`) |
| **Held-Out scenes improved** | — | **`3/3`** (`9/9` seed-scenes) | `2/3` (`6/9`) | `2/3` (`6/9`) |
| **Held-Out KE rel L2 (red %)** | `6.99%` | **`6.08%` (`-13.1%`)** | `10.86%` (`+55.4%` worse) | `8.52%` (`+21.9%` worse) |
| **Held-Out PE rel L2 (red %)** | `3.78%` | `2.75%` (`-27.1%`) | `3.31%` (`-12.5%`) | **`2.54%` (`-32.6%`)** |
| **Held-Out Total E rel L2** | `3.48%` | **`2.37%` (`-32.0%`)** | `4.14%` (`+19.0%` worse) | `3.17%` (`-8.9%`) |
| **Held-Out Hx rel L2 (red %)** | `10.91%` | **`9.11%` (`-16.5%`)** | `10.17%` (`-6.8%`) | `9.56%` (`-12.4%`) |
| **Held-Out Hx PSD rel L2 (red %)** | `10.95%` | `10.71%` (`-2.2%`) | **`8.13%` (`-25.8%`)** | **`8.48%` (`-22.6%`)** |

- **(b) Per-scene Held-Out Family B breakdown (3-seed mean: composite / KE / Hx PSD):**

| held-out scene | Uncorr (`comp / KE / PSD`) | **R3** (`comp / KE / PSD`) | **R3.5a** (`comp / KE / PSD`) | **R3.5b** (`comp / KE / PSD`) |
| --- | --- | --- | --- | --- |
| `shifted_dam_break` | `7.93% / 5.76% / 8.00%` | `6.88% / 4.48% / 9.44%` | **`6.30% / 3.84% / 5.58%`** (`-20.6% / -33.4% / -30.3%`) | `7.12% / 6.63% / 6.31%` (`-10.2% / +15.1% / -21.1%`) |
| `elevated_drop` | `10.24% / 6.53% / 13.22%` | `8.03% / 7.24% / 9.46%` | `7.17% / 5.19% / 7.73%` (`-30.0% / -20.4% / -41.5%`) | **`7.01% / 4.02% / 9.25%`** (`-31.5% / -38.4% / -30.1%`) |
| `two_sided_slosh` | `16.18% / 8.68% / 11.63%` | **`12.59% / 6.51% / 13.23%`** (`-22.2%`) | `20.94% / 23.57% / 11.08%` (`+29.4%` worse, `0/3`) | `17.30% / 14.91% / 9.88%` (`+7.0%` worse, `0/3`) |

- **Honest verdict & root-cause diagnosis:**
  1. **Wall-clock gate (`>= 4.0x`) PASSED easily:** Even with two full dilated
     3D ConvNet stages (`pre` + `post`), R3.5 runs **`8.40x` faster** (`6.10x`
     min, `+8.5%` held-out substep overhead; R3.5a `8.29x` / `6.68x` min) than
     `64 x 32 x 64` CFL-1 reference in a `41–70 KB` `.npz` footprint.
  2. **Real targeted wins on PSD and collapse/drop geometries:** Upgrading to
     multi-scale `(1, 2, 1)` convolutions + 32-bin height PSD loss cut held-out
     surface-height PSD error by **`-22.6%` to `-25.8%`** (an order-of-magnitude
     gain over R3's `-2.2%`, improving all `3/3` held-out scenes) and pushed
     `elevated_drop` (`-31.5%` composite, `-38.4%` KE, `-63.9%` PE) and
     `shifted_dam_break` (R3.5a: `-20.6%` composite, `-33.4%` KE, `-30.3%` PSD)
     dramatically beyond R3.
  3. **Structural OOD failure on `two_sided_slosh` -> Honest `KILL` verdict:**
     Despite strong training fit (`-29.6%` to `-33.1%` on Train A+, with train
     KE reduced `-35.3%`), **both** R3.5a and R3.5b regressed on `0/3` seeds on
     the head-on wave-collision scene `two_sided_slosh` (R3.5a KE `8.68% ->
     23.57%`; R3.5b KE `8.68% -> 14.91%`), dragging held-out composite
     reduction to `+0.2%` worse (R3.5a) and `-8.5%` (R3.5b) — well below both
     R3's `-19.9%` and the `>= 25%` pass / `>= 10%` partial thresholds.
     Frame-by-frame energy curves pinpoint the exact physical mechanism: all `4`
     Train Family A+ scenes are *under-energetic* in coarse CFL-4 ST-FLIP
     (`KE_coarse < KE_ref` due to single-front numerical diffusion), whereas
     `two_sided_slosh` is *over-energetic* at its `t = 0.24–0.32 s` head-on
     collision (`KE_coarse = 1.109 > KE_ref = 1.034`). Seeing extreme negative
     `div(u)` and `|omega|` at the head-on impact, the pre-projection corrector
     injects `+0.19 J/kg` (`+8.5%` net mechanical energy creation in a single
     frame `t = 0.24 -> 0.28 s`), permanently inflating both KE and PE. Even
     cutting capacity to `H = 8`, capping total acceleration at R3's `10.0
     m/s^2`, tripling weight decay, and adding `w_total_e = 20` reduced but did
     NOT eliminate this OOD energy injection.
  4. **Governance consequence for R4:** **R4 productization REMAINS HELD / NOT
     UNLOCKED.** R3 (`-19.9%` held-out composite with zero generalization gap
     at `27.3 KB`) remains the strongest generalizing corrector tested so far,
     and R3.5 proves that unconstrained pre-projection momentum forcing +
     higher capacity overfits the sign of coarse-solver energy error rather
     than unlocking the `<= 2–3%` accuracy band. Any future revisit must use
     **strictly energy-non-creating inductive bias** (e.g., skew-symmetric /
     curl-potential corrections `du = curl(psi)` or passive-dissipation-gated
     subgrid stress) combined with a training bank explicitly spanning both
     dissipative collapses and over-energetic wave collisions.

#### R3.6 result (2026-12-10): KILL TRIGGERED (STRICTLY ENERGY-NON-CREATING GYROSCOPIC CORRECTOR STILL AMPLIFIES COLLISIONS VIA PRE-PPE->FLIP COUPLING AND STARVES DAM-BREAK RECOVERY; DECISIVE R4 KILL)

Implemented and evaluated Phase R3.6 in `stflip/diff/r3_6_conservative.py`
(keeping `stflip/diff/r3_corrector.py` and `stflip/diff/r3_5_multiscale.py`
100% untouched so all prior artifacts remain bit-for-bit reproducible; full raw
and summary artifact in `validation/r3_6_conservative_corrector.json`, measured
on `NVIDIA GeForce RTX 5090`, `cuda:0`, `warp-lang 1.20.0`).

**Upgrades tested vs. R3 / R3.5:**
- **Strictly energy-non-creating 2-stage (`pre` + `post`) multi-scale
  `Z2 x Z2`-equivariant corrector (`ConservativeGyroCorrector3D`, pure Warp,
  zero PyTorch):**
  - Each dilated `(1, 2, 1)` `3x3x3` Conv3D stage (`H = 8`, `9x9x9` receptive
    field, `11,488` raw float32 params / `2,872` independent equivariant DOFs,
    `41.5 KB` compressed `.npz`) predicts a **3-component axial rotation vector
    `Omega(x)`** (exact `Z2 x Z2` pseudovector parities `(+,-), (-,+), (-,-)`,
    output biases strictly masked to zero) and a **non-negative scalar damping
    rate `gamma(x) >= 0`** (true scalar `(+,+)` via `_nonneg_tanh`, zero-init
    threshold bias).
  - Instantaneous cell acceleration `a_corr = Omega x u_c - gamma * u_c`
    satisfies `u_c · a_corr = -gamma * |u_c|^2 <= 0` identically everywhere.
  - Discrete-time finite-`dt` update uses the exact orthogonal **Cayley
    rotation** (`r = 0.5 * dt * Omega`, `|u_rot|^2 == |u_c|^2` identically) +
    implicit passive damping `1 / (1 + dt * gamma)`, mapped onto active
    interior MAC faces via the exact adjoint `M P^T` of `u_c = P M u_face`,
    guaranteeing `0.5 * ||u_face_new||^2 <= 0.5 * ||u_face||^2` on every
    substep for arbitrary weights (empirically verified **`max_stage_rel_mac_dke
    == 0.00e+00`** across every substep of every scene and every seed; verified
    epoch-0 identity max KE diff `2.63e-7`).
- **Balanced 4-scene Train Family A-bal** spanning BOTH dissipative collapses
  and over-energetic collisions (all distinct from Held-Out Family B):
  `left_dam_break` (under-energetic, mean `KE_c - KE_r = -0.039`),
  `center_column_drop` (`-0.010`), `symmetric_pool_collision` (wet-bed
  symmetric twin-wall collision, `-0.027`), and `cross_basin_slosh` (oblique 3D
  corner collision, **over-energetic** up to `+0.115`, mean `+0.032`).
- **Strictly Held-Out Family B (100% identical to R3 & R3.5):**
  `shifted_dam_break`, `two_sided_slosh`, `elevated_drop`, evaluated across `3`
  independent seeds (`0, 1, 2`, `24` epochs, `~146.6 s/seed`; checkpoint
  selected strictly by lowest Train A-bal loss, zero held-out peeking).

- **(a) Side-by-side R3 vs. R3.5 vs. R3.6 comparison on strictly identical Held-Out Family B (3-seed mean across all 16 frames):**

| metric | Uncorr B | **R3** (1-stage post, 2 train, `27.3 KB`) | **R3.5a** (2-stage `H=12`, 4 train, `70.2 KB`) | **R3.5b** (2-stage `H=8` + E-cons, 4 train, `41.0 KB`) | **R3.6** (2-stage gyro+damp `H=8`, 4 bal train, `41.5 KB`) |
| --- | --- | --- | --- | --- | --- |
| **Pre-registered verdict** | — | **PARTIAL** | **KILL** | **KILL** | **KILL** |
| **Speedup vs fine mean (min)** | `9.64x` | **`8.18x` (`7.05x`)** | `8.29x` (`6.68x`) | `8.40x` (`6.10x`) | **`8.26x` (`6.50x`)** |
| **Train composite reduction** | — | `-20.1% +/- 2.8%` | **`-33.1%`** | `-29.6% +/- 2.7%` | `-11.3% +/- 1.9%` |
| **Held-Out composite error (red %)** | `11.45%` | **`9.17%` (`-19.9% +/- 1.0%`)** | `11.47%` (`+0.2% +/- 4.7%` worse) | `10.48%` (`-8.5% +/- 4.1%`) | `13.74%` (`+20.0% +/- 3.6%` worse) |
| **Held-Out scenes improved** | — | **`3/3`** (`9/9` seed-scenes) | `2/3` (`6/9`) | `2/3` (`6/9`) | `1/3` (`5/9`) |
| **Held-Out KE rel L2 (red %)** | `6.99%` | **`6.08%` (`-13.1%`)** | `10.86%` (`+55.4%` worse) | `8.52%` (`+21.9%` worse) | `13.16%` (`+88.3%` worse) |
| **Held-Out PE rel L2 (red %)** | `3.78%` | `2.75%` (`-27.1%`) | `3.31%` (`-12.5%`) | **`2.54%` (`-32.6%`)** | `4.77%` (`+26.5%` worse) |
| **Held-Out Total E rel L2** | `3.48%` | **`2.37%` (`-32.0%`)** | `4.14%` (`+19.0%` worse) | `3.17%` (`-8.9%`) | `5.52%` (`+58.6%` worse) |
| **Held-Out Hx rel L2 (red %)** | `10.91%` | **`9.11%` (`-16.5%`)** | `10.17%` (`-6.8%`) | `9.56%` (`-12.4%`) | `11.39%` (`+4.4%` worse) |
| **Held-Out Hx PSD rel L2 (red %)** | `10.95%` | `10.71%` (`-2.2%`) | **`8.13%` (`-25.8%`)** | `8.48%` (`-22.6%`) | `12.32%` (`+12.5%` worse) |

- **(b) Per-scene Held-Out Family B breakdown (3-seed mean: composite / KE / Hx PSD):**

| held-out scene | Uncorr (`comp / KE / PSD`) | **R3** (`comp / KE / PSD`) | **R3.5b** (`comp / KE / PSD`) | **R3.6** (`comp / KE / PSD`) |
| --- | --- | --- | --- | --- |
| `shifted_dam_break` | `7.93% / 5.76% / 8.00%` | **`6.88% / 4.48% / 9.44%`** (`-13.2%`) | `7.12% / 6.63% / 6.31%` (`-10.2%`) | `7.98% / 5.89% / 8.13%` (`+0.6%` worse, `2/3`) |
| `elevated_drop` | `10.24% / 6.53% / 13.22%` | `8.03% / 7.24% / 9.46%` (`-21.6%`) | **`7.01% / 4.02% / 9.25%`** (`-31.5%`) | `8.33% / 5.17% / 12.68%` (`-18.6% / -20.7% / -4.1%`, `3/3`) |
| `two_sided_slosh` | `16.18% / 8.68% / 11.63%` | **`12.59% / 6.51% / 13.23%`** (`-22.2%`, `3/3`) | `17.30% / 14.91% / 9.88%` (`+7.0%` worse, `0/3`) | `24.91% / 28.42% / 16.17%` (`+54.0%` worse, `0/3`) |

- **Honest verdict & decisive physical root-cause diagnosis:**
  1. **Wall-clock gate (`>= 4.0x`) and exact MAC energy non-creation BOTH
     verified:** R3.6 runs **`8.26x` faster** (`6.50x` min, `+11.2%` held-out
     substep overhead, `41.5 KB` `.npz`) than `64 x 32 x 64` CFL-1 reference,
     and **every single corrector stage across all 7 scenes x 3 seeds obeyed
     `max_stage_rel_mac_dke == 0.00e+00`** (strictly zero grid kinetic energy
     creation).
  2. **Two fundamental physical mechanisms kill R3.6 cleanly:**
     - **Mechanism 1 — Coupled `Pre-Stage -> PPE -> FLIP G2P` energy
       amplification on `two_sided_slosh`:** Even though neither neural stage
       ever created a single bit of MAC grid KE (`max_stage_rel_mac_dke ==
       0.00e+00`), `two_sided_slosh` total mechanical energy STILL spiked by
       **`+0.165 J/kg` at `t = 0.28 s` and `+0.191 J/kg` at `t = 0.32 s`**
       (`E: 2.457 -> 2.813 J/kg`, exceeding initial `E_0 = 2.735 J/kg`; mean
       max single-frame `dE = +0.199 J/kg` vs fine ref `-0.0015 J/kg` and
       uncorrected coarse CFL-4 `+0.106 J/kg`). Substep-level tracing reveals
       the exact FLIP mechanism: in a head-on wave collision, opposing particle
       streams (`+v`, `-v`) average to small P2G velocity `u_old ~ 0` while
       carrying large opposing particle speeds. Rotating velocity *pre-projection*
       alters `div(u_pre)`, creating extra compressive divergence in the
       pressure Poisson solve (`rhs`), which produces a larger upward pressure
       impulse `w_proj - w_old`. Because pressure projection is energy-non-increasing
       only on the *grid* velocity `u_pre` (NOT on the FLIP particle update
       `v_p^{new} = alpha * (v_p^{old} + u_corr - u_old) + (1 - alpha) * u_corr`,
       where `u_old` is the unrotated slab-averaged P2G velocity), the coupled
       `Pre-Stage -> PPE -> FLIP G2P` loop amplifies BOTH particle KE and PE
       simultaneously (`KE 8.68% -> 28.42%`, `PE 3.36% -> 10.10%`, `0/3` seeds).
     - **Mechanism 2 — Hard energy non-creation starves dissipative dam-break
       recovery:** Removing positive work from the corrector cut training
       composite reduction from `-29.6%/-33.1%` (R3.5) and `-20.1%` (R3) down
       to only **`-11.3%`** (`left_dam_break` regressed `8.01% -> 8.15%`, `1/3`
       seeds; held-out `shifted_dam_break` fell to `7.93% -> 7.98%`, `+0.6%`
       worse). Coarse CFL-4 ST-FLIP's dominant error on single-front collapses
       is genuine numerical KE dissipation that pure gyroscopic rotation +
       passive damping cannot restore.
  3. **FINAL DECISIVE GOVERNANCE VERDICT FOR R4 — KILL / DO NOT PRODUCTIZE:**
     Across three systematic, multi-seed, strictly held-out iterations
     (R3 post-only additive -> R3.5 2-stage multi-scale pre+post -> R3.6
     strictly energy-non-creating Cayley gyroscopic + passive damping +
     balanced collision training), **no neural corrector cleared the
     pre-registered R3 accuracy gate** (`>= 25%` held-out composite reduction
     and `<= 3%` KE or `>= 30%` KE reduction on `3/3` unseen scenes):
     - R3 (`-19.9%` held-out composite, `6.08%` KE, `27.3 KB`, `8.18x`) remains
       the best-generalizing corrector tested, confirming that post-only
       bounded corrections generalize cleanly without collision instability —
       but its `~20%` statistics delta is far short of artist-visible `<= 2–3%`
       fine-grid parity.
     - Both pre-projection extensions (R3.5 and R3.6) expose an inherent
       trade-off in CFL-4 FLIP: unconstrained pre-projection forcing overfits
       energy-error sign and blows up OOD collisions, while strictly
       energy-non-creating gyroscopic forcing STILL triggers `Pre-PPE -> FLIP`
       collision amplification while sacrificing dam-break recovery.
     - **Decision:** **R4 ("detail boost" Warp neural corrector) is CLOSED /
       NOT PRODUCTIZED.** Maintaining a second NVIDIA Warp solver core in the
       Blender addon is not justified by the measured accuracy delta. The
       R1–R3.6 differentiable Warp core, tests, and validation artifacts remain
       preserved in `stflip/diff/` as a complete, reproducible research record
       (including R1's `7.3–15.7x` faster differentiable Warp core and R2's
       measured CFL-4 `3.96x` inverse-control speedup).

### R4 -- product decision

Status (2026-12-10): **CLOSED — DO NOT SHIP.** Neither the original R2 CFL-16
headline thesis (KILL) nor the re-scoped CFL-4 R3 / R3.5 / R3.6 hybrid neural
corrector line (best: R3 PARTIAL at `-19.9%` held-out composite / `6.08%` KE;
R3.5 and R3.6 KILL) cleared the productization gate. Keep the Warp
differentiable core in `stflip/diff/` strictly as an optional research module
rather than productizing a second solver core in the Blender addon.

Original criteria (for the record): Only reached if R2 AND R3 gate. Decide:
ship a Warp-based "detail boost" bake option vs keep as research. Explicit
criteria: artist-visible quality delta on the demo reel scenes, bake-time
budget, model distribution size, and the maintenance cost of a second solver
core.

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
