"""Matrix-free geometric multigrid V-cycle preconditioner for the PPE.

The pressure Poisson operator solved in :mod:`stflip.pressure` is a symmetric,
variable-coefficient 7-point Laplacian restricted to the liquid mask.  On large
grids a Jacobi-preconditioned CG needs many iterations because Jacobi only damps
high-frequency error; the low-frequency error decays slowly.  A geometric
multigrid V-cycle used as the CG preconditioner attacks every frequency band on
its own grid level, so the outer CG converges in far fewer iterations.

Everything here is matrix-free and reuses ``pressure.apply_laplacian`` /
``pressure.diagonal`` for the fine and every coarse level, so the coarse
operator is a genuine rediscretization of the same variable-coefficient stencil
rather than an assembled matrix.  No ``cupy.linalg``/cuBLAS is used (the CuPy
Windows wheels do not bundle it): only elementwise ops, strided slicing, and
plain reductions, so the same code runs on CPU (NumPy) and GPU (CuPy).

Coarsening is geometric by a factor of two per axis while ``(n + 1) // 2 >=
min_size`` along every axis; odd extents are padded on the high side by one
inactive (``solvable = False``, ``k = 0``) cell so arbitrary cropped boxes and
non-power-of-two grids receive full V-cycle hierarchies without falling back to
Jacobi.  Coarse face conductances are strictly gated to fine faces where *both*
adjacent fine cells are solvable (never short-circuiting 1-cell air gaps), and
wet-to-dry/exterior Dirichlet conductances are accumulated into per-level
``diag_extra`` so free-surface anchors stay intact across coarsening.

The V-cycle is only ever a *preconditioner*: the outer CG in :func:`solve`
checks the true residual, so the returned pressure is correct to ``tol``
regardless of how good the coarse hierarchy is.  A poor hierarchy costs
iterations, never accuracy.

Using the V-cycle as a CG preconditioner (rather than a standalone solver) also
makes it robust to the severe ill-conditioning of the two-phase variable-density
PPE, where the face coefficient ``k = dt*alpha/rho`` jumps by the density ratio
``rho_l/rho_g`` (~800 for water/air) across the interface.  A purely geometric
coarse operator leaves a few slow modes at such coefficient jumps, but the
Krylov acceleration mops them up: measured iteration counts stay grid-independent
(~16-24) up to 800:1 and 10000:1 ratios with sharp harmonic interface barriers,
while Jacobi-PCG grows with both resolution and contrast.  See
``tests/test_multigrid.py`` for the regression guard on this property.
"""

from __future__ import annotations

import math

from . import pressure


def _coarsen_faces(xp, k, axis, ncx, ncy, ncz):
    """Coarsen one MAC face-coefficient array by a factor of two per axis.

    ``k`` holds face coefficients normal to ``axis`` with one extra sample along
    that axis.  A coarse face at coarse plane ``p`` sits on fine plane ``2 p`` and
    spans a 2x2 patch of fine faces in the two tangential directions; its
    coefficient is ``mean(4 fine) / 4`` (parallel-conductance average times the
    ``(h / H)**2`` spacing rescale).
    """
    if axis == 0:
        faces = k[0::2, :, :]                      # (ncx+1, 2*ncy, 2*ncz)
        blocks = faces.reshape(ncx + 1, ncy, 2, ncz, 2)
        return blocks.sum(axis=(2, 4)) / 16.0
    if axis == 1:
        faces = k[:, 0::2, :]                       # (2*ncx, ncy+1, 2*ncz)
        blocks = faces.reshape(ncx, 2, ncy + 1, ncz, 2)
        return blocks.sum(axis=(1, 4)) / 16.0
    faces = k[:, :, 0::2]                           # (2*ncx, 2*ncy, ncz+1)
    blocks = faces.reshape(ncx, 2, ncy, 2, ncz + 1)
    return blocks.sum(axis=(1, 3)) / 16.0


def _coarsen_mask(xp, solvable, ncx, ncy, ncz):
    """A coarse cell is active if any of its eight fine children is solvable."""
    blocks = solvable.reshape(ncx, 2, ncy, 2, ncz, 2)
    return blocks.any(axis=(1, 3, 5))


def _restrict(xp, r, ncx, ncy, ncz):
    """Full-weighting restriction: mean of the eight fine children per cell."""
    nx, ny, nz = r.shape
    fx, fy, fz = 2 * ncx, 2 * ncy, 2 * ncz
    if (nx, ny, nz) != (fx, fy, fz):
        padded = xp.zeros((fx, fy, fz), dtype=r.dtype)
        padded[:nx, :ny, :nz] = r
        r = padded
    blocks = r.reshape(ncx, 2, ncy, 2, ncz, 2)
    return blocks.sum(axis=(1, 3, 5)) / 8.0


def _prolong(xp, e, nfx, nfy, nfz):
    """Piecewise-constant prolongation: copy each coarse value to 8 children."""
    ncx, ncy, ncz = e.shape
    out = xp.empty((2 * ncx, 2 * ncy, 2 * ncz), dtype=e.dtype)
    out[0::2, 0::2, 0::2] = e
    out[1::2, 0::2, 0::2] = e
    out[0::2, 1::2, 0::2] = e
    out[1::2, 1::2, 0::2] = e
    out[0::2, 0::2, 1::2] = e
    out[1::2, 0::2, 1::2] = e
    out[0::2, 1::2, 1::2] = e
    out[1::2, 1::2, 1::2] = e
    if (nfx, nfy, nfz) != out.shape:
        return out[:nfx, :nfy, :nfz]
    return out


class _Level:
    __slots__ = (
        "diag_extra", "inv_diag", "kx", "ky", "kz", "shape", "solvable",
    )

    def __init__(self, xp, kx, ky, kz, solvable, diag_extra=None):
        self.kx = kx
        self.ky = ky
        self.kz = kz
        self.diag_extra = diag_extra
        diag = pressure.diagonal(xp, kx, ky, kz, solvable)
        if diag_extra is not None:
            diag = diag + diag_extra * solvable
        self.solvable = solvable & (diag > 0.0)
        self.inv_diag = xp.where(
            self.solvable, 1.0 / xp.maximum(diag, 1e-30), 0.0)
        self.shape = solvable.shape


def _apply_level(xp, level, p):
    ap = pressure.apply_laplacian(
        xp, p, level.kx, level.ky, level.kz, level.solvable)
    if level.diag_extra is not None:
        ap = ap + level.diag_extra * p * level.solvable
    return ap


def build_hierarchy(xp, kx, ky, kz, solvable, *, min_size=4, max_levels=8):
    """Build coarse levels by factor-two geometric coarsening.

    Returns a list ``[fine, ..., coarsest]``.  Odd dimensions are padded by one
    inactive (``solvable = False``, ``k = 0``) cell on the high side during
    coarsening so arbitrary cropped boxes receive full V-cycle hierarchies.
    Coarsening stops when ``(n + 1) // 2 < min_size`` along any axis or at
    ``max_levels``.
    """
    levels = [_Level(xp, kx, ky, kz, solvable)]
    while len(levels) < max_levels:
        top = levels[-1]
        nx, ny, nz = top.shape
        ncx, ncy, ncz = (nx + 1) // 2, (ny + 1) // 2, (nz + 1) // 2
        if ncx < min_size or ncy < min_size or ncz < min_size:
            break

        # Total fine diagonal before gating wet-to-wet interior faces.
        d_full = pressure.diagonal(
            xp, top.kx, top.ky, top.kz, top.solvable)
        if top.diag_extra is not None:
            d_full = d_full + top.diag_extra * top.solvable

        # Gate interior conductances strictly to faces where BOTH adjacent
        # fine cells are solvable, never short-circuiting 1-cell air gaps.
        ikx = xp.zeros_like(top.kx)
        iky = xp.zeros_like(top.ky)
        ikz = xp.zeros_like(top.kz)
        ikx[1:-1, :, :] = (
            top.kx[1:-1, :, :] * (top.solvable[1:, :, :] & top.solvable[:-1, :, :]))
        iky[:, 1:-1, :] = (
            top.ky[:, 1:-1, :] * (top.solvable[:, 1:, :] & top.solvable[:, :-1, :]))
        ikz[:, :, 1:-1] = (
            top.kz[:, :, 1:-1] * (top.solvable[:, :, 1:] & top.solvable[:, :, :-1]))

        # Fine wet-to-dry and exterior Dirichlet conductances move to the
        # coarse level's diagonal so free-surface anchors survive coarsening.
        d_ww = (
            ikx[1:, :, :] + ikx[:-1, :, :]
            + iky[:, 1:, :] + iky[:, :-1, :]
            + ikz[:, :, 1:] + ikz[:, :, :-1]
        ) * top.solvable
        d_dir = xp.maximum(d_full - d_ww, 0.0) * top.solvable
        solv_p = top.solvable

        fx, fy, fz = 2 * ncx, 2 * ncy, 2 * ncz
        if (nx, ny, nz) != (fx, fy, fz):
            ikx_p = xp.zeros((fx + 1, fy, fz), dtype=ikx.dtype)
            ikx_p[:nx + 1, :ny, :nz] = ikx
            iky_p = xp.zeros((fx, fy + 1, fz), dtype=iky.dtype)
            iky_p[:nx, :ny + 1, :nz] = iky
            ikz_p = xp.zeros((fx, fy, fz + 1), dtype=ikz.dtype)
            ikz_p[:nx, :ny, :nz + 1] = ikz
            solv_pad = xp.zeros((fx, fy, fz), dtype=bool)
            solv_pad[:nx, :ny, :nz] = solv_p
            d_dir_p = xp.zeros((fx, fy, fz), dtype=d_dir.dtype)
            d_dir_p[:nx, :ny, :nz] = d_dir
            ikx, iky, ikz, solv_p, d_dir = (
                ikx_p, iky_p, ikz_p, solv_pad, d_dir_p)

        ckx = _coarsen_faces(xp, ikx, 0, ncx, ncy, ncz)
        cky = _coarsen_faces(xp, iky, 1, ncx, ncy, ncz)
        ckz = _coarsen_faces(xp, ikz, 2, ncx, ncy, ncz)
        cmask = _coarsen_mask(xp, solv_p, ncx, ncy, ncz)
        cdiag_extra = _restrict(xp, d_dir, ncx, ncy, ncz)
        levels.append(
            _Level(xp, ckx, cky, ckz, cmask, diag_extra=cdiag_extra))
    return levels


def _smooth(xp, level, p, rhs, sweeps, omega):
    """Damped-Jacobi smoothing: p <- p + omega D^-1 (rhs - A p) on active cells."""
    if p is None:
        if sweeps <= 0:
            return xp.zeros_like(rhs)
        # Sweep 0 from zero initial guess skips apply_laplacian(0) == 0.
        p = omega * level.inv_diag * rhs
        start = 1
    else:
        start = 0
    for _ in range(start, sweeps):
        ap = _apply_level(xp, level, p)
        p = p + omega * level.inv_diag * (rhs - ap)
    return p


def vcycle(xp, levels, rhs, *, index=0, nu_pre=2, nu_post=2, nu_coarse=20,
           omega=0.8):
    """One symmetric V-cycle; returns the correction z approximating A^-1 rhs."""
    level = levels[index]
    if index == len(levels) - 1:
        # Coarsest grid: a handful of extra smoothing sweeps stands in for an
        # exact solve.  Approximate is fine for a preconditioner.
        return _smooth(xp, level, None, rhs, nu_coarse, omega)

    p = _smooth(xp, level, None, rhs, nu_pre, omega)
    residual = rhs - _apply_level(xp, level, p)
    residual = residual * level.solvable

    ncx, ncy, ncz = levels[index + 1].shape
    coarse_rhs = _restrict(xp, residual, ncx, ncy, ncz) * levels[index + 1].solvable
    coarse_e = vcycle(xp, levels, coarse_rhs, index=index + 1,
                      nu_pre=nu_pre, nu_post=nu_post, nu_coarse=nu_coarse,
                      omega=omega)

    nx, ny, nz = level.shape
    p = p + _prolong(xp, coarse_e, nx, ny, nz) * level.solvable
    p = _smooth(xp, level, p, rhs, nu_post, omega)
    return p * level.solvable


def solve(xp, rhs, kx, ky, kz, liquid, tol=1e-4, max_iter=400, check_every=8,
          *, min_size=4, max_levels=8, nu_pre=2, nu_post=2, nu_coarse=20,
          omega=0.8):
    """Multigrid-preconditioned CG.  Returns (p, iterations, rel_residual).

    Drop-in replacement for :func:`stflip.pressure.solve`: same operator, same
    convergence contract (the real residual is checked every ``check_every``
    iterations), but the preconditioner is a geometric V-cycle instead of the
    diagonal.  Falls back to the diagonal preconditioner when the grid is too
    small to coarsen at all, so tiny domains behave exactly like Jacobi-PCG.
    """
    # Skip empty regions first: solve each axis-separable component on its own
    # tight support (Phase 1.5) so the hierarchy is built over live cells only.
    # Disconnected regions are independent systems; a single connected region is
    # just the bounding-box crop. Differences vs. the full grid are at the
    # float32 rounding level.
    boxes = pressure.crop_boxes(xp, rhs, kx, ky, kz, liquid)
    if boxes is not None:
        p = xp.zeros_like(rhs)
        it_max = 0
        rel_max = 0.0
        for parts, scatter in boxes:
            sub_p, iters, rel = _solve_core(
                xp, *parts, tol=tol, max_iter=max_iter, check_every=check_every,
                min_size=min_size, max_levels=max_levels, nu_pre=nu_pre,
                nu_post=nu_post, nu_coarse=nu_coarse, omega=omega)
            p = p + scatter(sub_p)
            it_max = max(it_max, iters)
            rel_max = max(rel_max, rel)
        return p, it_max, rel_max
    return _solve_core(
        xp, rhs, kx, ky, kz, liquid, tol=tol, max_iter=max_iter,
        check_every=check_every, min_size=min_size, max_levels=max_levels,
        nu_pre=nu_pre, nu_post=nu_post, nu_coarse=nu_coarse, omega=omega)


def _coarse_has_unreached(xp, level):
    """Cheaply detect disconnected closed components on the coarsest level."""
    if not bool(level.solvable.any()):
        return False
    reached = (
        (level.diag_extra > 0.0) & level.solvable
        if level.diag_extra is not None
        else pressure._has_dirichlet_contact(
            xp, level.kx, level.ky, level.kz, level.solvable)
    )
    if not bool(reached.any()):
        return True
    ex = (level.kx[1:-1, :, :] > 0.0) & level.solvable[1:, :, :] & level.solvable[:-1, :, :]
    ey = (level.ky[:, 1:-1, :] > 0.0) & level.solvable[:, 1:, :] & level.solvable[:, :-1, :]
    ez = (level.kz[:, :, 1:-1] > 0.0) & level.solvable[:, :, 1:] & level.solvable[:, :, :-1]
    while True:
        nxt = reached.copy()
        nxt[1:, :, :] |= ex & reached[:-1, :, :]
        nxt[:-1, :, :] |= ex & reached[1:, :, :]
        nxt[:, 1:, :] |= ey & reached[:, :-1, :]
        nxt[:, :-1, :] |= ey & reached[:, 1:, :]
        nxt[:, :, 1:] |= ez & reached[:, :, :-1]
        nxt[:, :, :-1] |= ez & reached[:, :, 1:]
        if bool(xp.all(nxt == reached)):
            break
        reached = nxt
    return bool((level.solvable & (~reached)).any())


def _solve_core(xp, rhs, kx, ky, kz, liquid, tol=1e-4, max_iter=400,
                check_every=8, *, min_size=4, max_levels=8, nu_pre=2,
                nu_post=2, nu_coarse=20, omega=0.8):
    """Multigrid-preconditioned CG on the full given arrays (no cropping)."""
    diag = pressure.diagonal(xp, kx, ky, kz, liquid)
    solvable = liquid & (diag > 0.0)
    rhs = rhs * solvable
    rhs, has_dirichlet = pressure._prepare_closed_rhs(
        xp, rhs, kx, ky, kz, solvable)

    levels = build_hierarchy(
        xp, kx, ky, kz, solvable, min_size=min_size, max_levels=max_levels)
    if len(levels) == 1:
        # Nothing to coarsen: defer to the diagonal-preconditioned CG so small
        # grids keep their existing (already fast) behaviour. Use the un-cropped
        # core since these arrays are already the cropped component.
        return pressure._solve_core(
            xp, rhs, kx, ky, kz, liquid, tol=tol, max_iter=max_iter,
            check_every=check_every)

    already_projected = False
    if bool(has_dirichlet.any()) and _coarse_has_unreached(xp, levels[-1]):
        rhs, already_projected = pressure._project_closed_components(
            xp, rhs, kx, ky, kz, solvable, has_dirichlet)

    def precondition(vec):
        return vcycle(xp, levels, vec * solvable, nu_pre=nu_pre,
                      nu_post=nu_post, nu_coarse=nu_coarse, omega=omega)

    def _run_mg_cg(rhs_vec):
        p = xp.zeros_like(rhs_vec)
        r = rhs_vec.copy()
        b_norm = math.sqrt(float((r * r).sum(dtype=xp.float64)))
        if b_norm < 1e-30:
            return p, 0, 0.0

        z = precondition(r)
        s = z.copy()
        sigma = (z * r).sum(dtype=xp.float64)

        rel = 1.0
        it = 0
        for it in range(1, max_iter + 1):
            As = pressure.apply_laplacian(xp, s, kx, ky, kz, solvable)
            sAs = (s * As).sum(dtype=xp.float64)
            ok = sAs > 1e-30
            alpha = xp.where(
                ok, sigma / xp.where(ok, sAs, 1.0), 0.0).astype(p.dtype)
            p = p + alpha * s
            r = r - alpha * As
            if it % check_every == 0 or it == max_iter:
                rel = math.sqrt(float((r * r).sum(dtype=xp.float64))) / b_norm
                if rel <= tol or not math.isfinite(rel):
                    break
            z = precondition(r)
            sigma_new = (z * r).sum(dtype=xp.float64)
            ok = xp.abs(sigma) > 1e-30
            beta = xp.where(
                ok, sigma_new / xp.where(ok, sigma, 1.0), 0.0).astype(z.dtype)
            sigma = sigma_new
            s = z + beta * s

        return p * solvable, it, rel

    p, it, rel = _run_mg_cg(rhs)
    if (not already_projected
            and (not math.isfinite(rel) or rel > tol)
            and bool(solvable.any())):
        proj_rhs, changed = pressure._project_closed_components(
            xp, rhs, kx, ky, kz, solvable, has_dirichlet)
        if changed:
            p, it, rel = _run_mg_cg(proj_rhs)
    return p, it, rel
