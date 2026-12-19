"""Implicit viscosity (Stam-style decoupled Laplacian diffusion).

ST-FLIP's whole point is very large time steps, so viscosity must be solved
*implicitly* — an explicit update u += dt*nu*lap(u) is stable only for
dt < dx^2/(6*nu), which collapses the time step for thick fluids and would
forfeit the method's advantage.  Instead we solve the unconditionally stable
backward-Euler diffusion per velocity component on its MAC face grid,

    (I - dt * nu * L) u^{n+1} = u*,

where L is the 6-point Laplacian and nu is the kinematic viscosity (dx^2/s).
Fully-blocked solid faces are Dirichlet (no-slip: held at the solid velocity);
domain and free-surface faces are natural (Neumann).  The operator is SPD, so
a Jacobi-preconditioned CG converges quickly.  This is the same "simple
viscosity" model production Blender tools expose as a thickness slider; it uses
the decoupled Laplacian rather than the full div(mu(grad u + grad u^T)) stress,
which is the standard graphics approximation.

Array-module agnostic (NumPy or CuPy); no cupy.linalg (plain reductions only).
"""

from __future__ import annotations

import math


def _laplacian(xp, p):
    """6-point Laplacian sum_nb (p_nb - p_i); missing neighbours contribute 0."""
    lap = xp.zeros_like(p)
    lap[:-1] += p[1:] - p[:-1]
    lap[1:] += p[:-1] - p[1:]
    lap[:, :-1] += p[:, 1:] - p[:, :-1]
    lap[:, 1:] += p[:, :-1] - p[:, 1:]
    lap[:, :, :-1] += p[:, :, 1:] - p[:, :, :-1]
    lap[:, :, 1:] += p[:, :, :-1] - p[:, :, 1:]
    return lap


def _neighbor_count(xp, shape):
    """In-grid neighbour count per node (6 interior, fewer on the boundary)."""
    c = xp.full(shape, 6.0, dtype=xp.float32)
    c[0] -= 1.0
    c[-1] -= 1.0
    c[:, 0] -= 1.0
    c[:, -1] -= 1.0
    c[:, :, 0] -= 1.0
    c[:, :, -1] -= 1.0
    return c


def _gated_laplacian(xp, p, ex, ey, ez):
    """6-point Laplacian with edge gates; ungated edges contribute zero flux."""
    lap = xp.zeros_like(p)
    dx = xp.where(ex, p[1:] - p[:-1], 0.0)
    lap[:-1] += dx
    lap[1:] -= dx
    dy = xp.where(ey, p[:, 1:] - p[:, :-1], 0.0)
    lap[:, :-1] += dy
    lap[:, 1:] -= dy
    dz = xp.where(ez, p[:, :, 1:] - p[:, :, :-1], 0.0)
    lap[:, :, :-1] += dz
    lap[:, :, 1:] -= dz
    return lap


def _gated_neighbor_count(xp, ex, ey, ez, shape):
    """Active neighbor count per node from gated edge masks."""
    c = xp.zeros(shape, dtype=xp.float32)
    ex_f = ex.astype(xp.float32)
    ey_f = ey.astype(xp.float32)
    ez_f = ez.astype(xp.float32)
    c[:-1] += ex_f
    c[1:] += ex_f
    c[:, :-1] += ey_f
    c[:, 1:] += ey_f
    c[:, :, :-1] += ez_f
    c[:, :, 1:] += ez_f
    return c


class ViscositySolveError(RuntimeError):
    """Implicit viscosity solve failed with a non-finite residual."""

    def __init__(self, iterations, rel_residual, tolerance):
        self.iterations = int(iterations)
        self.rel_residual = float(rel_residual)
        self.tolerance = float(tolerance)
        message = (
            "viscosity solve produced a non-finite relative residual "
            f"after {self.iterations} iterations: "
            f"{self.rel_residual:.6g}"
        )
        super().__init__(message)


def diffuse_component(xp, u, coef, fixed, fixed_value, tol=1e-5,
                      max_iter=200, check_every=8, *, valid=None):
    """Solve (I - coef*L) x = u on the active faces of one MAC component.

    ``coef = dt * nu / dx^2``.  ``fixed`` is a boolean array of Dirichlet faces
    (solids) held at ``fixed_value``.  When ``valid`` is provided, stencil
    edges touching invalid (air) faces are gated off (zero-traction free-surface
    Neumann BC) while edges to Dirichlet solid faces remain active; invalid
    non-solid faces pass through unchanged.
    """
    if coef <= 0.0:
        return u
    if isinstance(check_every, bool) or int(check_every) < 1:
        raise ValueError("check_every must be a positive integer")
    check_every = int(check_every)
    free = ~fixed
    if valid is None:
        dof = free
        # Initial guess pins the Dirichlet faces at the solid velocity so their
        # contribution enters the free-face equations through the first residual.
        x = xp.where(fixed, fixed_value, u).astype(xp.float32)
        b = xp.where(dof, u, 0.0).astype(xp.float32)

        def A(p):
            # p is zero on fixed faces; the Laplacian then treats each fixed
            # neighbour as a Dirichlet wall (it subtracts p_i, adds nothing back).
            return xp.where(dof, p - coef * _laplacian(xp, p), 0.0)

        diag = 1.0 + coef * _neighbor_count(xp, u.shape)
    else:
        dof = free & valid
        participates = valid | fixed
        ex = participates[1:] & participates[:-1]
        ey = participates[:, 1:] & participates[:, :-1]
        ez = participates[:, :, 1:] & participates[:, :, :-1]
        # Zero invalid air faces in initial guess x so only fixed Dirichlet
        # faces and active DOFs appear in the initial residual.
        x = xp.where(fixed, fixed_value, xp.where(dof, u, 0.0)).astype(
            xp.float32)
        b = xp.where(dof, u, 0.0).astype(xp.float32)

        def A(p):
            return xp.where(
                dof, p - coef * _gated_laplacian(xp, p, ex, ey, ez), 0.0)

        diag = 1.0 + coef * _gated_neighbor_count(xp, ex, ey, ez, u.shape)

    inv_diag = xp.where(dof, 1.0 / diag, 0.0)

    b_norm = math.sqrt(float((b * b).sum(dtype=xp.float64)))
    if not math.isfinite(b_norm):
        raise ViscositySolveError(0, float("nan"), tol)
    if b_norm < 1e-30:
        if not bool(xp.all(xp.isfinite(x))):
            raise ViscositySolveError(0, float("nan"), tol)
        r = xp.where(dof, b - A(x), 0.0)
        r_norm = math.sqrt(float((r * r).sum(dtype=xp.float64)))
        if not math.isfinite(r_norm):
            raise ViscositySolveError(0, float("nan"), tol)
        if r_norm < 1e-30:
            if valid is None:
                return x
            return xp.where(fixed, fixed_value, xp.where(dof, x, u)).astype(
                xp.float32)
        scale_norm = r_norm
    else:
        r = xp.where(dof, b - A(x), 0.0)
        scale_norm = b_norm

    z = inv_diag * r
    s = z.copy()
    sigma = (z * r).sum(dtype=xp.float64)
    for it in range(1, max_iter + 1):
        As = A(s)
        sAs = (s * As).sum(dtype=xp.float64)
        ok = xp.abs(sAs) > 1e-30
        alpha = xp.where(
            ok, sigma / xp.where(ok, sAs, 1.0), 0.0).astype(xp.float32)
        x = x + alpha * s
        r = r - alpha * As
        if it % check_every == 0 or it == max_iter:
            rel = math.sqrt(float((r * r).sum(dtype=xp.float64))) / scale_norm
            if not math.isfinite(rel):
                raise ViscositySolveError(it, rel, tol)
            if rel <= tol:
                break
        z = inv_diag * r
        sigma_new = (z * r).sum(dtype=xp.float64)
        ok = xp.abs(sigma) > 1e-30
        beta = xp.where(
            ok, sigma_new / xp.where(ok, sigma, 1.0), 0.0).astype(xp.float32)
        sigma = sigma_new
        s = z + beta * s
    if valid is None:
        return x
    return xp.where(fixed, fixed_value, xp.where(dof, x, u)).astype(xp.float32)
