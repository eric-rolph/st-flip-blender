"""Continuum Surface Force (CSF) surface tension (ST-FLIP Sec 3.9).

The paper applies a standard CSF model [Brackbill et al. 1992] with interface
curvature estimated from a cubic B-spline-smoothed reconstruction of the phase
field.  We reuse the cell-centred phase field ``phi_c`` (the liquid fraction /
space-time phase accumulator that P2G already produces), smooth it with a few
separable binomial passes (a discrete cubic-B-spline approximation), and form
the body force

    F = sigma * kappa * grad(phi_s),    kappa = -div( grad(phi_s) / |grad(phi_s)| )

which the solver adds to the grid velocity as an acceleration dt * F / rho.
``grad(phi_s)`` doubles as the smeared surface delta, so F concentrates on the
diffuse interface exactly where it should.

The module is bpy-free and array-module agnostic (NumPy or CuPy).
"""

from __future__ import annotations


def _smooth1(xp, a, axis):
    """One [1 4 6 4 1]/16 binomial pass along ``axis`` with clamped edges.

    Separable binomial smoothing approximates a cubic B-spline step; repeated
    passes widen the effective interface support.
    """
    s = 6.0 * a
    s = s + 4.0 * (_shift(xp, a, axis, +1) + _shift(xp, a, axis, -1))
    s = s + 1.0 * (_shift(xp, a, axis, +2) + _shift(xp, a, axis, -2))
    return s / 16.0


def _shift(xp, a, axis, off):
    """Shift ``a`` by ``off`` along ``axis`` with edge (clamp) padding."""
    if off == 0:
        return a
    sl = [slice(None)] * a.ndim
    out = xp.empty_like(a)
    n = a.shape[axis]
    if off > 0:
        src = slice(0, max(n - off, 0))
        dst = slice(off, n)
        edge = slice(0, 1)
    else:
        src = slice(-off, n)
        dst = slice(0, n + off)
        edge = slice(n - 1, n)
    # Interior copy.
    idx_dst = list(sl)
    idx_dst[axis] = dst
    idx_src = list(sl)
    idx_src[axis] = src
    out[tuple(idx_dst)] = a[tuple(idx_src)]
    # Clamp the exposed border to the nearest edge value.
    idx_fill = list(sl)
    idx_edge = list(sl)
    idx_edge[axis] = edge
    idx_fill[axis] = slice(0, off) if off > 0 else slice(n + off, n)
    out[tuple(idx_fill)] = a[tuple(idx_edge)]
    return out


def smooth_phase(xp, phi, iters):
    """Cubic-B-spline-style smoothing of the phase field (``iters`` passes)."""
    s = phi
    for _ in range(max(int(iters), 0)):
        s = _smooth1(xp, s, 0)
        s = _smooth1(xp, s, 1)
        s = _smooth1(xp, s, 2)
    return s


def extrapolate_solid_collar(xp, phi, solid_c):
    """Extrapolate ``phi`` one cell into ``solid_c`` with zero normal gradient."""
    open_m = ~solid_c
    vf = open_m.astype(xp.float32)
    pf = phi * vf
    s = xp.zeros_like(phi, dtype=xp.float32)
    c = xp.zeros_like(phi, dtype=xp.float32)
    if phi.shape[0] > 1:
        s[:-1] += pf[1:]
        c[:-1] += vf[1:]
        s[1:] += pf[:-1]
        c[1:] += vf[:-1]
    if phi.shape[1] > 1:
        s[:, :-1] += pf[:, 1:]
        c[:, :-1] += vf[:, 1:]
        s[:, 1:] += pf[:, :-1]
        c[:, 1:] += vf[:, :-1]
    if phi.shape[2] > 1:
        s[:, :, :-1] += pf[:, :, 1:]
        c[:, :, :-1] += vf[:, :, 1:]
        s[:, :, 1:] += pf[:, :, :-1]
        c[:, :, 1:] += vf[:, :, :-1]
    collar = solid_c & (c > 0.0)
    return xp.where(collar, s / xp.maximum(c, 1.0), phi)


def _smooth1_neumann(xp, a, axis, open_face):
    """One [1 2 1]/4 pass reflecting across blocked faces (zero normal flux).

    Two passes equal [1 4 6 4 1]/16 in open regions while never reading across
    solid walls (even 1-cell baffles) or un-extrapolated solid interiors.
    """
    n = a.shape[axis]
    if n <= 1:
        return a
    sl_f = [slice(None)] * 3
    sl_f[axis] = slice(1, -1)
    f_open = open_face[tuple(sl_f)]
    sl_lo = [slice(None)] * 3
    sl_lo[axis] = slice(0, -1)
    sl_hi = [slice(None)] * 3
    sl_hi[axis] = slice(1, None)
    lo_t = tuple(sl_lo)
    hi_t = tuple(sl_hi)
    s0 = [slice(None)] * 3
    s0[axis] = slice(0, 1)
    s0_t = tuple(s0)
    sm1 = [slice(None)] * 3
    sm1[axis] = slice(n - 1, n)
    sm1_t = tuple(sm1)

    lo_v = a[lo_t]
    hi_v = a[hi_t]
    left_for_hi = xp.where(f_open, lo_v, hi_v)
    right_for_lo = xp.where(f_open, hi_v, lo_v)
    nxt = 2.0 * a
    nxt[hi_t] += left_for_hi
    nxt[s0_t] += a[s0_t]
    nxt[lo_t] += right_for_lo
    nxt[sm1_t] += a[sm1_t]
    return nxt * 0.25


def smooth_phase_solid(xp, phi_c, iters, solid_c=None, open_faces=None):
    """Smooth ``phi_c`` while decoupling solid walls (90 deg contact angle)."""
    if solid_c is None or not bool(solid_c.any()):
        return smooth_phase(xp, phi_c, iters)
    if open_faces is None:
        nx, ny, nz = solid_c.shape
        open_u = xp.zeros((nx + 1, ny, nz), dtype=bool)
        open_v = xp.zeros((nx, ny + 1, nz), dtype=bool)
        open_w = xp.zeros((nx, ny, nz + 1), dtype=bool)
        if nx > 1:
            open_u[1:-1] = ~(solid_c[1:] | solid_c[:-1])
        if ny > 1:
            open_v[:, 1:-1] = ~(solid_c[:, 1:] | solid_c[:, :-1])
        if nz > 1:
            open_w[:, :, 1:-1] = ~(solid_c[:, :, 1:] | solid_c[:, :, :-1])
        open_faces = (open_u, open_v, open_w)

    # Extrapolate into 1-cell solid collar before smoothing, then reflect at
    # blocked faces during smoothing so solid interiors never drag phi -> 0.
    s = extrapolate_solid_collar(xp, phi_c, solid_c)
    for _ in range(max(int(iters), 0)):
        for ax in (0, 1, 2):
            s = _smooth1_neumann(xp, s, ax, open_faces[ax])
            s = _smooth1_neumann(xp, s, ax, open_faces[ax])
    s = xp.where(solid_c, 0.0, s)
    return extrapolate_solid_collar(xp, s, solid_c)


def _grad_axis_neumann(xp, f, open_m, dx, axis):
    """Cell-centered derivative with zero normal gradient at solid neighbors."""
    n = f.shape[axis]
    if n <= 1:
        return xp.zeros_like(f)
    g = xp.zeros_like(f)
    if n > 2:
        sl_m = [slice(None)] * 3
        sl_p = [slice(None)] * 3
        sl_c = [slice(None)] * 3
        sl_c[axis] = slice(1, -1)
        sl_m[axis] = slice(0, -2)
        sl_p[axis] = slice(2, None)
        c_t, m_t, p_t = tuple(sl_c), tuple(sl_m), tuple(sl_p)
        fc = f[c_t]
        om = open_m[m_t]
        op = open_m[p_t]
        fm = xp.where(om, f[m_t], fc)
        fp = xp.where(op, f[p_t], fc)
        step = (om.astype(xp.float32) + op.astype(xp.float32)) * dx
        g[c_t] = xp.where(step > 0.0, (fp - fm) / xp.maximum(step, dx), 0.0)
    s0 = [slice(None)] * 3
    s1 = [slice(None)] * 3
    s0[axis] = 0
    s1[axis] = 1
    g[tuple(s0)] = xp.where(
        open_m[tuple(s1)], (f[tuple(s1)] - f[tuple(s0)]) / dx, 0.0)
    sn1 = [slice(None)] * 3
    sn2 = [slice(None)] * 3
    sn1[axis] = -1
    sn2[axis] = -2
    g[tuple(sn1)] = xp.where(
        open_m[tuple(sn2)], (f[tuple(sn1)] - f[tuple(sn2)]) / dx, 0.0)
    return xp.where(open_m, g, 0.0)


def smoothed_phase_gradient(xp, phi_c, dx, iters=2, solid_c=None,
                            open_faces=None):
    """Smoothed phase, its gradient, and the gradient magnitude.

    Shared between the explicit CSF force below and the semi-implicit
    capillary stabilizer (st_implicit), so both see the same interface
    delta function |grad phi_s|.
    """
    has_solid = solid_c is not None and bool(solid_c.any())
    if has_solid:
        phi_s = smooth_phase_solid(
            xp, phi_c, iters, solid_c=solid_c, open_faces=open_faces)
        open_m = ~solid_c
        gx = _grad_axis_neumann(xp, phi_s, open_m, dx, 0)
        gy = _grad_axis_neumann(xp, phi_s, open_m, dx, 1)
        gz = _grad_axis_neumann(xp, phi_s, open_m, dx, 2)
        mag = xp.where(open_m, xp.sqrt(gx * gx + gy * gy + gz * gz), 0.0)
    else:
        phi_s = smooth_phase(xp, phi_c, iters)
        gx, gy, gz = (
            xp.gradient(phi_s, dx, axis=ax)
            if phi_s.shape[ax] > 1 else xp.zeros_like(phi_s)
            for ax in (0, 1, 2)
        )
        mag = xp.sqrt(gx * gx + gy * gy + gz * gz)
    return phi_s, gx, gy, gz, mag


def cell_force_from_gradient(xp, gx, gy, gz, mag, dx, sigma, eps=None):
    """CSF force from a precomputed smoothed-phase gradient.

    Split out so the solver can compute ``smoothed_phase_gradient`` once
    per substep and feed BOTH the explicit predictor here and the
    semi-implicit stabilizer (st_implicit) the same interface delta.
    """
    eps_val = 1e-3 / float(dx) if eps is None else float(eps)
    mask = mag > eps_val
    safe = xp.where(mask, mag, 1.0)
    nx_ = xp.where(mask, gx / safe, 0.0)
    ny_ = xp.where(mask, gy / safe, 0.0)
    nz_ = xp.where(mask, gz / safe, 0.0)
    # kappa = -div(n_hat)
    dnx = xp.gradient(nx_, dx, axis=0) if nx_.shape[0] > 1 else xp.zeros_like(nx_)
    dny = xp.gradient(ny_, dx, axis=1) if ny_.shape[1] > 1 else xp.zeros_like(ny_)
    dnz = xp.gradient(nz_, dx, axis=2) if nz_.shape[2] > 1 else xp.zeros_like(nz_)
    kappa = -(dnx + dny + dnz)
    # Only meaningful on the diffuse interface, where |grad phi| is non-trivial.
    f = sigma * kappa
    F = xp.stack([f * gx, f * gy, f * gz], axis=-1)
    return F.astype(xp.float32)


def cell_force(xp, phi_c, dx, sigma, iters=2, eps=None):
    """Cell-centred CSF body force F = sigma * kappa * grad(phi_s).

    ``phi_c`` is the cell-centred liquid fraction in [0, 1].  Returns an
    (nx, ny, nz, 3) force-density field (units sigma / length^2).
    """
    _phi_s, gx, gy, gz, mag = smoothed_phase_gradient(xp, phi_c, dx, iters)
    return cell_force_from_gradient(xp, gx, gy, gz, mag, dx, sigma, eps)


def mac_face_force(xp, phi_c, dx, sigma, iters=2, eps=None,
                   solid_c=None, open_faces=None):
    """Balanced-force MAC-face CSF force density ``(fu, fv, fw, st_mag)``.

    Evaluates compact face-normal phase gradients ``(phi_s[i+1] - phi_s[i]) / dx``
    multiplied by face-averaged curvature ``0.5 * (kappa[i+1] + kappa[i])``
    so the CSF force lives in the exact same discrete MAC gradient space as
    pressure projection.  Solid boundary collar extrapolation enforces a neutral
    90 degree contact angle and zeros forces/deltas inside solids and on
    blocked faces.
    """
    dx_f = float(dx)
    eps_val = 1e-3 / dx_f if eps is None else float(eps)
    has_solid = solid_c is not None and bool(solid_c.any())
    phi_s, gx, gy, gz, st_mag = smoothed_phase_gradient(
        xp, phi_c, dx_f, iters, solid_c=solid_c, open_faces=open_faces)
    nx, ny, nz = phi_c.shape

    fu = xp.zeros((nx + 1, ny, nz), dtype=xp.float32)
    fv = xp.zeros((nx, ny + 1, nz), dtype=xp.float32)
    fw = xp.zeros((nx, ny, nz + 1), dtype=xp.float32)

    if open_faces is not None:
        open_u, open_v, open_w = open_faces
    elif has_solid:
        open_u = xp.zeros((nx + 1, ny, nz), dtype=bool)
        open_v = xp.zeros((nx, ny + 1, nz), dtype=bool)
        open_w = xp.zeros((nx, ny, nz + 1), dtype=bool)
        if nx > 1:
            open_u[1:-1] = ~(solid_c[1:] | solid_c[:-1])
        if ny > 1:
            open_v[:, 1:-1] = ~(solid_c[:, 1:] | solid_c[:, :-1])
        if nz > 1:
            open_w[:, :, 1:-1] = ~(solid_c[:, :, 1:] | solid_c[:, :, :-1])
    else:
        open_u = open_v = open_w = None

    kappa = xp.zeros_like(phi_s, dtype=xp.float32)
    if nx > 1:
        gxu = (phi_s[1:] - phi_s[:-1]) / dx_f
        gyu = 0.5 * (gy[1:] + gy[:-1])
        gzu = 0.5 * (gz[1:] + gz[:-1])
        mu = xp.sqrt(gxu * gxu + gyu * gyu + gzu * gzu)
        nux = xp.where(mu > eps_val, gxu / xp.maximum(mu, eps_val), 0.0)
        if open_u is not None:
            nux = xp.where(open_u[1:-1], nux, 0.0)
        kappa[:-1] -= nux / dx_f
        kappa[1:] += nux / dx_f
    if ny > 1:
        gxv = 0.5 * (gx[:, 1:] + gx[:, :-1])
        gyv = (phi_s[:, 1:] - phi_s[:, :-1]) / dx_f
        gzv = 0.5 * (gz[:, 1:] + gz[:, :-1])
        mv = xp.sqrt(gxv * gxv + gyv * gyv + gzv * gzv)
        nvy = xp.where(mv > eps_val, gyv / xp.maximum(mv, eps_val), 0.0)
        if open_v is not None:
            nvy = xp.where(open_v[:, 1:-1], nvy, 0.0)
        kappa[:, :-1] -= nvy / dx_f
        kappa[:, 1:] += nvy / dx_f
    if nz > 1:
        gxw = 0.5 * (gx[:, :, 1:] + gx[:, :, :-1])
        gyw = 0.5 * (gy[:, :, 1:] + gy[:, :, :-1])
        gzw = (phi_s[:, :, 1:] - phi_s[:, :, :-1]) / dx_f
        mw = xp.sqrt(gxw * gxw + gyw * gyw + gzw * gzw)
        nwz = xp.where(mw > eps_val, gzw / xp.maximum(mw, eps_val), 0.0)
        if open_w is not None:
            nwz = xp.where(open_w[:, :, 1:-1], nwz, 0.0)
        kappa[:, :, :-1] -= nwz / dx_f
        kappa[:, :, 1:] += nwz / dx_f

    if has_solid:
        kappa = xp.where(solid_c, 0.0, kappa)
        st_mag = xp.where(solid_c, 0.0, st_mag)

    if nx > 1:
        val_u = (
            float(sigma) * 0.5 * (kappa[1:] + kappa[:-1])
            * (phi_s[1:] - phi_s[:-1]) / dx_f)
        fu[1:-1] = xp.where(open_u[1:-1], val_u, 0.0) if open_u is not None else val_u
    if ny > 1:
        val_v = (
            float(sigma) * 0.5 * (kappa[:, 1:] + kappa[:, :-1])
            * (phi_s[:, 1:] - phi_s[:, :-1]) / dx_f)
        fv[:, 1:-1] = xp.where(open_v[:, 1:-1], val_v, 0.0) if open_v is not None else val_v
    if nz > 1:
        val_w = (
            float(sigma) * 0.5 * (kappa[:, :, 1:] + kappa[:, :, :-1])
            * (phi_s[:, :, 1:] - phi_s[:, :, :-1]) / dx_f)
        fw[:, :, 1:-1] = xp.where(open_w[:, :, 1:-1], val_w, 0.0) if open_w is not None else val_w

    return (
        fu.astype(xp.float32),
        fv.astype(xp.float32),
        fw.astype(xp.float32),
        st_mag.astype(xp.float32),
    )
