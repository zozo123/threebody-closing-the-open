"""Full-period mpmath reduced flow via extrapolated velocity Verlet.

Same chart and 8+64 equations as critical_manifold._flow_for_vector. Use
high_precision_reduced's invariants, not a float64 trace of the final matrix.
In the hot loop we use mpf.to_fixed(mp.prec) and unbounded Python integers:
one unit is 2**(-mp.prec), including for Phi. This avoids allocating millions
of mpf temporaries. Compare against reduced_rhs_and_jacobian in the tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import factorial, isqrt

import mpmath as mp

from .high_precision_reduced import _invariants, _norm


DPS = 55


@dataclass(frozen=True)
class Flow:
    residual: list
    alpha: mp.mpf
    beta: mp.mpf
    discriminant: mp.mpf

    @property
    def closure(self):
        return _norm(self.residual)

    def event(self, mode):
        if mode == "plus_one":
            return self.beta - 6 * self.alpha + 20
        if mode == "minus_one":
            return self.beta - 2 * self.alpha + 4
        if mode == "trace_collision":
            return self.discriminant
        raise ValueError(mode)


def _pair(x, y, bits):
    # Fixed-point form of high_precision_reduced._f_and_d.
    r2 = x * x + y * y
    inv3 = (1 << (4 * bits)) // (isqrt(r2) * r2)
    k = (3 * inv3 << (2 * bits)) // r2
    return (
        x * inv3 >> bits,
        y * inv3 >> bits,
        inv3 - (x * x * k >> (2 * bits)),
        -(x * y * k >> (2 * bits)),
        inv3 - (y * y * k >> (2 * bits)),
    )


def _accel(q, masses, bits):
    x, y, X, Y = q[:4]
    m, n, p = masses
    f = _pair(x, y, bits)
    g = _pair(X, Y, bits)
    d = _pair(X - x, Y - y, bits)
    # Position and variational accelerations; Phi rows start after q1,q2.
    out = [(n * (d[i] - g[i]) - (m + p) * f[i]) >> bits for i in (0, 1)]
    out.extend((-m * (d[i] + f[i]) - (n + p) * g[i]) >> bits for i in (0, 1))
    aa, ab, bb = [(-n * d[i] - (m + p) * f[i]) >> bits for i in (2, 3, 4)]
    ac, ad, bd = [(n * (d[i] - g[i])) >> bits for i in (2, 3, 4)]
    ca, cb, db = [(m * (d[i] - f[i])) >> bits for i in (2, 3, 4)]
    cc, cd, dd = [(-m * d[i] - (n + p) * g[i]) >> bits for i in (2, 3, 4)]
    for a, b, c, d in ((aa, ab, ac, ad), (ab, bb, ad, bd), (ca, cb, cc, cd), (cb, db, cd, dd)):
        out.extend(
            (a * q[j] + b * q[j + 8] + c * q[j + 16] + d * q[j + 24]) >> bits for j in range(4, 12)
        )
    return out


def _step(q, u, masses, interval, levels, bits):
    # Extrapolate symmetric second-order substeps at 1/n^2 to 0 using
    # Lagrange weights. delta is h times the half-step velocity. Each
    # trajectory starts from the same state and spans the same interval.
    a = _accel(q, masses, bits)
    pos = [0] * 36
    vel = [0] * 36
    for n in range(1, levels + 1):
        h = interval / n
        h1 = h.to_fixed(bits)
        h2 = (h * h).to_fixed(bits)
        delta = [(h1 * v + ((h2 * f) >> 1)) >> bits for v, f in zip(u, a, strict=True)]
        x = q
        for i in range(n):
            x = [v + d for v, d in zip(x, delta, strict=True)]
            acc = _accel(x, masses, bits)
            if i + 1 < n:
                delta = [d + ((h2 * f) >> bits) for d, f in zip(delta, acc, strict=True)]
        inv = (1 / h).to_fixed(bits)
        v = [(inv * d + ((h1 * f) >> 1)) >> bits for d, f in zip(delta, acc, strict=True)]
        weight = (2 * (-1) ** (levels - n) * n ** (2 * levels) << bits) // (
            factorial(levels - n) * factorial(levels + n)
        )
        for j in range(36):
            pos[j] += weight * x[j]
            vel[j] += weight * v[j]
    return [p >> bits for p in pos], [v >> bits for v in vel]


def flow(y, m3=1, *, levels=14, fraction="0.2") -> Flow:
    """Integrate one orbit. Caller must set the mpmath working precision."""
    if mp.mp.dps < 50:
        raise ValueError("use at least 50 decimal digits")
    x, v1, v2, t, m1, m2 = map(mp.mpf, y)
    m3 = mp.mpf(m3)
    masses = [m1, m2, m3]
    v3 = -(m1 * v1 + m2 * v2) / m3
    z0 = [x, 0, 1, 0, 0, v1 - v3, 0, v2 - v3]
    identity = [int(i == j) for i in range(8) for j in range(8)]
    bits = mp.mp.prec
    q = [mp.mpf(p).to_fixed(bits) for p in z0[:4] + identity[:32]]
    u = [mp.mpf(p).to_fixed(bits) for p in z0[4:] + identity[32:]]
    # Limit each interval by the shortest pair dynamical timescale.
    if not t > 0 or min(masses) <= 0:
        raise ValueError("nonpositive period or mass")
    fixed = [m.to_fixed(bits) for m in masses]
    for _ in range(10000):
        a, b, c, d = q[:4]
        r2 = min(a * a + b * b, c * c + d * d, (a - c) ** 2 + (b - d) ** 2)
        tau = mp.sqrt(mp.sqrt(mp.ldexp(mp.mpf(r2), -2 * bits)) ** 3 / (2 * max(masses)))
        step = min(t, mp.mpf(fraction) * tau)
        q, u = _step(q, u, fixed, step, levels, bits)
        t -= step
        if not t:
            break
    else:
        raise RuntimeError("step limit")
    z = [mp.ldexp(mp.mpf(p), -bits) for p in q[:4] + u[:4]]
    phi = [mp.ldexp(mp.mpf(p), -bits) for p in q[4:] + u[4:]]
    alpha, beta, disc, *_ = _invariants(phi)
    return Flow([a - b for a, b in zip(z, z0, strict=True)], alpha, beta, disc)


def chart(row):
    """Treat the JSON decimal coordinates as published, without binary rounding."""
    values = [row[k] for k in ("x1", "v1", "v2", "period")] + row["masses"][:2]
    return [mp.mpf(str(v)) for v in values]


def converged(y, m3, modes):
    """Require agreement in the gate quantities, not just small solve residuals."""
    coarse = flow(y, m3)
    fine = flow(y, m3, levels=16, fraction="0.18")
    errors = [abs(coarse.closure - fine.closure)]
    errors.extend(abs(coarse.event(mode) - fine.event(mode)) for mode in modes)
    if not all(mp.isfinite(err) and err < mp.mpf("1e-14") for err in errors):
        raise RuntimeError(f"unresolved flow: gate-quantity changes {errors}")
    return fine
