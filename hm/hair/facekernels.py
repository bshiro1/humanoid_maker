"""Compiled helpers for face hair."""
from __future__ import annotations

import math

from numba import njit, prange


@njit(cache=True, parallel=True, fastmath=True)
def coils(P, ds, r, wl, ph, hand, ramp):
    """Wind every strand (S, K, 3) around its own middle line: radius r and length per turn wl in metres, start angle ph, hand +1 or -1.
    The coil opens over the first `ramp` metres, so roots stay where they are. ds: distance between the points of each strand."""
    K = P.shape[1]
    for i in prange(len(P)):
        if r[i] <= 0:
            continue
        nx, ny, nz = 0.0, 0.0, 0.0
        px, py, pz = P[i, 0, 0], P[i, 0, 1], P[i, 0, 2]
        c0, s0 = math.cos(ph[i]), math.sin(ph[i])
        for k in range(K):
            q = min(k + 1, K - 1)
            x, y, z = P[i, k, 0], P[i, k, 1], P[i, k, 2]
            tx, ty, tz = P[i, q, 0] - px, P[i, q, 1] - py, P[i, q, 2] - pz
            e = 1 / (math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12)
            tx, ty, tz = tx * e, ty * e, tz * e
            if k == 0:  # any side to start with
                if abs(ty) < .8:
                    nx, ny, nz = 0.0, 1.0, 0.0
                else:
                    nx, ny, nz = 1.0, 0.0, 0.0
            e = nx * tx + ny * ty + nz * tz
            nx, ny, nz = nx - e * tx, ny - e * ty, nz - e * tz
            e = 1 / (math.sqrt(nx * nx + ny * ny + nz * nz) + 1e-12)
            nx, ny, nz = nx * e, ny * e, nz * e
            bx, by, bz = ty * nz - tz * ny, tz * nx - tx * nz, tx * ny - ty * nx
            s = k * ds[i]
            g = min(s / ramp, 1.0)
            g = g * g * (3 - 2 * g) * r[i]
            a = ph[i] + hand[i] * 6.2831853 * s / wl[i]
            u, v = g * (math.cos(a) - .25 * c0), g * (math.sin(a) - .25 * s0)
            P[i, k, 0] = x + u * nx + v * bx
            P[i, k, 1] = y + u * ny + v * by
            P[i, k, 2] = z + u * nz + v * bz
            px, py, pz = x, y, z
