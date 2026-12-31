"""The cloth solver: positions, many small steps, one pass over all springs per step (extended position based dynamics).

Real units: metres, seconds, kg/m2, N/m (stretch) and N m (bending). The order of all operations is fixed, so a garment always
comes out the same. One thread; 5,000 points take about 0.7 ms per step."""
from __future__ import annotations

import dataclasses

import numba as nb
import numpy as np

from hm import geom, noise

from . import body as body_

G = 9.81

# weight kg/m2, stretch N/m along the weave (u across, v along the thread) and on the bias, bending N m, crumple = curvature (1/m) the cloth remembers from being worn, folded and washed
CLOTH = {
    "jersey": dict(weight=.17, stretch=(220, 320), bias=60, bend=3.5e-6, crumple=5), "heavy_jersey": dict(weight=.24, stretch=(300, 420), bias=90, bend=8e-6, crumple=4), "rib": dict(weight=.30, stretch=(45, 400), bias=60, bend=1.2e-5, crumple=1),
    "fleece": dict(weight=.33, stretch=(300, 420), bias=110, bend=3.2e-5, crumple=4), "knit": dict(weight=.40, stretch=(90, 160), bias=45, bend=3.5e-5, crumple=3), "chunky_knit": dict(weight=.65, stretch=(80, 140), bias=45, bend=1.2e-4, crumple=3),
    "poplin": dict(weight=.12, stretch=(1500, 1800), bias=45, bend=9e-6, crumple=9), "linen": dict(weight=.17, stretch=(1500, 1800), bias=45, bend=1.6e-5, crumple=16), "flannel": dict(weight=.18, stretch=(1200, 1500), bias=45, bend=1.3e-5, crumple=6), "silk": dict(weight=.07, stretch=(1200, 1500), bias=16, bend=1.2e-6, crumple=2),
    "satin": dict(weight=.12, stretch=(1200, 1500), bias=20, bend=3e-6, crumple=2), "chiffon": dict(weight=.05, stretch=(900, 1000), bias=8, bend=5e-7, crumple=1), "velvet": dict(weight=.28, stretch=(900, 1100), bias=60, bend=1.6e-5, crumple=2), "denim": dict(weight=.42, stretch=(3000, 3600), bias=220, bend=9e-5, crumple=6),
    "light_denim": dict(weight=.27, stretch=(2400, 3000), bias=140, bend=3.5e-5, crumple=7), "twill": dict(weight=.27, stretch=(2200, 2600), bias=110, bend=3e-5, crumple=6), "corduroy": dict(weight=.36, stretch=(2200, 2600), bias=110, bend=5e-5, crumple=4), "canvas": dict(weight=.38, stretch=(3000, 3600), bias=260, bend=1.1e-4, crumple=6),
    "suiting": dict(weight=.25, stretch=(1800, 2200), bias=75, bend=2.2e-5, crumple=2), "coat_wool": dict(weight=.45, stretch=(1500, 1800), bias=120, bend=1.2e-4, crumple=2), "leather": dict(weight=.75, stretch=(4000, 4000), bias=900, bend=3e-4, crumple=5), "nylon": dict(weight=.09, stretch=(1800, 1800), bias=160, bend=1.1e-5, crumple=12),
    "padded": dict(weight=.30, stretch=(1500, 1500), bias=200, bend=1.5e-4, crumple=6), "lycra": dict(weight=.20, stretch=(60, 80), bias=40, bend=3e-6, crumple=0), "stiff": dict(weight=.30, stretch=(4000, 4000), bias=900, bend=6e-4, crumple=0),
}


# ---------------------------------------------------------------- one block of steps
@nb.njit(cache=True, fastmath=True)
def _lines(X, w, I, r, a, ac, rev):
    """Springs. a: give when pulled, ac: give when pushed together (cloth buckles instead)."""
    m = len(I)
    for q in range(m):
        e = m - 1 - q if rev else q
        i, j = I[e, 0], I[e, 1]
        dx, dy, dz = X[i, 0] - X[j, 0], X[i, 1] - X[j, 1], X[i, 2] - X[j, 2]
        l = np.sqrt(dx * dx + dy * dy + dz * dz) + 1e-12
        c = l - r[e]
        s = c / (l * (w[i] + w[j] + (a[e] if c > 0 else ac[e]) + 1e-12))
        X[i, 0] -= w[i] * s * dx
        X[i, 1] -= w[i] * s * dy
        X[i, 2] -= w[i] * s * dz
        X[j, 0] += w[j] * s * dx
        X[j, 1] += w[j] * s * dy
        X[j, 2] += w[j] * s * dz


@nb.njit(cache=True, fastmath=True)
def _bends(X, w, B, g, a, k0, N, rev):
    """Three points in a row want to be straight, or curved by k0 along the surface normal."""
    m = len(B)
    for q in range(m):
        e = m - 1 - q if rev else q
        i, j, k = B[e, 0], B[e, 1], B[e, 2]
        gi, gk = g[e, 0], g[e, 1]
        gj = -(gi + gk)
        s = 1 / (w[i] * gi * gi + w[j] * gj * gj + w[k] * gk * gk + a[e])
        for d in range(3):
            c = (X[i, d] * gi + X[j, d] * gj + X[k, d] * gk - k0[e] * N[j, d]) * s
            X[i, d] -= w[i] * gi * c
            X[j, d] -= w[j] * gj * c
            X[k, d] -= w[k] * gk * c


@nb.njit(cache=True, fastmath=True)
def _touch(X, P, w, C, h, sg, mu, out):
    """Point against triangle: stay on the known side, at least h away. The approach is stopped; what is left of the overlap is taken away
    slowly (out metres per step) and gives no speed, or every overlap would pump energy into the cloth."""
    for e in range(len(C)):
        v, i, j, k = C[e]
        ax, ay, az = X[i]
        ux, uy, uz = X[j, 0] - ax, X[j, 1] - ay, X[j, 2] - az
        vx, vy, vz = X[k, 0] - ax, X[k, 1] - ay, X[k, 2] - az
        qx, qy, qz = X[v, 0] - ax, X[v, 1] - ay, X[v, 2] - az
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        l = np.sqrt(nx * nx + ny * ny + nz * nz)
        if l < 1e-14:
            continue
        nx, ny, nz = nx / l * sg[e], ny / l * sg[e], nz / l * sg[e]
        s = qx * nx + qy * ny + qz * nz
        if s >= h[e] or s < -.02:
            continue
        uu, uv, vv = ux * ux + uy * uy + uz * uz, ux * vx + uy * vy + uz * vz, vx * vx + vy * vy + vz * vz
        qu, qv = qx * ux + qy * uy + qz * uz, qx * vx + qy * vy + qz * vz
        det = uu * vv - uv * uv
        b = (vv * qu - uv * qv) / det
        c = (uu * qv - uv * qu) / det
        a = 1 - b - c
        if a < -.08 or b < -.08 or c < -.08:
            continue
        W = w[v] + a * a * w[i] + b * b * w[j] + c * c * w[k]
        if W <= 0:
            continue
        vn = ((X[v, 0] - P[v, 0]) - a * (X[i, 0] - P[i, 0]) - b * (X[j, 0] - P[j, 0]) - c * (X[k, 0] - P[k, 0])) * nx
        vn += ((X[v, 1] - P[v, 1]) - a * (X[i, 1] - P[i, 1]) - b * (X[j, 1] - P[j, 1]) - c * (X[k, 1] - P[k, 1])) * ny
        vn += ((X[v, 2] - P[v, 2]) - a * (X[i, 2] - P[i, 2]) - b * (X[j, 2] - P[j, 2]) - c * (X[k, 2] - P[k, 2])) * nz
        need = h[e] - s
        stop = min(need, max(-vn, 0.0))
        rest = min(need - stop, out)
        f, r = (stop + rest) / W, rest / W
        for d, nn in ((0, nx), (1, ny), (2, nz)):
            X[v, d] += w[v] * f * nn
            P[v, d] += w[v] * r * nn
            for t, bb in ((i, a), (j, b), (k, c)):
                X[t, d] -= w[t] * bb * f * nn
                P[t, d] -= w[t] * bb * r * nn
        # layers drag each other along
        rx = (X[v, 0] - P[v, 0]) - a * (X[i, 0] - P[i, 0]) - b * (X[j, 0] - P[j, 0]) - c * (X[k, 0] - P[k, 0])
        ry = (X[v, 1] - P[v, 1]) - a * (X[i, 1] - P[i, 1]) - b * (X[j, 1] - P[j, 1]) - c * (X[k, 1] - P[k, 1])
        rz = (X[v, 2] - P[v, 2]) - a * (X[i, 2] - P[i, 2]) - b * (X[j, 2] - P[j, 2]) - c * (X[k, 2] - P[k, 2])
        o = rx * nx + ry * ny + rz * nz
        rx, ry, rz = rx - o * nx, ry - o * ny, rz - o * nz
        t = np.sqrt(rx * rx + ry * ry + rz * rz) + 1e-15
        z = min(1.0, mu * f * W / t) / W
        X[v, 0] -= w[v] * z * rx
        X[v, 1] -= w[v] * z * ry
        X[v, 2] -= w[v] * z * rz
        for i_, bb in ((i, a), (j, b), (k, c)):
            X[i_, 0] += w[i_] * z * bb * rx
            X[i_, 1] += w[i_] * z * bb * ry
            X[i_, 2] += w[i_] * z * bb * rz


@nb.njit(cache=True, fastmath=True)
def _glue(X, w, C, B, h, a):
    """A point sewn to a spot of another layer, h above it."""
    for e in range(len(C)):
        v, i, j, k = C[e]
        p, q, r = B[e]
        ux, uy, uz = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1], X[j, 2] - X[i, 2]
        vx, vy, vz = X[k, 0] - X[i, 0], X[k, 1] - X[i, 1], X[k, 2] - X[i, 2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        l = h[e] / (np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-14)
        s = 1 / (w[v] + p * p * w[i] + q * q * w[j] + r * r * w[k] + a[e] + 1e-12)
        cx = (X[v, 0] - p * X[i, 0] - q * X[j, 0] - r * X[k, 0] - nx * l) * s
        cy = (X[v, 1] - p * X[i, 1] - q * X[j, 1] - r * X[k, 1] - ny * l) * s
        cz = (X[v, 2] - p * X[i, 2] - q * X[j, 2] - r * X[k, 2] - nz * l) * s
        for t, b in ((v, -1.0), (i, p), (j, q), (k, r)):
            X[t, 0] += w[t] * b * cx
            X[t, 1] += w[t] * b * cy
            X[t, 2] += w[t] * b * cz


@nb.njit(cache=True, fastmath=True)
def _skin(X, P, w, gap, mu, D, o, sh, phi, out):
    """Keep the cloth off the body, with friction. phi: how far the arms are lifted (radians)."""
    cp, sp = np.cos(phi), np.sin(phi)
    ax, ay = sh[3] * cp - sh[4] * sp, sh[3] * sp + sh[4] * cp
    for i in range(len(X)):
        if w[i] == 0:
            continue
        x, y, z = X[i]
        side = 1.0 if x >= 0 else -1.0
        c, s = 1.0, 0.0
        if phi != 0:
            qx, qy = x * side - sh[0], y - sh[1]
            t = (qx * ax + qy * ay + .02) / .10
            if t > 0:
                t = min(t, 1.0)
                t = t * t * (3 - 2 * t) * phi
                c, s = np.cos(t), np.sin(t)
                x = side * (sh[0] + c * qx + s * qy)
                y = sh[1] - s * qx + c * qy
        d, gx, gy, gz = body_.sample(D, o, body_.STEP, x, y, z)
        if d >= gap[i]:
            continue
        if s != 0:
            a = gx * side
            gx, gy = (c * a - s * gy) * side, s * a + c * gy
        vn = (X[i, 0] - P[i, 0]) * gx + (X[i, 1] - P[i, 1]) * gy + (X[i, 2] - P[i, 2]) * gz
        stop = min(gap[i] - d, max(-vn, 0.0))
        rest = min(gap[i] - d - stop, out)
        f = stop + rest
        X[i, 0] += f * gx
        X[i, 1] += f * gy
        X[i, 2] += f * gz
        P[i, 0] += rest * gx
        P[i, 1] += rest * gy
        P[i, 2] += rest * gz
        rx, ry, rz = X[i, 0] - P[i, 0], X[i, 1] - P[i, 1], X[i, 2] - P[i, 2]
        q = rx * gx + ry * gy + rz * gz
        rx, ry, rz = rx - q * gx, ry - q * gy, rz - q * gz
        t = np.sqrt(rx * rx + ry * ry + rz * rz) + 1e-15
        k = min(1.0, mu[i] * f / t)
        X[i, 0] -= k * rx
        X[i, 1] -= k * ry
        X[i, 2] -= k * rz


@nb.njit(cache=True, fastmath=True)
def _calm(X, P, w, I, c):
    """Inner friction: neighbours take over a share c of each other's speed. Trembling dies at once, falling is not slowed."""
    for e in range(len(I)):
        i, j = I[e, 0], I[e, 1]
        q = w[i] + w[j]
        if q == 0:
            continue
        q = c / q
        for d in range(3):
            r = ((X[i, d] - P[i, d]) - (X[j, d] - P[j, d])) * q
            X[i, d] -= w[i] * r
            X[j, d] += w[j] * r


@nb.njit(cache=True, fastmath=True)
def _normals(X, T, N):
    N[:] = 0
    for t in range(len(T)):
        i, j, k = T[t]
        ux, uy, uz = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1], X[j, 2] - X[i, 2]
        vx, vy, vz = X[k, 0] - X[i, 0], X[k, 1] - X[i, 1], X[k, 2] - X[i, 2]
        nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
        for q in (i, j, k):
            N[q, 0] += nx
            N[q, 1] += ny
            N[q, 2] += nz
    for i in range(len(N)):
        l = np.sqrt(N[i, 0] ** 2 + N[i, 1] ** 2 + N[i, 2] ** 2) + 1e-20
        N[i] /= l


@nb.njit(cache=True, fastmath=True)
def _pairs(X, T, ringp, ringi, cell, reach, rank, out, C, h, sg, thick, face, off):
    """Points close to triangles that are not their own neighbourhood. rank decides who lies outside; equal ranks keep the side they are on."""
    n, m = len(X), len(T)
    size = 1
    while size < 2 * m:
        size *= 2
    head = np.full(size, -1, np.int32)
    nxt = np.empty(m, np.int32)
    cen = np.empty((m, 3))
    for t in range(m):
        i, j, k = T[t]
        for d in range(3):
            cen[t, d] = (X[i, d] + X[j, d] + X[k, d]) / 3
        a, b, c = int(np.floor(cen[t, 0] / cell)), int(np.floor(cen[t, 1] / cell)), int(np.floor(cen[t, 2] / cell))
        q = ((a * 73856093) ^ (b * 19349663) ^ (c * 83492791)) & (size - 1)
        nxt[t] = head[q]
        head[q] = t
    stamp = np.full(n, -1, np.int32)
    r2 = cell * cell
    cnt = 0
    for v in range(n):
        if off[v]:
            continue
        x, y, z = X[v]
        fresh = True
        a, b, c = int(np.floor(x / cell)), int(np.floor(y / cell)), int(np.floor(z / cell))
        for da in range(-1, 2):
            for db in range(-1, 2):
                for dc in range(-1, 2):
                    q = (((a + da) * 73856093) ^ ((b + db) * 19349663) ^ ((c + dc) * 83492791)) & (size - 1)
                    t = head[q]
                    while t >= 0:
                        e0, e1, e2 = cen[t, 0] - x, cen[t, 1] - y, cen[t, 2] - z
                        if e0 * e0 + e1 * e1 + e2 * e2 < r2 and int(np.floor(cen[t, 0] / cell)) == a + da and int(np.floor(cen[t, 1] / cell)) == b + db and int(np.floor(cen[t, 2] / cell)) == c + dc:
                            if fresh:
                                fresh = False
                                for s in range(ringp[v], ringp[v + 1]):
                                    stamp[ringi[s]] = v
                            i, j, k = T[t]
                            if stamp[i] != v and stamp[j] != v and stamp[k] != v and not off[i]:
                                ux, uy, uz = X[j, 0] - X[i, 0], X[j, 1] - X[i, 1], X[j, 2] - X[i, 2]
                                vx, vy, vz = X[k, 0] - X[i, 0], X[k, 1] - X[i, 1], X[k, 2] - X[i, 2]
                                qx, qy, qz = x - X[i, 0], y - X[i, 1], z - X[i, 2]
                                nx, ny, nz = uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx
                                l = np.sqrt(nx * nx + ny * ny + nz * nz) + 1e-20
                                s_ = (qx * nx + qy * ny + qz * nz) / l
                                rv, rt = rank[v] // 1000, rank[i] // 1000
                                if rank[v] % 1000 and rank[v] % 1000 == rank[i] % 1000:
                                    rt = rv  # two places of one panel with different ranks: a fold of the same cloth
                                far = reach if rv == rt else 2.5 * reach
                                if abs(s_) < far:
                                    uu, uv, vv = ux * ux + uy * uy + uz * uz, ux * vx + uy * vy + uz * vz, vx * vx + vy * vy + vz * vz
                                    qu, qv = qx * ux + qy * uy + qz * uz, qx * vx + qy * vy + qz * vz
                                    det = uu * vv - uv * uv + 1e-30
                                    bb = (vv * qu - uv * qv) / det
                                    cc = (uu * qv - uv * qu) / det
                                    if bb > -.25 and cc > -.25 and 1 - bb - cc > -.25 and cnt < len(C):
                                        C[cnt, 0], C[cnt, 1], C[cnt, 2], C[cnt, 3] = v, i, j, k
                                        h[cnt] = .5 * (thick[v] + thick[i])
                                        if rv == rt:
                                            sg[cnt] = 1.0 if s_ >= 0 else -1.0
                                        else:
                                            sg[cnt] = face[i] if rv > rt else -face[i]
                                        cnt += 1
                        t = nxt[t]
    return cnt


@nb.njit(cache=True, fastmath=True)
def _steps(n, X, P, w, dt, damp, wind, seed, t0, E, Er, Ea, Ec, S, Sr, Sa, Sc, B, Bg, Ba, Bk, T, N, C, Ch, Cs, mu_c, GC, GB, Gh, Ga, gap, mu, D, o, sh, phi0, phi1, vmax, calm, out_c, out_s, turn=0):
    g = G * dt * dt
    keep = max(0.0, 1 - damp * dt)
    for s in range(n):
        phi = phi0 + (phi1 - phi0) * (s + 1) / n
        tt = t0 + s * dt
        for i in range(len(X)):
            if w[i] == 0:
                continue
            dx, dy, dz = (X[i, 0] - P[i, 0]) * keep, (X[i, 1] - P[i, 1]) * keep, (X[i, 2] - P[i, 2]) * keep
            if wind > 0:
                a = seed + 9.0 * X[i, 0] + 5.0 * X[i, 1] + 7.0 * X[i, 2]
                dx += wind * g * np.sin(a + 3.1 * tt)
                dz += wind * g * np.sin(1.7 * a + 2.3 * tt + 1.3)
                dy += .5 * wind * g * np.sin(2.3 * a - 2.9 * tt + .7)
            dy -= g
            l = np.sqrt(dx * dx + dy * dy + dz * dz)
            if l > vmax:
                dx, dy, dz = dx * vmax / l, dy * vmax / l, dz * vmax / l
            P[i] = X[i]
            X[i, 0] += dx
            X[i, 1] += dy
            X[i, 2] += dz
        rev = turn == 1 and s % 2 == 1  # turn 1: springs in turns forwards and backwards. Not used: it makes resting cloth tremble, and trembling cloth creeps
        if s % 4 == 0:
            _normals(X, T, N)
        _bends(X, w, B, Bg, Ba, Bk, N, rev)
        _lines(X, w, S, Sr, Sa, Sc, rev)
        _lines(X, w, E, Er, Ea, Ec, rev)
        if len(GC):
            _glue(X, w, GC, GB, Gh, Ga)
        _calm(X, P, w, E, calm)
        _touch(X, P, w, C, Ch, Cs, mu_c, out_c)
        _skin(X, P, w, gap, mu, D, o, sh, phi, out_s)


def order_for_cache(I, X):
    """Springs sorted from top to bottom: one pass then carries the weight of the cloth up to where it hangs."""
    y = X[I].mean(1)
    return np.lexsort((np.round(y[:, 0], 2), -np.round(y[:, 1], 3)))


@dataclasses.dataclass
class Springs:
    """What Garment.springs() hands to the solver."""

    F: np.ndarray  # quads
    mass: np.ndarray
    E: np.ndarray  # structural springs
    Er: np.ndarray
    Ek: np.ndarray  # N/m
    S: np.ndarray  # bias springs
    Sr: np.ndarray
    Sk: np.ndarray
    B: np.ndarray  # triples of points in a row
    Bl: np.ndarray  # their two lengths
    Bw: np.ndarray  # width of cloth that bends there
    Bk: np.ndarray  # N m
    K0: np.ndarray  # remembered curvature 1/m
    gap: np.ndarray
    mu: np.ndarray
    rank: np.ndarray  # rank * 1000 + number of the panel when only a part of it has a rank, see _pairs
    face: np.ndarray
    thick: np.ndarray
    glue: tuple | None = None
    pinned: np.ndarray | None = None


def across(D, o, top):
    """The field of the body with the room between the legs filled up to the height `top`: an apron lies on both thighs and does not fall in between them."""
    from scipy.spatial import ConvexHull

    D = D.copy()
    x, z = np.meshgrid(o[0] + np.arange(D.shape[0]) * body_.STEP, o[2] + np.arange(D.shape[2]) * body_.STEP, indexing="ij")
    for j in range(max(0, min(D.shape[1], int((top - o[1]) / body_.STEP)))):
        a = (D[:, j] < 0) & (np.abs(x) < .26)  # without the hands
        if a.sum() > 8:
            h = ConvexHull(np.stack([x[a], z[a]], 1)).equations
            D[:, j] = np.minimum(D[:, j], (h[:, 0, None, None] * x + h[:, 1, None, None] * z + h[:, 2, None, None]).max(0))
    return D


class Sim:
    def __init__(self, sp: Springs, X, who: body_.Body, shoes=False, seed=0, strain=.015, under=None):
        """under: (metres, height): the body is this much thicker below that height, for tops that hang over trousers. A third entry "across" also fills the room between the legs, for aprons."""
        self.sp, self.who = sp, who
        self.X = np.ascontiguousarray(X, np.float64).copy()
        self.P = self.X.copy()
        self.T, _ = geom.triangulate(sp.F)
        self.T = self.T.astype(np.int32)
        self.D, self.o = who.field(shoes)
        if under:
            y = self.o[1] + np.arange(self.D.shape[1]) * body_.STEP
            self.D = self.D - (under[0] * body_.ease_curve((under[1] - y) / .03)).astype(np.float32)[None, :, None]
            if len(under) > 2:
                self.D = across(self.D, self.o, who.crotch + .06)
        self.edge = float(np.median(sp.Er))
        self.dt = self.edge * np.sqrt(strain / (1.4 * G))
        self.seed, self.t = float(seed % 97), 0.0
        J = who.J
        d = geom.normalize(J["left_elbow"] - J["left_arm"])
        self.sh = np.r_[J["left_arm"], geom.normalize(np.r_[d[:2], 0])[:2], 0.0]
        self.phi = 0.0
        self.ring_of(sp)
        self.off = np.zeros(len(X), bool)
        self.turn = 0
        self._arrays()

    def ring_of(self, sp):
        """Points that never touch each other: neighbours up to two steps away, and wherever cells are small everything that lies closer
        in the cloth than it is thick. Without the second rule small cells push themselves apart and the cloth curls up."""
        import scipy.sparse as ss

        n = len(self.X)
        A = geom.adjacency(n, sp.F)
        A = (A + A @ A).tocsr()
        W = ss.coo_matrix((np.r_[sp.Er, sp.Er, sp.Sr, sp.Sr], (np.r_[sp.E[:, 0], sp.E[:, 1], sp.S[:, 0], sp.S[:, 1]], np.r_[sp.E[:, 1], sp.E[:, 0], sp.S[:, 1], sp.S[:, 0]])), shape=(n, n)).tocsr()
        need = 2.6 * sp.thick
        least = np.full(n, np.inf)
        np.minimum.at(least, sp.E.ravel(), np.repeat(sp.Er, 2))
        small = np.nonzero(2 * least < need)[0]
        if len(small):
            d = ss.csgraph.dijkstra(W, directed=False, indices=small, limit=float(need.max())) if len(small) < 4000 else None
            if d is not None:
                i, j = np.nonzero(d <= need[small][:, None])
                A = (A + ss.coo_matrix((np.ones(2 * len(i)), (np.r_[small[i], j], np.r_[j, small[i]])), shape=(n, n))).tocsr()
        A.sort_indices()
        self.ring = A.indptr.astype(np.int32), A.indices.astype(np.int32)

    def _arrays(self):
        s, dt2 = self.sp, self.dt ** 2
        w = 1 / s.mass
        if s.pinned is not None:
            w[s.pinned] = 0
        self.w = w
        k = order_for_cache(s.E, self.X)
        self.E = s.E[k].astype(np.int32), s.Er[k], 1 / (s.Ek[k] * dt2), 1 / (.35 * s.Ek[k] * dt2) + .4 * w[s.E[k]].sum(1)
        k = order_for_cache(s.S, self.X)
        self.S = s.S[k].astype(np.int32), s.Sr[k], 1 / (s.Sk[k] * dt2), 1 / (.5 * s.Sk[k] * dt2)
        k = order_for_cache(s.B[:, :2], self.X)
        l = s.Bl[k]
        half = l.sum(1) / 2
        # C = (a-b)/la + (c-b)/lc - k0 * half * n,  energy = 1/2 * bend * width / half * |C|^2
        self.B = s.B[k].astype(np.int32), 1 / l, half / (s.Bk[k] * s.Bw[k] * dt2), -s.K0[k] * half
        self.N = np.zeros_like(self.X)
        gl = s.glue
        self.glue = (np.zeros((0, 4), np.int32), np.zeros((0, 3)), np.zeros(0), np.zeros(0)) if gl is None or not len(gl[0]) else (gl[0].astype(np.int32), gl[1].astype(float), gl[2].astype(float), np.zeros(len(gl[0])))
        self.C = np.zeros((0, 4), np.int32), np.zeros(0), np.zeros(0)
        self.buf = np.zeros((max(200000, 12 * len(self.X)), 4), np.int32), np.zeros(max(200000, 12 * len(self.X))), np.zeros(max(200000, 12 * len(self.X)))

    def contacts(self):
        s = self.sp
        reach = max(1.6 * s.thick.max(), .22 * self.edge)
        tri = np.linalg.norm(self.X[self.T[:2000]] - self.X[self.T[:2000]].mean(1, keepdims=True), axis=2).max(1)
        cell = float(np.percentile(tri, 98) * 1.15 + reach)
        C, h, sg = self.buf
        n = _pairs(self.X, self.T, *self.ring, cell, reach, s.rank, None, C, h, sg, s.thick, s.face, self.off)
        self.C = C[:n], h[:n], sg[:n]

    def lift_arms(self, X, phi):
        """Points moved along with arms that are lifted by phi radians (the opposite of what the skin test does)."""
        if not phi:
            return X
        sh, R = self.sh, np.array(X, float)
        side = np.where(X[:, 0] >= 0, 1.0, -1.0)
        q = np.stack([X[:, 0] * side - sh[0], X[:, 1] - sh[1]], 1)
        a = np.array([sh[3] * np.cos(phi) - sh[4] * np.sin(phi), sh[3] * np.sin(phi) + sh[4] * np.cos(phi)])
        p = q.copy()
        for _ in range(30):
            t = np.clip((p @ a + .02) / .10, 0, 1)
            t = t * t * (3 - 2 * t) * phi
            p = np.stack([np.cos(t) * q[:, 0] - np.sin(t) * q[:, 1], np.sin(t) * q[:, 0] + np.cos(t) * q[:, 1]], 1)
        R[:, 0], R[:, 1] = side * (sh[0] + p[:, 0]), sh[1] + p[:, 1]
        return R

    def run(self, seconds, damp=3.0, wind=0.0, phi=None, every=.004, mu_cloth=.3, still=0.0, calm=.012, apart=.35):
        """Let the cloth move for some seconds. phi: angle of the arms at the end. still: stop early below this mean speed. apart: how fast overlaps are taken away (m/s).
        Returns the mean speed at the end (m/s)."""
        n = max(1, int(round(seconds / self.dt)))
        block = max(4, int(every / self.dt))
        p0, p1 = self.phi, self.phi if phi is None else phi
        s, done = self.sp, 0
        vmax = min(.25 * self.edge, 3.0 * self.dt)
        while done < n:
            m = min(block, n - done)
            self.contacts()
            a, b = p0 + (p1 - p0) * done / n, p0 + (p1 - p0) * (done + m) / n
            _steps(m, self.X, self.P, self.w, self.dt, damp, wind, self.seed, self.t, *self.E, *self.S, *self.B, self.T, self.N, *self.C, mu_cloth, *self.glue, s.gap, s.mu, self.D, self.o, self.sh, a, b, vmax, calm, apart * self.dt, 3 * apart * self.dt, self.turn)
            done += m
            self.t += m * self.dt
            if still and p0 == p1 and np.linalg.norm(self.X - self.P, axis=1).mean() / self.dt < still:
                break
        self.phi = p1
        v = np.linalg.norm(self.X - self.P, axis=1) / self.dt
        return float(v.mean())

    def relax(self, steps=150):
        """Bring the cloth from the shape it was built in to its own size without any speed: no gravity to speak of, nothing swings."""
        return self.run(steps * self.dt, damp=1 / self.dt)

    def report(self):
        """Stretch of the springs and depth in the skin, for tuning."""
        I, r = self.E[0], self.E[1]
        q = np.linalg.norm(self.X[I[:, 0]] - self.X[I[:, 1]], axis=1) / r - 1
        d, g = np.empty(len(self.X)), np.empty((len(self.X), 3))
        body_.sample_all(self.D, self.o, body_.STEP, np.ascontiguousarray(self.lift_arms(self.X, -self.phi)), d, g)  # the arms may be lifted, see run()
        return dict(points=len(self.X), stretch=[round(float(x), 3) for x in np.percentile(q, [1, 10, 50, 90, 99])], skin_mm=round(float(d.min() * 1000), 2), contacts=len(self.C[0]), finite=bool(np.isfinite(self.X).all()))


def crumple(Q, amp, seed, size=.055):
    """Curvature that cloth keeps from wear: a soft random field over the panel (n, 2) -> (n,) in 1/m."""
    if not amp:
        return np.zeros(len(Q))
    P = np.c_[Q / size, np.full(len(Q), 13.7 * (seed % 53))]
    return amp * 2.2 * noise.fbm(P, 1.0, 3, seed=int(seed))
