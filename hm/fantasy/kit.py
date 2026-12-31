"""Hard-surface modelling for machines: shells cut from smooth solids, turned parts, hoses, blocks.

A solid is a function of points (n, 3) in centimetres that gives about the distance to its surface (negative inside). `Kit.shell` puts a net on that
surface, makes it finer where a plate ends, cuts it along a second function (centimetres inside the plate, positive) and gives the plate thickness and a
rounded rim. Normals come from the solid itself, so reflections are calm whatever the triangles look like. Everything is bound to ONE bone, except hoses.
"""
from __future__ import annotations

import functools

import numpy as np

from .. import geom
from .panels import _round, _split

COARSE = {1: 3.4, 2: 6.0, 3: 9.0, 4: 14.0}  # centimetres: the longest edge on a calm surface
FINE = {1: .85, 2: 2.0, 3: 3.8, 4: 7.5}  # the same at a rim
BEND = {1: .010, 2: .06, 3: .22, 4: .60}  # how far the middle of an edge may lie beside the solid
CORNER = {1: .02, 2: .05, 3: .30, 4: .80}  # how far a rim may cut a corner
SEG = {1: 40, 2: 18, 3: 9, 4: 6}  # sides of a turned part of 3 cm radius
LOOSE = {1: 0, 2: .03, 3: .16, 4: .40}  # how much of a turned outline may be lost


# ---------------------------------------------------------------- solids
def ball(P, c, r):
    p = P - np.asarray(c, float)
    r = np.asarray(r, float) * np.ones(3)
    a, b = np.linalg.norm(p / r, axis=1), np.linalg.norm(p / r ** 2, axis=1)
    return a * (a - 1) / np.maximum(b, 1e-9)


def box(P, c, h, r=.5, A=None):
    p = P - np.asarray(c, float)
    if A is not None:
        p = p @ np.asarray(A).T
    q = np.abs(p) - (np.asarray(h, float) - r)
    return np.linalg.norm(np.maximum(q, 0), axis=1) + np.minimum(q.max(1), 0) - r


def both(a, b, k=1.0):
    """Inside a and b, with a soft edge between them"""
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.maximum(a, b) + h * h * k * .25


def either(a, b, k=1.0):
    h = np.maximum(k - np.abs(a - b), 0) / k
    return np.minimum(a, b) - h * h * k * .25


def frame(a, b, side):
    """Rows: along a-b, to the side, to the front"""
    d = np.asarray(b, float) - a
    L = np.linalg.norm(d)
    d = d / L
    s = np.asarray(side, float) - d * np.dot(side, d)
    s /= np.linalg.norm(s)
    f = np.cross(s, d)
    return np.stack([d, s, f]), L


def limb(a, A, knots, power=2.6, shift=()):
    """A tapered hull along A[0]; knots: (centimetres along, half width, half depth). shift: (along, forward) moves the middle line"""
    from scipy.interpolate import PchipInterpolator as Line

    k = np.array(knots, float)
    w, d = Line(k[:, 0], k[:, 1]), Line(k[:, 0], k[:, 2])
    s = np.array(shift, float) if len(shift) else None
    mid = Line(s[:, 0], s[:, 1]) if s is not None else None
    lo, hi = k[0, 0], k[-1, 0]

    def f(P):
        q = (P - a) @ A.T
        t = np.clip(q[:, 0], lo, hi)
        x, z = q[:, 1], q[:, 2] - (mid(np.clip(t, s[0, 0], s[-1, 0])) if mid is not None else 0)
        rx, rz = w(t), d(t)
        n = ((np.abs(x / rx) ** power + np.abs(z / rz) ** power) + 1e-9) ** (1 / power)
        side = (n - 1) * np.minimum(rx, rz)
        return both(both(side, lo - q[:, 0], 1.5), q[:, 0] - hi, 1.5)

    return f


def slope(f, P, e=.02):
    out = np.empty_like(P)
    for i in range(3):
        d = np.zeros(3)
        d[i] = e
        out[:, i] = (f(P + d) - f(P - d)) / (2 * e)
    return out


def onto(f, P, rounds=5):
    for _ in range(rounds):
        d, g = f(P), slope(f, P)
        s = d[:, None] * g / np.maximum((g * g).sum(1, keepdims=True), .04)
        n = np.linalg.norm(s, axis=1, keepdims=True)
        P = P - s * np.minimum(1, 2.5 / np.maximum(n, 1e-9))
    return P


# ---------------------------------------------------------------- nets
@functools.lru_cache(maxsize=4)
def _ico(n):
    p = (1 + 5 ** .5) / 2
    V = np.array([(-1, p, 0), (1, p, 0), (-1, -p, 0), (1, -p, 0), (0, -1, p), (0, 1, p), (0, -1, -p), (0, 1, -p), (p, 0, -1), (p, 0, 1), (-p, 0, -1), (-p, 0, 1)], float)
    T = np.array([(0, 11, 5), (0, 5, 1), (0, 1, 7), (0, 7, 10), (0, 10, 11), (1, 5, 9), (5, 11, 4), (11, 10, 2), (10, 7, 6), (7, 1, 8), (3, 9, 4), (3, 4, 2), (3, 2, 6), (3, 6, 8), (3, 8, 9), (4, 9, 5), (2, 4, 11), (6, 2, 10), (8, 6, 7), (9, 8, 1)])
    V = geom.normalize(V)
    for _ in range(n):
        V, T = _halve(V, T, np.ones(len(T) * 3, bool), geom.normalize)
    return V, T


def _halve(V, T, mark, proj):
    """Split the marked edges (3 per triangle: ab, bc, ca; both owners of an edge mark it alike)"""
    E = np.sort(np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]]), 1)
    U, inv = np.unique(E, axis=0, return_inverse=True)
    inv = inv.ravel()
    m = np.zeros(len(U), bool)
    m[inv[mark]] = True
    new = proj(.5 * (V[U[m, 0]] + V[U[m, 1]]))
    at = np.full(len(U), -1)
    at[m] = len(V) + np.arange(m.sum())
    M = at[inv].reshape(3, -1).T
    k = (M >= 0).sum(1)
    out = [T[k == 0]]
    q = k == 3
    a, b, c = T[q].T
    x, y, z = M[q].T
    out += [np.stack(t, 1) for t in ((a, x, z), (x, b, y), (z, y, c), (x, y, z))]
    for i in range(3):
        R, Q = np.roll(T, -i, 1), np.roll(M, -i, 1)
        q = (k == 1) & (Q[:, 0] >= 0)
        (a, b, c), x = R[q].T, Q[q, 0]
        out += [np.stack([a, x, c], 1), np.stack([x, b, c], 1)]
        q = (k == 2) & (Q[:, 2] < 0)
        (a, b, c), (x, y) = R[q].T, Q[q, :2].T
        out += [np.stack([x, b, y], 1), np.stack([a, x, y], 1), np.stack([a, y, c], 1)]
    return np.concatenate([V, new]), np.concatenate(out)


def tube_net(a, A, lo, hi, r, step):
    m = max(int(6.3 * r / step), 8)
    n = max(int((hi - lo) / step), 2)
    t, u = np.linspace(lo, hi, n + 1), np.arange(m) * 2 * np.pi / m
    V = a + t[:, None, None] * A[0] + r * (np.cos(u)[:, None] * A[1] + np.sin(u)[:, None] * A[2])
    i, j = np.meshgrid(np.arange(n), np.arange(m), indexing="ij")
    p, q, s, w = i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j
    T = np.concatenate([np.stack([p, q, s], -1).reshape(-1, 3), np.stack([p, s, w], -1).reshape(-1, 3)])
    V = V.reshape(-1, 3)
    n0 = np.cross(V[T[0, 1]] - V[T[0, 0]], V[T[0, 2]] - V[T[0, 0]])
    return V, T if n0 @ (V[T[0]].mean(0) - a - A[0] * ((V[T[0]].mean(0) - a) @ A[0])) > 0 else T[:, ::-1]


class Kit:
    """Collects the pieces of one machine"""

    def __init__(self, tier, names):
        self.tier, self.names, self.bits, self.xf, self.tag, self.count, self.host = tier, names, [], (1.0, np.zeros(3)), "", 0, None

    def bone(self, n):
        return self.names.index(n)

    def put(self, V, N, F, mat, bone, uv=None, W=None, host=None):
        """V in centimetres. bone: one name, or W = [(name, weight per point)]. mat: a name or one name per face"""
        F = np.asarray(F)
        if F.shape[1] == 3:
            F = np.c_[F, F[:, 2]]
        k, o = self.xf
        self.count += 1
        self.bits.append(dict(V=np.asarray(V) * k + o, N=np.asarray(N), F=F, mat=mat, W=W or [(bone, np.ones(len(V)))], uv=uv, tag=self.tag, own=self.count, host=host))

    # ---- plates
    def shell(self, f, field, mat, bone, net=None, c=(0, 0, 0), r=(8, 8, 8), start=None, thick=.24, bevel=.13, lip=.35, size=1.0, edge=None, tiers=4):
        t = self.tier
        if t > tiers:
            return
        X, T = _ico({1: 2, 2: 2, 3: 1, 4: 1}[t] if start is None else start) if net is None else net
        if net is None:
            X = np.asarray(c, float) + X * np.asarray(r, float)
        P = onto(f, X, 9)
        H, h = COARSE[t] * size, FINE[t] * min(size, 1.3)
        for _ in range(8):
            g = field(P)
            E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
            L = np.linalg.norm(P[E[:, 0]] - P[E[:, 1]], axis=1).reshape(3, -1)
            keep = g[T].max(1) > -1.1 * L.max(0) - .1
            T, L = T[keep], L[:, keep].ravel()
            if not len(T):
                return
            E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
            mid = .5 * (P[E[:, 0]] + P[E[:, 1]])
            m, two = field(mid), .5 * (g[E[:, 0]] + g[E[:, 1]])
            rim = np.minimum(np.abs(m), np.abs(two)) < .55 * L
            mark = (L > H) | (np.abs(f(mid)) > BEND[t] * size) & (L > .5 * h) | rim & ((L > h) | (np.abs(m - two) > CORNER[t] * size) & (L > {1: .26, 2: .7, 3: 1.4, 4: 3.0}[t]))
            if not mark.any():
                break
            P, T = _halve(P, T, mark, lambda q: onto(f, q, 2))
        fixed = np.full(len(P), np.nan)

        def cut(P, T, fixed, at):
            g = np.where(np.isfinite(fixed), fixed, field(P))
            T2, D = _split(T, np.c_[g, P, np.nan_to_num(fixed, nan=1e6)], at)
            on = np.abs(D[:, 0] - at) < 1e-9
            on |= np.r_[np.abs(g - at) < 2e-3, np.zeros(len(D) - len(P), bool)]
            Q, fx = D[:, 1:4], np.r_[fixed, np.full(len(D) - len(P), np.nan)]
            on &= ~np.isfinite(fx)
            q = Q[on]
            for _ in range(4):
                n, e = geom.normalize(slope(f, q)), slope(field, q)
                e = e - n * (e * n).sum(1, keepdims=True)
                s = (at - field(q))[:, None] * e / np.maximum((e * e).sum(1, keepdims=True), .2)
                l = np.linalg.norm(s, axis=1, keepdims=True)
                q = onto(f, q + s * np.minimum(1, .5 * h / np.maximum(l, 1e-9)), 1)
            Q = Q.copy()
            Q[on], fx[on] = q, at
            return Q, T2, fx

        P, T, fixed = cut(P, T, fixed, 0.0)
        g = np.where(np.isfinite(fixed), fixed, field(P))
        T = T[(g[T].max(1) > 1e-3)]
        if not len(T):
            return
        bevel = min(bevel, thick)
        for q in {1: (.22, 1.0, 1.35), 2: (1.0, 1.5)}.get(t, ()):
            P, T, fixed = cut(P, T, fixed, q * bevel)
        u, T = np.unique(T, return_inverse=True)
        T, P, fixed = T.reshape(-1, 3), P[u], fixed[u]
        T = T[(T[:, 0] != T[:, 1]) & (T[:, 1] != T[:, 2]) & (T[:, 2] != T[:, 0])]
        g = np.maximum(np.where(np.isfinite(fixed), fixed, field(P)), 0)
        n = geom.normalize(slope(f, P))
        e = -slope(field, P)
        e = geom.normalize(e - n * (e * n).sum(1, keepdims=True))
        q = np.clip(1 - g / bevel, 0, 1) if t < 3 else np.zeros(len(g))
        up = thick - bevel * (1 - np.sqrt(1 - q * q))
        top = P + n * up[:, None]
        N = geom.normalize(n * np.sqrt(np.maximum(1 - (q * .97) ** 2, 0))[:, None] + e * (q * .97)[:, None])
        E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
        _, first, num = np.unique(np.sort(E, 1), axis=0, return_index=True, return_counts=True)
        B = E[first[num == 1]]
        w, R = np.unique(B, return_inverse=True)
        R = R.reshape(-1, 2)
        m, k = len(P), len(w)
        V = np.concatenate([top, top[w], P[w] - n[w] * lip])
        N = np.concatenate([N, e[w], e[w]])
        wall = np.stack([R[:, 1] + m, R[:, 0] + m, R[:, 0] + m + k, R[:, 1] + m + k], 1)
        F = np.concatenate([np.c_[T, T[:, 2]], wall])
        rim = np.concatenate([g[T].max(1) < bevel * 1.01 if t < 3 else np.zeros(len(T), bool), np.ones(k * 0 + len(wall), bool)])
        self.put(V, N, F, np.where(rim, edge or mat + "_edge", mat), bone)
        self.host = self.count

    # ---- turned parts
    def turned(self, o, d, prof, mat, bone, tiers=4, seg=None, flat=False, socket=0):
        """prof: (radius, height along d) from the bottom outside to the top middle"""
        if self.tier > tiers:
            return
        o, d = np.asarray(o, float), geom.normalize(np.asarray(d, float))
        p = np.array(prof, float)
        tol = LOOSE[self.tier]
        if tol and len(p) > 2:
            p = p[_thin(p, tol)]
        r = p[:, 0].max()
        m = seg or int(np.clip(SEG[self.tier] * (r / 3) ** .5, 6 if self.tier > 1 else 14, 96))
        a = np.arange(m) * 2 * np.pi / m
        u = geom.normalize(np.cross(d, [.31, .2, .93] if abs(d[2]) < .9 else [1.0, .1, 0]))
        w = np.cross(d, u)
        ring = np.cos(a)[:, None] * u + np.sin(a)[:, None] * w
        s = np.diff(p, axis=0)
        L = np.maximum(np.linalg.norm(s, axis=1), 1e-6)
        n = np.stack([s[:, 1], -s[:, 0]], 1) / L[:, None]  # outwards for an outline that runs upwards on the outside
        V, N, F, k = [], [], [], 0
        rows = []
        for i in range(len(p)):  # a sharp corner has two rows of points
            ends = [n[j] * min(L[j], .6) for j in (i - 1, i) if 0 <= j < len(n)]
            if len(ends) == 2 and n[i - 1] @ n[i] < .55:
                rows.append([geom.normalize(ends[0]), geom.normalize(ends[1])])
            else:
                q = geom.normalize(sum(ends))
                rows.append([q])
        idx = []
        for i, q in enumerate(rows):
            for z in q:
                V.append(o + p[i, 1] * d + p[i, 0] * ring)
                N.append(geom.normalize(z[0] * ring + z[1] * d))
            idx.append((k, k + len(q) - 1))
            k += len(q)
        j = np.arange(m)
        for i in range(len(p) - 1):
            x, y = idx[i][1] * m, idx[i + 1][0] * m
            if p[i, 0] < 1e-4:
                F.append(np.stack([x + j, y + (j + 1) % m, y + j, y + j], 1))
            elif p[i + 1, 0] < 1e-4:
                F.append(np.stack([x + j, x + (j + 1) % m, y + j, y + j], 1))
            else:
                F.append(np.stack([x + j, x + (j + 1) % m, y + (j + 1) % m, y + j], 1))
        self.put(np.concatenate(V), np.concatenate(N), np.concatenate(F), mat, bone)

    def hose(self, pts, r, mat, bones, rib=0.0, pitch=1.0, side=None, tiers=4, seg=None, smooth=6, caps=False, wide=1.0):
        """A tube through points. bones: [(name, share at every point given)]. rib: depth of the folds; r: one radius or one per point"""
        t = self.tier
        if t > tiers:
            return
        from scipy.interpolate import CubicSpline

        pts = np.asarray(pts, float)
        at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(pts, axis=0), axis=1))]
        line = CubicSpline(at, pts) if len(pts) > 2 else lambda x: pts[0] + (pts[1] - pts[0]) * (np.asarray(x)[:, None] / at[-1])
        R = np.broadcast_to(np.asarray(r, float), (len(pts),))
        if rib and t <= 2:
            n = max(int(round(at[-1] / pitch)), 1) * {1: 6, 2: 4}[t]
        else:
            n = max(len(pts) - 1, int(at[-1] / {1: .9, 2: 2.2, 3: 6, 4: 12}[t]) if len(pts) > 2 else 1) if t < 4 or len(pts) != 3 else 1
        x = np.linspace(0, at[-1], n + 1)
        C = line(x)
        rr = np.interp(x, at, R)
        if rib and t <= 2:
            turns = max(int(round(at[-1] / pitch)), 1)
            rr = rr - rib * (np.abs(np.cos(np.pi * turns * x / at[-1])) ** 1.6)
        D = geom.normalize(np.gradient(C, x, axis=0))
        m = seg or int(np.clip(SEG[t] * (R.max() * wide / 3) ** .5, 5 if t > 1 else 10, 60))
        a = np.arange(m) * 2 * np.pi / m
        u = np.asarray(side, float) if side is not None else np.cross(D[0], [.31, .2, .93])
        rows, nor = [], []
        dr = np.gradient(rr, x)
        for i in range(len(x)):
            u = geom.normalize(u - D[i] * (u @ D[i]))
            w = np.cross(D[i], u)
            rows.append(C[i] + rr[i] * (np.cos(a)[:, None] * u * wide + np.sin(a)[:, None] * w))
            nor.append(geom.normalize(np.cos(a)[:, None] * u / wide + np.sin(a)[:, None] * w - dr[i] * D[i]))
        i, j = np.meshgrid(np.arange(len(x) - 1), np.arange(m), indexing="ij")
        F = np.stack([i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j], -1).reshape(-1, 4)
        W = [(b, np.repeat(np.interp(x, at, np.asarray(w, float)), m)) for b, w in bones]
        self.put(np.concatenate(rows), np.concatenate(nor), F, mat, None, W=W)

    def pod(self, a, b, side, wa, wb, mat, bone, power=3.0, end=.45, tiers=4):
        """A closed rounded bar from a to b; wa, wb = (half width, half depth) at the ends"""
        t = self.tier
        if t > tiers:
            return
        A, L = frame(a, b, side)
        k = {1: 4, 2: 2, 3: 1, 4: 0}[t]
        q = np.linspace(0, np.pi / 2, k + 1) if k else np.array([.6])
        s = np.r_[end * (1 - np.cos(q)), L - end * (1 - np.cos(q[::-1]))]
        f = np.r_[np.sin(q), np.sin(q[::-1])]
        if t > 2:
            f = np.maximum(f, .55)
        m = {1: 16, 2: 8, 3: 6, 4: 4}[t]
        u = (np.arange(m) + .5) * 2 * np.pi / m
        cx, cz = np.sign(np.cos(u)) * np.abs(np.cos(u)) ** (2 / power), np.sign(np.sin(u)) * np.abs(np.sin(u)) ** (2 / power)
        V = []
        for x, g in zip(s, f):
            w = [np.interp(x, [0, L], [wa[i], wb[i]]) for i in (0, 1)]
            w = [y - min(end, y) * (1 - g) for y in w]
            V.append(a + A[0] * x + np.outer(cx * w[0], A[1]) + np.outer(cz * w[1], A[2]))
        n = len(V)
        V = np.concatenate(V + [np.asarray(a, float)[None], np.asarray(b, float)[None]])
        i, j = np.meshgrid(np.arange(n - 1), np.arange(m), indexing="ij")
        F = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m], -1).reshape(-1, 4)
        j = np.arange(m)
        F = np.concatenate([F, np.stack([np.full(m, n * m), j, (j + 1) % m, (j + 1) % m], 1), np.stack([np.full(m, n * m + 1), (n - 1) * m + (j + 1) % m, (n - 1) * m + j, (n - 1) * m + j], 1)])
        c = V.mean(0)
        if geom.signed_volume(V - c, F) < 0 if hasattr(geom, "signed_volume") else _volume(V - c, F) < 0:
            F = F[:, ::-1]
            tri = F[:, 0] == F[:, 1]
            F[tri] = np.roll(F[tri], -1, 1)
        self.put(V, geom.vertex_normals(V, F), F, mat, bone)

    def block(self, c, A, h, r, mat, bone, tiers=4):
        """A box with rounded edges; A: rows are its axes, h: half sizes"""
        t = self.tier
        if t > tiers:
            return
        k = {1: 4, 2: 2, 3: 1, 4: 1}[t]
        q = np.linspace(0, np.pi / 2, k + 1)
        lon = np.concatenate([q + i * np.pi / 2 for i in range(4)])
        lat = np.concatenate([-q[::-1], q])
        sx, sz = np.repeat([1, -1, -1, 1], k + 1), np.repeat([1, 1, -1, -1], k + 1)
        sy = np.repeat([-1, 1], k + 1)
        n = np.stack([np.cos(lat)[:, None] * np.cos(lon), np.sin(lat)[:, None] * np.ones(len(lon)), np.cos(lat)[:, None] * np.sin(lon)], -1)
        core = np.maximum(np.asarray(h, float) - r, 0)
        S = np.stack(np.broadcast_arrays(sx[None, :], sy[:, None], sz[None, :]), -1)
        V = n * r + S * core
        a, m = V.shape[:2]
        V, n = V.reshape(-1, 3), n.reshape(-1, 3)
        i, j = np.meshgrid(np.arange(a - 1), np.arange(m), indexing="ij")
        F = np.stack([i * m + j, (i + 1) * m + j, (i + 1) * m + (j + 1) % m, i * m + (j + 1) % m], -1).reshape(-1, 4)
        cap = lambda o, up: [(o, o + x, o + x + 1, o + x + 1) if up else (o, o + x + 1, o + x, o + x) for x in range(1, m - 1)]
        F = np.concatenate([F, cap(0, True), [tuple(q) for q in cap((a - 1) * m, False)]])
        top = np.arange(m)
        A = np.asarray(A, float)
        if np.linalg.det(A) < 0:
            F = F[:, ::-1]
            tri = F[:, 0] == F[:, 1]
            F[tri] = np.roll(F[tri], -1, 1)
        self.put(np.asarray(c, float) + V @ A, n @ A, F, mat, bone)

    def stud(self, f, p, r, bone, thick=.24, mat="mech_steel", tiers=2):
        """A socket screw on the plate over f, near p"""
        if self.tier > tiers:
            return
        P = onto(f, np.asarray(p, float)[None], 8)
        n = geom.normalize(slope(f, P))[0]
        self.turned(P[0] + n * thick, n, [(r, -.05), (r, .05), (r * .86, .10), (r * .5, .10), (r * .46, -.02), (0, -.02)], mat, bone, seg={1: 18, 2: 8}[self.tier])
        self.bits[-1]["host"] = self.host

    def decal(self, f, p, up, w, h, box_uv, bone, thick=.24, tiers=3):
        if self.tier > tiers:
            return
        p = onto(f, np.asarray(p, float)[None], 8)
        n = geom.normalize(slope(f, p))[0]
        up = geom.normalize(np.asarray(up, float) - n * (np.asarray(up, float) @ n))
        right = np.cross(up, n)
        k = {1: 14, 2: 7, 3: 3}[self.tier]
        a, b = np.meshgrid(np.linspace(0, 1, k + 1), np.linspace(0, 1, k + 1))
        a, b = a.ravel(), b.ravel()
        P = onto(f, p[0] + np.outer((a - .5) * w, right) + np.outer((b - .5) * h, up), 4)
        N = geom.normalize(slope(f, P))
        x0, y0, x1, y1 = box_uv
        i, j = np.meshgrid(np.arange(k), np.arange(k), indexing="ij")
        o = (i * (k + 1) + j).ravel()
        self.put(P + N * (thick + (.008 if self.tier < 3 else .05)), N, np.stack([o, o + 1, o + k + 2, o + k + 1], 1), "mech_mark", bone, uv=np.stack([x0 + a * (x1 - x0), y0 + b * (y1 - y0)], 1), host=self.host)


def _volume(V, F):
    T = np.concatenate([F[:, :3], F[:, [0, 2, 3]]])
    return np.einsum("ij,ij->", V[T[:, 0]], np.cross(V[T[:, 1]], V[T[:, 2]]))


def _thin(p, tol):
    """Douglas-Peucker: which points of an outline matter"""
    keep = np.zeros(len(p), bool)
    keep[[0, -1]] = True
    todo = [(0, len(p) - 1)]
    while todo:
        a, b = todo.pop()
        if b - a < 2:
            continue
        d = p[b] - p[a]
        L = np.linalg.norm(d)
        q = p[a + 1:b] - p[a]
        e = np.abs(q[:, 0] * d[1] - q[:, 1] * d[0]) / L if L > 1e-6 else np.linalg.norm(q, axis=1)
        i = int(np.argmax(e))
        if e[i] > tol:
            keep[a + 1 + i] = True
            todo += [(a, a + 1 + i), (a + 1 + i, b)]
    return keep
