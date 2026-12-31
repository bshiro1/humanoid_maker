"""Claws for monsters and rhinestones for parties: the parts of the nail set that are not nail plates."""
from __future__ import annotations

import numpy as np

from .. import geom
from .plate import Nail, basis, smooth

RINGS = {1: (26, 18), 2: (14, 12), 3: (7, 7), 4: (4, 5)}  # along, around


def claw_length(n: Nail, size):
    """mm from the cuticle to the point."""
    k = (.92, .97, 1.04, 1.0, .88, 1.15, .95, .90, .84, .78)[n.index]
    return (n.p[5] - n.p[4]) * (.95 if not n.toe else 1.0) + (4 + 34 * size) * k * (.8 if n.toe else 1)


def claw(n: Nail, tier, size, curve=1.0):
    """A curved horn that grows out of the nail bed. V (metres), F, uv: u around, v from the root to the point."""
    K, M = RINGS[tier]
    y0, y1 = n.p[4], n.p[5]
    L = claw_length(n, size)
    q = np.linspace(0, 1, K) ** .92
    # the ridge of the claw: along the nail first, then bending down
    fine = np.linspace(0, 1, 160)
    yb = n.bed_end
    bed = basis(np.full(2, n.center(yb)), np.array([y0 + 1.5, yb])) @ n.poly
    a0 = np.arctan2(bed[1] - bed[0], yb - y0 - 1.5) * .6 + .10
    bend = (.70 + .55 * size) * curve
    ang = a0 - bend * smooth(.12, 1.0, fine) ** 1.15 * 1.25
    step = (L + 1.2) / 159
    yy = y0 - 1.2 + np.concatenate([[0], np.cumsum(np.cos(ang[:-1]) * step)])
    hh = float(basis(np.array([n.center(y0)]), np.array([y0]))[0] @ n.poly) - .5 + np.concatenate([[0], np.cumsum(np.sin(ang[:-1]) * step)])
    hh = hh + .9 * smooth(0, .22, fine) * (.6 + .5 * size)
    w = n.p[2] * 1.03 * np.clip(1 - fine ** 1.55, 0, 1) ** .86
    w = np.maximum(w * (1 - .10 * smooth(0, .15, fine)), .10)
    deep = w * (1.05 + .35 * fine)  # thickness from the ridge to the underside
    phi = np.linspace(0, 2 * np.pi, M, endpoint=False)
    P = np.empty((K, M, 3))
    for i, t in enumerate(q):
        at = lambda f: np.interp(t, fine, f)
        s = np.sin(phi)
        c = np.cos(phi)  # 1 on the ridge
        x = at(w) * np.sign(s) * np.abs(s) ** .88
        up = np.where(c > 0, np.abs(c) ** .9 * at(deep) * .42, -np.abs(c) ** 1.25 * at(deep) * .58) - at(deep) * .42
        an = at(ang)
        P[i, :, 0] = n.center(y0) + x
        P[i, :, 1] = at(yy) - np.sin(an) * up
        P[i, :, 2] = at(hh) + np.cos(an) * up
    V = n.world(P[..., 0], P[..., 1], P[..., 2]).reshape(-1, 3)
    I = np.arange(K * M).reshape(K, M)
    J = np.roll(I, -1, 1)
    F = np.stack([I[:-1], J[:-1], J[1:], I[1:]], -1).reshape(-1, 4)
    v = np.repeat(np.linspace(0, .97, K)[:, None], M + 1, 1)
    u = np.repeat(np.linspace(0, 1, M + 1)[None], K, 0)
    uv = np.stack([.01 + .98 * u, .01 + .955 * v], -1).reshape(-1, 2)
    A = np.arange(K * (M + 1)).reshape(K, M + 1)
    UF = np.stack([A[:-1, :-1], A[:-1, 1:], A[1:, 1:], A[1:, :-1]], -1).reshape(-1, 4)
    tip = V[I[-1]].mean(0) + (V[I[-1]].mean(0) - V[I[-2]].mean(0)) * .35
    V = np.concatenate([V, tip[None]])
    k = len(V) - 1
    F = np.concatenate([F, np.stack([I[-1], J[-1], np.full(M, k), np.full(M, k)], -1)])
    uv = np.concatenate([uv, [[.5, .97]]])
    UF = np.concatenate([UF, np.stack([A[-1, :-1], A[-1, 1:], np.full(M, len(uv) - 1), np.full(M, len(uv) - 1)], -1)])
    a = V[F[0]]
    if np.cross(a[1] - a[0], a[2] - a[0]) @ (a.mean(0) - V[I[0]].mean(0)) < 0:
        F, UF = np.c_[F[:, [1, 0]], F[:, [3, 2]]], np.c_[UF[:, [1, 0]], UF[:, [3, 2]]]
        tri = slice(-M, None)
        F[tri] = np.stack([J[-1], I[-1], np.full(M, k), np.full(M, k)], -1)
        UF[tri] = np.stack([A[-1, 1:], A[-1, :-1], np.full(M, len(uv) - 1), np.full(M, len(uv) - 1)], -1)
    return V.astype(np.float32), F.astype(np.int32), uv.astype(np.float32), UF.astype(np.int32)


def horn(size, color, rng, dirt=0.0):
    """Colour (linear), roughness and height (mm) of a claw: fibres along it, paler root, worn point."""
    from ..noise import fbm

    g = (np.arange(size, dtype=np.float32) + .5) / size
    u, v = np.meshgrid(g, g)
    c, s = np.cos(2 * np.pi * u) * 1.2, np.sin(2 * np.pi * u) * 1.2
    sd = int(rng.integers(1 << 20))
    f = lambda k, stretch, o=4: fbm(np.stack([c * k, s * k, v * stretch], -1).astype(np.float32), 1.0, o, seed=sd + int(k * 10)) / .33
    fibre, broad, spot = f(9, 1.2), f(1.6, 2.2, 3), f(5, 14, 4)
    col = np.asarray(color, np.float32)
    pale = np.clip(col * 2.6 + np.array([.13, .10, .065], np.float32), 0, 1)
    C = np.tile(col, (size, size, 1))
    C += np.clip(.62 * smooth(.42, .02, v + .07 * broad) + .13 * fibre + .10 * broad, 0, 1)[..., None] * (pale - C)
    C += (np.clip(.20 * smooth(.5, 1.0, spot) * smooth(.4, .7, v) * smooth(1.0, .82, v), 0, 1))[..., None] * (pale - C)
    C *= (1 + .09 * fibre)[..., None]
    C += (dirt * smooth(.35, 0, v + .1 * broad) * .8)[..., None] * (np.array([.03, .02, .013], np.float32) - C)
    R = np.clip(.36 + .10 * spot + .10 * smooth(.75, 1, v) + .10 * smooth(.2, 0, v), .15, .8)
    H = .030 * fibre + .030 * broad + .012 * spot
    return np.clip(C, 0, 1), R, H


# ---------------------------------------------------------------- rhinestones
def _stone(tier):
    """One cut stone of radius 1: table, crown, girdle. Points (x, y, h) and faces."""
    m = 8 if tier == 1 else 6
    a = np.linspace(0, 2 * np.pi, m, endpoint=False)
    top = np.stack([.52 * np.cos(a), .52 * np.sin(a), np.full(m, .62)], 1)
    b = a + np.pi / m
    mid = np.stack([.86 * np.cos(b), .86 * np.sin(b), np.full(m, .36)], 1)
    low = np.stack([np.cos(a), np.sin(a), np.full(m, .0)], 1)
    P = np.concatenate([top, mid, low, [[0, 0, .62]]])
    i, j = np.arange(m), (np.arange(m) + 1) % m
    T = np.concatenate([np.stack([i, j, np.full(m, 3 * m)], 1), np.stack([i, m + i, j], 1), np.stack([m + i, 2 * m + j, j + 0], 1)[:0], np.stack([m + i, 2 * m + i, 2 * m + j], 1), np.stack([i, 2 * m + i, m + i], 1), np.stack([j, m + i, 2 * m + j], 1)])
    return P, np.c_[T, T[:, 2]]


def stones(n: Nail, tier, rng):
    """Rhinestones along the cuticle and one big stone in the middle. V (metres), F."""
    w = n.p[2]
    spots = [(s, n.cuticle(s) + .75 + .12 * w, w * .115 * k) for s, k in zip(np.linspace(-.72, .72, 7), (.8, .95, 1.05, 1.15, 1.05, .95, .8))]
    spots += [(0, n.cuticle(0.0) + 1.0 + .60 * w, w * .23), (-.26, n.cuticle(0.0) + 1.0 + .93 * w, w * .10), (.26, n.cuticle(0.0) + 1.0 + .93 * w, w * .10), (0, n.cuticle(0.0) + 1.0 + 1.10 * w, w * .13)]
    P0, F0 = _stone(tier)
    V, F, k = [], [], 0
    for s, y, r in spots:
        t = rng.uniform(0, 1)
        q = P0.copy()
        q[:, :2] = q[:, :2] @ np.array([[np.cos(t), np.sin(t)], [-np.sin(t), np.cos(t)]])
        sx = s + q[:, 0] * r / w
        x, h = n.place(np.full(len(q), float(s)), np.full(len(q), float(y)))
        x1, h1 = n.place(np.array([s - .05, s + .05]), np.array([y, y], float))
        slope = (h1[1] - h1[0]) / max(x1[1] - x1[0], 1e-6)
        c, d = 1 / np.hypot(1, slope), slope / np.hypot(1, slope)
        X = x + q[:, 0] * r * c - q[:, 2] * r * d
        Hh = h + .04 + q[:, 0] * r * d + q[:, 2] * r * c
        V.append(n.world(X, y + q[:, 1] * r, Hh))
        F.append(F0 + k)
        k += len(q)
    V, F = np.concatenate(V), np.concatenate(F)
    f = V[F[:, :3]]
    nn = np.cross(f[:, 1] - f[:, 0], f[:, 2] - f[:, 0])
    c = np.concatenate([np.repeat(V[i:i + len(P0)].mean(0)[None], len(F0), 0) for i in range(0, len(V), len(P0))])
    flip = np.einsum("nd,nd->n", nn, f.mean(1) - c + n.frame[3] * 0) < 0
    F[flip] = np.c_[F[flip][:, [1, 0, 2]], F[flip][:, 2]]
    return V.astype(np.float32), F.astype(np.int32)
