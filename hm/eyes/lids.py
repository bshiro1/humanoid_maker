"""Everything that lives between the eyeball and the eyelids: tear film, the pink inner corner, soft shadow, rolling tears.

The base model has 40 columns of vertices around each eye opening. Level 0 is the ring that touches the eyeball, negative
levels go out over the lid edge to the skin, positive ones go in behind the lid. Column 0 is the nose side corner, 1-19 run
along the upper lid, 20 is the outer corner, 21-39 come back along the lower lid. Every point made here is a weighted sum of
those vertices, so it blinks and squints exactly like the lids.
"""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import geom, model, tiers
from ..scene import Mesh
from . import ball
from .bind import follow

LO, HI = -6, 3  # levels stored
COLS = 40


@functools.lru_cache(maxsize=1)
def rings():
    """{"l": (levels, 40) vertex ids, "r": ...}, row 0 is level LO."""
    b = model.base()
    V = b.V.astype(float)
    E, _ = geom.unique_edges(b.F[b.faces_of("head")])
    sock = b.group("eye_sockets") & (V[:, 0] > 0)
    A = sp.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(b.nv, b.nv)).tocsr()
    nb = lambda v: A.indices[A.indptr[v]:A.indptr[v + 1]]
    rim = {int(v) for v in np.nonzero(sock)[0] if not sock[nb(v)].all()}
    loop = [min(rim, key=lambda v: V[v, 0])]
    loop.append(int(max((v for v in nb(loop[0]) if int(v) in rim), key=lambda v: V[v, 1])))
    while len(loop) < len(rim):
        loop.append(next(int(v) for v in nb(loop[-1]) if int(v) in rim and int(v) not in loop))
    if len(loop) != COLS:
        raise RuntimeError("the eyelid ring of the base model has changed")
    out = np.zeros((HI - LO + 1, COLS), np.int64)
    for k, v in enumerate(loop):
        out[-LO, k] = v
        side = [int(q) for q in nb(v) if int(q) not in rim]
        for sgn, first in ((1, [q for q in side if sock[q]]), (-1, [q for q in side if not sock[q]])):
            prev, cur, seen = v, first[0], {v}
            for lv in range(1, (HI if sgn > 0 else -LO) + 1):
                out[-LO + sgn * lv, k] = cur
                seen |= {prev, cur, *(int(q) for q in nb(prev))}
                d = V[cur] - V[prev]
                nxt = [int(q) for q in nb(cur) if int(q) not in seen]
                if not nxt:
                    out[-LO + sgn * lv:, k] = cur
                    break
                nxt.sort(key=lambda q: -((V[q] - V[cur]) @ d) / (np.linalg.norm(V[q] - V[cur]) * np.linalg.norm(d) + 1e-12))
                prev, cur = cur, nxt[0]
    return {"l": out, "r": b.mirror[out]}


def _cubic(f):
    return np.stack([(1 - f) ** 3 / 6, (4 - 6 * f * f + 3 * f ** 3) / 6, (1 + 3 * f + 3 * f * f - 3 * f ** 3) / 6, f ** 3 / 6], -1)


class Lids:
    """Points on the lids of one eye at (column, level), as weights over base vertices."""

    def __init__(self, ch, side, smooth=True):
        b = model.base()
        self.b, self.V = b, ch.shape.V.astype(np.float64)
        self.c, self.r = np.asarray(ch.shape.eye[side][0], float), ch.shape.eye[side][1]
        self.R, self.smooth, self.side = rings()[side], smooth, side

    def at(self, k, t):
        """Sparse (n, base vertices). smooth matches the subdivided body of tier 1, otherwise the flat faces of the others."""
        k, t = np.broadcast_arrays(np.asarray(k, float).ravel(), np.asarray(t, float).ravel())
        n = len(k)
        i, j = np.floor(k).astype(int), np.clip(np.floor(t - LO).astype(int), 0, HI - LO - 1)
        fu, fv = k - i, t - LO - j
        if self.smooth:
            wu, wv, o = _cubic(fu), _cubic(fv), (-1, 0, 1, 2)
        else:
            wu, wv, o = np.stack([1 - fu, fu], -1), np.stack([1 - fv, fv], -1), (0, 1)
        q = len(o)
        ids = self.R[np.clip(j[:, None] + np.array(o), 0, HI - LO)[:, :, None], ((i[:, None] + np.array(o)) % COLS)[:, None, :]]
        w = wv[:, :, None] * wu[:, None, :]
        return sp.csr_matrix((w.reshape(n, -1).ravel(), ids.reshape(n, -1).ravel(), np.arange(n + 1) * q * q), shape=(n, self.b.nv))

    def tie(self, X, k):
        """Weights that carry free points X (rest pose, metres) near column k along with the lid, turning with its edge."""
        W0, Wa, Wb = self.at(k, 0.0), self.at(k, -1.6), self.at(k, 1.6)
        p, a, b = W0 @ self.V, Wa @ self.V, Wb @ self.V
        A = np.stack([a - p, b - p], -1)  # (n, 3, 2)
        N = np.einsum("nij,nik->njk", A, A) + np.eye(2) * 4e-8
        x = np.linalg.solve(N, np.einsum("nij,ni->nj", A, X - p)[..., None])[..., 0]
        x = np.clip(x, -1.2, 1.2)
        D = lambda d: sp.diags(d)
        return (D(1 - x.sum(1)) @ W0 + D(x[:, 0]) @ Wa + D(x[:, 1]) @ Wb).tocsr().astype(np.float32)

    # ---- the eyeball under a point
    def on_ball(self, X, lift=0.0):
        q = X - self.c
        d = np.linalg.norm(q, axis=1, keepdims=True)
        u = q / d
        return self.c + u * (ball.surface_radius(np.arccos(np.clip(u[:, 2:3], -1, 1)), self.r) + np.reshape(lift, (-1, 1)) if np.ndim(lift) else ball.surface_radius(np.arccos(np.clip(u[:, 2:3], -1, 1)), self.r) + lift)

    def height(self, X):
        q = X - self.c
        d = np.linalg.norm(q, axis=1)
        return d - ball.surface_radius(np.arccos(np.clip(q[:, 2] / d, -1, 1)), self.r)

    def along(self, X, direction, dist):
        """Walk over the eyeball from X in a tangent direction."""
        u = geom.normalize(X - self.c)
        d = geom.normalize(direction - u * np.einsum("ni,ni->n", direction, u)[:, None])
        a = np.reshape(dist, (-1, 1)) / self.r
        return self.c + (u * np.cos(a) + d * np.sin(a)) * np.linalg.norm(X - self.c, axis=1, keepdims=True)

    def anchor(self, k, want):
        """Level at which the lid stands `want` metres above the eyeball (searching outward from the contact ring)."""
        t = np.linspace(.4, -2.6, 31)
        h = np.stack([self.height(self.at(k, np.full(len(k), q)) @ self.V) for q in t])
        hit = h >= np.reshape(want, (1, -1))
        i = np.where(hit.any(0), hit.argmax(0), len(t) - 1)
        i = np.maximum(i, 1)
        j = np.arange(len(k))
        f = np.clip((want - h[i - 1, j]) / np.maximum(h[i, j] - h[i - 1, j], 1e-7), 0, 1)
        return t[i - 1] + (t[i] - t[i - 1]) * f


@functools.lru_cache(maxsize=1)
def _skull():
    """A vertex that turns with the head but never moves with an expression."""
    b = model.base()
    move = np.asarray(abs(b.expr).sum(1)).reshape(-1, 3).sum(1)
    ids = np.unique(b.F[b.faces_of("head")])
    ids = ids[(move[ids] < 1e-9)]
    return int(ids[np.argmax(b.V[ids, 1])])


def _smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def _strip(name, role, X, W, material, closed, side, uv_scale=(1, 1)):
    """Mesh from an array of points (columns, rows, 3) with their weights."""
    n, m = X.shape[:2]
    F = ball.grid_faces(n, m, wrap=False)
    if closed:
        a, b = (n - 1) * m + np.arange(m - 1), np.arange(m - 1)
        F = np.concatenate([F, np.stack([a, b, b + 1, a + 1], 1)])
    F = F[:, ::-1] if side > 0 else F  # rows run from the lid to the eyeball
    u, v = np.meshgrid(np.linspace(0, 1, n + (1 if closed else 0)) * uv_scale[0], np.linspace(0, 1, m) * uv_scale[1], indexing="ij")
    uF = ball.grid_faces(n + (1 if closed else 0), m, wrap=False)
    uF = uF[:, ::-1] if side > 0 else uF
    me = Mesh(name, role, X.reshape(-1, 3).astype(np.float32), F.astype(np.int32), np.stack([u.ravel(), v.ravel()], 1).astype(np.float32), uF.astype(np.int32), material)
    return follow(me, W)


def lid_part(k):
    """1 on the lower lid, 0 on the upper lid, soft at the corners."""
    k = np.asarray(k, float) % COLS
    return _smoothstep(19.6, 22.0, k) * (1 - _smoothstep(39.2, 40.0, k))


def film(L, name, side, material, wet=.5, tears=0.0, per=6, rows=8):
    """The tear film: a hollow rim of water that runs along both lids, high below and low above."""
    n = int(COLS * per)
    k = np.arange(n) / per
    low = lid_part(k)
    corner = np.exp(-((((k + 20) % COLS) - 20) / 2.2) ** 2)  # the lake at the nose side
    outer = np.exp(-((k - 20.2) / 1.6) ** 2)
    size = (.16 + .24 * wet) * (.42 + .58 * low) + .10 * corner + .08 * outer
    pool = tears * (.10 + 1.05 * low * np.exp(-((k - 30.5) / 6.5) ** 2) + .25 * outer + .55 * corner)
    up, reach = (size * .75 + pool * .62) * 1e-3, (size * 1.25 + pool * 1.05) * 1e-3
    rim = L.at(k, np.zeros(n)) @ L.V
    base_h = np.maximum(L.height(rim), 0)
    t = L.anchor(k, base_h + up)
    A = L.at(k, t) @ L.V
    M = L.on_ball(rim, 0.0)
    o = rim - L.at(k, np.full(n, 1.2)) @ L.V
    for _ in range(3):
        o = .5 * o + .25 * (np.roll(o, 1, 0) + np.roll(o, -1, 0))
    E = L.on_ball(L.along(M, o, reach), -1.2e-5)
    A = A - geom.normalize(A - M) * 0 + geom.normalize(L.c - A) * 1.0e-5
    C = M + (.30 + .30 * min(tears, 1)) * (.5 * (A + E) - M)
    s = np.linspace(0, 1, rows)[None, :, None]
    X = (1 - s) ** 2 * A[:, None] + 2 * s * (1 - s) * C[:, None] + s * s * E[:, None]
    if tears > 0:  # brimming water bulges
        b = np.sin(np.pi * s) * (pool * .34e-3)[:, None, None]
        X = X + geom.normalize(X - L.c, 1e-9) * b
    W = L.tie(X.reshape(-1, 3), np.repeat(k, rows))
    return _strip(name, "tear_l" if side > 0 else "tear_r", X, W, material, True, side, (12, 1))


def edge(L, name, side, material, per=6, rows=7):
    """The moist edge between the lashes and the eyeball: a thin pink layer on the skin that fades out before the lashes."""
    n = int(COLS * per)
    k = np.arange(n) / per
    low = lid_part(k)
    far = -(1.15 + .75 * low)  # the lower edge is the one people see
    t = np.linspace(.15, 1, rows)[None] * far[:, None] + .25 * (1 - np.linspace(0, 1, rows))[None]
    kk = np.repeat(k, rows)
    W = L.at(kk, t.ravel())
    X = W @ L.V
    N = (W @ L.N) if getattr(L, "N", None) is not None else W @ model.vertex_normals(L.V.astype(np.float32), L.b)
    X = X + geom.normalize(np.asarray(N, np.float64)) * 2.2e-5
    m = _strip(name, "tear_l" if side > 0 else "tear_r", X.reshape(n, rows, 3), W, material, True, side)
    a = X.reshape(n, rows, 3)
    f = m.F[(n // 2 + n // 4) * (rows - 1) + rows // 2]
    if np.cross(m.V[f[1]] - m.V[f[0]], m.V[f[2]] - m.V[f[0]]) @ np.asarray(N)[f[0]] < 0:
        m.F, m.uvF = m.F[:, ::-1].copy(), m.uvF[:, ::-1].copy()
    return m


def edge_picture(seed, red=0.0, w=512, h=32, paint=None, dark=0.0):
    """Colour (linear) and opacity: u runs around the opening, v (upward) from the eyeball outward. paint: colour of a kohl pencil. dark: 0 fair .. 1
    very dark skin, whose lid rims are brown."""
    import cv2

    rng = np.random.default_rng((seed, 33))
    k = (np.arange(w) + .5) / w * COLS
    low = lid_part(k)[None]
    v = (1 - (np.arange(h) + .5) / h)[:, None]
    n = lambda c, d: cv2.resize(rng.standard_normal((d, c)).astype(np.float32), (w, h), interpolation=cv2.INTER_CUBIC)
    c = np.array([.60, .335, .28]) * (1 - dark * np.array([.70, .74, .75])) * (1 + .06 * n(60, 3))[..., None]
    q = .20 + .55 * max(red, -.3) + .10 * n(24, 2) + .22 * np.clip(1 - np.abs(n(90, 4)) * 4, 0, 1)
    c = c * np.exp(-np.clip(q, 0, 2)[..., None] * np.array([.10, .60, .58]))
    a = (1 - _smoothstep(.42, 1.0, v + .10 * n(40, 2))) * (.40 + .32 * low) * _smoothstep(0, .06, v + .05)
    if paint is not None:  # drawn on by hand: patchy, and thinner where the tears wash it off
        on = np.clip(_smoothstep(-.1, .45, v + .10 * n(30, 3)) * (.93 + .10 * n(70, 4)), 0, 1)[..., None]
        c, a = c + (np.asarray(paint, float) - c) * on, np.maximum(a, on[..., 0] * .92 * (1 - _smoothstep(.55, 1.0, v)))
    return np.clip(c, 0, 1).astype(np.float32), np.clip(a, 0, 1).astype(np.float32)


def skin_move(ch, expression, gaze):
    """How far every base vertex moves with these face shapes, including the contact of lids and eyeballs (as Character does it)."""
    from .. import sculpt

    return np.asarray(sculpt.face_points(ch, expression, gaze)[1], np.float64) - ch.shape.V


def settle(ch, m, rows, s, posed=True):
    """The water edge of a tear film has to end on the eyeball, but lids lift a little when they close or when the cornea turns away.

    posed: correct the points for the expression and gaze the character has now. Otherwise correct the blink shapes, so that a game
    gets the right film half way, where the eye is still open."""
    c, r = np.asarray(ch.shape.eye[s][0], np.float64), ch.shape.eye[s][1]
    f = np.linspace(0, 1, rows)[None, :, None]

    def lift(move, look):
        end = (m.V + m.bind @ move).reshape(-1, rows, 3)[:, -1]
        u = geom.normalize(end - c)
        to = c + u * (ball.surface_radius(np.arccos(np.clip(u @ look, -1, 1)), r) - 1.2e-5)[:, None]
        return ((to - end)[:, None] * f).reshape(-1, 3)

    if posed:
        now = {k: w for k, w in ch.expression().items() if w}
        gaze = ch.gaze()
        if now or abs(gaze[s][2] - 1) > 1e-6:
            move = ch.cached("eyes.skin_move", lambda: skin_move(ch, now, gaze), now, [g.tolist() for g in gaze.values()], id(ch.shape))
            m.V = (m.V + lift(move, gaze[s])).astype(np.float32)
        return m
    n = "eyeBlinkLeft" if s == "l" else "eyeBlinkRight"
    if n in m.morphs:
        # a game adds half of the whole shape, and tiers.fit_lids puts the lid contact of the closed eye into that shape
        b = model.base()
        half = b.expr[:, b.expr_names.index(n)].toarray().reshape(-1, 3) + tiers.lid_shapes(ch).get(n, 0)
        D = np.zeros((len(m.V), 3))
        i, d = m.morphs[n]
        D[i] = d
        D += 2 * lift(.5 * half, np.array([0, 0, 1.0]))
        i = np.nonzero(np.abs(D).max(1) > 2e-6)[0]
        m.morphs[n] = (i.astype(np.int32), D[i].astype(np.float32))
    return m


P0, P1, Q1 = -2.5, 5.2, 3.2  # extent of the corner piece in mm: toward the nose, toward the iris, up and down


def _corner_form(p, q, rng, size=0.0):
    """Height of the inner corner above the eyeball, as a share of the lid height, plus where it is mound (1) or fold."""
    w = 1.45 + .22 * size
    e = np.hypot(np.where(p < .1, p / 2.0, (p - .1) / (1.25 + .2 * size)), (q + .05 * p) / w)
    mound = np.clip(1 - e ** 2.6, 0, 1) ** .62
    bow = p - 2.35 + .16 * q * q  # crescent beside it
    fold = np.exp(-(bow / np.where(bow > 0, .80, .36)) ** 2) * np.clip(1.25 - np.abs(q / 2.9) ** 3, 0, 1)
    rough = np.zeros_like(p)
    for f, a in ((1.7, .10), (3.1, .07), (5.6, .035)):
        ph = rng.uniform(0, 6.28, 4)
        rough += a * np.sin(p * f + ph[0] + 1.2 * np.sin(q * f * 1.3 + ph[1])) * np.sin(q * f * 1.2 + ph[2] + 1.1 * np.sin(p * f + ph[3]))
    return mound, fold, rough


def corner_picture(seed, red=0.0, size=256, white=None, dark=0.0):
    """Colour (linear) and opacity of the inner corner. u runs toward the iris, v upward."""
    import cv2

    rng = np.random.default_rng((seed, 31))
    v, u = np.meshgrid(1 - (np.arange(size) + .5) / size, (np.arange(size) + .5) / size, indexing="ij")
    p, q = P0 + (P1 - P0) * u, Q1 * (2 * v - 1)
    n = lambda c: cv2.resize(rng.standard_normal((c, c)).astype(np.float32), (size, size), interpolation=cv2.INTER_CUBIC)
    mound, fold, _ = _corner_form(p, q, np.random.default_rng(seed))
    deep, pale, white = np.array([.57, .275, .230]), np.array([.69, .445, .365]), np.array([.72, .60, .555] if white is None else white)
    c = (deep + (pale - deep) * np.clip(mound * (.80 + .22 * n(8) + .22 * n(26)), 0, 1)[..., None]) * (1 - dark * np.array([.40, .46, .46]))
    c = c + (white - c) * (_smoothstep(1.5, 4.0, p) * .92)[..., None]
    vein = np.clip(1 - np.abs(n(12) + .5 * n(28)) * 5, 0, 1) ** 2 * _smoothstep(1.2, 2.2, p)
    q_ = .30 * vein + (.12 + .5 * max(red, -.2)) * (1 - .75 * _smoothstep(1.8, 4.0, p))
    c = c * np.exp(-q_[..., None] * np.array([.12, .62, .60])) * (1 + .04 * n(70))[..., None]
    al = _smoothstep(4.0, 2.2, p + .18 * n(7) - .12 * q * q)
    al = al * (1 - _smoothstep(.62 * Q1, .93 * Q1, np.abs(q)) * _smoothstep(.2, 1.3, p))  # no visible border above and below
    return np.clip(c, 0, 1).astype(np.float32), np.clip(al, 0, 1).astype(np.float32)


def corner(L, name, side, material, size=0.0, across=48, along=40, seed=0):
    """The caruncle (a small bumpy mound) and the fold of conjunctiva beside it. Its edges disappear under the lids."""
    pt = lambda k, t: (L.at(np.atleast_1d(np.asarray(k, float)), np.full(np.size(k), float(t))) @ L.V)
    rim0 = pt([38.6, 39.4, .2, 1.0], 0).mean(0)
    end = pt([.8, 1.6, 2.4], -5).mean(0)
    edge = np.concatenate([pt([3.0, 3.6], -2), pt([35.0, 35.6], -2)])
    top = float(np.clip(np.sort(L.height(edge))[:3].mean(), .7e-3, 2.4e-3)) * (1.04 + .22 * size)
    mid = end + .40 * (rim0 - end)
    u0 = geom.normalize(mid - L.c)
    e1 = rim0 - end
    e1 = geom.normalize(e1 - u0 * (e1 @ u0) + np.array([side * .25e-3, 0, 0]))
    e1 = geom.normalize(e1 - u0 * (e1 @ u0))
    e2 = np.cross(u0, e1) * side
    p, q = np.meshgrid(np.linspace(P0, P1, across), np.linspace(-Q1, Q1, along), indexing="ij")
    mound, fold, rough = _corner_form(p, q, np.random.default_rng(seed), size)
    d = np.hypot(p, q) / (L.r * 1000)
    g = np.where(d > 1e-9, np.sin(d) / np.maximum(np.hypot(p, q), 1e-9), 1 / (L.r * 1000))
    D = u0 * np.cos(d)[..., None] + (e1 * p[..., None] + e2 * q[..., None]) * g[..., None]
    X = L.on_ball(L.c + D.reshape(-1, 3) * L.r)
    low = _smoothstep(1.9, -.6, p)  # the floor rises toward the nose, where the eyeball curves away behind the skin
    h = top * (mound * (1 + .55 * rough) * .52 + .50 * low * np.clip(1.15 - (q / 2.0) ** 2, 0, 1)) + (.07 + .25 * fold * (1 + .3 * rough)) * 1e-3
    X = X + geom.normalize(X - L.c) * h.reshape(-1, 1)
    # columns of the ring that each point follows
    ks = np.linspace(33.5, 45.5, 97)
    R = L.at(ks, np.zeros(len(ks))) @ L.V
    k = ks[np.argmin(((X[:, None] - R[None]) ** 2).sum(-1), 1)]
    # near the iris the tissue lies on the eyeball and does not move with the lids: tie it to a point of the skull instead
    f = _smoothstep(2.4, .6, p).ravel().astype(np.float32)
    still = sp.csr_matrix((1 - f, (np.arange(len(X)), np.full(len(X), _skull()))), shape=(len(X), L.b.nv))
    m = _strip(name, "tear_l" if side > 0 else "tear_r", X.reshape(across, along, 3), (sp.diags(f) @ L.tie(X, k) + still).tocsr(), material, False, side)
    m.F, m.uvF = m.F[:, ::-1].copy(), m.uvF[:, ::-1].copy()
    return m


def tracks(ch, name, side, material, amount, rng, step=.5e-3, across=9, detail=1.0):
    """Tears that ran down the cheek: a flat stream that follows the skin downhill and ends in a hanging drop."""
    b = model.base()
    V = ch.shape.V.astype(np.float64)
    L = Lids(ch, "l" if side > 0 else "r")
    near = b.faces_of("head")
    cen = V[b.F[near]].mean(1)
    near = near[(np.abs(cen - L.c).max(1) < .11) & (cen[:, 2] > L.c[2] - .06) & (cen[:, 0] * side > -.015)]
    surf = geom.Surface(V, b.F[near])
    N = model.vertex_normals(ch.shape.V, b)
    runs = [(29.5 + rng.uniform(-1.5, 1.5), 1.0)] + ([(35.0 + rng.uniform(-.6, .6), .8)] if amount > .6 else [])
    out = []
    for col, k in runs:
        X = (L.at([col], [-1.9]) @ L.V)[0]
        n_steps = int((.012 + .075 * amount * k) / step)
        P, D = [], np.array([0, -1.0, 0])
        drift = rng.uniform(-.10, .10)
        for i in range(n_steps):
            tri, bary, _, pt = surf.closest(X[None])
            n = geom.normalize(np.einsum("k,kd->d", bary[0], N[surf.T[tri[0]]].astype(float)))
            P.append((pt[0], n))
            g = np.array([drift + .16 * np.sin(i * step * 420 + col) + .10 * np.sin(i * step * 1100 + 2 * col), -1.0, 0])
            g = g - n * (g @ n)
            D = geom.normalize(.80 * D + .20 * geom.normalize(g))
            X = pt[0] + D * step
        C, NN = np.array([p for p, _ in P]), np.array([n for _, n in P])
        for _ in range(4):
            C[1:-1] = .5 * C[1:-1] + .25 * (C[2:] + C[:-2])
            NN[1:-1] = .5 * NN[1:-1] + .25 * (NN[2:] + NN[:-2])
        keep = np.unique(np.linspace(0, len(C) - 1, max(int(len(C) * detail), 8)).astype(int))
        C, NN = C[keep], geom.normalize(NN[keep])
        T = geom.normalize(np.gradient(C, axis=0))
        B = geom.normalize(np.cross(T, NN))
        s = np.linspace(0, 1, len(C)) * (len(P) * step)  # metres run
        end = s[-1]
        w = .55e-3 * (1 + .30 * np.sin(s * 520 + col) + .22 * np.sin(s * 1270)) * _smoothstep(0, .004, s) + .15e-3
        h = .10e-3 * (1 + .4 * np.sin(s * 700 + 1))
        for at, size in [(end - .0017, 1.0)] + [(end * f, q) for f, q in ((.42, .55), (.70, .40)) if amount > .45]:
            e = np.exp(-np.where(s < at, (at - s) / (.0030 * size), (s - at) / (.0011 * size)) ** 2)
            w, h = w + 1.05e-3 * size * e, h + .85e-3 * size * e
        close = np.clip((end - s) / .0009, 0, 1) ** .5
        w, h = w * close + 1e-6, h * close
        u = np.linspace(-1, 1, across)
        X = C[:, None] + B[:, None] * (w[:, None] * u)[..., None]
        flat = surf.closest(X.reshape(-1, 3))[3].reshape(X.shape)
        prof = np.sqrt(np.clip(1 - u ** 2, 0, 1)) ** 1.15
        X = flat + NN[:, None] * (h[:, None] * prof - .035e-3)[..., None]
        out.append(X)
    me = None
    for i, X in enumerate(out):
        W = tiers.stick(X.reshape(-1, 3), V=ch.shape.V)
        m = _strip(f"{name}_{i}" if i else name, "tear_l" if side > 0 else "tear_r", X, W, material, False, 1)
        n0 = geom.vertex_normals(m.V, m.F)
        c = geom.normalize(X.mean((0, 1)) - np.array([0, L.c[1], 0]))
        if (n0 @ c).mean() < 0:
            m.F, m.uvF = m.F[:, ::-1].copy(), m.uvF[:, ::-1].copy()
        yield m
