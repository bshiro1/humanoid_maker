"""Hair tucked behind the ears.

A tucked hair is laid, not marched: from its root along the skull to a lane above the root of the ear, round behind it, and only from there it falls.
Lanes are ordered (hair from the temple lies next to the ear, hair from further back further back), so nothing crosses. The surface under it is the
head WITHOUT ears (`Field.bare`): with ears in the distance grid the hair climbs over them and hides them.
Angles are measured round the ear in the side view: 0 = towards the face, 90 = up, 180 = back."""
from __future__ import annotations

import functools

import numpy as np

from .. import model
from . import kernels as K
from . import space as S

sstep, nrm = S.sstep, S.nrm
LAST = 208.0  # degrees: here the hair lets go and hangs


@functools.lru_cache(maxsize=1)
def _ring():
    """Vertices around the root of each ear."""
    b = model.base()
    g = np.zeros(len(b.V), bool)
    g[b.group("ears")] = True
    f = b.F[b.faces_of("head", "body")]
    e = f[g[f].any(1) & ~g[f].all(1)]
    r = np.unique(e[g[e]])
    x = S.template()["H"][r, 0]
    return {1: r[x > 0], -1: r[x < 0]}


class Ear:
    """Where one ear sits on this head: centre (z, y) and the radius of its root in every direction."""

    def __init__(self, F, sd):
        h = F.h(F.V[_ring()[sd]])
        self.sd, self.x = sd, float(np.abs(h[:, 0]).max())
        self.c = np.array([.5 * (h[:, 2].min() + h[:, 2].max()), .5 * (h[:, 1].min() + h[:, 1].max())])
        a, r = self.polar(h)
        g = np.arange(0, 360, 10.0)
        d = np.abs((a[None] - g[:, None] + 180) % 360 - 180)
        w = np.exp(-(d / 14) ** 2)
        self.g, self.e = np.append(g, 360), None
        e = (w * r).sum(1) / w.sum(1)
        self.e = np.append(e, e[0])

    def polar(self, h):
        d = np.stack([h[..., 2], h[..., 1]], -1) - self.c
        return np.degrees(np.arctan2(d[..., 1], d[..., 0])) % 360, np.linalg.norm(d, axis=-1)

    def root(self, a):
        return np.interp(np.asarray(a) % 360, self.g, self.e)

    def at(self, a, r):
        t = np.radians(a)
        return np.stack([np.full(np.shape(a), self.sd * self.x), self.c[1] + r * np.sin(t), self.c[0] + r * np.cos(t)], -1)


def choose(F, o, side, h, L, e, in_fr, UL, U):
    """who: 0 = not tucked, 1 / -1 = laid behind that ear. wisp: short hairs in front of the ear. bare: hair that passes the ear on the inside."""
    who, wisp, bare = np.zeros(len(h), int), np.zeros(len(h), bool), np.zeros(len(h), bool)
    for sd in o["tuck"]:
        ear = Ear(F, sd)
        a, r = ear.polar(h)
        on = (side == sd) & (h[:, 0] * sd > -1.5) & ~in_fr
        a = np.where(h[:, 1] < ear.c[1] - 1, 300, a)
        stay = (UL[:, 5] < (.055 if o["tier"] == 1 else .035)) & (e < 1.3) & (h[:, 1] > 11.5)  # a lock or two stays beside the face
        low = on & ((a < 24) | (a > 280)) & (h[:, 2] > ear.c[0])
        wisp |= low
        last = 124 - 22 * sstep(5, .5, np.abs(h[:, 0])) + 16 * (U[:, 1] - .5) + 8 * S.vnoise(h, 2.0, 91)  # no line on the crown between hair that goes round the ear and hair that falls back
        who = np.where(on & ~low & ~stay & (a < last) & (L > .09), sd, who)
        bare |= on & ~low & ~stay
    return who, wisp, bare


def lay(F, P0, h, who, off, U, lead=None):
    """Curves from the roots to behind the ear. off(s, u) comes from the style. Returns points (N, M, 3) and their lengths."""
    N = len(h)
    W = np.empty((N, 4, 3))
    W[:, 0] = h
    room = np.empty((N, 4))
    for sd in (1, -1):
        m = np.nonzero(who == sd)[0]
        if not len(m):
            continue
        ear = Ear(F, sd)
        a0, r0 = ear.polar(h[m])
        lane = np.clip((a0 - 24) / 104, 0, 1) + .05 * U[m, 0]
        far = np.clip((r0 - ear.root(a0)) / 9, 0, 1)
        a1 = np.maximum(98.0, a0 + .30 * (LAST - a0))
        a2 = a1 + .52 * (LAST - a1)
        r = None
        for j, a in ((1, a1), (2, a2), (3, np.full(len(m), LAST))):
            want = .22 + (3.3, 2.9, 2.7)[j - 1] * lane ** 1.15
            r = np.minimum(want, np.maximum((r0 - ear.root(a0)) * (.95 if j == 1 else 1), .22)) if j == 1 else np.minimum(want, r + .3)
            W[m, j] = ear.at(a, ear.root(a) + r)
            room[m, j] = .0016 + .0030 * r + .0012 * far
        room[m, 0] = .012
    W[:, 1:] = F.h(_down(F, F.back(W[:, 1:].reshape(-1, 3)), .001)).reshape(N, 3, 3)
    # a smooth curve through the four points, as directions from the middle of the skull
    V = W - S.CENTRE
    k = np.concatenate([np.zeros((N, 1)), np.cumsum(np.linalg.norm(np.diff(V, axis=1), axis=2) ** .6, 1)], 1)
    d = np.diff(V, axis=1) / np.diff(k, axis=1)[..., None]
    hk = np.diff(k, axis=1)[..., None]
    T = np.empty((N, 4, 3))
    T[:, 1:3] = (d[:, :-1] * hk[:, 1:] + d[:, 1:] * hk[:, :-1]) / (hk[:, :-1] + hk[:, 1:])
    T[:, 0] = 1.35 * d[:, 0] - .35 * T[:, 1]
    if lead is not None:
        w = lead[1][:, None]
        T[:, 0] = T[:, 0] * (1 - w) + nrm(lead[0] @ F.A[:, :3].T) * np.linalg.norm(T[:, 0], axis=1, keepdims=True) * w
    T[:, 3] = np.array([0, -1.0, .05]) * np.linalg.norm(d[:, 2], axis=1, keepdims=True)
    R = np.linalg.norm(V, axis=2)
    seg, out, rm = (14, 6, 6), [], []
    for j in range(3):
        t = (np.arange(seg[j] + (j == 2)) / seg[j])[None, :, None]
        a, b, c = V[:, j, None], V[:, j + 1, None], hk[:, j, None]
        q = (1 + 2 * t) * (1 - t) ** 2 * a + t * (1 - t) ** 2 * c * T[:, j, None] + t * t * (3 - 2 * t) * b + t * t * (t - 1) * c * T[:, j + 1, None]
        q = q * ((R[:, j, None] * (1 - t[..., 0]) + R[:, j + 1, None] * t[..., 0]) / np.linalg.norm(q, axis=2))[..., None]
        out.append(q + S.CENTRE)
        rm.append(room[:, j, None] * (1 - t[..., 0]) + room[:, j + 1, None] * t[..., 0])
    Q, rm = np.concatenate(out, 1), np.concatenate(rm, 1)
    n = Q.shape[1]
    X = F.back(Q.reshape(-1, 3)).reshape(N, n, 3)
    X[:, 0] = P0
    X[:, 1:] = _down(F, X[:, 1:].reshape(-1, 3), .001).reshape(N, n - 1, 3)
    s = np.concatenate([np.zeros((N, 1)), np.cumsum(np.linalg.norm(np.diff(X, axis=1), axis=2), 1)], 1)
    X[:, 1:] = _down(F, X[:, 1:].reshape(-1, 3), np.minimum(off(s), rm)[:, 1:].reshape(-1)).reshape(N, n - 1, 3)
    return X, np.linalg.norm(np.diff(X, axis=1), axis=2).sum(1)


def _down(F, X, off, rounds=3):
    """Put points at a height above the skin of the head without ears."""
    X = np.array(X, np.float64)
    for _ in range(rounds):
        d, n = F.sdf(X, F.bare)
        X += n * (off - d)[:, None]
    return X


def near_ear(F, P, who):
    """1 beside the ear, 0 three centimetres away from it: there curls, frizz and wandering hairs are pressed flat."""
    H = F.h(P.reshape(-1, 3)).reshape(P.shape)
    w = np.zeros(P.shape[:2])
    for sd in (1, -1):
        m = who == sd
        if m.any():
            ear = Ear(F, sd)
            a, r = ear.polar(H[m])
            w[m] = sstep(3.4, 1.2, r - ear.root(a))
    return w


def march(F, p, d0, Q, M, comb, go, gi, step, h, who, bare, U, out, lead=None):
    """engine.free's walk, with the tucked hairs laid round the ear first and marched from there."""
    for m, g in ((~bare, F.grids), (bare & (who == 0), F.bare)):
        o = np.empty((int(m.sum()), M, 3), np.float32)
        K.march(p[m], d0[m], Q[m], M, comb, go, gi, F.A, *g, step, o)
        out[m] = o
    t = np.nonzero(who != 0)[0]
    if not len(t):
        return
    C = K.COL
    q = Q[t].copy()
    col = lambda k: q[:, C[k]][:, None]

    def off(s):
        return .0005 + (col("clear") - .0005) * sstep(0, 1, s / (.02 + 12 * col("clear"))) + np.minimum(s * col("layer"), col("lmax")) * (.15 + .85 * col("u"))

    X, l0 = lay(F, p[t], h[t], who[t], off, U[t], None if lead is None else (lead[0][t], lead[1][t]))
    L = q[:, C["L"]].copy()
    rest = np.maximum(L - l0, .012)
    q[:, C["L"]] = rest
    for k, v in (("r0", 0), ("r1", 0), ("g0", -.02), ("g1", .0), ("hold", .004), ("floor", .0), ("layer", 0), ("turn", 0)):
        q[:, C[k]] = v
    d, _ = F.sdf(X[:, -1], F.bare)
    q[:, C["clear"]] = np.maximum(np.minimum(d, .004), .0006)
    M2 = M
    Y = np.empty((len(t), M2, 3), np.float32)
    e = X[:, -1] - X[:, -2]
    K.march(X[:, -1].copy(), nrm(e), q, M2, comb, go, gi, F.A, *F.bare, step, Y)
    Z = np.concatenate([X, Y[:, 1:]], 1).astype(np.float32)
    Lt = L.astype(np.float64).copy()
    o = np.empty((len(t), M, 3), np.float32)
    K.resample(Z, Lt, M, o, 1.0)
    out[t] = o
