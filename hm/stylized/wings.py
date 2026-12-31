"""Wings for tier 5, drawn for few triangles instead of reduced from the real ones: big pointed feathers that lie like roof tiles, a row of short ones over them, a rounded arm; or four clear leaves.

    add(fig)    feather, dragonfly and lacewing wings of hm/fantasy/wings.py (same place, same size, same spread, same colour)

Places are centimetres on the sheet of a real wing (hm/fantasy/wings.py: u outwards, w up, n away from the back), moved with the little body at the end."""
from __future__ import annotations

import numpy as np

from .. import model
from ..fantasy import wings as W
from . import palette as PL


def _mix(a, b, k):
    return np.asarray(a, float) * (1 - k) + np.asarray(b, float) * k


def _white(c, k):
    return np.clip(_mix(c, (.93, .92, .90), k), .01, .93)


def _feather(b, a, L, w, n, roll, camber, split, tip):
    """One pointed feather with a fold along its shaft: 6 points (u, w, n), its triangles, and which of them are the tip"""
    d = np.array([np.cos(a), np.sin(a)])
    q = np.array([-d[1], d[0]])
    at = lambda y, x, h: [*(b + d * y * L + q * x * w), n + np.tan(np.radians(roll)) * x * w + h]
    P = [at(0, -.42, 0), at(0, .42, 0), at(split, -1, -camber), at(split, 1, -camber), at(split, 0, camber), at(1, tip, 0)]
    return np.array(P), [(0, 1, 4), (0, 4, 2), (1, 3, 4), (2, 4, 5), (4, 3, 5)], [0, 0, 0, 1, 1]


def feathers(fig, side, root):
    """[(points in metres of the real body, triangles, colours)] of one wing"""
    ch, v = fig.ch, fig.ch.values
    base, dark = (np.array(c, float) for c in W._colour(ch)[:2])
    bright = float(base @ [.2126, .7152, .0722])
    deep = _mix(base, dark, .55 if bright < .5 else .38)
    long_, short_, arm = _mix(base, dark, .10), _white(base, .10), _white(base, .34 if bright > .15 else .12)
    key = lambda c: PL.key("cloth", c)
    k = float(np.clip(ch.height_cm / 172, .75, 1.25)) * 1.4 ** float(v["grown_wings.size"])
    spread = float(np.clip(v["grown_wings.spread"] * .92 + .08, 0, 1))  # never quite shut: the outline is what is seen from far
    sheet = W._Sheet(root, side, spread, k)
    E, I, _ = W._edge(spread)
    at = lambda s, M: np.array([np.interp(s * 239, np.arange(240), M[:, c]) for c in range(2)])
    way = lambda s: np.interp(s, [0, .3, .6, .8, 1], np.array([-93, -91, -89, -86.5, -83]) * (1 - spread) + np.array([-98, -92, -80, -58, -14]) * spread)
    long = lambda s: np.interp(s, [0, .10, .30, .50, .66, .78, .88, .95, 1], np.array([20, 34, 50, 60, 76, 98, 106, 98, 80]) * (1 - spread) + np.array([22, 34, 46, 52, 62, 82, 92, 88, 72]) * spread)
    out = []

    def put(P, F, keys, face=0):
        """face 1 / -1: turned away from the back / towards it (0: as the triangles are). Two faces never lie in one place: engines that draw both sides would let them flicker"""
        P, F = np.asarray(P, float), np.asarray(F, int)
        X = sheet(P[:, 0], P[:, 1], P[:, 2] + .14 * face)
        if face:
            n = np.cross(X[F[:, 1]] - X[F[:, 0]], X[F[:, 2]] - X[F[:, 0]])
            away = (sheet(P[:, 0], P[:, 1], P[:, 2] + 1) - sheet(P[:, 0], P[:, 1], P[:, 2] - 1))[F].mean(1)
            t = (n * away).sum(1) * face < 0
            F[t] = F[t][:, ::-1]
        elif side < 0:
            F = F[:, ::-1]
        out.append((X, F, keys))

    n = 10 if fig.budget >= 2000 else 7 if fig.budget >= 1000 else 5
    crowd = fig.budget < 700
    wear = float(v["grown_wings.wear"])
    rng = ch.rng("low poly", "wings", int(side > 0))
    for row, m in (("flight", n), ("cover", 0 if crowd else n - 2)):
        s = np.linspace(.06, .975, m) if row == "flight" else np.linspace(.10, .90, m)
        for i, x in enumerate(s):
            b = at(x, E) + at(x, I) * (np.interp(x, [0, .7, 1], [5.0, 4.0, 1.2]) if row == "flight" else np.interp(x, [0, .7, 1], [3.4, 2.8, 1.0]))
            L = long(x) * (1 if row == "flight" else .40) * (1 - .10 * wear * rng.random() - (.05 if i % 2 else 0))
            gap = np.linalg.norm(at(min(x + .5 / m, 1), E) - at(max(x - .5 / m, 0), E))
            w = max(gap * np.interp(spread, [0, 1], [.78, .66]), 4.0) * (1.12 if row == "cover" else 1.0)
            a = np.radians(way(x) + (rng.normal(0, 5) if wear > .6 else 0))
            if row == "flight":
                P, F, t = _feather(b, a, L, w, .25, 9, .5, .66, -.15)
                put(P, F, [key(deep) if q else key(long_) for q in t], 1)
                put(P, F, [key(_mix(deep, dark, .15)) if q else key(_mix(long_, dark, .10)) for q in t], -1)
            else:
                for face in (1, -1):
                    P, F, t = _feather(b, a, L, w, 0, 9 * face, .5, .55, 0)
                    P[:, 2] = face * (P[:, 2] * face + np.array([1.5, 1.5, 1.5, 1.5, 1.5, .9]))
                    put(P, F, [key(short_)] * len(F), face)
    # the arm: four sides, thick at the body, thin at the hand
    s = np.linspace(0, 1, 7 if not crowd else 4)
    ring, F = [], []
    for x in s:
        c, j = at(x, E), at(x, I)
        h, th = np.interp(x, [0, .25, .7, 1], [6.4, 7.4, 6.0, 2.0]), np.interp(x, [0, .25, .7, 1], [2.6, 2.6, 1.9, .6])
        ring += [[*(c - j * .6), 0], [*(c + j * h * .42), th], [*(c + j * h), .4], [*(c + j * h * .42), -th]]
    for i in range(len(s) - 1):
        F += [(4 * i + j, 4 * i + (j + 1) % 4, 4 * i + 4 + (j + 1) % 4, 4 * i + 4 + j) for j in range(4)]
    F += [(0, 3, 2, 1), (4 * len(s) - 4, 4 * len(s) - 3, 4 * len(s) - 2, 4 * len(s) - 1)]
    F = np.array(F)
    put(ring, np.concatenate([F[:, :3], F[:, [0, 2, 3]]])[:, ::-1], [key(arm)] * (2 * len(F)))
    return out


def leaves(fig, side, root, style):
    """Four clear wings of an insect: each a fan of flat planes between a dark front vein and a pale trailing edge"""
    from .. import geom

    ch, v = fig.ch, fig.ch.values
    c = v["grown_wings.color"]
    film = np.array(W._lin(c)) if c else np.array([(.42, .62, .60), (.62, .56, .70), (.60, .66, .46)][int(ch.rng("wings colour").integers(3))])
    pale, vein = _white(film, .45), _mix(film, (.10, .08, .06), .55)
    key = lambda c: PL.key("cloth", c)
    k = float(np.clip(ch.height_cm / 158, .75, 1.3)) * 1.4 ** float(v["grown_wings.size"])
    out = []
    for hind in (0, 1):
        L, H, at, lift, turn = W.SPAN[style][hind]
        H = H * 1.25  # broader than life: a needle disappears at this size
        p = float(v["grown_wings.spread"])
        e, z = np.radians(lift + (8 - 16 * hind) * p), np.radians(turn - 24 + (14 if hind else 30) * p)
        a = np.array([side * np.cos(e) * np.sin(z), np.sin(e), -np.cos(e) * np.cos(z)])
        b = geom.normalize(np.array([0, 1.0, 0]) - a * a[1])
        n = np.cross(a, b) * side
        t = np.array([0, .16, .40, .68, .90, 1.0]) if fig.budget >= 1000 else np.array([0, .3, .75, 1.0])
        top, low = W._outline(style, hind, t)
        top, low = np.asarray(top) * 1.25, np.asarray(low) * 1.25
        start = root + np.array([0, -2.6 * hind, 0]) * .01 * k
        P, m = [], len(t)
        for y, q in ((top, 1.0), (.70 * top + .30 * low, .7), (low, 0)):
            P.append(start + ((t * L + .4)[:, None] * a + y[:, None] * b + ((-3.0 * t ** 2 + .9 * np.sin(5 * t + 3 * q)) * (1.0))[:, None] * n) * .01 * k)
        P = np.concatenate(P)
        F, keys = [], []
        for r in (0, 1):
            for i in range(m - 1):
                f = (r * m + i, r * m + i + 1, (r + 1) * m + i + 1, (r + 1) * m + i)
                F += [f[:3], (f[0], f[2], f[3])]
                keys += [key(vein if r == 0 else pale if (i + hind) % 2 else film)] * 2
        F, m = np.array(F), geom.vertex_normals(P, np.array(F))
        out.append((P + m * .0008, F, keys)), out.append((P - m * .0008, F[:, ::-1], keys))
    return out


def add(fig):
    from ..fantasy.parts import ground

    ch, style = fig.ch, fig.ch.values.get("grown_wings.style", "none")
    if style == "none":
        return
    b = model.base()
    for side in (1, -1):
        T = ground(np.array(W.ROOT[style]) * [side, 1, 1])
        root = np.asarray(T @ ch.shape.V.astype(float))[0]
        w = np.asarray((T @ b.weights).todense(), np.float32).reshape(1, -1)
        for i, (P, F, keys) in enumerate(feathers(fig, side, root + np.array([0, 0, .006])) if style == "feather" else leaves(fig, side, root, style)):
            X = np.repeat(w, len(P), 0)
            fig.kit.add(fig.move(P, X), X, F, keys, "being", 1000 + i)
