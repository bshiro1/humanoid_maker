"""Building blocks beyond trunk, sleeves and legs: skirts, pressed pleats, hoods, lapels. Same rules as blocks.py: table coordinates in metres, panels sewn point by point."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from hm import geom

from .blocks import MIR, along, arc, bezier, cells, ease_curve, half_outline, length, resample, split_at_side
from .finish import coons_flat
from .garment import Garment, Seg

Y = np.array([0, 1.0, 0])


# ---------------------------------------------------------------- helpers
def walk(S, N, P, D, dist, step=.008):
    """Paths over a surface: from the points P in the directions D for dist metres. Returns places (steps + 1, n, 3), normals and the length of one step."""
    k = cells(dist, step, 2)

    def at(p):
        tri, b, _, q = S.closest(p, max_dist=.3)
        return q, geom.normalize(np.einsum("nk,nkd->nd", b, N[S.T[tri]]))

    q, n = at(np.asarray(P, float))
    X, M = [q], [n]
    d = geom.normalize(D - n * np.einsum("nd,nd->n", D, n)[:, None])
    for _ in range(k):
        q, n = at(X[-1] + d * dist / k)
        e = .5 * d + .5 * geom.normalize(q - X[-1] + 1e-12)
        d = geom.normalize(e - n * np.einsum("nd,nd->n", e, n)[:, None])
        X.append(q), M.append(n)
    return np.array(X), np.array(M), dist / k


def between(A, m, i):
    """Values of A (rows, columns, k) at broken row and column numbers."""
    m, i = np.clip(m, 0, A.shape[0] - 1 - 1e-9), np.clip(i, 0, A.shape[1] - 1 - 1e-9)
    a, b = m.astype(int), i.astype(int)
    u, v = (m - a)[..., None], (i - b)[..., None]
    return (A[a, b] * (1 - v) + A[a, b + 1] * v) * (1 - u) + (A[a + 1, b] * (1 - v) + A[a + 1, b + 1] * v) * u


def even_grid(A, rounds=80):
    A = np.array(A, float)
    for _ in range(rounds):
        A[1:-1, 1:-1] = .25 * (A[:-2, 1:-1] + A[2:, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:])
    return A


def ring_at(who, y, circ, least, share, out=0.0):
    """Places on the outline around the body, share 0 at the right side, .25 front, .5 left, .75 back; out: metres further away from the body."""
    h = half_outline(who, y, circ, least)
    P = np.vstack([h, (h * [-1, 1])[::-1][1:]])  # front, left, back, right, front
    l = arc(P)
    t = ((np.asarray(share, float) + .75) % 1.0) * l[-1]
    q = np.stack([np.interp(t, l, P[:, k]) for k in (0, 1)], 1)
    T = np.gradient(gaussian_filter1d(P[:-1], 4, axis=0, mode="wrap"), axis=0)
    T = geom.normalize(np.stack([np.interp(t, l[:-1], T[:, k]) for k in (0, 1)], 1))
    q = q + np.stack([-T[:, 1], T[:, 0]], 1) * np.broadcast_to(out, t.shape)[:, None]
    return np.stack([q[:, 0], np.full(len(q), float(y)), q[:, 1]], 1), l[-1]


# ---------------------------------------------------------------- skirts
def skirt_rings(who, p):
    """Way down from the waist seam along the cloth -> height on the body and circumference. p: top waist length flare ease gap."""
    L, k, ease, air = p["length"], p.get("flare", .3), p.get("ease", .045), 2 * np.pi * p.get("gap", .0035)
    n = max(20, int(L / .008))
    d, y, c, dh = np.linspace(0, L, n + 1), np.empty(n + 1), np.empty(n + 1), None
    y[0], c[0] = p["top"], p["waist"]
    for i in range(n):
        h, at = d[1], y[i] - d[1]
        if at > who.hip_y:
            need = max(who.girth(at) + air + ease * float(ease_curve((p["top"] - at) / max(p["top"] - who.hip_y, .02))), c[0])
        else:
            dh = d[i] if dh is None else dh
            need = who.hip + air + ease + k * (d[i + 1] - dh)
        c[i + 1] = max(need, c[0] + k * d[i + 1]) if k > 0 else need
        r = (c[i + 1] - c[i]) / (2 * np.pi)
        y[i + 1] = y[i] - np.sqrt(max(h * h - r * r, (.3 * h) ** 2))
    c[1:] = gaussian_filter1d(c, 2, mode="nearest")[1:]
    return d, y, c, L if dh is None else dh


def skirt(G: Garment, p, s):
    """Front and back of a skirt, table: x 0 in the middle, y 0 at the waist seam, negative down. Lines waist and hem. gather: cloth compared with the waist seam."""
    who, least, L = G.who, p.get("least", .006), p["length"]
    d, y, c, dh = skirt_rings(who, p)
    R, C = cells(L, s, 8), cells(np.interp(.6 * L, d, c) / 4 * p.get("gather", 1), s, 10)
    D = np.linspace(0, L, R + 1)
    H, K = np.interp(D, d, y), np.interp(D, d, c)
    ch = float(np.interp(dh, d, c))
    k = (c[-1] - ch) / max(L - dh, .05)
    rad = ch / k + (D - dh) if k > .05 else None  # a flared skirt is part of a ring on the table
    t = who.torso(who.hip_y)
    zs = .5 * (t[:, 1].max() + t[:, 1].min())
    u = np.linspace(0, 1, C + 1)
    out = {}
    for front in (True, False):
        Q, X = np.zeros((R + 1, C + 1, 2)), np.zeros((R + 1, C + 1, 3))
        for r in range(R + 1):
            g = split_at_side(half_outline(who, H[r], K[r], least), zs)[0 if front else 1]
            q, x = along(g, u), u * length(g) * p.get("gather", 1)
            Q[r] = np.stack([x, np.full(C + 1, -D[r])], 1) if rad is None else np.stack([rad[r] * np.sin(x / rad[r]), -D[r] + rad[r] * (1 - np.cos(x / rad[r]))], 1)
            X[r] = np.stack([q[:, 0], np.full(C + 1, H[r]), q[:, 1]], 1)
        X[:, 0, 0] = 0
        out[front] = Q[::-1], X[::-1]
    m = .5 * (out[True][1][:, -1] + out[False][1][:, -1])
    out[True][1][:, -1] = out[False][1][:, -1] = m
    kw = dict(region=p.get("region", "main"), gap=p.get("gap", .0035), mu=p.get("mu", .35), crumple=p.get("crumple", 1.0), thick=p.get("thick", .002))
    Q, X = out[True]
    G.panel("front", np.concatenate([X[:, :0:-1] * MIR, X], 1), np.concatenate([Q[:, :0:-1] * [-1, 1], Q], 1), p["cloth"], **kw)
    Q, X = out[False]
    G.panel("back", np.concatenate([X[:, :0:-1], X * MIR], 1), np.concatenate([Q[:, :0:-1] * [-1, 1], Q], 1), p["cloth"], **kw)
    G.sew(Seg("front", "right", 0, R), Seg("back", "left", 0, R), "plain")
    G.sew(Seg("front", "left", 0, R), Seg("back", "right", 0, R), "plain")
    G.lines["waist"] = [Seg("front", "top", 0, 2 * C), Seg("back", "top", 0, 2 * C)], True
    G.lines["hem"] = [Seg("front", "bottom", 0, 2 * C), Seg("back", "bottom", 0, 2 * C)], True
    G.notes["skirt"] = dict(R=R, C=C, hem=float(c[-1]), height=float(y[-1]))


def pleats(G: Garment, p, s):
    """A ring of pressed knife pleats in one panel "skirt": x runs over the whole flat cloth, y 0 at the waist seam. The folds lie on grid lines and bend freely (hinges), between them the cloth stays flat.

    pleats: how many, fullness: flat cloth compared with the waist (2.7: three layers at the waist), stitched: metres below the waist in which the pleats are sewn down (that part stays as built)."""
    who, least, L, N = G.who, p.get("least", .006), p["length"], int(p["pleats"])
    d, y, c, _ = skirt_rings(who, p)
    R = cells(L, s, 8)
    D = np.linspace(0, L, R + 1)
    H, K = np.interp(D, d, y), np.interp(D, d, c)
    flat = p.get("fullness", 2.7) * c[0] / N
    a, b = 4, 3
    m = a + 2 * b
    ka, kb = np.arange(a) / a, np.arange(b) / b
    Q, X = np.zeros((R + 1, m * N + 1, 2)), np.zeros((R + 1, m * N + 1, 3))
    i = np.arange(N)[:, None]
    lay = p.get("layer", .0028)
    size = []
    for r in range(R + 1):
        _, tot = ring_at(who, H[r], K[r], least, np.zeros(1))
        v = tot / N
        w = max((flat - v) / 2, .006)  # depth of the hidden folds
        g = lay * (.6 + .4 * float(ease_curve(D[r] / .12)))
        way = np.r_[v * ka, v - w * kb, v - w + w * kb]
        up = np.r_[2 * g * ease_curve(np.clip(v * ka / max(v - w, .004), 0, 1)), g * np.array([1.6, 1, 1]), g * np.array([.5, 0, 0])]
        tab = np.r_[v * ka, v + w * kb, v + w + w * kb]
        X[r] = ring_at(who, H[r], K[r], least, np.r_[((i * v + way) / tot).ravel(), 1.0], np.r_[np.tile(up, N), 0])[0]
        Q[r, :, 0], Q[r, :, 1] = np.r_[(i * (v + 2 * w) + tab).ravel(), N * (v + 2 * w)], -D[r]
        size.append((D[r], v, w, g))
    X[:, -1] = X[:, 0]
    G.panel("skirt", X[::-1], Q[::-1], p["cloth"], region=p.get("region", "main"), form=1, stiff=p.get("stiff", 1.5), gap=p.get("gap", .0035), mu=p.get("mu", .3), crumple=.2, thick=p.get("thick", .0015))
    G.sew(Seg("skirt", "left", 0, R), Seg("skirt", "right", 0, R), "hidden")
    G.lines["waist"] = [Seg("skirt", "top", 0, m * N)], True
    G.lines["hem"] = [Seg("skirt", "bottom", 0, m * N)], True
    for j in range(N):
        G.hinges += [Seg("skirt", "col", 0, R, j * m + a), Seg("skirt", "col", 0, R, j * m + a + b)]
    size = np.array(size)
    G.pins.append(("skirt", -p.get("stitched", .085)))  # sewn down and ironed: that part stays as it is built
    if p.get("glued"):
        A, B_ = [], []
        for e in np.arange(.012, p["glued"], .018):
            v, w = np.interp(e, size[:, 0], size[:, 1]), np.interp(e, size[:, 0], size[:, 2])
            for j in range(N):
                A.append((j * (v + 2 * w) + v - .003, -e)), B_.append((j * (v + 2 * w) + v + 2 * w - .003, -e))
        G.glue.append(("skirt", np.array(A), "skirt", np.array(B_), 1.7 * lay))
    G.notes["pleats"] = dict(size=size, m=m, a=a, b=b, N=N)


def waist_ring(G: Garment, width, s, circ, y0, low=.008, cloth="suiting", region="main", least=.006, **kw):
    """A waistband that is not sewn to the cloth point by point but lies over its upper edge (pleats). It stays where it is built. Lines waistband (upper edge) and waistband_low."""
    C, R = cells(circ, s, 24), cells(width, s, 3)
    share = np.linspace(0, 1, C + 1)
    X = np.stack([ring_at(G.who, y0 - low + width * r / R, circ, least, share)[0] for r in range(R + 1)])
    X[:, -1] = X[:, 0]
    Q = np.stack(np.broadcast_arrays(share[None] * circ, np.linspace(0, width, R + 1)[:, None]), -1)
    G.panel("waistband", X, Q, cloth, region=region, **({"rank": 0, "keep": 1, "form": 1, "stiff": 6, "mu": .8} | kw))  # equal rank: half of the layers of a pleat show their inner side
    G.sew(Seg("waistband", "left", 0, R), Seg("waistband", "right", 0, R), "hidden")
    G.lines["waistband"], G.lines["waistband_low"] = ([Seg("waistband", "top", 0, C)], True), ([Seg("waistband", "bottom", 0, C)], True)


# ---------------------------------------------------------------- hood
def fold_path(total, ridge=.045, end=.055):
    """Side view of a hood that hangs on the back: up, over and down the back, around and up again; (way over the back, height above it) every 1/160 of its length."""

    def path(g):
        k = .6 * g + .03
        p = np.array([(0, 0), (0, .5 * ridge), (.004, .8 * ridge), (.015, ridge), (.029, .92 * ridge), (.046, .6 * ridge), (.075, .38 * ridge), (k, .28 * ridge), (g - .012, .3 * ridge), (g + .004, .5 * ridge),
                      (g + .004, .8 * ridge), (g - .012, ridge), (k, 1.1 * ridge), (.5 * (end + k), 1.2 * ridge), (end, 1.35 * ridge)])
        return resample(p, 160)

    lo, hi = .08, .6
    for _ in range(40):
        g = .5 * (lo + hi)
        lo, hi = (g, hi) if length(path(g)) < total else (lo, g)
    q = path(g)
    q[1:-1] = gaussian_filter1d(q, 2.5, axis=0, mode="nearest")[1:-1]
    return q


def hood(G: Garment, s, height=.345, corner=.115, cloth="fleece", region="main", name="hood", rank=0, ridge=.045, end=.055, **kw):
    """A hood that lies on the back and the shoulders: two halves with a seam over the crown, sewn to the closed neckline of trunk(). Call drape.presettle(G) first.

    Panels <name>_l and <name>_r: x 0 at the edge around the face (minus on the right half), y 0 at the neckline. Line <name>_edge: around the face. height: neckline to crown."""
    t = G.notes["trunk"]
    C, ns, nn = t["C"], t["ns"], t["nn"]
    n, R = 2 * nn, cells(height, s, 12)
    F = G.faces()[0]
    S, N = geom.Surface(G.X, F), geom.vertex_normals(G.X, F)
    mid, axis = G.X[G.ids("neck")].mean(0), geom.normalize(np.array([0, 1.0, .12]))
    for k, segs in (("l", [Seg("front", "top", C, C + nn), Seg("back", "top", ns, C)]), ("r", [Seg("back", "top", C, 2 * C - ns), Seg("front", "top", ns, C)])):
        q = [G.inside(g, 0) for g in segs]
        ids = np.concatenate([a[0][(1 if i else 0):] for i, a in enumerate(q)])
        x = np.r_[0, np.cumsum(np.concatenate([np.linalg.norm(np.diff(a[1], axis=0), axis=1) for a in q]))]
        W = x[-1]
        if k == "r":  # both halves are worked out from the front to the back
            ids, x = ids[::-1], W - x[::-1]
        A = G.X[ids]
        z = np.linspace(0, np.pi / 2, 41)
        o = np.vstack([np.linspace((W, 0), (W, height - corner), 40)[:-1], np.c_[W - corner + corner * np.cos(z), height - corner + corner * np.sin(z)], np.linspace((W - corner, height), (0, height), 40)[1:]])
        cut = 39 + 20
        T = even_grid(coons_flat(np.c_[x, 0 * x], resample(o[cut:][::-1], n), np.c_[np.zeros(R + 1), np.linspace(0, height, R + 1)], resample(o[:cut + 1], R)))
        # around the front corner of the piece: the angle goes from the neckline to the edge of the face, the way out runs around the neck to the back
        psi, rho = np.arctan2(T[..., 1], np.maximum(T[..., 0], 1e-9)), np.hypot(T[..., 0], T[..., 1])
        po = np.arctan2(o[:, 1], np.maximum(o[:, 0], 1e-9))
        share = np.clip(rho / np.interp(psi, po, np.hypot(o[:, 0], o[:, 1])), 0, 1)
        lo = arc(o)
        M = fold_path(lo[-1], ridge, end)
        lam = np.interp(psi, po, lo) / lo[-1] * (len(M) - 1)
        g, h = np.interp(lam, np.arange(len(M)), M[:, 0]) * share, np.interp(lam, np.arange(len(M)), M[:, 1]) * share
        rad = A - mid
        rad = geom.normalize(rad - axis * (rad @ axis)[:, None])
        P, V, step = walk(S, N, A, rad, .30)
        i = np.interp(share * W, x, np.arange(n + 1))
        v = between(V, g / step, i)
        w = ease_curve(g / .035)[..., None]
        X = between(P, g / step, i) + geom.normalize(axis * (1 - w) + v * w) * h[..., None]
        X[0] = A
        X[:, -1, 0] = X[-1, :, 0] = 0
        Q = T
        if k == "r":
            X, Q = X[:, ::-1], T[:, ::-1] * [-1, 1]
        G.panel(f"{name}_{k}", X, Q, cloth, region=region, rank=rank, **kw)
        G.sew(Seg(f"{name}_{k}", "bottom", 0, n), segs, "band")
    G.sew(Seg(name + "_l", "right", 0, R), Seg(name + "_r", "left", 0, R), "hood")
    G.sew(Seg(name + "_l", "top", 0, n), Seg(name + "_r", "top", n, 0), "hood")
    G.lines[name + "_edge"] = [Seg(name + "_r", "right", 0, R), Seg(name + "_l", "left", R, 0)], False
    G.notes[name] = dict(n=n, R=R, W=W, height=height)


# ---------------------------------------------------------------- lapels
def lapels(G: Garment, s, width=.085, gorge=.080, lie=.0035, roll=.006, notch=-.010, cloth="stiff", region="main", rank=(2, .5), **kw):
    """Turned-back fronts of a jacket, on the deep V neckline of a trunk that opens. Panels lapel_l and lapel_r: x along the fold from the lowest point upwards (minus on the right), y 0 at the fold, negative outwards.

    gorge: way from the neck point down to the seam between lapel and collar. Makes the line collar_line for blocks.fold_collar. Call drape.presettle(G) first."""
    t = G.notes["trunk"]
    C, ns, ne, nn = t["C"], t["ns"], t["ne"], t["nn"]
    full = ne + nn
    l = arc(G.inside(Seg("front_l", "top", 0, full), 0)[1])
    kg = int(np.argmin(np.abs(l - (l[-1] - gorge))))
    for k in "lr":
        seg = Seg("front_l", "top", 0, kg) if k == "l" else Seg("front_r", "top", C + ne - kg, C + ne)
        ids, q = G.inside(seg, 0)
        if k == "r":
            ids, q = ids[::-1], q[::-1]
        A, x = G.X[ids], arc(q)
        F = G.faces(["front_" + k])[0]
        S, N = geom.Surface(G.X, F), geom.vertex_normals(G.X, F)
        E = gaussian_filter1d(A, 1.5, axis=0, mode="nearest")
        tan = geom.normalize(np.gradient(E, axis=0))
        out = np.cross(tan, N[ids]) * (1 if k == "l" else -1)
        P, V, step = walk(S, N, A, out, width + .03)
        g = x[-1]
        free = bezier(np.array([-.012, .010]), np.array([.25 * g, .58 * width]), np.array([.66 * g, .95 * width]), np.array([g + notch, width]), 80)
        Rl = cells(width, s, 5)
        T = even_grid(coons_flat(resample(free, kg), np.c_[x, 0 * x], np.linspace(free[0], (0, 0), Rl + 1), np.linspace(free[-1], (g, 0), Rl + 1)))
        h = T[..., 1]
        i = np.interp(T[..., 0], x, np.arange(kg + 1))
        v = between(V, h / step, i)
        flat = .3 + .7 * ease_curve(T[..., 0] / .07)  # the lower end lies flat, it comes out from under the other front
        X = between(P, h / step, i) + v * (flat * (lie + roll * np.exp(-h / .015)) * (1 - np.exp(-h / .0025)))[..., None] + tan[0] * np.minimum(T[..., 0], 0)[..., None]
        X[-1] = A
        Q = T * [1, -1]
        if k == "r":
            X, Q = X[:, ::-1], Q[:, ::-1] * [-1, 1]
        n = "lapel_" + k
        G.panel(n, X, Q, cloth, region=region, rank=rank[0 if k == "l" else 1], **({"keep": .6, "form": 1, "mu": .3, "gap": .0025, "thick": .0026, "crumple": .2} | kw))
        G.sew(Seg(n, "top", 0, kg), seg, "hidden")
        G.hinges.append(Seg(n, "top", 0, kg))
    G.lines["collar_line"] = [Seg("front_l", "top", kg, full), Seg("back", "top", ns, 2 * C - ns), Seg("front_r", "top", ns, C + ne - kg)], False
    G.notes["lapel"] = dict(kg=kg, fold=float(x[-1]), width=width)


def join_collar(G: Garment, name="collar", reach=(.010, .020, .030), dist=.0032):
    """Hold the ends of the collar on the upper edges of the lapels (the gorge seam)."""
    x, g = G.panels[name].Q[-1, :, 0], G.notes["lapel"]["fold"]
    y = -np.array(reach)
    f = lambda v: np.c_[np.full(len(y), v), y]
    G.glue.append((name, f(x[0] + .003), "lapel_l", f(g - .004), dist))
    G.glue.append((name, f(x[-1] - .003), "lapel_r", f(-(g - .004)), dist))
