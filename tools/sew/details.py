"""Small solid things: buttons, rivets, cords, zips, belt loops. Shapes are built in metres around (0, 0, 0) with z pointing away from the cloth."""
from __future__ import annotations

import numpy as np

from hm import geom

from .body import arc, resample


# ---------------------------------------------------------------- shapes
def lathe(profile, seg=20):
    """Turned shape. profile: (radius, z) from the middle of the front outwards and round to the back. uv: rolled out as a disc."""
    p = np.asarray(profile, float)
    a = np.linspace(0, 2 * np.pi, seg, endpoint=False)
    l = arc(p)
    if p[0, 0] == 0:
        l = l + 0
    V, UV, F = [], [], []
    rings = []
    for (r, z), s in zip(p, l):
        if r == 0:
            rings.append(np.full(seg, len(V)))
            V.append((0, 0, z)), UV.append((0, 0))
            continue
        rings.append(len(V) + np.arange(seg))
        V += np.c_[r * np.cos(a), r * np.sin(a), np.full(seg, z)].tolist()
        UV += np.c_[max(s, 1e-5) * np.cos(a), max(s, 1e-5) * np.sin(a)].tolist()
    for i in range(len(p) - 1):
        A, B = rings[i], rings[i + 1]
        n = np.roll(np.arange(seg), -1)
        if p[i, 0] == 0:
            F += np.stack([A, B, B[n], B[n]], 1).tolist()
        elif p[i + 1, 0] == 0:
            F += np.stack([A, B, A[n], A[n]], 1).tolist()
        else:
            F += np.stack([A, B, B[n], A[n]], 1).tolist()
    F = np.array(F)
    return np.array(V, float), F, np.array(UV, float), F.copy()


def tube(path, r, sides=7, cap=True, r_end=None):
    """Round cord along a path. r: radius (number or per point)."""
    P = np.asarray(path, float)
    m = len(P)
    r = np.broadcast_to(np.asarray(r, float), (m,))
    T = geom.normalize(np.gradient(P, axis=0))
    n = np.cross(T[0], [0, 0, 1.0]) if abs(T[0, 2]) < .9 else np.cross(T[0], [1.0, 0, 0])
    n = geom.normalize(n)
    N = [n]
    for i in range(1, m):  # carried along without twist
        n = N[-1] - T[i] * (N[-1] @ T[i])
        N.append(geom.normalize(n))
    N = np.array(N)
    B = np.cross(T, N)
    a = np.linspace(0, 2 * np.pi, sides, endpoint=False)
    V = (P[:, None] + r[:, None, None] * (np.cos(a)[None, :, None] * N[:, None] + np.sin(a)[None, :, None] * B[:, None])).reshape(-1, 3)
    i, k = np.arange(m - 1)[:, None] * sides, np.arange(sides)[None]
    k2 = (k + 1) % sides
    F = np.stack([i + k, i + k2, i + k2 + sides, i + k + sides], -1).reshape(-1, 4)
    l, w = arc(P), 2 * np.pi * r.mean()
    uv = np.stack(np.broadcast_arrays(np.linspace(0, w, sides + 1)[None], l[:, None]), -1).reshape(-1, 2)
    i = np.arange(m - 1)[:, None] * (sides + 1)
    uF = np.stack([i + k, i + k + 1, i + k + 1 + sides + 1, i + k + sides + 1], -1).reshape(-1, 4)
    if cap:
        for e, s in ((0, -1), (m - 1, 1)):
            c = len(V)
            V = np.vstack([V, P[e] + s * T[e] * r[e] * .55])
            q = e * sides + np.arange(sides)
            t = np.stack([np.full(sides, c), np.roll(q, -1) if s < 0 else q, q if s < 0 else np.roll(q, -1)], 1)
            F = np.vstack([F, np.c_[t, t[:, 2]]])
            cu = len(uv)
            uv = np.vstack([uv, [[w / 2, l[e] + s * r[e]]]])
            u0 = e * (sides + 1) + np.arange(sides)
            t = np.stack([np.full(sides, cu), u0 + 1 if s < 0 else u0, u0 if s < 0 else u0 + 1], 1)
            uF = np.vstack([uF, np.c_[t, t[:, 2]]])
    return V, F, uv, uF


def box(x, y, z):
    """Closed box with the given half sizes (x, y) and z from 0 to z, slightly chamfered on top."""
    b = min(x, y, z) * .35
    P = np.array([(-x, -y, 0), (x, -y, 0), (x, y, 0), (-x, y, 0), (-x, -y, z - b), (x, -y, z - b), (x, y, z - b), (-x, y, z - b), (-x + b, -y + b, z), (x - b, -y + b, z), (x - b, y - b, z), (-x + b, y - b, z)])
    F = [[0, 1, 5, 4], [1, 2, 6, 5], [2, 3, 7, 6], [3, 0, 4, 7], [4, 5, 9, 8], [5, 6, 10, 9], [6, 7, 11, 10], [7, 4, 8, 11], [8, 9, 10, 11]]
    s = z + b
    U = np.vstack([P[:4, :2] * [1 + s / x, 1 + s / y], P[4:8, :2] * [1 + b / x, 1 + b / y], P[8:, :2]])
    return P, np.array(F), U, np.array(F)


def put(shape, frame, scale=1.0):
    """Shape moved into a frame (point, across, up, out)."""
    V, F, uv, uF = shape
    p, u, v, n = frame
    return p + scale * (V[:, :1] * u + V[:, 1:2] * v + V[:, 2:] * n), F, uv, uF


# ---------------------------------------------------------------- buttons
def button_shape(d=.0112, t=.0024, holes=4, seg=24, rim=.0011):
    """Sewn-on button with a raised rim and real holes."""
    R = d / 2
    dish = t * .30
    rh = R * .145
    c = R * (.30 if holes == 4 else .28)
    inner = R - 1.9 * rim
    rr = [r for r in np.array([0, .10, .20, .30, .40, .52, .66]) * R if r < inner] + [inner, R - 1.25 * rim, R - .55 * rim, R - .12 * rim, R, R - .10 * rim, R - .5 * rim, R * .5, 0]
    k = len(rr)
    zz = np.r_[np.full(k - 9, t - dish), t - dish * .98, t - dish * .25, t, t - .16 * rim, t - .55 * rim, t * .20, 0, 0, 0]
    V, F, uv, uF = lathe(np.c_[rr, zz], seg)
    front = V[:, 2] > t * .5
    q = V[:, :2]
    for h in range(holes):
        a = np.pi / holes + 2 * np.pi * h / holes if holes == 4 else np.pi * h
        e = np.linalg.norm(q - c * np.array([np.cos(a), np.sin(a)]), axis=1)
        V[:, 2] -= np.where(front, t * .75 * np.clip((rh * 1.35 - e) / (rh * .5), 0, 1), 0)
    return V, F, uv, uF


def thread_shape(d=.0112, t=.0024, holes=4, r=.00022, cross=False):
    """The thread that holds a button: a few strands from hole to hole."""
    R = d / 2
    c = R * (.30 if holes == 4 else .28)
    P = [c * np.array([np.cos(a), np.sin(a)]) for a in (np.pi / 4 + np.pi / 2 * np.arange(4) if holes == 4 else np.pi * np.arange(2))]
    pairs = ([(0, 2), (1, 3)] if cross else [(0, 1), (3, 2)]) if holes == 4 else [(0, 1)]
    out = []
    for a, b in pairs:
        A, B = P[a], P[b]
        side = np.array([-(B - A)[1], (B - A)[0]]) / np.linalg.norm(B - A)
        for o in (-1.05, 0, 1.05):
            s = np.linspace(0, 1, 6)
            xy = A + (B - A) * s[:, None] + side * o * r * 1.9 * (1 - .5 * np.abs(2 * s - 1)[:, None])
            z = t * .70 + r * .8 + (r * 1.1 if o == 0 else 0) - t * .55 * np.abs(2 * s - 1) ** 6
            out.append(tube(np.c_[xy, z], r, 5, False))
    return merge(out)


def merge(shapes):
    V, F, U, UF, a, b = [], [], [], [], 0, 0
    for i, (v, f, u, uf) in enumerate(shapes):
        V.append(v), F.append(f + a), U.append(u + [0, 0]), UF.append(uf + b)
        a, b = a + len(v), b + len(u)
    return np.concatenate(V), np.concatenate(F), np.concatenate(U), np.concatenate(UF)


def button(fin, name, q, d=.0112, t=.0024, holes=4, lift=.0006, turn=0.0, region="buttons", thread="thread", cross=False, chart="button"):
    """A sewn-on button at a place on the table of a grid."""
    fr = fin.frame(name, q, turn, lift)
    fin.solid(f"{chart}{d * 1000:.1f}", *put(button_shape(d, t, holes), fr), region, "button")
    if thread:
        fin.solid(f"{chart}{d * 1000:.1f}_thread", *put(thread_shape(d, t, holes, cross=cross), fr), thread, "tiny")


def tack(fin, name, q, d=.017, lift=.0, region="metal", sides=28):
    """Jeans button with a raised ring and a plain middle."""
    s = d / .017
    p = np.array([(0, 5.6), (1.6, 5.55), (2.6, 5.2), (3.1, 4.7), (4.6, 4.6), (5.4, 4.8), (5.9, 5.5), (7.0, 5.7), (8.0, 5.3), (8.5, 4.3), (8.2, 3.4), (7.0, 3.0), (3.2, 2.8), (2.8, 2.2), (2.9, .2), (3.0, -.4)]) * 1e-3 * s
    fin.solid(f"{sides}tack{d * 1000:.0f}", *put(lathe(p, sides), fin.frame(name, q, 0, lift)), region, "button")


def rivet(fin, name, q, d=.0088, region="rivets", lift=.0):
    s = d / .0088
    p = np.array([(0, 2.5), (.7, 2.45), (1.15, 2.1), (1.4, 1.6), (2.6, 1.55), (3.5, 1.25), (4.1, .75), (4.4, .1), (4.3, -.5)]) * 1e-3 * s
    fin.solid(f"rivet{d * 1000:.0f}", *put(lathe(p, 18), fin.frame(name, q, 0, lift)), region, "rivet")


def eyelet(fin, name, q, d=.011, region="metal", lift=.0):
    """Metal ring in the cloth, with a dark hole."""
    s = d / .011
    p = np.array([(0, -.6), (1.9, -.55), (2.2, .2), (2.5, .9), (3.3, 1.35), (4.3, 1.2), (5.2, .7), (5.5, .1), (5.4, -.4)]) * 1e-3 * s
    fin.solid(f"eyelet{d * 1000:.0f}", *put(lathe(p, 20), fin.frame(name, q, 0, lift)), region, "rivet")


# ---------------------------------------------------------------- cords and loops
def cord(fin, path, r=.0024, tip=.016, region="cord", tip_region="metal", chart="cord", sides=8):
    """A drawstring along a path in space, with a tip at its end. tip 0: a knot instead."""
    P = resample(path, max(4, int(arc(path)[-1] / .006)))
    fin.solid(chart, *tube(P, r, sides), region, "cord")
    d = geom.normalize(P[-1] - P[-3])
    if tip:
        q = P[-1] + d * np.linspace(-.35, .65, 6)[:, None] * tip
        fin.solid(chart + "_tip", *tube(q, r * np.array([1.12, 1.22, 1.2, 1.2, 1.22, 1.0]), 12), tip_region, "cord")
    else:
        q = P[-1] + d * np.linspace(-.6, .9, 6)[:, None] * r * 4
        fin.solid(chart + "_knot", *tube(q, r * np.array([1.0, 1.7, 2.0, 1.95, 1.6, 1.15]), 10), region, "cord")


def loop(fin, spots, width=.011, t=.0021, stand=.003, region="main", chart="loop", stitch="top", extend=.009):
    """Belt loop through a list of (grid, place on its table), from top to bottom. It stands off in the middle and is held by bars at the ends."""
    X, N = [], []
    for g, q in spots:
        x, n = fin.spot(g, np.asarray(q, float)[None])
        X.append(x[0]), N.append(n[0])
    if extend:  # a little further down, on whatever cloth lies there
        x, n = fin.drop(X[-1], geom.normalize(X[-1] - X[-2]), extend)
        X.append(x), N.append(n)
    X, N = np.array(X), np.array(N)
    k = fin.__dict__.setdefault("loop_cells", {}).setdefault(chart, max(8, int(arc(X)[-1] / .0045)))  # loops share one piece of the uv map: all have as many cells as the first
    l = arc(X) / arc(X)[-1]
    s = np.linspace(0, 1, k + 1)
    P = np.stack([np.interp(s, l, X[:, i]) for i in range(3)], 1)
    M = geom.normalize(np.stack([np.interp(s, l, N[:, i]) for i in range(3)], 1))
    for _ in range(3):
        Y = P.copy()
        Y[1:-1] = .5 * P[1:-1] + .25 * (P[2:] + P[:-2])
        P += M * np.maximum(np.einsum("ij,ij->i", Y - P, M), 0)[:, None]
    e = np.clip(np.minimum(s, 1 - s) / .16, 0, 1)
    P = P + M * (.0003 + stand * (e * e * (3 - 2 * e)))[:, None]
    i = fin.strap(chart, P, M, width, t, region)
    if stitch and chart + "/stitched" not in fin.charts:
        fin.charts[chart + "/stitched"] = None
        L, w = i["length"], width / 2 - .0019
        for x in (-w, w):
            fin.stitch(chart, np.stack([np.full(20, x), np.linspace(.001, L - .001, 20)], 1), stitch)
        for y in (.0028, L - .0028):
            fin.stitch(chart, np.array([[-width * .46, y], [width * .46, y]]), "bartack")
    return i


# ---------------------------------------------------------------- zip
def zipper(fin, path, normals, width=.026, pitch=.0024, teeth=.0052, tape="zip_tape", region="zip", slider=None, pull=.026, open_from=None):
    """A zip along a path in space (its middle line). slider: 0..1 along the path (None: at the upper end). normals: outwards."""
    P, N = np.asarray(path, float), geom.normalize(np.asarray(normals, float))
    L = arc(P)[-1]
    n = max(4, int(L / .006))
    s = np.linspace(0, 1, n + 1)
    l = arc(P) / L
    ip = lambda A, t: np.stack([np.interp(t, l, A[:, k]) for k in range(3)], 1)
    fin.strap("zip_tape", ip(P, s), ip(N, s), width, .0007, tape)
    m = int(L / pitch)
    t = (np.arange(m) + .5) / m
    C, M = ip(P, t), geom.normalize(ip(N, t))
    T = geom.normalize(np.gradient(C, axis=0))
    B = np.cross(T, M)
    tooth = box(teeth * .30, pitch * .30, .0015)
    for k in range(m):
        o = (1 if k % 2 else -1) * teeth * .18
        fin.solid("tooth", *put(tooth, (C[k] + B[k] * o + M[k] * .0007, B[k], T[k], M[k])), region, "tiny")
    j = np.clip(int((1.0 if slider is None else slider) * (m - 1)), 2, m - 2)
    fr = (C[j] + M[j] * .0008, B[j], T[j], M[j])
    fin.solid("slider", *put(box(teeth * .85, .0062, .0042), fr), region, "button")
    a = np.linspace(0, np.pi, 7)
    fin.solid("bail", *put(tube(np.c_[np.zeros(7), .0030 * np.cos(a), .0040 + .0022 * np.sin(a)], .0007, 6), fr), region, "tiny")
    V, F, uv, uF = box(.0030, pull / 2, .0014)
    fr2 = (C[j] + M[j] * .0052 - T[j] * (pull / 2 + .001), B[j], T[j], M[j])
    fin.solid("puller", *put((V, F, uv, uF), fr2), region, "button")
