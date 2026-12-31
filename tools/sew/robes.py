"""Garments that are wrapped and tied: robes, bathrobes, kimonos. One family, robe(); its parts (facing, sash, rope, bow) can be used on their own.

The front is crossed like a kimono: `wrap` metres each front reaches past the middle, the neckline runs in one straight line down to its edge. The waist is
drawn in by a hidden elastic (cinch), so real folds appear above and below the belt; the belt itself is laid around the result as geometry."""
from __future__ import annotations

import numpy as np
from scipy.ndimage import gaussian_filter1d

from hm import geom

from . import blocks, details as D, drape
from .body import arc, grow, hull, resample
from .families import FOLD, HOLD, SEAMS_TROUSERS, Recipe, measured, regions, shell
from .finish import smooth_along
from .garment import Seg
from .shapes import between, ring_at, skirt_rings, waist_ring, walk

TRUNK = ("front", "front_l", "front_r", "back")


# ---------------------------------------------------------------- pieces laid on the finished drape
def facing(f, name, sides, width, t=.0024, region="accent", step=.008, roll=0.0, roll_width=.02, every=1, stitch=None, lift=.0004, smooth=2):
    """A band of cloth that follows an edge and lies flat on the garment: kimono collars, shawl collars, trims. sides: one or two of
    (list of Seg from the outside to the middle of the back, panels it lies on); the second is laid on in reverse. width: metres, or function (metres along, whole length) -> metres.
    roll: metres the edge stands higher (a soft fold), roll_width: how far that reaches."""
    halves = []
    for segs, panels in sides:
        ids, inner = [], []
        for s in segs:
            a, b = f.G.ids(s), f.G.inside(s, 2)[0]
            k = 1 if ids and a[0] == ids[-1][-1] else 0
            ids.append(a[k:]), inner.append(b[k:])
        ids, inner = np.concatenate(ids), np.concatenate(inner)
        P = f.base[ids]
        S = geom.Surface(f.base, f.G.faces([p for p in panels if p in f.G.panels])[0])
        T = geom.normalize(np.gradient(smooth_along(P, 2, False), axis=0))
        N = f.N[ids]
        W = geom.normalize(np.cross(T, N))
        W *= np.sign(np.einsum("nd,nd->n", W, f.base[inner] - P).sum())
        W = geom.normalize(smooth_along(W, 4, False))
        halves.append((P, W, S))
    l = [arc(h[0]) for h in halves]
    total = sum(x[-1] for x in l)
    wide = width if callable(width) else (lambda s, L: np.full(len(s), float(width)))
    XX, HH, ss = [], [], []
    for i, ((P, W, S), x) in enumerate(zip(halves, l)):
        s = x if i == 0 else total - x
        w = np.asarray(wide(s, total), float)
        A, M, d = walk(S, f.N, P, W, float(w.max()) + .004, step)
        v = np.linspace(0, 1, max(3, int(round(float(w.max()) / step)) + 1))
        h = v[:, None] * w[None]
        c = np.broadcast_to(np.arange(len(P))[None], h.shape)
        X = between(A, h / d, c) + between(M, h / d, c) * (lift + t / 2 + roll * np.exp(-((h / roll_width) ** 2)))[..., None]
        XX.append(X if i == 0 else X[:, ::-1]), HH.append(h if i == 0 else h[:, ::-1]), ss.append(s if i == 0 else s[::-1])
    if len(XX) == 2:
        if len(XX[0]) != len(XX[1]):
            raise ValueError("both halves need the same number of rows")
        XX[0][:, -1] = .5 * (XX[0][:, -1] + XX[1][:, 0])
        X, H, s = np.concatenate([XX[0], XX[1][:, 1:]], 1), np.concatenate([HH[0], HH[1][:, 1:]], 1), np.concatenate([ss[0], ss[1][1:]])
    else:
        X, H, s = XX[0], HH[0], ss[0]
    for _ in range(smooth):  # small dents of the cloth below do not show through a stiffened band
        X[1:-1, 1:-1] = .5 * X[1:-1, 1:-1] + .125 * (X[:-2, 1:-1] + X[2:, 1:-1] + X[1:-1, :-2] + X[1:-1, 2:])
    k = np.unique(np.r_[np.arange(0, X.shape[1], every), X.shape[1] - 1])
    X, H, s = X[:, k], H[:, k], s[k]
    Q = np.stack([np.broadcast_to(s[None], H.shape), -H], -1)
    # right side up: the normal of the grid has to point away from the garment
    n = np.cross(X[1:, :-1] - X[:-1, :-1], X[:-1, 1:] - X[:-1, :-1])
    out = f.N[f.G.ids(sides[0][0][0])].mean(0)
    if (n[:, :n.shape[1] // 3].mean((0, 1)) @ out) > 0:
        pass
    g = f.grid(name, X, Q, region=region)
    ids = g.ids
    X3 = f.X[ids]
    if (np.cross(X3[:-1, 1:] - X3[:-1, :-1], X3[1:, :-1] - X3[:-1, :-1])[:, : X3.shape[1] // 3].mean((0, 1)) @ out) < 0:  # mirrored: turn both, the picture is mirrored with it
        g.ids, g.Q = ids[:, ::-1], g.Q[:, ::-1] * [-1, 1]
    f.slab(name, t, free=("left", "top", "right", "bottom"))
    for d in stitch or ():
        q = np.stack([s, np.full(len(s), -d)], 1) * [1 if g.Q[0, -1, 0] > g.Q[0, 0, 0] and g.Q[..., 0].max() > 0 else -1, 1]
        f.stitch(name, q, "top")
        q = np.stack([s, -(H[-1] - d)], 1) * [1 if g.Q[..., 0].max() > 0 else -1, 1]
        f.stitch(name, q, "top")
    return g


def waistline(f, y, gap=.002, height=.05, rows=3, tight=2.0, panels=TRUNK, n=160, front=0.0):
    """Rings around the garment at the height y (metres above the floor): places (rows, n + 1, 3) and normals. They start and end at the angle `front` from the middle of the front."""
    F = f.G.faces([k for k in panels if k in f.G.panels])[0]
    q = f.base[F]
    P = np.concatenate([f.base[np.unique(F)], q.mean(1)] + [.5 * (q[:, i] + q[:, (i + 1) % 4]) for i in range(4)])
    near = P[np.abs(P[:, 1] - y) < .03]
    c0 = np.array([0, .5 * (near[:, 2].min() + near[:, 2].max())])
    th = np.linspace(-np.pi, np.pi, n + 1)[:-1]
    R = []
    for h in np.linspace(-height / 2, height / 2, rows):
        B = P[np.abs(P[:, 1] - y - h) < .013][:, [0, 2]] - c0
        a, r = np.arctan2(B[:, 0], B[:, 1]), np.hypot(*B.T)
        v = np.array([np.max(r, where=np.abs((a - k + np.pi) % (2 * np.pi) - np.pi) < .06, initial=0) for k in th])
        ok = v > 0
        v = np.interp(th, th[ok], v[ok], period=2 * np.pi)
        H = hull(np.stack([np.sin(th) * v, np.cos(th) * v], 1))  # a belt is under tension: it spans the hollows
        fine = np.linspace(0, 1, 9)[:, None, None]
        Z = (H[None] * (1 - fine) + np.roll(H, -1, 0)[None] * fine).reshape(-1, 2)
        a, r = np.arctan2(Z[:, 0], Z[:, 1]), np.hypot(*Z.T)
        o = np.argsort(a)
        R.append(np.interp(th, a[o], r[o], period=2 * np.pi))
    R = gaussian_filter1d(np.array(R), tight, axis=1, mode="wrap")
    if rows > 2:
        R = gaussian_filter1d(np.maximum(R, R.mean(0) - .004), .8, axis=0, mode="nearest")
    R = R + gap
    k = int(round((front + np.pi) / (2 * np.pi) * n)) % n
    o = np.r_[np.arange(k, n), np.arange(0, k + 1)]
    a = th[o]
    X = np.stack([np.sin(a)[None] * R[:, o], np.broadcast_to((y + np.linspace(-height / 2, height / 2, rows))[:, None], (rows, n + 1)), np.cos(a)[None] * R[:, o] + c0[1]], -1)
    return X, np.stack([np.sin(a), 0 * a, np.cos(a)], 1)


def girdle(f, name, y, height, t=.0030, region="belt", rows=None, gap=.0012, folds=0.0, seed=1, stitch=(), front=0.0, tight=2.0, bulge=0.0, panels=TRUNK):
    """A flat belt, sash or obi around the garment. folds: depth of soft creases along it (a sash that was tied, not ironed)."""
    rows = rows or max(4, int(round(height / .010)) + 1)
    X, N = waistline(f, y, gap + t / 2, height, rows, tight, panels, front=front)
    x = arc(X[rows // 2])
    v = np.linspace(0, 1, rows)
    if folds:
        r = np.random.default_rng(seed)
        z = sum(np.sin(2 * np.pi * (v[:, None] * k + r.uniform() + .35 * np.sin(x / x[-1] * 2 * np.pi * r.integers(1, 3) + r.uniform(0, 6)))) for k in (1.6, 2.7)) / 2
        z = z * np.sin(np.pi * v)[:, None] ** .5
        z[:, -1] = z[:, 0]
        X = X + N[None] * (folds * (1 + z))[..., None]
    if bulge:
        X = X + N[None] * (bulge * np.sin(np.pi * v))[:, None, None]
    Q = np.stack(np.broadcast_arrays(x[None], (v * height)[:, None]), -1)
    ids = f.add(X[:, :-1])
    ids = np.concatenate([ids, ids[:, :1]], 1)
    f.grid(name, None, Q, region=region, ids=ids)
    f.slab(name, t, free=("bottom", "top"))
    for h in stitch:
        f.stitch(name, np.stack([x, np.full(len(x), h)], 1), "top")
    return X, N


def cushion(f, name, at, w, h, depth, region="belt", step=.012, back=True, square=5.0, sway=.0):
    """A soft, stuffed box that sits on the garment (drum bow of an obi, a bedroll). at: middle of the side that lies on the garment, back: on the back of the wearer."""
    u, v = np.linspace(-1, 1, blocks.cells(w, step, 8) + 1), np.linspace(-1, 1, blocks.cells(h, step, 8) + 1)
    U, V = np.meshgrid(np.sign(u) * np.abs(u) ** .8, np.sign(v) * np.abs(v) ** .8)
    k = (np.maximum(1 - np.abs(U) ** square, 0) * np.maximum(1 - np.abs(V) ** square, 0)) ** .42
    z = depth * k * (1 + sway * np.sin(3.1 * U + 1.0) * np.cos(2.2 * V))
    m = -1.0 if back else 1.0
    X = np.stack([at[0] - m * -1 * U * w / 2 * (1 - .03 * (1 - k)), at[1] + V * h / 2 * (1 - .03 * (1 - k)), at[2] + m * z], -1)
    if (np.cross(X[0, 1] - X[0, 0], X[1, 0] - X[0, 0]) @ [0, 0, m]) < 0:
        X = X[:, ::-1]
    along_ = lambda A, ax: np.concatenate([np.zeros_like(A.take([0], ax)[..., 0]), np.cumsum(np.linalg.norm(np.diff(A, axis=ax), axis=2), axis=ax)], ax)
    return f.grid(name, X, np.stack([along_(X, 1), along_(X, 0)], -1), region=region)


def hanging(f, name, start, way, length, width, t, region="belt", lift=.002, step=.012, sag=.0, sway=0.0):
    """A strip of cloth that hangs from a point over the garment. way: sideways part of its direction at the start."""
    P, N = [np.asarray(start, float)], []
    x, n = f.drop(P[0], np.array([0, -1.0, 0]), .002)
    N.append(n)
    front = np.array([0, 0, 1.0 if n[2] > -.3 else -1.0])  # away from the body: the bow of an apron hangs behind, its end was twisted
    for i in range(int(length / step)):
        s = np.exp(-i * step / .05)
        d = geom.normalize(np.array([way * s + sway * np.sin(i * step * 14), -1.0, 0]))
        q = P[-1] + d * step
        x, n = f.drop(q, np.zeros(3), 0)
        need = (x - q) @ n + lift + t  # never into the cloth, but it hangs straight instead of falling into its hollows
        q = q + n * max(need, 0)
        if front[2] < 0:  # nothing but the wearer is behind it there
            q = blocks.push_out(f.G.who, q[None], .012, 1)[0]
        P.append(q), N.append(geom.normalize(.75 * N[-1] + .25 * (n + .3 * front)))
    f.strap(name, gaussian_filter1d(np.array(P), 1.2, axis=0, mode="nearest"), gaussian_filter1d(np.array(N), 2, axis=0, mode="nearest"), width, t, region=region)
    return P[-1]


def knot(f, name, X, N, width, t, region="belt", ends=(.30, .26), spread=.35, height=None, puff=.007):
    """Knot of a sash at the seam of girdle() with two hanging ends."""
    h = height or .8 * width
    m = X.shape[0] // 2
    p, n = X[m, 0], geom.normalize(N[0])
    low = X[0, 0]
    for s, L, a in ((1, ends[0], 0), (-1, ends[1], 1)):
        hanging(f, f"{name}_end{a}", low + n * (t * (1.2 + 1.3 * a)) + np.array([s * width * .22, .004, 0]), s * spread, L, width * .92, t, region, lift=.0015 + 1.2 * t * a)
    # the loop that holds it: a short, plump, slightly slanted band across the sash
    k = np.linspace(-1, 1, 15)
    up = np.array([.22, 1.0, 0])
    P = p + np.outer(k * (.5 * np.linalg.norm(X[-1, 0] - X[0, 0]) + .006), geom.normalize(up)) + n * (t * 1.6 + puff * np.sqrt(np.maximum(1 - k * k, 0)))[:, None]
    M = np.stack([n + np.array([0, 1.0, 0]) * 1.1 * a for a in k])
    f.strap(name, P, M, h, t * 1.25, region=region)


def rope(f, name, path, r=.0062, strands=3, pitch=.036, region="belt", step=.0065, sides=6):
    """Twisted cord along a path in space: real strands."""
    L = arc(np.asarray(path, float))[-1]
    P = resample(gaussian_filter1d(np.asarray(path, float), 1.0, axis=0, mode="nearest"), max(6, int(L / step)))
    T = geom.normalize(np.gradient(P, axis=0))
    n = geom.normalize(np.cross(T[0], [.3, .2, 1.0]))
    A = [n]
    for i in range(1, len(P)):
        A.append(geom.normalize(A[-1] - T[i] * (A[-1] @ T[i])))
    A = np.array(A)
    B, s = np.cross(T, A), arc(P)
    for j in range(strands):
        a = 2 * np.pi * (s / pitch + j / strands)
        q = P + r * .50 * (np.cos(a)[:, None] * A + np.sin(a)[:, None] * B)
        f.solid(f"{name}_{j}", *D.tube(q, r * .60, sides), region, "cord")
    return P, T


def rope_belt(f, y, r=.0062, ends=(.52, .44), region="belt", side=.10, tassel=.055):
    """Rope around the waist, tied beside the middle, two ends that hang down with a knot and a tassel."""
    X, N = waistline(f, y, r * .95, .014, 3, 2.5, front=side / .16)
    P = X[1]
    rope(f, "rope", P, r, region=region)
    p, n = P[0], N[0]
    # the knot: two turns across
    side_ = geom.normalize(np.cross([0, 1.0, 0], n))
    for j, (a, w) in enumerate(((.0, .0085), (.9, .0100))):
        k = np.linspace(0, 2 * np.pi, 22)
        u = geom.normalize(np.array([0, np.cos(a), 0]) + side_ * np.sin(a))
        rope(f, f"turn{j}", p + n * r * .6 + np.outer(np.cos(k), u) * (r * 1.75) + np.outer(np.sin(k), n) * (r * 1.7) + side_ * (j - .5) * r * 1.2, r * .8, region=region, step=.004)
    for j, (s, L) in enumerate(((1, ends[0]), (-1, ends[1]))):
        q = [p + n * r * 1.2, p + n * r * 1.7 - np.array([0, .012, 0]) + side_ * s * .008]
        for i in range(int(L / .010)):
            d = geom.normalize(np.array([0, -1.0, 0]) + side_ * s * .25 * np.exp(-i / 6))
            z = q[-1] + d * .010
            x, m = f.drop(z, np.zeros(3), 0)
            q.append(z + m * max((x - z) @ m + r * 1.15, 0))
        E, T = rope(f, f"end{j}", np.array(q), r * .92, region=region)
        e, d = E[-1], T[-1]
        k = np.linspace(0, 1, 6)
        f.solid(f"tie{j}", *D.tube(e + np.outer(k * .020 - .006, d), r * np.array([1.1, 1.75, 1.9, 1.8, 1.6, 1.2]), 9), region, "cord")
        if tassel:
            f.solid(f"tassel{j}", *D.tube(e + np.outer(np.linspace(.010, .010 + tassel, 7), d), r * np.array([1.1, 1.5, 1.75, 1.9, 2.0, 2.05, 2.0]), 9), region, "cord")


# ---------------------------------------------------------------- the family
def cinch(G, y, ease, reach=.030, panels=("front", "front_l", "front_r", "back"), wrap=0.0):
    """Draws the garment in at the table height y to the waist of the body + ease."""
    have = [p for p in panels if p in G.panels]
    row = 0.0
    for p in have:
        Q = G.panels[p].Q
        i = int(np.argmin(np.abs(Q[:, Q.shape[1] // 2, 1] - y)))
        row += np.ptp(Q[i, :, 0])
    want = G.who.girth(G.who.waist_y + G.notes.get("belt_up", 0)) + ease + 2 * wrap
    k = min(want / row, 1.0)
    for p in have:
        Q = G.panels[p].Q
        G.panels[p].su = 1 - (1 - k) * np.exp(-(((Q[..., 1] - y) / reach) ** 2))
    G.notes["cinch"] = round(float(k), 3)
    return k


def robe(id, label, who="male", slot="one_piece", cloth="flannel", main=None, grid=.0200, wrap=.17, vee=.46, waist=0.0, waist_ease=.055, belt="sash", sew_cuff=0.0, thick=.0011, trim=None, hem=.028, stitch="blind", more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, part=None, fasten=None, **p):
    """Wrapped garments. wrap: metres each front reaches past the middle; vee: how far below the neck point the neckline meets the front edge; waist: metres the belt sits above (+) or below (-) the natural waist;
    waist_ease: room under the belt; belt: function (f, height above the floor) or None; sew_cuff: share of the sleeve's opening that is sewn shut from below (kimono);
    trim: function (f, left segs, right segs) for collars and borders; fasten: heights of buttons on the table (waistcoats), draw them in extra_finish."""
    p = {"fit": "relaxed", "ease": .20, "neck_open": .010, "neck_back": .018, "sleeve": "long", "sleeve_slack": .0, "length": "floor", "gap": .004, "least": .008, "neck_shape": 1.03, "thick": min(2 * thick, .0026), "placket_stiff": 2} | p  # thicker cloth than the cells under the belt are wide would tie itself into a knot
    if "hem_width" in p:
        p["hem"] = p.pop("hem_width")

    def build(G):
        w = G.who
        nw = w.neck_w + p["neck_open"]
        q = p | {"cloth": cloth, "open": wrap, "neck_front": vee * nw / (nw + wrap), "neck": nw}
        q["open_rise"] = q["neck_front"] - vee
        q = shell(G, q, grid)
        top = float(w.ridge(np.linspace(nw, nw + .1, 9))[0, 1])
        G.notes["belt_up"], G.notes["belt_y"] = waist, w.waist_y + waist
        y = w.waist_y + waist - top
        if sew_cuff and q["sleeve"]:
            for s in "lr":
                n = "sleeve_" + s
                N = G.panels[n].Q.shape[1] - 1
                k = int(round(.5 * sew_cuff * N))
                G.sew(Seg(n, "bottom", 0, k), Seg(n, "bottom", N, N - k), "plain")
                G.lines["cuff_" + s] = [Seg(n, "bottom", k, N - k)], True
        if part:
            blocks.open_front(G, part[:2], *part[2:])
        else:
            blocks.overlap(G, wrap, [y])
            x = np.linspace(-.75, .75, 5) * wrap
            pts = np.stack([x, np.full(5, y)], 1)
            G.glue.append(("front_l", pts, "front_r", pts, .0028))
        if fasten:  # table heights of buttons
            pts = np.array([(a, y0 + b) for y0 in fasten for a in (-.004, .004) for b in (-.004, .004)])
            G.glue.append(("front_l", pts, "front_r", pts, .0028))
        if waist_ease is not None:
            cinch(G, y, waist_ease, wrap=wrap)
        if extra_build:
            extra_build(G, q)

    def finish(f):
        for l in ("hem", "edge_l", "edge_r", "cuff_l", "cuff_r"):
            if l in f.G.lines and not (l.startswith("cuff") and not f.G.notes["p"]["sleeve"]):
                f.hem(l, FOLD, t=2.2 * thick)
        if not f.G.notes["p"]["sleeve"]:
            f.hem("arm_l", FOLD, t=2.2 * thick), f.hem("arm_r", FOLD, t=2.2 * thick)
        for l in ("hem", "cuff_l", "cuff_r") if f.G.notes["p"]["sleeve"] else ("hem",):
            if hem:
                f.along(l, hem, stitch)
        t = f.G.notes["trunk"]
        k = 2 ** f.G.level
        C, ne, nn, ns = t["C"], t["ne"], t["nn"], t["ns"]
        # left[1:], right[1:]: only the neckline; the one of the right front ends where the left front covers it
        left = [Seg("front_l", "left", 0, -1), Seg("front_l", "top", 0, ne + nn), Seg("back", "top", ns, C)]
        right = [Seg("front_r", "right", 0, -1), Seg("front_r", "top", C + min(1, ne), ns), Seg("back", "top", 2 * C - ns, C)]
        if trim:
            trim(f, left, right)
        else:
            f.hem("neck", FOLD, t=2.2 * thick)
        f.seams(SEAMS_TROUSERS | {"armhole": [(0.0, "ridge", "b")]} | (seams or {}))
        if belt:
            belt(f, f.G.notes["belt_y"])
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "flannel", "color": "#31456f"} | (main or {}), **(more or {}))
    for x in r:
        if x["name"] in ("belt", "accent"):
            x["dye"] = 2
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0025) | (info or {}), dict(coarse=HOLD) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, wrap=wrap, vee=vee, waist=waist, waist_ease=waist_ease, sew_cuff=sew_cuff))


# ---------------------------------------------------------------- scarf
def _neck_outline(who, y, tilt, room):
    """Outline (x, z) of the neck in a plane that sinks towards the front, as places in space for angles 0 (front) .. 2 pi, seen from above towards the wearer's left."""
    n = geom.normalize(np.array([0, 1.0, tilt]))
    P = who.cut(who.F, np.array([0, y, 0.0]), n)
    P = P[(np.abs(P[:, 0]) < .115) & (np.abs(P[:, 1] - y) < .10)]
    H = grow(hull(P[:, [0, 2]]), room)
    c = np.array([0, H[:, 1].mean()])
    a, r = np.arctan2(H[:, 0], H[:, 1] - c[1]), np.hypot(H[:, 0], H[:, 1] - c[1])
    o = np.argsort(a)
    return lambda th: np.interp(th, a[o], r[o], period=2 * np.pi), c, n


def scarf(id, label, who="male", cloth="chunky_knit", main=None, width=.25, ends=(.46, .39), end_width=.150, thick=.0022, grid=.0125, y=-.012, room=.030, fringe=.055, fringe_gap=.0095, more=None, info=None, sim=None, gap=.010):
    """A scarf that goes round the neck once, its two ends hang in front. y: metres it starts higher or lower."""

    def build(G):
        w = G.who
        top = float(w.ridge(np.linspace(w.neck_w, w.neck_w + .05, 5))[0, 1])
        r, c, n = _neck_outline(w, top - .030 + y, .62, room)
        # across: up along the neck, over, down, up and down again: folds that lie in each other
        prof = resample(np.array([(.0, -.028), (.002, .030), (.012, .046), (.026, .030), (.032, -.014), (.041, -.022), (.049, -.010), (.053, .010), (.063, .014), (.073, .000), (.080, -.040)]) * [1, width / .30], max(12, int(width / grid)))
        N = blocks.cells(2 * np.pi * .115, grid, 24)
        th = np.pi + np.linspace(0, 2 * np.pi, N + 1)  # the seam is behind
        rad = r(th)[None] + prof[:, :1]
        wave = .006 * np.sin(3 * th + 1.0) + .004 * np.sin(5 * th + 2.2)
        X = np.stack([np.sin(th)[None] * rad, 0 * rad, np.cos(th)[None] * rad + c[1]], -1)
        X[..., 1] = top - .030 + y - (n[2] / n[1]) * X[..., 2] + prof[:, 1:] + wave[None] * np.linspace(0, 1, len(prof))[:, None] + .02
        X[:, -1] = X[:, 0]
        l = arc(X[len(prof) // 2])
        Q = np.stack(np.broadcast_arrays(l[None], -arc(prof)[:, None]), -1)
        kw = dict(gap=gap, mu=.5, thick=3 * thick, crumple=.6)
        G.panel("ring", X[::-1], Q[::-1], cloth, **kw)
        R = len(prof) - 1
        G.sew(Seg("ring", "left", 0, R), Seg("ring", "right", 0, R), "hidden")
        G.lines["ring_low"], G.lines["ring_top"] = ([Seg("ring", "bottom", 0, N)], True), ([Seg("ring", "top", 0, N)], True)
        for k, (L, x0, out, lean) in enumerate(((ends[0], .070, .016, .10), (ends[1], -.068, .016, -.08))  # side by side: two layers of one garment would be pressed into each other on a thick coat
                                      ):
            m, q = blocks.cells(end_width, grid, 6), blocks.cells(L, grid, 8)
            u, v = np.linspace(-.5, .5, m + 1), np.linspace(0, 1, q + 1)
            narrow = 1 - .30 * np.exp(-v / .22)  # drawn together where it comes out from under the loop
            px = x0 + lean * L * v[:, None] * .35 + u[None] * end_width * narrow[:, None]
            py = np.broadcast_to((top - .135 + y - L * v)[:, None], px.shape)
            z = w.skin_z(px.ravel(), py.ravel(), True).reshape(px.shape)
            z = np.maximum.accumulate(np.nan_to_num(z, nan=.0), axis=0)
            Y = np.stack([px, py, z + gap + out + .010 * np.cos(u[None] * 4 * np.pi) * (1 - narrow[:, None]) * 2], -1)
            G.panel(f"end{k}", Y[::-1], np.stack(np.broadcast_arrays(u[None] * end_width, -v[:, None] * L), -1)[::-1], cloth, **kw)
            G.pins.append((f"end{k}", -.03))
            G.lines[f"tip{k}"] = [Seg(f"end{k}", "bottom", 0, m)], False

    def finish(f):
        f.slab("ring", 2.4 * thick, free=("bottom", "top"))
        for k in (0, 1):
            f.slab(f"end{k}", 2.4 * thick, free=("left", "right", "bottom", "top"))
            if fringe:
                q = f.G.panels[f"end{k}"].Q[0]
                x = np.arange(q[0, 0] + fringe_gap / 2, q[-1, 0], fringe_gap)
                A, M = f.spot(f"end{k}", np.stack([x, np.full(len(x), q[0, 1] + .004)], 1))
                r = np.random.default_rng(7 + k)
                for i, (a, m) in enumerate(zip(A, M)):
                    P = [a]
                    d = np.array([r.uniform(-.12, .12), -1.0, r.uniform(-.05, .1)])
                    for _ in range(5):
                        z = P[-1] + geom.normalize(d) * fringe / 5
                        s, e = f.drop(z, np.zeros(3), 0)
                        P.append(z)
                        d = d + r.uniform(-.10, .10, 3)
                    f.solid(f"fringe{k}_{i}", *D.tube(np.array(P), .0021 * np.array([1.0, 1.35, 1.0, 1.0, .95, .8]), 5), "main" if not (more or {}).get("fringe") else "fringe", "cord")

    r = regions({"fabric": "chunky_knit", "color": "#a3282c"} | (main or {}), **(more or {}))
    return Recipe(id, label, "neckwear", who, build, finish, dict(id=id, label=label, slot="neckwear", regions=r, gap=.0040, layer=58) | (info or {}), dict(coarse=[(.5, 4, 0, 0, .5), (.5, 8, 0, 0, .8), (.35, 14, 0, 0, 1)], wrinkles=False) | (sim or {}), thick, dict(width=width, ends=ends, grid=grid, y=y, room=room, gap=gap))


# ---------------------------------------------------------------- kilt
def kilt(id, label, who="male", cloth="coat_wool", main=None, grid=.0170, number=17, zone=(.53, .97), start=.06, waistband=.055, up=.020, flare=.24, thick=.0011, fullness=2.5, more=None, extra_finish=None, info=None, sim=None, length=None):
    """A kilt: flat apron in front whose edge lies on the wearer's right, pressed knife pleats behind. zone: where the pleats lie as a share of the way around (0 right side, .25 front, .5 left, .75 back), start: the edge of the apron."""

    def build(G):
        w = G.who
        q = dict(cloth=cloth, top=w.waist_y + up - .012, flare=flare, gap=.0035, ease=.03)
        q["waist"] = max(w.girth(z) for z in np.linspace(q["top"] - .01, q["top"] + waistband, 6)) + .010 + 2 * np.pi * q["gap"]
        q["length"] = length or 1.01 * (q["top"] - .300 * w.H)
        L, least = q["length"], .006
        d, y, c, _ = skirt_rings(w, q)
        R = blocks.cells(L, grid, 8)
        dd = np.linspace(0, L, R + 1)
        H, K = np.interp(dd, d, y), np.interp(dd, d, c)
        a, b = 4, 3  # with fewer cells the hidden folds push each other apart
        m = a + 2 * b
        n1, n2 = blocks.cells((zone[0] - start) * K.mean(), grid * 1.1, 16), blocks.cells((1 + start - zone[1]) * K.mean(), grid * 1.1, 6)
        flat = fullness * c[0] * (zone[1] - zone[0]) / number
        ka, kb, i = np.arange(a) / a, np.arange(b) / b, np.arange(number)[:, None]
        lay, X, Q = .0028, [], []
        live = np.random.default_rng(5).uniform(-1, 1, (number, 2)) * [.0045, .0060]  # no two pleats hang alike
        live[[0, -1]] = 0
        for r in range(R + 1):
            tot = ring_at(w, H[r], K[r], least, np.zeros(1))[1]
            v = tot * (zone[1] - zone[0]) / number
            e = max((flat - v) / 2, .006)
            g = lay * (.6 + .4 * float(blocks.ease_curve(dd[r] / .12)) + .9 * (dd[r] / L) ** 1.5)  # they open a little towards the hem
            way = np.r_[v * ka, v - e * kb, v - e + e * kb]
            lift = np.r_[2 * g * blocks.ease_curve(np.clip(v * ka / max(v - e, .004), 0, 1)), g * np.array([1.6, 1, 1]), g * np.array([.5, 0, 0])]
            tab = np.r_[v * ka, v + e * kb, v + e + e * kb]
            s1, s2 = np.linspace(start, zone[0], n1 + 1)[:-1], np.linspace(zone[1], 1 + start, n2 + 1)
            loose = np.clip((dd[r] - .14) / (L - .14), 0, 1) ** 1.6
            share = np.r_[s1, zone[0] + ((i * v + way + live[:, :1] * loose) / tot).ravel(), s2]
            out = np.r_[.0045 * np.exp(-(s1 - start) * tot / .05), (lift[None] * (1 + live[:, 1:] * 60 * loose)).ravel(), np.zeros(n2 + 1)]
            x0 = (zone[0] - start) * tot
            X.append(ring_at(w, H[r], K[r], least, share, out)[0])
            Q.append(np.stack([np.r_[(s1 - start) * tot, x0 + (i * (v + 2 * e) + tab).ravel(), x0 + number * (v + 2 * e) + (s2 - zone[1]) * tot], np.full(len(share), -dd[r])], 1))
        X, Q = np.array(X), np.array(Q)
        X[:, -1] = X[:, 0]
        G.panel("skirt", X[::-1], Q[::-1], cloth, form=1, stiff=1.5, gap=q["gap"], mu=.3, crumple=.2, thick=1.6 * thick)
        G.sew(Seg("skirt", "left", 0, R), Seg("skirt", "right", 0, R), "hidden")
        M = X.shape[1] - 1
        G.lines["waist"], G.lines["hem"] = ([Seg("skirt", "top", 0, M)], True), ([Seg("skirt", "bottom", 0, M)], True)
        for j in range(number):
            G.hinges += [Seg("skirt", "col", 0, R, n1 + j * m + a), Seg("skirt", "col", 0, R, n1 + j * m + a + b)]
        G.pins.append("skirt")  # heavy wool, ironed: it hangs as it is folded. Left free, pleats over a man's seat crumple where the stitches end
        waist_ring(G, waistband, grid * .8, q["waist"] + 2 * np.pi * .0062, q["top"], cloth=cloth, thick=2 * thick, gap=.004)
        G.pins += ["waistband", "waist"]
        G.notes["p"] = q
        G.notes["kilt"] = dict(front=(.25 - start) * K, dd=dd, top=q["top"])

    def finish(f):
        f.slab("waistband", 2.4 * thick, free=("bottom", "top"))
        f.hem("hem", FOLD, t=2.0 * thick)
        Q = f.G.panels["skirt"].Q
        y = np.linspace(Q[0, 0, 1] + .001, -.001, 90)
        x = lambda d: np.stack([np.full(90, d), y], 1)
        f.lip("apron", "skirt", x(.0015), .014, .0030, side=-1)  # the open edge of the apron with its fringe
        f.stitch("skirt", x(.010), "fine")
        A, N = f.spot("skirt", np.stack([np.full(150, .0015), np.linspace(y[0], y[-1] - .01, 150)], 1), .0022)
        t = f.spot("skirt", np.stack([np.full(150, .008), np.linspace(y[0], y[-1] - .01, 150)], 1))[0] - A
        t = geom.normalize(t)
        r = np.random.default_rng(3)
        for i in range(150):
            e = A[i] - t[i] * .013 + np.array([0, r.uniform(-.003, .001), 0]) + N[i] * r.uniform(-.0008, .001)
            f.solid(f"fringe{i}", *D.tube(np.array([A[i], .5 * (A[i] + e) + N[i] * .0006, e]), .0009, 3, cap=False), "main", "tiny")
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "twill", "color": "#8e1b20"} | (main or {}), **(more or {}))
    return Recipe(id, label, "bottom", who, build, finish, dict(id=id, label=label, slot="bottom", regions=r, gap=.0018, cut="male") | (info or {}), dict(wrinkles=False, coarse=[(.45, 8, 0, 0, 1), (.4, 14, 0, 0, 1)], fine=[(.25, 12, 0, 0, 1)]) | (sim or {}), thick, dict(cloth=cloth, grid=grid, number=number, zone=zone))
