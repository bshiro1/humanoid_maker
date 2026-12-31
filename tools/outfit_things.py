"""Modelled accessories and armour: helpers on the body surface, and the command line for everything in outfit_jewellery.py, outfit_headwear.py, outfit_hats.py and outfit_gear.py.

    outfit_things.py [ids | slot:head | new]          build items (new = only the missing ones)
        --look out.jpg [--views main,back] [--cols 8] [--size 190x190] [--who man]     contact sheet afterwards
        --only-look                                   sheet without building

An item is a function with @thing(id, label, slot, "tags", ...) that returns (parts, paint) for outfit_model.build."""
from __future__ import annotations

import functools
import json
import os
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
from outfit_model import *  # noqa: E402, F403
from outfit_model import REF, Solid, ball, band, basis, build, cap, columns, cut, cv2, dataclasses, evenly, facets, fit, gem, geom, grid, join, lathe, library, links, np, oval, plate, rgb, shell, smooth_curve, tidy, tube  # noqa: E402

from hm import model  # noqa: E402

BODY = model.base()
J = {n: p for n, p in zip(BODY.joint_names, BODY.joints)}
mm = 1e-3
THINGS = {}
UP, FRONT, LEFT = np.array([0, 1.0, 0]), np.array([0, 0, 1.0]), np.array([1.0, 0, 0])


def thing(id, label, slot, tags="", args=None, opt=None, **info):
    """Register a maker. args: for the function, opt: for build(), the rest goes into item.json."""

    def deco(f):
        THINGS[id] = (f, args or {}, dict(id=id, label=label, slot=slot, tags=tags.split()) | {k.rstrip("_"): v for k, v in info.items()}, opt or {})
        return f

    return deco


TEXEL = {"ring": .00004, "earrings": .00004, "piercing": .00004, "watch": .00007, "eyewear": .00012, "necklace": .00012, "bracelet": .0001}  # metres of a picture point; small things are seen from close by


def make(id):
    f, args, info, opt = THINGS[id]
    out = f(**args)
    parts, paint = out if isinstance(out, tuple) else (out, None)
    flat = []
    for p in parts:
        flat += p if isinstance(p, (list, tuple)) else [p]
    glows = info.get("glows")  # {region: strength}: these pieces shine by themselves
    out = build({k: v for k, v in info.items() if k != "glows"}, flat, paint, **({"texel": TEXEL[info["slot"]]} if info["slot"] in TEXEL else {}) | opt)
    if glows:
        for r in out["regions"]:
            r |= {"glow": glows[r["name"]]} if r["name"] in glows else {}
        f = library.ITEMS / id / "item.json"
        q = f.with_suffix(".tmp")
        q.write_text(json.dumps(out, indent=1, ensure_ascii=False), encoding="utf8")
        os.replace(q, f)
    return out


# ---------------------------------------------------------------- the body as smooth solids

@functools.lru_cache(maxsize=None)
def solid(name):
    ring, wrist = J["left_hand_ring_1"], J["left_hand"]
    box = {
        "head": ((-.13, 1.42, -.13), (.13, 1.77, .21), dict(close=.02, h=.003)),
        "bust": ((-.23, 1.20, -.17), (.23, 1.75, .21), dict(close=.02, h=.004)),
        "face": ((-.10, 1.47, -.03), (.10, 1.69, .18), dict(close=0, soft=.7, h=.0019)),
        "neck": ((-.22, 1.16, -.15), (.22, 1.52, .21), dict(close=.008, h=.0028)),
        "torso": ((-.26, .74, -.22), (.26, 1.51, .24), dict(close=.03, h=.0042)),
        "hips": ((-.26, .74, -.22), (.26, 1.16, .24), dict(close=.012, h=.0036)),
        "arm": ((.10, .93, -.12), (.62, 1.49, .13), dict(close=.006, h=.0038)),
        "leg": ((.005, .03, -.17), (.27, .99, .19), dict(close=.004, h=.0042)),
        "wrist": (wrist - [.13, .10, .09], wrist + [.09, .13, .09], dict(close=.003, soft=1.2, h=.0018)),
    }
    if name in box:
        lo, hi, k = box[name]
        s = Solid(lo, hi, **k)
        if name == "torso":  # without arms: the cut runs through the shoulder like the armhole of a vest
            x, y = np.abs(s.G[..., 0]), s.G[..., 1]
            s.sd = np.maximum(s.sd, ((x - (.166 - .25 * (y - 1.30))) * .97).astype(np.float32))
            s.grad()
        return s
    c = (J[name + "_1"] + J[name + "_2"]) / 2  # a finger
    return Solid(c - .021, c + .021, close=0, soft=.8, h=.0007)


def skin(o, d):
    """Point where rays meet the bare skin."""
    s = _surface()
    o, d = np.broadcast_arrays(np.atleast_2d(np.asarray(o, float)), np.atleast_2d(np.asarray(d, float)))
    t, _ = s.raycast(o, geom.normalize(d))
    return o + geom.normalize(d) * t[:, None]


@functools.lru_cache(maxsize=1)
def _surface():
    return geom.Surface(REF, fit.skin()[0])


def wrap(S, c0, c1, t, a, off=0.0, up=UP, far=.25):
    """Points around the line c0 -> c1: t along it, a around it (0 = towards `up`)."""
    c0, c1 = np.asarray(c0, float), np.asarray(c1, float)
    T = geom.normalize(c1 - c0)
    u = geom.normalize(np.asarray(up, float) - (np.asarray(up, float) @ T) * T)
    s = np.cross(T, u)
    t, a = np.broadcast_arrays(np.asarray(t, float), np.asarray(a, float))
    return S.hit(c0 + (c1 - c0) * t[..., None], np.cos(a)[..., None] * u + np.sin(a)[..., None] * s, far, off)


def _hull(q, ang):
    """Radius of the convex hull of 2D points (seen from 0) at angles ang (measured from +y towards +x)."""
    from scipy.spatial import ConvexHull

    h = q[ConvexHull(q).vertices]
    t = np.arctan2(h[:, 0], h[:, 1])
    o = np.argsort(t)
    h, t = h[o], t[o]
    x = (ang + np.pi) % (2 * np.pi) - np.pi
    i = np.searchsorted(t, x) % len(h)
    a, b = h[i - 1], h[i]
    e, d = b - a, np.stack([np.sin(x), np.cos(x)], -1)
    cr = lambda u, v: u[..., 0] * v[..., 1] - u[..., 1] * v[..., 0]
    return cr(a, e) / cr(d, e)


def taut(S, c, n=UP, width=.04, off=.001, count=180, m=5, fwd=FRONT, blur=2.0, tight=1.0):
    """Closed strap pulled around a solid: (count, m, 3) points and directions away from the body. Row 0 lies in front, rows go on to the left."""
    from scipy.ndimage import gaussian_filter1d

    n = geom.normalize(np.asarray(n, float))
    f = geom.normalize(np.asarray(fwd, float) - (np.asarray(fwd, float) @ n) * n)
    s = np.cross(n, f)
    a = np.linspace(0, 2 * np.pi, 360, endpoint=False)
    D = np.cos(a)[:, None] * f + np.sin(a)[:, None] * s
    cs = [np.asarray(c, float) + n * width * w for w in (np.linspace(-.5, .5, m) if m > 1 else [0])]
    qs = []
    for q in cs:
        p = S.hit(q, D, .32, off) - q
        qs.append(np.stack([p @ s, p @ f], 1))
    far = lambda q, x: tight * _hull(q, x) + (1 - tight) * np.interp(x % (2 * np.pi), np.r_[a, 2 * np.pi], np.r_[np.hypot(*q.T), np.hypot(*q[0])])
    r = far(qs[m // 2], a)
    line = np.stack([np.sin(a) * r, np.cos(a) * r], 1)
    line = evenly(np.concatenate([line, line[:1]]), count, closed=True)
    x = np.arctan2(line[:, 0], line[:, 1])
    P = np.stack([q + (np.cos(x)[:, None] * f + np.sin(x)[:, None] * s) * far(h, x)[:, None] for q, h in zip(cs, qs)], 1)
    P = gaussian_filter1d(P, blur, axis=0, mode="wrap")
    return P, away(P, np.asarray(c, float), loop=True)


def away(P, c=None, loop=False):
    """Directions perpendicular to a net, turned away from c."""
    d0 = np.roll(P, -1, 0) - np.roll(P, 1, 0) if loop else np.gradient(P, axis=0)
    N = np.cross(d0, np.gradient(P, axis=1))
    N = geom.normalize(N)
    if c is not None and (N * (P - c)).sum() < 0:
        N = -N
    return N


def ribbon(S, pts, width, off=.001, count=60, m=5, across=None, rounds=5):
    """Open strap over a solid along control points: net (count, m, 3) and directions away from the body."""
    C = smooth_curve(np.asarray(pts, float), count)
    C = S.snap(C, off, rounds)
    N = S.normal(C)
    for _ in range(4):
        N[1:-1] = geom.normalize(N[:-2] + N[2:] + 2 * N[1:-1])
    B = geom.normalize(np.cross(N, geom.normalize(np.gradient(C, axis=0)))) if across is None else np.broadcast_to(geom.normalize(np.asarray(across, float)), C.shape)
    w = np.linspace(-.5, .5, m)[None, :, None] * (np.broadcast_to(np.asarray(width, float), (count,))[:, None, None])
    P = S.snap(C[:, None] + B[:, None] * w, off, rounds)
    return P, S.normal(P)


# ---------------------------------------------------------------- small hardware

def frame(z, x):
    """Matrix with columns x, y, z: z is kept, x is made square to it."""
    z = geom.normalize(np.asarray(z, float))
    x = np.asarray(x, float)
    x = geom.normalize(x - (x @ z) * z)
    return np.stack([x, np.cross(z, x), z], 1)


def local(p):
    """Remember the place in the thing's own frame (extra columns 0, 1, 2) before it is moved onto the body."""
    return dataclasses.replace(p, X=np.c_[p.X[:, :3], p.X[:, :3]])


def mirror(p):
    return p.moved(np.diag([-1.0, 1, 1]))


def buckle(p, M, w=.050, h=.046, wire=.0042, prong=True, shape=5, name="buckle", **k):
    """Frame buckle: p middle on the strap, M columns along the strap, across it, away from the body."""
    k = dict(fabric="steel", color="#b9bcc0", area=3) | k
    L = np.c_[oval(w, h, 44, shape), np.zeros(44)]
    out = [tube(L, oval(wire, wire * .75, 8, 2.6), FRONT, closed=True, name=name, **k)]
    out.append(tube(np.array([[-w * .02, -h * .5, -wire * .1], [-w * .02, h * .5, -wire * .1]]), oval(wire * .62, wire * .62, 8), FRONT, name=name + "_bar", **k))
    if prong:
        q = np.array([[-w * .06, 0, wire * .3], [w * .12, 0, wire * .75], [w * .34, 0, wire * .75], [w * .515, 0, wire * .62]])
        out.append(tube(smooth_curve(q, 10), oval(wire * .85, wire * .6, 8), FRONT, name=name + "_prong", **k))
    return [local(q).moved(M, p) for q in out]


def loop_over(P, N, i, th, wide=.012, gap=.0012, name="keeper", **k):
    """Keeper: a small band laid over a strap (P, N from taut or ribbon) at row i."""
    n = len(P)
    step = np.linalg.norm(P[(i + 1) % n, 2] - P[i, 2])
    q = max(1, round(wide / step / 2))
    rows = np.arange(i - q, i + q + 1) % n
    m = P.shape[1]
    B = geom.normalize(P[rows][:, -1] - P[rows][:, 0])
    a = np.linspace(0, 1, 9)
    X = []
    for r, row in enumerate(rows):
        base = P[row][np.clip((a * (m - 1)).round().astype(int), 0, m - 1)]
        lift = th + gap * (1 - np.abs(2 * a - 1) ** 6 * .6)
        side = np.where(a < .06, -.0016, np.where(a > .94, .0016, 0))
        X.append(base + N[row, m // 2] * lift[:, None] + B[r] * side[:, None])
    X = np.stack(X)
    X[:, 0] -= N[rows, m // 2] * (th + gap) * 1.0
    X[:, -1] -= N[rows, m // 2] * (th + gap) * 1.0
    return shell(grid(X, name=name, **k).outward(P.mean((0, 1))), .0016, 1)[0]


def studs(P, N, r=.004, h=.0028, n=10, kind="dome", name="studs", **k):
    """Rivets, spikes or pyramids on points P with directions N. All share one picture."""
    k = dict(fabric="steel", color="#c3c6ca", area=3) | k
    pr = {"dome": [(1, 0), (.97, .35), (.74, .78), (.4, .96), (0, 1)], "spike": [(1, 0), (1, .08), (.82, .14), (.5, .5), (.14, .94), (0, 1)], "pyramid": [(1, 0), (.96, .12), (0, 1)], "flat": [(1, 0), (.98, .7), (.84, 1), (0, 1)]}[kind]
    base = lathe(np.array(pr) * [r, h], 4 if kind == "pyramid" else n, name=name, **k)
    X, F, n0 = [], [], len(base.X)
    for i, (p, d) in enumerate(zip(P, geom.normalize(np.asarray(N, float)))):
        x = geom.normalize(np.cross(d, UP if abs(d[1]) < .9 else FRONT))
        M = np.stack([x, d, np.cross(x, d)], 1)
        X.append(base.V @ M.T + p), F.append(base.F + i * n0)
    nets = tuple((q, a + i * n0, u, np.where(f >= 0, f + i * len(base.F), -1)) for i in range(len(X)) for q, a, u, f in base.nets)
    return dataclasses.replace(base, X=np.concatenate(X), F=np.concatenate(F).astype(np.int32), uvF=np.concatenate([base.uvF] * len(X)), nets=nets)


def rest(S, parts, n, off=.0004):
    """Move parts along n until they just touch the solid."""
    d = min(float(S.val(p.V).min()) for p in parts)
    return [p.moved(shift=np.asarray(n) * (off - d)) for p in parts]


def rounded(w, h, r, n=40):
    """Outline of a rectangle with round corners."""
    r = min(r, w / 2 - 1e-6, h / 2 - 1e-6)
    k = n // 4
    out = []
    for q, (sx, sy) in enumerate(((1, 1), (-1, 1), (-1, -1), (1, -1))):
        a = np.linspace(q * np.pi / 2, (q + 1) * np.pi / 2, k)
        out.append(np.c_[sx * (w / 2 - r) + r * np.cos(a), sy * (h / 2 - r) + r * np.sin(a)])
    return np.concatenate(out)


def box(w, h, d, r=.01, n=44, rings=5, puff=0.0, name="box", **k):
    """Soft box: rounded outline w x h, d deep, all edges rounded; puff: metres the two faces stand out. Local coordinates are kept."""
    L = rounded(w, h, max(r, .001), n)
    e = min(r, d * .49)
    rows = []
    for q in range(rings + 1):
        a = np.pi / 2 * q / rings
        rows.append(np.c_[L * (1 - np.array([e / (w / 2), e / (h / 2)]) * (1 - np.sin(a))), np.full(len(L), d / 2 - e * (1 - np.cos(a)))])
    side = np.stack(rows + [np.c_[r_[:, :2], -r_[:, 2]] for r_ in rows[::-1]], 1)
    a = grid(side, loop=True, name=name, **k)
    f, b = cap(rows[0], 6, puff, (0, 0, 1), name=name, **k), cap(side[:, -1], 6, puff, (0, 0, -1), name=name, **k)
    return local(join([a.outward(), f, b], name))


# ---------------------------------------------------------------- hats

def head_band(yf=1.655, yb=1.605, off=.007, zc=.028, n=96, wave=None):
    """Closed curve around the head where a hat sits: heights in front and at the back."""
    a = np.arange(n) / n * 2 * np.pi
    y = yb + (yf - yb) * (.5 + .5 * np.cos(a)) + (wave(a) if wave else 0)
    P, N = taut(solid("head"), (0, (yf + yb) / 2, zc), (0, 1, -(yf - yb) / .19), .004, off, n, 1 if False else 3, blur=1.5)
    return a, P[:, 1]


def loft(B, prof, m=22, lean=0.0, tilt=1.0, k=3):
    """Net (n, m, 3) of a crown over the band curve B. prof: (size, height) from the band to the middle of the top; lean: metres the top moves back; tilt: 1 = square to the band, 0 = upright."""
    from scipy.interpolate import make_interp_spline

    pr = np.asarray(prof, float)
    s = np.concatenate([[0], np.cumsum(np.hypot(np.diff(pr[:, 0]) * .09, np.diff(pr[:, 1])))])
    f = make_interp_spline(s, pr, k=min(k, len(pr) - 1))(np.linspace(0, s[-1], m)) if k > 1 else np.stack([np.interp(np.linspace(0, s[-1], m), s, pr[:, j]) for j in (0, 1)], 1)
    f[-1] = pr[-1]
    c = B.mean(0)
    slope = np.polyfit(B[:, 2], B[:, 1], 1)[0]
    up = geom.normalize(np.array([0, 1, -slope * tilt]))
    H = max(pr[:, 1].max(), 1e-6)
    lift = f[:, 1][None, :, None] * up
    P = c + (B - c)[:, None] * f[:, 0][None, :, None] + lift - lean * (f[:, 1] / H)[None, :, None] * FRONT
    return P


def brim(B, width, rise=0.0, m=8, start=0.0):
    """Net (n, m, 3) from the band outwards. width: metres (or per angle); rise(a, v) metres upwards, v 0..1."""
    n = len(B)
    a = np.arange(n) / n * 2 * np.pi
    c = B.mean(0)
    slope = np.polyfit(B[:, 2], B[:, 1], 1)[0]
    up = geom.normalize(np.array([0, 1, -slope]))
    t = geom.normalize(np.roll(B, -1, 0) - np.roll(B, 1, 0))
    d = geom.normalize(np.cross(up, t))
    if ((B - c) * d).sum() < 0:
        d = -d
    v = np.linspace(start, 1, m)
    w = np.broadcast_to(np.asarray(width, float), (n,))
    A, V = np.meshgrid(a, v, indexing="ij")
    r = rise(A, V) if callable(rise) else rise * V
    return B[:, None] + d[:, None] * (w[:, None] * V)[..., None] + up * np.asarray(r)[..., None]


def disc(P, spans, name="crown", cols=None, **k):
    """Surface from a net P (n around, m from the middle outwards or back), cut into flat round pieces and strips so that the pattern keeps its size.
    spans: (first, last, "flat" or "strip"). Extra columns: angle, share along m."""
    n, m = P.shape[:2]
    a = np.arange(n) / n * 2 * np.pi
    ex = np.stack(np.broadcast_arrays(a[:, None], np.linspace(0, 1, m)[None]), -1)
    X = np.concatenate([P[..., :3], ex] + ([cols] if cols is not None else []), -1)
    out = []
    for i0, i1, mode in spans:
        Q = X[:, i0:i1 + 1]
        L = np.linalg.norm(np.diff(Q[..., :3], axis=1), axis=-1).mean(0)
        c = np.concatenate([[0], np.cumsum(L)])
        if mode == "flat":
            r0 = np.linalg.norm(Q[:, 0, :3] - Q[:, 0, :3].mean(0), axis=-1).mean()
            r1 = np.linalg.norm(Q[:, -1, :3] - Q[:, -1, :3].mean(0), axis=-1).mean()
            r = r0 + c if r1 >= r0 else r1 + c[-1] - c
            U, V = np.sin(a)[:, None] * r, np.cos(a)[:, None] * r
            out.append(grid(Q, U, V, loop=True, name=name, **k))
        else:
            out.append(grid(Q, loop=True, name=name, **k))
    p = join(out, name)
    return p.outward()


# ---------------------------------------------------------------- pictures

def words(text, px=80, thick=6, font=cv2.FONT_HERSHEY_DUPLEX):
    """Lines of text as a picture 0..1."""
    rows = text.split("\n")
    w = max(cv2.getTextSize(r, font, px / 32, thick)[0][0] for r in rows)
    im = np.zeros((int(px * 1.45 * len(rows)) + px // 2, w + px // 2), np.uint8)
    for i, r in enumerate(rows):
        x = (im.shape[1] - cv2.getTextSize(r, font, px / 32, thick)[0][0]) // 2
        cv2.putText(im, r, (x, int(px * 1.45 * (i + 1))), font, px / 32, 255, thick, cv2.LINE_AA)
    return im.astype(np.float32) / 255


def stamp(U, V, im, w, h=None):
    """A picture laid over local coordinates U (right), V (up) in metres, w wide, middle at 0."""
    h = h or w * im.shape[0] / im.shape[1]
    x, y = (U / w + .5) * im.shape[1] - .5, (.5 - V / h) * im.shape[0] - .5
    x, y = np.clip(x, -9, im.shape[1] + 9), np.clip(y, -9, im.shape[0] + 9)
    return cv2.remap(im, x.astype(np.float32), y.astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0)


def engrave(c, w, depth=.0004, dark=.35):
    c.H -= depth * w
    c.shade(1 - dark * w)


def star(U, V, r, points=5, inner=.42):
    """Distance-like field, > 0 inside a star."""
    a = np.arctan2(U, V)
    k = np.pi / points
    q = np.abs((a + k) % (2 * k) - k)
    d = np.hypot(U, V)
    # line between the tip and the inner corner
    p0, p1 = np.array([0, r]), np.array([np.sin(k), np.cos(k)]) * r * inner
    e = p1 - p0
    x, y = d * np.sin(q), d * np.cos(q)
    return ((x - p0[0]) * e[1] - (y - p0[1]) * e[0]) / np.hypot(*e) * -1


def old_metal(c, m, dark=.35, seed=5):
    """Dirt in the hollows and fine scratches of used metal."""
    n = c.noise(60, 4, seed)
    c.shade(1 - m * np.clip(n, 0, 1) * dark)
    s = np.abs(c.noise(np.array([18, 900, 18]) / 60, 3, seed + 1, c.P * 60 + c.noise(30, 2, seed + 2)[..., None] * .4))
    c.H -= .00008 * m * np.exp(-(s / .03) ** 2)


# ---------------------------------------------------------------- command line

VIEWS = {"ring": (.75, .75, .1), "watch": (.75, .62, -.25), "bracelet": (.75, .62, -.25), "gloves": (.8, .4, .2), "back": (.55, .25, -1), "belt": (.45, .22, 1), "earrings": (1, .05, .35), "armor": (.55, .12, 1), "held": (.7, .2, .7), "held_left": (-.2, .2, 1)}


def look(ids, out, views=("main",), size=(190, 190), who="man", cols=8):
    import outfit_thumbs as ot
    from hm import softrender as sr

    ims = []
    for i in ids:
        it = library.item(i)
        ch, placed, hidden = ot.dress("woman" if it.info.get("cut") == "female" else who, [(it, {})])
        X = placed[0].V[np.unique(it.F)]
        if it.slot in ("earrings", "piercing"):
            X = X[X[:, 0] > 0] if (X[:, 0] > 0).any() else X
        c = (X.min(0) + X.max(0)) / 2
        for v in views:
            d = {"main": VIEWS.get(it.slot, (.6, .16, 1)), "front": (0, .05, 1), "side": (1, .05, .05), "back": (-.4, .15, -1), "top": (.1, 1, .3), "three": (-.7, .3, .8)}[v]
            z = geom.normalize(np.asarray(d, float))
            x = geom.normalize(np.cross(UP, z))
            q = np.stack([(X - c) @ x, (X - c) @ np.cross(z, x)], 1)
            im = ot.render(ch, [placed[0]], hidden, d, c, max(np.ptp(q, 0).max() * 1.12, .012), size, tex=1024, ss=2)
            ims.append(sr.label(im, i, (4, 12), .38))
    cv2.imwrite(out, sr.sheet(ims, cols, 3)[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])


def main():
    import traceback

    for f in ("outfit_jewellery", "outfit_headwear", "outfit_hats", "outfit_gear", "outfit_armour", "outfit_extras", "outfit_finery", "outfit_samurai", "outfit_handheld", "outfit_carried", "outfit_more", "outfit_wanted"):
        if (pathlib.Path(__file__).parent / (f + ".py")).exists():
            __import__(f)
    from outfit_things import THINGS  # the module the item files import, not __main__

    a, opt = [], {}
    rest_ = iter(sys.argv[1:])
    for x in rest_:
        if x in ("--look", "--views", "--cols", "--size", "--who"):
            opt[x] = next(rest_)
        elif x.startswith("--"):
            opt[x] = 1
        else:
            a.append(x)
    ids = []
    for x in a or ["new"]:
        ids += [i for i in THINGS if THINGS[i][2]["slot"] == x[5:]] if x.startswith("slot:") else [i for i in THINGS if not (library.ITEMS / i / "mesh.npz").exists()] if x == "new" else [x]
    from outfit_things import look as look_, make as make_

    if "--only-look" not in opt:
        for i in ids:
            try:
                make_(i)
            except Exception as x:  # noqa: BLE001
                print(f"{i}: FAILED {type(x).__name__}: {x} " + " < ".join(f"{pathlib.Path(q.filename).name}:{q.lineno}" for q in traceback.extract_tb(x.__traceback__)[-4:]), flush=True)
    if "--look" in opt:
        library.catalogue.cache_clear() if hasattr(library.catalogue, "cache_clear") else None
        ids = [i for i in ids if (library.ITEMS / i / "mesh.npz").exists()]
        look_(ids, opt["--look"], tuple(opt.get("--views", "main").split(",")), tuple(int(x) for x in opt.get("--size", "190x190").split("x")), opt.get("--who", "man"), int(opt.get("--cols", 8)))


if __name__ == "__main__":
    main()
