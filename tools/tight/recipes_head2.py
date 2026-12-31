"""Balaclavas, bands, slouchy beanies and tied cloths."""
from __future__ import annotations

import numpy as np

from . import lines as ln
from .kit import *
from .make import Garment, item
from .recipes_head import crown, quarter_seams
from .surface import fit, geom, smoothstep
from hm import noise
from scipy.spatial import cKDTree


@item
def balaclava():
    g = Garment("balaclava", "Balaclava", "mask", tags=["ski mask", "winter", "military", "robber", "motorcycle"], hair="hide")
    g.thick = .0014
    g.region("main", "jersey", "#1b1c1f", 1)
    head_sheet(g, .015, .0036, low=1.38)
    bd = g.bd
    g.cut("neck", ln.neck_ring(bd, 1.428, 1.455, 1.450), keep=(0, 1.70, .0), turn=.010)
    eyes = [("head", y, a) for y, a in ((1.629, 0), (1.631, 20), (1.624, 38), (1.604, 47), (1.586, 38), (1.584, 22), (1.590, 8), (1.592, 0))]
    p = [bd.spot(*e) for e in eyes]
    g.cut("eyes", [bd.through([("p", *x) for x in p] + [("p", -x[0], x[1], x[2]) for x in p[-2:0:-1]], closed=True)], keep=(0, 1.70, .0), turn=.006)
    g.band("eyes", .010, height=.0022), g.mark("eyes", dict(kind="run", d=7.6), dict(kind="run", d=4.4), dict(kind="gather", d=10.4, long=7, period=6, deep=.35))
    g.band("neck", .018, height=.0020), g.mark("neck", *hem(18))
    g.seam("mid", [bd.through([("p", 0, 1.652, .13), ("p", 0, 1.69, .08), ("p", 0, 1.709, .01), ("p", 0, 1.68, -.06), ("p", 0, 1.60, -.085), ("p", 0, 1.52, -.075), ("p", 0, 1.40, -.08)])], strokes=FLAT, g=lambda Q: Q[:, 0])
    g.seam("mid_f", [bd.through([("p", 0, 1.600, .16), ("p", 0, 1.57, .17), ("p", 0, 1.50, .15), ("p", 0, 1.46, .09), ("p", 0, 1.40, .06)])], strokes=None, g=lambda Q: Q[:, 0])
    g.crease("head", 1.475, 0, .02, 120, lam=.010, amp=.8, mirror=False, seed=61), g.crease("head", 1.47, 180, .025, 80, lam=.011, amp=.8, mirror=False, seed=62)
    for z in g.zones:
        z["across"] = .95
    return g


def band_(id, label, low, high, fabric, color, thick, tags, slot="head", strokes=None, across=.97, grain=0, **info):
    """A band around the forehead: heights (front, side, back) of both edges."""
    g = Garment(id, label, slot, tags=list(tags), **info)
    g.thick = thick
    g.region("main", fabric, color, 1, grain=grain)
    head_sheet(g, .030, .0032, low=1.47)
    L = lambda a: head_line(g.bd, (a[0], 0), (a[0] * .55 + a[1] * .45, 45), (a[1], 90), (a[1] * .55 + a[2] * .45, 135), (a[2], 180))
    m = [(x + y) / 2 for x, y in zip(low, high)]
    keep = g.bd.spot("head", m[0], 0)
    g.cut("low", L(low), keep=keep, turn=.012), g.cut("high", L(high), keep=keep, turn=.012)
    for n in ("low", "high"):
        g.mark(n, *(strokes or [dict(kind="run", d=3.5), dict(kind="gather", d=4, long=7, period=6, deep=.4)]))
    g.seam("back", [g.bd.through([("head", y, 180) for y in np.linspace(low[2] - .02, high[2] + .02, 5)])], strokes=SEAM, g=lambda Q: np.where(Q[:, 2] < .02, Q[:, 0], .05))
    g.zones[0]["across"] = across
    return g


@item
def headband():
    g = band_("headband", "Headband", (1.632, 1.592, 1.556), (1.688, 1.652, 1.610), "rib_fine", "#7a8c8a", .0020, ("sport", "winter", "ears", "yoga", "running"), grain=1, hair="tuck")
    g.crease("head", 1.62, 90, .03, 40, lam=.014, amp=.5, turn=80, seed=63)
    return g


@item
def sweatband():
    return band_("sweatband", "Sweatband", (1.640, 1.612, 1.578), (1.682, 1.652, 1.618), "terry", "#ececea", .0062, ("sport", "tennis", "eighties", "gym", "running"), hair="tuck", strokes=[dict(kind="seam", d=1.5, deep=.8)])


@item
def beanie_slouchy():
    g = Garment("beanie_slouchy", "Slouchy beanie", "head", tags=["hat", "knit", "winter", "hipster", "loose"], hair="tuck")
    g.thick = .0022
    g.region("main", "rib_fine", "#7d5a4a", 1, grain=1), g.region("cuff", "rib_fine", "#7d5a4a", 1, grain=1)
    head_sheet(g, .050, .0045, low=1.44, offset=.002)
    crown(g, (1.638, 1.602, 1.560))
    g.band("edge", .034, height=.0040, region="cuff", across=.95)
    g.mark("edge", dict(kind="seam", d=34, deep=.8, reach=40))
    quarter_seams(g, 4, 45, strokes=[dict(kind="seam", d=0, deep=.8)])

    def longer(P, Q):
        """Knitted 7 cm too long: the spare length falls back and folds."""
        k = np.clip((Q[:, 1] - 1.628) / .075, 0, 1.15)
        k = k * k * (3 - 2 * np.minimum(k, 1))
        s = np.array([0, .050, -.058])
        grow = 1 + .10 * np.sin(np.clip((Q[:, 1] - 1.62) / .085, 0, 1) * np.pi)
        c = np.array([0, 1.62, .012])
        return (P - c) * np.stack([grow, np.ones(len(P)), grow], 1) + c + k[:, None] * s

    def hang(X, G):
        st = G.st
        from . import cloth

        P = longer(X, st.Q)
        free = np.clip((st.Q[:, 1] - 1.635) / .03, 0, 1)
        from hm import noise

        P = P + st.N * (free * .004 * noise.fbm(st.V * 100, .32, 3, seed=9))[:, None]
        return cloth.relax(P, st.F, *G.wall, gap=G.air, m_along=1.03, m_across=1.0, along=np.tile([0, 1.0, 0], (len(P), 1)), hold=np.where(free > 0, 0.0, .3), target=X, gravity=.00035, weight=free, bend=.35, squash=.8, steps=90, sweeps=10, damp=.86, thick=.0045, mu=.6)

    g.after.append(hang)
    for z in g.zones:
        z["across"] = 1.0
    return g


@item
def durag():
    g = Garment("durag", "Durag", "head", tags=["wave cap", "satin", "hip hop", "silky", "tied"], hair="tuck")
    g.thick = .0006
    g.region("main", "satin", "#23252d", 1), g.region("band", "satin", "#23252d", 1)
    tied(g, .035, (0, 1.528, -.086), .011, [((.006, 1.522, -.098), (.022, 1.47, -.122), (.030, 1.39, -.134), (.038, 1.30, -.142)), ((-.006, 1.522, -.098), (-.020, 1.48, -.124), (-.034, 1.42, -.134), (-.040, 1.35, -.140))], .017)
    crown(g, (1.648, 1.588, 1.505), stay=is_end(g))
    tails(g)
    g.band("edge", .040, height=.0014, region="band", across=.95, only=lambda c: c[:, 2] > -.085)
    bd = g.bd
    g.seam("mid", [bd.through([("p", 0, 1.640, .14), ("p", 0, 1.69, .08), ("p", 0, 1.709, .01), ("p", 0, 1.68, -.06), ("p", 0, 1.60, -.085), ("p", 0, 1.555, -.080)])], cut=False, strokes=[dict(kind="piping", d=0, w=1.1), dict(kind="run", d=2.2), dict(kind="run", d=-2.2)])
    g.mark("edge", dict(kind="run", d=3), dict(kind="seam", d=40, deep=.9, reach=46), dict(kind="gather", d=41, long=30, period=11, deep=1.1, reach=100))
    g.crease("head", 1.600, 118, .030, 34, lam=.010, amp=1.4, turn=78, seed=64), g.crease("head", 1.55, 165, .035, 40, lam=.009, amp=1.6, turn=60, seed=65), g.crease("head", 1.64, 20, .012, 70, lam=.007, amp=.8, turn=0, seed=66)
    return g


# ---------------------------------------------------------------- tied and draped cloths
def tied(g, r, knot, size, ends, wide, low=1.24, cell=.0036, offset=.0008):
    """Head net with a knot and hanging ends as part of the same cloth. ends: lists of template points; wide: half their width."""
    rough = wrap.sheet(g.bd, ((-.10, knot[1] - .05, -.20), (.10, knot[1] + .05, .0)), r, .008, both=False)
    near_ = np.abs(rough.V[:, 0]) + np.abs(rough.V[:, 1] - knot[1])
    z = rough.V[near_.argsort()[:12], 2].min() - size * .45  # the notes are relative: the knot sits on the cloth
    move = np.array([0, 0, z - knot[2]])
    knot = np.asarray(knot, float) + move
    lines_ = [np.asarray(e, float) + move for e in ends]

    def dist(P):
        q = (P - np.asarray(knot)) / [1.35, 1.0, .85]
        d = np.linalg.norm(q, axis=1) - size
        for k, e in enumerate(lines_):
            t = np.linspace(0, 1, 26)
            c = np.stack([np.interp(t, np.linspace(0, 1, len(e)), e[:, i]) for i in range(3)], 1)
            tr = cKDTree(c)
            _, i = tr.query(P)
            f = t[i]
            w = wide * smoothstep(-.10, .45, f) * (1 + .25 * f) + .004
            v = P - c[i]
            tw = .5 * np.sin(5 * f + k * 2.0)  # the end turns a little
            a, b = np.cos(tw), np.sin(tw)
            x, z = v[:, 0] * a + v[:, 2] * b, -v[:, 0] * b + v[:, 2] * a
            z = z + .0045 * np.sin(x / .0065 + 2.2 * f + k) * smoothstep(0, .3, f)  # soft pleats
            qx, qz, qy = np.abs(x) - w, np.abs(z) - .0032, np.abs(v[:, 1]) - .010
            box = np.stack([qx, qz, qy], 1)
            d = np.minimum(d, .75 * (np.linalg.norm(np.maximum(box, 0), axis=1) + np.minimum(box.max(1), 0)))
        return d

    g.tail_dist = dist
    head_sheet(g, r, cell, low=low, offset=offset, extra=dist)
    return g


def is_end(g):
    return lambda V: g.tail_dist(V) < .0028


def tails(g):
    """Cut lines around the root of the ends and along their sides, so that the pattern lies flat."""
    A = fit.smoother(len(g.st.V), g.st.F)
    f = .0034 - g.tail_dist(g.st.V)
    for _ in range(2):
        f = A @ f
    g.contour("root", np.clip(f, -.004, .002), strokes=None, islands=.004)
    st = g.st
    A = fit.smoother(len(st.V), st.F)
    n = st.N[:, 2].copy()
    for _ in range(4):
        n = A @ n
    g.contour("tail_side", n + .02, ok=g.tail_dist(st.V) < .0032, strokes=None, islands=.01)
    return g


@item
def headscarf():
    """A square of cotton folded to a triangle and tied at the nape."""
    g = Garment("headscarf", "Headscarf, tied at the nape", "head", tags=["scarf", "kerchief", "vintage", "summer", "farmer", "cotton"], hair="tuck")
    g.thick = .0009
    g.region("main", "poplin", "#b23a34", 1), g.region("edge", "poplin", "#ece3d0", 2)
    tied(g, .040, (0, 1.545, -.092), .013, [((.006, 1.540, -.104), (.030, 1.51, -.128), (.050, 1.46, -.138), (.060, 1.41, -.142)), ((-.006, 1.540, -.104), (-.028, 1.515, -.128), (-.052, 1.475, -.136), (-.066, 1.435, -.138))], .021)
    crown(g, (1.660, 1.582, 1.520), stay=is_end(g))
    tails(g)
    g.band("edge", .012, height=.0016, region="edge", across=.96)
    g.mark("edge", dict(kind="run", d=2.5), dict(kind="gather", d=13, long=34, period=12, deep=.9, reach=95))
    for k, (y, a, t) in enumerate(((1.60, 120, 70), (1.565, 150, 45), (1.64, 95, 80), (1.615, 160, 30))):
        g.crease("head", y, a, .028, 30, lam=.011, amp=1.5, turn=t, seed=70 + k)
    return g


@item
def hijab():
    """A soft wrap around hair, neck and shoulders with folds that hang from under the chin."""
    g = Garment("hijab", "Hijab", "head", ref="female", tags=["scarf", "headscarf", "modest", "elegant", "muslim", "everyday", "draped"], hair="hide", layer=56)
    g.thick = .0009
    g.region("main", "georgette", "#7f8f9b", 1), g.region("under", "jersey", "#5d6b76", 2)
    bd = g.bd
    f = lambda P: np.clip(1.15 - smoothstep(1.52, 1.62, P[:, 1]) * .15, 0, 1)
    head_sheet(g, .055, .0046, low=1.14, offset=.0035, wide=.30, back=.25, only=bd.w["arm"][bd.F].mean(1) < .75, where=f)
    face = [("p", 0, 1.668, .122), ("p", .034, 1.660, .117), ("p", .058, 1.638, .104), ("p", .069, 1.605, .090), ("p", .071, 1.565, .084), ("p", .063, 1.528, .090), ("p", .042, 1.503, .110), ("p", .022, 1.490, .126), ("p", 0, 1.486, .133)]
    q = [bd.spot(*e) for e in face]
    g.cut("face", [bd.through([("p", *x) for x in q] + [("p", -x[0], x[1], x[2]) for x in q[-2:0:-1]], closed=True)], keep=(0, 1.70, -.02), turn=.007)
    g.cut("hem", ln.sym(bd, [("f", 0, 1.225), ("f", .050, 1.245), ("f", .105, 1.300), ("f", .150, 1.352), ("t", .178, -.010), ("b", .140, 1.345), ("b", .080, 1.285), ("b", 0, 1.255)]), keep=(0, 1.70, -.02), turn=.008)
    g.band("face", .006, height=.0015, across=.97)
    g.mark("hem", dict(kind="run", d=2.2)), g.mark("face", dict(kind="run", d=3.0), dict(kind="gather", d=6, long=26, period=13, deep=.8, reach=70))
    g.seam("back", [bd.through([("p", 0, 1.700, -.02), ("p", 0, 1.66, -.075), ("p", 0, 1.58, -.09), ("p", 0, 1.50, -.08), ("p", 0, 1.43, -.075), ("b", 0, 1.36), ("b", 0, 1.22)])])
    g.seam("dart", [bd.through([("t", .200, -.010), ("t", .160, -.012), ("t", .120, -.014), ("t", .085, -.016), ("t", .062, -.016)])], mirror=True)  # lets the shoulders lie flat
    g.seam("wrap", [bd.through([("p", -.066, 1.540, .085), ("p", -.056, 1.500, .090), ("p", -.030, 1.450, .080), ("f", .010, 1.400), ("f", .070, 1.360), ("f", .130, 1.352), ("t", .172, .010), ("t", .190, -.004)])], cut=False, strokes=[dict(kind="seam", d=0, deep=.5, pucker=.6)])
    g.fill([bd.spot("f", 0, 1.27)], walls=["wrap", "back", "face", "hem"], mirror=False, name="over", region=0, height=.0042)
    g.relax |= dict(hold=.05)

    def drape(X, G):
        """The cloth is longer than the way from the chin to the chest: it lies in soft crescents, deepest in front."""
        from . import cloth

        st = G.st
        Q = st.Q
        d_face, d_hem = G.L["face"].frame(st.V)[0], G.L["hem"].frame(st.V)[0]
        free = smoothstep(.006, .035, d_face) * smoothstep(.0, .030, d_hem)
        neck = smoothstep(1.54, 1.47, Q[:, 1]) * free
        x, y = X[:, 0], X[:, 1]
        wob = noise.fbm(X * 100, .09, 2, seed=61)
        # one long wrap goes from the right temple under the chin to the left shoulder: folds follow it
        s = y - 1.42 - .55 * np.sqrt(x * x + .0025) + .32 * x + .034 * wob
        lam = .044 + .022 * smoothstep(1.46, 1.30, y)
        a = np.sin(2 * np.pi * s / lam + 1.0 * wob)
        h = .5 + .5 * a
        h = h ** 1.5 * (.55 + .8 * np.clip(noise.fbm(X * 100, .12, 2, seed=62) + .5, 0, 1))  # round ridges, sharp valleys, uneven depth
        front_ = .22 + .78 * smoothstep(-.03, .05, X[:, 2])
        crown_ = smoothstep(1.52, 1.58, Q[:, 1]) * free
        t = Q[:, 1] - .9 * (X[:, 2] - .02) + .010 * wob
        b = (.5 + .5 * np.sin(2 * np.pi * t / .080 + 2.5 * wob)) ** 1.4
        n = geom.normalize(st.N)
        P = X + n * (neck * front_ * .017 * h + crown_ * .0042 * b * smoothstep(.06, -.02, X[:, 2]) * smoothstep(1.70, 1.66, Q[:, 1]))[:, None]
        P[:, 1] -= .008 * neck * front_ * h
        return cloth.relax(P, st.F, *G.wall, gap=G.air, start=P, target=P, hold=np.where(free > .02, .25, .4), bend=.10, squash=.9, steps=10, sweeps=6, damp=.80, mu=.5, weight=free)

    g.after.append(drape)
    return g
