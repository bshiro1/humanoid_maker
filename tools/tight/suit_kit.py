"""Panels, plates, straps and ribbed inserts for close-fitting suits."""
from __future__ import annotations

import cv2
import numpy as np

from . import lines as ln
from .kit import *
from .recipes_swim import onepiece, zipper

TAPE = [dict(kind="groove", d=0, deep=.8, w=.7)]
CORD = [dict(kind="piping", d=0, w=1.2)]


def poly(bd, spots, closed=True, corner=.004):
    """A line with straight edges and firm corners through notes of one chart."""
    n = len(spots)
    out = []
    for i in range(n if closed else n - 1):
        a, b = spots[i], spots[(i + 1) % n]
        if a[0] != b[0]:
            out.append(bd.spot(*a))
            continue
        u, v = np.array(a[1:], float), np.array(b[1:], float)
        L = np.linalg.norm(bd.spot(*a) - bd.spot(*b))
        c = min(corner / max(L, 1e-6), .3)
        t = np.r_[0, c, np.linspace(c, 1 - c, max(2, int(L / .022) + 1))[1:-1], 1 - c]
        out += [bd.spot(a[0], *(u + (v - u) * k)) for k in t]
    if not closed:
        out.append(bd.spot(*spots[-1]))
    return bd.through([("p", *p) for p in out], closed=closed)


def both(spots):
    """The left half of a closed shape in the middle of the front or back (first and last note at x = 0) plus its mirror image."""
    return [*spots] + [(k, -x, y) for k, x, y in spots[::-1] if abs(x) > 1e-6]


def middle_of(bd, spots):
    p = np.array([bd.spot(*s) for s in spots])
    return p.mean(0)


def panel(g, name, spots, region, inside=None, height=None, strokes=FLAT, mirror=True, walls=(), corner=.004, **zone):
    """A closed area with its own cloth."""
    bd = g.bd
    g.seam(name, [poly(bd, spots, corner=corner)], mirror=mirror, cut=False, strokes=strokes)
    g.fill([bd.spot(*inside) if inside else middle_of(bd, spots)], walls=[name, *walls], mirror=mirror, name=name, region=region, height=height, **zone)
    return g


def plate(g, name, spots, region="plate", inside=None, height=.0055, **k):
    """A hard raised piece."""
    return panel(g, name, spots, region, inside, height, **({"strokes": TAPE, "clean": True} | k))


def disc(g, name, centre, r, region="plate", height=.007, mirror=True, strokes=TAPE):
    """A round cap around one note."""
    bd = g.bd
    c = bd.spot(*centre)
    tri, bary, _, c = bd.tsurf.closest(c[None])
    n = geom.normalize(bary[0] @ bd.NQ[bd.tsurf.T[tri[0]]])
    a = geom.normalize(np.cross(n, [.1, 1, .2]))
    b = np.cross(n, a)
    t = np.linspace(0, 2 * np.pi, 25)[:-1]
    P = c + r * (np.cos(t)[:, None] * a + np.sin(t)[:, None] * b) + n * .004
    g.seam(name, [bd.through([("p", *p) for p in P], closed=True)], mirror=mirror, cut=False, strokes=strokes)
    return g.fill([c[0]], walls=[name], mirror=mirror, name=name, region=region, height=height, clean=True)


def strip(g, name, curve, mm, region, height=.002, mirror=True, strokes=None, clean=True, only=None):
    """A strap or light strip of even width along a line."""
    st = g.st
    g.seam(name, [curve], mirror=mirror, cut=False, strokes=strokes)
    w = mm * .5e-3
    d = lambda: g.L[name].frame(st.V)[0]
    st.split(d() - w, name + "_rim", None)
    q = d()[st.F]
    m = (q.mean(1) < w) & (q.max(1) < w + .0016)
    if only is not None:
        m &= only(st.Q[st.F].mean(1))
    st.zone[m] = g.zone(name, region=region, height=height, clean=clean)
    return g


def around(bd, chart, *pts):
    return bd.path(chart, pts, closed=True)


def borders(g, region="trim", glove=(1.30, 1.40, 1.46, 1.40), boot=(.385, .335, .315, .335), height=.0022, strokes=CORD):
    """Painted-on gauntlets and boots: everything beyond a line around the forearm and the calf (values: outside/front, front/outside, inside/back, back/inside)."""
    bd = g.bd
    if glove:
        g.seam("gauntlet", [around(bd, "arm", (glove[0], 0), (glove[1], 90), (glove[2], 180), (glove[3], 270))], mirror=True, cut=False, strokes=strokes)
        g.fill([bd.spot("arm", 1.80, 0)], walls=["gauntlet", "cuff_band_in", "cuff"], name="gauntlet", region=region, height=height)
        g.st.zone[g.st.zone == next(i for i, z in enumerate(g.zones) if z["name"] == "cuff_band")] = len(g.zones) - 1
    if boot:
        g.seam("boot", [around(bd, "leg", (boot[0], 0), (boot[1], 90), (boot[2], 180), (boot[3], 270))], mirror=True, cut=False, strokes=strokes)
        g.fill([bd.spot("leg", min(boot) - .025, 0), bd.spot("leg", min(boot) - .025, 180)], walls=["boot", "leg_band_in", "leg"], name="boot", region=region, height=height)
        g.st.zone[g.st.zone == next(i for i, z in enumerate(g.zones) if z["name"] == "leg_band")] = len(g.zones) - 1
    return g


def belt(g, region="trim", top=(1.020, 1.028, 1.036), bottom=(.978, .990, 1.000), height=.0036, strokes=TAPE):
    bd = g.bd
    g.seam("belt_a", ln.level(bd, *top), cut=False, strokes=strokes), g.seam("belt_b", ln.level(bd, *bottom), cut=False, strokes=strokes)
    m = [(a + b) / 2 for a, b in zip(top, bottom)]
    return g.fill([bd.spot("torso", m[0], 0), bd.spot("torso", m[1], 90), bd.spot("torso", m[2], 180)], walls=["belt_a", "belt_b"], name="belt", region=region, height=height, clean=True)


def ribs(g, zones, period=.011, amp=.0011, axis=1, sharp=.6):
    """Moulded ribs across flexible inserts; period in template metres along an axis (1 = height)."""
    def f(cv, G):
        ids = [i for i, z in enumerate(G.zones) if z["name"] in zones]
        m = np.isin(cv.zone, ids)
        if not m.any():
            return
        q = cv.template()[..., axis]
        c = np.cos(2 * np.pi * q / period)
        fade = np.clip(cv2.distanceTransform(m.astype(np.uint8), cv2.DIST_L2, 3) * cv.px / .004, 0, 1)
        cv.H += (np.sign(c) * np.abs(c) ** sharp * amp * .5 * fade * m).astype(np.float32)
        cv.dark = np.maximum(cv.dark, (.45 * np.clip(-c, 0, 1) ** 2 * fade * m).astype(np.float32))
    g.paint_last.append(f)
    return g


def cells(g, zones, size=.012, amp=.0007):
    """A quilt of small hexagons, the look of padded sports cloth."""
    def f(cv, G):
        m = np.isin(cv.zone, [i for i, z in enumerate(G.zones) if z["name"] in zones])
        if not m.any():
            return
        u, v = cv.uvm()
        u, v = u / size, v / size
        s = np.array([1, np.sqrt(3)], np.float32)
        best = None
        for o in ((0, 0), (.5, np.sqrt(3) / 2)):
            x, y = (u - o[0] + .5) % s[0] - .5, (v - o[1] + s[1] / 2) % s[1] - s[1] / 2
            d = .5 - np.maximum(np.abs(x), np.abs(x) * .5 + np.abs(y) * np.sqrt(3) / 2)
            best = d if best is None else np.maximum(best, d)
        h = np.clip(best / .16, 0, 1)
        h = h * h * (3 - 2 * h)
        cv.H += (h * amp * m).astype(np.float32)
        cv.dark = np.maximum(cv.dark, (.35 * (1 - h) * m).astype(np.float32))
    g.paint_last.append(f)
    return g


def suit(id, label, fabric, color, trim, tags, regions=(), collar=(1.436, 1.462, 1.478), neck_mm=20, folds=.8, thick=.0013, zip_=None, strokes=FLAT, target=.0060, ref="male", **k):
    bd = ln.body_(ref)
    g = onepiece(id, label, u=1.95, ring=(.105, .105, .105, .105), fabric=fabric, color=color, trim=trim, ref=ref, tags=tags, hi=1.54, neck_line=ln.neck_ring(bd, *collar), neck_mm=neck_mm, target=target, folds=folds, strokes=strokes, thick=thick, regions=list(regions), **({"layer": 12} | k))  # below the shoes: boots go over the legs
    if zip_:
        zipper(g, .98, zip_)
    return g
