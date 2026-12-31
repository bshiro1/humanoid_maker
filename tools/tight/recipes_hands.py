"""Gloves, mittens and arm warmers."""
from __future__ import annotations

import numpy as np

from . import lines as ln
from .kit import *
from .make import Garment, item
from .surface import FINGERS


def knuckles(g, k=1.0, fingers=FINGERS):
    """Creases across the finger joints and in the palm."""
    for i, f in enumerate(fingers):
        for u in ((1.0, 2.0) if f != "thumb" else (1.1, 2.0)):
            g.crease_at(f, u, 180, .0085, 75, lam=.0042, amp=.42 * k, seed=20 + 3 * i + int(u))
            g.crease_at(f, u, 0, .0075, 60, lam=.0036, amp=.26 * k, seed=50 + 3 * i + int(u))


def glove(id, label, u=1.86, fabric="leather", color="#2a211c", thick=.0010, tips=None, cuff=9, cuff_region=None, side=True, slot="gloves", tags=(), ref="template", target=.0027, wrinkles=1.0, turn=.006, **info):
    g = Garment(id, label, slot, ref=ref, tags=["gloves", *tags], **info)
    g.thick = thick
    g.region("main", fabric, color, 1)
    if cuff_region:
        g.region(*cuff_region)
    hand_take(g, u, target)
    bd = g.bd
    g.cut("wrist", ln.cuff(bd, u), keep=HAND, mirror=True, turn=turn)
    if tips:
        g.cut("tips", [finger_ring(bd, f, tips if f != "thumb" else tips + .15) for f in FINGERS], keep=HAND, mirror=True, turn=.004)
    if cuff:
        g.band("wrist", cuff * 1e-3, height=thick * 1.7, region="cuff" if cuff_region else 0, across=.95)
        g.mark("wrist", *fold_over(cuff))
    if side:
        g.contour("side", palm_side(g), strokes=[dict(kind="seam", d=0, deep=.55), dict(kind="run", d=1.4, length=1.7, gap=.45, w=.2, pucker=.4)])
    g.relax |= dict(hold=.05)
    for z in g.zones:
        z["across"] = .97
    knuckles(g, wrinkles)
    g.crease("arm", 1.93, 90, .022, 180, lam=.009, amp=.6 * wrinkles, seed=31)
    return g


@item
def gloves_leather():
    g = glove("gloves_leather", "Leather gloves", tags=("leather", "driving", "winter", "elegant"))
    bd, J = g.bd, g.bd.J
    j = lambda n: J["left_hand_" + n]
    # three raised pleats on the back of the hand, the mark of a good glove
    up = geom.normalize(J["left_hand"] - j("middle_1"))
    for i, (a, b) in enumerate((("index_1", "middle_1"), ("middle_1", "ring_1"), ("ring_1", "pinky_1"))):
        m = (j(a) + j(b)) / 2 + np.array([.03, .018, 0])
        g.seam(f"pleat{i}", [bd.through([("p", *(m + up * t)) for t in (.004, .022, .042, .060)])], mirror=True, cut=False, strokes=[dict(kind="piping", d=0, w=.9), dict(kind="run", d=1.7, length=1.6, gap=.4, w=.2), dict(kind="run", d=-1.7, length=1.6, gap=.4, w=.2)])
    return g


@item
def gloves_fingerless():
    return glove("gloves_fingerless", "Fingerless gloves", tips=1.05, fabric="leather_grain", color="#1e1c1b", tags=("fingerless", "cycling", "biker"))
