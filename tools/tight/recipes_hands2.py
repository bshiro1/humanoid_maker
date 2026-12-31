"""More gloves, sleeves and wrist bands."""
from __future__ import annotations

import numpy as np

from . import lines as ln
from .kit import *
from .make import Garment, item
from .recipes_hands import glove, knuckles
from .surface import FINGERS, body


@item
def gloves_long():
    """Elegant gloves to above the elbow."""
    g = glove("gloves_long", "Long evening gloves", u=.62, fabric="satin", color="#17161a", thick=.0006, cuff=8, tags=("evening", "elegant", "opera", "long"), target=.0036, wrinkles=.8)
    g.seam("under", [g.bd.through([("arm", u, 182) for u in np.arange(.50, 1.95, .14)])], mirror=True, strokes=[dict(kind="seam", d=0, deep=.4)])
    g.crease("arm", 1.0, 90, .055, 120, lam=.012, amp=1.1, seed=32), g.crease("arm", 1.45, 0, .10, 180, lam=.020, amp=.55, turn=12, seed=33), g.crease("arm", 1.80, 90, .06, 180, lam=.012, amp=.9, turn=-6, seed=34)
    return g


@item
def gloves_medical():
    g = glove("gloves_medical", "Medical gloves", u=1.72, fabric="latex", color="#8fb7cf", thick=.0004, cuff=4, side=True, tags=("doctor", "nurse", "lab", "nitrile", "hygiene"), wrinkles=1.2)
    g.marks.pop("side", None)  # dipped in one piece: no seams
    g.crease("arm", 1.80, 90, .035, 180, lam=.011, amp=1.0, turn=-8, seed=35)
    return g


@item
def gloves_work():
    g = glove("gloves_work", "Work gloves", u=1.80, fabric="suede", color="#b98a4e", thick=.0017, cuff=0, tags=("worker", "builder", "garden", "leather"), wrinkles=1.2, cuff_region=("cuff", "canvas", "#4a5a6e", 2))
    g.band("wrist", .052, height=.0021, region="cuff", across=1.02)
    g.mark("wrist", *hem(6, two=False), dict(kind="run", d=48, reach=54), dict(kind="run", d=45, reach=54), dict(kind="seam", d=52, deep=.8, reach=58))
    st, bd = g.st, g.bd
    g.region("back", "canvas", "#4a5a6e", 2)
    j = lambda n: bd.J["left_hand_" + n]
    up = geom.normalize(np.cross(geom.normalize(j("middle_1") - bd.J["left_hand"]), j("index_1") - j("pinky_1")))
    p = (j("middle_1") + bd.J["left_hand"]) / 2 + up * np.sign(up[0]) * .03
    lab = g.pieces(["side", "wrist_band_in"])
    want = [lab[g.face(p)], lab[g.face(p * [-1, 1, 1])]]
    st.zone[np.isin(lab, want) & (st.zone == 0)] = g.zone("back", region="back", height=.0012)
    return g


@item
def gloves_tactical():
    g = glove("gloves_tactical", "Tactical gloves", u=1.80, fabric="nubuck", color="#24262a", thick=.0012, cuff=18, tags=("military", "police", "shooter", "soldier", "knuckle guard"), wrinkles=1.0, cuff_region=("cuff", "webbing", "#17181b", 2))
    bd, J = g.bd, g.bd.J
    j = lambda n: J["left_hand_" + n]
    back = geom.normalize(np.cross(geom.normalize(j("middle_1") - J["left_hand"]), j("index_1") - j("pinky_1")))
    back = back * np.sign(back[0])
    k = [j(f + "_1") for f in FINGERS[1:]]
    up = geom.normalize(J["left_hand"] - j("middle_1"))
    a, b = k[0] + (k[0] - k[1]) * .45, k[3] + (k[3] - k[2]) * .40
    ring = [a + up * .000, k[0] - up * .009, k[1] - up * .010, k[2] - up * .009, k[3] - up * .007, b, k[3] + up * .012, k[2] + up * .016, k[1] + up * .017, k[0] + up * .015]
    g.region("guard", "plastic", "#1a1b1e", 0)
    g.seam("guard", [bd.through([("p", *(p + back * .03)) for p in ring], closed=True)], mirror=True, cut=False, strokes=[dict(kind="seam", d=0, deep=.6)])
    g.fill([(k[1] + k[2]) / 2 + back * .02 + up * .003], walls=["guard"], name="guard", region="guard", height=.0052)
    for i, f in enumerate(FINGERS[1:]):  # small pads on the first finger bones
        p, q = j(f + "_1"), j(f + "_2")
        d = q - p
        s = geom.normalize(np.cross(d, back))
        c = p + d * .58
        r = [c - d * .24 - s * .0045, c - d * .24 + s * .0045, c + d * .22 + s * .0042, c + d * .22 - s * .0042]
        r = [r[0], (r[0] + r[1]) / 2 - d * .05, r[1], (r[1] + r[2]) / 2 + s * .001, r[2], (r[2] + r[3]) / 2 + d * .05, r[3], (r[3] + r[0]) / 2 - s * .001]
        g.seam(f"pad{i}", [bd.through([("p", *(x + back * .02)) for x in r], closed=True)], mirror=True, cut=False)
        g.fill([c + back * .01], walls=[f"pad{i}"], name=f"pad{i}", region="guard", height=.0030)
    return g


@item
def gloves_knit():
    g = glove("gloves_knit", "Knitted gloves", u=1.76, fabric="sweater_knit", color="#6e3038", thick=.0022, cuff=0, tags=("wool", "winter", "knit", "warm"), wrinkles=.5, target=.0030)
    g.marks.pop("side", None)
    g.band("wrist", .055, height=.0030, across=.93)
    g.mark("wrist", *ribbed(55, 3.4, .75))
    return g


@item
def mittens():
    g = Garment("mittens", "Mittens", "gloves", tags=["gloves", "wool", "winter", "knit", "warm", "kids look"])
    bd, J = g.bd, g.bd.J
    g.thick = .0028
    g.region("main", "sweater_knit", "#8c3b3b", 1), g.region("cuff", "sweater_knit", "#e7e2d6", 2)
    hand = bd.w["thumb"][bd.F].mean(1) < .5
    from . import wrap

    lo, hi = np.array([.44, .86, -.02]), np.array([.70, 1.12, .16])
    g.st = wrap.sheet(bd, (lo, hi), .020, .0036, offset=.0012)
    g.wall = (geom.Surface(g.st.V, g.st.F), geom.vertex_normals(g.st.V, g.st.F).astype(float))
    g.cut("wrist", ln.cuff(bd, 1.74), keep=HAND, mirror=True, turn=.008)
    g.band("wrist", .058, height=.0036, region="cuff", across=.95)
    g.mark("wrist", *ribbed(58, 3.6, .8))
    g.contour("side", palm_side(g))
    g.crease("arm", 1.98, 90, .03, 180, lam=.014, amp=.7, seed=31)
    return g


def arm_tube(id, label, slot, a, b, fabric, color, tags, thick=.0010, band=(0, 0), folds=1.0, target=.0040, rib=None, grain=0, stripes=None, **info):
    g = Garment(id, label, slot, tags=list(tags), **info)
    bd = g.bd
    g.thick = thick
    g.region("main", fabric, color, 1, grain=grain)
    g.take(lambda c, w: (w["arm"] > .4) & (np.abs(c[:, 0]) > .15) & (ln.arm_u(bd, c) > a - .15) & (ln.arm_u(bd, c) < b + .2), target)
    keep = bd.spot("arm", (a + b) / 2, 90)
    g.cut("upper", ln.cuff(bd, a), keep=keep, mirror=True, turn=.008), g.cut("wrist", ln.cuff(bd, b), keep=keep, mirror=True, turn=.008)
    for n, w in zip(("upper", "wrist"), band):
        if w:
            g.band(n, w * 1e-3, height=thick * 1.5, across=.92)
            g.mark(n, *(ribbed(w, 3.0, .5) if rib else hem(w)))
    n = max(4, int((b - a) / .12))
    g.seam("under", [bd.through([("arm", u, 182) for u in np.linspace(a - .1, b + .1, n)])], mirror=True, strokes=[dict(kind="seam", d=0, deep=.4)] if thick < .004 else None)
    if folds:
        if a < 1 < b:
            g.crease("arm", 1.0, 90, .045, 100, lam=.012, amp=1.0 * folds, seed=36)
        g.crease("arm", min(b, 1.86) - .05, 90, .04, 180, lam=.012, amp=.7 * folds, seed=37)
    return g


@item
def arm_warmers():
    return arm_tube("arm_warmers", "Arm warmers", "gloves", 1.10, 2.02, "sweater_knit", "#5b6158", ("knit", "wool", "sleeves", "dance", "winter"), thick=.0022, band=(26, 30), rib=True, folds=1.3)


@item
def wristbands():
    g = arm_tube("wristbands", "Sweat bands for the wrists", "bracelet", 1.66, 1.93, "terry", "#e9e9e6", ("sport", "tennis", "gym", "sweatband"), thick=.0055, folds=0, target=.0032)
    g.mark("upper", dict(kind="seam", d=1.5, deep=.8)), g.mark("wrist", dict(kind="seam", d=1.5, deep=.8))
    return g
