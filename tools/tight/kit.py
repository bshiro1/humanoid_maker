"""Blocks every recipe is put together from: bottoms, tops, one-piece suits, socks, gloves and caps."""
from __future__ import annotations

import numpy as np

from . import lines as ln
from . import wrap
from .make import Garment
from .surface import fit, geom, smoothstep

FLAT = [dict(kind="flatlock", d=0, wide=5)]
PLAIN = [dict(kind="seam", d=0, deep=.8), dict(kind="run", d=1.9, length=2.4, pucker=.6), dict(kind="run", d=-1.9, length=2.4, pucker=.6)]
SEAM = [dict(kind="seam", d=0, deep=.8)]
GROOVE = [dict(kind="groove", d=0, deep=1.0, w=.7)]


def hem(mm=15, two=True, deep=.55):
    """Cover stitch: two rows side by side, the cloth puckers a little."""
    return [dict(kind="run", d=mm - 2.2)] + ([dict(kind="run", d=mm - 5.6)] if two else []) + [dict(kind="seam", d=mm + .3, deep=.35, pucker=.8), dict(kind="gather", d=mm + .5, long=9, period=7, deep=deep)]


def elastic(mm, gather=.9, long=16, period=9):
    """Sewn-on elastic band with the small gathers it makes below."""
    return [dict(kind="elastic", d0=1.4, d1=mm - 1.4), dict(kind="run", d=mm - .9, length=2.4, reach=mm + 3), dict(kind="gather", d=mm + .6, long=long, period=period, deep=gather, reach=mm + 2.6 * long)]


def ribbed(mm, period=2.6, deep=.40):
    """Knitted cuff or collar and the seam that joins it."""
    return [dict(kind="rib", d0=.6, d1=mm - .6, period=period, deep=deep, reach=mm + 4), dict(kind="seam", d=mm, deep=.7, reach=mm + 8), dict(kind="gather", d=mm + 1, long=8, period=6, deep=.45, reach=mm + 24)]


def fold_over(mm):
    """Turned hem held by one row."""
    return [dict(kind="run", d=mm - 1.6, reach=mm + 3), dict(kind="gather", d=mm, long=8, period=7, deep=.4, reach=mm + 20)]


# ---------------------------------------------------------------- legs and trunk
def legs(g, kind, *a, turn=.012, **k):
    """Leg openings. kind: 'brief' or 'ring' (heights front, outside, back, inside)."""
    c = ln.brief(g.bd, **k) if kind == "brief" else ln.leg(g.bd, *a)
    g.cut("leg", c, keep=(0, .85, .1), mirror=True, turn=turn)


def leg_seams(g, top, bottom, strokes=FLAT, front=True, side=False, back=True):
    bd = g.bd
    if front:
        g.seam("front", [ln.front(bd, top + .03)], strokes=strokes, **ln.MIDDLE)
    if back:
        g.seam("back", [ln.seat(bd, top + .03)], strokes=strokes, **ln.MIDDLE)
    if side:
        g.seam("side", [ln.side_seam(bd, top + .03, bottom - .03)], mirror=True, strokes=strokes)
    g.seam("inseam", [ln.inseam(bd, bottom - .04)], strokes=strokes)


def crotch_folds(g, k=1.0):
    """What tight cloth does where the legs meet the trunk."""
    g.crease("leg", .800, 335, .045, 42, lam=.013, amp=.75 * k, turn=-28, seed=2)
    g.crease("leg", .775, 200, .040, 50, lam=.013, amp=.80 * k, turn=14, seed=3)
    g.crease("leg", .760, 275, .040, 45, lam=.011, amp=.55 * k, turn=0, seed=4)
    g.crease("torso", .930, 90, .060, 50, lam=.022, amp=.40 * k, turn=-18, seed=5)


def knee_folds(g, k=1.0):
    g.crease("leg", .470, 180, .045, 62, lam=.012, amp=.95 * k, turn=0, seed=6)
    g.crease("leg", .455, 0, .050, 70, lam=.017, amp=.42 * k, turn=0, seed=7)
    g.crease("leg", .560, 180, .10, 80, lam=.026, amp=.40 * k, turn=10, seed=8)


def ankle_folds(g, k=1.0, y=.13):
    g.crease("leg", y, 0, .035, 120, lam=.011, amp=.95 * k, turn=0, seed=9)
    g.crease("leg", y + .07, 180, .05, 120, lam=.016, amp=.5 * k, turn=6, seed=10)


def waist_folds(g, k=1.0):
    g.crease("torso", 1.09, 90, .05, 55, lam=.018, amp=.55 * k, turn=8, seed=11)
    g.crease("torso", 1.07, 0, .045, 60, lam=.020, amp=.35 * k, turn=0, seed=12)
    g.crease("torso", 1.09, 180, .05, 60, lam=.020, amp=.55 * k, turn=0, seed=13)


def arm_folds(g, k=1.0, u=2.0):
    g.crease("torso", 1.315, 60, .035, 30, lam=.012, amp=.75 * k, turn=48, seed=14)
    g.crease("torso", 1.315, 122, .035, 30, lam=.012, amp=.75 * k, turn=-48, seed=15)
    g.crease("arm", .10, 180, .035, 60, lam=.011, amp=.8 * k, turn=0, seed=16)
    if u > 1.1:
        g.crease("arm", 1.0, 90, .040, 85, lam=.012, amp=1.0 * k, turn=0, seed=17)
        g.crease("arm", 1.0, 270, .035, 60, lam=.016, amp=.4 * k, turn=0, seed=18)
    if u > 1.7:
        g.crease("arm", 1.86, 90, .030, 180, lam=.010, amp=.7 * k, turn=0, seed=19)


# ---------------------------------------------------------------- tops
def neck(g, kind="crew", mm=16, lower=0.0, turn=.005, height=.0017, region=None, strokes=None, **z):
    g.cut("neck", ln.neckline(g.bd, kind, lower), keep=(0, 1.2, .1), turn=turn)
    if mm:
        g.band("neck", mm * 1e-3, height=height, region=region or 0, **({"across": .93} | z))
        g.mark("neck", *(strokes or ribbed(mm)))


def holes(g, kind="tank", mm=9, height=.0015, region=None, strokes=None, turn=.004):
    g.cut("hole", ln.armhole(g.bd, kind), keep=(0, 1.2, .1), mirror=True, turn=turn)
    if mm:
        g.band("hole", mm * 1e-3, height=height, region=region or 0, across=.93)
        g.mark("hole", *(strokes or fold_over(mm)))


def sleeves(g, u=.45, mm=18, height=.0014, region=None, strokes=None, turn=.012, tilt=0.0):
    g.cut("cuff", ln.cuff(g.bd, u, tilt), keep=(0, 1.2, .1), mirror=True, turn=turn)
    if mm:
        g.band("cuff", mm * 1e-3, height=height, region=region or 0, across=.93)
        g.mark("cuff", *(strokes or hem(mm)))


def bottom_edge(g, front, side=None, back=None, mm=20, height=.0014, region=None, strokes=None, turn=.012, name="hem", **z):
    g.cut(name, ln.level(g.bd, front, side, back), keep=(0, 1.2, .1), turn=turn)
    if mm:
        g.band(name, mm * 1e-3, height=height, region=region or 0, **({"across": .95} | z))
        g.mark(name, *(strokes or hem(mm)))


def top_seams(g, bottom, u=None, strokes=FLAT, armscye=True, shoulders=True):
    bd = g.bd
    if u is not None and armscye:
        g.seam("armscye", ln.armhole(bd, "sleeve"), mirror=True, strokes=strokes)
    g.seam("side", [ln.side_and_arm(bd, bottom - .04, u)], mirror=True, strokes=strokes)
    if shoulders:
        g.seam("shoulder", [ln.shoulder(bd, .04, .172 if u is not None else .16)], mirror=True, strokes=strokes)


def raglan(g, strokes=FLAT, name="raglan"):
    """Sleeve seams that run from the neck to the armpit in front and behind: one closed line around the shoulder and the side of the neck."""
    g.seam(name, ln.loop(g.bd, [("t", .050, -.020), ("f", .056, 1.440), ("f", .085, 1.395), ("f", .125, 1.340), ("f", .160, 1.290), ("p", .178, 1.268, -.002), ("b", .162, 1.290), ("b", .125, 1.345), ("b", .085, 1.405), ("b", .052, 1.455)]), mirror=True, strokes=strokes)


# ---------------------------------------------------------------- feet
def foot_sheet(g, top, cell=.004, r=.014):
    """Skin of both feet and legs up to `top` with the toes joined."""
    hi = top + .05
    g.st = wrap.sheet(g.bd, ((.015 if top < .5 else .004, -.03, -.17), (.32, hi, .25)), r, cell)
    g.wall = (geom.Surface(g.st.V, g.st.F), geom.vertex_normals(g.st.V, g.st.F).astype(float))
    return g


def foot_seams(g, top, toe=True, heel=True, strokes=None):
    """Leg and instep in one piece, a plain sole, a heel pocket and a toe cap, the way socks are knitted."""
    bd, st = g.bd, g.st
    if toe:
        g.seam("toe", [bd.path("foot", [(.098, 0), (.088, 90), (.094, 180), (.106, 270)], closed=True)], mirror=True, strokes=[dict(kind="seam", d=0, deep=.5)])
    g.seam("heel", loop_heel(bd), mirror=True, strokes=[dict(kind="seam", d=0, deep=.45)] if heel else None)
    A = fit.smoother(len(st.V), st.F)
    n = st.N[:, 1].copy()
    for _ in range(14):
        n = A @ n
    g.contour("sole", n + .30, ok=(st.Q[:, 2] > -.050) & (st.Q[:, 1] < .07), strokes=[dict(kind="seam", d=0, deep=.25, pucker=.3)] if heel else None)
    up = [("leg", y, 180) for y in np.linspace(top + .03, .15, max(2, int((top - .12) / .05)))] if top > .16 else [("leg", top + .03, 180)]
    g.seam("back", [bd.through(up + [("p", .172, .115, -.095), ("p", .170, .076, -.105)])], mirror=True, strokes=strokes)
    g.seam("heelcut", [bd.through([("p", .172, -.004, -.018), ("p", .171, -.003, -.05), ("p", .170, .000, -.085), ("p", .170, .014, -.101)])], mirror=True)


def loop_heel(bd):
    return [bd.through([("p", .170, .082, -.106), ("p", .197, .055, -.075), ("p", .203, .028, -.045), ("p", .195, .000, -.030), ("p", .172, -.004, -.026), ("p", .150, .000, -.030), ("p", .143, .028, -.045), ("p", .147, .055, -.075)], closed=True)]


SOLE = [(.185, 0, .03)]


# ---------------------------------------------------------------- hands
def hand_take(g, u=1.7, target=.0026):
    bd = g.bd
    g.take(lambda c, w: (w["arm"] > .6) & (ln.arm_u(bd, c) > u - .12), target)
    return g


HAND = (.60, .945, .07)


def finger_ring(bd, name, u):
    return bd.path(name, [(u, 0), (u, 90), (u, 180), (u, 270)], closed=True)


def palm_side(g):
    """Positive on the back of the hand, negative on the palm side, 0 along the sides of the fingers."""
    st, J = g.st, g.bd.J
    j = lambda n: J["left_hand_" + n]
    along = geom.normalize(j("middle_1") - J["left_hand"])
    back = np.cross(along, j("index_1") - j("pinky_1"))
    back = geom.normalize(back * np.sign(back[0]))
    t = geom.normalize(j("thumb_3") - j("thumb_1"))
    # the thumb nail looks away from the palm and towards the front
    tb = np.cross(t, geom.normalize(j("index_1") - j("thumb_1")))
    tb = geom.normalize(np.cross(t, np.cross(back, t)) * .8 + geom.normalize(tb * np.sign(tb @ back)) * .3)
    A = fit.smoother(len(st.V), st.F)
    n = st.N.copy()
    for _ in range(5):
        n = A @ n
    s = np.where(st.Q[:, 0] < 0, -1.0, 1.0)
    n = n * np.stack([s, 0 * s + 1, 0 * s + 1], 1)
    w = np.clip(st.w("thumb") * 1.4, 0, 1)
    for _ in range(10):
        w = A @ w
    return (n @ back) * (1 - w) + (n @ tb) * w + .05


# ---------------------------------------------------------------- heads
def head_sheet(g, r=.040, cell=.004, low=1.40, offset=0.0, wide=.20, back=.20, **k):
    g.st = wrap.sheet(g.bd, ((-wide, low, -back), (wide, 1.80, .26)), r, cell, offset=offset, both=False, biggest=True, **({"caves": True} | k))
    g.wall = (geom.Surface(g.st.V, g.st.F), geom.vertex_normals(g.st.V, g.st.F).astype(float))
    return g


def head_line(bd, *pts):
    """Closed line around the head through (height, degrees), 0 = front, 90 = side, 180 = back."""
    return [bd.path("head", pts, sym=True)]
