"""Underwear: plain and opaque. Every character wears trunks, or briefs and a bandeau, before anything else is put on."""
from __future__ import annotations

from . import lines as ln
from .kit import *
from .make import Garment, item


def pouch(g, top=1.0, strokes=FLAT):
    """The two front seams of men's shorts, meeting under the crotch."""
    g.seam("pouch", [g.bd.through([("f", .052, top), ("f", .056, .95), ("f", .055, .90), ("f", .044, .85), ("p", .030, .800, .08), ("p", .020, .776, .035), ("p", .013, .771, -.004), ("p", .010, .772, -.020)])], mirror=True, strokes=strokes)


@item
def trunks():
    g = Garment("trunks", "Trunks", "underwear_bottom", ref="male", cut="male", tags=["underwear", "boxer briefs", "base", "sport", "plain"])
    bd = g.bd
    g.region("main", "jersey", "#30343d", 1), g.region("band", "webbing", "#1d1f25", 2)
    g.take(ln.lower(.62, 1.05))
    g.cut("waist", ln.level(bd, .975, .985, .995), keep=(0, .85, .1), turn=0)
    legs(g, "ring", .700, .705, .695, .708)
    g.band("waist", .034, height=.0021, region="band", across=.92, clean=True)
    g.band("leg", .016, height=.0014, across=.95)
    g.mark("waist", *elastic(34)), g.mark("leg", *hem(16))
    pouch(g)
    leg_seams(g, 1.0, .70, front=False)
    crotch_folds(g, .9)
    return g


@item
def briefs():
    g = Garment("briefs", "Briefs", "underwear_bottom", ref="female", cut="female", tags=["underwear", "base", "plain"])
    brief_base(g, (.965, .975, .985), dict())
    return g


def brief_base(g, waist, leg, color="#8f8a92", trim="#84808a", band=20, fabric="jersey", trim_fabric="jersey", ref_side=True, wide=.034):
    bd = g.bd
    if not g.regions:
        g.region("main", fabric, color, 1), g.region("band", trim_fabric, trim, 2)
    g.take(ln.lower(.70, waist[0] + .09), .0032)
    g.cut("waist", ln.level(bd, *waist), keep=(0, .85, .1), turn=0)
    legs(g, "brief", turn=.006, **leg)
    g.band("waist", band * 1e-3, height=.0017, region="band", across=.92, clean=True)
    g.band("leg", .0085, height=.0013, region="band", across=.93)
    g.mark("waist", *elastic(band, gather=.7, long=14, period=8))
    g.mark("leg", dict(kind="elastic", d0=.8, d1=7.4), dict(kind="zigzag", d=6.0, wide=2.4, length=1.6), dict(kind="gather", d=8.6, long=9, period=6, deep=.6))
    g.seam("side", [ln.side_seam(bd, waist[1] + .04, .84)], mirror=True, strokes=FLAT)
    g.seam("gusset_f", [bd.through([("p", -.07, .805, .075), ("p", -.03, .801, .083), ("p", 0, .800, .085), ("p", .03, .801, .083), ("p", .07, .805, .075)])], strokes=[dict(kind="seam", d=0, deep=.6), dict(kind="run", d=2.5)])
    g.seam("gusset_b", [bd.through([("p", -.07, .782, -.062), ("p", -.03, .782, -.062), ("p", 0, .782, -.062), ("p", .03, .782, -.062), ("p", .07, .782, -.062)])], strokes=[dict(kind="seam", d=0, deep=.6), dict(kind="run", d=2.5)])
    crotch_folds(g, .7)
    return g


@item
def hipster():
    g = Garment("hipster", "Hipster briefs", "underwear_bottom", ref="female", cut="female", tags=["underwear", "low rise", "plain"])
    return brief_base(g, (.935, .950, .960), dict(side=.870, front=(.080, .822), mid=(.125, .848), back=(.150, .828), seat=(.110, .795), low=(.068, .778)), "#3d4250", "#2f3340", 24)


@item
def high_waist_briefs():
    g = Garment("high_waist_briefs", "High-waisted briefs", "underwear_bottom", ref="female", cut="female", tags=["underwear", "high rise", "retro", "plain"])
    brief_base(g, (1.055, 1.065, 1.070), dict(side=.925), "#b99f8d", "#ab917f", 22)
    waist_folds(g, .8)
    return g


@item
def bandeau():
    g = Garment("bandeau", "Bandeau", "underwear_top", ref="female", cut="female", tags=["underwear", "base", "plain", "strapless"])
    bd = g.bd
    g.region("main", "jersey", "#8f8a92", 1), g.region("band", "jersey", "#84808a", 2)
    g.take(lambda c, w: (c[:, 1] > 1.10) & (c[:, 1] < 1.38) & (w["arm"] < .5), .0036)
    g.cut("top", ln.ring(bd, (1.312, 0), (1.318, 28), (1.303, 58), (1.283, 90), (1.268, 125), (1.262, 180)), keep=(0, 1.22, .1), turn=.006)
    g.cut("bottom", ln.level(bd, 1.158, 1.158, 1.155), keep=(0, 1.22, .1), turn=.006)
    g.band("top", .011, height=.0015, region="band", across=.90)
    g.band("bottom", .017, height=.0017, region="band", across=.90)
    for n, w in (("top", 11), ("bottom", 17)):
        g.mark(n, dict(kind="elastic", d0=1, d1=w - 1.2), dict(kind="zigzag", d=w - 2.2, wide=2.6, length=1.8), dict(kind="gather", d=w + .5, long=11, period=8, deep=.6))
    g.zones[0]["across"] = .90
    g.seam("side", [bd.path("torso", [(1.36, 96), (1.24, 96), (1.10, 96)], smooth=False)], mirror=True, strokes=FLAT)
    return g


@item
def tube_top():
    g = Garment("tube_top", "Tube top", "top", ref="female", cut="female", tags=["strapless", "summer", "party"])
    bd = g.bd
    g.region("main", "rib_fine", "#c8505a", 1, grain=1), g.region("band", "jersey", "#c8505a", 1)
    g.take(ln.wide(1.0, 1.38), .0042)
    g.cut("top", ln.ring(bd, (1.312, 0), (1.318, 28), (1.303, 58), (1.283, 90), (1.268, 125), (1.262, 180)), keep=(0, 1.22, .1), turn=.006)
    bottom_edge(g, 1.045, 1.05, 1.05, 16)
    g.band("top", .014, height=.0016, across=.90)
    g.mark("top", *fold_over(14))
    g.seam("side", [bd.path("torso", [(1.36, 96), (1.24, 96), (1.0, 96)], smooth=False)], mirror=True, strokes=SEAM)
    waist_folds(g, 1.2)
    g.crease("torso", 1.20, 90, .05, 40, lam=.014, amp=.6, turn=12, seed=21)
    return g


def bra(id, label, neck_kind, hole_kind, slot="underwear_top", band=30, color="#3a4657", trim="#2c3646", fabric="lycra", bottom=1.158, tags=(), edge=9, **info):
    g = Garment(id, label, slot, ref="female", cut="female", tags=["bra", *tags], **info)
    bd = g.bd
    g.region("main", fabric, color, 1), g.region("band", "webbing" if fabric == "lycra" else fabric, trim, 2)
    g.take(ln.wide(1.05, 1.47), .0036)
    neck(g, neck_kind, edge, strokes=fold_over(edge))
    holes(g, hole_kind, edge)
    g.cut("hem", ln.level(bd, bottom, bottom, bottom - .003), keep=(0, 1.22, .1), turn=.006)
    g.band("hem", band * 1e-3, height=.0021, region="band", across=.88, clean=True)
    g.mark("hem", *elastic(band, gather=.8))
    top_seams(g, bottom, strokes=FLAT)
    g.zones[0]["across"] = .88
    g.crease("torso", 1.285, 68, .030, 26, lam=.011, amp=.65, turn=55, seed=22)
    g.crease("torso", 1.26, 120, .035, 30, lam=.012, amp=.55, turn=-40, seed=23)
    g.crease("torso", 1.205, 0, .035, 30, lam=.013, amp=.4, turn=0, seed=24)
    return g


@item
def sports_bra():
    g = bra("sports_bra", "Sports bra", "scoop", "racer", tags=("sport", "gym", "running", "yoga", "racerback"))
    bd = g.bd
    g.seam("princess", [bd.through([("f", .112, 1.342), ("f", .098, 1.29), ("f", .090, 1.235), ("f", .086, 1.17), ("f", .086, 1.14)])], mirror=True, cut=False, strokes=FLAT)
    return g


@item
def bralette_plain():
    return bra("bralette_plain", "Plain bralette", "deep_scoop", "strap", band=16, color="#d9cbbd", trim="#d0c1b2", fabric="jersey", tags=("soft", "cotton", "straps"), edge=6)


@item
def undershirt():
    g = Garment("undershirt", "Undershirt", "underwear_top", ref="male", cut="any", tags=["tank", "vest", "ribbed", "singlet"], tuck=True)
    bd = g.bd
    g.region("main", "rib_fine", "#ebeae6", 1, grain=1), g.region("band", "jersey", "#e6e5e0", 1)
    g.take(ln.wide(.84, 1.47), .0046)
    neck(g, "scoop", 9, region="band", strokes=fold_over(9))
    holes(g, "tank", 9, region="band")
    bottom_edge(g, .905, .905, .900, 16)
    top_seams(g, .905, strokes=SEAM)
    waist_folds(g, 1.3), arm_folds(g, .7, .5)
    g.crease("torso", .98, 90, .06, 60, lam=.022, amp=.6, turn=-15, seed=26)
    return g
