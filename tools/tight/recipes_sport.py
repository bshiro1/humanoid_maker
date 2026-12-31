"""Leggings, shorts and close-fitting tops."""
from __future__ import annotations

from . import lines as ln
from .kit import *
from .make import Garment, item


def leggings_(id, label, end=.108, waist=(1.050, 1.055, 1.062), fabric="lycra", color="#23262d", band=75, slot="bottom", tags=(), ref="female", cut="any", trim=None, side=False, front=True, target=.0050, thick=.0008, folds=1.0, strokes=FLAT, legs_=None, hemw=14, regions=(), take=None, **info):
    g = Garment(id, label, slot, ref=ref, cut=cut, tags=[*tags], **info)
    g.thick = thick
    g.region("main", fabric, color, 1), g.region("band", fabric, trim or color, 2 if trim else 1)
    for r in regions:
        g.region(*r)
    g.take(take or ln.lower(end - .05, waist[0] + .08), target)
    g.cut("waist", ln.level(g.bd, *waist), keep=(0, .85, .1), turn=.012)
    legs(g, "ring", *(legs_ or (end, end, end, end)))
    if band:
        g.band("waist", band * 1e-3, height=thick * 1.9, region="band", across=.92)
        g.mark("waist", dict(kind="run", d=6, length=2.4), dict(kind="seam", d=band, deep=.8, reach=band + 6), dict(kind="gather", d=band + 1, long=12, period=9, deep=.6, reach=band + 34))
    if hemw:
        g.band("leg", hemw * 1e-3, height=thick * 1.7, across=.95)
        g.mark("leg", *hem(hemw))
    leg_seams(g, waist[0], end, strokes, front=front, side=side)
    crotch_folds(g, folds)
    if end < .42:
        knee_folds(g, folds)
    if end < .2:
        ankle_folds(g, folds)
    waist_folds(g, .5 * folds)
    return g


@item
def leggings():
    return leggings_("leggings", "Leggings", tags=("sport", "yoga", "gym", "tight", "everyday"))


@item
def leggings_capri():
    return leggings_("leggings_capri", "Capri leggings", .305, color="#3b2f45", tags=("sport", "yoga", "gym", "short"))


@item
def bike_shorts():
    return leggings_("bike_shorts", "Bike shorts", .545, color="#1f2126", tags=("sport", "cycling", "gym", "shorts"), hemw=22)


@item
def running_tights():
    g = leggings_("running_tights", "Running tights", waist=(1.0, 1.01, 1.02), color="#1c1f26", band=34, trim="#15171c", ref="male", tags=("sport", "running", "gym", "panels"), side=False, regions=[("panel", "pique", "#2a3040", 3), ("reflect", "nylon", "#c9ced3", 0)])
    bd = g.bd
    a = bd.through([("s", 1.01, .062), ("s", .97, .062), ("s", .90, .058), ("s", .80, .050), ("s", .65, .034), ("s", .50, .022), ("s", .40, .000), ("s", .30, -.018), ("s", .22, -.040), ("leg", .14, 150), ("leg", .06, 160)])
    b = bd.through([("s", 1.01, -.016), ("s", .97, -.022), ("s", .90, -.040), ("s", .80, -.046), ("s", .65, -.044), ("s", .50, -.046), ("s", .40, -.062), ("leg", .34, 165), ("leg", .29, 195), ("leg", .25, 235), ("leg", .23, 285)])
    g.seam("panel_a", [a], mirror=True, cut=False, strokes=FLAT), g.seam("panel_b", [b], mirror=True, cut=False, strokes=FLAT)
    g.fill([(.185, .72, -.01), (.165, .45, -.02)], walls=["panel_a", "panel_b", "waist_band_in", "front", "back", "inseam", "leg_band_in"], name="panel", region="panel")
    return g


@item
def leggings_leather():
    g = leggings_("leggings_leather", "Leather leggings", fabric="vinyl", color="#17171a", tags=("leather", "party", "rock", "shiny"), folds=1.5, thick=.0010, strokes=PLAIN)
    g.seam("knee_a", [g.bd.path("leg", [(.530, 270), (.535, 320), (.540, 360), (.535, 400), (.530, 450)])], mirror=True, cut=False, strokes=PLAIN)
    g.seam("knee_b", [g.bd.path("leg", [(.405, 270), (.400, 320), (.398, 360), (.400, 400), (.405, 450)])], mirror=True, cut=False, strokes=PLAIN)
    g.crease("leg", .66, 20, .12, 90, lam=.030, amp=.7, turn=-25, seed=41)
    return g


def top_(id, label, neck_kind="crew", hole="tank", u=None, hem_y=(.93, .93, .925), fabric="jersey", color="#8a8f98", slot="top", ref="female", cut="any", trim=None, tags=(), neck_mm=13, neck_strokes=None, hem_mm=18, cuff_mm=16, target=.0048, thick=.0008, folds=1.0, strokes=SEAM, grain=0, lower=0.0, armscye=True, hi=1.47, regions=(), across=.94, neck_line=None, **info):
    g = Garment(id, label, slot, ref=ref, cut=cut, tags=[*tags], **info)
    g.thick = thick
    g.region("main", fabric, color, 1, grain=grain), g.region("trim", fabric, trim or color, 2 if trim else 1, grain=grain)
    for r in regions:
        g.region(*r)
    g.take(ln.wide(min(hem_y) - .05, hi, (u or 0) + .14), target)
    if neck_line is not None:
        g.cut("neck", neck_line, keep=(0, 1.2, .1), turn=.006)
        if neck_mm:
            g.band("neck", neck_mm * 1e-3, height=thick * 2.0, region="trim", across=.94), g.mark("neck", *(neck_strokes or fold_over(neck_mm)))
    else:
        neck(g, neck_kind, neck_mm, lower=lower, height=thick * 1.9, region="trim", strokes=neck_strokes)
    if u is None:
        holes(g, hole, 9, height=thick * 1.8, region="trim")
    else:
        sleeves(g, u, cuff_mm, height=thick * 1.7)
    bottom_edge(g, *hem_y, hem_mm, height=thick * 1.7)
    top_seams(g, min(hem_y), u, strokes, armscye)
    g.zones[0]["across"] = across
    waist_folds(g, folds), arm_folds(g, folds, u or .5)
    if min(hem_y) < 1.0:
        g.crease("torso", .98, 90, .06, 60, lam=.022, amp=.5 * folds, turn=-15, seed=26)
    return g


@item
def tshirt_tight():
    return top_("tshirt_tight", "Fitted T-shirt", "crew", u=.50, color="#f0efec", tags=("tshirt", "tee", "everyday", "cotton", "slim"), folds=1.35, ref="male", hem_y=(.905, .905, .90))


@item
def crop_top():
    return top_("crop_top", "Crop top", "wide", u=.30, hem_y=(1.115, 1.115, 1.11), fabric="rib_fine", grain=1, color="#d8a7a0", tags=("short", "summer", "ribbed", "party"), cut="female", folds=.9)


@item
def tank_tight():
    return top_("tank_tight", "Fitted tank top", "scoop", "tank", color="#2b2d33", tags=("tank", "sleeveless", "summer", "gym", "everyday"), folds=1.2, neck_strokes=fold_over(13))


@item
def turtleneck_tight():
    g = top_("turtleneck_tight", "Fitted turtleneck", u=1.93, fabric="rib_fine", grain=1, color="#2a2b30", tags=("turtleneck", "long sleeves", "winter", "elegant", "knit"), hi=1.56, neck_mm=0, thick=.0013, cuff_mm=40, folds=1.2, neck_line=ln.neck_ring(ln.body_("female"), 1.468, 1.490, 1.505))
    g.band("neck", .045, height=.0040, region="trim", across=.97)
    g.mark("neck", dict(kind="run", d=2, length=.1, reach=3))
    return g


@item
def halter_top():
    pts = [("f", 0, 1.365), ("f", .040, 1.380), ("f", .058, 1.420), ("t", .064, -.012), ("b", .045, 1.452), ("b", 0, 1.448)]
    hole = [("t", .082, -.012), ("f", .082, 1.405), ("f", .104, 1.345), ("f", .143, 1.288), ("p", .166, 1.250, .000), ("b", .148, 1.235), ("b", .105, 1.205), ("b", .060, 1.190), ("b", .018, 1.215), ("b", .012, 1.32), ("b", .022, 1.405), ("b", .055, 1.440)]
    g = top_("halter_top", "Halter top", pts, hole, hem_y=(1.02, 1.02, 1.02), fabric="jersey", color="#1f6f78", cut="female", tags=("halter", "summer", "party", "backless"), neck_strokes=fold_over(13))
    return g


@item
def compression_shirt():
    g = top_("compression_shirt", "Compression shirt", "low_crew", u=.62, fabric="lycra", color="#1d2733", trim="#141c26", ref="male", tags=("sport", "gym", "training", "tight"), strokes=FLAT, folds=.7, neck_strokes=fold_over(10), neck_mm=10, regions=[("panel", "pique", "#2b3b4e", 3)], hem_y=(.905, .905, .90))
    bd = g.bd
    g.seam("chest", [bd.through([("f", .176, 1.300), ("f", .160, 1.262), ("f", .135, 1.215), ("f", .118, 1.15), ("f", .115, 1.08), ("f", .125, 1.0), ("f", .130, .93), ("f", .130, .87)])], mirror=True, cut=False, strokes=FLAT)
    g.seam("flank", [bd.through([("b", .176, 1.300), ("b", .158, 1.250), ("b", .130, 1.20), ("b", .118, 1.12), ("b", .118, 1.03), ("b", .130, .93), ("b", .132, .87)])], mirror=True, cut=False, strokes=FLAT)
    g.fill([(.16, 1.10, .03), (.17, .97, .02)], walls=["chest", "flank", "armscye", "hem_band_in"], name="panel", region="panel")
    return g


@item
def rash_guard():
    g = top_("rash_guard", "Rash guard", u=1.93, fabric="lycra", color="#20262e", trim="#20262e", ref="male", tags=("surf", "swimming", "sport", "long sleeves"), strokes=FLAT, folds=.7, armscye=False, hi=1.54, neck_mm=18, neck_line=ln.neck_ring(ln.body_("male"), 1.436, 1.462, 1.478), regions=[("sleeve", "lycra", "#2f7f86", 3)], hem_y=(.905, .905, .90))
    raglan(g)
    g.fill([(.30, 1.25, .0), (.45, 1.10, .02)], walls=["raglan", "cuff"], name="sleeve", region="sleeve")
    return g
