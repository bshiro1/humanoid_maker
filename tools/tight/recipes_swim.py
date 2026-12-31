"""Swimwear, leotards and bodysuits."""
from __future__ import annotations

from . import lines as ln
from .kit import *
from .make import Garment, item


def onepiece(id, label, neck_kind="scoop", hole="tank", u=None, leg=None, ring=None, fabric="lycra", color="#20304a", trim=None, slot="one_piece", ref="female", cut="any", tags=(), thick=.0008, target=.0046, folds=.8, strokes=SEAM, neck_mm=9, edge=8, neck_line=None, hi=1.47, regions=(), seams=True, grain=0, mid=None, cuff_mm=14, leg_mm=14, across=.93, neck_strokes=None, take_lo=None, armscye=True, **info):
    """Trunk with or without sleeves, ending in a brief line (leg) or in legs (ring heights)."""
    g = Garment(id, label, slot, ref=ref, cut=cut, tags=[*tags], **info)
    bd = g.bd
    g.thick = thick
    g.region("main", fabric, color, 1, grain=grain), g.region("trim", fabric, trim or color, 2 if trim else 1)
    for r in regions:
        g.region(*r)
    lo = (min(ring) - .05) if ring else .70
    g.take(ln.wide(take_lo or lo, hi, (u or 0) + .14), target)
    if neck_line is not None:
        g.cut("neck", neck_line, keep=(0, 1.2, .1), turn=.006)
        if neck_mm:
            g.band("neck", neck_mm * 1e-3, height=thick * 1.9, region="trim", across=.95), g.mark("neck", *(neck_strokes or fold_over(neck_mm)))
    else:
        neck(g, neck_kind, neck_mm, height=thick * 1.8, region="trim", strokes=neck_strokes or fold_over(neck_mm))
    if u is None:
        holes(g, hole, edge, height=thick * 1.8, region="trim")
    else:
        sleeves(g, u, cuff_mm, height=thick * 1.7)
    if ring:
        g.cut("leg", ln.leg(bd, *ring), keep=(0, 1.2, .1), mirror=True, turn=.010)
        if leg_mm:
            g.band("leg", leg_mm * 1e-3, height=thick * 1.7, across=.95), g.mark("leg", *hem(leg_mm))
    else:
        g.cut("leg", ln.brief(bd, **(leg or {})), keep=(0, 1.2, .1), mirror=True, turn=.005)
        g.band("leg", edge * 1e-3, height=thick * 1.8, region="trim", across=.93), g.mark("leg", *fold_over(edge))
    if seams:
        if ring:
            mid = mid or ("front", "back")
            if "front" in mid:
                g.seam("front", [ln.front(bd, 1.50)], strokes=strokes, **ln.MIDDLE)
            if "back" in mid:
                g.seam("back", [ln.seat(bd, 1.52)], strokes=strokes, **ln.MIDDLE)
            g.seam("inseam", [ln.inseam(bd, min(ring) - .04)], strokes=strokes)
            g.seam("legside", [ln.side_seam(bd, 1.262, min(ring) - .03)], mirror=True, strokes=strokes)
            if u is not None:
                g.seam("side", [bd.through([("s", 1.225, .024), ("s", 1.245, .016), ("p", .172, 1.262, .0), ("p", .180, 1.274, -.002)] + [("arm", v, 184) for v in np.arange(.14, u + .06, .16)] + [("arm", u + .08, 184)])], mirror=True, strokes=strokes)
            else:
                g.seam("side", [bd.through([("s", 1.225, .024), ("s", 1.245, .016), ("p", .172, 1.262, .0), ("p", .186, 1.288, -.002)])], mirror=True, strokes=strokes)
        else:
            y = (leg or {}).get("side", .935)
            g.seam("side", [ln.side_and_arm(bd, y - .06, u)], mirror=True, strokes=strokes)
            g.seam("gusset_f", [bd.through([("p", -.07, .805, .075), ("p", -.03, .801, .083), ("p", 0, .800, .085), ("p", .03, .801, .083), ("p", .07, .805, .075)])], strokes=[dict(kind="seam", d=0, deep=.4)])
            g.seam("gusset_b", [bd.through([("p", -.07, .782, -.062), ("p", -.03, .782, -.062), ("p", 0, .782, -.062), ("p", .03, .782, -.062), ("p", .07, .782, -.062)])], strokes=[dict(kind="seam", d=0, deep=.4)])
        if u is not None and armscye:
            g.seam("armscye", ln.armhole(bd, "sleeve"), mirror=True, strokes=strokes)
        g.seam("shoulder", [ln.shoulder(bd, .04, .172 if u is not None else .16)], mirror=True, strokes=strokes)
    g.zones[0]["across"] = across
    if folds:
        crotch_folds(g, folds), waist_folds(g, folds), arm_folds(g, folds, u or .5)
        if ring and min(ring) < .42:
            knee_folds(g, folds)
        if ring and min(ring) < .2:
            ankle_folds(g, folds)
    return g


HIGH = dict(side=1.000, front=(.066, .855), mid=(.112, .930), back=(.148, .930), seat=(.110, .845), low=(.066, .792))
NORMAL = dict(side=.945, front=(.074, .840), mid=(.115, .893), back=(.150, .878), seat=(.112, .812), low=(.068, .783))


@item
def swimsuit():
    return onepiece("swimsuit", "Swimsuit", "deep_scoop", "strap", leg=NORMAL, color="#1c5f73", cut="female", tags=("swimwear", "beach", "pool", "summer"))


@item
def swimsuit_racing():
    g = onepiece("swimsuit_racing", "Racing swimsuit", "scoop", "racer", leg=NORMAL, color="#14181f", trim="#14181f", cut="female", tags=("swimwear", "sport", "competition", "pool", "racerback"), regions=[("side", "lycra", "#c2362f", 3)], folds=.6)
    bd = g.bd
    g.seam("flash_f", [bd.through([("f", .150, 1.275), ("f", .118, 1.19), ("f", .100, 1.10), ("f", .108, 1.01), ("f", .130, .94), ("f", .150, .89)])], mirror=True, cut=False, strokes=FLAT)
    g.seam("flash_b", [bd.through([("b", .150, 1.27), ("b", .122, 1.19), ("b", .108, 1.10), ("b", .118, 1.01), ("b", .140, .94), ("b", .160, .88)])], mirror=True, cut=False, strokes=FLAT)
    g.fill([(.145, 1.10, .035), (.16, 1.0, .02), (.15, 1.2, .02)], walls=["flash_f", "flash_b", "leg_band_in", "hole_band_in"], name="flash", region="side")
    return g


@item
def leotard():
    return onepiece("leotard", "Leotard", "scoop", u=1.93, leg=HIGH, color="#5a2036", ref="female", cut="female", tags=("dance", "ballet", "gymnastics", "long sleeves"))


@item
def bodysuit_long():
    return onepiece("bodysuit_long", "Long-sleeved bodysuit", "low_crew", u=1.93, leg=NORMAL, fabric="jersey", color="#26282e", slot="top", ref="female", cut="female", tags=("bodysuit", "long sleeves", "everyday", "tucked"), tuck=True, neck_mm=12, neck_strokes=ribbed(12), folds=1.1)


@item
def catsuit():
    g = onepiece("catsuit", "Catsuit", layer=12, u=1.95, ring=(.105, .105, .105, .105), fabric="vinyl", color="#141417", tags=("spy", "action", "shiny", "tight", "leather look"), hi=1.55, neck_line=ln.neck_ring(ln.body_("female"), 1.440, 1.468, 1.484), neck_mm=26, target=.0060, folds=1.5, strokes=PLAIN, thick=.0011)
    zipper(g, 1.02)
    return g


def zipper(g, bottom, name="front", mm=9, top=None):
    """Front zip: two tapes and a row of teeth along the middle line."""
    ok = lambda Q: Q[:, 1] > bottom
    g.mark(name, dict(kind="zip", d=0, w=mm / 2, only=ok, reach=8))
    return g


@item
def wetsuit():
    bd = ln.body_("male")
    g = onepiece("wetsuit", "Wetsuit", layer=12, u=1.90, ring=(.125, .125, .125, .125), fabric="neoprene", color="#16181c", trim="#101114", ref="male", tags=("diving", "surf", "swimming", "neoprene", "sea"), hi=1.54, neck_line=ln.neck_ring(bd, 1.446, 1.470, 1.486), neck_mm=30, target=.0062, folds=1.0, strokes=FLAT, thick=.0032, regions=[("arms", "neoprene", "#2b5f86", 3), ("knees", "rubber", "#1a1b1d", 0)], armscye=False)
    raglan(g)
    bd = g.bd
    g.fill([(.30, 1.25, .0), (.45, 1.10, .02), (.12, 1.43, -.01)], walls=["raglan", "cuff_band_in", "neck_band_in"], name="arms", region="arms", height=.0032)
    g.seam("knee", [bd.through([("leg", .545, 0), ("leg", .535, 42), ("leg", .47, 62), ("leg", .40, 45), ("leg", .375, 0), ("leg", .40, -45), ("leg", .47, -62), ("leg", .535, -42)], closed=True)], mirror=True, cut=False, strokes=[dict(kind="groove", d=1, deep=.5)])
    g.fill([(.135, .466, .05)], walls=["knee"], name="knee", region="knees", height=.0042)
    zipper(g, .98, "back")
    return g


@item
def racing_suit():
    bd = ln.body_("male")
    g = onepiece("racing_suit", "Racing driver suit", layer=12, u=1.92, ring=(.10, .10, .10, .10), fabric="twill", color="#b3262b", trim="#1a1b1f", ref="male", tags=("motorsport", "driver", "karting", "pilot", "stripes"), hi=1.52, neck_line=ln.neck_ring(bd, 1.430, 1.458, 1.474), neck_mm=30, target=.0062, folds=1.9, strokes=PLAIN, thick=.0018, regions=[("white", "twill", "#e9e8e4", 3)], across=.99)
    bd = g.bd
    from .suit_kit import poly, strip

    strip(g, "stripe", bd.through([("s", y, z) for y, z in ((1.215, .024), (1.15, .036), (1.05, .033), (.95, .019), (.80, .003), (.60, -.008), (.40, -.023), (.25, -.040), (.13, -.046))]), 34, "white", height=.0022, clean=False, strokes=None)
    strip(g, "sleeve", poly(bd, [("t", .075, -.018), ("t", .120, -.018), ("arm", .02, 0), ("arm", .5, 0), ("arm", 1.0, 0), ("arm", 1.5, 0), ("arm", 1.84, 0)], closed=False), 34, "white", height=.0022, clean=False, strokes=None)
    g.seam("belt_a", ln.level(bd, 1.075, 1.080, 1.085), cut=False, strokes=PLAIN), g.seam("belt_b", ln.level(bd, 1.030, 1.035, 1.040), cut=False, strokes=PLAIN)
    g.fill([(0, 1.055, .12), (.15, 1.055, .035), (0, 1.055, -.03)], walls=["belt_a", "belt_b"], name="belt", region="trim", height=.0038)
    zipper(g, .95)
    return g


@item
def speed_suit():
    bd = ln.body_("male")
    g = onepiece("speed_suit", "Speed suit", layer=12, u=1.95, ring=(.10, .10, .10, .10), fabric="lycra", color="#1d3f8f", trim="#12254f", ref="male", tags=("skating", "cycling", "bobsleigh", "sport", "aerodynamic"), hi=1.54, neck_line=ln.neck_ring(bd, 1.448, 1.474, 1.490), neck_mm=24, target=.0062, folds=.45, strokes=FLAT, regions=[("limb", "pique", "#e6483c", 3)])
    bd = g.bd
    g.seam("wave_f", ln.sym(bd, [("f", 0, 1.235), ("f", .05, 1.255), ("f", .11, 1.30), ("f", .155, 1.37), ("t", .175, .010), ("t", .178, -.03), ("b", .15, 1.36), ("b", .10, 1.29), ("b", .05, 1.24), ("b", 0, 1.215)]), cut=False, strokes=FLAT)
    g.seam("thigh", [bd.path("leg", [(.70, 0), (.80, 90), (.70, 180), (.60, 270)], closed=True)], mirror=True, cut=False, strokes=FLAT)
    g.fill([(.30, 1.25, 0), (.12, 1.42, 0)], walls=["wave_f", "cuff_band_in", "neck_band_in"], name="upper", region="limb")
    g.fill([(.135, .45, .05), (.135, .45, -.05), (.15, .3, -.05)], walls=["thigh", "leg_band_in"], name="lower", region="trim")
    zipper(g, 1.0)
    return g
