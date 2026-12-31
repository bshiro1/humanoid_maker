"""More socks, stockings, tights and leg warmers."""
from __future__ import annotations

import numpy as np

from . import cloth, wrap
from . import lines as ln
from .kit import *
from .make import Garment, item
from .recipes_feet import sock
from hm import noise


@item
def socks_knee():
    g = sock("socks_knee", "Knee socks", .418, cuff=32, color="#23283a", heel_color="#1c2030", tags=("knee", "school", "long"), cell=.0046)
    g.crease("leg", .30, 180, .07, 90, lam=.022, amp=.35, turn=8, seed=71)
    return g


@item
def socks_football():
    g = sock("socks_football", "Football socks", .425, cuff=0, fabric="jersey", color="#c3272b", cuff_color="#f2f1ee", heel_color="#1d1e22", tags=("soccer", "sport", "stripes", "long", "team"), cell=.0046, thick=.0018)
    g.stripe("top", -.004, .034, region="cuff", height=.0024, across=.92)
    g.stripe("top", .050, .064, region="cuff", height=.0019)
    g.stripe("top", .076, .090, region="cuff", height=.0019)
    g.mark("top", *ribbed(34, 3.0, .5), dict(kind="seam", d=50, deep=.25, reach=96), dict(kind="seam", d=64, deep=.25, reach=96), dict(kind="seam", d=76, deep=.25, reach=96), dict(kind="seam", d=90, deep=.25, reach=96))
    g.crease("leg", .16, 180, .05, 120, lam=.013, amp=.7, seed=72)
    return g


@item
def socks_noshow():
    bd = ln.body_("template")
    # a low opening around the foot: instep, outer ankle, heel, inner ankle
    top = [bd.through([("p", .176, .062, .060), ("p", .205, .040, .020), ("p", .206, .044, -.040), ("p", .190, .058, -.085), ("p", .170, .064, -.104), ("p", .150, .058, -.085), ("p", .140, .046, -.040), ("p", .147, .044, .020)], closed=True)]
    g = Garment("socks_noshow", "No-show socks", "socks", tags=["socks", "invisible", "liner", "summer", "short"])
    g.thick = .0010
    g.region("main", "jersey", "#d9cfc2", 1), g.region("heel", "jersey", "#cfc4b6", 1)
    foot_sheet(g, .14, .0036)
    g.cut("top", top, keep=(.17, .005, .0), mirror=True, turn=.005)
    g.band("top", .008, height=.0017, across=.90)
    g.mark("top", *fold_over(8))
    foot_seams(g, .10)
    g.fill([(.19, .02, .148)], walls=["toe"], name="toe", region="heel", height=.0012)
    return g


@item
def socks_wool():
    """Thick, ribbed and slipping down a little."""
    g = Garment("socks_wool", "Thick wool socks", "socks", tags=["socks", "winter", "warm", "ribbed", "boots", "hiking", "slouchy"])
    g.thick = .0030
    g.region("main", "rib_wide", "#8b8378", 1, grain=1), g.region("cuff", "rib_wide", "#8b8378", 1, grain=1), g.region("sole", "sweater_knit", "#8b8378", 1), g.region("heel", "sweater_knit", "#6d3b34", 2)
    foot_sheet(g, .27, .0046)
    g.cut("top", ln.leg(g.bd, .262, .258, .264, .259), keep=(.17, .05, .0), mirror=True, turn=.012)
    g.band("top", .045, height=.0046, region="cuff", across=.95)
    g.mark("top", dict(kind="seam", d=45, deep=1.0, reach=52))
    foot_seams(g, .262)
    g.fill(SOLE, walls=["sole", "heel", "toe"], name="sole", region="sole", height=.0030)
    g.fill([(.17, .03, -.10)], walls=["heel"], name="heel", region="heel", height=.0033), g.fill([(.19, .02, .148)], walls=["toe"], name="toe", region="heel", height=.0033)
    
    g.crease("leg", .125, 0, .030, 130, lam=.013, amp=1.6, turn=0, seed=73), g.crease("leg", .150, 180, .045, 120, lam=.015, amp=1.3, turn=6, seed=74)
    return g


def leg_sheet(g, top, cell=.0055, feet=True):
    """Skin of the trunk and both legs in one net, with joined toes."""
    bd = g.bd
    g.st = wrap.sheet(bd, ((-.26, -.03, -.17), (.26, top, .25)), .013, cell, only=bd.w["arm"][bd.F].mean(1) < .5, both=False, where=lambda P: smoothstep(.16, .09, P[:, 1]))
    g.wall = (geom.Surface(g.st.V, g.st.F), geom.vertex_normals(g.st.V, g.st.F).astype(float))
    return g


def tights_(id, label, fabric, color, thick, tags, grain=0, band=30, rib=None, **info):
    g = Garment(id, label, "legwear", ref="female", cut="any", tags=["tights", "legwear", *tags], **info)
    g.thick = thick
    g.region("main", fabric, color, 1, grain=grain), g.region("band", "jersey", color, 1), g.region("sole", "jersey", color, 1)
    leg_sheet(g, 1.12)
    g.cut("waist", ln.level(g.bd, 1.045, 1.050, 1.055), keep=(0, .85, .1), turn=.006)
    g.band("waist", band * 1e-3, height=thick + .0010, region="band", across=.92)
    g.mark("waist", *elastic(band, gather=.7))
    g.seam("front", [ln.front(g.bd, 1.08)], strokes=SEAM, **ln.MIDDLE), g.seam("back", [ln.seat(g.bd, 1.08)], strokes=SEAM, **ln.MIDDLE)
    foot_seams(g, .12, heel=False)
    bd = g.bd
    y = list(np.arange(.72, .13, -.09))
    left = np.array([bd.spot("leg", v, 268) for v in y] + [bd.spot("leg", .10, 262)])
    p = np.concatenate([(left * [-1, 1, 1])[::-1], [[-.016, .768, -.005], [0, .771, -.005], [.016, .768, -.005]], left])
    g.seam("inseam", [bd.through([("p", *q) for q in p] )])
    g.fill(SOLE, walls=["sole", "heel", "toe"], name="sole", region="sole", height=thick)
    crotch_folds(g, .5), knee_folds(g, .7), ankle_folds(g, .8)
    return g


@item
def tights_opaque():
    return tights_("tights_opaque", "Opaque tights", "lycra", "#1b1b20", .0005, ("opaque", "everyday", "elegant", "winter"))


@item
def tights_ribbed():
    return tights_("tights_ribbed", "Ribbed tights", "rib_fine", "#4b4650", .0011, ("ribbed", "knit", "winter", "warm"), grain=1)


@item
def stockings_sport():
    g = sock("stockings_sport", "Compression stockings", .625, cuff=45, fabric="pique", color="#20242c", cuff_color="#b8d433", heel_color="#2c313b", slot="legwear", tags=("compression", "sport", "running", "over the knee", "long"), cell=.0052, thick=.0010, height=.0017)
    knee_folds(g, .8)
    g.seam("calf", [g.bd.through([("leg", .44, 235), ("leg", .36, 215), ("leg", .27, 212), ("leg", .17, 225)])], mirror=True, cut=False, strokes=[dict(kind="flatlock", d=0, wide=4)])
    return g


@item
def leg_warmers():
    g = Garment("leg_warmers", "Leg warmers", "legwear", tags=["dance", "eighties", "knit", "wool", "winter", "ballet"], layer=26)
    g.thick = .0032
    g.region("main", "sweater_knit", "#a14a56", 1, grain=1)
    bd = g.bd
    g.take(ln.lower(.02, .52), .0050)
    g.cut("upper", ln.leg(bd, .425, .420, .425, .420), keep=(.13, .25, .0), mirror=True, turn=.012), g.cut("leg", ln.leg(bd, .098, .090, .072, .085), keep=(.13, .25, .0), mirror=True, turn=.012)
    for n, w in (("upper", 38), ("leg", 38)):
        g.band(n, w * 1e-3, height=.0042, across=.94), g.mark(n, *ribbed(w, 4.2, .9))
    g.seam("back", [bd.through([("leg", y, 180) for y in np.linspace(.46, .05, 9)])], mirror=True)

    def slump(X, G):
        st = G.st
        y = st.V[:, 1]
        free = smoothstep(.415, .36, y) * smoothstep(.060, .10, y)
        rng = noise.fbm(st.V * 100, .16, 3, seed=52)
        out = smoothstep(.40, .10, y)
        P = X + geom.normalize(st.N * [1, .2, 1]) * (free * .004 * (1 + rng) + .007 * out ** 2 + .004 * free * out * (1 + 1.5 * rng))[:, None]
        along = 1 + .30 * free * out * (1 + .6 * noise.fbm(st.V * 100, .09, 2, seed=54))
        return cloth.relax(X, st.F, *G.wall_(), gap=G.air + .0005, along=G.down, m_along=along, m_across=1.03 + .10 * out, start=P, target=P, hold=np.where(free > .02, .002, .05), bend=.45, squash=1.0, steps=110, sweeps=12, damp=.86, thick=.0062, mu=.5, gravity=.0002, weight=free)

    g.after.append(slump)
    return g
