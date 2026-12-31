"""Socks, stockings and tights."""
from __future__ import annotations

from . import lines as ln
from .kit import *
from .make import Garment, item


def sock(id, label, top, fabric="rib_fine", color="#e8e6e2", cuff=22, height=.0016, thick=.0013, cuff_color=None, heel_color=None, slot="socks", tags=(), foot="jersey", ref="template", rib=2.6, bump=None, cell=.004, seams=True, **info):
    g = Garment(id, label, slot, ref=ref, tags=["socks", *tags], **info)
    g.thick = thick
    g.region("main", fabric, color, 1, grain=1)
    g.region("cuff", foot, cuff_color or color, 2 if cuff_color else 1, grain=1)
    g.region("sole", foot, color, 1)
    if heel_color:
        g.region("heel", foot, heel_color, 3 if cuff_color else 2)
    foot_sheet(g, top, cell)
    g.cut("top", ln.leg(g.bd, top) if not isinstance(top, tuple) else top, keep=(.17, .05, .0), mirror=True, turn=.006)
    if cuff:
        g.band("top", cuff * 1e-3, height=height, region="cuff", across=.92)
        g.mark("top", *ribbed(cuff, rib))
    foot_seams(g, top)
    g.fill(SOLE, walls=["sole", "heel", "toe"], name="sole", region="sole", height=thick)
    if heel_color:
        g.fill([(.17, .03, -.10)], walls=["heel"], name="heel", region="heel", height=thick * 1.15)
        g.fill([(.19, .02, .148)], walls=["toe"], name="toe", region="heel", height=thick * 1.15)
    g.crease("leg", .118, 0, .030, 75, lam=.010, amp=.9, seed=3)
    g.crease("leg", .10, 180, .025, 60, lam=.010, amp=.5, seed=4)
    return g


@item
def socks_crew():
    return sock("socks_crew", "Crew socks", .245, cuff=30, color="#ecebe7", heel_color="#dcdad5", tags=("crew", "white", "everyday"))


@item
def socks_ankle():
    return sock("socks_ankle", "Ankle socks", .135, cuff=20, color="#ecebe7", heel_color="#c9c8c5", tags=("ankle", "short", "sport"))
