"""Caps, beanies, balaclavas and scarves for the head."""
from __future__ import annotations

import numpy as np

from . import lines as ln
from .kit import *
from .make import Garment, item


def crown(g, line=(1.60, 1.592, 1.56), name="edge", turn=.010, **k):
    """Keep the top of the head above a line: heights at the front, side and back."""
    f, s, b = line
    g.cut(name, head_line(g.bd, (f, 0), (f * .5 + s * .5, 50), (s, 90), (s * .5 + b * .5, 135), (b, 180)), keep=(0, 1.75, .0), turn=turn, **k)


def quarter_seams(g, n=4, start=45, strokes=None, cut=True, low=1.50):
    """Seams from the edge over the top of the head and down the other side: n wedges."""
    bd = g.bd
    top = np.array([0, 1.7083, .012])
    for i in range(n // 2):
        a = start + 360 / n * i
        side = [[np.asarray(bd.chart("head", y, d)).reshape(3) for y in (low, 1.55, 1.60, 1.64, 1.668)] for d in (a, a + 180)]
        q = side[0] + [side[0][-1] * .5 + top * .5 + [0, .009, 0], top, side[1][-1] * .5 + top * .5 + [0, .009, 0]] + side[1][::-1]
        g.seam(f"seg{i}", [bd.through([("p", *p) for p in q])], strokes=strokes, cut=cut)
    g.cap = True


@item
def beanie():
    g = Garment("beanie", "Beanie", "head", tags=["hat", "knit", "winter", "cap"], hair="tuck")
    g.thick = .0026
    g.region("main", "rib_knit", "#3b4a4f", 1, grain=1)
    g.region("cuff", "rib_knit", "#3b4a4f", 1, grain=1)
    head_sheet(g, .050, .0045, low=1.44, offset=.003)
    crown(g, (1.628, 1.600, 1.560))
    g.band("edge", .062, height=.0062, region="cuff", across=.96)
    quarter_seams(g, 4, 45, strokes=[dict(kind="seam", d=0, deep=.9)])
    for z in g.zones:
        z["across"] = 1.0
    return g


@item
def swim_cap():
    g = Garment("swim_cap", "Swim cap", "head", tags=["swimming", "cap", "silicone", "sport"], hair="tuck")
    g.thick = .0009
    g.region("main", "latex", "#1d4f8c", 1)
    head_sheet(g, .030, .004, low=1.46)
    crown(g, (1.640, 1.585, 1.535), turn=.004)
    g.band("edge", .006, height=.0014)
    quarter_seams(g, 2, 90)
    return g
