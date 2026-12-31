"""Trousers, shorts and skirts beyond the basics."""
import numpy as np

from .. import details as D
from ..families import at_height, back_pockets, belt_loops, both, flip_x, fly, jeans, joggers, scoop_pocket, skirt, table, trousers, waist_front
from ..outerwear import flap_pocket


def _snap(f, name, at):
    D.button(f, name, at, d=.0150, t=.0030, lift=.0010)


def _cargo(top, w=.165, h=.185):
    def details(f):
        scoop_pocket(f, width=.055, depth=.165, slant=True, rivets=False, coin=False, kind="top", rows=(.0020, .0080))
        fly(f, kind="top"), waist_front(f, kind="top", metal=False), belt_loops(f, kind="top")
        f.along("waistband", .0020, "top")

        def thigh(name, m, s):
            x = at_height(table(f, "front_l", "right"), top - h / 2)[0] - w / 2 - .006
            flap_pocket(f, "cargo_" + s, name, (x, top), w=w, h=h, flap=.062, t=.0034, puff=.0060, m=m, pleat=True, corner=.006, button=_snap)

        both(f, "front", thigh)

        def seat(name, m, s):
            mid = table(f, "back_l", "right")
            y = mid[-1, 1] - .085
            flap_pocket(f, "seat_" + s, name, (np.interp(y, mid[:, 1], mid[:, 0]) - .125, y), w=.140, h=.150, flap=.052, t=.0026, puff=.0012, m=m, corner=.010, button=_snap)

        both(f, "back", seat)

    return details


_B = dict(buttons=dict(fabric="plastic", color="#3b382c"), thread=dict(fabric="poplin", color="#6d6a52"))
trousers("cargo_pants", "Cargo trousers", cloth="twill", fit="relaxed", heavy=False, thick=.0011, hem=.026, extra_finish=_cargo(-.235), main=dict(fabric="ripstop", color="#6b6a4f"), more=_B, info=dict(tags=["cargo", "cargo pants", "trousers", "utility", "military", "streetwear", "pockets", "tactical"]))
trousers("cargo_shorts", "Cargo shorts", cloth="twill", fit="relaxed", heavy=False, thick=.0011, hem=.026, inseam=.265, extra_finish=_cargo(-.050, w=.155, h=.165), main=dict(fabric="twill", color="#a08f6c"), more=_B, info=dict(tags=["cargo shorts", "shorts", "summer", "utility", "outdoor", "pockets"]))
jeans("denim_shorts", "Denim shorts", inseam=.150, fit="slim", main=dict(fabric="denim", color="#6f8aa3"), info=dict(tags=["shorts", "denim", "summer", "casual", "jean shorts", "jorts"]))
joggers("sweatpants", "Sweatpants", ankle=0, fit="relaxed", hem=.022, main=dict(fabric="fleece", color="#3a3d42"), info=dict(tags=["sweatpants", "loungewear", "gym", "casual", "comfortable", "open hem", "pants"]))


def _jean_skirt(f):
    q = f.G.panels["waistband"].Q
    h = q[-1, 0, 1]
    b = f.G.panels["front"].Q if "front" in f.G.panels else None
    if b is not None:
        y1, y0 = -.002, b[..., 1].min() + .004
        y = np.linspace(y0, y1, 80)
        f.stitch("front", np.stack([0 * y, y], 1), "fell")
        for d in (.0022, .0085):
            f.stitch("front", np.stack([0 * y + d, y], 1), "heavy")
        for m in (1, -1):  # curved pockets
            t = np.linspace(0, 1, 40)
            w = np.interp(-.004, b[:, -1, 1][np.argsort(b[:, -1, 1])], b[:, -1, 0][np.argsort(b[:, -1, 1])])
            c = np.stack([m * (w - .105 + .105 * t ** 2.2), -.002 - .070 * (1 - (1 - t) ** 2.4)], 1)
            c = c[np.abs(c[:, 0]) < w - .001]
            f.stitch("front", c, "fell"), f.stitch("front", c + [-.0024 * m, -.0010], "heavy"), f.stitch("front", c + [-.0086 * m, -.0030], "heavy")


skirt("skirt_mini_denim", "Denim mini skirt", cloth="denim", flare=.04, ease=.015, gap=.0025, length="mini", heavy=True, thick=.0012, extra_finish=_jean_skirt, main=dict(fabric="denim", color="#4d6a88"), info=dict(thread="#c08a45", tags=["denim skirt", "mini", "jean skirt", "casual", "summer", "streetwear"]))
skirt("skirt_midi", "Satin midi skirt", cloth="satin", cut="a_line", flare=.95, length="midi", thick=.0006, main=dict(fabric="satin", color="#5d3a44"), info=dict(tags=["midi skirt", "satin", "elegant", "office", "evening", "silk", "a-line"]))
