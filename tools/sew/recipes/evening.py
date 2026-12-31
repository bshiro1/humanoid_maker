"""Men's evening dress: the tailcoat of butlers, conductors, stage magicians and grooms."""
from __future__ import annotations

import numpy as np

from .. import details as D
from ..duo import before, mirrored
from ..families import flip_x, jacket


def _silk_lapels(f):
    mirrored(free=(("front", -.300), ("lapel", -9.0)))(f)
    for n in ("lapel_l", "lapel_r"):
        f.grids[n].region = "facing"


def _tails(f):
    """Two rows of three buttons that are never closed, a waist seam, two buttons at the top of the pleats behind and the slit that parts the tails."""
    k = f.who.H / 1.803
    waist = -.376 * k
    for s, m in (("l", 1), ("r", -1)):
        for i, (x, y) in enumerate(((.118, waist + .075), (.104, waist + .018), (.090, waist - .039))):
            D.button(f, "front_" + s, (m * x, y), d=.0190, t=.0036, lift=.0014)
        z = np.linspace(0, 1, 60)
        f.stitch("front_" + s, np.stack([m * (.112 + .010 * np.sin(np.pi * z)), -.235 * k + (waist - .060 + .235 * k) * z], 1), "groove")
    y0 = float(f.grids["back"].Q[0, :, 1].min()) + .001
    z = np.linspace(0, 1, 90)
    f.lip("slit", "back", np.stack([0 * z, y0 + (waist - .030 - y0) * z], 1), .016, .0032, side=1)
    for x in (-.052, .052):
        D.button(f, "back", (x, waist - .012), d=.0190, t=.0036, lift=.0014)
        f.stitch("back", np.stack([np.linspace(x * 1.55, x, 60), np.linspace(y0 + .02, waist - .028, 60)], 1), "groove")
        f.stitch("back", np.stack([x * (1 + .95 * z ** 1.7), waist - .012 + z * (.225 * k)], 1), "groove")


before(jacket("coat_tails", "Tailcoat", cloth="suiting", rank=False, fasten=1, ext=.018, fit="slim", ease=.125, length=.452, back_longer=.520, tail=.012, tail_back=1 + .520 / .012, roll=.345, lapel=.098, gorge=.058, buttons=1, button_gap=.10, waisted=.125, shape=[(.376, .930), (.500, 1.000), (.700, 1.110), (.985, 1.180)], hem=.965,
       front_curve=(.050, .100), thick=.0014, grid=.0155, flaps=False, welt=True, sleeve_buttons=3, extra_finish=_tails,
       main=dict(fabric="twill", color="#15161a"), more=dict(facing=dict(fabric="satin", color="#0e0f12", dye=2), buttons=dict(fabric="satin", color="#0e0f12"), thread=dict(fabric="poplin", color="#0c0d10")),
       info=dict(tags=["tailcoat", "tails", "tail coat", "white tie", "dress coat", "swallowtail coat", "butler", "conductor", "magician", "ringmaster", "formal", "evening wear", "opera", "orchestra", "groom", "victorian gentleman", "black tie", "morning coat", "aristocrat"])),
       _silk_lapels)
