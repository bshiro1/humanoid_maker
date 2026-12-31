"""Shirts, blouses, denim jackets and shirt dresses (families.shirt)."""
import numpy as np

from .. import details as D
from ..families import chest_pocket, flip_x, shirt
from ..outerwear import flap_pocket, fronts


def _metal(f, name, at):
    D.tack(f, name, at, d=.0165, lift=.0008)


def _denim(f):
    q = f.G.notes["p"]
    L = q["length"]
    for h in (.040, .0465):  # the waistband
        f.along("hem", h, "heavy")
    f.along("hem", .0432, "fell")

    def one(m, s):
        n = "front_" + s
        # V shaped seams from the pocket flaps down to the band
        for x0, x1 in ((.066, .048), (.150, .092)):
            y = np.linspace(-.215, -L + .048, 60)
            x = np.linspace(x0, x1, 60)
            f.stitch(n, m(np.stack([x, y], 1)), "fell")
            for d in (.0022, .0085):
                f.stitch(n, m(np.stack([x + d, y], 1)), "heavy")
        flap_pocket(f, "pocket_" + s, n, (.108, -.158), w=.108, h=.120, flap=.050, t=.0024, puff=.0012, kind="heavy", m=m, corner=.014, button=lambda f, g, p: _metal(f, g, p))
        y = -.150
        Q = f.G.panels[n].Q
        x = np.linspace(.022, min(.215, np.abs(Q[..., 0]).max()), 60)
        k = np.abs(Q[np.abs(Q[..., 1] - y) < .02][:, 0]).max()
        x = x[x < k - .003]
        f.stitch(n, m(np.stack([x, np.full(len(x), y)], 1)), "fell"), f.stitch(n, m(np.stack([x, np.full(len(x), y + .0022)], 1)), "heavy")

    fronts(f, one)
    B = f.G.panels["back"].Q
    for x0, x1 in ((.115, .060), (-.115, -.060)):
        y = np.linspace(-.150, -L + .048, 60)
        x = np.linspace(x0, x1, 60)
        f.stitch("back", np.stack([x, y], 1), "fell")
        for d in (.0022, .0085):
            f.stitch("back", np.stack([x + np.sign(x0) * d, y], 1), "heavy")


shirt("denim_jacket", "Denim jacket", slot="outer", cloth="denim", fit="regular", ease=.17, length="waist", hem=.985, tail=0, back_longer=0, ext=.019, buttons=6, first=.070, last=.022, yoke=.140, pocket=False, thick=.0014, snap=_metal, stitch="heavy", cuff=.050, cuff_ratio=.86, cuff_ease=.06, gap=.0055, least=.009, collar=dict(leaf=.058, stand=.026, point=.078, spread=-.050), extra_finish=_denim,
      main=dict(fabric="denim", color="#46617f"), more=dict(metal=dict(fabric="copper", color="#a1744c")), info=dict(thread="#c08a45", gap=.0035, tags=["denim jacket", "jean jacket", "trucker jacket", "casual", "western", "streetwear", "jeans"]))
shirt("flannel_shirt", "Flannel shirt, open", slot="mid", cloth="flannel", fit="relaxed", part=(.018, .055), thick=.0010, cuff_ratio=.80, gap=.004, least=.007, collar=dict(leaf=.046, point=.075, closed=0, spread=-.045), extra_finish=lambda f: chest_pocket(f, x=-.098, panel="front_r", name="chest_pocket_r"),
      main=dict(fabric="madras", color="#9a4a40"), info=dict(tags=["flannel", "lumberjack", "checked shirt", "plaid", "open shirt", "grunge", "casual", "layer"]))
shirt("blouse_silk", "Silk blouse", who="female", cloth="silk", fit="relaxed", tail=.035, pocket=False, yoke=0, thick=.0005, cuff_ratio=.72, collar=dict(leaf=.042, stand=.026, point=.066, spread=-.045), main=dict(fabric="satin", color="#d8c3b4"), info=dict(tags=["blouse", "silk", "office", "elegant", "business", "satin", "women"]))
shirt("dress_shirt_long", "Shirt dress", who="female", slot="one_piece", cloth="poplin", fit="relaxed", length="knee", tail=.085, buttons=10, last=.24, hem=1.22, shape=[(.40, .92)], pocket=True, sim=dict(under=None), main=dict(fabric="linen", color="#7d8f86"), info=dict(tags=["shirt dress", "dress", "casual", "office", "summer", "buttoned", "linen"]))
