"""Overalls in one piece: a blouson top and trousers of the same cloth in one garment, joined under an elastic waistband."""
from __future__ import annotations

import numpy as np

from . import blocks, details as D
from .families import FOLD, SEAMS_TROUSERS, Recipe, back_pockets, closed_collar, cuffs, fly, legs, regions, scoop_pocket, shell
from .outerwear import ZIP, flap_pocket, lay_zip, middle
from .robes import girdle

SOFT_START = [(.45, 2.5, .10, 0, .7), (.45, 5, .05, 0, .9), (.35, 12, 0, 0, 1)]


def jumpsuit(id, label, who="male", cloth="twill", main=None, grid=.0188, waistband=.045, waist_ratio=.98, cuff=.045, collar=None, blouse=.030, thick=.0011, chest=True, more=None, extra_finish=None, info=None, sim=None, trousers=None, **p):
    """Coveralls, boiler suits, flight suits. waist_ratio: length of the waistband compared with the top, blouse: spare length of the top above it, collar: arguments of blocks.fold_collar or a height for a stand collar,
    trousers: sizes of the legs (see families.legs), everything else: sizes of the top (families.measured)."""
    p = {"fit": "regular", "sleeve": "long", "sleeve_slack": .02, "cuff_band": cuff, "cuff_ease": .035, "cuff_ratio": .72, "hem_band": waistband, "gap": .0085, "least": .013, "thick": 2 * thick, "neck_open": .010, "collar_ease": .045} | p

    def build(G):
        w = G.who
        q0 = legs(G, {"side_seam": "outseam", "inseam_seam": "inseam", "seat_seam": "seat", "mu": .35, "gap": .0044, "least": .0065, "thick": 2 * thick, "fit": "regular", "rise": w.waist_y - w.crotch + .015, "shoes": True, "cloth": cloth, "ankle": 0} | (trousers or {}), grid)
        G.notes["legs"] = dict(q0)
        G.pins.append("waist")
        top = float(w.ridge(np.linspace(w.neck_w + p["neck_open"], w.neck_w + .1, 9))[0, 1])
        low = w.waist_y - .035  # the band sits at the natural waist, where it cannot slide, and covers the upper edge of the trousers
        q = shell(G, {"length": top - low + blouse, "hem": max(w.girth(z) for z in np.linspace(low - .05, low + .05, 5)) + .045 + 2 * np.pi * .0125} | p | {"cloth": cloth}, grid)
        blocks.band(G, "hemband", "hem", waistband, grid * .85, up=False, ratio=waist_ratio, cloth="rib", region="main", stiff=3, gap=.0085, thick=2 * thick)
        G.pins.append("hemband")  # sewn to the trousers: left free it climbs with the chest and shows the belly
        if cuff:
            cuffs(G, q, cuff, grid * .85, "rib", "main", gap=.003, thick=2 * thick)
        if isinstance(collar, (int, float)):
            blocks.band(G, "collar", "neck", collar, grid * .75, ratio=.97, rank=1, stiff=5, cloth="stiff", region="main", thick=2 * thick)
        else:
            closed_collar(G, grid, {"region": "main", "stand": .028, "leaf": .048, "point": .068, "spread": -.028} | (collar or {}))

    def finish(f):
        q = f.G.notes["p"]
        if isinstance(collar, (int, float)):
            f.hem("collar", FOLD, t=2.2 * thick)
        else:
            f.slab("collar", 2.4 * thick), f.slab("collar_stand", 2.2 * thick, free=("left", "right"))
            f.around("collar", .0055, "top", ("left", "top", "right"))
        for l in ("hemband", "hem_l", "hem_r") + (("cuffband_l", "cuffband_r") if cuff else ("cuff_l", "cuff_r")):
            f.hem(l, FOLD, t=2.2 * thick)
        for l in ("hem_l", "hem_r"):
            f.along(l, .022, "top")
        b = f.grids["hemband"].Q
        for k in (.2, .5, .8):  # rows of elastic
            f.stitch("hemband", np.stack([np.linspace(b[0, 0, 0], b[0, -1, 0], 200), b[0, 0, 1] + (b[-1, 0, 1] - b[0, 0, 1]) * np.full(200, k)], 1), "top")
        lay_zip(f, middle(f, collar=isinstance(collar, (int, float))), gap=.0042, slider=.97)
        fly(f, length=.13, kind="top", double=False)
        scoop_pocket(f, width=.050, depth=.165, slant=True, rivets=False, coin=False, kind="top", rows=(.0030, .0090))
        back_pockets(f, w=.145, h=.155, point=0, corner=.012, taper=.004, drop=.150, kind="top", turn=2)
        # cloth belt over the seam between top and trousers
        low = float(f.base[f.G.ids("hemband")][:, 1].mean())
        X, N = girdle(f, "belt", low + .012, .046, t=.0022, region="main", tight=3, gap=.0006, stitch=(.003, .043), panels=("front", "back", "hemband", "front_l", "front_r", "back_l", "back_r"))
        p, n = X[X.shape[0] // 2, 0], N[0]
        k = np.linspace(-1, 1, 7)[:, None]
        f.strap("belt_end", p + np.array([1.0, 0, 0]) * (k * .030 + .018) + n * .0026, np.repeat(n[None], 7, 0), .044, .0022, region="main")
        for x in (.004, .036):
            D.button(f, "belt", (x, .023), d=.0140, t=.0030, lift=.0050)
        if chest:
            y = -.205 * f.who.H / 1.803
            for s, m in (("l", 1), ("r", -1)):
                flap_pocket(f, "chest_" + s, "front", (m * .100, y), w=.118, h=.135, flap=.046, t=.0022, puff=.0022, corner=.006)
                D.button(f, f"chest_{s}_flap", (m * .100, y - .022), d=.0125, t=.0026, lift=.0008)
        f.seams(SEAMS_TROUSERS | {"outseam": [(.0025, "top", "a")], "inseam": [(.0025, "top", "a")], "seat": [(.0025, "top", "a"), (.0085, "top", "a")], "armhole": [(.0030, "top", "b"), (0.0, "ridge", "b")]})
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "twill", "color": "#36506e"} | (main or {}), **(ZIP | dict(zip_tape=dict(fabric="canvas", color="#2f465f", dye=1), buttons=dict(fabric="steel", color="#8d9094"), thread=dict(fabric="poplin", color="#28384c")) | (more or {})))
    return Recipe(id, label, "one_piece", who, build, finish, dict(id=id, label=label, slot="one_piece", regions=r, gap=.0025) | (info or {}), dict(shoes=True, coarse=SOFT_START) | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, waistband=waistband, waist_ratio=waist_ratio, blouse=blouse, trousers=repr(trousers)))
