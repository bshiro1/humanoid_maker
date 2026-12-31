"""Tabard (surcoat): a front and a back that hang from the shoulders, open at both sides, held by a belt. Made to be worn over mail and plate; its front and back carry a coat of arms."""
from __future__ import annotations

import numpy as np

from .. import blocks
from ..details import box, put
from ..families import Recipe, measured, regions
from ..garment import Seg
from ..robes import girdle, hanging


def tabard(id, label, who="male", cloth="linen", main=None, grid=.0190, thick=.0011, belt=.044, gather=.76, ease=.12, waist=.0, hem=.016, more=None, info=None, sim=None, hem_width=1.2, **p):
    """gather: cloth of front and back at the waist compared with its cut width; ease: room of the belt; waist: metres the belt sits above (+) the natural waist."""

    def build(G):
        w = G.who
        q = measured(w, p | {"cloth": cloth, "sleeve": "none", "open_sides": True, "hem": hem_width})
        t = blocks.trunk(G, q, grid)
        G.notes["p"] = q
        y = w.waist_y + waist - t["H0"] - G.notes["raised"]  # height of the belt on the table
        row = sum(np.ptp(G.panels[k].Q[int(np.abs(G.panels[k].Q[:, t["C"], 1] - y).argmin()), :, 0]) for k in ("front", "back"))
        side = max(.030, .5 * (w.girth(w.waist_y + waist) + ease - gather * row))  # what lies between them below the belt
        for k in ("front", "back"):
            Q = G.panels[k].Q
            G.panels[k].su = 1 - (1 - gather) * np.exp(-((Q[..., 1] - y) / .045) ** 2)
        for s, a, b in (("l", ("front", -1, "right"), ("back", 0, "left")), ("r", ("back", -1, "right"), ("front", 0, "left"))):
            v = G.panels["front"].Q[:, 0, 1]
            r0, r1 = int(np.abs(v - y + .42 * belt).argmin()), int(np.abs(v - y - .42 * belt).argmin())
            r1 = max(r1, r0 + 1)
            A, B = (G.X[G.panels[n].ids[r0:r1 + 1, c]] for n, c, _ in (a, b))
            n = blocks.cells(side, grid, 3)
            k = np.linspace(0, 1, n + 1)
            X = A[:, None] * (1 - k)[None, :, None] + B[:, None] * k[None, :, None]
            X[:, 1:-1] = blocks.push_out(w, X[:, 1:-1], .010, 2)
            G.panel("tab_" + s, X, np.stack(np.meshgrid(k * side, v[r0:r1 + 1]), -1), "canvas" if "canvas" in blocks_cloth() else cloth, region="belt", gap=q.get("gap", .006), mu=.35, crumple=.2, thick=2 * thick)
            G.sew(Seg("tab_" + s, "left", 0, r1 - r0), Seg(a[0], a[2], r0, r1), "hidden")
            G.sew(Seg("tab_" + s, "right", 0, r1 - r0), Seg(b[0], b[2], r0, r1), "hidden")

    def finish(f):
        w = f.who
        f.hem("neck", .010)
        f.along("neck", .0085, "top")
        for l in ("rim_front", "rim_back"):
            f.hem(l, hem)
            f.along(l, hem - .002, "blind")
        f.seams({"hidden": None, "plain": [(.0045, "top", "a")]})
        y = float(np.mean([f.base[f.G.panels["tab_" + s].ids][..., 1].mean() for s in "lr"]))
        X, N = girdle(f, "belt", y, belt, t=.0036, region="belt", gap=.0016, stitch=(.0035, belt - .0035), front=np.pi, panels=("front", "back", "tab_l", "tab_r"))
        # a keeper of leather over the seam behind
        m = X.shape[0] // 2
        k = np.linspace(-1, 1, 11)
        f.strap("keeper", X[m, 0] + np.outer(k * (.5 * belt + .003), [0, 1.0, 0]) + np.outer(.0026 + .0022 * np.sqrt(np.maximum(1 - k ** 6, 0)), N[0]), np.array([N[0] + np.array([0, 1.0, 0]) * 1.2 * np.sign(a) * abs(a) ** 7 for a in k]), .017, .0026, region="belt")
        # frame buckle and the long end that is drawn through it and hangs down
        k = X.shape[1] // 2 - 3
        n, c = N[k], X[X.shape[0] // 2, k]
        fr = (c + n * .0050, np.array([n[2], 0, -n[0]]), np.array([0, 1.0, 0]), n)
        h = belt + .012
        for a, b, x, z in ((-.021, 0, .0048, h), (.021, 0, .0048, h), (0, .5 * h, .0468, .0048), (0, -.5 * h, .0468, .0048), (.006, 0, .030, .0032)):
            V, F, uv, uF = box(x / 2, z / 2, .0024)
            f.solid("buckle", *put((V + [a, b, 0], F, uv, uF), fr), "metal", "button")
        e = X.shape[1] // 2 + 3
        hanging(f, "belt_end", X[0, e] + N[e] * .0042 + np.array([0, belt * .75, 0]), .10, .30, belt * .80, .0034, region="belt", lift=.0022)

    r = regions({"fabric": "linen", "color": "#e9e4d6"} | (main or {}), **(dict(belt=dict(fabric="leather_worn", color="#4a2f1c", dye=3), metal=dict(fabric="brass", color="#a98a4a"), thread=dict(fabric="poplin", color="#d8d2c2")) | (more or {})))
    return Recipe(id, label, "outer", who, build, finish, dict(id=id, label=label, slot="outer", layer=61, regions=r, gap=.0085, arms=.265, parting=1.175, gives_way={"belt": ["belt", "metal"]}) | (info or {}), dict(under="trousers") | (sim or {}), thick, p | dict(cloth=cloth, grid=grid, belt=belt, gather=gather, ease=ease))


def blocks_cloth():
    from ..cloth import CLOTH

    return CLOTH


tabard("tabard", "Tabard (surcoat) with belt", cloth="linen", fit="relaxed", chest=.93, hem_width=1.42, length=1.09, strap=.112, neck_open=.026, neck_front=.105, neck_back=.030, armhole_low=.03, scoop=.12, gap=.008, least=.014,
       info=dict(tags=["tabard", "surcoat", "knight", "crusader", "templar", "herald", "heraldry", "coat of arms", "medieval", "castle guard", "squire", "man at arms", "jousting", "tournament", "paladin", "livery"]))
