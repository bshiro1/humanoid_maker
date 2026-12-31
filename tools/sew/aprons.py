"""Half apron with a frill, tied in a big bow behind."""
from __future__ import annotations

import numpy as np

from hm import geom

from . import blocks
from .families import FOLD, Recipe, regions
from .garment import Seg
from .robes import girdle, hanging
from .shapes import ring_at, skirt_rings, waist_ring


def bow(f, p, n, width, loop, tails, t, region="main", spread=.45, tilt=.10):
    """A ribbon tied in a bow at the place p, n away from the body: two loops, a knot, two hanging ends."""
    side = geom.normalize(np.cross([0, 1.0, 0], n))
    up = np.array([0, 1.0, 0])
    for s, L in ((1, tails[0]), (-1, tails[1])):
        hanging(f, f"tail{s}", p + n * .004 + side * s * width * .30 - up * width * .1, s * spread * side[0], L, width * .82, t, region, lift=.004)
    for s in (1, -1):
        k = np.linspace(0, 1, 27)
        out = np.sin(np.pi * k) ** .75
        c = p + np.outer(s * loop * out, side) + np.outer(.005 + .030 * blocks.ease_curve(np.clip(k * 1.15 - .1, 0, 1)) + .012 * np.sin(np.pi * k), n) + np.outer(-tilt * loop * out + .010 * k, up)
        w = width * (.40 + .74 * out)
        v = np.linspace(-.5, .5, 9)
        crease = .0035 * np.cos(v * 2 * np.pi * 1.5)[:, None] * np.exp(-out / .35)[None]
        X = c[None] + up * (v[:, None] * w[None])[..., None] + n * crease[..., None] + side * (s * -.010 * (4 * v * v)[:, None] * out[None])[..., None]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        f.grid(f"loop{s}", X, np.stack(np.broadcast_arrays(l[None], (v[:, None] + .5) * width), -1), region=region)
        f.slab(f"loop{s}", t, free=("left", "top", "right", "bottom"))
    k = np.linspace(-1, 1, 13)
    f.strap("knot", p + np.outer(k * width * .42, up) + np.outer(.030 + .012 * np.sqrt(1 - k * k), n), np.array([n + up * 1.2 * q for q in k]), width * .52, t * 1.6, region=region)


def half_apron(id, label, who="female", cloth="poplin", main=None, grid=.0105, length=.355, half=.165, gather=1.50, frill=.058, frill_ratio=1.75, waistband=.034, thick=.0007, more=None, info=None, sim=None):
    """half: share of the way around the body that lies left and right of the middle; gather: cloth compared with the waistband; frill: height of the ruffle, frill_ratio: its length compared with the edge it is sewn to."""

    def build(G):
        w = G.who
        q = dict(cloth=cloth, top=w.waist_y + .004, flare=.55, gap=.0090, ease=.05, length=length)
        q["waist"] = max(w.girth(z) for z in np.linspace(q["top"] - .01, q["top"] + waistband, 6)) + .012 + 2 * np.pi * q["gap"]
        d, y, c, _ = skirt_rings(w, q)
        C, R = 2 * blocks.cells(gather * half * c[0], grid, 10), blocks.cells(length, grid, 12)
        u = np.linspace(-1, 1, C + 1)
        full = gather * half * c[0]
        L = length * (1 - .36 * np.abs(u) ** 2.7)  # rounded lower corners
        X, Q = np.zeros((R + 1, C + 1, 3)), np.zeros((R + 1, C + 1, 2))
        r_ = np.random.default_rng(3)
        ph = r_.uniform(0, 6, 3)
        high = np.sqrt(max(gather - 1, .02)) * (12 * half * c[0] / C) / np.pi  # waves of six cells that hold the spare cloth of the gathers
        for r in range(R + 1):
            D = L * r / R
            sh = half + (full / np.interp(D, d, c) - half) * blocks.ease_curve(np.clip(D / .14, 0, 1))  # below the gathers it hangs in its true width
            for j in range(C + 1):
                X[r, j] = ring_at(w, np.interp(D[j], d, y), np.interp(D[j], d, c), .006, np.array([.25 + sh[j] * u[j]]), .0030 + high + high * np.cos(np.pi * C * u[j] / 6.0 + ph[0]) * np.exp(-D[j] / .06))[0][0]
            Q[r] = np.stack([full * u, -D], 1)
        G.panel("apron", X[::-1], Q[::-1], cloth, gap=q["gap"], mu=.35, crumple=.9, thick=1.6 * thick, form=0)
        G.lines["edge"] = [Seg("apron", "left", R, 0), Seg("apron", "bottom", 0, C), Seg("apron", "right", 0, R)], False
        G.lines["top"] = [Seg("apron", "top", 0, C)], False
        # the frill: built with its waves, so that it does not have to find them
        ids = G.ids("edge")
        A = G.X[ids]
        inner = np.concatenate([G.X[G.inside(sg, 1)[0]][(1 if i else 0):] for i, sg in enumerate(G.lines["edge"][0])])
        o = geom.normalize(A - inner)
        for _ in range(8):
            o = geom.normalize(np.vstack([o[:1], .5 * o[1:-1] + .25 * (o[2:] + o[:-2]), o[-1:]]))
        T = geom.normalize(np.gradient(A, axis=0))
        N = geom.normalize(np.cross(T, o))
        N = N * np.sign(N[:, 2].sum())
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(A, axis=0), axis=1))]
        m = blocks.cells(frill, grid, 5)
        v = np.linspace(0, 1, m + 1)
        k = np.arange(len(A))
        wave = np.cos(np.pi * k / 2 + .5 * np.sin(k * .37))
        fade = np.clip(np.minimum(k, k[::-1]) / 5, 0, 1)
        E = np.concatenate([G.inside(sg, 0)[1][(1 if i else 0):] for i, sg in enumerate(G.lines["edge"][0])])
        turn = np.abs(np.diff(np.unwrap(np.arctan2(np.diff(E[:, 1]), np.diff(E[:, 0])))))
        fan = np.r_[0, np.cumsum(np.diff(l) * frill_ratio + .75 * frill * np.r_[0, turn])]  # around the corners the outer edge of a frill needs more cloth, else it curls up
        Y = A[None] + o[None] * (frill * v * .93)[:, None, None] + N[None] * (.0088 * wave * fade)[None, :, None] * (v[:, None, None] ** .7) + N[None] * (.004 * v)[:, None, None]
        G.panel("frill", Y[::-1], np.stack(np.broadcast_arrays(fan[None], -(v * frill)[:, None]), -1)[::-1], cloth, region="accent", gap=.0100, mu=.3, crumple=.6, thick=1.4 * thick)
        G.sew(Seg("frill", "top", 0, len(A) - 1), G.lines["edge"][0], "band")
        G.lines["frill"] = [Seg("frill", "bottom", 0, len(A) - 1)], False
        waist_ring(G, waistband, grid, q["waist"] + 2 * np.pi * .0040, q["top"], cloth="stiff", thick=2 * thick, gap=.009, low=.010)
        G.pins += ["waistband", "top"]
        G.notes["p"] = q | {"sleeve": 0}

    def finish(f):
        f.slab("waistband", 3.0 * thick, free=("bottom", "top"))
        q = f.grids["waistband"].Q
        for h in (.0022, waistband - .0022):
            f.stitch("waistband", np.stack([np.linspace(q[0, 0, 0], q[0, -1, 0], 220), np.full(220, h)], 1), "fine")
        f.hem("frill", .003, t=2.0 * thick)
        f.along("frill", .0040, "fine")
        f.seams({"band": [(.0022, "fine", "b"), (0.0, "ridge", "b")], "hidden": None, "plain": []})
        y = float(f.base[f.G.ids("waistband")][:, 1].mean()) - waistband * .5
        from .robes import waistline

        X, N = waistline(f, y, .0010, .02, 3, 3, panels=("waistband",), front=np.pi)
        bow(f, X[1, 0], N[0], .062, .115, (.36, .33), .0012)

    r = regions({"fabric": "poplin", "color": "#f5f3ee"} | (main or {}), **(dict(accent=dict(fabric="poplin", color="#f5f3ee"), thread=dict(fabric="poplin", color="#e2dfd8")) | (more or {})))
    return Recipe(id, label, "outer", who, build, finish, dict(id=id, label=label, slot="outer", regions=r, gap=.0030, layer=48, see_through=True) | (info or {}), dict(under=(.004, 1.05, "across"), coarse=[(.5, 3, .1, 0, .6), (.5, 6, 0, 0, .9), (.4, 14, 0, 0, 1)]) | (sim or {}), thick, dict(cloth=cloth, grid=grid, length=length, half=half, gather=gather, frill=frill, frill_ratio=frill_ratio))
