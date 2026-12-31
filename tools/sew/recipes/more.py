"""Ponchos, coats with toggles and two rows of buttons, the varsity jacket, quilted and historical clothes."""
from __future__ import annotations

import numpy as np

from hm import geom

from .. import blocks, details as D
from ..duo import ORGANZA, before, ironed, lay_over, two_piece
from ..families import FOLD, RECIPES, SEAMS_TROUSERS, Recipe, flip_x, jacket, regions, top
from ..finish import shape_grid, turned
from ..garment import Seg
from ..outerwear import flap_pocket, fronts, slit, zipped


# ---------------------------------------------------------------- poncho
def split_rows(f, name, bands):
    """Turns rows of a panel into parts of their own (woven stripes): bands = [(first row, last row, region)]; rows are counted at the fineness of the recipe."""
    g, k = f.grids[name], 2 ** f.G.level
    for i, (a, b, region) in enumerate(bands):
        a, b = a * k, min(b * k, g.ids.shape[0] - 1)
        f.grid(f"{name}/s{i}", None, g.Q[a:b + 1], island=f"{name}/s{i}", region=region, ids=g.ids[a:b + 1])  # a piece of its own in the picture: only then the light versions may simplify its edge
    # what is left of the panel: everything above the highest band
    top = max(b for _, b, _ in bands) * k
    g.ids, g.Q = g.ids[top:], g.Q[top:]


def poncho(id, label, who="male", cloth="coat_wool", main=None, front=.80, side=.64, edge=.30, back=None, stripes=(), grid=.0195, thick=.0018, neck_open=.020, neck_front=.105, neck_back=.030, fringe=0.0, more=None, info=None, sim=None, extra_finish=None):
    """One flat cloth with a hole for the head that hangs over shoulders and arms. front, back: metres from the neck point down to the lower tip, side: metres from the middle to the edge on the arm,
    edge: how far that edge reaches down (front = edge: a rectangle, a serape); stripes: (metres from the hem where it begins, where it ends, region)."""
    back = back or front

    def build(G):
        w = G.who
        nw = w.neck_w + neck_open
        ends = sorted({0.0, *[x for a, b, _ in stripes for x in (a, b)]})
        L = front - neck_front
        t = list(ends)  # rows: the stripes begin and end on lines of the grid
        fine = []
        for a, b in zip(t[:-1], t[1:]):
            n = max(1, int(round((b - a) / grid)))
            fine += list(np.linspace(a, b, n + 1)[:-1])
        rest = blocks.cells(L - t[-1], grid, 8)
        v = np.r_[fine, np.linspace(t[-1], L, rest + 1)] / L
        G.notes["rows"] = {round(e, 5): int(np.abs(v * L - e).argmin()) for e in ends}
        R = len(v) - 1
        xs = np.linspace(nw, .60, 60)
        rg = w.ridge(xs)
        for _ in range(3):
            rg[1:-1, 1] = np.maximum(rg[1:-1, 1], .5 * (rg[:-2, 1] + rg[2:, 1]))  # spans the hollow beside the shoulder
        rg[:, 1] += .008
        arc_ = blocks.arc(rg)
        H0 = rg[0, 1]
        ns = blocks.cells(side - nw, grid, 12)

        def place(q, s):
            """Table place -> place in space: outwards along shoulder and arm, then down over the front (s 1) or back (s -1)."""
            x, y = q[..., 0].ravel(), -q[..., 1].ravel()
            o = np.maximum(x - nw, 0)
            P = np.stack([np.where(x < nw, x, np.interp(o, arc_, rg[:, 0])), np.where(x < nw, H0, np.interp(o, arc_, rg[:, 1])), np.interp(o, arc_, rg[:, 2])], 1)
            over = np.maximum(o - arc_[-1], 0)
            P[:, 0] += .7 * over
            P[:, 1] -= .7 * over
            n = 90
            d = np.linspace(0, 1, n + 1)[None] * (y[:, None] + .02)
            Y = P[:, 1:2] - d
            Z = w.skin_z(np.repeat(P[:, 0], n + 1), np.minimum(Y, P[:, 1:2] - .004).ravel(), s > 0).reshape(Y.shape)
            Z = np.where(np.isnan(Z), -9 * s, Z) + s * .012
            Z = np.maximum.accumulate(np.maximum(Z * s, P[:, 2:3] * s), 1) * s
            l = np.concatenate([np.zeros((len(x), 1)), np.cumsum(np.hypot(np.diff(Y, axis=1), np.diff(Z, axis=1)), 1)], 1)
            out = np.empty((len(x), 3))
            for i in range(len(x)):
                out[i] = P[i, 0], np.interp(y[i], l[i], Y[i]), np.interp(y[i], l[i], Z[i])
            return out.reshape(q.shape[:-1] + (3,))

        panels = {}
        for s, depth, tip in ((1, neck_front, front), (-1, neck_back, back)):
            c = blocks.neck_curve(nw, depth, "round" if s > 0 else 2.6)
            nn = blocks.cells(blocks.length(blocks.neck_curve(nw, neck_front, "round")), grid, 5)
            T = np.vstack([blocks.resample(c[::-1], nn), np.stack([np.linspace(nw, side, ns + 1), np.zeros(ns + 1)], 1)[1:]])
            C = nn + ns
            e = edge * tip / front
            B = np.stack([np.linspace(0, side, C + 1), np.linspace(-tip, -e, C + 1)], 1)
            La = np.stack([np.zeros(R + 1), -tip + (tip - depth) * v], 1)
            Ra = np.stack([np.full(R + 1, side), -e + e * v], 1)
            base = B[None] * (1 - v[:, None, None]) + T[None] * v[:, None, None]  # rows run parallel to the hem
            u = np.linspace(0, 1, C + 1)[None, :, None]
            Q = base + (1 - u) ** 2 * (La[:, None] - base[:, :1]) + u ** 2 * (Ra[:, None] - base[:, -1:])
            keep = Q[: max(G.notes["rows"].values()) + 1].copy()
            Q = blocks.relax_grid(Q, 24)
            Q[:len(keep)] = keep
            X = place(Q, s)
            X[:-1] = blocks.push_out(w, X[:-1], .007, 2)
            if s > 0:
                X[-1, nn:] = np.stack([np.interp(T[nn:, 0] - nw, arc_, rg[:, k]) for k in range(3)], 1) + np.maximum(T[nn:, 0] - nw - arc_[-1], 0)[:, None] * [.7, -.7, 0]
                shoulder = X[-1, nn:].copy()
            else:
                X[-1, nn:] = shoulder
            panels[s] = Q, X, nn, C
        kw = dict(region="main", gap=.0045, mu=.4, crumple=.8, thick=2 * thick)
        m = np.array([-1.0, 1, 1])
        Q, X, nn, C = panels[1]
        G.panel("front", np.concatenate([X[:, :0:-1] * m, X], 1), np.concatenate([Q[:, :0:-1] * [-1, 1], Q], 1), cloth, **kw)
        Q, X, _, _ = panels[-1]
        G.panel("back", np.concatenate([X[:, :0:-1], X * m], 1), np.concatenate([Q[:, :0:-1] * [-1, 1], Q], 1), cloth, **kw)
        G.sew(Seg("front", "top", C + nn, 2 * C), Seg("back", "top", C - nn, 0), "hidden")
        G.sew(Seg("front", "top", 0, C - nn), Seg("back", "top", 2 * C, C + nn), "hidden")
        G.lines["neck"] = [Seg("front", "top", C - nn, C + nn), Seg("back", "top", C - nn, C + nn)], True
        G.lines["rim"] = [Seg("front", "bottom", 0, 2 * C), Seg("front", "right", 0, R), Seg("back", "left", R, 0), Seg("back", "bottom", 0, 2 * C), Seg("back", "right", 0, R), Seg("front", "left", R, 0)], True

    def finish(f):
        f.hem("neck", .012, t=2.2 * thick), f.along("neck", .010, "top")
        f.hem("rim", FOLD, t=2.0 * thick), f.along("rim", .008, "blind")
        if stripes:
            r = f.G.notes["rows"]
            ends = sorted(r)
            for p in ("front", "back"):
                bands = []
                for a, b in zip(ends[:-1], ends[1:]):
                    reg = next((c for x, y, c in stripes if abs(x - a) < 1e-6 or (x < a and y >= b - 1e-6)), "main")
                    bands.append((r[a], r[b], reg))
                split_rows(f, p, bands)
        if fringe:
            n = 0
            for p in ("front", "back"):
                g = f.grids[p + "/s0"] if stripes else f.grids[p]
                Q = f.G.panels[p].Q
                s = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[0], axis=0), axis=1))]
                k = np.arange(.010, s[-1] - .006, .0165)
                q = np.stack([np.interp(k, s, Q[0, :, c]) for c in (0, 1)], 1)
                A, M = f.spot(g.name, q + [0, .004])
                rnd = np.random.default_rng(5)
                for a, m in zip(A, M):
                    z = np.linspace(0, 1, 5)
                    way = np.array([rnd.uniform(-.12, .12), -1, rnd.uniform(-.06, .10)])
                    P = a + np.outer(z * fringe * rnd.uniform(.85, 1.05), way) + np.outer(np.sin(z * 3) * .003, m)
                    f.solid(f"fringe{n % 6}", *D.tube(P, .0029 * np.array([1.0, 1.25, 1.0, .95, .7]), 5), "fringe", "cord")
                    n += 1
        f.seams(SEAMS_TROUSERS)
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "coat_wool", "color": "#8a6a48"} | (main or {}), **(more or {}))
    return Recipe(id, label, "outer", who, build, finish, dict(id=id, label=label, slot="outer", regions=r, gap=.0090, least=.012) | (info or {}), dict(under=(.012, 1.12)) | (sim or {}), thick, dict(front=front, side=side, edge=edge, stripes=stripes, grid=grid, neck_open=neck_open))


_PONCHO = ["poncho", "wool poncho", "gaucho", "western", "cowboy", "gunslinger", "wanderer", "desert", "andean", "peruvian", "mexican", "blanket", "traveller", "drifter", "cloak", "shepherd"]
poncho("poncho", "Wool poncho", main=dict(fabric="coat_wool", color="#7d5a3a"), stripes=((.045, .075, "stripe"), (.075, .090, "accent"), (.105, .120, "stripe"), (.150, .195, "accent"), (.195, .210, "stripe")),
       more=dict(stripe=dict(fabric="coat_wool", color="#d9c9a5", dye=2), accent=dict(fabric="coat_wool", color="#3a2618", dye=3)), info=dict(tags=_PONCHO + ["wild west", "pointed"]))
poncho("serape", "Serape, striped blanket poncho", front=.74, edge=.74, side=.56, fringe=.050, main=dict(fabric="chunky_knit", color="#b3352d"),
       stripes=((.030, .060, "stripe"), (.060, .080, "accent"), (.100, .110, "stripe"), (.130, .180, "accent"), (.180, .200, "stripe"), (.240, .250, "accent"), (.270, .310, "stripe"), (.310, .340, "accent")),
       more=dict(stripe=dict(fabric="chunky_knit", color="#e8c04a", dye=2), accent=dict(fabric="chunky_knit", color="#1f4f63", dye=3), fringe=dict(fabric="chunky_knit", color="#e9dfc8")), info=dict(tags=["serape", "sarape", "zarape", "mexican", "blanket", "striped poncho", "poncho", "fringed", "mariachi", "festival", "western", "saltillo"]))


# ---------------------------------------------------------------- pea coat
def no_buttons(f):
    """Takes away the buttons and holes the family has put on, for coats that have their own."""
    f.solids = [s for s in f.solids if s[2] not in ("buttons", "thread")]
    f.lines = [l for l in f.lines if l[2] != "hole"]


def _pea(f):
    no_buttons(f)
    k = f.who.H / 1.803
    at = f.G.notes["buttons"]
    big = dict(d=.0285, t=.0052, lift=.0016)
    for i, y in enumerate(at):
        for x in (-.044, .078):
            D.button(f, "front_l", (x, y), **big)
        f.stitch("front_l", np.array([[-.054, y], [-.030, y]]), "hole")
    fronts(f, lambda m, s: slit(f, "welt", m, s, (.172, -.520 * k), w=.165, h=.030, turn=82, t=.0036, panel="front_" + s))
    for l in ("edge_l", "edge_r"):
        f.along(l, .0075, "top")
    for n in ("lapel_l", "lapel_r"):
        f.around(n, .0075, "top", ("bottom", "right", "left"))
    f.around("collar", .0075, "top", ("left", "top", "right"))
    f.along("hem", .030, "blind")


def pressed_front(f, x=(-.05, .115), fade=.06, y=-.300, rounds=90, dist=.0046):
    """Calms the wide overlap of a double-breasted coat: stiff cloth does not show the wavy edge of the layer below. Runs before anything is laid on the coat."""
    G = f.G
    for n in ("front_r", "front_l"):
        g = f.grids[n]
        q = g.Q if n == "front_l" else g.Q * [-1, 1]
        X = f.base[g.ids]
        e = lambda t: np.clip(t, 0, 1) ** 2 * (3 - 2 * np.clip(t, 0, 1))
        w = e((x[1] + fade - q[..., 0]) / fade) * e((y - q[..., 1]) / .05)
        w = w[..., None]
        for _ in range(rounds):
            L = X.copy()
            L[1:-1] = .5 * X[1:-1] + .25 * (X[:-2] + X[2:])
            M = L.copy()
            M[:, 1:-1] = .5 * L[:, 1:-1] + .25 * (L[:, :-2] + L[:, 2:])
            X = X * (1 - w) + M * w
        if n == "front_l":  # stays above the right front
            R = geom.Surface(f.base, G.faces(["front_r"])[0])
            o = f.N[g.ids]
            tri, bary, _, pts = R.closest(X.reshape(-1, 3), max_dist=.04)
            m = geom.normalize(o.reshape(-1, 3))
            need = np.where(tri >= 0, np.clip(dist - np.einsum("nd,nd->n", X.reshape(-1, 3) - pts, m), 0, .02), 0).reshape(w.shape[:2]) * w[..., 0]
            need = np.where(q[..., 0] < .062, need, 0)
            for _ in range(8):
                s = need.copy()
                s[1:-1, 1:-1] = .25 * (need[:-2, 1:-1] + need[2:, 1:-1] + need[1:-1, :-2] + need[1:-1, 2:])
                need = np.maximum(need, s)
            X = X + o * need[..., None]
        f.base[g.ids] = X
    f._look()


for _id in ("poncho", "serape"):  # the hem crumples in the deep folds under the arms
    before(RECIPES[_id], ironed())
before(jacket("coat_pea", "Pea coat", cloth="coat_wool", rank=False, fit="regular", ease=.170, length=.780, ext=.056, placket_stiff=45, roll=.285, lapel=.128, gorge=.074, buttons=3, fasten=3, button_gap=.125, waisted=.045, hem=1.20, thick=.0024, grid=.0165, across=.0125, flaps=False, welt=False, front_curve=None, sleeve_buttons=0,
       collar=dict(leaf=.066, stand=.034, point=.060), extra_finish=_pea, main=dict(fabric="coat_wool", color="#1c2536"), more=dict(buttons=dict(fabric="plastic", color="#14161c"), thread=dict(fabric="poplin", color="#121826")),
       info=dict(tags=["pea coat", "peacoat", "reefer jacket", "sailor", "navy", "naval", "double-breasted", "wool coat", "winter", "short coat", "caban", "fisherman", "maritime"])), pressed_front)


# ---------------------------------------------------------------- duffle coat
def _duffle(f):
    q = f.G.notes["p"]
    L, y0 = q["length"], -q["neck_front"]
    # the left front laps over the right one
    y = np.linspace(-L + .001, y0 - .001, 120)
    f.lip("edge", "front", np.stack([np.full(120, -.032), y], 1), .014, .0040, side=-1)
    f.stitch("front", np.stack([np.full(120, -.025), y], 1), "top")
    for i, yy in enumerate(np.linspace(y0 - .055, y0 - .420, 4)):
        for s in (1, -1):  # leather patches
            n = f"patch{i}{s > 0}"
            f.patch(n, "front", shape_grid(.052, .034, corner=.007) + [s * .092, yy + .017], t=.0030, puff=.0004, region="leather")
            f.around(n, .0030, "top", ("bottom", "right", "top", "left"))
        for s in (1, -1):  # cords from the patch to the middle
            for d in (-.0062, .0062):
                z = np.linspace(s * .082, s * -.002, 12)
                A, M = f.spot("front", np.stack([z, np.full(12, yy) + d * np.linspace(1, .55, 12)], 1))
                lift = .0062 + .0052 * np.sin(np.linspace(.25, np.pi * .75, 12))
                f.solid("cord", *D.tube(A + M * lift[:, None], .0026, 6), "cord", "cord")
        z = np.linspace(-.027, .027, 11)  # the toggle
        A, M = f.spot("front", np.stack([z, np.full(11, yy)], 1))
        m = M.mean(0) / np.linalg.norm(M.mean(0))
        P = np.linspace(A[0], A[-1], 11) + m * .0150
        f.solid("toggle", *D.tube(P, .0074 * np.sqrt(np.clip(1.04 - np.linspace(-1, 1, 11) ** 2 * .72, .05, 1)), 12), "toggle", "button")
    for s, m in (("l", lambda q: np.asarray(q, float)), ("r", flip_x)):
        flap_pocket(f, "pocket_" + s, "front", (.150, -L + .330), w=.185, h=.210, flap=.062, t=.0040, puff=.0040, m=m, corner=.012)
    for n, d in (("front", -.175), ("back", -.185)):  # cape over the shoulders
        Q = f.G.panels[n].Q
        k = np.array([np.interp(d, Q[:, i, 1], Q[:, i, 0]) for i in (0, -1)])
        z = np.stack([np.linspace(*k, 90), np.full(90, d)], 1)
        f.stitch(n, z, "ridge"), f.stitch(n, z + [0, .006], "top")


zipped("coat_duffle", "Duffle coat", who="male", cloth="coat_wool", fit="relaxed", ease=.225, length=.955, hood=dict(height=.350, corner=.10, ridge=.050), zip=False, details=_duffle, rib="coat_wool", cuff=0, hem_band=0, hem=1.36, thick=.0024, gap=.007, least=.012, grid=.0185, trim_cloth="coat_wool", cuff_width=.36, bicep=.44, sleeve_slack=.010,
       main=dict(fabric="coat_wool", color="#b08a55"), more=dict(cord=dict(fabric="canvas", color="#3a2d20"), leather=dict(fabric="leather", color="#3a271a", dye=2), toggle=dict(fabric="wood", color="#6b4a2c"), thread=dict(fabric="poplin", color="#7d6038")),
       info=dict(tags=["duffle coat", "duffel coat", "toggle coat", "toggles", "hooded coat", "wool coat", "winter", "british", "camel coat", "montgomery", "student", "school", "bear"]))


# ---------------------------------------------------------------- varsity jacket
def rib_stripes(f, bands, places, region="stripe"):
    """Knitted stripes on ribbed bands: places = shares of the height of the band."""
    for b in bands:
        if b not in f.grids:
            continue
        g = f.grids[b]
        R = g.ids.shape[0] - 1
        cut = sorted({0, R} | {int(round(x * R)) for p in places for x in p})
        base = g.ids, g.Q
        first = True
        for a, c in zip(cut[:-1], cut[1:]):
            mid = .5 * (a + c) / R
            reg = region if any(p[0] <= mid <= p[1] for p in places) else g.region
            if first:
                keep = (a, c, reg)
                first = False
            else:
                f.grid(f"{b}/r{a}", None, base[1][a:c + 1], island=f"{b}/r{a}", region=reg, ids=base[0][a:c + 1])
        a, c, reg = keep
        g.ids, g.Q, g.region = base[0][a:c + 1], base[1][a:c + 1], reg


def _sleeves(region, cloth=None):
    def build(G, q):
        for s in "lr":
            G.panels["sleeve_" + s].region = region

    return build


def _varsity(f):
    q = f.G.notes["p"]
    L, y0 = q["length"], -q["neck_front"]
    y = np.linspace(-L + .001, y0 - .001, 100)
    f.lip("edge", "front", np.stack([np.full(100, -.017), y], 1), .012, .0030, side=-1)
    f.stitch("front", np.stack([np.full(100, .017), y], 1), "top"), f.stitch("front", np.stack([np.full(100, -.011), y], 1), "top")
    for yy in np.linspace(y0 - .030, -L + .035, 6):  # press studs
        D.button(f, "front", (0, yy), d=.0165, t=.0036, lift=.0014, holes=0)
    fronts(f, lambda m, s: slit(f, "welt", m, s, (.140, -L + .120), w=.150, h=.026, turn=68, t=.0030))
    rib_stripes(f, ("hemband", "cuffband_l", "cuffband_r"), ((.24, .42), (.58, .76)))
    rib_stripes(f, ("collar",), ((.30, .62),))


zipped("jacket_varsity", "Varsity jacket", who="male", cloth="coat_wool", zip=False, fit="regular", ease=.185, length="hip", collar=.040, band_ratio=.92, details=_varsity, extra_build=_sleeves("accent"), rib="rib_knit", cuff=.065, hem_band=.068, hem_ratio=.86, thick=.0020, gap=.006, least=.010,
       main=dict(fabric="coat_wool", color="#1f3a5f"), more=dict(accent=dict(fabric="leather", color="#e9e3d3", dye=2), stripe=dict(fabric="rib_knit", color="#e9e3d3", dye=2), buttons=dict(fabric="plastic", color="#e9e3d3"), thread=dict(fabric="poplin", color="#17304f")),
       info=dict(tags=["varsity jacket", "letterman jacket", "letterman", "college jacket", "baseball jacket", "football player", "jock", "high school", "quarterback", "american", "leather sleeves", "streetwear", "team jacket"]))


# ---------------------------------------------------------------- gambeson
def tubes(pitch=.034, height=.0075, border=.020, skip=("collar",), cross=.0):
    """Relief of a quilted coat: upright rolls of wool between vertical seams."""
    from scipy.spatial import cKDTree

    def relief(name, Q):
        if name in skip:
            return None
        Q = np.asarray(Q, float)
        x, y = Q[..., 0], Q[..., 1]
        d = cKDTree(np.concatenate([Q[0], Q[-1]])).query(Q.reshape(-1, 2))[0].reshape(x.shape)
        k = np.abs(np.sin(np.pi * (x / pitch + .5)))
        w = 1 + .10 * np.sin(31 * y + 9 * np.round(x / pitch)) + .07 * np.sin(67 * y + 5 * np.round(x / pitch))
        return np.sqrt(np.clip(1 - (1 - np.clip(d / border, 0, 1)) ** 2, 0, 1)) * height * (.10 + .90 * k ** .55 * w)

    return relief


def _gambeson(f):
    q = f.G.notes["p"]
    L, y0 = q["length"], -q["neck_front"]
    y = np.linspace(-L + .001, y0 - .001, 120)
    f.lip("edge", "front", np.stack([np.full(120, -.017), y], 1), .013, .0042, side=-1)
    k = f.who.H / 1.803
    for n in ("front", "back", "sleeve_l", "sleeve_r"):  # the seams between the rolls
        Q = f.G.panels[n].Q
        lo, hi = Q[..., 0].min(), Q[..., 0].max()
        for i in range(int(np.floor(lo / .034)) - 1, int(np.ceil(hi / .034)) + 2):
            x = (i + .5) * .034
            ys = []
            for r in range(Q.shape[0]):
                a = Q[r]
                o = np.argsort(a[:, 0])
                if a[o[0], 0] < x < a[o[-1], 0]:
                    ys.append(np.interp(x, a[o, 0], a[o, 1]))
            if len(ys) > 6:
                f.stitch(n, np.stack([np.full(90, x), np.linspace(min(ys) + .004, max(ys) - .004, 90)], 1), "top")
    for i, yy in enumerate(np.linspace(y0 - .045, -.560 * k, 6)):  # straps with buckles
        A, N = f.spot("front", np.stack([np.linspace(-.075, .075, 15), np.full(15, yy)], 1))
        n = N.mean(0) / np.linalg.norm(N.mean(0))
        from scipy.ndimage import gaussian_filter1d

        P = gaussian_filter1d(A, 3, axis=0, mode="nearest") + n * .0100
        f.strap(f"strap{i}", P, np.repeat(n[None], 15, 0), .017, .0026, region="leather")
        c = P[4]
        fr = (c + n * .0034, np.array([1.0, 0, 0]), np.array([0, 1.0, 0]), n)
        for a, b, w, h in ((-.010, 0, .0030, .025), (.010, 0, .0030, .025), (0, .0115, .022, .0030), (0, -.0115, .022, .0030)):
            V, F, uv, uF = D.box(w / 2, h / 2, .0018)
            f.solid(f"buckle{w}", *D.put((V + [a, b, 0], F, uv, uF), fr), "metal", "button")


r_ = zipped("gambeson", "Gambeson", who="male", slot="outer", cloth="padded", zip=False, fit="regular", ease=.190, length=.930, collar=.058, band_ratio=.96, band_cloth="stiff", details=_gambeson, rib="linen", cuff=0, hem_band=0, hem=1.36, shape=[(.47, 1.06)], cuff_width=.30, bicep=.43, sleeve_slack=.0, thick=.0024, gap=.007, least=.012, grid=.0165,
            trim_cloth="padded", sim=dict(under=(.010, 1.10)), main=dict(fabric="linen", color="#b9a47e"), more=dict(leather=dict(fabric="leather_worn", color="#4a301d", dye=2), metal=dict(fabric="steel", color="#9b9b96"), thread=dict(fabric="poplin", color="#7d6b4b")),
            info=dict(tags=["gambeson", "aketon", "padded jack", "arming jacket", "quilted armour", "padded armour", "medieval", "soldier", "archer", "squire", "man at arms", "knight", "guard", "militia", "jerkin", "peasant soldier"]))
r_.relief = tubes()


# ---------------------------------------------------------------- ice hockey jersey
def rows_of(f, name, lo, hi, region):
    from ..duo import rows_as

    return rows_as(f, name, lo, hi, region)


def _hockey(f):
    q = f.G.notes["p"]
    y0 = -q["neck_front"]
    for i, d in enumerate((.018, .040, .062)):  # laces at the neck
        a = np.array([[-.013, y0 - d], [.013, y0 - d]])
        for z in a:
            D.eyelet(f, "front", z, d=.0085)
        A, N = f.spot("front", np.linspace([-.013, y0 - d], [.013, y0 - d - .011], 7))
        f.solid("lace", *D.tube(A + N * .0042, .0021, 6), "cord", "cord")
        A, N = f.spot("front", np.linspace([.013, y0 - d], [-.013, y0 - d - .011], 7))
        f.solid("lace", *D.tube(A + N * .0060, .0021, 6), "cord", "cord")
    for sg in (1, -1):
        A, N = f.spot("front", np.stack([sg * np.linspace(.002, .030, 9), y0 - .076 - .085 * np.linspace(0, 1, 9) ** 1.2], 1))
        f.solid("lace_end", *D.tube(A + N * .0045, .0021, 6), "cord", "cord")
    f.lip("slit", "front", np.stack([np.zeros(30), np.linspace(y0 - .080, y0 - .001, 30)], 1), .008, .0014, side=1)
    for p in ("front", "back"):
        split(f, p, ((.055, .110, "stripe"), (.125, .140, "accent")))
    for s in "lr":
        split(f, "sleeve_" + s, ((.120, .190, "stripe"), (.205, .222, "accent")))


def split(f, name, bands):
    """Rows of a panel in other colours: (from, to, region) in metres above its lower edge."""
    g = f.grids[name]
    Q, ids = g.Q, g.ids
    c = Q.shape[1] // 2
    h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, c], axis=0), axis=1))]
    at = lambda x: int(np.abs(h - x).argmin())
    rows = [(at(a), max(at(b), at(a) + 1), reg) for a, b, reg in bands]
    cut = sorted({0, len(h) - 1} | {x for r in rows for x in r[:2]})
    base = g.region
    for i, (a, b) in enumerate(zip(cut[:-1], cut[1:])):
        reg = next((r[2] for r in rows if r[0] <= a and b <= r[1]), base)
        if b == len(h) - 1:
            g.ids, g.Q, g.region = ids[a:], Q[a:], reg
            g.meta.pop("lift", None)
        else:
            f.grid(f"{name}/s{i}", None, Q[a:b + 1], island=f"{name}/s{i}", region=reg, ids=ids[a:b + 1])



top("jersey_hockey", "Ice hockey jersey", who="male", cloth="heavy_jersey", fit="oversized", ease=.300, length=.790, sleeve="long", sleeve_slack=.000, shoulder_drop=.040, bicep=.52, cuff=.34, neck_shape="v", neck_front=.105, neck_open=.024, band=.030, band_ratio=.92, hem=.024, sleeve_hem=.022, thick=.0012, grid=.0155,
    extra_finish=_hockey, main=dict(fabric="stretch", color="#a51c2a"), more=dict(stripe=dict(fabric="stretch", color="#f0eee8", dye=2), accent=dict(fabric="stretch", color="#16202f", dye=3), cord=dict(fabric="canvas", color="#f0eee8", dye=0), metal=dict(fabric="steel", color="#b9bcc0")),
    info=dict(tags=["hockey jersey", "ice hockey", "hockey sweater", "hockey", "goalie", "team jersey", "sports jersey", "fan", "nineties", "streetwear", "oversized jersey", "canadian", "player"], layer=36))


# ---------------------------------------------------------------- victorian dress
from ..robes import facing, girdle  # noqa: E402


def frill(f, name, segs, panels, width=.030, amp=.0045, pitch=.013, t=.0013, region="lace", out=.0040, shut=True):
    """A narrow gathered strip along an edge: it stands up from the edge and waves."""
    ids, inner = [], []
    for s in segs:
        a, b = f.G.ids(s), f.G.inside(s, 2)[0]
        k = 1 if ids and a[0] == ids[-1][-1] else 0
        ids.append(a[k:]), inner.append(b[k:])
    ids, inner = np.concatenate(ids), np.concatenate(inner)
    P, B, N = f.base[ids], f.base[inner], f.N[ids]
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(P, axis=0), axis=1))]
    n = max(24, int(l[-1] / (pitch / 6)))
    s = np.linspace(0, l[-1], n + 1)
    I = lambda A: np.stack([np.interp(s, l, A[:, c]) for c in range(3)], 1)
    P, U, N = I(P), geom.normalize(I(P) - I(B)), geom.normalize(I(N))
    m = max(1, round(l[-1] / pitch))
    ph = 2 * np.pi * m * s / l[-1]
    r = np.random.default_rng(2)
    wob = np.interp(s, np.linspace(0, l[-1], 40), r.uniform(.7, 1.25, 40))
    V = np.linspace(-.12, 1, 7)
    X = np.stack([P + U * width * v + N * (out * (.4 + .6 * abs(v)) + amp * max(v, 0) ** .8 * wob * (1 + np.sin(ph + .5 * np.sin(ph * .37))))[:, None] for v in V])
    if shut:
        X[:, -1] = X[:, 0]
    Q = np.stack(np.broadcast_arrays(s[None], V[:, None] * width), -1)
    f.grid(name, X, Q, region=region)
    f.slab(name, t, free=("top", "bottom"))


def _victorian(f):
    q = f.G.notes["p"]
    k = f.who.H / 1.678
    y0 = -q["neck_front"]
    y = np.linspace(-q["length"] + .002, y0 - .001, 80)
    f.lip("edge", "front", np.stack([np.full(80, -.011), y], 1), .010, .0024, side=-1)
    for yy in np.linspace(y0 - .016, -q["length"] + .030, 11):
        D.button(f, "front", (0, yy), d=.0098, t=.0040, holes=0, lift=.0010)
    for s in (1, -1):  # curved seams of the bodice
        z = np.linspace(0, 1, 60)
        c = np.stack([s * (.050 + .062 * z ** 1.6), -q["length"] + .003 + z * (q["length"] - .235 * k)], 1)
        f.stitch("front", c, "ridge")
        f.stitch("back", c * [.9, 1], "ridge")
        c = np.stack([s * (.090 + .075 * z ** 1.3), -q["length"] + .003 + z * (q["length"] - .275 * k)], 1)
        f.stitch("front", c, "ridge")
    t = f.G.notes["trunk"]
    C, ns, nn = t["C"], t["ns"], t["nn"]
    frill(f, "ruffle_neck", [Seg("collar", "top", 0, -1)], ("collar",), width=.020)
    for s in "lr":
        frill(f, "ruffle_" + s, [Seg("cuffband_" + s, "bottom", 0, -1)], ("cuffband_" + s,), width=.026)
    girdle(f, "belt", f.who.waist_y + .013, .044, t=.0026, region="accent", tight=4, stitch=(.003, .041), panels=("front", "back", "waistband", "skirt_front", "skirt_back"))
    split(f, "skirt_front", ((.060, .085, "accent"), (.105, .115, "accent")))
    split(f, "skirt_back", ((.060, .085, "accent"), (.105, .115, "accent")))
    # brooch at the throat
    D.tack(f, "collar", (_front_of(f, "collar"), float(f.grids["collar"].Q[..., 1].mean())), d=.022, lift=.0020, region="buttons")


def _front_of(f, name):
    """Table place of the front middle on a ring (its x)."""
    g = f.grids[name]
    X = f.X[g.ids[g.ids.shape[0] // 2]]
    return float(g.Q[g.Q.shape[0] // 2, int(np.where(X[:, 2] > 0, -np.abs(X[:, 0]), -9).argmax()), 0])


two_piece("dress_victorian", "Victorian dress", dict(cloth=ORGANZA, flare=2.25, low_end=.030, low=.0), cloth="suiting", fit="slim", ease=.050, fitted=.030, length=.462, hem_width=.715, sleeve="long", bicep=.420, cuff=.300, cuff_size=.185, sleeve_slack=.020, neck_open=.004, collar_ease=.020, neck_back=.014, neck_band=.052, wristband=.050, pinned=True,
          grid=.0162, skirt_grid=.0245, thick=.0011, skirt_thick=.0011, gap=.0055, least=.009, extra_finish=_victorian, main=dict(fabric="twill", color="#3b2436"),
          more=dict(skirt=dict(fabric="twill", color="#3b2436", dye=1), accent=dict(fabric="velvet", color="#1d1119", dye=2), lace=dict(fabric="poplin", color="#efe9dc", dye=0), buttons=dict(fabric="brass", color="#a88a4c"), thread=dict(fabric="poplin", color="#2b1a28")),
          info=dict(tags=["victorian dress", "victorian", "edwardian", "gothic", "governess", "19th century", "period dress", "historical dress", "high collar", "steampunk", "haunted", "lady", "long sleeves", "floor-length", "mourning", "widow", "old-fashioned"]))


# ---------------------------------------------------------------- dirndl: blouse, laced bodice, gathered skirt, apron
def _dirndl(f):
    from ..aprons import bow

    q = f.G.notes["p"]
    k = f.who.H / 1.678
    L = q["length"]
    for n, g in f.grids.items():  # the blouse; the bodice is split off below
        if not n.startswith(("skirt", "waistband")):
            g.region = "blouse"
    high = {"front": -.205 * k, "back": -.170 * k}  # upper edge of the bodice on the table
    for n, y in high.items():
        g = f.grids[n]
        c = g.Q.shape[1] // 2
        row = g.Q[int(np.abs(g.Q[:, c, 1] - y).argmin())] * [.996, 1]
        dip = -.012 * np.exp(-(row[:, 0] / .030) ** 2) if n == "front" else 0 * row[:, 0]
        f.patch("piping_" + n, n, np.stack([row + np.stack([0 * dip, dip + d], 1) for d in (-.0045, -.0015, .0015, .0045)]), t=.0026, region="accent", smooth=1)
        top = g.Q[-1]
        for s in (1, -1):  # the straps of the bodice meet on the shoulder
            v = np.linspace(0, 1, 34)[:, None]
            u = np.linspace(-1, 1, 7)[None]
            mid = s * (.094 + .040 * v)
            x = mid + u * (.026 - .004 * v)
            half = top[top[:, 0] * s > 0]
            o = np.argsort(half[:, 0])
            y1 = np.interp(x[-1], half[o, 0], half[o, 1]) - .0012
            y0 = np.interp(x[0], row[np.argsort(row[:, 0]), 0], row[np.argsort(row[:, 0]), 1])
            f.patch(f"strap_{n}{s}", n, np.stack([x, y0 + (y1 - y0) * v], -1), t=.0022, region="main", smooth=2)
    low_, up = f.who.waist_y + .045 - f.G.notes["top"], high["front"] - .022  # it ends above the sash of the apron
    for s in (1, -1):
        f.lip(f"front{s}", "front", np.stack([np.full(60, s * .021), np.linspace(-L + .003, high["front"] - .006, 60)], 1), .010, .0020, side=s)
    hooks = np.linspace(low_, up, 5)
    zig = []
    for i, y in enumerate(hooks):
        for s in (1, -1):
            D.button(f, "front", (s * .027, y), d=.0085, t=.0034, holes=0, lift=.0022)
        zig += [((-1) ** i * .026, y), ((-1) ** (i + 1) * .026, y + .002)] if i % 2 == 0 else [((-1) ** (i + 1) * .026, y), ((-1) ** i * .026, y + .002)]
    pts = np.concatenate([np.linspace(a, b, 9)[:-1] for a, b in zip(zig[:-1], zig[1:])] + [np.array(zig[-1:])])
    P, N = f.spot("front", pts[None], .0052)
    f.strap("lacing", P[0], N[0], .0042, .0018, region="accent")
    for s in (1, -1):  # seams of the bodice
        z = np.linspace(0, 1, 50)
        f.stitch("front", np.stack([s * (.056 + .036 * z ** 1.5), -L + .003 + z * (high["front"] + L - .008)], 1), "ridge")
        f.stitch("back", np.stack([s * (.050 + .030 * z ** 1.5), -L + .003 + z * (high["back"] + L - .008)], 1), "ridge")
    frill(f, "ruffle_neck", f._segs("neck")[0], ("front", "back"), width=.015, pitch=.016)
    # the apron copies the middle of the skirt and lies on its folds
    g = f.grids["skirt_front"]
    R, C = g.Q.shape[:2]
    h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(g.Q[:, C // 2], axis=0), axis=1))]
    r0, c0 = int(np.abs(h - .060).argmin()), int(round(.20 * C))
    q, ids = g.Q[r0:R - 1, c0:C - c0], g.ids[r0:R - 1, c0:C - c0]
    X, N = f.base[ids], f.N[ids].copy()
    for _ in range(6):
        N[1:-1, 1:-1] = geom.normalize(4 * N[1:-1, 1:-1] + N[:-2, 1:-1] + N[2:, 1:-1] + N[1:-1, :-2] + N[1:-1, 2:])
    P = X + N * .0040
    for _ in range(14):  # spans the narrow folds of the skirt, never dips into it
        Y = np.pad(P, ((1, 1), (1, 1), (0, 0)), mode="edge")
        Y = .25 * (Y[:-2, 1:-1] + Y[2:, 1:-1] + Y[1:-1, :-2] + Y[1:-1, 2:])
        P = P + N * np.maximum(((Y - P) * N).sum(-1), 0)[..., None]
    u, v = np.linspace(-1, 1, q.shape[1])[None], np.linspace(0, 1, q.shape[0])[:, None]
    P = P + N * (.0016 + .0032 * (1 + np.sin(41 * u + 2.2 * np.sin(5 * u))) * (.25 + .75 * v ** 2) * np.clip((1 - v) / .03, .25, 1))[..., None]  # it is gathered into its band
    f.grid("apron", P, q, region="apron")
    f.slab("apron", .0011, free=("left", "right", "bottom"))
    for n, y in high.items():
        g = f.grids[n]
        c = g.Q.shape[1] // 2
        split(f, n, ((0, float(y - g.Q[0, c, 1]), "main"),))
    girdle(f, "sash", f.who.waist_y + .013, .040, t=.0024, region="apron", tight=4, panels=("front", "back", "waistband", "skirt_front", "skirt_back"))
    ids = f.grids["sash"].ids
    X = f.X[ids[ids.shape[0] // 2]]
    i = int(np.where(X[:, 2] > 0, np.abs(X[:, 0] - .070), 9).argmin())
    n = geom.normalize((X[i] - X.mean(0)) * [1, 0, 1])
    bow(f, X[i], n, .036, .070, (.36, .33), .0011, region="apron", spread=.09)


two_piece("dirndl", "Dirndl", dict(cloth=ORGANZA, flare=1.75, gather=1.30, low_end=.40), cloth="poplin", fit="slim", ease=.045, fitted=.030, length=.462, hem_width=.715, sleeve=.205, bicep=.440, cuff=.430, cuff_size=.300, wristband=.016,
          neck_shape="scoop", neck_open=.050, neck_front=.135, neck_back=.060, waist_ease=.030, pinned=True, waistband=.030, grid=.0158, skirt_grid=.0228, thick=.0009, skirt_thick=.0010, gap=.0055, least=.009, extra_finish=_dirndl,
          main=dict(fabric="linen", color="#2c4a3b"), more=dict(blouse=dict(fabric="poplin", color="#f1ede4", dye=0), lace=dict(fabric="poplin", color="#f6f3ec", dye=0), skirt=dict(fabric="linen", color="#2c4a3b", dye=1), apron=dict(fabric="satin", color="#a8485c", dye=2), accent=dict(fabric="satin", color="#d9cba8", dye=0), buttons=dict(fabric="silver", color="#b9bcc0"), thread=dict(fabric="poplin", color="#24382e")),
          info=dict(tags=["dirndl", "bavarian", "austrian", "german", "oktoberfest", "alpine", "tyrolean", "beer festival", "barmaid", "tavern wench", "waitress", "folk costume", "traditional", "village girl", "peasant dress", "apron dress"]))


for _id in ("dress_victorian", "dirndl"):  # the skirt covers the lower edge of the bodice
    before(RECIPES[_id], lay_over(("skirt_front", "skirt_back", "waistband"), ("front", "back"), gap=.0035, rounds=10))
