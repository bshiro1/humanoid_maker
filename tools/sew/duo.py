"""Dresses and costumes with a skirt of their own: a skirt, and a bodice, blouse or jacket over it, in one garment. two_piece() builds the skirt first, gives its parts other names and lets the upper part be
built like any top. pieces: crossed collars, bands, laid pleats, aprons that belong to such clothes."""
from __future__ import annotations

import dataclasses

import numpy as np

from hm import geom

from . import blocks, drape, shapes
from .families import FOLD, HOLD, SEAMS_KNIT, SEAMS_TROUSERS, Recipe, cuffs, measured, regions, shell
from .garment import Seg
from .robes import cinch


def rename(G, panels, lines=None):
    """Other names for panels and lines, so that a second garment can be built in the same one."""
    lines = lines or {}
    seg = lambda s: dataclasses.replace(s, panel=panels.get(s.panel, s.panel)) if isinstance(s, Seg) else s
    any_ = lambda x: seg(x) if isinstance(x, Seg) else [seg(y) for y in x] if isinstance(x, (list, tuple)) else x
    G.panels = {panels.get(k, k): p for k, p in G.panels.items()}
    for k, p in G.panels.items():
        p.name = k
    G.lines = {lines.get(k, k): ([seg(x) for x in v[0]], *v[1:]) for k, v in G.lines.items()}
    G.seams = [(any_(a), any_(b), k) for a, b, k in G.seams]
    G.hinges = [tuple(any_(x) for x in v) if isinstance(v, tuple) else any_(v) for v in G.hinges]
    G.pins = [(panels.get(q[0], q[0]), *q[1:]) if isinstance(q, tuple) else panels.get(q, lines.get(q, q)) for q in G.pins]


LOWER = {"front": "skirt_front", "back": "skirt_back"}
SEAMS = SEAMS_TROUSERS | {"armhole": [(0.0, "ridge", "b")]}


def lower(G, q, grid, waistband=.030, thick=.0009, region="skirt", stiff=1.0):
    """The skirt. q as in families.skirt: top (metres above the floor), flare, length, gather, cloth."""
    w = G.who
    q = {"cloth": "poplin", "gap": .0035, "thick": 1.6 * thick, "ease": .045, "region": region} | q
    q.setdefault("top", w.waist_y - .004)
    q.setdefault("waist", max(w.girth(z) for z in np.linspace(q["top"] - .01, q["top"] + max(waistband, .01), 6)) + .010 + 2 * np.pi * q["gap"])
    if isinstance(q.get("low_end"), float):  # height of the hem above the floor
        q["length"] = (q["top"] - q.pop("low_end")) * (1 + .5 * (q["flare"] / (2 * np.pi)) ** 2)
    G.notes["q_skirt"] = q
    shapes.skirt(G, q, grid)
    for k in ("front", "back"):
        G.panels[k].stiff = stiff
    blocks.band(G, "waistband", "waist", waistband, grid * .8, ratio=.985 / q.get("gather", 1), cloth="stiff", region=region, rank=0, stiff=6, mu=.8, gap=.0040, thick=2.0 * thick)
    G.pins.append("waistband")
    rename(G, LOWER, {"hem": "skirt_hem"})


def two_piece(id, label, skirt, who="female", slot="one_piece", cloth="poplin", main=None, grid=.0155, skirt_grid=.0195, thick=.0009, waistband=.030, skirt_thick=.0009, skirt_stiff=1.0, hem=.022, wrap=None, vee=.0, part=None, tuck=None, collar=None, wristband=None, buttons=(), neck_band=None, trim=None, waist_ease=None, pinned=False,
              more=None, extra_build=None, extra_finish=None, sim=None, seams=None, info=None, **p):
    """skirt: sizes of the skirt (see lower()). Everything else: the upper part (families.measured). wrap: the fronts cross by this many metres (vee: depth of the neckline), ext= half the button strip of a buttoned front (buttons: table heights);
    pinned: the lower edge of the bodice does not move (sewn to the waist); waist_ease: draws the upper part in at the waist."""
    p = {"fit": "slim", "ease": .06, "gap": .0060, "least": .0095, "thick": min(2 * thick, .0026), "neck_open": .014, "sleeve": "long"} | p
    if "hem_width" in p:
        p["hem"] = p.pop("hem_width")
    if wristband:  # height of the cuffs; cuff_size: their width, cuff: how wide the sleeve is that is gathered into them
        p["cuff_band"] = wristband

    def build(G):
        w = G.who
        lower(G, dict(skirt), skirt_grid, waistband, skirt_thick, stiff=skirt_stiff)
        q = p | {"cloth": cloth}
        if wrap is not None:
            nw = w.neck_w + p["neck_open"]
            q |= {"open": wrap, "neck_front": vee * nw / (nw + wrap), "neck": nw, "neck_shape": 1.03, "placket_stiff": p.get("placket_stiff", 2)}
            q["open_rise"] = q["neck_front"] - vee
        q = shell(G, q, grid)
        top = float(w.ridge(np.linspace(q["neck"], q["neck"] + .1, 9))[0, 1])
        G.notes["top"] = top
        if wrap is not None:
            if part:
                blocks.open_front(G, part[:2], *part[2:])
            else:
                y = w.waist_y + .02 - top
                y = max(y, -q["length"] + .03)
                blocks.overlap(G, wrap, list(buttons) or [y])
                x = np.linspace(-.75, .75, 5) * wrap
                for yy in buttons or [y]:
                    pts = np.stack([x, np.full(5, yy)], 1)
                    G.glue.append(("front_l", pts, "front_r", pts, .0028))
        if waist_ease is not None:
            G.notes["belt_up"] = 0.0
            cinch(G, w.waist_y - top, waist_ease, wrap=wrap or 0.0)
        if pinned:
            G.pins.append("hem")
        if neck_band:
            blocks.band(G, "collar", "neck", neck_band, min(grid * .75, .0095), ratio=.97, cloth="stiff", region="collar" if "collar" in (more or {}) else "main", stiff=4, thick=2.2 * thick, rank=1)
        if wristband:
            q["cuff_ratio"] = q["cuff_size"] / q["cuff"]
            cuffs(G, q, wristband, grid * .8, "stiff", "main", gap=.003, thick=2 * thick)
        if extra_build:
            extra_build(G, q)

    def finish(f):
        q = f.G.notes["p"]
        f.hem("skirt_hem", FOLD, t=2.0 * skirt_thick), f.along("skirt_hem", hem, "blind")
        f.hem("hem", FOLD, t=2.2 * thick)
        if wrap is not None:
            f.hem("edge_l", FOLD, t=2.2 * thick), f.hem("edge_r", FOLD, t=2.0 * thick)
        if q["sleeve"]:
            for s in "lr":
                f.hem(f"cuffband_{s}" if wristband else f"cuff_{s}", FOLD, t=2.2 * thick)
        else:
            f.hem("arm_l", FOLD, t=2.2 * thick), f.hem("arm_r", FOLD, t=2.2 * thick)
        if neck_band:
            f.hem("collar", FOLD, t=2.4 * thick)
        elif trim is None:
            f.hem("neck", FOLD, t=2.2 * thick)
        if trim:
            t = f.G.notes["trunk"]
            C, ne, nn, ns = t["C"], t["ne"], t["nn"], t["ns"]
            left = [Seg("front_l", "left", 0, -1), Seg("front_l", "top", 0, ne + nn), Seg("back", "top", ns, C)]
            right = [Seg("front_r", "right", 0, -1), Seg("front_r", "top", C + min(1, ne), ns), Seg("back", "top", 2 * C - ns, C)]
            trim(f, left, right)
        f.seams(SEAMS | (seams or {}))
        if extra_finish:
            extra_finish(f)

    r = regions({"fabric": "poplin", "color": "#e9e4d6"} | (main or {}), **({"skirt": {"dye": 2, "fabric": "poplin", "color": "#3c4a63"}} | (more or {})))
    return Recipe(id, label, slot, who, build, finish, dict(id=id, label=label, slot=slot, regions=r, gap=.0022) | (info or {}), dict(under=None, coarse=HOLD) | (sim or {}), thick, p | dict(skirt=repr(sorted(skirt.items(), key=str)), cloth=cloth, grid=grid, skirt_grid=skirt_grid, wrap=wrap, vee=vee))


ORGANZA = dict(weight=.16, stretch=(1500, 1800), bias=240, bend=4.5e-4, crumple=1.5)  # stands away from the body like a skirt over petticoats


def rows_as(f, name, low, high, region):
    """The rows of a panel between two heights on its table (metres above its lowest row) become a region of their own: borders at a hem, stripes."""
    g = f.grids[name]
    Q, ids = g.Q, g.ids
    c = Q.shape[1] // 2
    h = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q[:, c], axis=0), axis=1))]
    a, b = int(np.abs(h - low).argmin()), int(np.abs(h - high).argmin())
    b = max(b, a + 1)
    f.grid(f"{name}/b{a}", None, Q[a:b + 1], island=f"{name}/b{a}", region=region, ids=ids[a:b + 1])
    if a:
        f.grid(f"{name}/c{a}", None, Q[:a + 1], island=g.island, region=g.region, ids=ids[:a + 1])
    g.ids, g.Q = ids[b:], Q[b:]
    g.meta.pop("lift", None)
    return b - a


def knife_pleats(f, panel, xs, y0, y1, width=.016, lift=.0032, spread=0.0, side=-1):
    """Pressed pleats as raised folds that run down a panel: xs places at the upper end y1, spread: how much further apart they lie at the lower end y0 (share)."""
    for i, x in enumerate(xs):
        y = np.linspace(y0, y1, max(16, int(abs(y1 - y0) / .013)))
        c = np.stack([x * (1 + spread * (y1 - y) / max(y1 - y0, 1e-6)), y], 1)
        f.lip(f"pleat_{panel}_{i}", panel, c, width, lift, side=side if np.ndim(side) == 0 else side[i])


def before(r, fn):
    """fn(f) runs before the finishing of a recipe."""
    old = r.finish

    def finish(f):
        fn(f)
        old(f)

    r.finish = finish
    return r


def hugged(where=None, rounds=420, gap=.0026, edge=.045, creases=0.0, seed=3):
    """Pulls the draped cloth taut like a skin: it lies on the body, spans the hollows and loses the folds that stretch jersey does not have.
    where(X) -> 0 to 1 says how much of it happens at each point; the edges (neck, cuffs, hem) stay where the drape has put them. creases: height of a few fine lines across waist and hips."""
    from scipy import sparse
    from scipy.sparse import csgraph

    from . import body

    def fn(f):
        X, F = f.base, geom.triangulate(f.G.faces()[0])[0]
        n = len(X)
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        key, count = np.unique(np.sort(E, 1), axis=0, return_counts=True)
        a, b = key.T
        A = sparse.coo_matrix((np.ones(2 * len(a)), (np.r_[a, b], np.r_[b, a])), (n, n)).tocsr()
        A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        long_ = np.linalg.norm(X[a] - X[b], axis=1)
        rim = np.unique(key[count == 1])
        far = csgraph.dijkstra(sparse.coo_matrix((long_, (a, b)), (n, n)).tocsr(), directed=False, indices=rim, limit=edge, min_only=True)
        w = np.clip(np.where(np.isfinite(far), far, edge) / edge, 0, 1)
        w = w * w * (3 - 2 * w)
        if where is not None:
            w = w * np.clip(where(X), 0, 1)
        w = w[:, None]
        D, o = f.who.field()
        d, g = np.zeros(n), np.zeros((n, 3))
        for i in range(rounds):
            X = X + (A @ X - X) * w * .9
            body.sample_all(D, o, body.STEP, X, d, g)
            X = X + g * np.maximum(gap - d, 0)[:, None] * np.maximum(w, .05)
        if creases:
            f.base[:] = X
            f._look()
            rnd = np.random.default_rng(seed)
            y, r = X[:, 1], np.arctan2(X[:, 0], X[:, 2])
            h = np.zeros(n)
            for y0, m, size in ((f.who.waist_y, 7, 1.0), (.5 * (f.who.hip_y + f.who.waist_y), 4, .6), (f.who.hip_y - .075, 5, .8)):
                for _ in range(m):
                    c, mid = y0 + rnd.normal(0, .028), rnd.uniform(-np.pi, np.pi)
                    turn = np.angle(np.exp(1j * (r - mid)))
                    h += size * rnd.uniform(.5, 1) * np.exp(-((y - c - .016 * np.sin(1.4 * turn + mid)) / .0075) ** 2) * np.exp(-(turn / rnd.uniform(.35, .8)) ** 2)
            X = X + f.N * (np.minimum(h, 1.3) * creases)[:, None] * w
        f.base[:] = X
        f._look()

    return fn


def ironed(reach=.13, rounds=140, calm=.90, gap=.012):
    """Opens the small knots in which the hem of a draped cloth has crumpled: where the cloth within reach of an edge is folded so tightly that its directions cancel out, it is relaxed until it runs on smoothly."""
    from scipy import sparse
    from scipy.sparse import csgraph

    from . import body

    def fn(f):
        X, F = f.base, geom.triangulate(f.G.faces()[0])[0]
        n = len(X)
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        key, count = np.unique(np.sort(E, 1), axis=0, return_counts=True)
        near = lambda e: (lambda M: sparse.diags(1 / np.maximum(np.asarray(M.sum(1)).ravel(), 1)) @ M)(sparse.coo_matrix((np.ones(2 * len(e)), (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), (n, n)).tocsr())
        A, edge = near(key), key[count == 1]
        R, rim = near(edge), np.unique(edge)
        far = csgraph.dijkstra(sparse.coo_matrix((np.linalg.norm(X[key[:, 0]] - X[key[:, 1]], axis=1), key.T), (n, n)).tocsr(), directed=False, indices=rim, limit=reach, min_only=True)

        def folded(X):
            N = geom.vertex_normals(X, F)
            for _ in range(3):
                N = A @ N
            return np.where(np.isfinite(far), np.linalg.norm(N, axis=1), 1)

        c = folded(X)
        w = np.clip((calm - c) / .20, 0, 1)
        for _ in range(3):
            w = np.maximum(w, A @ w)
        w = (A @ (A @ w))[:, None]
        D, o = f.who.field()
        d, g = np.zeros(n), np.zeros((n, 3))
        for _ in range(rounds):
            M = A @ X
            M[rim] = (R @ X)[rim]
            X = X + (M - X) * w * .6
            body.sample_all(D, o, body.STEP, X, d, g)
            X = X + g * np.maximum(gap - d, 0)[:, None] * w
        print(f"  ironed: {int((c < .7).sum())} points in knots before, {int((folded(X) < .7).sum())} after, {float((w > .05).mean()):.1%} of the cloth touched")
        f.base[:] = X
        f._look()

    return fn


def mirrored(free=(), soft=.05):
    """The right half of a garment becomes the mirror picture of the left one, which hangs without a front pushing under it. free: (panel, height on the table): below that height the fronts keep
    the overlap the drape has given them."""

    def fn(f):
        X, P, flip = f.base, f.G.panels, np.array([-1.0, 1, 1])
        T, W = np.zeros_like(X), np.zeros(len(X))
        for n, p in P.items():
            if n.endswith("_l") and n[:-2] + "_r" in P:
                q = P[n[:-2] + "_r"]
                a, b, Q = p.ids, q.ids[:, ::-1], q.Q[:, ::-1]
            elif not n.endswith("_r"):
                c = p.ids.shape[1] // 2
                sign = 1 if np.abs(X[p.ids[:, -1], 0].mean()) > 0 and X[p.ids[:, -1], 0].mean() > 0 else -1
                a, b, Q = (p.ids, p.ids[:, ::-1], p.Q[:, ::-1])
                side = slice(c + 1, None) if sign > 0 else slice(0, c)  # columns on the wearer's left
                a, b, Q = a[:, side], b[:, side], Q[:, side]
            else:
                continue
            if a.shape != b.shape:
                continue
            w = np.ones(a.shape)
            for name, y in free:
                if n.startswith(name):
                    w = np.clip((Q[..., 1] - y) / soft, 0, 1)
            M = X[a] * flip
            if np.linalg.norm(M - X[b], axis=-1).mean() > .04:  # not the mirror picture of each other on the table
                continue
            np.add.at(T, b.ravel(), M.reshape(-1, 3)), np.add.at(W, b.ravel(), 1.0)
            low = np.ones(len(X))
            np.minimum.at(low, b.ravel(), w.ravel())
            T[b.ravel()] += 0
            keep = 1 - low
            fn.keep = np.maximum(getattr(fn, "keep", np.zeros(len(X))), keep)
        ok = W > 0
        k = getattr(fn, "keep", np.zeros(len(X)))[ok, None]
        X = X.copy()
        X[ok] = (T[ok] / W[ok, None]) * (1 - k) + X[ok] * k
        fn.keep = np.zeros(len(X))
        f.base[:] = X
        f._look()

    return fn


def lay_over(upper, lower, gap=.0045, rounds=16, reach=.05):
    """The edge of a jacket lies on the skirt below it: cloth of the upper panels that dips into the lower ones is lifted out, and its surroundings with it."""
    from scipy import sparse

    def fn(f):
        X, n = f.base, len(f.base)
        F, Fl = (geom.triangulate(f.G.faces(list(k))[0])[0] for k in (upper, lower))
        U = np.unique(F)
        top = X[np.unique(Fl), 1].max()
        S = geom.Surface(X, Fl)
        E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 0]]])
        A = sparse.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), (n, n)).tocsr()
        A.data[:] = 1
        A = sparse.diags(1 / np.maximum(np.asarray(A.sum(1)).ravel(), 1)) @ A
        for _ in range(2):
            tri, bary, _, pts = S.closest(X[U], max_dist=reach)
            m = np.zeros((len(U), 3))
            ok = tri >= 0
            m[ok] = geom.normalize(np.einsum("nk,nkd->nd", bary[ok], f.N[Fl[tri[ok]]]))
            need = np.zeros(n)
            need[U] = np.where(ok & (X[U, 1] < top - .004), np.clip(gap - np.einsum("nd,nd->n", X[U] - pts, m), 0, reach), 0)
            for _ in range(rounds):
                need = np.maximum(need, .985 * (A @ need))
            need = .5 * (need + A @ need)
            out = geom.normalize((X - [0, 0, X[U, 2].mean()]) * [1, 0, 1])
            X = X.copy()
            X[U] += out[U] * need[U, None]
        f.base[:] = X
        f._look()

    return fn
