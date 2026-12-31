"""From draped cloth to a finished garment: folded hems, double layers, laid-on pockets, lips, straps, solid parts and stitch lines.

A `Finish` holds grids (cloth) and solids (buttons ...). Every grid has points in space and places `Q` on the cutting table (metres). Grids that share an
`island` share one piece of the uv map, so a hem or the lip of a pocket continues the picture of its panel without a seam."""
from __future__ import annotations

import numpy as np
from scipy import ndimage

from hm import geom

from .body import along, arc, ease_curve, resample
from .drape import taubin
from .garment import Garment, Seg, locate_cell

SIDES = ("bottom", "right", "top", "left")


class Grid:
    def __init__(self, name, ids, Q, island, region="main", tag="outer"):
        self.name, self.ids, self.Q, self.island, self.region, self.tag, self.meta = name, np.asarray(ids), np.asarray(Q, float), island, region, tag, {}


def border(A, side):
    """Border of a grid (rows, columns, ...), in reading direction: left to right, bottom to top."""
    return {"bottom": A[0], "top": A[-1], "left": A[:, 0], "right": A[:, -1]}[side]


def smooth_along(A, rounds, shut):
    """Even out a run of vectors along a line."""
    A = np.array(A, float)
    for _ in range(rounds):
        if shut:  # first and last are the same point
            B = A[:-1]
            B = .5 * B + .25 * (np.roll(B, 1, 0) + np.roll(B, -1, 0))
            A = np.vstack([B, B[:1]])
        else:
            A[1:-1] = .5 * A[1:-1] + .25 * (A[2:] + A[:-2])
    return A


def coons_flat(bottom, top, left, right):
    from .blocks import coons

    return coons(np.asarray(bottom, float), np.asarray(top, float), np.asarray(left, float), np.asarray(right, float))


def shape_grid(w, h, step=.006, point=0.0, corner=0.0, taper=0.0, slant=0.0, top_curve=0.0):
    """Table grid of a pocket or flap, middle of the upper edge at (0, 0), hanging down. point: how much deeper the middle of the lower edge is,
    corner: size of cut-off (rounded) lower corners, taper: the lower edge is this much narrower, slant: the left upper corner is lower by this."""
    n, m = max(4, int(round(w / step))), max(3, int(round(h / step)))
    u, v = np.linspace(-1, 1, n + 1), np.linspace(0, 1, m + 1)
    lw = w / 2 - taper / 2
    bx = u * lw
    by = -h - point * (1 - np.abs(u))
    if corner:
        k = np.clip((np.abs(bx) - (lw - corner)) / corner, 0, 1)
        by = by + corner * (1 - np.sqrt(np.maximum(1 - k * k, 0)))
        bx = np.where(np.abs(u) == 1, bx, bx)
    B = np.stack([bx, by], 1)
    T = np.stack([u * w / 2, -slant * .5 * (1 - u) + top_curve * (1 - u * u)], 1)
    L, R = np.stack([np.linspace(B[0, 0], T[0, 0], m + 1), np.linspace(B[0, 1], T[0, 1], m + 1)], 1), np.stack([np.linspace(B[-1, 0], T[-1, 0], m + 1), np.linspace(B[-1, 1], T[-1, 1], m + 1)], 1)
    return coons_flat(B, T, L, R)


def turned(q, at, angle=0.0):
    """Table grid moved to `at` and turned by an angle in degrees."""
    a = np.radians(angle)
    q = np.asarray(q, float)
    return np.stack([q[..., 0] * np.cos(a) - q[..., 1] * np.sin(a), q[..., 0] * np.sin(a) + q[..., 1] * np.cos(a)], -1) + np.asarray(at, float)


def inset(poly, d, shut=True, step=.0015):
    """Line at distance d on the left side of a polygon (negative: right side), with the corners trimmed."""
    from scipy.spatial import cKDTree

    P = np.asarray(poly, float)
    n = max(8, int(arc(P, shut)[-1] / step))
    P = resample(P, n, shut)
    t = (np.roll(P, -1, 0) - np.roll(P, 1, 0)) if shut else np.gradient(P, axis=0)
    t /= np.maximum(np.linalg.norm(t, axis=1), 1e-12)[:, None]
    q = P + d * np.stack([-t[:, 1], t[:, 0]], 1)
    e = cKDTree(P).query(q)[0]
    return q[e > abs(d) - .45 * step]


class Finish:
    def __init__(self, G: Garment, thick=.0011, smooth=2):
        self.G, self.t, self.who = G, thick, G.who
        F = G.faces()[0]
        self.base = taubin(G.X, F, smooth)
        self.n = self.n0 = len(self.base)
        self.P = [self.base]
        self.grids: dict[str, Grid] = {}
        for k, p in G.panels.items():
            self.grids[k] = Grid(k, p.ids.copy(), p.Q.copy(), k, p.region)
        self.solids, self.charts, self.lines, self.log = [], {}, [], []
        self.lead = {}  # added point -> point of the draped cloth it moves with; everything else follows the nearest one
        self._look()

    # ---- points
    def _look(self):
        """Normals of the draped cloth; call after moving its points."""
        self.N = geom.vertex_normals(self.base, self.G.faces()[0])
        for g in self.grids.values():
            g.meta.pop("lift", None)

    def add(self, X):
        X = np.asarray(X, float)
        ids = np.arange(self.n, self.n + X[..., 0].size).reshape(X.shape[:-1])
        self.P.append(X.reshape(-1, 3).copy())
        self.n += ids.size
        return ids

    @property
    def X(self):
        if len(self.P) > 1:
            A = np.concatenate(self.P)
            self.P = [A]
            self.base = A[:self.n0]
        return self.P[0]

    def follow(self, ids, among):
        """Added points move with the nearest of some cloth points (ids) when the garment is fitted to a body."""
        from scipy.spatial import cKDTree

        ids, among = np.unique(ids), np.unique(among)
        ids, among = ids[ids >= self.n0], among[among < self.n0]
        if len(ids) and len(among):
            X = self.X
            self.lead.update(zip(ids.tolist(), among[cKDTree(X[among]).query(X[ids])[1]].tolist()))

    def move(self, ids, d):
        X = self.X
        X[ids] += d

    def grid(self, name, X, Q, island=None, region="main", tag="outer", ids=None):
        """New piece of cloth. Turned round when its table side is mirrored."""
        ids = self.add(X) if ids is None else np.asarray(ids)
        Q = np.asarray(Q, float)
        a, b = Q[:-1, 1:] - Q[:-1, :-1], Q[1:, :-1] - Q[:-1, :-1]
        if (a[..., 0] * b[..., 1] - a[..., 1] * b[..., 0]).sum() < 0:
            ids, Q = ids[::-1], Q[::-1]
        g = self.grids[name] = Grid(name, ids, Q, island or name, region, tag)
        return g

    def normals(self, name):
        """Normals of the grid points: of the whole draped cloth for its panels, of the grid alone for added pieces."""
        g = self.grids[name]
        if g.ids.max() < self.n0 and name in self.G.panels:
            return self.N[g.ids]
        return grid_normals(self.X[g.ids])

    # ---- the surface
    def spot(self, name, q, lift=0.0):
        """Points and normals of the cloth at places on the table (any shape (..., 2)). A little outside the panel it goes on straight."""
        g = self.grids[name]
        q = np.asarray(q, float)
        Y = q.reshape(-1, 2)
        r, c, st = locate_cell(g, Y)
        if "lift" not in g.meta:
            A = np.concatenate([self.X[g.ids], self.normals(name)], -1)
            for ax in (0, 1):  # two more rows and columns, straight on
                B = np.moveaxis(A, ax, 0)
                lo, hi = [B[:1] + k * (B[:1] - B[1:2]) for k in (2, 1)], [B[-1:] + k * (B[-1:] - B[-2:-1]) for k in (1, 2)]
                A = np.moveaxis(np.concatenate(lo + [B] + hi), 0, ax)
            g.meta["lift"] = np.stack([ndimage.spline_filter(A[..., k], 3, mode="nearest") for k in range(6)])
        at = np.stack([r + st[:, 1] + 2, c + st[:, 0] + 2])
        Z = np.stack([ndimage.map_coordinates(g.meta["lift"][k], at, order=3, mode="nearest", prefilter=False) for k in range(6)], 1)
        X, N = Z[:, :3], geom.normalize(Z[:, 3:])
        return (X + N * np.broadcast_to(lift, q.shape[:-1]).reshape(-1, 1)).reshape(q.shape[:-1] + (3,)), N.reshape(q.shape[:-1] + (3,))

    def frame(self, name, q, turn=0.0, lift=0.0):
        """Point and the three directions (across, up, out) of the cloth at one place, turned by degrees."""
        q = np.asarray(q, float)
        a = np.radians(turn)
        X, N = self.spot(name, np.stack([q, q + [2e-3 * np.cos(a), 2e-3 * np.sin(a)], q - [2e-3 * np.cos(a), 2e-3 * np.sin(a)]]))
        n = N[0]
        u = X[1] - X[2]
        u = geom.normalize(u - n * (u @ n))
        return X[0] + n * lift, u, np.cross(n, u), n

    def drop(self, p, d, dist):
        """Point and normal of the draped cloth `dist` metres away from p in direction d."""
        if getattr(self, "_cloth", None) is None:
            self._cloth = geom.Surface(self.base, self.G.faces()[0])
        tri, b, _, x = self._cloth.closest(np.asarray(p + d * dist)[None], max_dist=.05)
        return x[0], geom.normalize(b[0] @ self.N[self._cloth.T[tri[0]]])

    def sink(self, name, inside, depth, soft=.004):
        """Press part of a panel towards the body (the lining of a pocket behind its opening). inside: function of table places (n, 2) -> metres, positive where the cloth goes down."""
        g = self.grids[name]
        k = ease_curve(np.asarray(inside(g.Q.reshape(-1, 2))) / soft)
        ids, first = np.unique(g.ids.ravel(), return_index=True)
        self.move(ids, -self.N[ids] * (depth * k[first])[:, None])
        self._look()

    # ---- along seams and edges
    def _segs(self, line):
        return self.G.lines[line] if isinstance(line, str) else (([line], False) if isinstance(line, Seg) else line)

    def inwards(self, seg, hs):
        """Points, normals and table places at distances hs (metres on the table) inside a Seg: arrays (len(hs), n, ...)."""
        hs = np.asarray(hs, float)
        I, Q, d, j = [], [], [0], 0
        while True:
            i, q = self.G.inside(seg, j)
            I.append(i), Q.append(q)
            if j:
                d.append(d[-1] + np.linalg.norm(Q[-1] - Q[-2], axis=1))
                if d[-1].min() > hs.max() or j > 400 or np.abs(Q[-1] - Q[-2]).max() < 1e-9:
                    break
            else:
                d[0] = np.zeros(len(i))
            j += 1
        I, Q, d = np.stack(I), np.stack(Q), np.stack(d)
        m = np.arange(I.shape[1])
        X, N = self.X, self.N
        outs = []
        for h in hs:
            k = np.clip((d <= h).sum(0) - 1, 0, len(d) - 2)
            t = ((h - d[k, m]) / np.maximum(d[k + 1, m] - d[k, m], 1e-9))[:, None]
            a, b = I[k, m], I[k + 1, m]
            outs.append((X[a] * (1 - t) + X[b] * t, N[a] * (1 - t) + N[b] * t, Q[k, m] * (1 - t) + Q[k + 1, m] * t))
        return tuple(np.stack([o[c] for o in outs]) for c in range(3))

    def hem(self, line, depth, t=None, region=None, close=.65, name=None, rows=None):
        """Fold the cloth under along a line of the garment (or a Seg): a round edge, then a strip `depth` wide on the inside. t: thickness of both layers together."""
        segs, shut = self._segs(line)
        t = t or 2.1 * self.t
        r = t / 2
        m = rows or max(1, int(round(depth / .011)))
        hs = np.r_[0, .004, np.linspace(0, depth, m + 1)[1:]]
        parts = [self.inwards(s, hs) for s in segs]
        ids, span, k = [], [], 0
        XX, NN = [], []
        for i, (s, (x, n, _)) in enumerate(zip(segs, parts)):
            b = self.G.ids(s)
            if i and b[0] == ids[-1]:  # corner shared with the piece before
                XX[-1][:, -1] = .5 * (XX[-1][:, -1] + x[:, 0])
                NN[-1][:, -1] += n[:, 0]
                x, n, b = x[:, 1:], n[:, 1:], b[1:]
                span.append((k - 1, k + len(b)))
            else:
                span.append((k, k + len(b)))
            ids += b.tolist()
            XX.append(x), NN.append(n)
            k += len(b)
        X, N, ids = np.concatenate(XX, 1), np.concatenate(NN, 1), np.array(ids)
        if shut:
            X[:, 0] = X[:, -1] = .5 * (X[:, 0] + X[:, -1])
            N[:, 0] = N[:, -1] = N[:, 0] + N[:, -1]
        X[0] = self.X[ids]
        N = geom.normalize(N)
        d = smooth_along(geom.normalize(X[0] - X[1]), 4, shut)
        n0 = smooth_along(N[0], 2, shut)
        n0 = geom.normalize(n0 - d * np.einsum("ij,ij->i", n0, d)[:, None] / np.maximum((d * d).sum(1), 1e-9)[:, None])
        d = geom.normalize(d)
        rows_, S = [], []
        for a in (55, 118, 180):
            w = np.radians(a)
            rows_.append(X[0] - n0 * r + r * (n0 * np.cos(w) + d * np.sin(w)))
            S.append(r * w)
        for j in range(m):
            rows_.append(X[2 + j] - N[2 + j] * t * (1 - (1 - close) * (j + 1) / m))
            S.append(r * np.pi + hs[2 + j])
        Y = np.stack(rows_)
        if shut:
            Y = Y[:, :-1]
        new = self.add(Y)
        if shut:
            new = np.concatenate([new, new[:, :1]], 1)
        self.follow(new, np.concatenate([self.grids[s.panel].ids.ravel() for s in segs]))
        new = np.vstack([ids[None], new])
        out = []
        for i, (s, (a, b)) in enumerate(zip(segs, span)):
            q0, q1 = parts[i][2][0], parts[i][2][1]
            dq = smooth_along((q0 - q1) / np.maximum(np.linalg.norm(q0 - q1, axis=1), 1e-9)[:, None], 6, False)
            Q = np.stack([q0] + [q0 + dq * s_ for s_ in S])
            p = self.grids[s.panel]
            nm = f"{name or (line if isinstance(line, str) else s.panel)}/fold{i}"
            out.append(self.grid(nm, None, Q, p.island, region or p.region, "inner", ids=new[:, a:b]))
        return out

    def slab(self, name, t=None, free=("left", "top", "right"), under="same", round_=.6, tag="inner"):
        """Make a panel a double layer with rounded edges on its free sides (collar leaf, lapel, flap). It stays joined at the other sides."""
        g = self.grids[name]
        t = t or 2.2 * self.t
        X = self.X[g.ids].copy()
        N = grid_normals(X)
        R, C = g.ids.shape
        du, dv = np.linalg.norm(np.diff(X, axis=1), axis=2).mean(), np.linalg.norm(np.diff(X, axis=0), axis=2).mean()
        r, c = np.mgrid[0:R, 0:C]
        w = np.ones((R, C))
        for s, dist in (("bottom", r * dv), ("top", (R - 1 - r) * dv), ("left", c * du), ("right", (C - 1 - c) * du)):
            if s not in free:
                w = np.minimum(w, np.clip(dist / .005, 0, 1))
        off = N * (t / 2 * w)[..., None]
        XX = self.X
        XX[g.ids] = X + off
        lo = self.add(X - off)
        lo = np.where(w <= 0, g.ids, lo)
        q = g.Q[:, ::-1] * [-1, 1]
        self.grid(name + "/under", None, q, g.island + "/under" if under == "same" else under, g.region, tag, ids=lo[:, ::-1])
        # outward direction in the cloth at every border point
        d = np.zeros((R, C, 3))
        d[:, 0] += geom.normalize(X[:, 0] - X[:, 1]) if "left" in free else 0
        d[:, -1] += geom.normalize(X[:, -1] - X[:, -2]) if "right" in free else 0
        d[0] += geom.normalize(X[0] - X[1]) if "bottom" in free else 0
        d[-1] += geom.normalize(X[-1] - X[-2]) if "top" in free else 0
        e = X + d * (t * round_ * w)[..., None]
        rim = np.full((R, C), -1)
        on = np.zeros((R, C), bool)
        for s in free:
            border(on, s)[...] = True
        rim[on] = self.add(e[on])
        dq = np.zeros((R, C, 2))
        un = lambda a: a / np.maximum(np.linalg.norm(a, axis=-1), 1e-9)[..., None]
        dq[:, 0] += un(g.Q[:, 0] - g.Q[:, 1]) if "left" in free else 0
        dq[:, -1] += un(g.Q[:, -1] - g.Q[:, -2]) if "right" in free else 0
        dq[0] += un(g.Q[0] - g.Q[1]) if "bottom" in free else 0
        dq[-1] += un(g.Q[-1] - g.Q[-2]) if "top" in free else 0
        for s in free:
            I = np.stack([border(g.ids, s), border(rim, s), border(lo, s)])
            q0, qd = border(g.Q, s), border(dq, s)
            self.grid(f"{name}/rim_{s}", None, np.stack([q0, q0 + qd * t * .8, q0 + qd * t * 1.6]), g.island, g.region, tag, ids=I)
        self.follow(np.concatenate([lo.ravel(), rim[rim >= 0]]), g.ids)
        g.meta.clear()
        return g

    def patch(self, name, parent, q, t=None, puff=0.0, region=None, mouth=None, island=None, fold=.016, smooth=3, sink=.0004, lift=None, mouth_open=0.0):
        """Lay a piece of cloth on a panel: patch pocket, flap, label, yoke, elbow patch. q (rows, columns, 2) places on the table of the parent.
        mouth: the side that stays open (it gets a folded edge). puff: how far the middle stands off."""
        q = np.asarray(q, float)
        t = t or 1.6 * self.t
        X, N = self.spot(parent, q)
        for _ in range(smooth):
            Y = X.copy()
            Y[1:-1, 1:-1] = .5 * X[1:-1, 1:-1] + .125 * (X[:-2, 1:-1] + X[2:, 1:-1] + X[1:-1, :-2] + X[1:-1, 2:])
            dn = np.maximum(((Y - X) * N).sum(-1), 0)  # never into the panel
            X = X + N * dn[..., None]
        R, C = q.shape[:2]
        u, v = np.linspace(0, 1, C)[None], np.linspace(0, 1, R)[:, None]
        h = np.full((R, C), t if lift is None else lift)
        if puff or mouth_open:
            along_u, along_v = np.sin(np.pi * u) ** .8, np.sin(np.pi * v) ** .8
            if mouth in ("top", "bottom"):
                k = v if mouth == "top" else 1 - v
                h = h + puff * along_u * np.clip(np.sin(np.pi * np.clip(k * .62 + .0, 0, 1)), 0, 1) + mouth_open * along_u * k ** 3
            elif mouth in ("left", "right"):
                k = u if mouth == "right" else 1 - u
                h = h + puff * along_v * np.clip(np.sin(np.pi * np.clip(k * .62, 0, 1)), 0, 1) + mouth_open * along_v * k ** 3
            else:
                h = h + puff * along_u * along_v
        Z = X + N * h[..., None]
        ids = self.add(Z)
        region = region or self.grids[parent].region
        g = self.grid(name, None, q, island or name, region, "outer", ids=ids)
        ids, Qg = ids, q
        flat = lambda s: (border(ids, s), border(Z, s), border(X, s), border(N, s), border(h, s), border(q, s))
        inner = {"bottom": (1, slice(None)), "top": (-2, slice(None)), "left": (slice(None), 1), "right": (slice(None), -2)}
        for s in SIDES:
            i, z, x, n, hh, q0 = flat(s)
            d = geom.normalize(x - X[inner[s]])
            for e, (a, b) in ((0, {"bottom": ("left", "right"), "top": ("left", "right"), "left": ("bottom", "top"), "right": ("bottom", "top")}[s]),):
                # corners look outwards on both sides
                for end, o in ((0, a), (-1, b)):
                    x2 = border(X, o)
                    k = {"bottom": 0, "top": -1, "left": 0, "right": -1}[s]
                    d[end] = d[end] + geom.normalize(x2[k] - X[inner[o]][k])
            q1 = q[inner[s]]
            dq = (q0 - q1) / np.maximum(np.linalg.norm(q0 - q1, axis=1), 1e-9)[:, None]
            if s == mouth:
                r = t * .5
                rows = [z - n * r + r * (n * np.cos(a) + d * np.sin(a)) for a in np.radians([60, 120, 180])]
                dist = [r * np.radians(a) for a in (60, 120, 180)]
                step = np.linalg.norm(q0 - q1, axis=1).mean()
                for k in range(1, max(2, int(round(fold / step)) + 1)):
                    j = {"bottom": (min(k, R - 1), slice(None)), "top": (max(-1 - k, -R), slice(None)), "left": (slice(None), min(k, C - 1)), "right": (slice(None), max(-1 - k, -C))}[s]
                    rows.append(Z[j] - N[j] * t)
                    dist.append(r * np.pi + k * step)
            else:
                rows = [x + n * (hh * .62)[:, None] + d * (hh * .42)[:, None], x - n * sink + d * (hh * .34)[:, None]]
                dist = [t * .6, t * 1.5]
            new = self.add(np.stack(rows))
            self.grid(f"{name}/rim_{s}", None, np.stack([q0] + [q0 + dq * k for k in dist]), g.island, region, "inner" if s == mouth else "outer", ids=np.vstack([i[None], new]))
        self.follow(np.arange(ids.min(), self.n), self.grids[parent].ids)
        g.meta["poly"] = np.concatenate([q[0], q[1:, -1], q[-1, ::-1][1:], q[::-1, 0][1:-1]])
        return g

    def lip(self, name, parent, curve, width=.012, lift=.0016, side=1, tail=.00015, fold=.006, island=None, step=.004, across=(0, .0016, .0045, .008)):
        """A folded edge lying on a panel along a curve on its table: opening of a pocket, fly, lapped seam. The cloth stands `lift` high at the curve and is one with the panel
        after `width`. side: +1 the cloth lies left of the direction of the curve, -1 right of it."""
        c = np.asarray(curve, float)
        c = resample(c, max(4, int(arc(c)[-1] / step)))
        tg = np.gradient(c, axis=0)
        tg /= np.linalg.norm(tg, axis=1)[:, None]
        n2 = side * np.stack([-tg[:, 1], tg[:, 0]], 1)
        w = np.array([a for a in across if a < width * .9] + [width])
        q = c[None] + n2[None] * w[:, None, None]
        X, N = self.spot(parent, q)
        h = tail + (lift - tail) * (1 - ease_curve(w / width))
        Z = X + N * h[:, None, None]
        d = geom.normalize(X[0] - X[1])
        r = lift * .5
        rows = [Z[0] - N[0] * r + r * (N[0] * np.cos(a) + d * np.sin(a)) for a in np.radians([60, 120, 175])]
        dist = [r * a for a in np.radians([60, 120, 175])]
        x2, n_ = self.spot(parent, c + n2 * fold)
        rows.append(x2 + n_ * tail * 1.2)
        dist.append(r * np.pi + fold)
        isl = island or self.grids[parent].island
        g = self.grid(name, Z, q, isl, self.grids[parent].region)
        low = g.ids[0] if np.allclose(g.Q[0], q[0]) else g.ids[-1]
        self.grid(name + "/fold", None, np.stack([c] + [c - n2 * k for k in dist]), name + "/fold", self.grids[parent].region, "inner", ids=np.vstack([low[None], self.add(np.stack(rows))]))
        self.follow(np.arange(g.ids.min(), self.n), self.grids[parent].ids)
        return g

    # ---- solid parts
    def solid(self, chart, V, F, uv, uvF, region, tag="solid"):
        """A solid part. Parts with the same chart name share one piece of the uv map (uv in metres)."""
        while chart in self.charts and len(self.charts[chart][1]) != len(uvF):  # another shape with the same name gets its own piece
            chart += "+"
        if chart not in self.charts:
            self.charts[chart] = np.asarray(uv, float), np.asarray(uvF), region
        self.solids.append((chart, self.add(V)[np.asarray(F)], region, tag))

    def strap(self, chart, path, normals, width, t, region="main", close=True, ends=.0006):
        """A flat strip of cloth along a path in space (belt loop, tab): closed all round."""
        P, N = np.asarray(path, float), geom.normalize(np.asarray(normals, float))
        T = geom.normalize(np.gradient(P, axis=0))
        N = geom.normalize(N - T * np.einsum("ij,ij->i", N, T)[:, None])
        B = np.cross(N, T)
        w, r = width / 2, t * .35
        sec = np.array([(-w, .0), (-w - r * .3, t * .5), (-w + r, t), (-w * .4, t), (w * .4, t), (w - r, t), (w + r * .3, t * .5), (w, .0), (0, 0)])
        V = (P[:, None] + B[:, None] * sec[None, :, :1] + N[:, None] * sec[None, :, 1:]).reshape(-1, 3)
        k, m = len(sec), len(P)
        i = np.arange(m - 1)[:, None] * k + np.arange(k)[None]
        j = np.arange(m - 1)[:, None] * k + (np.arange(k)[None] + 1) % k
        F = np.stack([i, i + k, j + k, j], -1).reshape(-1, 4)
        caps = [[0, 1, 2, 8], [2, 3, 8, 8], [3, 4, 8, 8], [4, 5, 8, 8], [5, 6, 7, 8]]
        F = np.concatenate([F, np.array(caps), np.array(caps)[:, ::-1] + (m - 1) * k])
        a = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.vstack([sec, sec[:1]]), axis=0), axis=1))]
        l = arc(P)
        uv = np.stack(np.broadcast_arrays(a[None] - a[3] - (a[4] - a[3]) / 2, l[:, None]), -1).reshape(-1, 2)
        ii = np.arange(m - 1)[:, None] * (k + 1) + np.arange(k)[None]
        uF = np.stack([ii, ii + k + 1, ii + k + 2, ii + 1], -1).reshape(-1, 4)
        cu = np.array(caps)
        uF = np.concatenate([uF, cu, cu[:, ::-1] + (m - 1) * (k + 1)])
        # seen from outside: turn if needed
        q = V[F[:len(ii) * k]]
        n = np.cross(q[:, 2] - q[:, 0], q[:, 3] - q[:, 1])
        cen = np.repeat(P[:-1], k, 0) + np.repeat(N[:-1], k, 0) * t * .5
        if np.einsum("ij,ij->i", n, q.mean(1) - cen).mean() < 0:
            F, uF = F[:, ::-1], uF[:, ::-1]
            tri = F[:, 0] == F[:, 1]
            F[tri], uF[tri] = np.roll(F[tri], -1, 1), np.roll(uF[tri], -1, 1)
        ua = uv[uF]
        s = ((ua[:, 1, 0] - ua[:, 0, 0]) * (ua[:, 2, 1] - ua[:, 0, 1]) - (ua[:, 1, 1] - ua[:, 0, 1]) * (ua[:, 2, 0] - ua[:, 0, 0])).sum()
        if s < 0:
            uv = uv * [-1, 1]
        self.solid(chart, V, F, uv, uF, region, "strap")
        return dict(width=width, length=float(l[-1]), sign=-1 if s < 0 else 1)

    # ---- stitches
    def stitch(self, name, q, kind="top", shut=False):
        """A line of stitches on a grid (table coordinates) or on the chart of a solid part."""
        q = np.asarray(q, float)
        if shut:
            q = np.vstack([q, q[:1]])
        isl = self.grids[name].island if name in self.grids else name
        self.lines.append((isl, q, kind))

    def along(self, line, h, kind="top"):
        """Stitches parallel to a line of the garment, h metres inside it."""
        for s in self._segs(line)[0]:
            self.stitch(s.panel, self.inwards(s, [h])[2][0], kind)

    def around(self, name, d=.002, kind="top", sides=("bottom", "right", "left")):
        """Stitches along the edges of a laid-on piece."""
        g = self.grids[name]
        q = g.meta.get("poly")
        if q is None:
            Q = g.Q
            q = np.concatenate([Q[0], Q[1:, -1], Q[-1, ::-1][1:], Q[::-1, 0][1:-1]])
        if set(sides) == set(SIDES):
            self.stitch(name, inset(q, d), kind, True)
            return
        # left (top to bottom), bottom, right (bottom to top)
        Q = g.Q
        path = np.concatenate(([Q[::-1, 0]] if "left" in sides else []) + ([Q[0]] if "bottom" in sides else []) + ([Q[:, -1]] if "right" in sides else []) + ([Q[-1, ::-1]] if "top" in sides and "left" not in sides else []))
        path = path[np.r_[True, np.linalg.norm(np.diff(path, axis=0), axis=1) > 1e-7]]
        self.stitch(name, inset(path, d, False), kind)

    def seams(self, styles):
        """Lines for every seam of the garment. styles: seam kind -> list of (distance from the seam, stitch kind, side) with side 'a', 'b' or 'ab'; every seam also gets its groove."""
        for a, b, kind in self.G.seams:
            st = styles.get(kind, styles.get("plain", []))
            if st is None or kind == "hidden":
                continue
            for d, k, side in [(0.0, "groove", "ab")] + list(st):
                for s, nm in ((a, "a"), (b, "b")):
                    if nm in side:
                        for sg in ([s] if isinstance(s, Seg) else (self.G.lines[s][0] if isinstance(s, str) else s)):
                            q = self.inwards(sg, [d])[2][0] if d else self.G.inside(sg, 0)[1]
                            self.stitch(sg.panel, q, k)


def grid_normals(X):
    du, dv = np.gradient(X, axis=1), np.gradient(X, axis=0)
    return geom.normalize(np.cross(du, dv))
