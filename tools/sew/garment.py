"""Pattern pieces as grids of quads, sewn together point by point.

A panel is a grid of (rows + 1) x (columns + 1) points with two sets of coordinates: `Q`, metres on the cutting table (that is the size
the cloth wants to have, and later its uv), and a place in space to start from. Rows run up the garment, columns run so that
"column direction x row direction" points away from the body. Everything else (hems, stitches, pockets) speaks in these coordinates."""
from __future__ import annotations

import dataclasses

import numpy as np

from hm import geom

from . import cloth as cloth_


@dataclasses.dataclass
class Panel:
    name: str
    ids: np.ndarray  # (R+1, C+1) point numbers
    Q: np.ndarray  # (R+1, C+1, 2) metres on the table
    cloth: dict
    region: str = "main"
    keep: float = 0.0  # 0: flat cloth that only knows its pattern, 1: tailored, wants the size it was built with around the body
    form: float = 0.0  # 0: flat when at rest, 1: pressed into the shape it was built with (collars, lapels, pleats)
    su: np.ndarray | float = 1.0  # cloth is this much shorter across / along than the pattern (elastic, darts), per point or one number
    sv: np.ndarray | float = 1.0
    stiff: np.ndarray | float = 1.0  # bending, times the cloth's own
    mu: float = .35
    gap: float = .0025
    rank: object = 0  # who lies outside where panels overlap: a number, or (x, width, number): that number only within `width` of the table place x, else 0
    thick: float = .002
    crumple: float = 1.0
    flip: bool = False  # the outside of the cloth faces the body (lapels, turned back cuffs)
    layers: int = 1  # 2: double cloth (neckbands, cuffs), gets a rolled edge
    meta: dict = dataclasses.field(default_factory=dict)


@dataclasses.dataclass(frozen=True)
class Seg:
    """Part of the outline of a panel. side: bottom top left right (or a row/column number with 'row'/'col'), from point a to point b (-1 = last)."""

    panel: str
    side: str
    a: int = 0
    b: int = -1
    at: int = 0


def _grid(v, shape):
    return np.broadcast_to(np.asarray(v, float), shape) if np.ndim(v) == 0 else np.asarray(v, float)


def _split(A, smooth):
    """Twice as many rows and columns. smooth: through a cubic, else straight."""
    A = np.asarray(A, float)
    for ax in (0, 1):
        B = np.moveaxis(A, ax, 0)
        mid = .5 * (B[1:] + B[:-1])
        if smooth and len(B) > 3:
            e = np.concatenate([2 * B[:1] - B[1:2], B, 2 * B[-1:] - B[-2:-1]])
            mid = (9 * (e[1:-2] + e[2:-1]) - e[:-3] - e[3:]) / 16
        out = np.empty((2 * len(B) - 1,) + B.shape[1:])
        out[::2], out[1::2] = B, mid
        A = np.moveaxis(out, 0, ax)
    return A


class Garment:
    def __init__(self, who):
        self.who, self.level = who, 0
        self.X = np.zeros((0, 3))  # where the points are
        self.X0 = None  # the shape it was built with
        self.panels: dict[str, Panel] = {}
        self.lines: dict[str, tuple] = {}  # name -> (list of Seg, closed)
        self.seams: list = []  # (Seg, Seg, kind)
        self.glue: list = []  # (panel a, points on its table, panel b, points on its table, distance)
        self.hinges: list = []  # seams that fold freely (Seg, list of Seg or line): the edge of a collar, a cuff that is turned up
        self.pins: list = []  # panels or lines whose points stay where they were built (waistbands), or (panel, height on its table): everything above
        self.notes: dict = {}

    # ---- building
    def panel(self, name, X, Q, cloth, **kw) -> Panel:
        X, Q = np.asarray(X, float), np.asarray(Q, float)
        assert X.shape[:2] == Q.shape[:2], (name, X.shape, Q.shape)
        ids = np.arange(len(self.X), len(self.X) + X[..., 0].size).reshape(X.shape[:2])
        self.X = np.vstack([self.X, X.reshape(-1, 3)])
        c = dict(cloth_.CLOTH[cloth]) if isinstance(cloth, str) else dict(cloth)
        p = self.panels[name] = Panel(name, ids, Q, c, **kw)
        return p

    def ids(self, line):
        """Point numbers along a Seg, a list of them or a named line."""
        if isinstance(line, str):
            line = self.lines[line][0]
        if isinstance(line, Seg):
            return self._seg(line)
        parts = [self._seg(s) for s in line]
        out = [parts[0]]
        for q in parts[1:]:
            out.append(q[1:] if q[0] == out[-1][-1] else q)
        return np.concatenate(out)

    def _where(self, s: Seg):
        """Row and column numbers of a Seg at the present fineness, and the step that leads inwards."""
        g, k = self.panels[s.panel].ids, 2 ** self.level
        R, C = g.shape[0] - 1, g.shape[1] - 1
        upright = s.side in ("left", "right", "col")
        n = R if upright else C
        a, b = (n if s.a < 0 else s.a * k), (n if s.b < 0 else s.b * k)
        t = np.arange(a, b + 1) if b >= a else np.arange(a, b - 1, -1)
        at = {"bottom": 0, "top": R, "left": 0, "right": C}.get(s.side, s.at * k)
        inw = {"bottom": (1, 0), "top": (-1, 0), "left": (0, 1), "right": (0, -1), "row": (1, 0), "col": (0, 1)}[s.side]
        return (t, np.full(len(t), at), inw) if upright else (np.full(len(t), at), t, inw)

    def _seg(self, s):
        r, c, _ = self._where(s)
        return self.panels[s.panel].ids[r, c]

    def inside(self, s: Seg, k):
        """Points k steps inwards from a Seg, and their places on the table."""
        r, c, (i, j) = self._where(s)
        p = self.panels[s.panel]
        r, c = np.clip(r + i * k, 0, p.ids.shape[0] - 1), np.clip(c + j * k, 0, p.ids.shape[1] - 1)
        return p.ids[r, c], p.Q[r, c]

    def sew(self, a, b, kind="plain"):
        """Join two equally long runs of points. They become one line of points."""
        A, B = self.ids(a), self.ids(b)
        assert len(A) == len(B), f"seam {a} {len(A)} points, {b} {len(B)} points"
        self.weld(A, B)
        self.seams.append((a, b, kind))

    def weld(self, A, B):
        import scipy.sparse as sp

        n = len(self.X)
        _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(A)), (A, B)), shape=(n, n)), directed=False)
        cnt = np.bincount(lab)
        X = np.stack([np.bincount(lab, self.X[:, d]) / cnt for d in range(3)], 1)
        first = np.full(len(cnt), n)
        np.minimum.at(first, lab, np.arange(n))
        order = np.argsort(first)
        new = np.empty(len(cnt), int)
        new[order] = np.arange(len(cnt))
        self.X = X[order]
        for p in self.panels.values():
            p.ids = new[lab[p.ids]]

    # ---- finer
    def refine(self):
        """Every quad becomes four. Old points keep their numbers, so coarser versions stay available."""
        n0 = len(self.X)
        X0 = self.X0
        pairs = [np.stack([p.ids[:, :-1].ravel(), p.ids[:, 1:].ravel()], 1) for p in self.panels.values()] + [np.stack([p.ids[:-1].ravel(), p.ids[1:].ravel()], 1) for p in self.panels.values()]
        key = np.concatenate([np.sort(q, 1) for q in pairs]).astype(np.int64)
        key = key[:, 0] * n0 + key[:, 1]
        u = np.unique(key)
        nxt = n0 + len(u)
        num = lambda a, b: n0 + np.searchsorted(u, np.minimum(a, b).astype(np.int64) * n0 + np.maximum(a, b))
        new = {}
        for k, p in self.panels.items():
            R, C = p.ids.shape
            g = np.empty((2 * R - 1, 2 * C - 1), int)
            g[::2, ::2] = p.ids
            g[::2, 1::2] = num(p.ids[:, :-1], p.ids[:, 1:])
            g[1::2, ::2] = num(p.ids[:-1], p.ids[1:])
            m = (R - 1) * (C - 1)
            g[1::2, 1::2] = np.arange(nxt, nxt + m).reshape(R - 1, C - 1)
            nxt += m
            new[k] = g
        outs = []
        for S in (self.X, X0):
            if S is None:
                outs.append(None)
                continue
            acc, cnt = np.zeros((nxt, 3)), np.zeros(nxt)
            for k, p in self.panels.items():
                Y = _split(S[p.ids], True)
                np.add.at(acc, new[k].ravel(), Y.reshape(-1, 3))
                np.add.at(cnt, new[k].ravel(), 1)
            Y = acc / np.maximum(cnt, 1)[:, None]
            Y[:n0] = S
            outs.append(Y)
        self.X, self.X0 = outs
        for k, p in self.panels.items():
            p.ids, p.Q = new[k], _split(p.Q, False)
            for a in ("su", "sv", "stiff"):
                v = getattr(p, a)
                if np.ndim(v):
                    setattr(p, a, _split(v, False))
        self.level += 1
        return self

    def rebase(self):
        """Makes the present fineness the coarsest one, so that new panels can be sewn to a garment that was refined already."""
        k = 2 ** self.level
        up = lambda s: dataclasses.replace(s, a=s.a * k if s.a > 0 else s.a, b=s.b * k if s.b > 0 else s.b, at=s.at * k)
        self.lines = {n: ([up(x) for x in v[0]], *v[1:]) for n, v in self.lines.items()}
        self.seams = [tuple(up(x) if isinstance(x, Seg) else ([up(y) if isinstance(y, Seg) else y for y in x] if isinstance(x, (list, tuple)) else x) for x in v) for v in self.seams]
        self.hinges = [tuple(up(x) if isinstance(x, Seg) else x for x in v) if isinstance(v, tuple) else (up(v) if isinstance(v, Seg) else v) for v in self.hinges]
        for n in ("C", "R1", "R2", "ns", "nn", "ne"):
            self.notes["trunk"][n] *= k
        self.level, self.X0 = 0, None
        return self

    # ---- numbers
    def faces(self, names=None):
        """All quads: F, table coordinates per panel point, their quads, panel number per quad."""
        F, UV, UF, tag, k = [], [], [], [], 0
        for n, (name, p) in enumerate(self.panels.items()):
            if names is not None and name not in names:
                continue
            g = p.ids
            q = np.stack([g[:-1, :-1], g[:-1, 1:], g[1:, 1:], g[1:, :-1]], -1).reshape(-1, 4)
            h = np.arange(g.size).reshape(g.shape) + k
            t = np.stack([h[:-1, :-1], h[:-1, 1:], h[1:, 1:], h[1:, :-1]], -1).reshape(-1, 4)
            F.append(q), UV.append(p.Q.reshape(-1, 2)), UF.append(t), tag.append(np.full(len(q), n))
            k += g.size
        return np.concatenate(F), np.concatenate(UV), np.concatenate(UF), np.concatenate(tag)

    def normals(self, X=None):
        return geom.vertex_normals(self.X if X is None else X, self.faces()[0])

    def springs(self, seed=0) -> cloth_.Springs:
        X0 = self.X if self.X0 is None else self.X0
        n = len(self.X)
        F = self.faces()[0]
        N0 = geom.vertex_normals(X0, F)
        mass, E, Er, Ek, S, Sr, Sk, B, Bl, Bw, Bk, K0 = np.zeros(n), [], [], [], [], [], [], [], [], [], [], []
        gap, mu, rank, face, thick, cnt = np.zeros(n), np.zeros(n), np.full(n, -99000), np.ones(n), np.zeros(n), np.zeros(n)
        rims = []  # neighbour of every rim point, for bending across seams
        for num, p in enumerate(self.panels.values()):
            g, c, sh = p.ids, p.cloth, p.ids.shape
            su, sv, st = _grid(p.su, sh), _grid(p.sv, sh), _grid(p.stiff, sh)
            Y = X0[g]
            ln = lambda A, ax: np.linalg.norm(np.diff(A, axis=ax), axis=2)
            mix = lambda ax: (1 - p.keep) * ln(p.Q, ax) + p.keep * ln(Y, ax)
            qu, qv = mix(1), mix(0)
            du, dv = qu * .5 * (su[:, 1:] + su[:, :-1]), qv * .5 * (sv[1:] + sv[:-1])
            du, dv = np.maximum(du, 1e-4), np.maximum(dv, 1e-4)
            # strip width that belongs to every line of points
            hv, hu = np.zeros(sh), np.zeros(sh)
            hv[:-1] += dv / 2
            hv[1:] += dv / 2
            hu[:, :-1] += du / 2
            hu[:, 1:] += du / 2
            A = .25 * (qu[:-1] + qu[1:]) * (qv[:, :-1] + qv[:, 1:]) * c["weight"]
            for r, s in ((slice(None, -1), slice(None, -1)), (slice(None, -1), slice(1, None)), (slice(1, None), slice(None, -1)), (slice(1, None), slice(1, None))):
                np.add.at(mass, g[r, s].ravel(), A.ravel() / 4)
            E.append(np.stack([g[:, :-1], g[:, 1:]], -1).reshape(-1, 2)), Er.append(du.ravel())
            Ek.append((c["stretch"][0] * .5 * (hv[:, :-1] + hv[:, 1:]) / du).ravel())
            E.append(np.stack([g[:-1], g[1:]], -1).reshape(-1, 2)), Er.append(dv.ravel())
            Ek.append((c["stretch"][1] * .5 * (hu[:-1] + hu[1:]) / dv).ravel())
            # bias: diagonals from the four sides and the angle on the table
            e1 = .5 * (np.diff(p.Q, axis=1)[:-1] + np.diff(p.Q, axis=1)[1:])
            e2 = .5 * (np.diff(p.Q, axis=0)[:, :-1] + np.diff(p.Q, axis=0)[:, 1:])
            if p.keep:
                f1 = .5 * (np.diff(Y, axis=1)[:-1] + np.diff(Y, axis=1)[1:])
                f2 = .5 * (np.diff(Y, axis=0)[:, :-1] + np.diff(Y, axis=0)[:, 1:])
            cs = (e1 * e2).sum(-1) / np.maximum(np.linalg.norm(e1, axis=-1) * np.linalg.norm(e2, axis=-1), 1e-12)
            if p.keep:
                cs = (1 - p.keep) * cs + p.keep * (f1 * f2).sum(-1) / np.maximum(np.linalg.norm(f1, axis=-1) * np.linalg.norm(f2, axis=-1), 1e-12)
            a, b = .5 * (du[:-1] + du[1:]), .5 * (dv[:, :-1] + dv[:, 1:])
            for sg, i, j in ((1, g[:-1, :-1], g[1:, 1:]), (-1, g[:-1, 1:], g[1:, :-1])):
                S.append(np.stack([i, j], -1).reshape(-1, 2)), Sr.append(np.sqrt(np.maximum(a * a + b * b + 2 * sg * a * b * cs, 1e-9)).ravel())
                Sk.append(np.full(i.size, float(c["bias"])))
            # bending along rows and columns
            bend = np.broadcast_to(np.asarray(c["bend"], float), (2,))
            for ax in (1, 0):
                G_, L, W = (g, du, hv) if ax == 1 else (g.T, dv.T, hu.T)
                sT, QT = (st, p.Q) if ax == 1 else (st.T, p.Q.transpose(1, 0, 2))
                if G_.shape[1] < 3:
                    continue
                t = np.stack([G_[:, :-2], G_[:, 1:-1], G_[:, 2:]], -1).reshape(-1, 3)
                l = np.stack([L[:, :-1], L[:, 1:]], -1).reshape(-1, 2)
                B.append(t), Bl.append(l), Bw.append(W[:, 1:-1].ravel()), Bk.append(bend[1 - ax] * sT[:, 1:-1].ravel())
                k = cloth_.crumple(QT[:, 1:-1].reshape(-1, 2), c["crumple"] * p.crumple, seed + 7 * num + ax)
                if p.form:
                    k = k + p.form * _curve(X0, N0, t, l)
                K0.append(k)
            np.add.at(gap, g.ravel(), p.gap), np.add.at(mu, g.ravel(), p.mu), np.add.at(thick, g.ravel(), p.thick), np.add.at(cnt, g.ravel(), 1)
            rk = np.full(sh, p.rank) if np.ndim(p.rank) == 0 else np.where(np.abs(p.Q[..., 0] - p.rank[0]) < p.rank[1], p.rank[2], 0)
            rk = np.round(rk).astype(int) * 1000 + (0 if np.ndim(p.rank) == 0 else 1 + list(self.panels).index(p.name))
            better = rank[g] < rk
            rank[g[better]], face[g[better]] = rk[better], -1 if p.flip else 1
            q = lambda v, sl: v[sl].ravel()
            for sl, s2, L in (((0, slice(None)), (1, slice(None)), dv[0]), ((-1, slice(None)), (-2, slice(None)), dv[-1]), ((slice(None), 0), (slice(None), 1), du[:, 0]), ((slice(None), -1), (slice(None), -2), du[:, -1])):
                w = hu[sl] if sl[1] == slice(None) else hv[sl]
                rims.append(np.stack([g[sl], g[s2], np.full(len(g[sl]), num)], 1).astype(float)), rims[-1] is None
                rims[-1] = np.c_[rims[-1], L, w, bend.mean() * st[sl], np.full(len(L), p.form)]
        R = np.concatenate(rims)
        o = np.argsort(R[:, 0], kind="stable")
        R = R[o]
        first = np.searchsorted(R[:, 0], np.arange(n))
        num = np.bincount(R[:, 0].astype(int), minlength=n)
        two = np.nonzero(num == 2)[0]
        a, b = R[first[two]], R[first[two] + 1]
        k = a[:, 1] != b[:, 1]
        for q in self.hinges:
            k &= ~np.isin(two, self.ids(q))
        a, b, two = a[k], b[k], two[k]
        t = np.stack([a[:, 1], two, b[:, 1]], 1).astype(int)
        l = np.stack([a[:, 3], b[:, 3]], 1)
        B.append(t), Bl.append(l), Bw.append(np.minimum(a[:, 4], b[:, 4])), Bk.append(1.5 * .5 * (a[:, 5] + b[:, 5]))
        fm = np.maximum(a[:, 6], b[:, 6])
        K0.append(np.where(fm > 0, fm * _curve(X0, N0, t, l), 0) if (fm > 0).any() else np.zeros(len(t)))
        cat = np.concatenate
        gl = self._glue(F)
        cnt = np.maximum(cnt, 1)
        pin = np.zeros(n, bool)
        for q in self.pins:
            if isinstance(q, tuple):
                p = self.panels[q[0]]
                pin[p.ids[p.Q[..., 1] > q[1]]] = True
            else:
                pin[self.panels[q].ids if q in self.panels else self.ids(q)] = True
        return cloth_.Springs(F, mass, cat(E), cat(Er), cat(Ek), cat(S), cat(Sr), cat(Sk), cat(B), cat(Bl), cat(Bw), np.maximum(cat(Bk), 1e-9), cat(K0), gap / cnt, mu / cnt, rank, face, thick / cnt, gl, pin if pin.any() else None)

    def _glue(self, F):
        if not self.glue:
            return None
        V, T, W, H = [], [], [], []
        for pa, qa, pb, qb, d in self.glue:
            A, B = self.panels[pa], self.panels[pb]
            i = np.unique(np.linalg.norm(A.Q.reshape(-1, 1, 2) - np.atleast_2d(qa)[None], axis=2).argmin(0), return_index=True)
            k = i[1]
            v = A.ids.ravel()[i[0]]
            # the spot of the other panel that matches this very point
            off = A.Q.reshape(-1, 2)[i[0]] - np.atleast_2d(qa)[k]
            tri, w = locate(B, np.atleast_2d(qb)[k] + off)
            V.append(v), T.append(tri), W.append(w), H.append(np.full(len(v), d))
        return np.column_stack([np.concatenate(V), np.concatenate(T)]), np.concatenate(W), np.concatenate(H)

    # ---- after sewing
    def ready(self):
        """Remember the built shape: call when all panels are sewn, before the cloth moves."""
        self.X0 = self.X.copy()
        return self


def _curve(X, N, t, l):
    a, b, c = X[t[:, 0]], X[t[:, 1]], X[t[:, 2]]
    L = (a - b) / l[:, :1] + (c - b) / l[:, 1:]
    return -np.einsum("ij,ij->i", L, N[t[:, 1]]) / (l.sum(1) / 2)


def locate(p: Panel, q):
    """Triangle (three point numbers) and weights of places on the cutting table."""
    from scipy.spatial import cKDTree

    q = np.atleast_2d(np.asarray(q, float))
    r, c, w = locate_cell(p, q)
    g = p.ids
    a, b, d, e = g[r, c], g[r, c + 1], g[r + 1, c + 1], g[r + 1, c]
    low = w[:, 0] >= w[:, 1]
    s, t = w[:, 0], w[:, 1]
    tri = np.where(low[:, None], np.stack([a, b, d], 1), np.stack([a, d, e], 1))
    bar = np.where(low[:, None], np.stack([1 - s, s - t, t], 1), np.stack([1 - t, s, t - s], 1))
    return tri, bar


def locate_cell(p: Panel, q, rounds=6):
    """Cell (row, column) and the place inside it (0..1, 0..1) for places on the table. Points outside use the nearest cell."""
    from scipy.spatial import cKDTree

    Q = p.Q
    R, C = Q.shape[0] - 1, Q.shape[1] - 1
    mid = .25 * (Q[:-1, :-1] + Q[1:, :-1] + Q[:-1, 1:] + Q[1:, 1:])
    if "tree" not in p.meta or p.meta["tree"][0] != Q.shape:
        p.meta["tree"] = Q.shape, cKDTree(mid.reshape(-1, 2))
    _, j = p.meta["tree"][1].query(q)
    r, c = j // C, j % C
    st = np.full((len(q), 2), .5)
    for it in range(rounds * 3):
        a, b, d, e = Q[r, c], Q[r, c + 1], Q[r + 1, c + 1], Q[r + 1, c]
        for _ in range(4):
            s, t = st[:, :1], st[:, 1:]
            P = a * (1 - s) * (1 - t) + b * s * (1 - t) + d * s * t + e * (1 - s) * t - q
            Ds, Dt = (b - a) * (1 - t) + (d - e) * t, (e - a) * (1 - s) + (d - b) * s
            det = Ds[:, 0] * Dt[:, 1] - Ds[:, 1] * Dt[:, 0]
            det = np.where(np.abs(det) < 1e-12, 1e-12, det)
            st = st - np.stack([(P[:, 0] * Dt[:, 1] - P[:, 1] * Dt[:, 0]) / det, (Ds[:, 0] * P[:, 1] - Ds[:, 1] * P[:, 0]) / det], 1)
            st = np.clip(st, -3, 4)
        dc, dr = np.floor(st[:, 0] + (st[:, 0] == 1) * -1e-9).astype(int), np.floor(st[:, 1] + (st[:, 1] == 1) * -1e-9).astype(int)
        nc, nr = np.clip(c + np.clip(dc, -2, 2), 0, C - 1), np.clip(r + np.clip(dr, -2, 2), 0, R - 1)
        if (nc == c).all() and (nr == r).all():
            break
        st = np.where(((nc != c) | (nr != r))[:, None], .5, st)
        r, c = nr, nc
    return r, c, np.clip(st, -.6, 1.6)
