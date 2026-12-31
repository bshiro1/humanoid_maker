"""The body as a tailor sees it: a fine sheet of skin, lines drawn on it, and clean cuts along those lines.

Lines are given in template coordinates (metres, see `Body.path`), so the same drawing works on every reference body. All distances
(hem widths, offsets) are measured on the reference body itself.
"""
from __future__ import annotations

import functools
import pathlib
import sys

import numba as nb
import numpy as np
import scipy.sparse as sp
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

ROOT = pathlib.Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
from hm import geom, model  # noqa: E402
from hm.outfit import fit, library  # noqa: E402

FINGERS = ("thumb", "index", "middle", "ring", "pinky")
TORSO_Z = ([.60, .80, .90, 1.0, 1.1, 1.2, 1.3, 1.4, 1.5], [.0, .003, .014, .039, .053, .038, .02, -.002, .0])  # middle of the trunk by height


def smoothstep(a, b, x):
    t = np.clip((np.asarray(x, float) - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


class Body:
    """One reference body (template, female or male) plus everything that is needed to draw on it."""

    def __init__(self, ref="template"):
        b = model.base()
        self.ref, self.b = ref, b
        self.P, self.Q = library.bodies()[ref].astype(np.float64), b.V.astype(np.float64)
        self.ids = b.faces_of("head", "body")  # base faces of the visible skin
        self.F = b.F[self.ids]
        self.N, self.NQ = geom.vertex_normals(self.P, self.F).astype(np.float64), geom.vertex_normals(self.Q, self.F).astype(np.float64)
        self.J = {n: b.joints[i].astype(np.float64) for i, n in enumerate(b.joint_names)}
        d = b.deform_names
        W = b.weights.tocsc()
        g = lambda f: np.asarray(W[:, [i for i, n in enumerate(d) if f(n)]].sum(1)).ravel()
        limb = lambda n, *k: any(x in n for x in k)
        self.w = {"arm": g(lambda n: limb(n, "_arm", "_elbow", "_hand")), "hand": g(lambda n: "_hand" in n), "leg": g(lambda n: limb(n, "_leg", "_knee", "_foot", "_toe")), "foot": g(lambda n: limb(n, "_foot", "_toe")),
                  "head": g(lambda n: n in ("head", "left_eye", "right_eye"))}
        for i, f in enumerate(FINGERS):
            self.w[f] = g(lambda n: f in n)
        self.weights = np.stack(list(self.w.values()), 1)  # (nv, 10)
        self.wnames = list(self.w)

    # ---- surfaces for ray casts on the template
    @functools.cached_property
    def surf(self):
        return geom.Surface(self.P, self.F)

    @functools.cached_property
    def tsurf(self):
        return geom.Surface(self.Q, self.F)

    @functools.lru_cache(maxsize=None)
    def part(self, name):
        a, h = self.w["arm"][self.F].mean(1), self.w["hand"][self.F].mean(1)
        x = self.Q[self.F][..., 0].mean(1)
        k = {"torso": a < .5, "leg": (a < .5) & (x > -.004), "arm": (a > .35) & (x > 0), "head": self.Q[self.F][..., 1].mean(1) > 1.38, "all": np.ones(len(self.F), bool)}[name]
        return geom.Surface(self.Q, self.F[k])

    # ---- cylinder coordinates on the template: (along, degrees)
    def axis(self, chart, u):
        """Origin on the axis of a limb and the two directions that stand for 0 and 90 degrees."""
        u = np.asarray(u, float)
        one = np.ones(u.shape + (1,))
        J = self.J
        if chart in ("torso", "head"):  # u = height; 0 front, 90 left side, 180 back
            z = np.interp(u, *TORSO_Z) if chart == "torso" else np.interp(u, [1.40, 1.47, 1.52, 1.58, 1.66, 1.72], [.0, .012, .03, .035, .02, .02])
            return np.stack([0 * u, u, z], -1), one * [0, 0, 1.0], one * [1.0, 0, 0]
        if chart == "leg":  # u = height; 0 front, 90 outside, 180 back, 270 inside
            y = [J["left_foot"][1], J["left_knee"][1], J["left_leg"][1]]
            at = lambda k: np.interp(u, y, [J["left_foot"][k], J["left_knee"][k], J["left_leg"][k]])
            return np.stack([at(0), u, at(2)], -1), one * [0, 0, 1.0], one * [1.0, 0, 0]
        if chart == "arm":  # u = 0 shoulder, 1 elbow, 2 wrist; 0 top / outside, 90 front, 180 underneath, 270 back
            a, e, h = J["left_arm"], J["left_elbow"], J["left_hand"]
            t = u[..., None]
            o = np.where(t < 1, a + (e - a) * t, e + (h - e) * (t - 1))
            d = geom.normalize(h - a)
            up = geom.normalize(np.array([0, 1.0, 0]) - d * d[1])
            return o, one * up, one * np.cross(d, up) * np.sign(np.cross(d, up)[2])
        if chart == "foot":  # u = z; 0 top, 90 outside, 180 sole
            x = np.interp(u, [-.11, -.05, .02, .10, .16], [.165, .168, .178, .195, .20])
            y = np.interp(u, [-.11, -.05, .02, .10, .16], [.035, .04, .035, .022, .018])
            return np.stack([x, y, u], -1), one * [0, 1.0, 0], one * [1.0, 0, 0]
        if chart in FINGERS:  # u = 0 knuckle .. 3 tip; 0 back of the finger, 180 palm side
            p = np.stack([J[f"left_hand_{chart}_{i}"] for i in range(1, 5)])
            if chart != "thumb":
                p = p[1:] if len(p) > 4 else p
            o = np.stack([np.interp(u, np.arange(4), p[:, k]) for k in range(3)], -1)
            i = np.clip(np.floor(u).astype(int), 0, 2)
            d = geom.normalize(p[i + 1] - p[i])
            back = geom.normalize(np.cross(self.J["left_hand_index_1"] - self.J["left_hand_pinky_1"], self.J["left_hand_middle_2"] - self.J["left_hand"]))
            back = back * np.sign(back[0])
            e0 = geom.normalize(back - d * (d @ back)[..., None])
            return o, e0, np.cross(d, e0)
        raise KeyError(chart)

    def chart(self, name, u, deg):
        """Template surface points at (along, degrees)."""
        u, deg = np.broadcast_arrays(np.asarray(u, float), np.radians(np.asarray(deg, float)))
        o, e0, e1 = self.axis(name, u)
        d = e0 * np.cos(deg)[..., None] + e1 * np.sin(deg)[..., None]
        S = self.part({"torso": "torso", "leg": "leg", "arm": "arm", "head": "head"}.get(name, "all"))
        if name == "head":  # from outside, so ears and nose do not matter much
            t, tri = S.raycast((o + d * .4).reshape(-1, 3), -d.reshape(-1, 3), 1e-4, .5)
            t = .4 - t
        else:
            t, tri = S.raycast(o.reshape(-1, 3), d.reshape(-1, 3), 1e-4, .4)
        p = (o + d * np.where(tri >= 0, t, np.nan).reshape(u.shape)[..., None])
        bad = np.isnan(p[..., 0])
        if bad.any():
            q = S.closest((o + d * .12)[bad])[3]
            p[bad] = q
        return p

    def near(self, pts, part="all"):
        return self.part(part).closest(np.atleast_2d(np.asarray(pts, float)))[3]

    def spot(self, *p):
        """One template point from a short note: ('f', x, y) seen from the front, ('b', x, y) back, ('t', x, z) top, ('s', y, z) from the left side, ('p', x, y, z) nearest, or (chart, along, degrees)."""
        k = p[0]
        if k in "fbt" and len(k) == 1:
            S = self.part("torso")
            o, d = {"f": ((p[1], p[2], 1), (0, 0, -1)), "b": ((p[1], p[2], -1), (0, 0, 1)), "t": ((p[1], 2.2, p[-1]), (0, -1, 0))}[k]
            t, tri = S.raycast(np.array([o], float), np.array([d], float), 1e-5, 3)
            if tri[0] < 0:
                return S.closest(np.array([[p[1], p[2], 0]], float))[3][0]
            return np.array(o, float) + np.array(d, float) * t[0]
        if k == "p":
            return self.near(p[1:])[0]
        if k == "s":  # seen from the left side: (height, depth)
            S = self.part("torso")
            t, tri = S.raycast(np.array([[1.0, p[1], p[2]]]), np.array([[-1.0, 0, 0]]), 1e-5, 1.2)
            return np.array([1.0 - t[0], p[1], p[2]]) if tri[0] >= 0 else S.closest(np.array([[.2, p[1], p[2]]]))[3][0]
        return self.chart(k, p[1], p[2]).reshape(3)

    # ---- drawing
    def path(self, chart, pts, closed=False, sym=False, step=.0025, smooth=True):
        """Template points of a curve through (along, degrees) notes on one limb.

        sym: only 0..180 degrees are given, the other half is mirrored (trunk and head)."""
        p = np.array(pts, float)
        if sym:
            m = p[(p[:, 1] > .5) & (p[:, 1] < 179.5)][::-1] * [1, -1] + [0, 360]
            p = np.concatenate([p, m])
            closed = True
        r = .12 if chart in ("torso", "head") else .06
        if closed:
            p = np.concatenate([p, p[:1] + [0, 360 * np.sign(p[-1, 1] - p[0, 1] + 1e-9)]])
        k = .26 if chart == "arm" else .03 if chart in FINGERS else 1.0
        d = np.hypot(np.diff(p[:, 0]) * k, np.radians(np.diff(p[:, 1])) * r)
        t = np.r_[0, np.cumsum(np.maximum(d, 1e-5))]
        n = max(8, int(t[-1] / step))
        s = np.linspace(0, t[-1], n + 1)[:-1] if closed else np.linspace(0, t[-1], n + 1)
        if smooth and len(p) > 2:
            if closed:
                ramp = np.outer(t / t[-1], p[-1] - p[0])
                q = CubicSpline(t, np.concatenate([(p - ramp)[:-1], (p - ramp)[:1]]), bc_type="periodic")(s) + np.outer(s / t[-1], p[-1] - p[0])
            else:
                q = CubicSpline(t, p, bc_type="natural")(s)
        else:
            q = PchipInterpolator(t, p)(s) if len(p) > 2 else p[0] + (p[-1] - p[0]) * (s / t[-1])[:, None]
        return self.chart(chart, q[:, 0], q[:, 1]), closed

    def through(self, spots, closed=False, step=.0025):
        """Template points of a smooth curve through notes as in `spot`, laid onto the skin."""
        p = np.array([self.spot(*s) for s in spots])
        if closed:
            p = np.concatenate([p, p[:1]])
        t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(p, axis=0), axis=1) ** .75)]
        L = np.linalg.norm(np.diff(p, axis=0), axis=1).sum()
        n = max(8, int(L / step))
        s = np.linspace(0, t[-1], n + 1)[:-1] if closed else np.linspace(0, t[-1], n + 1)
        q = CubicSpline(t, p, bc_type="periodic" if closed else "natural")(s) if len(p) > 2 else p[0] + (p[-1] - p[0]) * (s / t[-1])[:, None]
        far = self.spot_part(spots)
        return self.near(q, far), closed

    @staticmethod
    def spot_part(spots):
        return "torso" if all(s[0] in ("f", "b", "t", "s", "torso") for s in spots) else "all"

    def line(self, *curves, mirror=False, name="", surf=None):
        """A Line from curves made by `path` or `through`; mirror adds the same on the right side."""
        c = list(curves)
        if mirror:
            c += [(p[::-1] * [-1, 1, 1], k) for p, k in curves]  # walked backwards, so the kept side stays on the same hand
        return Line(self, c, name, surf=surf)


@functools.lru_cache(maxsize=None)
def body(ref="template"):
    return Body(ref)


def _smooth(p, closed, n):
    for _ in range(n):
        q = p.copy()
        if closed:
            q = .5 * p + .25 * (np.roll(p, 1, 0) + np.roll(p, -1, 0))
        elif len(p) > 2:
            q[1:-1] = .5 * p[1:-1] + .25 * (p[:-2] + p[2:])
        p = q
    return p


def resample(p, closed, step):
    q = np.concatenate([p, p[:1]]) if closed else p
    t = np.r_[0, np.cumsum(np.linalg.norm(np.diff(q, axis=0), axis=1))]
    keep = np.r_[True, np.diff(t) > 1e-9]
    q, t = q[keep], t[keep]
    n = max(4, int(round(t[-1] / step)))
    s = np.linspace(0, t[-1], n + 1)
    s = s[:-1] if closed else s
    return np.stack([np.interp(s, t, q[:, k]) for k in range(3)], 1)


class Line:
    """Curves on the skin of the reference body with signed distance, position along the curve and the direction across it."""

    def __init__(self, body, curves, name="", step=.001, raw=False, surf=None):
        self.body, self.name = body, name
        P, N, T, S, E, self.loops, k = [], [], [], [], [], [], 0
        for pts, closed in curves:
            if raw:  # already on the reference body
                r = np.asarray(pts, float)
            else:
                tri, bary, _, _ = body.tsurf.closest(pts)
                r = np.einsum("nk,nkd->nd", bary, body.P[body.tsurf.T[tri]])
            if surf is not None:  # drawn on a wrap instead of on the skin
                r = surf[0].closest(r)[3]
            r = resample(_smooth(r, closed, 6), closed, .002)
            r = resample(_smooth(r, closed, 10), closed, step)
            on, on_n = surf or (body.surf, body.N)
            tri, bary, _, r = on.closest(r)
            n = geom.normalize(np.einsum("nk,nkd->nd", bary, on_n[on.T[tri]]))
            t = np.roll(r, -2, 0) - np.roll(r, 2, 0)
            if not closed:
                t[:2], t[-2:] = r[2] - r[0], r[-1] - r[-3]
            t = geom.normalize(t)
            d = np.linalg.norm(np.diff(np.concatenate([r, r[:1]]) if closed else r, axis=0), axis=1)
            s = np.r_[0, np.cumsum(d)][:len(r)]
            end = np.zeros(len(r), bool)
            if not closed:
                end[[0, -1]] = True
            P.append(r), N.append(n), T.append(t), S.append(s), E.append(end)
            self.loops.append((k, k + len(r), closed, float(d.sum())))
            k += len(r)
        self.P, self.N, self.T, self.S, self.end = (np.concatenate(x) for x in (P, N, T, S, E))
        self.B = geom.normalize(np.cross(self.N, self.T))  # across the line, in the skin
        self.closed = all(c[1] for c in curves)
        self.sign = np.ones(len(self.P))  # per sample, flipped so that B points to the kept side
        self.tree = cKDTree(self.P)

    def frame(self, X):
        """Nearest sample of every point: (distance, sample index)."""
        return self.tree.query(X, workers=4)

    def sd(self, X, F=None, seed=None):
        """Signed distance (positive on the side of `seed`), and where it is valid (open lines end somewhere)."""
        d, i = self.frame(X)
        s = np.where(np.einsum("nd,nd->n", X - self.P[i], self.B[i]) * self.sign[i] >= 0, 1.0, -1.0)
        ok = ~self.end[i] & (d < .03) if not self.closed else np.ones(len(X), bool)
        if self.closed and F is not None:
            far = d > .007
            e, _ = geom.unique_edges(F)
            e = e[far[e].all(1)]
            _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(X), len(X))), directed=False)
            w = np.where(far & (d < .013), s, 0) + 1e-3 * np.where(far, s, 0) / (1 + 1e3 * d)
            v = np.bincount(lab, w)
            s = np.where(far, np.where(v[lab] >= 0, 1.0, -1.0), s)
            if seed is not None:
                j = int(np.argmin(((X - seed) ** 2).sum(1)))
                if s[j] < 0:
                    s = -s
        return d * s, ok

    def orient(self, X, sd):
        """Make B point to the positive side, using known signed distances."""
        d, i = self.frame(X)
        m = (d < .008) & (d > .0008)
        v = np.zeros(len(self.P))
        np.add.at(v, i[m], np.sign(np.einsum("nd,nd->n", X[m] - self.P[i[m]], self.B[i[m]])) * np.sign(sd[m]))
        for a, z, closed, _ in self.loops:
            if v[a:z].sum() < 0:
                self.sign[a:z] *= -1
        self.B = self.B * self.sign[:, None]
        self.sign[:] = 1


# ---------------------------------------------------------------- the sheet


class Sheet:
    """A piece of skin with everything known about its points. A holds per-vertex arrays, faces carry where they came from."""

    def __init__(self, body, A, F, lev, pos):
        self.body, self.A, self.F, self.lev, self.pos = body, A, F, lev, pos
        self.lines = []  # names; bit k of A["on"] = the point lies on line k
        self.zone = np.zeros(len(F), np.int64)

    V = property(lambda s: s.A["V"])
    N = property(lambda s: s.A["N"])
    Q = property(lambda s: s.A["Q"])

    def w(self, name):
        return self.A["w"][:, self.body.wnames.index(name)]

    def compact(self):
        k = np.unique(self.F)
        m = np.full(len(self.V), -1, np.int64)
        m[k] = np.arange(len(k))
        self.F = m[self.F].astype(np.int32)
        self.A = {n: a[k] for n, a in self.A.items()}
        return self

    def keep(self, faces):
        self.F, self.lev, self.pos, self.zone = self.F[faces], self.lev[faces], self.pos[faces], self.zone[faces]
        return self.compact()

    def bit(self, name):
        if name not in self.lines:
            self.lines.append(name)
        return np.uint64(1) << np.uint64(self.lines.index(name))

    def on(self, name):
        return (self.A["on"] & self.bit(name)) != 0

    def split(self, g, name, ok=None, snap=.3, faces=None):
        """Cut the faces along g = 0. ok: points where g means something. faces: bool, only these faces may be cut. Returns the side (+1 / -1) of every face."""
        F = self.F
        n = len(self.V)
        g = np.array(g, float)
        ok = np.ones(n, bool) if ok is None else ok
        bit = self.bit(name)
        may = ok[F].all(1) if faces is None else ok[F].all(1) & faces
        s = np.sign(g)
        E, fe = geom.unique_edges(F)
        live = np.zeros(len(E), bool)
        live[fe[may][fe[may] >= 0]] = True
        # move points that are almost on the line onto it
        cross = live & (s[E[:, 0]] * s[E[:, 1]] < 0)
        a, c = E[cross, 0], E[cross, 1]
        t = g[a] / (g[a] - g[c])
        who, frm, to, amt = np.r_[a, c], np.r_[a, c], np.r_[c, a], np.r_[t, 1 - t]
        on = self.A["on"]
        locked = (on[frm] & ~on[to]) != 0
        good = np.where(locked, amt < .03, amt < snap)
        who, to, amt, locked = who[good], to[good], amt[good], locked[good]
        o = np.argsort(amt, kind="stable")
        _, first = np.unique(who[o], return_index=True)
        pick = o[first]
        i, j, m, lk = who[pick], to[pick], amt[pick], locked[pick]
        if len(i):
            old = {k: v.copy() for k, v in self.A.items()}
            for k, v in self.A.items():
                if k == "on":
                    v[i] = np.where(lk, old[k][i], old[k][i] & old[k][j]) | bit
                else:
                    mm = np.where(lk, 0, m)
                    mm = mm[:, None] if v.ndim > 1 else mm
                    v[i] = old[k][i] * (1 - mm) + old[k][j] * mm
            s[i] = 0
        z = (g == 0) & ok
        self.A["on"][z] |= bit
        cross = np.nonzero(live & (s[E[:, 0]] * s[E[:, 1]] < 0))[0]
        a, c = E[cross, 0], E[cross, 1]
        t = np.clip(g[a] / (g[a] - g[c]), .02, .98)
        newv = np.full(len(E), -1, np.int64)
        newv[cross] = n + np.arange(len(cross))
        for k, v in self.A.items():
            if k == "on":
                x = (v[a] & v[c]) | bit
            else:
                tt = t[:, None] if v.ndim > 1 else t
                x = v[a] * (1 - tt) + v[c] * tt
            self.A[k] = np.concatenate([v, x])
        moved = np.zeros(len(self.V), bool)
        moved[i[~lk]] = True
        ss = np.r_[s, np.zeros(len(cross))]
        out, src, side = np.empty((len(F) + 4 * len(cross) + 8, 4), np.int64), np.empty(len(F) + 4 * len(cross) + 8, np.int64), np.empty(len(F) + 4 * len(cross) + 8, np.int64)
        k = _cut(F.astype(np.int64), fe.astype(np.int64), ss, newv, self.V, may, out, src, side)
        nf, src, side = out[:k].astype(np.int32), src[:k], side[:k]
        same = np.bincount(src, minlength=len(F))[src] == 1
        touched = ((self.A["on"][nf] & bit) != 0).any(1) | moved[nf].any(1)
        self.F = nf
        whole = same & ~touched
        self.lev, self.pos = np.where(whole, self.lev[src], -1), np.where(whole, self.pos[src], -1)
        self.zone = self.zone[src]
        return side

    def seam_edges(self, name, X=None):
        """Edges that run along a line."""
        o = self.on(name)
        E, fe = geom.unique_edges(self.F)
        return E[o[E].all(1)]

    # ---- fewer faces where nothing happens
    def coarsen(self, level, parents=None, keep=None):
        """Join the four children of quads of `level` (2 -> 1 or 1 -> 0). parents: function(parent ids) -> bool. keep: bool per point that must stay."""
        idx = np.nonzero((self.lev == level) & (self.pos >= 0))[0]
        if not len(idx):
            return self
        idx = idx[np.argsort(self.pos[idx], kind="stable")]
        par = self.pos[idx] // 4
        u, st, cnt = np.unique(par, return_index=True, return_counts=True)
        full = cnt == 4
        u, st = u[full], st[full]
        if not len(u):
            return self
        G = idx[st[:, None] + np.arange(4)]  # rows of the four children
        same = (self.zone[G] == self.zone[G[:, :1]]).all(1)
        m = same if parents is None else same & parents(u)
        lines = self.A["on"] != 0
        if keep is not None:
            lines = lines | keep
        E = geom.boundary_edges(self.F)
        lines[E.ravel()] = True
        m &= ~lines[self.F[G]].reshape(len(G), -1).any(1)
        G, u = G[m], u[m]
        if not len(G):
            return self
        c, mid, ctr = self.F[G][:, :, 0], self.F[G][:, :, 1], self.F[G[:, 0], 2]
        gone = np.zeros(len(self.F), bool)
        gone[G.ravel()] = True
        need = np.bincount(self.F[~gone].ravel(), minlength=len(self.V)) > 0
        hang = need[mid]
        code = (hang * [1, 2, 4, 8]).sum(1)
        loc = np.concatenate([c, mid, ctr[:, None]], 1)
        newF, lev, pos, zone = [self.F[~gone]], [self.lev[~gone]], [self.pos[~gone]], [self.zone[~gone]]
        for k in np.unique(code):
            r = np.nonzero(code == k)[0]
            for q in _fan(int(k)):
                newF.append(loc[r][:, q])
                lev.append(np.full(len(r), level - 1 if k == 0 else -1)), pos.append(u[r] if k == 0 else np.full(len(r), -1)), zone.append(self.zone[G[r, 0]])
        self.F, self.lev, self.pos, self.zone = np.concatenate(newF).astype(np.int32), np.concatenate(lev), np.concatenate(pos), np.concatenate(zone)
        return self


def _fan(k):
    """Faces of a quad with extra points in the middle of some sides (bits of k). Corners 0-3, middles 4-7, centre 8."""
    if k == 0:
        return [[0, 1, 2, 3]]
    out = []
    has = [bool(k >> i & 1) for i in range(4)]
    for i in range(4):
        j = (i + 1) % 4
        p = (i + 3) % 4
        if has[i] and has[p]:
            out.append([i, 4 + i, 8, 4 + p])
        elif has[i]:
            out.append([i, 4 + i, 8, 8])
        elif has[p]:
            pass
        if has[i]:
            if not has[j]:
                out.append([4 + i, j, 8, 8])
        else:
            out.append([i, j, 8, 8])
    return out


@nb.njit(cache=True)
def _emit(p, n, V, out, k):
    if n == 3:
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = p[0], p[1], p[2], p[2]
        return k + 1
    if n == 4:
        for i in range(4):
            out[k, i] = p[i]
        return k + 1
    if n == 5:  # triangle and quad along the shortest diagonal
        best, at = 1e30, 0
        for i in range(5):
            a, b = p[(i + 4) % 5], p[(i + 1) % 5]
            d = (V[a, 0] - V[b, 0]) ** 2 + (V[a, 1] - V[b, 1]) ** 2 + (V[a, 2] - V[b, 2]) ** 2
            if d < best:
                best, at = d, i
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = p[(at + 4) % 5], p[at], p[(at + 1) % 5], p[(at + 1) % 5]
        out[k + 1, 0], out[k + 1, 1], out[k + 1, 2], out[k + 1, 3] = p[(at + 1) % 5], p[(at + 2) % 5], p[(at + 3) % 5], p[(at + 4) % 5]
        return k + 2
    for i in range(1, n - 1):
        out[k, 0], out[k, 1], out[k, 2], out[k, 3] = p[0], p[i], p[i + 1], p[i + 1]
        k += 1
    return k


@nb.njit(cache=True)
def _cut(F, fe, s, newv, V, may, out, src, side):
    k = 0
    p, q = np.empty(10, np.int64), np.empty(10, np.int64)
    for f in range(F.shape[0]):
        lo = hi = False
        for i in range(4):
            if s[F[f, i]] > 0:
                hi = True
            elif s[F[f, i]] < 0:
                lo = True
        if not (lo and hi) or not may[f]:
            for i in range(4):
                out[k, i] = F[f, i]
            src[k], side[k] = f, (1 if hi or not lo else -1)
            if lo and hi:
                side[k] = 0
            k += 1
            continue
        tri = F[f, 3] == F[f, 2]
        a = b = 0
        for i in range(3 if tri else 4):
            v = F[f, i]
            if s[v] >= 0:
                p[a] = v
                a += 1
            if s[v] <= 0:
                q[b] = v
                b += 1
            e = fe[f, 3] if tri and i == 2 else fe[f, i]
            if newv[e] >= 0:
                p[a] = newv[e]
                q[b] = newv[e]
                a += 1
                b += 1
        k0 = k
        if a >= 3:
            k = _emit(p, a, V, out, k)
            for i in range(k0, k):
                src[i], side[i] = f, 1
        k0 = k
        if b >= 3:
            k = _emit(q, b, V, out, k)
            for i in range(k0, k):
                src[i], side[i] = f, -1
    return k


def sheet(bd: Body, faces, target=.0036):
    """The fine sheet over the chosen base faces (bool per face of bd.F). target: wished edge length in metres."""
    b = bd.b
    L = b.level(2)
    base = bd.ids[faces]
    F = L["faces"][(base[:, None] * 16 + np.arange(16)).ravel()]
    k = np.unique(F)
    m = np.full(int(L["faces"].max()) + 1, -1, np.int64)
    m[k] = np.arange(len(k))
    S = L["S"][k]
    V, Q = S @ bd.P, S @ bd.Q
    N = geom.normalize(S @ bd.N)
    A = {"V": np.asarray(V, float), "N": N, "Q": np.asarray(Q, float), "w": np.asarray(S @ bd.weights, float), "on": np.zeros(len(k), np.uint64)}
    st = Sheet(bd, A, m[F].astype(np.int32), np.full(len(F), 2), (base[:, None] * 16 + np.arange(16)).ravel())
    # how fine each base face should be, without salt and pepper
    size = np.sqrt(geom.face_areas(bd.P, bd.F))
    cnt = np.maximum(np.bincount(bd.F.ravel(), minlength=b.nv), 1)
    x = np.bincount(bd.F.ravel(), np.repeat(size, 4), b.nv) / cnt
    Sm = fit.smoother(b.nv, bd.F)
    for _ in range(6):
        x = .5 * x + .5 * (Sm @ x)
    want = np.full(len(b.F), 2)
    want[bd.ids] = np.clip(np.ceil(np.log2(x[bd.F].mean(1) / target) - .12), 0, 2)
    st.coarsen(2, lambda p: want[p // 4] < 2)
    st.coarsen(1, lambda p: want[p] < 1)
    return st.compact()


def boundary_loops(F):
    """Open edges as ordered loops of vertex ids, in the direction of the faces they belong to (cloth on the left)."""
    F = np.asarray(F)
    T = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    T = T[T[:, 0] != T[:, 1]]
    n = int(F.max()) + 1
    key, rev = T[:, 0].astype(np.int64) * n + T[:, 1], T[:, 1].astype(np.int64) * n + T[:, 0]
    e = T[~np.isin(key, rev)]
    nxt = {}
    for a, b in e.tolist():
        nxt.setdefault(a, []).append(b)
    loops = []
    while nxt:
        a = next(iter(nxt))
        loop = [a]
        while True:
            q = nxt.get(loop[-1])
            if not q:
                break
            b = q.pop()
            if not q:
                del nxt[loop[-1]]
            if b == a:
                break
            loop.append(b)
        loops.append(np.array(loop))
    return loops
