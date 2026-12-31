"""From a recipe to a wardrobe item.

A recipe draws lines on the body (template coordinates), names the zones between them and says how they are sewn:

    g = Garment("trunks", "Trunks", "underwear_bottom", ref="male", tags=[...])
    g.region("main", "jersey", "#2b2f3a")                       cloth regions, the first is region 0
    g.take(lambda c, w: ..., target=.0036)                      which skin faces may be used, wished edge length
    g.cut("waist", [g.bd.path("torso", ...)], keep=(0, .8, .1)) an edge of the garment
    g.band("waist", .035, height=.002, region="band")           a zone along an edge
    g.seam("side", [...])                                       a line across it (drawn, and a place where the flat pattern is cut)
    g.fill([(0, .85, .1)], region="front")                      everything around a point up to the next lines becomes a zone
    g.finish()                                                  settle, sew, flatten, paint, reduce, save
"""
from __future__ import annotations

import os
import time

import cv2
import numpy as np
import scipy.sparse as sp

from . import cloth, flat, sew, surface
from .surface import fit, geom, library, smoothstep
from hm import noise
from hm.outfit import atlas, fabric

RECIPES = {}
VERBOSE = bool(os.environ.get("TIGHT_VERBOSE"))
CREDIT = dict(licence="Apache-2.0", author="Humanoid Maker", title="own work")


def item(f):
    RECIPES[f.__name__] = f
    return f


def chains(E, V, least=.012):
    """Loose edges as curves: list of (points, closed)."""
    nb = {}
    for a, b in np.asarray(E).tolist():
        nb.setdefault(a, set()).add(b), nb.setdefault(b, set()).add(a)
    out = []
    starts = [v for v, n in nb.items() if len(n) != 2] + list(nb)
    for s in starts:
        while nb.get(s):
            c, v = [s], s
            while nb.get(v):
                w = nb[v].pop()
                nb[w].discard(v)
                c.append(w)
                v = w
                if len(nb.get(v, ())) != 1 or v == s:
                    break
            closed = c[0] == c[-1] and len(c) > 3
            p = V[c[:-1] if closed else c]
            if len(p) > 2 and np.linalg.norm(np.diff(p, axis=0), axis=1).sum() > least:
                out.append((p, closed))
    return out


class Garment:
    def __init__(self, id, label, slot, ref="template", **info):
        self.id, self.label, self.slot, self.ref, self.info = id, label, slot, ref, info
        self.bd = surface.body(ref)
        self.regions, self.zones, self.L, self.turn, self.marks, self.cuts = [], [], {}, {}, {}, []
        self.thick = .0008  # thickness of the plain cloth
        self.relax = {}  # extra arguments for cloth.relax
        self.air = .0004  # between skin and cloth
        self.folds = []  # (template point, radius, extra length along, extra length across)
        self.after = []  # functions(X, garment) -> X after settling
        self.paint = []  # functions(canvas, garment)
        self.paint_last = []  # the same, drawn after the creases and also on hard plates
        self.micro = 0.0  # wavelength (metres) below which folds go into the normal map instead of the mesh
        self.dark = None
        self.t0 = time.time()

    def say(self, *a):
        if VERBOSE:
            print(f"  {time.time() - self.t0:6.1f}s", *a, flush=True)

    # ---- cloth
    def region(self, name, fabric="jersey", color="#808080", dye=1, **k):
        self.regions.append({"name": name, "fabric": fabric, "color": color, "dye": dye} | k)
        if len(self.regions) == 1:
            self.zone("main")
        return len(self.regions) - 1

    def rid(self, r):
        return next(i for i, x in enumerate(self.regions) if x["name"] == r) if isinstance(r, str) else int(r)

    def zone(self, name, region=0, height=None, across=.94, along=1.0, **k):
        self.zones.append(dict(name=name, region=self.rid(region), height=height, across=across, along=along) | k)
        return len(self.zones) - 1

    # ---- the sheet
    def take(self, f, target=.0036):
        bd = self.bd
        c = bd.Q[bd.F].mean(1)
        w = {k: v[bd.F].mean(1) for k, v in bd.w.items()}
        self.st = surface.sheet(bd, np.asarray(f(c, w), bool), target)
        self.say("sheet", len(self.st.F))
        return self

    def at(self, p):
        """Index of the sheet point nearest to a template point."""
        return int(((self.st.Q - np.asarray(p, float)) ** 2).sum(1).argmin())

    def line(self, name, curves, mirror=False):
        self.L[name] = self.bd.line(*curves, mirror=mirror, name=name, surf=getattr(self, "wall", None))
        return self.L[name]

    def cut(self, name, curves, keep, mirror=False, turn=.007, off=0.0, stay=None):
        """Cut along a closed line and throw the other side away."""
        st, L = self.st, self.line(name, curves, mirror)
        g, ok = L.sd(st.V, st.F if stay is None else st.F[~stay(st.V)[st.F].any(1)], st.V[self.at(keep)])
        if stay is not None:  # hanging ends below the line belong to the garment
            g = np.where(stay(st.V), np.abs(g) + .002, g)
        side = st.split(g - off, name, ok)
        st.keep(side > 0)
        lab = self.pieces([])
        k = np.asarray(keep, float)
        st.keep(np.isin(lab, [lab[self.face(k)], lab[self.face(k * [-1, 1, 1])]]))
        g, _ = L.sd(st.V, st.F, st.V[self.at(keep)])
        L.orient(st.V, np.abs(g))
        self.turn[name] = turn
        self.say("cut", name, len(st.F))
        return self

    def face(self, p):
        return int(((self.st.Q[self.st.F].mean(1) - np.asarray(p, float)) ** 2).sum(1).argmin())

    def pieces(self, walls):
        """Connected group of every face when nobody may step over the lines called `walls`."""
        st = self.st
        E, fe = geom.unique_edges(st.F)
        block = np.zeros(len(E), bool)
        for w in walls:
            o = st.on(w)
            block |= o[E].all(1)
        r = np.repeat(np.arange(len(fe)), 4)
        e = fe.ravel()
        k = e >= 0
        k[k] = ~block[e[k]]
        n, m = len(fe), len(E)
        _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(k.sum()), (r[k], n + e[k])), shape=(n + m, n + m)), directed=False)
        return lab[:n]

    def dist(self, name):
        """Distance to a line, positive on the kept side."""
        g, ok = self.L[name].sd(self.st.V)
        L = self.L[name]
        d, i = L.frame(self.st.V)
        return np.where(d < .012, np.where(np.einsum("nd,nd->n", self.st.V - L.P[i], L.B[i]) >= 0, d, -d), d), ok

    def band(self, edge, width, name=None, only=None, **zone):
        """A zone along an edge."""
        st = self.st
        name = name or edge + "_band"
        g, _ = self.dist(edge)
        side = st.split(g - width, name + "_in", None)
        g, _ = self.dist(edge)
        m = g[st.F].max(1) < width + 1e-4
        if only is not None:
            m &= only(st.Q[st.F].mean(1))
        st.zone[m] = self.zone(name, **zone)
        return self

    def stripe(self, edge, a, b, name=None, **zone):
        """A zone between two distances from an edge."""
        st, name = self.st, name or f"{edge}_{a}_{b}"
        for q in (a, b):
            g, _ = self.dist(edge)
            st.split(g - q, f"{name}_{q}", None)
        g, _ = self.dist(edge)
        m = (g[st.F].max(1) < b + 1e-4) & (g[st.F].min(1) > a - 1e-4)
        st.zone[m] = self.zone(name, **zone)
        return self

    def contour(self, name, g, ok=None, cut=True, strokes=None, islands=.03):
        """A line where a function of the sheet's points is 0, for example between the back and the palm of a hand."""
        st = self.st
        g = np.array(g, float)
        E, _ = geom.unique_edges(st.F)
        okv = np.ones(len(g), bool) if ok is None else ok
        for _ in range(3):  # small islands of the wrong sign vanish
            s = g >= 0
            e = E[(s[E[:, 0]] == s[E[:, 1]]) & okv[E].all(1)]
            _, lab = sp.csgraph.connected_components(sp.coo_matrix((np.ones(len(e)), (e[:, 0], e[:, 1])), shape=(len(g), len(g))), directed=False)
            n = np.bincount(lab)
            small = (n[lab] < islands * okv.sum()) & okv
            if not small.any():
                break
            g[small] = np.where(s[small], -1, 1) * 2e-3
        self.sides = getattr(self, "sides", {}) | {name: g}
        st.split(g, name, ok)
        curves = chains(st.seam_edges(name), st.V)
        self.L[name] = surface.Line(self.bd, curves, name, raw=True, surf=getattr(self, "wall", None))
        if cut:
            self.cuts.append(name)
        if strokes:
            self.mark(name, *strokes)
        return self

    def seam(self, name, curves, mirror=False, cut=True, strokes=None, g=None):
        """A line drawn across the garment. g: function of the template points that is 0 on the line, for lines that follow the base model."""
        st, L = self.st, self.line(name, curves, mirror)
        fn, (g, ok) = g, L.sd(st.V, st.F)
        if fn is not None:
            g = fn(st.Q)
            g[np.abs(g) < 1e-6] = 0
        st.split(g, name, ok)
        if cut:
            self.cuts.append(name)
        if strokes:
            self.mark(name, *strokes)
        return self

    def fill(self, points, walls=None, mirror=True, name="panel", zone=None, **k):
        """Everything around the points up to the next lines becomes one zone."""
        lab = self.pieces(self.st.lines if walls is None else walls)
        pts = [np.array(p, float) for p in points]
        if mirror:
            pts += [p * [-1, 1, 1] for p in pts]
        want = {lab[self.face(p)] for p in pts}
        self.st.zone[np.isin(lab, list(want))] = self.zone(name, **k) if zone is None else zone
        return self

    def crease(self, chart, u, deg, du, ddeg, lam=.012, amp=.6, turn=0.0, mirror=True, seed=1, long=5.0):
        """Small folds drawn into the normal map: around (u, deg) of a limb, du (metres) and ddeg wide, lam metres apart, amp millimetres high, turned by `turn` degrees."""
        self.paint.append(lambda cv, g: sew.creases(cv, g, chart, u, deg, du, ddeg, lam, amp, turn, mirror, seed, long))
        return self

    def crease_at(self, finger, u, deg, du, ddeg, lam=.004, amp=.3, turn=0.0, seed=1, long=4.0):
        """The same on a finger: u = 1 first joint, 2 second joint; deg 0 = nail side."""
        self.paint.append(lambda cv, g: sew.finger_creases(cv, g, finger, u, deg, du, ddeg, lam, amp, turn, seed, long))
        return self

    def mark(self, name, *strokes):
        self.marks.setdefault(name, []).extend(strokes)
        return self

    # ---- numbers per point
    def per_point(self, key, default=0.0):
        z = np.array([x.get(key, default) if x.get(key) is not None else default for x in self.zones], float)
        F = self.st.F
        c = np.bincount(F.ravel(), minlength=len(self.st.V))
        return np.bincount(F.ravel(), np.repeat(z[self.st.zone], 4), len(self.st.V)) / np.maximum(c, 1)

    def height(self):
        return np.array([z["height"] if z["height"] is not None else self.thick for z in self.zones], float)

    def wall_(self):
        """What the cloth lies on: the skin, or the wrap that was made for this garment."""
        return getattr(self, "wall", None) or (self.bd.surf, self.bd.N)

    def settle(self):
        st, bd = self.st, self.bd
        self.down = atlas.down(st.V, bd.P)
        al, ac = self.per_point("along", 1.0), self.per_point("across", .94)
        for p, r, a, c in self.folds:
            k = np.exp(-(((st.Q - np.asarray(p, float)) ** 2).sum(1)) / r ** 2)
            al, ac = al + a * k, ac + c * k
        rng = noise.fbm(st.V * 100, .35, 3, seed=len(self.id) * 7 + 3)
        al = al + (al - 1).clip(0) * .8 * rng
        a = dict(gap=self.air, along=self.down, m_along=al, m_across=ac, hold=.02, bend=.45, steps=40, sweeps=10) | self.relax
        wall = self.wall_()
        X = cloth.relax(st.V + st.N * (self.air + .0004 * rng[:, None]), st.F, *wall, **({"target": st.V + st.N * self.air} | a))
        for f in self.after:
            X = f(X, self)
        self.X = X
        return X

    def finish(self, save=True, tier1=58000):
        st = self.st
        st.compact()
        X = self.settle()
        self.say("settled", len(X))
        fine = np.zeros(len(X))
        if self.micro:
            A = fit.smoother(len(X), st.F)
            n = geom.vertex_normals(X, st.F)
            edge = np.unique(geom.boundary_edges(st.F))
            e = np.linalg.norm(np.diff(X[geom.unique_edges(st.F)[0]], axis=1)[:, 0], axis=1).mean()
            Y = X.copy()
            hold = np.zeros(len(X), bool)
            hold[edge] = True
            for _ in range(max(2, int((self.micro / e / 2.2) ** 2))):
                Y = np.where(hold[:, None], Y, .5 * Y + .5 * (A @ Y))
            fine = np.einsum("nd,nd->n", X - Y, n)
            X = Y
        H = self.height()
        edges = list(self.turn)
        T = np.array([self.turn[e] for e in edges])
        on = np.stack([st.on(e) for e in edges], 1) if edges else np.zeros((len(X), 1), bool)
        turn = lambda z, v: (on[v] * T).max(1) if len(T) else np.zeros(len(v))
        sh = self.sh = sew.assemble(st, X, H, turn)
        self.say("sewn", len(sh.F))
        # flat pattern
        seams = [st.seam_edges(n) for n in self.cuts]
        seams = np.concatenate(seams) if seams else np.zeros((0, 2), int)
        cost = np.ones(len(st.V))
        grain = np.array([float(z.get("grain", self.regions[z["region"]].get("grain", 0))) for z in self.zones])
        uv, uvF, metres, rep = sew.layout(sh, st, seams, -self.down, cost, grain, not getattr(self, "cap", False))
        self.say("flat", len(rep), round(metres, 3))
        size = 2048  # tests/test_wardrobe.py allows no more
        sd = {}
        for n, L in self.L.items():
            if n in self.marks:
                d, i = L.frame(st.V)
                s = np.where(np.einsum("nd,nd->n", st.V - L.P[i], L.B[i]) >= 0, d, -d)
                if n in self.turn:
                    s = np.where(d < .012, s, d)
                s = s[sh.src] - (sh.beyond if n in self.turn else 0)
                sd[n] = (L, s)
        cv = self.cv = sew.Canvas(sh, st, uv, uvF, metres, size, sd)
        if self.micro:
            h = cv.at(np.where(sh.beyond > 0, 0, fine[sh.src]))
            cv.H += cv2.GaussianBlur(geom.dilate(h[..., None], cv.mask, 8)[..., 0], (0, 0), max(.8, .0016 / cv.px))
        clean = [i for i, z in enumerate(self.zones) if z.get("clean")]
        for n, s in self.marks.items():
            cv.draw(n, s, skip=clean if n not in self.turn else ())
        flat_ = cv.H.copy() if clean else None
        for f in self.paint:
            f(cv, self)
        if clean:  # hard plates do not crease
            cv.H = np.where(np.isin(cv.zone, clean), flat_, cv.H)
        for f in self.paint_last:
            f(cv, self)
        self.say("drawn")
        N = geom.vertex_normals(sh.V, sh.F).astype(np.float64)
        S = geom.Surface(np.concatenate([self.bd.P, sh.V]), np.concatenate([self.bd.F, sh.F + len(self.bd.P)]))
        ao = S.ambient_occlusion(sh.V + N * 2e-4, N, rays=64, max_dist=.05, bias=3e-4)
        ao = np.clip(1 - (1 - ao) * .85, 0, 1)
        self.ao = ao
        region = np.array([z["region"] for z in self.zones])[sh.zone]
        V, F, uF = sh.V, sh.F, uvF
        tris = int((1 + (F[:, 2] != F[:, 3])).sum())
        area = float(geom.face_areas(st.V, st.F).sum())
        out = {}
        if tris > tier1:
            L = sew.lod.simplify(V, F, uv, uF, target=tier1, fmat=region, normal_limit=.2)
            F1, u1, r1 = L.vertices[L.F].astype(np.int32), L.uvs[L.uvF].astype(np.int32), region[L.face_source]
        else:
            F1, u1, r1 = F, uF, region
        out = sew.lods(sh, uv, uF, region, len(st.F), area, budget=self.info.get("budget", (20000, 4500, 1300)))
        self.say("reduced")
        # drop points nobody uses
        k = np.unique(np.concatenate([F1.ravel()] + [out[n].ravel() for n in out if n.startswith("F")]))
        ku = np.unique(np.concatenate([u1.ravel()] + [out[n].ravel() for n in out if n.startswith("uvF")]))
        m, mu = np.full(len(V), -1), np.full(len(uv), -1)
        m[k], mu[ku] = np.arange(len(k)), np.arange(len(ku))
        mesh = {"V": V[k], "F": m[F1], "uv": uv[ku], "uvF": mu[u1], "region": r1} | {n: (mu if n.startswith("uvF") else m if n.startswith("F") else np.arange(256))[a] for n, a in out.items()}
        cols = {}
        for r in self.regions:
            if 1 <= r["dye"] <= 3:
                cols.setdefault(r["dye"], r["color"])
        info = {k: v for k, v in self.info.items() if k != "budget"}
        info = {"id": self.id, "label": self.label, "slot": self.slot, "ref": self.ref, "metres": round(metres, 5), "thickness": round(float(self.info.get("thickness", self.thick)), 5), "gap": round(self.air * .8, 5), "shell": True, "creases": .12,
                "regions": [{k: v for k, v in r.items() if k != "grain"} for r in self.regions], "colors": [cols.get(i, "") for i in range(1, max(cols or {1: 0}) + 1)], "maps": {"normal": "normal.jpg", "ao": "ao.jpg"}} | info | CREDIT
        self.report = dict(id=self.id, tris=[int((1 + (f[:, 2] != f[:, 3])).sum()) for f in [F1] + [out[f"F{t}"] for t in (2, 3, 4)]], metres=round(metres, 3), panels=len(rep), stretch=round(max(r["stretch"] for r in rep), 3), worst=round(max(r["worst"] for r in rep), 2),
                           flipped=sum(r["flipped"] for r in rep), area=round(area, 3), seconds=round(time.time() - self.t0, 1))
        self.mesh, self.out_info = mesh, info
        if save:
            d = library.save(info, mesh)
            cv2.imwrite(str(d / "normal.jpg"), cv.normal()[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 90])
            cv2.imwrite(str(d / "ao.jpg"), cv.shade(ao, 1024), [cv2.IMWRITE_JPEG_QUALITY, 88])
        return self
