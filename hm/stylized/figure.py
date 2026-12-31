"""Builds the little character: body, face, hands, feet, then hair and clothes, then one mesh with one material and one texture."""
from __future__ import annotations

import numpy as np
import scipy.sparse as sp

from .. import geom, model
from ..hair import color as HC, options as HO
from ..registry import linear
from ..scene import Material, Mesh
from . import beings, body, facepaint, hair, head, palette as PL, template as T
from .dress import Dress, shares
from .little import STYLES, Little, Move, Still
from .mesh import Kit, painted_light, split
from .things import Things

FACE_REGIONS = ("scalp", "brow", "forehead", "temple", "nose", "lid_up", "lid_low", "cheek", "whisker", "moustache", "fold", "lip_up", "lip_low", "chin", "jaw", "burn")


class Figure:
    def __init__(self, ch, opts=None):
        real, ch = ch, Still(ch)
        self.ch, self.opts = ch, dict(opts or {})
        self.v = v = ch.group("low_poly")
        self.move = Move(ch)
        self.little = Little(real, self.move)
        self.b = model.base()
        self.bones = self.b.deform_names
        self.kit = Kit(len(self.bones))
        size = int(self.opts.get("texture_size") or v["texture"])
        self.pic = PL.Picture(256 if size <= 256 else 512, int(v["tones"]), v["mood"])
        es = v["eye_style"]
        self.eye_style = STYLES[self.move.style["id"]]["eye"] if es == "auto" else es
        self.budget = int(self.opts.get("triangles") or v["triangles"])
        self.colours()

    # ---- colours of the person
    def colours(self):
        ch = self.ch
        c = beings.skin(ch, facepaint.skin_rgb(ch))
        self.skin = PL.key("skin", c)
        hair = lambda part: self._hair(part)
        self.hair_key, self.brow_key, self.beard_key = hair("hair"), hair("brows"), hair("beard")

    def _hair(self, part):
        """Average colour of one kind of hair, never as black as real hair looks in a photograph."""
        t = HO.tones(self.ch, part)
        c = HC.seen(t["sigma"])
        if t.get("sun"):
            c = HC.seen(np.asarray(t["sigma"]) * (1 - .30 * t["sun"]))
        g = float(np.clip(t["grey"], 0, 1))
        g = g ** 1.5 if t.get("pattern", "even") == "even" else max((g - .2) / .8, 0) ** 1.1  # grey temples do not make a grey head
        c = np.asarray(c) * (1 - g) + np.array([.56, .555, .55]) * g
        return PL.key("hair", c)

    def bone(self, name):
        return self.bones.index(name)

    # ---- parts
    def build(self):
        ch, v = self.ch, self.v
        self.dress = Dress(self)
        rows, arms, legs = self.dress.rows()
        self.sk = sk = body.skin(rows, arms, legs)
        self.V, self.out, self.mid = body.shaped(sk, ch, self.move)
        self.face = F = head.Face(sk, ch, self.move, self.eye_style)
        F.real = np.asarray(sk.B[F.rows] @ self.b.V, float)
        self.beard = self.beard_numbers()
        # the simplified head replaces the points of the real one; the neck keeps its place
        low = np.array([n.split(".")[-1] in T.NECK_TOP for n in F.names])
        Q = self.move.head(F.P)
        self.V[F.rows[~low]] = Q[~low]
        self.W = sk.W.copy()
        h = self.bone("head")
        firm = np.array([n.split(".")[-1] not in ("c_thr", "m1", "m2", "m3", "c_bk4") for n in F.names])
        self.W[F.rows[firm]] = 0
        self.W[F.rows[firm], h] = 1
        self.dress.build()
        self.hooded = any(g.cut.item.info.get("hair") == "hide" for g in self.dress.cloth)  # a balaclava is cloth and not a hat: no hair and no ears outside of it
        self.eyes(), self.lashes(), self.brows(), self.mouth(), self.ears(), self.whiskers()
        self.things, inside = Things(self), len(self.kit.V)
        self.hair = hair.Hair(self).build()
        self.hair.lay()
        self.tuck_skull()
        self.under_hat()
        self.under_mask(inside)
        self.things.add(), self.things.glasses(), self.things.earrings()
        beings.back(self), beings.parts(self)
        return self

    def hair_space(self, P):
        """Points around the real head -> around the simplified one (still in real size)."""
        return self.face._style(np.asarray(P, float), None)

    def fingers(self):
        f = self.v["fingers"]
        if f == "auto":
            f = "mitten" if self.budget < 1500 or self.move.style["id"] == "toy" else "three" if self.budget < 3300 else "five"
        return f

    def tuck_skull(self):
        """The scalp goes a little down where hair lies over it, so that no skin cuts through the big flat locks."""
        up = self.hair.covered() if self.hair.parts else None
        if up is None:
            return
        F = self.face
        ok = np.array([n.split(".")[-1] in ("c_top", "c_fh0", "f0", "s0", "b0", "c_bk0", "s1", "b1", "b2", "c_bk1", "b3", "b4", "c_bk2", "s2", "s5", "b6", "c_bk3", "t1") for n in F.names]) & (up > 0)
        c = self.move.head(np.array([[0, F.E[1] + .01, .03]]))[0]
        if not self.hair.covers:
            return
        V = self.kit.V[0]
        r = F.rows[ok]
        V[r] = c + (V[r] - c) * (1 - .011 * self.move.k / np.maximum(np.linalg.norm(V[r] - c, axis=1, keepdims=True), 1e-6))

    def under_hat(self):
        """The top of the head stays inside a hat, also between its points"""
        if not self.things.hat:
            return
        F, mv = self.face, self.move
        f = self._head_faces()
        up = F.P[:, 1] > F.E[1] + .022
        f = f[up[f].any(1)]
        P = self.hair._press(F.P, f, self.things.hat[0])
        moved = up & (np.linalg.norm(P - F.P, axis=1) > 1e-5)
        at = mv.head(P[moved]) - mv.head(F.P[moved])
        self.kit.V[0][F.rows[moved]] += at

    def under_mask(self, n):
        """Face, beard and brows give way under a helmet that covers the face, so that they do not cut through its few big planes."""
        F, kit, c = self.face, self.kit, np.array([0, self.face.E[1] + .015, .035])
        nose = F.P[F.row["c_nas"]] - [0, .05, 0]
        for it, st, slot, bone, X, f, *_ in self.things.list:
            if bone != "head" or slot not in ("head", "mask"):
                continue
            S = geom.Surface(X, np.concatenate([f, f[:, 2:]], 1))
            d = np.array([[x, y, 1.0] for x in (-.45, 0, .45) for y in (-.5, -.25, 0)]) + [0, (nose[1] - c[1]) / max(nose[2] - c[2], .03) * .3, 0]
            if (S.raycast(np.tile(c, (9, 1)), geom.normalize(d), 1e-4, .4)[1] >= 0).mean() < .5:
                continue  # an open hat
            S, o = geom.Surface(self.move.head(X), np.concatenate([f, f[:, 2:]], 1)), self.move.head(c[None])[0]
            h, gap = [self.bone(q) for q in ("head", "left_eye", "right_eye")], .004 * self.move.k
            for i in range(n):
                V, on = kit.V[i], kit.W[i][:, h].sum(1) > .5
                if not on.any():
                    continue
                r = np.maximum(np.linalg.norm(V[on] - o, axis=1), 1e-6)
                u = (V[on] - o) / r[:, None]
                t, k = S.raycast(np.tile(o, (len(u), 1)), u, 1e-4, .4 * self.move.k)
                V[on] = o + u * np.where((k >= 0) & (t < r + gap), np.maximum(t - gap, .12 * r), r)[:, None]

    def foot(self, q, ankle):
        """Foot out of 12 points of the real one: a sole, a wall and the upper side that closes to the ankle (8 points)."""
        B = body.foot_points()[q]
        real = np.asarray(B @ self.ch.shape.V, float)
        w = np.asarray((B @ self.b.weights).todense(), np.float32)
        P = self.move(real, w)
        n = {k: i for i, k in enumerate(body.FOOT)}
        k = self.move.foot
        wall, top = P[:8].copy(), P[8:].copy()
        c = wall.mean(0)
        wall[:, [0, 2]] = c[[0, 2]] + (wall - c)[:, [0, 2]] * 1.05
        sole = wall.copy()
        sole[:, [0, 2]] = c[[0, 2]] + (wall - c)[:, [0, 2]] * .93
        sole[:, 1] -= .012 * k
        wall[:, 1] += .002 * k
        top[:, 1] = np.maximum(top[:, 1], wall[:, 1].min() + .008 * k)
        V = np.concatenate([sole, wall, top])
        away = geom.normalize((wall - c) * [1 / np.ptp(wall[:, 0]), 0, 1 / np.ptp(wall[:, 2])])
        out = np.concatenate([away, away, geom.normalize(np.array([[0, 1.0, .35]] * 4))])
        side = "left" if q == "L" else "right"
        f, t = self.bone(side + "_foot"), self.bone(side + "_toe_base")
        W = np.zeros((len(V), len(self.bones)), np.float32)
        share = dict(hi=0, ho=0, ao=0, ai=0, bo=.5, bi=.5, to=1, ti=1, tto=1, tti=1, tbo=.35, tbi=.35)
        for i, name in enumerate(list(body.FOOT)[:8] * 2 + list(body.FOOT)[8:]):
            W[i, t], W[i, f] = share[name], 1 - share[name]
        a = list(range(8))
        s0 = {m: 8 + i for m, i in n.items() if i < 8}
        s1 = {m: 16 + i for m, i in n.items() if i < 8}
        tp = {m: 16 + i for m, i in n.items() if i >= 8}
        ring = ["hi", "ho", "ao", "bo", "to", "ti", "bi", "ai"]
        faces, kind = [], []
        for f_ in (["hi", "ho", "ao", "ai"], ["ai", "ao", "bo", "bi"], ["bi", "bo", "to", "ti"]):
            faces.append([s0[m] for m in f_]), kind.append("sole")
        for i in range(8):
            x, y = ring[i], ring[(i + 1) % 8]
            faces.append([s0[x], s0[y], s1[y], s1[x]]), kind.append("wall")
        up = [[s1["ti"], s1["to"], tp["tto"], tp["tti"]], [s1["to"], s1["bo"], tp["tbo"], tp["tto"]], [s1["bi"], s1["ti"], tp["tti"], tp["tbi"]], [tp["tti"], tp["tto"], tp["tbo"], tp["tbi"]], [tp["tbo"], a[2], a[1]], [tp["tbi"], tp["tbo"], a[1]], [tp["tbi"], a[1], a[0]],
              [tp["tbo"], s1["bo"], s1["ao"], a[2]], [s1["ao"], a[3], a[2]], [s1["ao"], s1["ho"], a[4], a[3]], [s1["ho"], a[5], a[4]], [s1["ho"], s1["hi"], a[5]], [s1["hi"], a[6], a[5]], [s1["hi"], s1["ai"], a[7], a[6]], [s1["ai"], a[0], a[7]], [s1["ai"], s1["bi"], tp["tbi"], a[0]]]
        faces += up
        kind += ["upper"] * len(up)
        F = T.quads(T.oriented(faces, np.concatenate([ankle, V])))
        return V, W, F, kind, out

    def eyes(self):
        """The white fills the opening and stays; the iris is a small disc on the eyeball, turned by the eye bones like in the other tiers."""
        for q, side in (("L", "left"), ("R", "right")):
            F, e = self.face, self.face.eye[q]
            reach = facepaint.eye_reach(e)
            j = self.b.joint_names.index(side + "_eye")
            self.move.J[j] = self.move.head(e["o"][None])[0]  # the eye bone sits in the middle of the big eyeball
            pic = lambda x, y: self.pic.area_uv(PL.EYES[q], x / reach * .5 + .5, y / reach * .5 + .5)
            x, y = np.append(e["x"] * 1.06, e["x"].mean()), np.append(e["y"] * 1.06, e["y"].mean())
            P = F.on_ball(e, x, y, -.0014)
            f = self._facing(P, np.array([[8, i, (i + 1) % 8, (i + 1) % 8] for i in range(8)]), np.array([0, 0, 1.0]))
            lo, hi = P[:, 1].min(), P[:, 1].max()
            white = self.pic.area_uv(PL.EYES[q], np.full(9, .022), .03 + .94 * (P[:, 1] - lo) / (hi - lo))  # the strip that shows only white
            self.kit.add(self.move.head(P), self.bone("head"), f, None, "white", 89, white[f])
            a = np.radians(np.arange(8) * 45 + 22.5)
            rx, ry = facepaint.iris_size(self, e)
            if F.es["paint"] == "pixel":
                a, rx, ry = np.radians([45, 135, 225, 315.]), rx * 1.4142, ry * 1.4142
            cx, cy = facepaint.iris_place(self, e)
            x, y = cx + np.cos(a) * rx, cy + np.sin(a) * ry
            P = F.on_ball(e, np.append(x, cx), np.append(y, cy), .0001 + .10 * max(rx, ry) ** 2 / e["R"])  # flat planes on a ball: a big iris must stand clear of the white
            n = len(a)
            f = self._facing(P, np.array([[n, i, (i + 1) % n, (i + 1) % n] for i in range(n)]), np.array([0, 0, 1.0]))
            uv = pic(P[:, 0] - e["o"][0], P[:, 1] - e["o"][1])
            self.kit.add(self.move.head(P), self.bone(side + "_eye"), f, None, "iris", 90, uv[f])
            facepaint.eye(self.pic, self, q)

    def lash_numbers(self):
        """Thickness (metres), wing (metres) and colour of the upper lash line."""
        from ..hair import facial
        from ..skin import makeup

        ch, m = self.ch, makeup.chosen(self.ch)
        s = 1 - ch.sex
        l = facial.lash_params(ch) if hasattr(facial, "lash_params") else {}
        long = float(np.clip((l.get("up", 8) or 0) / 8.0, 0, 2.2)) if isinstance(l.get("up", 8), (int, float)) else 1.0
        t = (.0012 + .0016 * s + .0010 * s * (long - 1)) + .0010 * m["mascara"]
        wing = .0020 * s * long
        c = np.array([.030, .021, .020]) * (1 if ch["lashes.color"] == "auto" else 1)
        if ch["lashes.style"] == "none":
            t, wing = .0008, 0
        if m["liner"] != "none":
            t += .0010 + .0012 * m["liner_thickness"]
            wing += {"winged": .0050, "cat_eye": .0062, "foxy": .0066, "siren": .0066, "double_wing": .0060, "egyptian": .0085, "graphic": .0075}.get(m["liner"], .001) * (1 + .5 * m["liner_wing"])
            c = np.array(linear(m["liner_color"]))
        if self.eye_style == "anime":
            t, wing = t * 1.7 + .0008, wing * 1.4 + .001
        return t, wing, c

    def lashes(self):
        F = self.face
        t, wing, c = self.lash_numbers()
        if F.es["paint"] == "dark" and self.ch.sex > .5:
            t *= .75
        key = PL.key("flat", c)
        for q, pre, k in (("L", "", 1), ("R", "R.", -1)):
            e = F.eye[q]
            names = T.EYE[:5]
            i = [F.row[pre + n] for n in names]
            x, y = e["x"][:5].copy(), e["y"][:5].copy()
            grow = np.array([.35, .85, 1.05, 1.15, .55]) * t
            dx = np.array([0, 0, .1, .5, 0]) * grow * k
            dx[4], ey = k * wing, y.copy()
            ey[4] += wing * .55
            lower = F.on_ball(e, x, y - .0003, .0021)
            upper = F.on_ball(e, x + dx, ey + grow, .0024)
            if wing > .0005:
                upper[4, 2] -= .0006
            P = np.concatenate([lower, upper])
            Q = [[a, a + 1, a + 6, a + 5] for a in range(4)]
            if k < 0:
                Q = [f[::-1] for f in Q]
            mor = {}
            for name, d in self.moves.items():
                m = d[i]
                if np.abs(m).max() > 1e-5:
                    mor[name] = np.concatenate([m, m]) * self.move.k
            self.kit.add(self.move.head(P), self.bone("head"), Q, key, "lash", 91, None, mor, lift=.1)

    def brows(self):
        """Two bars with a ridge, laid on the forehead."""
        from ..hair import facial

        ch, F = self.ch, self.face
        b = facial.brow_params(ch)
        if ch["brows.style"] == "none" or b["n"] < 5:
            return
        surf = geom.Surface(F.P, self._head_faces())
        w0 = float(np.mean(b["w"])) if np.ndim(b["w"]) else float(b["w"])
        w = .0029 * np.clip(w0 / BROW_W, .45, 2.0) ** .8 * F.f["brow"]
        key = self.brow_key
        for q, k, idx in (("L", 1, [22, 23, 24, 25, 26]), ("R", -1, [21, 20, 19, 18, 17])):
            e = F.eye[q]
            p = F.L[idx].copy()
            t = np.array([0, .30, .58, .82, 1.0])
            c = np.stack([np.interp(t * 4, np.arange(5), p[:, a]) for a in (0, 1)], 1)
            c[:, 0] += k * np.array([-.0006 * b["inner"], 0, 0, 0, .0005 * b["out"]]) * .5 if abs(b["inner"]) < 12 else 0
            c[:, 1] += np.array([-.5, .2, .6, .4, -.9]) * .0010 * np.clip(ch["brows.arch"] * 1.5, -1.5, 1.5) + .0030 * ch["brows.height"] + np.array([-1, -.4, .2, .6, 1]) * .0030 * ch["brows.angle"]
            floor = e["c"][1] + F.outline(e, np.radians(np.array([120., 98, 75, 50, 30])))[1] + .0052 + w * .5
            c[:, 1] += np.array([.0040, .0018, .0002, -.0012, -.0026]) * (1 - .30 * ch.sex)
            c[:, 1] = np.maximum(c[:, 1], floor)
            c[0, 0] = k * max(k * c[0, 0], .0085)
            h = np.array([.80, 1.0, .92, .66, .16]) * w
            up, dn = c + np.stack([0 * h, h], 1), c - np.stack([0 * h, h], 1)
            X = np.concatenate([up, c, dn])
            m = len(t)
            z = self._seat(surf, X, np.repeat([.0010, .0032 + .10 * w, .0010], m), m)
            P = np.concatenate([X, z[:, None]], 1)
            P[m:2 * m, 1] += h * .15
            Q = [[a, a + 1, a + m + 1, a + m] for a in range(m - 1)] + [[a + m, a + m + 1, a + 2 * m + 1, a + 2 * m] for a in range(m - 1)] + [[0, m, 2 * m, 2 * m], [m - 1, 3 * m - 1, 2 * m - 1, 2 * m - 1]]
            Q = T.quads(T.oriented([list(dict.fromkeys(f)) for f in Q], P))
            if np.cross(P[Q[1][1]] - P[Q[1][0]], P[Q[1][2]] - P[Q[1][0]])[2] < 0:
                Q = Q[:, ::-1]
            mor = {}
            u = np.tile(t, 3)[:, None]
            S = "Left" if q == "L" else "Right"
            mor["browInnerUp"] = np.array([[0, .0062, 0]]) * np.clip(1.15 - 1.5 * u, 0, 1)
            mor["browDown" + S] = np.array([[-k * .0022, -.0060, 0]]) * (1 - .75 * u)
            mor["browOuterUp" + S] = np.array([[0, .0062, 0]]) * np.clip(.15 + 1.1 * u, 0, 1)
            mor["eyeWide" + S] = np.array([[0, .0030, 0]]) * (1 - 0 * u)
            mor["noseSneer" + S] = np.array([[0, -.0028, 0]]) * (1 - u)
            for n in mor:  # a brow slides over the forehead as the forehead is then
                mor[n] = mor[n] * head.GAIN.get(n.removesuffix("Left").removesuffix("Right"), 1.0)
                moved = geom.Surface(F.P + F.shapes_()[n], self._head_faces())
                z1 = self._seat(moved, X + mor[n][:, :2], np.repeat([.0010, .0032 + .10 * w, .0010], m), m, z)
                mor[n] = np.concatenate([mor[n][:, :2], (z1 - z)[:, None]], 1)
            self.kit.add(self.move.head(P), self.bone("head"), Q, key, "brow", 92, None, {n: d * self.move.k for n, d in mor.items()}, lift=-.06)

    @staticmethod
    def _seat(surf, X, lift, m, else_=None):
        """Heights of three rows of m points that lie on a face of flat planes, so that no edge of the face cuts through the strip between them"""
        def cast(C):
            d, tri = surf.raycast(np.concatenate([C, np.full((len(C), 1), .30)], 1), np.tile([0, 0, -1.0], (len(C), 1)))
            return np.where(tri >= 0, .30 - d, np.nan)

        z, i = cast(X) + lift, np.arange(3 * m).reshape(3, m)
        near = np.nanmedian(z) if else_ is None else else_
        out = ~(np.abs(z - near) < (.035 if else_ is None else .014))  # beside the face: a ray that meets nothing, or an ear or the back of the head
        z = np.where(out, np.nanmin(np.where(out, np.nan, z)) if else_ is None else else_, z)
        a, b = np.concatenate([i[:, :-1].ravel(), i[:-1].ravel()]), np.concatenate([i[:, 1:].ravel(), i[1:].ravel()])
        a, b = a[~out[a] & ~out[b]], b[~out[a] & ~out[b]]
        for s in (.5, .25, .75):
            miss = cast(X[a] * (1 - s) + X[b] * s) + .0008 - (z[a] * (1 - s) + z[b] * s)
            miss = np.where((miss > 0) & (miss < .010), miss, 0)
            up = np.zeros(len(z))
            np.maximum.at(up, a, miss), np.maximum.at(up, b, miss)
            z = z + up
        return z

    def _head_faces(self):
        F = self.face
        H = np.full(self.sk.n, -1)
        H[F.rows] = np.arange(len(F.rows))
        f = H[self.sk.F]
        return f[(f >= 0).all(1)]

    def mouth(self):
        """A dark pocket behind the lips and a row of teeth."""
        F = self.face
        P = F.P
        r = F.row
        lip = [r[n] for n in ("R.mc", "R.l1", "c_ul1", "l1", "mc", "l2", "c_ll0", "R.l2")]
        c = P[lip].mean(0) + [0, 0, -.020]
        V = np.concatenate([P[lip], [c]])
        Q = [[i, 8, (i + 1) % 8, (i + 1) % 8] for i in range(8)]
        mor = {}
        for n, d in self.moves.items():
            m = d[lip]
            if np.abs(m).max() > 1e-5:
                mor[n] = np.concatenate([m, [m.mean(0) * .9]]) * self.move.k
        f = np.array(Q)
        cr = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        if cr[1:3, 2].sum() < 0 and False:
            f = f[:, ::-1]
        f = self._facing(V, f, np.array([0, 0, 1.0]))
        self.kit.add(self.move.head(V), self.bone("head"), f, PL.key("flat", (.085, .018, .022)), "mouth", 93, None, mor)
        w = abs(P[r["l1"], 0]) * .98
        y, z = P[r["c_ul1"], 1], P[r["c_ul1"], 2]
        T_ = np.array([[-w, y + .0100, z - .0150], [0, y + .0100, z - .0095], [w, y + .0100, z - .0150], [-w * .96, y + .0022, z - .0152], [0, y + .0020, z - .0098], [w * .96, y + .0022, z - .0152]])
        f = self._facing(T_, np.array([[0, 1, 4, 3], [1, 2, 5, 4]]), np.array([0, 0, 1.0]))
        up = {n: np.repeat((self.moves[n][[r["c_ul1"]]] * [.4, .7, .4]) * self.move.k, 6, 0) for n in ("mouthSmileLeft", "mouthSmileRight", "mouthPucker", "mouthFunnel", "mouthLeft", "mouthRight") if n in self.moves}
        show = np.zeros((6, 3))
        show[:, 1] = [-.0020] * 3 + [-.0072, -.0078, -.0072]
        show[:, 2] = .0035
        for n, k in (("jawOpen", 1.0), ("mouthFunnel", .5), ("mouthSmileLeft", .50), ("mouthSmileRight", .50), ("mouthUpperUpLeft", .30), ("mouthUpperUpRight", .30)):  # a big smile shows them
            up[n] = up.get(n, 0) + show * k * self.move.k
        teeth = np.array([.80, .77, .70]) * (1 - .3 * self.ch.values.get("teeth.stains", 0))
        self.kit.add(self.move.head(T_), self.bone("head"), f, PL.key("flat", teeth), "teeth", 94, None, up)

    @staticmethod
    def _facing(V, F, d):
        """Every face turned towards a direction."""
        F = np.asarray(F).copy()
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        t = n @ d < 0
        F[t] = np.where((F[t][:, 2] == F[t][:, 3])[:, None], F[t][:, [0, 2, 1, 1]], F[t][:, ::-1])
        return F

    def ears(self):
        """A small wedge with a rim and a hollow. Height, width and stand-off follow the person's ears."""
        X, F, ch = T.template(), self.face, self.ch
        names = [n for n in T.HEAD if n[0] == "E"]
        B = X.head_B[[X.head[n] for n in names]]
        E, M = np.asarray(B @ ch.shape.V, float), np.asarray(B @ self.b.V, float)
        i = {n: k for k, n in enumerate(names)}
        ratio = lambda f: float(np.clip(max(f(E) / max(f(M), 1e-6), 0) ** 1.2, .72, 1.45))
        tall = ratio(lambda P: P[i["E2"], 1] - P[i["E4"], 1])
        wide = ratio(lambda P: P[i["E0"], 2] - P[i["E3"], 2])
        out = ratio(lambda P: P[i["E3"], 0] - P[i["E0"], 0])
        h = .0500 * F.f["ears"] * tall
        c = np.array([0, F.E[1] - .017, .5 * (F.P[F.row["t2"], 2] + F.P[F.row["s2"], 2]) - .014])
        shape = {  # back, up, out in parts of the height
            "a": (-.17, .30, .0), "b": (-.12, -.36, .0), "t": (.10, .54, .10), "c": (.40, .30, .25 * out), "d": (.33, -.12, .19 * out), "l": (.02, -.50, .06), "k": (.10, .03, .02), "m": (.24, .22, -.05), "n": (.12, -.26, -.05)}
        point = float(ch.values.get("ears.pointed", 0)) + .8 * float(ch.values.get("ears.elf_length", 0))
        if point > .02:
            g = min(point, 2.2)
            shape["t"], shape["c"] = (.10 + .30 * g, .54 + .52 * g, .12 + .16 * g), (.40, .22, .25 * out)
        k = list(shape)
        Q = np.array([shape[n] for n in k]) * h
        lean = np.radians(12)
        back, up = Q[:, 0] * wide * np.cos(lean) + Q[:, 1] * np.sin(lean), Q[:, 1] * np.cos(lean) - Q[:, 0] * np.sin(lean)
        P = np.stack([Q[:, 2], c[1] + up, c[2] - back], 1)
        S = geom.Surface(F.P, self._head_faces())
        d, tri = S.raycast(P * [0, 1, 1], np.tile([1.0, 0, 0], (len(P), 1)), 1e-5, .3)
        d = np.where(tri >= 0, d, np.nan)
        if np.isnan(d[[0, 1, 6]]).all():  # the skull of a lizard is narrower than the place of an ear
            d[:] = .6 * F.P[:, 0].max()
        base = np.where(np.isnan(d), np.nanmean(d[[0, 1, 6]]), d)
        base = .5 * base + .5 * np.nanmean(base[[0, 1, 6]])
        base[[0, 1, 7, 8]] = np.where(np.isnan(d), base, d)[[0, 1, 7, 8]]
        P[:, 0] += base
        n = {a: j for j, a in enumerate(k)}
        fs = [[n[x] for x in q] for q in ("atk", "tck", "cdk", "dlk", "lbk", "bak", "tmc", "cmnd", "dnl", "amt", "lnb")]
        f = T.quads(T.oriented(fs, P))
        lift = np.array([-.13] * 6 + [-.04] * 5)
        lift[5] = -.02
        keys = [self.skin] * len(f)
        self.lobe = {"L": P[n["l"]], "R": P[n["l"]] * [-1, 1, 1]}
        if self.hooded:
            return
        for s in () if beings.earless(ch) else (1, -1):
            self.kit.add(self.move.head(P * [s, 1, 1]), self.bone("head"), f if s > 0 else f[:, ::-1], keys, "ear", 95, lift=lift)

    def whiskers(self):
        """A beard longer than stubble: the planes of the lower face, lifted, with a point of its own when it is long."""
        b, F = self.beard, self.face
        if b is None or b["longest"] < 3.0:
            return
        mm = {k: max(v, 0) for k, v in b["mm"].items()}
        want = {"moustache": mm.get("moustache", 0), "fold": min(mm.get("moustache", 0), mm.get("cheek", 0)), "chin": mm.get("chin", 0), "jaw": mm.get("jaw", 0), "whisker": mm.get("cheek", 0) * .9, "burn": min(mm.get("cheek", 0), mm.get("jaw", 0)), "under": min(mm.get("chin", 0), mm.get("jaw", 0)) * .6}
        H = np.full(self.sk.n, -1)
        H[F.rows] = np.arange(len(F.rows))
        f = [(H[q], want.get(t[1], 0)) for q, t in zip(self.sk.F, self.sk.tag) if t[0] == "head" and want.get(t[1], 0) > 2.0]
        if not f:
            return
        q, size = np.array([x[0] for x in f]), np.array([x[1] for x in f])
        lift = np.zeros(len(F.P))
        for a, s_ in zip(q, size):
            lift[a] = np.maximum(lift[a], s_)
        N = geom.vertex_normals(F.P, self._head_faces())
        e = np.sort(np.concatenate([q[:, [k, (k + 1) % 4]] for k in range(4)]), 1)
        e = e[e[:, 0] != e[:, 1]]
        u, c = np.unique(e, axis=0, return_counts=True)
        rim = np.zeros(len(F.P), bool)
        rim[u[c == 1].ravel()] = True
        o = np.clip(.0030 + lift * .00042, .0035, .013)
        P = F.P + N * np.where(rim, .0016, o)[:, None]
        long = max(mm.get("chin", 0) - 14, 0) * .001
        if long:
            down = {"c_chin": 1.0, "c_chb": .92, "j3": .62, "c_men": .30, "ch1": .22, "j2": .16}
            for n, k in down.items():
                for s_ in ("",) if n.startswith("c_") else ("", "R."):
                    r = F.row[s_ + n]
                    P[r] += np.array([0, -k * long, k * long * .10])
                    if n == "j3":
                        P[r, 0] *= 1 - min(3.0 * long, .55)
        mor = {n: d * self.move.k for n, d in self.moves.items()}
        tint = np.where([len({self.face.names[i].split(".")[-1] for i in a} & {"c_ul0", "l0", "c_sub"}) > 1 for a in q], .03, 0) + .07 * np.where(np.arange(len(q)) % 2 == 0, 1, -1)  # light and dark locks, or the beard is one flat mask
        self.kit.add(self.move.head(P), self.bone("head"), q, self.beard_key, "beard", 96, None, mor, lift=tint)

    def beard_numbers(self):
        from ..hair import facial

        b = facial.beard_params(self.ch)
        if not b.get("any"):
            return None
        mm = {k: float(b[k]) * 1.0 for k in ("moustache", "chin", "jaw", "cheek") if k in b}
        longest = max(mm.values(), default=0)
        cover = float(np.clip(b.get("cover", 1), 0, 1.4))
        if cover < .6 and longest >= 3.0:  # thin single hairs are a shade on the skin, not a closed volume
            mm = {k: min(x, 2.9 * cover) for k, x in mm.items()}
            longest = max(mm.values())
        return dict(mm=mm, longest=longest, stubble=float(np.clip(.25 + .5 * min(longest, 2) / 2, 0, .75)) * min(cover, 1) if longest < 3.0 else .35, raw=b)

    # ---- the look on the face
    def attitude(self, V):
        """Bakes a light expression into the resting face, so that not everybody looks the same. Blinking still ends at closed lids."""
        ch, kit = self.ch, self.kit
        name, strong = self.v.get("attitude", "auto"), 1.0
        if name == "auto":
            strong = .55  # nobody asked for a mood: a hint of one
            ex = ch.expression() or {}
            if max([abs(float(x)) for x in ex.values()] or [0]) > .12:
                return V  # the person already shows a feeling
            r = ch.rng("low poly", "attitude").random()
            names, share = zip(*AUTO)
            name = names[int(np.searchsorted(np.cumsum(share) / np.sum(share), r))]
        w = {}
        for k, x in ATTITUDES[name].items():
            for s in ("",) if k in head.MORPHS else ("Left", "Right"):
                w[k + s] = x * strong
        side = -1 if ch.rng("low poly", "side").random() < .5 else 1
        if side < 0:
            w = {k.replace("Left", "@").replace("Right", "Left").replace("@", "Right"): x for k, x in w.items()}
        V, lids = V.copy(), {"Left": np.zeros_like(V), "Right": np.zeros_like(V)}
        for k, x in w.items():
            for i, d in kit.morphs.get(k, ()):
                V[i] += x * d
                if k.startswith("eye"):
                    np.add.at(lids["Left" if k.endswith("Left") else "Right"], i, x * d)
        for s, d0 in lids.items():
            kit.morphs["eyeBlink" + s] = [(i, d - d0[i]) for i, d in kit.morphs.get("eyeBlink" + s, ())]
        self.mood = name
        return V

    @staticmethod
    def out_of(V, F):
        """Every face of a small convex body turned away from its middle."""
        F = T.quads(F)
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        t = (n * (V[F].mean(1) - V.mean(0))).sum(1) < 0
        F[t] = np.where((F[t][:, 2] == F[t][:, 3])[:, None], F[t][:, [0, 2, 1, 1]], F[t][:, ::-1])
        return F

    def measure(self):
        """The skin from the bare sole to the top of the skull gets exactly the height of the person (times the size of the design)."""
        kit, q = self.kit, self.move.H / max(self.high - self.low, 1e-6)
        kit.V = [x * q for x in kit.V]
        kit.morphs = {k: [(i, d * q) for i, d in x] for k, x in kit.morphs.items()}
        self.move.scale(q)
        self.low, self.high = self.low * q, self.high * q

    # ---- one mesh
    def finish(self, scene):
        from . import lite

        kit = self.kit
        self.measure()
        V, W, F = kit.arrays()
        V = self.attitude(V)
        self.region = np.concatenate([self.region, np.full(len(F) - len(self.region), "")])
        crowd = self.budget < CROWD
        if not crowd and kit.triangles() > 1.03 * self.budget:
            V, W, F = lite.thin(self, V, W, F, self.budget)
        src, F2, N, uv = self.paint(V, F)
        if crowd:
            lite.bake(self, V, F, uv)
            V, W, F = lite.thin(self, V, W, F, self.budget, True)
            src, F2, N, uv = self.paint(V, F, face=False)
        return self.output(scene, V, W, F, src, F2, N, uv)

    def paint(self, V, F, face=True):
        """Shading, painted light and picture coordinates: (source of every new point, faces, normals, uv per corner)."""
        kit, pic, v = self.kit, self.pic, self.v
        hard = np.concatenate(kit.hard)
        facets = float(v["facets"])
        crease = np.interp(facets, [0, .35, .7, 1], [80, 44, 22, .0])
        part = np.array(kit.part)
        src, F2, N = split(V, F, hard, np.where(part == "hair", crease * .62, crease))
        s = painted_light(V, F, N, src, float(np.ptp(V[F.ravel(), 1])), float(v["light"])) + np.concatenate(kit.light)[src] * float(v["light"])
        lift = np.concatenate(kit.lift)
        sc = s[F2] + lift[:, None]
        if facets > .85:  # one light value per face as well
            sc = np.repeat(sc.mean(1, keepdims=True), 4, 1)
        uv = np.concatenate(kit.uv)
        on = (part == "skin") & ~np.isnan(uv[:, 0, 0])
        if face:
            corner = np.arange(on.sum() * 4).reshape(-1, 4)
            H = np.full(len(V), -1)
            H[self.face.rows] = np.arange(len(self.face.rows))
            h = H[F[on].reshape(-1)]
            names = np.array([n.split(".")[-1] for n in self.face.names])
            val = lambda who: np.isin(names[h], who).astype(np.float32)
            reg = np.repeat(self.region[np.nonzero(on)[0]], 4)
            regions = {"lips": np.isin(reg, ("lip_up", "lip_low")).astype(np.float32), "lid": np.where(reg == "lid_up", val(T.EYE), 0), "beard": val(self.beard_points()) if self.beard else 0 * h.astype(np.float32)}
            real, self.face.real = self.face.real, self.face.real[h]
            facepaint.face(pic, self, uv[on].reshape(-1, 2), corner, sc[on].reshape(-1), regions)
            self.face.real = real
        uv[on] = pic.area_uv(PL.FACE, uv[on][..., 0], uv[on][..., 1])
        todo = np.isnan(uv[:, 0, 0])
        cells = np.array([pic.cell(k) if k is not None else 0 for k in kit.key])
        uv[todo] = pic.swatch_uv(cells[todo][:, None], sc[todo], np.array([0, 1, .5, .2])[None])
        self.small_pictures(uv, sc, F)
        tri = F[:, 2] == F[:, 3]
        uv[tri, 3] = uv[tri, 2]
        return src, F2, N, uv

    def small_pictures(self, uv, sc, F):
        """Paints the faces that show several colours of cloth, each with its own light, and gives them their place in the texture."""
        kit, pic = self.kit, self.pic
        if not kit.cells:
            return
        area = sum(c.size / 4 for c, _ in kit.cells.values())
        k = min(1.0, (.80 * pic.free() / area) ** .5)
        jobs = []
        for f, (c, keys) in kit.cells.items():
            h, w = c.shape[0] // 2, c.shape[1] // 2
            if k < 1:
                h2, w2 = max(3, int(h * k)), max(3, int(w * k))
                c = c[np.minimum(((np.arange(2 * h2) + .5) * h / h2).astype(int), 2 * h - 1)][:, np.minimum(((np.arange(2 * w2) + .5) * w / w2).astype(int), 2 * w - 1)]
                h, w = h2, w2
            jobs.append((f, c, h, w, keys))
        jobs.sort(key=lambda j: -j[2])
        sub, light, spot = [], [], []
        for f, c, h, w, keys in jobs:
            at = pic.place(w, h)
            if at is None:
                continue
            i, j = np.meshgrid(np.arange(w), np.arange(h))
            t = bool(F[f, 2] == F[f, 3])
            light.append(shares((i / max(w - 1, 1)).ravel(), (j / max(h - 1, 1)).ravel(), np.full(w * h, t)) @ sc[f])
            sub.append(np.stack([c[a::2, b::2].ravel() for a in (0, 1) for b in (0, 1)], 1))
            spot.append((at, w, h))
            x, y = at[0] + .5 + np.array([0, 1, .5 if t else 1, .5 if t else 0]) * (w - 1), at[1] + .5 + (1 - np.array([0, 0, 1, 1])) * (h - 1)
            uv[f] = np.stack([x / pic.size, 1 - y / pic.size], 1)
        sub, light = np.concatenate(sub), PL.steps(np.clip(np.concatenate(light), 0, 1), pic.tones)
        col = np.zeros((len(sub), 3))
        for n in np.unique(sub):
            share = (sub == n).mean(1)
            m = share > 0
            key = jobs[0][4][n]
            col[m] += share[m, None] * pic.tone(key, light[m])
        k = 0
        for (x, y), w, h in spot:
            pic.im[y:y + h, x:x + w] = col[k:k + w * h].reshape(h, w, 3)[::-1]
            k += w * h

    def beard_points(self):
        """Names of the head points that carry beard shadow."""
        mm = self.beard["mm"]
        out = []
        if mm.get("moustache", 0) > 0:
            out += ["l0", "c_ul0", "c_sub"]
        if mm.get("chin", 0) > 0:
            out += ["c_ll1", "l3", "ch1", "c_men", "c_chin", "j3", "c_chb"]
        if mm.get("jaw", 0) > 0 or mm.get("cheek", 0) > 0:
            out += ["j2", "j1", "k4", "j0"]
        if mm.get("cheek", 0) > 0:
            out += ["k3"]
        return out

    def output(self, scene, V, W, F0, src, F, N, uv):
        kit = self.kit
        name = "lowpoly"
        push = None
        if float(self.v["outline"]) > 0:
            from . import lite

            f, way = lite.outline(self, V, F0)
            use, g = np.unique(f, return_inverse=True)
            push = np.concatenate([np.zeros((len(src), 3)), way[use]])
            c = self.v["outline_color"]
            tone = self.pic.swatch_uv(np.array([[self.pic.cell(PL.key("flat", linear(c) if c else (.012, .010, .013)))]]), np.full((1, 4), .5), np.array([[0, 1, .5, .2]]))
            F, uv = np.concatenate([F, g.reshape(-1, 4) + len(src)]), np.concatenate([uv, np.where((f[:, 2] == f[:, 3])[:, None, None], tone[:, [0, 1, 2, 2]], tone)])
            src, N = np.concatenate([src, use]), np.concatenate([N, geom.normalize(way[use])])
        ground = float(V[np.unique(F0[~np.isin(kit.part, ("hair", "thing", "being"))]), 1].min())  # a tail or a staff may hang lower than the feet
        lift = -ground
        self.move.shift(lift)
        V = V + [0, lift, 0]
        # at most four bones per point
        w = W[src]
        o = np.argsort(-w, 1)[:, :4]
        x = np.take_along_axis(w, o, 1)
        x[x < .02] = 0
        x /= x.sum(1, keepdims=True)
        n = len(src)
        Ws = sp.csr_matrix((x.ravel(), (np.repeat(np.arange(n), 4), o.ravel())), shape=(n, len(self.bones)))
        Ws.eliminate_zeros()
        inv = [[] for _ in range(len(V))]
        order = np.argsort(src, kind="stable")
        start = np.searchsorted(src[order], np.arange(len(V) + 1))
        mor = {}
        for k in head.MORPHS:
            if k not in kit.morphs:
                continue
            d = np.zeros((len(V), 3))
            for i, x_ in kit.morphs[k]:
                np.add.at(d, i, x_)
            d = d[src]
            i = np.nonzero(np.abs(d).max(1) > 2e-5)[0]
            mor[k] = (i.astype(np.int32), d[i].astype(np.float32))
        flat, inv_ = np.unique(np.round(uv.reshape(-1, 2), 6), axis=0, return_inverse=True)
        uvF = inv_.reshape(-1, 4).astype(np.int32)
        tex = scene.add_texture(name + "_color", self.pic.bytes(), "srgb")
        mat = scene.add_material(Material(name, "plain", (1.0, 1.0, 1.0), .88, 0.0, 1.0, {"base_color": tex}, {"specular": .25}))
        X = V[src] if push is None else V[src] + push
        M = Mesh(name, "body", X.astype(np.float32), F.astype(np.int32), flat.astype(np.float32), uvF, mat, Ws, mor, N.astype(np.float32), meta={"flat": False, "stylized": self.move.style["id"]})
        scene.add_mesh(M)
        scene.skeleton = self.little.skeleton()
        scene.meta["low_poly"] = {"style": self.move.style["id"], "triangles": int((1 + (F[:, 2] != F[:, 3])).sum()), "crowd": self.budget < CROWD, "colours": len(self.pic.cells), "texture": self.pic.size,
                                  "body_height": round(self.high - self.low, 4), "sole": round(self.low - ground, 4), "attitude": getattr(self, "mood", "")}
        return M


BROW_W = 6.0
CROWD = 700  # below this budget the face is only a picture
ATTITUDES = {  # small amounts of the face shapes; without Left or Right = both sides
    "neutral": {},
    "friendly": dict(mouthSmile=.40, browOuterUp=.15, eyeSquint=.08),
    "cheerful": dict(mouthSmile=.70, browInnerUp=.20, browOuterUp=.30, eyeSquint=.12),
    "gentle": dict(mouthSmile=.26, browInnerUp=.40, eyeSquint=.05),
    "confident": dict(mouthSmileLeft=.60, mouthSmileRight=.14, browDownRight=.30, browOuterUpLeft=.50),
    "determined": dict(browDown=.68, mouthPress=.4, eyeSquint=.12),
    "serious": dict(browDown=.34, mouthFrown=.20, eyeSquint=.05),
    "grumpy": dict(browDown=.95, mouthFrown=.70, eyeSquint=.20),
    "curious": dict(browOuterUpLeft=.85, browOuterUpRight=.10, eyeWide=.15, mouthSmile=.14),
    "sly": dict(mouthSmileLeft=.72, browDownLeft=.40, browOuterUpRight=.50, eyeSquint=.22),
    "shy": dict(browInnerUp=.70, mouthSmile=.16, mouthPress=.25),
    "worried": dict(browInnerUp=1.0, mouthFrown=.45, eyeWide=.20),
    "sleepy": dict(eyeBlink=.30, browOuterUp=.10, mouthSmile=.05),
    "surprised": dict(eyeWide=.75, browInnerUp=.60, browOuterUp=.60, jawOpen=.12),
}
AUTO = (("friendly", 3), ("gentle", 2), ("confident", 2), ("determined", 1.6), ("cheerful", 1.6), ("serious", 1.6), ("curious", 1.2), ("neutral", .8), ("sly", .7), ("shy", .7), ("sleepy", .4), ("grumpy", .4))
