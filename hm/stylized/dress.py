"""Puts the wardrobe on the low-poly body.

Every garment is looked at with rays (wardrobe.py). Where a sleeve, a leg or a hem ends the body gets a row of points, so the border is an edge of
the mesh. A face belongs to the outermost garment on it; its points move out as far as the cloth stands off, and every border gets a rim, so
clothes have a thickness and the figure stays closed. Faces that show more than one colour (a tie, a neckline, stripes) get a small picture."""
from __future__ import annotations

import cv2
import numpy as np

from .. import geom
from . import body, palette as PL, template as T, wardrobe as WR

TAILORED = ("one_piece", "outer", "mid", "top", "bottom")
_u, _v = np.meshgrid((np.arange(4) + .5) / 4, (np.arange(4) + .5) / 4)
GRID = np.stack([_u.ravel(), _v.ravel()], 1)


def shares(u, v, tri):
    """Shares of the four corners at places u, v (0..1) of faces, split like renderers do (0-1-2, 0-2-3). A triangle has its third corner over the middle."""
    low = v <= u
    q = np.stack([np.where(low, 1 - u, 1 - v), np.where(low, u - v, 0), np.where(low, v, u), np.where(low, 0, v - u)], -1)
    b = np.clip(u - .5 * v, 0, 1 - v)
    t = np.stack([1 - v - b, b, v, 0 * v], -1)
    return np.where(np.asarray(tri)[..., None], t, q)


class Worn:
    """One garment on this person."""

    def __init__(self, item, style, shoe=False):
        self.item, self.style, self.slot, self.layer = item, style, style.get("slot", item.slot), style.get("layer", item.layer)
        self.cut, self.look = WR.cut(item), WR.look(item, style)
        self.sheer = self.look.sheer
        self.shoe = shoe
        self.skirt = None if shoe or item.moves != "cloth" else self.cut.skirt


class Dress:
    def __init__(self, fig):
        from ..outfit import wear

        self.fig, ch = fig, fig.ch
        self.cloth, self.things, self.chains, self.shoe = [], [], [], None
        for it, st in sorted(wear.chosen(ch), key=lambda w: (w[1].get("layer", w[0].layer), w[0].id)):
            s = st.get("slot", it.slot)
            if s in ("ring", "piercing"):
                continue
            if s == "necklace":
                self.chains.append((it, st))
                continue
            if it.moves == "rigid" or s in ("back", "held", "held_left", "eyewear", "earrings", "head"):
                self.things.append((it, st))
                continue
            g = Worn(it, st, s == "shoes")
            if g.shoe:
                self.shoe = g
            self.cloth.append(g)
        for i, g in enumerate(self.cloth):  # a shirt under dungarees or tucked into trousers does not hang out below them
            if g.skirt and any(q.layer > g.layer and q.slot in ("bottom", "one_piece") and not q.sheer and self._holds(q) for q in self.cloth[i + 1:]):
                g.skirt = None
        self.keys, self._n = [fig.skin], {fig.skin: 0}  # colour numbers, 0 = skin

    @staticmethod
    def _holds(q):
        """True when garment q goes round the hips, so that nothing can hang out from under it"""
        return q.skirt is not None or all(q.cut.spans["leg." + s] for s in body.SIDES)

    def number(self, key):
        if key not in self._n:
            self._n[key] = len(self.keys)
            self.keys.append(key)
        return self._n[key]

    def blend(self, a, b, k=.55):
        """Number of the colour that shows when thin cloth b lies over a."""
        A, B = np.array(self.keys[a][1:4]), np.array(self.keys[b][1:4])
        return self.number(PL.key("cloth", A * (1 - k) + B * k))

    # ---- rows of the body mesh where clothes end
    def rows(self):
        arms, legs, torso = {}, {}, []
        for q in body.SIDES:
            a, l = [], []
            for g in self.cloth:
                s = g.cut.spans["arm." + q]
                a += [x for x in s if .34 < x < 1.93] if s else []
                s = g.cut.spans["leg." + q]
                if s and not (g.skirt and s[1] < 1.0):
                    l += [x for x in s if .36 < x < 1.90]
                elif g.skirt:
                    pass
            arms[q] = _fit(body.ARM_ROWS, a, .17, {1.0}, .02)
            legs[q] = _fit(body.LEG_ROWS, l, .17, {1.0}, .02)
        lo_hi = []
        for g in self.cloth:
            a, b = g.cut.spans["torso.L"], g.cut.spans["torso.R"]
            for k in (0, 1):
                e = np.nanmean([a[k], b[k]], 0) if np.isfinite([a[k], b[k]]).any(0).sum() > 3 else None
                if e is not None and np.isfinite(e).sum() > 3:
                    m = float(np.nanmedian(e))
                    if .885 < m < 1.285:
                        lo_hi.append((m, tuple(np.round(np.clip(np.where(np.isfinite(e), e, m), m - .05, m + .05), 2).tolist())))
        base = [(y, tuple([y] * 7)) for y in list(T.TORSO_ROWS.values())]
        taken = set()
        for m, e in sorted(lo_hi):
            near = [i for i, (y, _) in enumerate(base) if abs(y - m) < .024 and i in taken]
            if near:
                continue
            i = min(range(1, len(base) - 1), key=lambda i: abs(base[i][0] - m) + (9 if i in taken else 0))
            if abs(base[i][0] - m) < .06 and i not in taken:
                base[i] = (m, e)
            else:
                base.append((m, e))
                base.sort(key=lambda r: r[0])
                taken = {j for j in range(len(base)) if base[j][0] in {x for x, _ in lo_hi}}
                continue
            taken.add(i)
        R = np.array([e for _, e in base])
        for i in range(1, len(R)):
            R[i] = np.maximum(R[i], R[i - 1] + .018)
        R[-1] = np.maximum(R[-1], R[-2] + .018)
        rows = tuple(tuple(np.round(r, 3).tolist()) for r in R) + (body.default_rows()[-1],)
        return rows, (arms["L"], arms["R"]), (legs["L"], legs["R"])

    # ---- rays
    def _points(self, g):
        """Places of all mesh points on the body garment g was made on, and the way outwards there."""
        fig, c = self.fig, g.cut
        sk = fig.sk
        if getattr(self, "_of", None) is None:
            self._of = {}
        if c.name not in self._of:
            P, C = np.asarray(sk.B @ c.R, float), np.asarray(sk.C @ c.R, float)
            kind = self.kind
            D = np.where(np.isin(kind, ("torso", "arm", "leg"))[:, None], P - C, np.asarray(sk.B @ c.N, float))
            D[kind == "torso", 1] = 0
            PP, DD = [P], [geom.normalize(D)]
            for q in body.SIDES:
                B = body.foot_points()[q]
                f = np.asarray(B @ c.R, float)
                PP.append(np.concatenate([f[:8], f[:8], f[8:]])), DD.append(np.concatenate([_round(f[:8])] * 2 + [geom.normalize(np.asarray(B @ c.N, float))[8:]]))
            n = self.count - sum(len(p) for p in PP)
            self._of[c.name] = np.concatenate(PP + [np.full((n, 3), np.nan)]), np.concatenate(DD + [np.zeros((n, 3))])
        P, D = self._of[c.name]
        if g.shoe:  # soles lie below the foot
            P = P.copy()
            sole = float(g.item.info.get("sole", .015) or .015)
            for k in self.foot_at.values():
                low = P[k:k + 8, 1]
                P[k:k + 8, 1] = low - .012 - min(sole, .014) + .002
                P[k + 8:k + 16, 1] = low + .001
        return P, D

    def _cast(self, g, part, P, D):
        off, tri, w = np.full(len(P), np.nan), np.full(len(P), -1), np.zeros((len(P), 3))
        for p in np.unique(part):
            name = self.parts[p]
            if name == "hand":
                continue
            m = np.nonzero((part == p) & np.isfinite(P[:, 0]))[0]
            if g.skirt and ("leg" in name or "foot" in name):  # the hanging part is made on its own
                m = m[P[m, 1] < g.skirt["low"] - .02]
            if g.shoe and name[:3] not in ("leg", "foo") or name[:4] == "foot" and g.slot not in ("shoes", "socks", "legwear"):
                continue
            if len(m):
                off[m], tri[m], w[m] = g.cut.cast(name.replace("foot", "leg"), P[m], D[m], min(g.cut.reach, .13) if "arm" not in name else None)
        return off, tri, w

    def see(self, f, w):
        """What one sees from outside at places on faces f (n,) with corner shares w (n, 4): colour numbers, and per garment where it is (garments, n)."""
        cur = np.zeros(len(f), int)
        hit = np.zeros((len(self.cloth), len(f)), bool)
        height = np.zeros(len(f))  # of the outermost cloth, to find the edges of lapels and pockets
        self.seam = np.zeros(len(f), bool)  # and where its seams are
        c, part = self.F[f], self.fpart[f]
        for i, g in enumerate(self.cloth):
            P, D = self._points(g)
            p, d = np.einsum("nk,nkd->nd", w, P[c]), geom.normalize(np.einsum("nk,nkd->nd", w, D[c]))
            off, tri, b = self._cast(g, part, p, d)
            m = np.nonzero(tri >= 0)[0]
            if not len(m):
                continue
            k = g.look.at(tri[m], b[m], p[m], d[m])
            m, k = m[k >= 0], k[k >= 0]
            num = np.array([self.number(g.look.key(j)) for j in range(len(g.look.col))])[k]
            if g.slot in TAILORED and not g.sheer:
                self.seam[m] = g.look.line(tri[m], b[m])
            if g.sheer:
                pair = np.stack([cur[m], num], 1)
                for a, b_ in np.unique(pair, axis=0):
                    num[(pair[:, 0] == a) & (pair[:, 1] == b_)] = self.blend(a, b_)
            cur[m], hit[i, m] = num, True
            height[m] = off[m] if g.slot in TAILORED else 0
            if g.slot not in TAILORED:
                self.seam[m] = False
        return cur, hit, height

    def deep(self, c):
        """Numbers of the colours for lines on colours c."""
        out = np.empty_like(c)
        for n in np.unique(c):
            k = self.keys[n]
            x = np.array(k[1:4])
            out[c == n] = n if n == 0 else self.number(PL.key(k[0], x * .52 if PL.lch(x)[0] > .42 else np.minimum(x * 2.1 + .012, 1)))
        return out

    # ---- the body with everything on it
    def build(self):
        """Fills the kit with skin, clothes, hands and feet. Returns what the face needs: tags and which faces belong to the face picture."""
        fig = self.fig
        sk, kit, mv, F0 = fig.sk, fig.kit, fig.move, fig.face
        self.kind = np.array([w[0].split(".")[0] for w in sk.where])
        V, W, Fs, tags, out = [fig.V], [fig.W], [sk.F], list(sk.tag), [fig.out]
        n = len(fig.V)
        self.foot_at = {}
        for q in body.SIDES:
            a = sk.rings["leg"][q][-1]
            P, D, f, kind, o = fig.foot(q, fig.V[a])
            Fs.append(np.where(f < 8, a[np.minimum(f, 7)], f - 8 + n)), V.append(P), W.append(D), out.append(o)
            tags += [("foot", q, k) for k in kind]
            self.foot_at[q] = n
            n += len(P)
        fingers = fig.fingers()
        hands = {}
        for q in body.SIDES:
            w = sk.rings["arm"][q][-1]
            P, D, f = body.hand(fig.ch, mv, q, fig.V[w], fig.V[w[0]] - fig.V[w].mean(0), fingers)
            cuts = {"mitten": 2, "three": 3, "four": 4, "five": 5}[fingers]
            tags += [("hand", q, "palm" if max(x) < 6 + 6 + 2 * cuts else "finger") for x in f]
            f = np.where(f < 6, w[np.minimum(f, 5)], f - 6 + n)
            Fs.append(f), V.append(P), W.append(D)
            nn = geom.vertex_normals(np.concatenate([fig.V, P]), np.where(f >= n, f - n + len(fig.V), f))[len(fig.V):]
            out.append(nn)
            hands[q] = n
            n += len(P)
        self.count = n
        V, W, F, out = np.concatenate(V), np.concatenate(W), np.concatenate(Fs), np.concatenate(out)
        self.F, self.tags = F, tags
        tri = F[:, 2] == F[:, 3]
        # which cloth can lie on a face
        self.parts, code = [], {}

        def part(name):
            if name not in code:
                code[name] = len(self.parts)
                self.parts.append(name)
            return code[name]

        def of(t):
            k = t[0]
            if k == "torso":
                return part("torso")
            if k == "chest":
                return part("torso" if t[2] in (0, 5) else "torso+arm." + t[1])
            if k == "yoke":
                return part("torso+arm." + t[1])
            if k == "arm":
                return part("torso+arm." + t[1] if t[2] < 0 else "arm." + t[1])
            if k == "leg":
                return part("torso+leg." + t[1] if t[2] < 0 else "leg." + t[1])
            return part({"neck": "torso+head", "head": "head", "foot": "foot." + t[1], "hand": "hand"}[k])

        self.fpart = np.array([of(t) for t in tags])
        m = len(F)
        f16 = np.repeat(np.arange(m), 16)
        ids, hit, _ = self.see(f16, shares(np.tile(GRID[:, 0], m), np.tile(GRID[:, 1], m), tri[f16]))
        ids, hit = ids.reshape(m, 16), hit.reshape(len(self.cloth), m, 16).mean(2)
        group = np.full(m, -1)
        head = np.array([t[0] == "head" for t in tags])
        for i in range(len(self.cloth) - 1, -1, -1):
            if not self.cloth[i].sheer:
                group[(group < 0) & (hit[i] >= .5) & ~head] = i
        main = np.array([np.bincount(r).argmax() for r in ids])
        mixed = np.array([len(np.unique(r)) > 1 and self._differ(r) for r in ids])
        # seams are thin: looked for with more places on the faces of tailored clothes
        some = np.nonzero((group >= 0) & np.isin(group, [i for i, g in enumerate(self.cloth) if g.slot in TAILORED and g.cut.lines is not None]) & ~mixed)[0]
        if len(some) and fig.budget >= 1600:
            a = (np.arange(8) + .5) / 8
            u, v = (x.ravel() for x in np.meshgrid(a, a))
            f64 = np.repeat(some, 64)
            r, _, z = self.see(f64, shares(np.tile(u, len(some)), np.tile(v, len(some)), tri[f64]))
            z = z.reshape(-1, 8, 8)
            other = (self.seam | (r != np.repeat(main[some], 64))).reshape(len(some), 64).mean(1)
            bend = (np.abs(np.diff(z, 2, axis=1)) > .0035).sum((1, 2)) + (np.abs(np.diff(z, 2, axis=2)) > .0035).sum((1, 2))
            mixed[some[(other > .035) & (other < .6) | (bend > 3) & (bend < 40)]] = True
        for i, g in enumerate(self.cloth):  # gloves
            if g.slot == "gloves":
                bare = "fingerless" in g.item.id or "mma" in g.item.id
                on = np.array([t[0] == "hand" and not (bare and t[2] == "finger") for t in tags])
                if not any(x in g.item.id for x in ("left", "right")):
                    group[on], main[on] = i, self.number(g.look.key(g.look.main))
            if g.shoe and (group == i).any():  # shoes have a sole, also where rays from the side miss it
                S, ids_ = g.cut.surface("all")
                for q in body.SIDES:
                    s = np.array([t[0] == "foot" and t[1] == q and t[2] == "sole" for t in tags])
                    p = np.asarray(body.foot_points()[q] @ g.cut.R, float)[:8].mean(0) - [0, .03, 0]
                    t, b, _, _ = S.closest(p[None])
                    k = int(g.look.at(ids_[t], b)[0])
                    group[s], main[s], mixed[s] = i, self.number(g.look.key(k if k >= 0 else g.look.main)), False
                s = np.nonzero(np.array([t[0] == "foot" and t[2] == "wall" for t in tags]))[0]
                s = s if hit[i][s].mean() >= .25 else s[hit[i][s] >= .15]
                group[s] = i
                P = self._points(g)[0]
                p = P[F[s]].mean(1)
                t, b, _, _ = S.closest(p)
                k = g.look.at(ids_[t], b)
                low = hit[i][s] < .75
                main[s[low]] = [self.number(g.look.key(j if j >= 0 else g.look.main)) for j in k[low]]
                mixed[s[low]] = False
            if g.skirt:  # legs under a skirt have its colour, in case a thigh shows through the big flat faces
                P = np.asarray(sk.B @ g.cut.R, float)
                f = np.nonzero(np.array([t[0] == "leg" for t in tags]) & (F < len(P)).all(1))[0]
                c = P[F[f]].mean(1)
                az = np.degrees(np.arctan2(c[:, 0], c[:, 2] - g.skirt["axis"]))
                hem = g.skirt["hem"][np.argmin(np.abs((az[:, None] - WR.ROUND[None] + 180) % 360 - 180), 1)]
                f, c = f[np.isfinite(hem) & (c[:, 1] > np.nan_to_num(hem) + .02)], c[np.isfinite(hem) & (c[:, 1] > np.nan_to_num(hem) + .02)]
                if len(f):
                    S, ids_ = g.cut.surface("all")
                    t, b, _, _ = S.closest(c)
                    k = g.look.at(ids_[t], b)
                    main[f] = np.array([self.number(g.look.key(j if j >= 0 else g.look.main)) for j in k])
                    mixed[f] = False
        # legs that nobody sees under a closed skirt
        gone = np.zeros(m, bool)
        for g in self.cloth:
            if g.skirt and np.isfinite(g.skirt["hem"]).all() and not g.sheer:
                y = np.asarray(sk.B @ g.cut.R, float)[:, 1]
                low = float(np.nanmin(g.skirt["hem"]))
                legs = np.array([t[0] == "leg" and t[2] >= 0 for t in tags])
                gone |= legs & np.array([y[f].min() > low + .10 if (f < len(y)).all() else False for f in F])
        keep = ~gone
        self.stand = self._offsets(group, F, V, tags)
        feet = np.concatenate([V[k:k + 8, 1] for k in self.foot_at.values()])
        fig.low, fig.high = float(feet.min()), float(V[F0.rows, 1].max())  # the bare sole and the top of the skull
        self._add(V, W, F, out, group, main, ids, mixed, keep, tri, tags, head)
        for i, g in enumerate(self.cloth):
            if g.slot == "mask":
                on, inner = self._whole(i, hit, head, V, F)
                main[inner], mixed[inner] = self.number(g.look.key(g.look.main)), False
                self._mask(i, g, V, W, F, on, main, mixed, tri)
            elif g.shoe:
                self._heel(i, g, W)
            else:
                self._hems(i, g, V, W)
        for i, g in enumerate(self.cloth):
            if g.skirt:
                self._skirt(i, g, V)
        if fig.budget >= 1300:
            for it, st in self.chains:
                self._necklace(it, st)
        return tags

    # ---- masks: a shell over the face that follows the jaw
    def _whole(self, i, hit, head, V, F):
        """Faces of the head a mask covers, and those of them where no skin may show: below the nose, in the middle of the cloth or at the chin
        (a mask hangs loose there, so that the way straight out of the skin misses it)"""
        fc, k = self.fig.face, self.fig.move.k
        mid, n = V[F].mean(1), np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]])
        ok = head & (mid[:, 1] < V[fc.rows[fc.row["c_nas"]], 1])
        on, other = head & (hit[i] >= .22), ~head & (hit >= .5).any(0)
        e = np.sort(np.concatenate([F[:, [a, (a + 1) % 4]] for a in range(4)]), 1)
        q = np.tile(np.arange(len(F)), 4)[e[:, 0] != e[:, 1]]
        u, at = np.unique(e[e[:, 0] != e[:, 1]], axis=0, return_inverse=True)
        at, edges = at.reshape(-1), np.bincount(q, minlength=len(F))
        beside = lambda s: np.bincount(q, np.bincount(at, s[q].astype(float), minlength=len(u))[at] - s[q], minlength=len(F))
        for _ in range(3):
            on = on | ok & (beside(on | other) >= np.maximum(edges - 1, 2)) & (beside(on) > 0)
        chin = (np.abs(mid[:, 0]) < .026 * k) & (n[:, 2] > .1 * np.linalg.norm(n, axis=1))
        return on, on & ok & ((beside(on | other) >= edges) | chin) & (hit[i] < .97)

    def _mask(self, i, g, V, W, F, on, main, mixed, tri):
        fig = self.fig
        k = fig.move.k
        fs = np.nonzero(on)[0]
        if not len(fs):
            return
        vs, f = np.unique(F[fs], return_inverse=True)
        f = f.reshape(-1, 4)
        P, D = self._points(g)
        part = np.zeros(len(V), int)
        for q, p in zip(F, self.fpart):
            part[q] = p
        o = self._cast(g, part[vs], P[vs], D[vs])[0]
        o = np.where(np.isfinite(o), np.clip(o, 0, .03), .001)
        e = np.concatenate([f[:, [a, (a + 1) % 4]] for a in range(4)])
        e = np.sort(e[e[:, 0] != e[:, 1]], 1)
        u, c = np.unique(e, axis=0, return_counts=True)
        rim = np.zeros(len(vs), bool)
        rim[u[c == 1].ravel()] = True
        head = np.array([t[0] in ("head", "neck") for t in self.tags])
        N = geom.vertex_normals(V, F[head])[vs]
        X = V[vs] + N * (np.where(rim, np.minimum(o, .002) + .0026, o + .0048) * k)[:, None]
        a, b = np.unique(e, axis=0).T
        for _ in range(4):  # cloth spans nose, lips and chin: no mouth is drawn on it
            s, n = np.zeros_like(X), np.bincount(np.r_[a, b], minlength=len(X))[:, None]
            np.add.at(s, a, X[b]), np.add.at(s, b, X[a])
            Y = .5 * X + .5 * s / np.maximum(n, 1)
            Y += N * np.maximum(np.einsum("nd,nd->n", V[vs] + N * .0032 * k - Y, N), 0)[:, None]
            X = np.where(rim[:, None], X, Y)
        at = np.full(len(V), -1)
        at[vs] = np.arange(len(vs))
        r = at[fig.face.rows]
        mor = {}
        for name, d in fig.moves.items():
            x = np.zeros((len(vs), 3))
            x[r[r >= 0]] = d[r >= 0] * k
            mor[name] = x
        first = len(fig.kit.key)
        fig.kit.add(X, W[vs], f, [self.keys[main[q]] for q in fs], "mask", 97, None, mor)
        fig.kit.V[0][vs[~rim]] -= N[~rim] * .006 * k  # the skin goes back: its quads are folded differently and would cut through
        self.cells(self.see, fs, first, mixed, F, V, tri)

    def _hem(self, i, g, q, V):
        """A trouser leg that ends over the shoe: (ring at the ankle, points of the cloth, height of the hem, how far it hangs down), or None."""
        if g.shoe or g.slot in ("socks", "legwear", "gloves", "mask") or g.slot[:5] == "under" or g.sheer or (g.skirt and not g.skirt.get("flap")):
            return None
        c, s = g.cut, g.cut.spans["leg." + q]
        ring = self.fig.sk.rings["leg"][q][-1]
        if not s or s[1] < 1.88 or i not in self.stand or not np.isin(ring, self.stand[i][0]).all():
            return None
        U = c.V[c.T[c.share[:, WR.PARTS.index("leg." + q)] > .5]].reshape(-1, 3)
        ankle = c.tubes["leg." + q][0][-1][:, 1].mean()
        hem = np.percentile(U[:, 1], .5)
        if hem > 1.25 * ankle:  # ends above the ankle
            return None
        return ring, U, hem, (V[ring, 1].mean() - self.fig.low) * float(np.clip(1 - .42 * hem / ankle, .4, .9))

    def _hems(self, i, g, V, W):
        """The end of a trouser leg hangs over the shoe."""
        fig, c = self.fig, g.cut
        for q in body.SIDES:
            h = self._hem(i, g, q, V)
            if h is None:
                continue
            ring, U, hem, drop = h
            P0 = c.tubes["leg." + q][0][-1]
            U = U[U[:, 1] < hem + .03]
            wide = np.clip(np.ptp(U[:, [0, 2]], axis=0) / np.ptp(P0[:, [0, 2]], axis=0), 1.12, 3.2)
            skin, P = V[ring], self.pos[i, ring]
            m = skin.mean(0)
            Q = m + (skin - m) * [wide[0], 1, wide[1]]
            Q[:, 1] = np.maximum(P[:, 1].mean() - drop, fig.low + .006)
            D = geom.normalize((Q - m) * [1, 0, 1])
            rad = lambda X: np.linalg.norm((X - m)[..., [0, 2]], axis=-1)
            rq, rp = np.maximum(rad(Q), rad(P) * 1.04), rad(P)
            far = np.minimum(.17 * fig.move.foot, np.where(D[:, 0] * m[0] < 0, np.abs(m[0]) / np.maximum(np.abs(D[:, 0]), 1e-6), 9))
            # going down, the cloth keeps clear of the shoe; where the instep comes too far out the hem rests on it
            s_ = np.linspace(0, 1, 7)[:, None]
            y, r = P[None, :, 1] + (Q[:, 1] - P[:, 1])[None] * s_, rp[None] + (rq - rp)[None] * s_
            O = np.stack([np.full(y.shape, m[0]), y, np.full(y.shape, m[2])], -1).reshape(-1, 3)
            t, h = fig.around.raycast(O + np.tile(D * far[:, None], (7, 1)), np.tile(-D, (7, 1)), 1e-6, .3)
            need = np.where((h >= 0) & (t < np.tile(far, 7)), np.tile(far, 7) - t, 0).reshape(7, 8) + .007
            fits = need <= np.maximum(r * 1.30, rp[None] * 1.45)
            fits[:3] = True
            last = np.where(fits.all(0), 6, np.argmin(fits, 0) - 1)
            j8 = np.arange(8)
            last = np.minimum(last, np.minimum(np.roll(last, 1), np.roll(last, -1)) + 2)  # no sharp teeth
            half_ = np.maximum(last // 2, 1)
            put = lambda k: np.stack([m[0] + D[:, 0] * np.maximum(r[k, j8], np.where(fits[k, j8], need[k, j8], 0)), y[k, j8], m[2] + D[:, 2] * np.maximum(r[k, j8], np.where(fits[k, j8], need[k, j8], 0))], 1)
            H, Q = put(half_), put(last)
            S, ids = c.surface("leg." + q)
            t, b, _, _ = S.closest(P0 - [0, .02, 0])
            k = g.look.at(ids[t], b)
            k = int(np.bincount(k[k >= 0]).argmax()) if (k >= 0).any() else g.look.main
            X = np.concatenate([P, H, Q])
            f = np.array([[a + j, a + (j + 1) % 8, a + 8 + (j + 1) % 8, a + 8 + j] for a in (0, 8) for j in range(8)])
            fig.kit.add(X, np.tile(W[ring], (3, 1)), T.quads(T.oriented(f.tolist(), X)), g.look.key(k), "cloth", 1 + i)

    # ---- heels: a block under the back of the shoe, or a wedge under all of it
    def _heel(self, i, g, W):
        fig = self.fig
        if i not in self.stand:
            return
        P, k = self.pos[i], fig.move.foot
        U = g.cut.V[g.cut.used]
        U = U[U[:, 0] > 0]
        f = np.asarray(body.foot_points()["L"] @ g.cut.R, float)
        touch = U[U[:, 1] < U[:, 1].min() + .010]
        back, mid = touch[touch[:, 2] < f[2, 2] - .010], touch[(touch[:, 2] > f[2, 2] - .006) & (touch[:, 2] < f[2, 2] + .030)]
        ground = min(P[a:a + 8, 1].min() for a in self.foot_at.values())
        for q, a in self.foot_at.items():
            low = np.arange(a, a + 8)  # hi ho ao bo to ti bi ai
            h = P[low[:2], 1].mean() - ground
            if h < .016 * k:
                continue
            S, _ = g.cut.surface("all")
            p = np.array([[f[:2, 0].mean(), .45 * h / k + U[:, 1].min(), f[0, 2] - .01]])
            t, b, _, _ = S.closest(p)
            c = g.look.at(t, b)
            key = g.look.key(int(c[0]) if c[0] >= 0 else g.look.main)
            if len(mid) >= 3 or not len(back):
                top = P[low]
                bottom = top * [1, 0, 1] + [0, ground, 0]
                w = W[low]
            else:
                top = np.stack([P[low[0]], P[low[1]], .35 * P[low[1]] + .65 * P[low[2]], .35 * P[low[0]] + .65 * P[low[7]]])
                want = np.clip(np.ptp(back[:, [0, 2]], axis=0) * .5 * k, .0045 * k, None)
                c = top.mean(0)
                have = np.ptp(top[:, [0, 2]], axis=0) * .5
                s = np.minimum(want / np.maximum(have, 1e-6), 1.0)
                shift = np.clip((back[:, 2].mean() - .5 * (f[0, 2] + (.35 * f[1, 2] + .65 * f[2, 2]))) * k, -.02 * k, .02 * k)
                bottom = np.stack([c[0] + (top[:, 0] - c[0]) * s[0], np.full(4, ground), c[2] + shift + (top[:, 2] - c[2]) * s[1]], 1)
                w = W[low[[0, 1, 1, 0]]]
            n = len(top)
            F = [[j, (j + 1) % n, n + (j + 1) % n, n + j] for j in range(n)] + ([[n, n + 1, n + 2, n + 3]] if n == 4 else [[n, n + 1, n + 2, n + 7], [n + 7, n + 2, n + 3, n + 6], [n + 6, n + 3, n + 4, n + 5]])
            X = np.concatenate([top, bottom])
            fig.kit.add(X, np.concatenate([w, w]), fig.out_of(X, F), key, "cloth", 1 + i, lift=-.04)

    # ---- necklaces: a thin ring that lies on the clothes, with a pendant
    def _necklace(self, it, st):
        fig, c, look = self.fig, WR.cut(it), WR.look(it, st)
        ch, mv = fig.ch, fig.move
        P = c.V[c.T].mean(1)
        x = c.V[c.T]
        area = .5 * np.linalg.norm(np.cross(x[:, 1] - x[:, 0], x[:, 2] - x[:, 0]), axis=1)
        z0 = P[:, 2].min() + .058
        az = np.degrees(np.arctan2(P[:, 0], P[:, 2] - z0))
        A = np.array([0, 24, 50, 80, 112, 146, 180, -146, -112, -80, -50, -24.0])
        away = np.abs((az[:, None] - A[None] + 180) % 360 - 180)
        C, ok = np.zeros((12, 3)), np.zeros(12, bool)
        for j in range(12):
            m = away[:, j] < 13
            if m.sum() > 3:
                q = P[m]
                q = q[q[:, 1] >= np.percentile(q[:, 1], 55 if j in (0, 1, 11) else 0)]
                C[j], ok[j] = np.average(q, axis=0), True
        if ok.sum() < 8:
            return
        for a in range(3):
            C[:, a] = np.interp(np.arange(12), np.nonzero(ok)[0], C[ok, a], period=12)
        way = np.linalg.norm(C - np.roll(C, 1, 0), axis=1).sum()
        low = min(C[1, 1], C[11, 1], C[0, 1])
        drop = (np.abs(P[:, 0]) < .035) & (P[:, 1] < low - .008) & (P[:, 2] > z0)
        r = float(np.clip(1.3 * area[~drop].sum() / (2 * np.pi * way), .0017, .0120))
        X = [C]
        hang = drop.sum() > 6 and area[drop].sum() > 6e-5
        if hang:
            m = P[drop].mean(0)
            size = np.clip(.5 * np.ptp(P[drop], axis=0), .004, .03)
            X.append(m[None])
        X = np.concatenate(X)
        j, w = WR.near_skin(X, c.name, 24)
        import scipy.sparse as sp

        Wb = np.asarray((sp.csr_matrix((w.ravel(), j.ravel(), np.arange(0, w.size + 1, w.shape[1])), shape=(len(w), fig.b.nv)) @ fig.b.weights).todense(), np.float32)
        Y = mv(X + np.einsum("nk,nkd->nd", w, (ch.shape.V.astype(float) - c.R)[j]), Wb)
        S = fig.around
        k = mv.c ** .45 * 1.25
        tri, _, _, q = S.closest(Y)
        n = S.TN[tri]
        lift = ((Y - q) * n).sum(1)
        Y = np.where((lift < .5)[:, None], q + n * np.clip(lift, r * k * .5 + .0022, .012)[:, None], Y)
        lab = look.at(np.arange(len(c.T)), np.full((len(c.T), 3), 1 / 3), P)
        most = lambda m: int(np.bincount(lab[m & (lab >= 0)], area[m & (lab >= 0)]).argmax()) if (m & (lab >= 0)).any() else look.main
        R = r * k
        t = geom.normalize(np.roll(Y[:12], -1, 0) - np.roll(Y[:12], 1, 0))
        u = geom.normalize(np.cross(t, n[:12]))
        V = np.concatenate([Y[:12] + u * R, Y[:12] + n[:12] * R * 1.1, Y[:12] - u * R])
        F, keys = [], []
        for j in range(12):
            e = (j + 1) % 12
            F += [[j, e, 12 + e, 12 + j], [12 + j, 12 + e, 24 + e, 24 + j]]
            keys += [look.key(most(~drop & ((away[:, j] < 14) | (away[:, e] < 14))))] * 2
        F = np.array(F)
        cr = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        if (cr * np.tile(n[:12], (1, 2)).reshape(-1, 3)).sum() < 0:
            F = F[:, ::-1]
        fig.kit.add(V, np.tile(Wb[:12], (3, 1)), F, keys, "thing", 86)
        if hang:
            p, m = Y[12], n[12]
            up = geom.normalize(np.array([0, 1.0, 0]) - m * m[1])
            sd = np.cross(up, m)
            s = np.maximum(size * k, .0045)
            V = p + np.array([up * s[1], sd * s[0], -up * s[1], -sd * s[0], m * max(.35 * s[0], .004)])
            fig.kit.add(V, np.tile(Wb[12], (5, 1)), fig._facing(V, [[4, 0, 1, 1], [4, 1, 2, 2], [4, 2, 3, 3], [4, 3, 0, 0]], m), look.key(most(drop)), "thing", 87, lift=np.array([.12, -.02, -.10, .06]))

    def _differ(self, r):
        """Do the colours on a face differ enough to be painted?"""
        k, n = np.unique(r, return_counts=True)
        a = k[np.argmax(n)]
        x = WR._tones(np.array([self.keys[i][1:4] for i in k]))
        d = np.linalg.norm(x - x[list(k).index(a)], axis=1)
        return bool((d * np.minimum(n / 2, 1) > .05).any())

    def _offsets(self, group, F, V, tags):
        """How far every garment lifts the points of its faces: {garment: (points, metres)}."""
        fig, out = self.fig, {}
        below = np.zeros(len(V))
        vpart = np.zeros(len(V), int)
        for f, p in zip(F, self.fpart):
            vpart[f] = p
        size = 1.10 * fig.move.c ** .45 * (1 + .7 * float(fig.v["cloth_volume"]))
        for i, g in enumerate(self.cloth):
            fs = np.nonzero(group == i)[0]
            if not len(fs):
                continue
            vs = np.unique(F[fs])
            P, D = self._points(g)
            ok = np.isfinite(P[vs, 0])
            o = np.full(len(vs), np.nan)
            o[ok] = self._cast(g, vpart[vs][ok], P[vs][ok], D[vs][ok])[0]
            at = np.full(len(V), -1)
            at[vs] = np.arange(len(vs))
            e = np.concatenate([F[fs][:, [k, (k + 1) % 4]] for k in range(4)])
            e = at[e[e[:, 0] != e[:, 1]]]
            for step in range(4):  # holes and borders take the mean of their neighbours
                s, c = np.zeros(len(vs)), np.zeros(len(vs))
                fine = np.isfinite(o)
                for a, b in ((0, 1), (1, 0)):
                    m = fine[e[:, a]]
                    np.add.at(s, e[m, b], o[e[m, a]]), np.add.at(c, e[m, b], 1)
                mean = np.where(c > 0, s / np.maximum(c, 1), np.nan)
                o = np.where(fine, o * .65 + .35 * np.nan_to_num(np.where(np.isfinite(mean), mean, o)), mean) if step == 3 else np.where(fine, o, mean)
            o = np.where(np.isfinite(o), o, .003)
            thin = .0040 if g.slot not in ("legwear", "socks", "underwear_bottom", "underwear_top", "gloves") else .0022
            o = np.clip(o, 0, .11) * size + thin * fig.move.c ** .45
            o = np.maximum(o, below[vs] + .0030)
            below[vs] = np.maximum(below[vs], o)
            out[i] = vs, o
        return out

    def _add(self, V, W, F, out, group, main, ids, mixed, keep, tri, tags, head):
        fig, kit = self.fig, self.fig.kit
        F0 = fig.face
        n = len(V)
        pos = np.broadcast_to(V, (len(self.cloth) + 1, n, 3)).copy()  # last = skin
        lift = np.zeros((len(self.cloth) + 1, n))
        mid = np.array([w[0].startswith(("torso", "spot", "leg")) for w in fig.sk.where])
        for i, (vs, o) in self.stand.items():
            pos[i, vs] = V[vs] + out[vs] * o[:, None]
            lift[i, vs] = o
            if self.cloth[i].shoe:
                self._shoe(i, pos[i], V, out)
        for q, k in (("L", 1), ("R", -1)):  # trouser legs stay on their side
            r = fig.sk.rings["leg"][q].ravel()
            pos[:, r, 0] = k * np.maximum(k * pos[:, r, 0], .0035)
        for i, g in enumerate(self.cloth):  # what goes into a trouser leg gets narrow at the ankle
            for q in body.SIDES if i in self.stand else ():
                h = self._hem(i, g, q, V)
                if h:
                    m = V[h[0]].mean(0)
                    for j in range(len(pos)):
                        if j != i:
                            pos[j, h[0]] = m + (V[h[0]] - m) * [.62, 1, .62] - [0, .50 * h[3], 0]
        # borders between garments
        E = np.concatenate([np.stack([F[:, k], F[:, (k + 1) % 4], np.arange(len(F))], 1) for k in range(4)])
        E = E[(E[:, 0] != E[:, 1]) & keep[E[:, 2]]]
        lo, hi = np.minimum(E[:, 0], E[:, 1]), np.maximum(E[:, 0], E[:, 1])
        o = np.lexsort((hi, lo))
        E, lo, hi = E[o], lo[o], hi[o]
        s = np.nonzero((lo[1:] == lo[:-1]) & (hi[1:] == hi[:-1]))[0]
        rims = []
        for x, y in zip(E[s], E[s + 1]):
            ga, gb = group[x[2]], group[y[2]]
            if ga == gb:
                continue
            if lift[ga, x[:2]].sum() < lift[gb, x[:2]].sum():
                x, ga, gb = y, gb, ga
            rims.append((x[0], x[1], ga, gb, x[2]))
        weld = .0022 * fig.move.c ** .45
        need = []
        for a, b, ga, gb, f in rims:
            if max(np.linalg.norm(pos[ga, a] - pos[gb, a]), np.linalg.norm(pos[ga, b] - pos[gb, b])) < weld:
                pos[ga, a], pos[ga, b] = pos[gb, a], pos[gb, b]
            else:
                need.append((a, b, ga, gb, f))
        # the skin, with the part of the head that has the face picture
        uv = np.full((len(F), 4, 2), np.nan)
        H = np.full(n, -1)
        H[F0.rows] = np.arange(len(F0.rows))
        nz = geom.normalize(np.cross(V[F[:, 2]] - V[F[:, 0]], V[F[:, 3]] - V[F[:, 1]]) + np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]))[:, 2]
        from .figure import FACE_REGIONS
        from . import facepaint

        on = np.array([t[0] == "head" and t[1] in FACE_REGIONS[1:] for t in tags]) & (nz > .18)
        u, w = facepaint.place(F0.P, F0.E)
        uv[on] = np.stack([u[H[F[on]]], w[H[F[on]]]], -1)
        fig.moves = F0.shapes()
        mor = {}
        for k, d in fig.moves.items():
            x = np.zeros((n, 3))
            x[F0.rows] = d * fig.move.k
            mor[k] = x
        skin = np.nonzero((group < 0) & keep)[0]
        fig.tags, fig.front = [tags[i] for i in skin], on[skin]
        fig.region = np.array([t[1] if t[0] == "head" else t[0] for t in fig.tags])
        fig.solid = V, F[skin]
        first = len(kit.key)
        kit.add(V, W, F[skin], [self.keys[main[i]] for i in skin], "skin", 0, uv[skin], mor)
        self.cells(self.see, skin, first, mixed & ~on, F, V, tri)
        every, k0 = [F[skin]], n
        verts = [V]
        for i in self.stand:
            fs = np.nonzero((group == i) & keep)[0]
            if not len(fs):
                continue
            vs = np.unique(F[fs])
            at = np.full(n, -1)
            at[vs] = np.arange(len(vs))
            first = len(kit.key)
            kit.add(pos[i, vs], W[vs], at[F[fs]], [self.keys[main[f]] for f in fs], "cloth", 1 + i)
            self.cells(self.see, fs, first, mixed, F, pos[i], tri)
            every.append(at[F[fs]] + k0), verts.append(pos[i, vs])
            k0 += len(vs)
        if need:
            X, w, q, keys = [], [], [], []
            at = {}

            def put(v, g):
                if (v, g) not in at:
                    at[(v, g)] = len(X)
                    X.append(pos[g, v]), w.append(W[v])
                return at[(v, g)]

            for a, b, ga, gb, f in need:
                q.append([put(b, ga), put(a, ga), put(a, gb), put(b, gb)])
                keys.append(self.keys[self._edge(ids, main, f, F[f], a, b)])
            kit.add(np.array(X), np.array(w), np.array(q), keys, "rim", 40, lift=-.10)
        fig.around = geom.Surface(np.concatenate(verts), np.concatenate(every))
        self.pos, self.group = pos, group

    def _edge(self, ids, main, f, c, a, b):
        """Colour of a face at one of its edges (for the rim there)."""
        k = [int(np.nonzero(c == x)[0][0]) for x in (a, b)]
        side = {(0, 1): GRID[:, 1] < .3, (1, 2): GRID[:, 0] > .7, (2, 3): GRID[:, 1] > .7, (0, 3): GRID[:, 0] < .3, (0, 2): GRID[:, 0] < .4}.get(tuple(sorted(k)), GRID[:, 0] < 2)
        r = ids[f][side]
        r = r[r != 0] if (r != 0).any() else ids[f]
        return int(np.bincount(r).argmax())

    # ---- small pictures for faces with several colours
    def cells(self, see, faces, first, mixed, F, V, tri):
        """Adds a little picture for every mixed face: colour numbers at twice the final size."""
        kit, fig = self.fig.kit, self.fig
        some = [(first + i, f) for i, f in enumerate(faces) if mixed[f]]
        if not some:
            return
        unit = .0046 * fig.move.J[:, 1].max() / 1.60 * float(fig.v.get("size", 1) or 1) ** 0
        U, Vv, fi, dims = [], [], [], []
        for _, f in some:
            p = V[F[f]]
            a = .5 * (np.linalg.norm(p[1] - p[0]) + np.linalg.norm(p[2] - p[3])) if not tri[f] else np.linalg.norm(p[1] - p[0])
            b = .5 * (np.linalg.norm(p[3] - p[0]) + np.linalg.norm(p[2] - p[1]))
            w, h = (int(np.clip(round(x / unit), 4, 26)) for x in (a, b))
            i, j = np.meshgrid(np.arange(2 * w), np.arange(2 * h))
            U.append(np.clip(((i.ravel() // 2) + (i.ravel() % 2 - .5) * .5) / (w - 1), 0, 1)), Vv.append(np.clip(((j.ravel() // 2) + (j.ravel() % 2 - .5) * .5) / (h - 1), 0, 1))
            fi.append(np.full(4 * w * h, f)), dims.append((w, h))
        u, v, fi = np.concatenate(U), np.concatenate(Vv), np.concatenate(fi)
        got = see(fi, shares(u, v, tri[fi]))
        got, height, seam = got[0], got[2] if len(got) > 2 else None, self.seam
        k = 0
        for (g, f), (w, h) in zip(some, dims):
            c = got[k:k + 4 * w * h].reshape(2 * h, 2 * w)
            z = None if height is None else height[k:k + 4 * w * h].reshape(2 * h, 2 * w)
            if 0 < (c == 0).mean() < .16:  # pinholes, not skin
                n = np.bincount(c[c > 0])
                c = np.where(c == 0, n.argmax(), c)
            k += 4 * w * h
            c = calm(c) if len(np.unique(c)) > 1 else c
            if z is not None and z.any():
                e = strokes(edges(z) | seam[k - 4 * w * h:k].reshape(2 * h, 2 * w))
                if 0 < e.mean() < .20:
                    c = np.where(e, self.deep(c), c)
            if len(np.unique(c)) > 1:
                kit.cells[g] = c, self.keys

    # ---- skirts, coats, robes: what hangs below the hips
    def _skirt(self, i, g, V):
        fig, s, c = self.fig, g.skirt, g.cut
        mv, kit = fig.move, fig.kit
        hem = s["hem"]
        top = min(WR.HIP * s["scale"], float(s["y"][0]))
        L = top - s["low"]
        steps = np.array([1.0]) if L < .11 else np.array([.5, 1.0]) if L < .34 else np.array([.34, .68, 1.0]) if L < .62 else np.array([.22, .48, .74, 1.0])
        if fig.budget < 1400:
            steps = steps[-2:]
        here = np.isfinite(hem)
        a = np.radians(WR.ROUND)
        D = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
        lv = np.concatenate([[0], steps])
        y = top + (np.where(here, hem, s["low"])[None] - top) * lv[:, None]
        r = np.stack([np.interp(-y[:, j], -s["y"], s["r"][:, j]) for j in range(12)], 1)
        r = .2 * np.roll(r, 1, 1) + .6 * r + .2 * np.roll(r, -1, 1)
        flare = r[-1].mean() / r[0].mean()
        X = np.stack([D[None, :, 0] * r, y, s["axis"] + D[None, :, 2] * r], -1)
        R = len(lv)
        j, w = WR.near_legs(X.reshape(-1, 3), c.name)
        ch = fig.ch
        Xc = X.reshape(-1, 3) + np.einsum("nk,nkd->nd", w, (ch.shape.V.astype(float) - c.R)[j])
        import scipy.sparse as sp

        Wb = np.asarray((sp.csr_matrix((w.ravel(), j.ravel(), np.arange(0, w.size + 1, w.shape[1])), shape=(len(w), fig.b.nv)) @ fig.b.weights).todense(), np.float32)
        P = mv(Xc, Wb).reshape(R, 12, 3)
        # outside of the legs, with folds when the skirt is wide
        ax = np.array([0, 0, P[:, :, 2].mean(1).mean()])
        legs = fig.around
        for k in range(R):
            C = np.array([0, P[k, :, 1].mean(), P[k, :, 2].mean()])
            d = P[k] - C
            d[:, 1] = 0
            rad = np.linalg.norm(d, axis=1)
            d = d / np.maximum(rad, 1e-6)[:, None]
            O = np.stack([0 * rad, P[k, :, 1], np.full(12, C[2])], 1)
            t, h = legs.raycast(O + d * 1.2, -d, 1e-6, 1.19)
            body_r = np.where(h >= 0, 1.2 - t, 0)
            if k:
                body_r = np.maximum(body_r, 0)
                rad = np.maximum(rad, body_r + .010 + .012 * lv[k])
                rad = np.maximum(rad, .25 * np.roll(rad, 1) + .5 * rad + .25 * np.roll(rad, -1))
                if flare > 1.25 and len(steps) > 1:
                    rad = rad * (1 + .045 * min(flare - 1, 1) * lv[k] * np.where(np.arange(12) % 2 == 0, 1, -1))
            P[k, :, 0], P[k, :, 2] = d[:, 0] * rad, C[2] + d[:, 2] * rad
        ring = [fig.sk.rings["torso"][0][n] for n in (0, 1, 2, 3, 4, 5, 6, -5, -4, -3, -2, -1)]
        if i in self.stand and np.isin(ring, self.stand[i][0]).mean() > .7:
            P[0] = self.pos[i, ring]
            Wb = Wb.reshape(R, 12, -1)
            Wb[0] = fig.W[ring] if len(fig.W) > max(ring) else Wb[0]
            Wb = Wb.reshape(R * 12, -1)
        idx = lambda k, n: k * 12 + n % 12
        Fo = [[idx(k + 1, n), idx(k + 1, n + 1), idx(k, n + 1), idx(k, n)] for k in range(R - 1) for n in range(12) if here[n] and here[(n + 1) % 12]]
        if not Fo:
            return
        Fo = np.array(Fo)
        Xf, Df = X.reshape(-1, 3), np.tile(D, (R, 1))

        num = np.array([self.number(g.look.key(q)) for q in range(len(g.look.col))])
        if not g.look.design:  # the depth of a pleat is the same cloth in the shade, not a patch of another one
            o = PL.lch(g.look.col)
            ab = o[:, 1:2] * np.stack([np.cos(o[:, 2]), np.sin(o[:, 2])], 1) / np.maximum(o[:, :1], .05)
            shade = (np.linalg.norm(ab - ab[g.look.main], axis=1) < .11) & (np.abs(o[:, 0] - o[g.look.main, 0]) < .30)
            num[shade] = num[g.look.main]

        def see(f, w):
            p, d = np.einsum("nk,nkd->nd", w, Xf[Fo[f]]), geom.normalize(np.einsum("nk,nkd->nd", w, Df[Fo[f]]))
            C = np.stack([0 * p[:, 1], p[:, 1], np.full(len(p), s["axis"])], 1)
            S, _ = c.surface("all")
            t, h = S.raycast(C + d * .95, -d, 1e-6, .945)
            out = np.zeros(len(f), int)
            m = np.nonzero(h >= 0)[0]
            k = g.look.at(h[m], c.shares(h[m], (C + d * (.95 - t)[:, None])[m]), p[m], d[m])
            out[m] = np.where(k >= 0, num[np.maximum(k, 0)], num[g.look.main])
            out[h < 0] = num[g.look.main]
            return out, None

        m = len(Fo)
        tri = np.zeros(m, bool)
        f16 = np.repeat(np.arange(m), 16)
        ids = see(f16, shares(np.tile(GRID[:, 0], m), np.tile(GRID[:, 1], m), tri[f16]))[0].reshape(m, 16)
        main = np.array([np.bincount(q).argmax() for q in ids])
        mixed = np.array([len(np.unique(q)) > 1 and self._differ(q) for q in ids])
        first = len(kit.key)
        VV = P.reshape(-1, 3)
        kit.add(VV, Wb, Fo, [self.keys[q] for q in main], "cloth", 1 + i)
        self.cells(see, np.arange(m), first, mixed, Fo, VV, tri)
        # the inside, a little smaller, and the hem between them
        inner = VV.copy().reshape(R, 12, 3)
        mid = inner.mean(1, keepdims=True)
        inner[:, :, [0, 2]] = mid[:, :, [0, 2]] + (inner - mid)[:, :, [0, 2]] * .955  # its faces are split along the same diagonal as the outer ones, else they cut through them
        keys = [self.keys[q] for q in main]
        kit.add(np.concatenate([inner.reshape(-1, 3), VV]), np.concatenate([Wb, Wb]), np.concatenate([Fo[:, [0, 3, 2, 1]], [[idx(R - 1, n) + R * 12, idx(R - 1, n), idx(R - 1, n + 1), idx(R - 1, n + 1) + R * 12] for n in range(12) if here[n] and here[(n + 1) % 12]]]),
                keys + [keys[-1]] * int(sum(here[n] and here[(n + 1) % 12] for n in range(12))), "lining", 41, lift=-.24)
        # hair and hands stay outside of it
        fig.around = geom.Surface(np.concatenate([fig.around.V, VV]), np.concatenate([np.concatenate([fig.around.T, fig.around.T[:, 2:]], 1), Fo + len(fig.around.V)]))

    # ---- shoes
    def _shoe(self, i, P, V, out):
        """Soles: flat on the ground, as thick as the shoe says; heels get a block of their own."""
        g, fig = self.cloth[i], self.fig
        k = fig.move.foot
        info = g.item.info
        sole = max(float(info.get("sole", 0) or 0), .010) * k
        for q, at in self.foot_at.items():
            low, wall = np.arange(at, at + 8), np.arange(at + 8, at + 16)
            y = V[low, 1]
            ground = y.min() - sole
            P[wall, 1] = np.maximum(V[wall, 1] * .35 + .65 * y, y + .002) + .004 * k
            c = P[wall].mean(0)
            P[low] = P[wall]
            P[low, 1] = ground + (y - y.min())
            P[low, 0], P[low, 2] = c[0] + (P[low, 0] - c[0]) * .97, c[2] + (P[low, 2] - c[2]) * .97
        self.sole = sole


def edges(z, least=.0020):
    """Where cloth lies in steps: the edge of a lapel, a pocket, a collar. The line is drawn on the lower side."""
    e = np.zeros(z.shape, bool)
    for a in (0, 1):
        d = np.diff(z, axis=a)
        up, dn = d > least, d < -least
        pad = [(0, 0), (0, 0)]
        lo, hi = list(pad), list(pad)
        lo[a], hi[a] = (0, 1), (1, 0)
        e |= np.pad(up, lo) | np.pad(dn, hi)
    return e


def strokes(e, least=9):
    """Only lines with some length: single dark dots look like dirt."""
    n, lab, st, _ = cv2.connectedComponentsWithStats(e.astype(np.uint8), connectivity=8)
    ok = np.maximum(st[:, cv2.CC_STAT_WIDTH], st[:, cv2.CC_STAT_HEIGHT]) >= least
    ok[0] = False
    return ok[lab]


def calm(c):
    """Takes single specks out of a picture of colour numbers: every place gets the colour most of its neighbours have."""
    ks = np.unique(c)
    f = np.stack([cv2.blur((c == k).astype(np.float32), (5, 5), borderType=cv2.BORDER_REPLICATE) for k in ks])
    return ks[np.argmax(f, 0)]


def _round(P):
    """Outward directions of the outline of a foot."""
    c = P.mean(0)
    h = np.ptp(P, axis=0) / 2
    d = (P - c) / np.array([h[0], 1, h[2]])
    d[:, 1] = 0
    return geom.normalize(d)


def _fit(base, ends, near, fixed, grid):
    """Rows of a limb with a row at every place where cloth ends."""
    r, taken = list(base), set()
    for e in sorted({round(round(x / grid) * grid, 3) for x in ends}):
        if any(abs(e - t) < .055 for t in taken):
            continue
        i = min(range(len(r)), key=lambda i: abs(r[i] - e))
        if abs(r[i] - e) < .035 and r[i] in fixed:
            taken.add(r[i])
            continue
        if abs(r[i] - e) < near and r[i] not in fixed and r[i] not in taken:
            r[i] = e
        else:
            r.append(e)
        taken.add(e)
        r.sort()
    out = [r[0]]
    for x in r[1:]:
        if x - out[-1] < .05:
            if x in taken:
                out[-1] = x
            continue
        out.append(x)
    return tuple(out)
