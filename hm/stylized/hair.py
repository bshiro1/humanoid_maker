"""Hair as solid shapes. The strands of the hair module say where the hair is; here they become a shell of clean planar locks, tails, buns, braids.

The shell is a fan of columns from the crown to the ends. Every second column is a ridge and hangs a little lower, the ones between are valleys:
that gives locks with points instead of a helmet. All sizes are those of the real head until `lay` moves them to the little one."""
from __future__ import annotations

import collections
import functools
import types

import numpy as np

from .. import geom, model
from . import palette as PL, template as T
from .cap import Cap, angles, sstep


class Plain:
    """The hair settings of a person on the average head. Strands are made there, once for all heads, and then moved."""

    def __init__(self, ch):
        self.__dict__.update(_ch=ch, shape=_plain()[0], _kept={})

    def __getattr__(self, k):
        return getattr(self.__dict__["_ch"], k)

    def __getitem__(self, k):
        return self._ch[k]

    def cached(self, name, fn, *deps):
        hit = self._kept.get(name)
        if hit is None or hit[0] != deps:
            hit = self._kept[name] = deps, fn()
        return hit[1]


@functools.lru_cache(maxsize=1)
def _plain():
    """The average body, its coarse skin points in a tree, and its distance field: coarse, it only keeps hair out of the head."""
    from scipy.spatial import cKDTree

    from ..hair import field
    from ..outfit import fit

    class Coarse(field.Field):
        def _grid(self, lo, hi, h):
            return super()._grid(lo, hi, h * 2.2)

    sh = model.evaluate()
    i = fit._coarse()
    return sh, i, cKDTree(sh.V[i]), Coarse(sh.V)


def _near(X):
    """Skin points around X on the average body, to carry X to another one."""
    _, i, tree, _ = _plain()
    d, j = tree.query(X, k=6)
    s = np.clip(d[:, :1] * .5, .014, .08)
    w = np.exp(-.5 * ((d - d[:, :1]) / s) ** 2)
    return i[j].astype(np.int32), (w / w.sum(1, keepdims=True)).astype(np.float32)


_STYLES = collections.OrderedDict()


def strands(ch, count=1500):
    """A thin sample of the real hairstyle on this head, or None for bald heads."""
    from ..hair import build, builders, options

    so = options.scalp(ch, 4)
    if so is None:
        return None
    st, o = so
    o["count"] = min(o["count"], count)
    simple = [[k, round(v, 2) if isinstance(v, float) else v] for k, v in sorted(o.items()) if isinstance(v, (int, float, str, bool))]
    key = build.digest(build.geometry_key(ch, "hair"), simple, round(ch.sex), int(ch.age // 15))
    if key not in _STYLES:
        h = builders.build(Plain(ch), _plain()[3], st, o, np.random.default_rng(int(key[:12], 16)))
        m = dict(h.meta)
        P = np.asarray(h.P, np.float32)
        lines = [np.asarray(t["C"], float) for t in m.get("tubes") or []]
        ties = [np.asarray(t["at"], float)[None] for t in m.get("ties") or []]
        loose = np.concatenate(lines + ties) if lines or ties else np.zeros((0, 3))
        _STYLES[key] = dict(P=P, L=np.asarray(h.L), kind=np.asarray(h.kind), order=np.asarray(h.order), near=_near(P.reshape(-1, 3)), loose=loose, near2=_near(loose) if len(loose) else None, cuts=np.cumsum([len(x) for x in lines + ties])[:-1], n=len(lines),
                            meta=m | dict(style=o["id"], group=st["group"], part=o["part"], fringe=o["fringe"]))
        while len(_STYLES) > 48:
            _STYLES.popitem(last=False)
    q = _STYLES[key]
    _STYLES.move_to_end(key)
    D = (ch.shape.V - _plain()[0].V).astype(np.float32)
    go = lambda X, near: X + np.einsum("nk,nkd->nd", near[1], D[near[0]])
    m = dict(q["meta"])
    if len(q["loose"]):
        X = np.split(go(q["loose"], q["near2"]), q["cuts"])
        if q["n"]:
            m["tubes"] = [dict(t, C=x) for t, x in zip(m["tubes"], X[:q["n"]])]
        if len(X) > q["n"]:
            m["ties"] = [dict(t, at=x[0]) for t, x in zip(m["ties"], X[q["n"]:])]
    return types.SimpleNamespace(P=go(q["P"].reshape(-1, 3), q["near"]).reshape(q["P"].shape).astype(float), L=q["L"], kind=q["kind"], order=q["order"], meta=m)


class Hair(Cap):

    def __init__(self, fig):
        self.fig, self.ch = fig, fig.ch
        v = fig.v
        self.deep = float(1 + v["hair_locks"])
        self.puff = float(v["hair_volume"])
        self.rng = self.ch.rng("low poly", "hair")
        self.F = F = fig.face
        self.real = r = {n: F.P[i] for i, n in enumerate(F.names)}  # the simplified head in the size of the real one
        self.zc = .5 * (r["c_fh1"][2] + r["c_bk1"][2]) - .024
        self.yc = r["s2"][1] + .012
        self.c = np.array([0, self.yc, self.zc])
        self.top = r["c_top"][1]
        self.skull = geom.Surface(F.P, fig._head_faces())
        self.tone = fig.hair_key
        self.parts = []
        self.scalp = 0.0  # how much hair colour shows on the skin of the scalp
        self.covers = False

    def warp(self, P):
        P = np.asarray(P, float)
        return self.F._style(P.reshape(-1, 3), None).reshape(P.shape)

    # ---- which shapes a hairstyle needs
    def build(self, room=None):
        room = room or int(np.clip(520 * self.fig.budget / 2400, 260, 700))
        hat = self.fig.things.hat
        H = None if self.fig.hooded or hat and hat[1] == "hide" else strands(self.ch)
        self.shape = "none"
        if H is None or not len(H.P):
            return self
        ok = H.kind == 0
        long = np.percentile(H.L[ok], 80) if ok.any() else 0
        self.long = long
        if long < .0003:
            return self
        m = dict(H.meta)
        tied = np.asarray(m.get("tied", np.zeros(len(H.P), bool)))
        start = int(m.get("from", 0) or 0)
        tubes = [dict(t, C=self.warp(t["C"])) for t in m.get("tubes") or []]
        m["tubes"] = tubes
        m["ties"] = [dict(t, at=self.warp(np.asarray(t["at"], float)[None])[0]) for t in m.get("ties", [])]
        tube = np.asarray(m.get("tube", np.full(len(H.P), -1)))
        P, L = self.regrow(self.warp(H.P)), np.asarray(H.L, float)
        r = P[:, 0] - self.c
        self.ra, self.rb = np.radians(angles(r)[0]), angles(r)[1]
        self.group, self.part, self.fringe = m["group"], m.get("part"), bool(m.get("fringe"))
        self.curl = self._curl(P[ok])
        rope = len(tubes) > 5
        on = ok & (tied & (start > 0))
        free = ok & ~(tied & (start > 0))
        loose = free.sum() / max(ok.sum(), 1)
        self.shape = "ropes" if rope else "tied" if on.any() else "shell"
        tight = lambda q, **k: self.cap(_same(q, 10), np.full(len(q), .05), tight=True, **k)
        tips = np.percentile(P[free][:, -1, 1], 15) if free.any() else 9
        if rope and any("scalp" in t for t in tubes):
            tight(P[ok], thin=.0022, shade=.60)
            self.rows(tubes, room)
        elif rope:
            self.ropes(tubes, P[ok & (tube >= 0)], room)
        elif m["style"] in ("mohawk", "faux_hawk"):
            self.crest(P[ok], L[ok])
        elif on.any():
            if loose > .35:  # half of the hair hangs
                self.shell(P[free], room, over=P[on][:, :start + 1])
            else:
                tight(P[on][:, :start + 1])
                if loose > .01 and np.median(H.L[free]) > .07 and self.curl < .6:
                    self.strands_beside_face(P[free])
        elif long > .115 or tips < self.yc - .085 or self.curl > .55 and long > .012:
            self.shell(P[free], room)
            self.accents(P[free], np.asarray(H.order)[free], np.asarray(H.L)[free])
        else:
            self.cap(P, L)
            if long > .016 and self.group != "thinning":
                self.locks(P[free], L[free])
        if on.any() and not rope:
            self.tails(P[on][:, start:], m, room)
        return self

    def _curl(self, P):
        """0 straight .. 1 coily, from how much longer the hairs are than the way they go."""
        way = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1)
        q = P[:, ::max(1, P.shape[1] // 5)]
        go = np.linalg.norm(np.diff(q, axis=1), axis=2).sum(1)
        return float(np.clip(np.median(way / np.maximum(go, 1e-6)) - 1.03, 0, .8) / .8)

    # ---- measuring the real hair
    def _sample(self, P):
        X = P.reshape(-1, 3)
        if len(X) > 42000:
            X = X[self.rng.permutation(len(X))[:42000]]
        d = X - self.c
        self.rho = np.linalg.norm(d, axis=1)
        self.U = (d / np.maximum(self.rho, 1e-6)[:, None]).astype(np.float32)
        self.a, self.b, self.y = np.arctan2(d[:, 0], d[:, 2]), np.degrees(np.arcsin(np.clip(self.U[:, 1], -1, 1))), X[:, 1]

    def _look(self, D, angle, q):
        """How far from the middle of the head the hair reaches in directions D, and how many points are there."""
        near = D.astype(np.float32) @ self.U.T > np.cos(np.radians(angle))
        n = near.sum(1)
        return np.array([np.percentile(self.rho[m], q) if k > 3 else np.nan for m, k in zip(near, n)]), n

    def _scalp(self, D):
        d, tri = self.skull.raycast(np.tile(self.c, (len(D), 1)), D, 1e-4, .4)
        return np.where(tri >= 0, d, .075)

    # ---- the shell: a cap that ends at the hairline or in a fringe, and a curtain where hair hangs
    def shell(self, P, room=500, tight=False, over=None, thin=False):
        """P (strands, points, 3). tight: combed to a tie, nothing hangs. over: strands that only lie on top (half-up styles)."""
        eye = self.F.E[1]
        full = P if over is None else None
        self._sample(P if over is None else np.concatenate([_same(P, 14), _same(over, 14)]))
        apart = lambda a, p: np.abs(np.arctan2(np.sin(a - p), np.cos(a - p)))
        coily, short = self.curl > .55 and self.long > .012, self.long < .02
        # the window of the face
        win = []
        z = self.U[:, 2] * self.rho
        beside = (self.y < eye + .004) & (self.y > eye - .075) & (z > .0)
        for k in (1, -1):
            m = beside & (k * self.a > 0)
            win.append(np.radians(np.clip(np.degrees(np.percentile(k * self.a[m], 8)) if m.sum() > 60 and not tight else 74, 53, 100)))
        nf, nb = 5, 9 if room < 420 else 11
        fr = np.linspace(-win[1], win[0], nf + 2)[1:-1]
        if self.part and not coily and not tight:
            p = np.arctan2(self.part["x"] / 100.0, self.real["c_fh0"][2] - self.zc)
            j = 2 * int(np.argmin(np.abs(fr[::2] - p)))
            if abs(p) < win[0] * .8:
                fr[j] = p
        phi = np.concatenate([np.linspace(win[0], 2 * np.pi - win[1], nb + 2), fr + 2 * np.pi])
        n, front = len(phi), np.arange(nb + 2 + nf) >= nb + 2
        sign = np.where(np.arange(n) % 2 == 0, 1.0, -1.0)
        sign[front] = np.where(np.arange(nf) % 2 == 0, -1.0, 1.0)
        half = np.where(front, win[0] / nf * 1.1, np.pi / (nb + 1) * 1.05)
        # where every column ends
        end, glue, hang, low = np.zeros(n), np.ones(n, bool), np.zeros(n, bool), np.zeros(n)
        y1 = self.yc - .030
        side = np.array([np.degrees(p if p < np.pi else 2 * np.pi - p) if p < 2 * np.pi else np.degrees(abs(p - 2 * np.pi)) for p in phi])
        usual = self.hairline((np.degrees(phi) + 180) % 360 - 180)
        first_root = np.arctan2(P[:, 0, 0] - self.c[0], P[:, 0, 2] - self.c[2])
        Y = P[:, :, 1]
        below = Y < y1
        has, first = below.any(1), np.argmax(below, 1)
        q = P[np.arange(len(P)), first] - self.c
        at = np.arctan2(q[:, 0], q[:, 2])
        nape = self.real["c_bk3"][1]
        for j, p in enumerate(phi):
            line = end[j] = usual[j]
            if tight:
                continue
            if front[j]:
                m = (apart(self.a, p) < half[j]) & (self.y > eye + .014) & (self.b < 60)
                if m.sum() > 12:
                    b = float(np.percentile(self.b[m], 7))
                    if b < line - 5:
                        end[j], glue[j] = max(b, np.degrees(np.arctan2(eye + .021 - self.yc, .115))), False
            else:
                S = has & (apart(at, p) < half[j])
                t = P[S][:, -1, 1]
                if S.sum() > 8 and np.percentile(t, 20) < (nape + .012 if side[j] > 110 else y1 - .012) and self.long > .07:
                    hang[j], low[j] = True, np.percentile(t, 15)
                    end[j], glue[j] = np.degrees(np.arctan2(y1 - self.yc, .098)), False
                elif not short:
                    m = (apart(self.a, p) < half[j]) & (self.b < 40)
                    if m.sum() > 12:
                        end[j] = np.clip(float(np.percentile(self.b[m], 7)), usual[j] - 12, 40)
        # one lonely column does not hang by itself, and gaps are closed
        for j in range(nb + 2):
            l, r_ = hang[j - 1] if j else False, hang[j + 1] if j < nb + 1 else False
            if hang[j] and not l and not r_:
                hang[j], glue[j], end[j] = False, True, usual[j]
            elif not hang[j] and l and r_:
                hang[j], low[j], glue[j], end[j] = True, .5 * (low[j - 1] + low[j + 1]), False, end[j - 1]
        # the cap
        f = np.array([.30, .56, .78, .93, 1.0]) if coily and self.long > .03 else np.array([.30, .58, .84, 1.0])
        R = len(f)
        zig = np.where(glue, 1.3 if not short and not tight else 0, 2.6) * np.where(hang | coily, 0, 1) * self.deep
        endz = end - sign * zig
        th = 90 - (90 - endz[:, None]) * f[None]
        a, e = np.repeat(phi[:, None], R, 1), np.radians(th)
        D = np.stack([np.sin(a) * np.cos(e), np.sin(e), np.cos(a) * np.cos(e)], -1).reshape(-1, 3)
        rs = self._scalp(D)
        far, cnt = self._look(D, 11.0, 90)
        t = (far - rs).reshape(n, R)
        cnt = cnt.reshape(n, R)
        for j in range(n):
            g = np.isfinite(t[j])
            t[j] = np.interp(np.arange(R), np.nonzero(g)[0], t[j][g]) if g.any() else .006
        floor = .0040 if short else .0075 if not tight else .0060
        up = sstep(5, 50, th)
        t = np.maximum(t, floor)
        t = t * (1 + ((.22 if not tight else .05) + .45 * self.puff) * up) + .004 * self.puff
        back = nb + 2
        for g in (slice(0, back),):  # calmer round the back
            x = np.pad(t[g], ((1, 1), (0, 0)), mode="edge")
            t[g] = .22 * x[:-2] + .56 * t[g] + .22 * x[2:]
        rise = sstep(0, .5, f)[None]
        if coily:
            chk = np.where((np.arange(n)[:, None] + np.arange(R)[None]) % 2 == 0, 1.0, -1.0)
            t = t * (1 + (.11 * chk + self.rng.uniform(-.06, .06, t.shape)) * self.deep * (f < .9)[None] * np.clip(f / .35, .1, 1)[None] * (1 if self.long > .045 else .30))  # a short afro is a round shape, not a crumpled hat
        elif not short:
            t = t + sign[:, None] * np.clip(.24 * t + .0012, .0015, .0100) * self.deep * (.45 if tight else 1) * rise
        t[:, -1] = np.where(glue, .0022, np.maximum(t[:, -1], .0075))
        if coily:
            t[:, -2] = np.where(glue, t[:, -2] * .72, t[:, -2])
        V = [self.c + D * (rs + t.ravel())[:, None]]
        top_d = np.array([[0, 1.0, 0]])
        ta, _ = self._look(top_d, 13.0, 88)
        rt = self._scalp(top_d)[0]
        h0 = max(ta[0] - rt if np.isfinite(ta[0]) else t[:, 0].mean(), floor)
        if coily:
            h0 = min(h0, float(t[:, 0].mean()) / (1 + .22 + .45 * self.puff))  # no peak on top
        V.append(self.c + top_d * (rt + h0 * (1 + (.22 if not tight else .05) + .45 * self.puff) + .004 * self.puff))
        idx = lambda j, i: (j % n) * R + i
        apex = n * R
        F, tint = [], []
        shade = (.115 * sign if not coily and not short else 0 * sign)  # light and dark locks, else long hair reads as a hood
        # bald places
        few = cnt < max(3, .10 * np.median(cnt[:, 1:3])) if self.group == "thinning" else np.zeros_like(cnt, bool)
        bare = few.copy()
        bald_top = self.group == "thinning" and (few[:, 0].mean() > .5 or self.ch["hair.style"] in ("horseshoe", "balding"))
        if bald_top:
            bare[:, 0] = True
        for j in range(n):
            if not bald_top:
                F.append([apex, idx(j, 0), idx(j + 1, 0)]), tint.append(0)
            for i in range(R - 1):
                g = [bare[j, i], bare[(j + 1) % n, i], bare[j, i + 1], bare[(j + 1) % n, i + 1]]
                if sum(g) > 2 or (bald_top and i == 0 and front[j]):
                    continue
                F.append([idx(j, i), idx(j, i + 1), idx(j + 1, i + 1), idx(j + 1, i)]), tint.append(.5 * (shade[j] + shade[(j + 1) % n]) + (shade[j] * .5) * f[i + 1])
        V = np.concatenate(V)
        if self.group == "thinning":  # edges of the bald places lie on the skin
            used = np.zeros(len(V), int)
            for q_ in F:
                used[q_] += 1
            fullv = np.array([2 if i == R - 1 else 4 for j in range(n) for i in range(R)] + [n])
            edge = (used > 0) & (used < fullv)
            k = np.nonzero(edge[:-1])[0]
            V[k] = self.c + D[k] * (rs[k] + .0025)[:, None]
        inner = []
        rim = [idx(j, R - 1) for j in range(n)]
        # underside of every end that does not lie on the skin
        In = {}

        def inside(j):
            j %= n
            if j not in In:
                nonlocal V
                k = rim[j]
                V = np.concatenate([V, [self.c + D[k] * (rs[k] - (.006 if glue[j] else .012))]])
                In[j] = len(V) - 1
            return In[j]

        for j in range(n):
            j2 = (j + 1) % n
            if hang[j] and hang[j2] or bare[j, R - 1] and bare[j2, R - 1]:
                continue
            inner.append([rim[j], inside(j), inside(j2), rim[j2]])
        # the curtain
        self.cap_top = len(F)
        if hang.any():
            deepest = (y1 - low[hang]).max()
            g = np.array([1.0]) if deepest < .05 else np.array([.48, 1.0]) if deepest < .16 else np.array([.30, .64, 1.0]) if deepest < .34 else np.array([.22, .46, .72, 1.0])
            K = len(g)
            wave = np.clip((self.curl - .06) / .3, 0, 1)
            Out, Inn = {}, {}
            for j in np.nonzero(hang)[0]:
                S = P[has & (apart(at, phi[j]) < half[j])]
                Q, yq = S.reshape(-1, 3), S[:, :, 1].ravel()
                L = y1 - low[j]
                drop = np.clip(.19 * L, .012, .075) * self.deep * (1 - .5 * wave)  # locks of clearly different length: a torn outline, not the hem of a veil
                lo_ = low[j] - sign[j] * drop * .5 + self.rng.uniform(-.2, .2) * drop
                o, i_ = [], []
                ax = np.array([0, 0, self.zc])
                last = None
                for k, s_ in enumerate(g):
                    h = y1 + (lo_ - y1) * s_
                    m = np.abs(yq - max(h, low[j] + .004)) < .016
                    if m.sum() > 5:
                        c = Q[m].mean(0)
                        d = c - ax
                        d[1] = 0
                        d = d / max(np.linalg.norm(d), 1e-6)
                        sd = float(np.clip(((Q[m] - c) @ d).std(), .003, .022))
                    elif last is not None:
                        c, d, sd = last
                    else:
                        c, d, sd = V[rim[j]] * 1.0, D[rim[j]] * [1, 0, 1], .006
                    last = c, d, sd
                    c = np.array([c[0], h, c[2]])
                    grow = 1 + .5 * self.puff
                    if k == K - 1:
                        o.append(c - d * .004)
                        i_.append(None)
                        continue
                    bump = 1 + sign[j] * (.42 * self.deep) * (1 if (k % 2 == 0 or wave < .3) else -1) * (1 if wave < .3 else .8)
                    o.append(c + d * (1.35 * sd * bump * grow + .005))
                    i_.append(c - d * (1.15 * sd * grow + .004))
                k0 = len(V)
                V = np.concatenate([V, o, [x for x in i_ if x is not None]])
                Out[j] = [rim[j]] + [k0 + k for k in range(K)]
                Inn[j] = [inside(j)] + [k0 + K + k for k in range(K - 1)] + [k0 + K - 1]
            for j in range(nb + 1):
                if not (hang[j] and hang[j + 1]):
                    continue
                for k in range(K):
                    F.append([Out[j][k], Out[j][k + 1], Out[j + 1][k + 1], Out[j + 1][k]]), tint.append(shade[j] * 1.4)
                    inner.append(list(dict.fromkeys([Inn[j][k], Inn[j + 1][k], Inn[j + 1][k + 1], Inn[j][k + 1]])))
            for j in np.nonzero(hang)[0]:
                for nb_ in (j - 1, j + 1):
                    if nb_ < 0 or nb_ > nb + 1 or not hang[nb_]:
                        for k in range(K):
                            F.append(list(dict.fromkeys([Out[j][k], Out[j][k + 1], Inn[j][k + 1], Inn[j][k]]))), tint.append(-.04)
        self.covers = not bald_top
        b = np.degrees(np.arctan2(V[:, 1] - self.yc, np.hypot(V[:, 0], V[:, 2] - self.zc)))
        gloss = (.15 if not coily else .04) * np.exp(-((b - 46) / 12) ** 2) * (1 if not short else .4)
        for i in In.values():
            gloss[i] = 0
        self.cap_faces = len(F)
        self.add(V, F, inner=inner, soft=coily, gloss=gloss, tint=np.array(tint))
        if self.shape != "ropes" and hang.any() and not coily and not tight and not self.fig.things.hat:
            self.frame(V, rim, Out, fr, nb, nf, glue)

    def frame(self, V, rim, Out, fr, nb, nf, glue):
        """Locks from the parting along the edge of the face, ending at different heights: they make hair out of what would be the edge of a hood"""
        p = float(np.clip(np.arctan2(self.part["x"] / 100.0, self.real["c_fh0"][2] - self.zc), fr[0], fr[-1])) if self.part else 0.0
        few_ = self.fig.budget < 1400
        for k, j in ((1, 0), (-1, nb + 1)):
            if j not in Out:
                continue
            col = [nb + 2 + i for i in (range(nf) if k > 0 else range(nf - 1, -1, -1)) if k * (fr[i] - p) > -.02 and glue[nb + 2 + i]]
            path = V[[rim[c] for c in col] + [rim[j]] + list(Out[j][1:])]
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))])
            low = float(np.clip(self.rng.uniform(.62, .80), 0, 1))
            for n, (a, b, w, off, tone) in enumerate(((0, low, .0118, .0048, .10), (.10, low * .66, .0092, .0085, .02))[:1 if few_ else 2]):
                t = np.linspace(a, b, 6 if few_ else 7) * s[-1]
                C = np.stack([np.interp(t, s, path[:, x]) for x in range(3)], 1)
                for _ in range(2):
                    C[1:-1] = .25 * C[:-2] + .5 * C[1:-1] + .25 * C[2:]
                d = C - [0, 0, self.zc]
                d[:, 1] = np.clip((C[:, 1] - self.yc) / .10, 0, 1) * np.linalg.norm(d[:, [0, 2]], axis=1)
                C = C + geom.normalize(d) * off
                hang_ = sstep(self.yc + .02, self.yc - .04, C[:, 1]) if False else np.clip((self.yc + .02 - C[:, 1]) / .06, 0, 1)
                C = C + hang_[:, None] * np.array([-k * (.0035 + .003 * n), 0, .0050])  # a little over the cheek
                C[-1] += [-k * .007, 0, .002]
                r = w * np.interp(np.linspace(0, 1, len(C)), [0, .2, .6, .85, 1], [.42, .85, 1.0, .72, .10]) * (1 + .4 * self.puff)
                self.tube(C, r, 4, flat=.62)
                self.parts[-1]["tint"] = self.parts[-1]["tint"] + tone

    def strands_beside_face(self, P):
        """Two loose locks in front of the ears, of styles that leave some hair out of the tie."""
        for k in (1, -1):
            m = (k * P[:, 0, 0] > .015) & (P[:, 0, 2] > self.zc + .02)
            if m.sum() < 6:
                continue
            Q = P[m]
            tip = Q[:, -1]
            if np.median(tip[:, 1]) > self.F.E[1] - .02:
                continue
            i = np.round(np.array([0, .25, .5, .75, 1]) * (Q.shape[1] - 1)).astype(int)
            C = Q[:, i].mean(0)
            C[1:, 0] = k * np.maximum(k * C[1:, 0], np.array([.066, .078, .080, .078]))
            C[1:, 2] = np.minimum(C[1:, 2], self.zc + np.array([.066, .058, .056, .056]))
            self.tube(C, np.array([.006, .0085, .0095, .0075, .002]), 4, kind="lock")

    # ---- tails, buns, braids
    def tails(self, P, m, room):
        """Everything behind a hair tie."""
        ties = [t for t in m.get("ties", []) if t.get("kind") == "tie"]
        if not ties:  # a braid around the head
            for t in m.get("tubes") or []:
                self.braid(np.asarray(t["C"], float), np.asarray(t["r"], float) * 1.15, 2)
            return
        at = np.array([t["at"] for t in ties])
        who = np.argmin(np.linalg.norm(P[:, 0][:, None] - at[None], axis=2), 1)
        tubes = m.get("tubes") or []
        for k, t in enumerate(ties):
            Q = P[who == k]
            if len(Q) < 5:
                continue
            tube = min(tubes, key=lambda u: np.linalg.norm(np.asarray(u["C"])[0] - at[k])) if tubes else None
            c = Q.reshape(-1, 3).mean(0)
            spread = np.sqrt(((Q.reshape(-1, 3) - c) ** 2).sum(1).mean())
            way = np.linalg.norm(np.diff(Q.mean(0), axis=0), axis=1).sum()
            straight = np.linalg.norm(Q.mean(0)[-1] - Q.mean(0)[0])
            if tube is not None and tube.get("kind") == "bun":  # a coil: here it is one clean ball
                self.bun(Q.reshape(-1, 3), np.asarray(t["axis"], float), len(ties))
            elif tube is not None and np.linalg.norm(np.asarray(tube["C"])[0] - at[k]) < .06:
                C = np.asarray(tube["C"], float)
                self.braid(C, np.asarray(tube["r"], float) * 1.25, len(ties))
            elif straight < .055 or spread < .045 and way > 2.2 * straight:
                self.bun(Q.reshape(-1, 3), np.asarray(t["axis"], float), len(ties))
            else:
                self.tail(Q, len(ties), t)
            self.tie(t, Q)

    def tail(self, Q, many=1, t=None):
        """One clean drop of hair: leaves the tie the way the tie points and falls to where the real ends are."""
        way = np.linalg.norm(np.diff(Q, axis=1), axis=2).sum(1)
        L = float(np.percentile(way, 70))
        a = np.asarray(t["at"], float)
        tip = Q[way >= np.percentile(way, 45), -1].mean(0)
        ax = geom.normalize(np.asarray(t["axis"], float))
        out = geom.normalize(a - self.c)
        ax = ax if ax @ out > 0 else -ax
        ax = geom.normalize(ax + .5 * out)
        b = a + ax * np.clip(.30 * L, .016, .060 if self.curl < .4 else .045)
        s = np.array([0, .13, .34, .58, .81, 1.0])[:, None]
        C = (1 - s) ** 2 * a + 2 * s * (1 - s) * b + s ** 2 * tip
        n = Q.shape[1]
        q = Q[:, int(.5 * n)]
        R = float(np.clip(np.sqrt(((q - q.mean(0)) ** 2).sum(1).mean()) * 1.9, .024 if many == 1 else .018, .085 if self.curl > .4 else .050 if many == 1 else .036)) * (1 + .25 * self.puff)
        r = R * (np.array([.42, .92, 1.12, 1.0, .68, 0]) if self.curl < .4 else np.array([.40, 1.0, 1.25, 1.15, .85, .3]))
        r[0], r[-1] = min(r[0], .015), .003 if self.curl < .4 else r[-1]
        # it lies on the head and the neck, not in them
        d = C - self.c
        l = np.linalg.norm(d, axis=1)
        need = self._scalp(d / l[:, None]) + r * .62 + .004
        near = C[:, 1] > self.yc - .11
        k = np.where(near & (np.arange(6) > 0), np.maximum(l, need), l)
        C = self.c + d * (k / l)[:, None]
        self.tube(C, r, 6, wave=.15 * self.deep if self.curl < .4 else 0, bump=.12 if self.curl >= .4 else 0)

    def tube(self, C, r, sides=6, wave=0.0, bump=0.0, flat=1.0, cap=True, kind="lock"):
        """A tube along points C with radii r; wave makes ridges along it, bump knots."""
        C = np.asarray(C, float)
        k = len(C)
        d = geom.normalize(np.gradient(C, axis=0))
        ref = np.array([1.0, 0, 0])
        u = np.zeros_like(C)
        p = ref - d[0] * (ref @ d[0])
        for i in range(k):
            p = p - d[i] * (p @ d[i])
            p = p / max(np.linalg.norm(p), 1e-9)
            u[i] = p
        w = np.cross(d, u)
        V, F = [], []
        a = np.arange(sides) * 2 * np.pi / sides + .3
        ring = 1 + wave * np.where(np.arange(sides) % 2 == 0, 1, -1)
        for i in range(k):
            if i == k - 1 and r[i] < .0045:
                V.append(C[i])
                continue
            q = r[i] * ring * (1 + bump * np.where((np.arange(sides) + i) % 2 == 0, 1, -1))
            V += list(C[i] + (u[i] * np.cos(a)[:, None] + w[i] * np.sin(a)[:, None] * flat) * q[:, None])
        full = (len(V) - (1 if r[-1] < .0045 else 0)) // sides
        for i in range(full - 1):
            F += [[i * sides + j, i * sides + (j + 1) % sides, (i + 1) * sides + (j + 1) % sides, (i + 1) * sides + j] for j in range(sides)]
        if r[-1] < .0045:
            e = len(V) - 1
            F += [[(full - 1) * sides + j, (full - 1) * sides + (j + 1) % sides, e] for j in range(sides)]
        elif cap:
            F.append(_fan(list(range((full - 1) * sides, full * sides))))
            F = [f for g in F for f in (g if isinstance(g[0], list) else [g])]
        self.add(np.array(V), F, push=False, kind=kind)

    def bun(self, X, axis, many=1):
        c = np.median(X, 0)
        r = np.percentile(np.linalg.norm(X - c, axis=1), 88) * (1 + .2 * self.puff)
        axis = geom.normalize(axis)
        V, F = [c + axis * r * .86], []
        ref = np.array([0, 1.0, 0]) if abs(axis[1]) < .8 else np.array([0, 0, 1.0])
        u = geom.normalize(np.cross(ref, axis))
        w = np.cross(axis, u)
        n = 8 if many == 1 else 7
        rows = ((60, .0), (22, .35), (-20, .7), (-58, 1.05))
        for i, (e, tw) in enumerate(rows):
            for j in range(n):
                a = 2 * np.pi * j / n + tw * .8
                k = r * (1 + .07 * self.deep * (1 if j % 2 else -1) * (i < 3))
                V.append(c + axis * k * np.sin(np.radians(e)) * .86 + (u * np.cos(a) + w * np.sin(a)) * k * np.cos(np.radians(e)))
        F += [[0, 1 + j, 1 + (j + 1) % n] for j in range(n)]
        for i in range(len(rows) - 1):
            F += [[1 + i * n + j, 1 + (i + 1) * n + j, 1 + (i + 1) * n + (j + 1) % n, 1 + i * n + (j + 1) % n] for j in range(n)]
        self.add(np.array(V), F, push=False)

    def braid(self, C, r, many=1):
        """Knots along the way: a wide ring in the middle of every knot, a narrow one between."""
        s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        L = s[-1]
        r = np.maximum(np.asarray(r) * (1.75 if many == 1 else 1.55), np.interp(s, [0, .5 * L, L], np.array([.0215, .0195, .0130]) if many == 1 else np.array([.0165, .0150, .0105])))
        rm = float(np.median(r)) * 1.15
        knots = int(np.clip(round(L / (rm * 3.3)), 3, 9 if many == 1 else 6))
        t = np.linspace(0, L, 2 * knots + 1)
        P = np.stack([np.interp(t, s, C[:, a]) for a in range(3)], 1)
        R = np.where(np.arange(len(t)) % 2 == 1, 1.22, .74) * np.interp(t, s, r) * 1.15 * (1 - .30 * t / L)
        R[-1] = R[-2] * .9
        tip = P[-1] + (P[-1] - P[-2]) * 1.5
        self.tube(np.concatenate([P, [tip]]), np.concatenate([R, [.002]]), 5, kind="braid")

    def tie(self, t, Q):
        """The band of a ponytail."""
        if self.ch["hair.tie"] == "none":
            return
        from ..registry import linear

        v = self.ch.values
        c = np.asarray(t["at"], float)
        d = geom.normalize(np.asarray(t["axis"], float))
        r = .0150 if v["hair.tie"] != "scrunchie" else .024
        w = .006 if v["hair.tie"] != "scrunchie" else .012
        old = self.tone
        self.tone = PL.key("cloth", linear(v["hair.tie_color"]) if v["hair.tie_color"] else (.05, .05, .06))
        self.tube(np.array([c - d * w, c, c + d * w]), np.array([r * .92, r * 1.12, r * .92]), 6, cap=False)
        self.tone = old

    def ropes(self, tubes, P, room):
        """Box braids, twists, locs: a tight cap and a few thick ropes picked evenly from the real ones."""
        C = [np.asarray(t["C"], float) for t in tubes]
        L = np.array([np.linalg.norm(np.diff(c, axis=0), axis=1).sum() for c in C])
        short = np.median(L) < .11
        if short:
            self.cap(_same(P[:, :max(3, P.shape[1] // 14)], 8), np.full(len(P), .05), tight=True)
            want = int(np.clip((room - 200) / 18, 9, 24))
        else:  # the mass of the hair as one shell with narrow planes, a few single ropes in front of it
            before = self.curl
            self.curl = .2
            self.shell(P, room)
            self.curl = before
            t = self.parts[-1]["tint"]
            t[self.cap_top:self.cap_faces] += np.where(np.arange(self.cap_faces - self.cap_top) // 3 % 2 == 0, .035, -.035)
            want = 9
        q = np.array([np.concatenate([c[len(c) // 2] * 1.0, c[-1]]) for c in C])
        c0 = np.array([0, self.yc, self.zc])
        outer = np.linalg.norm(q[:, :3] - c0, axis=1)
        pick = [int(np.argmax(outer))]
        d = np.linalg.norm(q - q[pick[0]], axis=1)
        for _ in range(want - 1):
            j = int(np.argmax(d * (.4 + outer / outer.max())))
            pick.append(j)
            d = np.minimum(d, np.linalg.norm(q - q[j], axis=1))
        area = np.sqrt(len(tubes) / want)
        for j in pick:
            c = C[j].copy()
            i = np.round(np.array([0, .28, .62, 1.0]) * (len(c) - 1)).astype(int) if not short else np.array([0, len(c) // 2, len(c) - 1])
            # the face stays free: ropes in front of it go round to the temples
            r_, a_ = np.hypot(c[:, 0], c[:, 2] - self.zc), np.arctan2(c[:, 0], c[:, 2] - self.zc)
            k = np.minimum(np.arange(len(c)) / max(.12 * len(c), 1), 1)
            lim = np.radians(64)
            sg = np.sign(c[-1, 0]) or 1.0
            a2 = np.where(np.abs(a_) < lim, sg * lim, a_)
            a_ = a_ * (1 - k) + a2 * k
            r_ = np.maximum(r_, .092 * k * (c[:, 1] < self.yc + .03))
            c[:, 0], c[:, 2] = r_ * np.sin(a_), self.zc + r_ * np.cos(a_)
            r = float(np.median(tubes[j]["r"])) * np.clip(area * .85, 1.2, 3.0) * (1 + .3 * self.puff)
            r = np.clip(r * 1.2, .0068, .0140)
            rr = np.full(len(i), r)
            rr[0] *= .8
            end = c[i[-1]] + geom.normalize(c[i[-1]] - c[i[-2]]) * r * 1.6
            self.tube(np.concatenate([c[i], [end]]), np.concatenate([rr, [.002]]), 4 if not short else 3, kind="braid")

    def rows(self, tubes, room):
        """Cornrows: raised lines on the scalp, tails behind."""
        order = sorted(range(len(tubes)), key=lambda i: -float(np.linalg.norm(np.diff(np.asarray(tubes[i]["C"], float), axis=0), axis=1).sum()))
        want = min(len(tubes), 13)
        for j in order[:want]:
            t = tubes[j]
            c, N = np.asarray(t["C"], float), np.asarray(t["N"], float)
            s = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))])
            on = float(t.get("scalp", s[-1]))
            r = float(np.median(t["r"])) * 1.9
            a = np.linspace(0, min(on, s[-1]), 6)
            P = np.stack([np.interp(a, s, c[:, k]) for k in range(3)], 1)
            M = geom.normalize(np.stack([np.interp(a, s, N[:, k]) for k in range(3)], 1))
            d = geom.normalize(np.gradient(P, axis=0))
            w = np.cross(d, M)
            h = np.array([.35, 1, 1, 1, 1, .9]) * r
            P = P + w * 0
            u_ = geom.normalize(P - self.c)
            P = self.c + u_ * self._scalp(u_)[:, None]
            V = np.concatenate([P + w * r - M * .004, P + M * h[:, None] * .95, P - w * r - M * .004])
            F = [[i, i + 1, i + 7, i + 6] for i in range(5)] + [[i + 6, i + 7, i + 13, i + 12] for i in range(5)]
            self.add(V, F, kind="row", push=False)
            if s[-1] - on > .03:
                b = np.linspace(on, s[-1], 4)
                Q = np.stack([np.interp(b, s, c[:, k]) for k in range(3)], 1)
                self.tube(np.concatenate([Q, [Q[-1] + (Q[-1] - Q[-2]) * .2]]), np.array([r * .9, r, r * .9, r * .7, .002]), 4, kind="braid")
        self.covers = False

    def add(self, V, F, inner=(), push=True, kind="shell", soft=False, edge=None, gloss=None, tint=0, tone=None):
        self.parts.append(dict(V=np.asarray(V, float), F=[list(f) for f in F], inner=[list(f) for f in inner], push=push, kind=kind, tone=tone or self.tone, soft=soft, edge=edge, gloss=gloss, tint=tint))

    # ---- locks on top of the shell, along the way the hair really flows
    def accents(self, P, order, L):
        """A few big locks from the parting, the fringe and the crown: they show how the hair is combed."""
        shell = next((p for p in self.parts if p["kind"] == "shell"), None)
        if shell is None or self.curl > .45 or self.long < .055:
            return
        root = P[:, 0]
        top = (root[:, 1] > self.yc + .040) & (root[:, 2] > self.zc - .01)
        if top.sum() < 80:
            return
        good = np.nonzero(top & (L > .7 * np.percentile(L[top], 70)))[0]
        if len(good) < 60:
            return
        i = np.round(np.array([.04, .28, .52, .76, 1.0]) * (P.shape[1] - 1)).astype(int)
        Q = P[good][:, i]
        f = np.concatenate([Q[:, 1] * 1.4, Q[:, 2] * 1.2, Q[:, 4] * .5], 1)
        S = geom.Surface(shell["V"], T.quads(shell["F"]))
        pick = [int(np.argmax(Q[:, 0, 2] + .4 * np.abs(Q[:, 0, 0])))]
        d = np.linalg.norm(f - f[pick[0]], axis=1)
        for _ in range(3 if self.long > .10 else 2):
            j = int(np.argmax(np.minimum(d, .10) + .5 * (Q[:, 0, 2] - self.zc)))
            pick.append(j)
            d = np.minimum(d, np.linalg.norm(f - f[j], axis=1))
        eye = self.F.E[1]
        for j in pick:
            near = np.argsort(np.linalg.norm(f - f[j], axis=1))[:max(14, len(f) // 30)]
            q = Q[near].mean(0)
            if self.long > .16:  # only the upper part of long hair gets a lock of its own
                s_ = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(P[good][near].mean(0), axis=0), axis=1))])
                full = P[good][near].mean(0)
                q = np.stack([np.interp(np.array([.005, .04, .08, .12, .16]), s_, full[:, a]) for a in range(3)], 1)
            r = q - self.c
            u = geom.normalize(r)
            rad = np.linalg.norm(r, axis=1)
            far, tri = S.raycast(np.tile(self.c, (len(q), 1)), u, 1e-4, .6)
            far = np.where(tri >= 0, far, rad)
            far = np.maximum(far, np.convolve(np.pad(far, 1, mode="edge"), [.25, .5, .25], "valid"))
            rad = np.maximum(rad, far + np.array([-.003, .004, .006, .006, .005]))
            c = self.c + u * rad[:, None]
            if (c[2:, 2] > self.zc + .09).any() and c[-1, 1] < eye + .02:
                continue  # nothing hangs into the eyes
            c[1:-1] = .25 * c[:-2] + .5 * c[1:-1] + .25 * c[2:]
            d_ = geom.normalize(np.gradient(c, axis=0))
            N = geom.normalize(u - d_ * (u * d_).sum(1, keepdims=True) if False else u - d_ * (u * d_).sum(1, keepdims=True))
            s_ = np.cross(d_, N)
            w = np.array([.55, 1.0, .92, .55]) * np.clip(.13 * np.linalg.norm(np.diff(c, axis=0), axis=1).sum(), .010, .021) * (.75 + .25 * self.deep)
            c[-1] += d_[-1] * .008 * self.deep
            hgt = .0065 * self.deep * np.array([.5, 1, 1, .8])
            V = np.concatenate([c[:4] + s_[:4] * w[:, None] - N[:4] * .005, c[:4] + N[:4] * hgt[:, None], c[:4] - s_[:4] * w[:, None] - N[:4] * .005, c[4:]])
            F = []
            for a in range(3):
                F += [[a, a + 1, a + 5, a + 4], [a + 4, a + 5, a + 9, a + 8]]
            F += [[3, 12, 7], [7, 12, 11]]
            b = np.degrees(np.arctan2(V[:, 1] - self.yc, np.hypot(V[:, 0], V[:, 2] - self.zc)))
            self.add(V, self._out(V, T.quads(F), self.c), kind="lock", gloss=.05 + .10 * np.exp(-((b - 45) / 16) ** 2))

    # ---- onto the little head
    def _press(self, V, F, hat):
        """Hair that begins under a hat and hangs out below it: the flat faces between its points must not cut through the crown either"""
        g = np.array([[x, y] for x in (0, .33, .67, 1) for y in (0, .2, .4, .6, .8, 1)])
        w = np.stack([(1 - g[:, 0]) * (1 - g[:, 1]), g[:, 0] * (1 - g[:, 1]), g[:, 0] * g[:, 1], (1 - g[:, 0]) * g[:, 1]], 1)
        V = V.copy()
        for _ in range(7):
            r = np.einsum("sk,fkd->fsd", w, V[F]).reshape(-1, 3) - self.c
            rad = np.maximum(np.linalg.norm(r, axis=1), 1e-6)
            d, tri = hat.raycast(np.tile(self.c, (len(r), 1)), r / rad[:, None], 1e-4, .4)
            over = np.where((tri >= 0) & (rad > d - .0025), rad - d + .0035, 0).reshape(len(F), -1)
            if over.max() <= 0:
                break
            pull = np.zeros(len(V))
            for k in range(4):
                np.maximum.at(pull, F[:, k], (over * np.sqrt(w[None, :, k])).max(1))
            q = V - self.c
            R = np.maximum(np.linalg.norm(q, axis=1), 1e-6)
            V = self.c + q * np.clip(1 - pull / R, .75, 1)[:, None]
        return V

    def lay(self):
        """Moves all parts to the simplified, scaled head and hands them to the kit."""
        fig = self.fig
        F, mv = fig.face, fig.move
        if not self.parts:
            return
        E = F.E
        head = fig.bone("head")
        up = [fig.bone(n) for n in ("neck", "spine_3", "spine_2")]
        hat = fig.things.hat
        for p in self.parts:
            V = p["V"]
            if hat:  # pressed under the hat
                r = V - self.c
                rad = np.maximum(np.linalg.norm(r, axis=1), 1e-6)
                d, tri = hat[0].raycast(np.tile(self.c, (len(V), 1)), r / rad[:, None], 1e-4, .4)
                V = np.where(((tri >= 0) & (d - .0070 < rad))[:, None], self.c + r * ((d - .0070) / rad)[:, None], V)
                V = self._press(V, T.quads(p["F"] + p["inner"]), hat[0])
            # what hangs below the head follows the size of the body, not of the head
            chin = E[1] - .085
            low = np.clip(chin - V[:, 1], 0, None)
            k_body = mv.c * mv.style["torso"]
            A = mv.head(np.stack([V[:, 0], np.maximum(V[:, 1], chin), V[:, 2]], 1))
            shrink = np.where(low > 0, 1 / (1 + low * 2.0), 1)
            A[:, 1] -= low * (k_body * .75 + .25 * mv.k)
            if (low > 0).any():
                axis = mv.head(np.array([[0, chin, self.zc]]))[0]
                f = shrink * (1 - .16 * sstep(0, .10, low)) + (1 - shrink) * .75
                A[:, 0], A[:, 2] = axis[0] + (A[:, 0] - axis[0]) * f, axis[2] + (A[:, 2] - axis[2]) * f
                A = self._over_shoulders(A, low)
            W = np.zeros((len(V), len(fig.bones)), np.float32)
            t = .80 * sstep(.03, .24, low)
            W[:, head] = 1 - t
            W[:, up[1]] = t
            f = p["F"] + p["inner"]
            Q = T.quads(T.oriented(f, V)) if p["kind"] not in ("row", "lock") or p["kind"] == "lock" and len(f) > 14 else self._out(V, T.quads(f), None if p["kind"] == "row" else self.c)
            keys = p["tone"] if isinstance(p["tone"], list) else [p["tone"]] * len(Q)
            lift = np.zeros(len(Q))
            lift[len(p["F"]):] = -.22
            lift[:len(p["F"])] += p["tint"]
            fig.kit.add(A, W, Q, keys, "hair", 60 + len(fig.kit.V) % 30 if p["kind"] != "shell" else 59, None, None, lift, p["gloss"])

    def covered(self):
        """Head points that lie under the shell: how far a hair face is above each (0 = not covered)."""
        F, fig = self.fig.face, self.fig
        kit = fig.kit
        f = [q for q, n in zip(kit.F, self._starts()) if n == "hair"]
        if not f:
            return np.zeros(len(F.P))
        V = np.concatenate(kit.V)
        S = geom.Surface(V, np.concatenate(f))
        Q = fig.V[F.rows]
        c = fig.move.head(np.array([[0, self.yc - .02, self.zc + .02]]))
        d, tri = S.raycast(Q - geom.normalize(Q - c) * .02, geom.normalize(Q - c), 1e-5, .5)
        return np.where(tri >= 0, d, 0)

    def _starts(self):
        k, out = 0, []
        for f in self.fig.kit.F:
            out.append(self.fig.kit.part[k])
            k += len(f)
        return out

    @staticmethod
    def _out(V, F, c=None):
        """Every face looks away from c."""
        if c is None:
            c = np.array([0, V[:, 1].mean() - .06, V[:, 2].mean() * .5 + .015])
        n = np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]])
        t = (n * (V[F].mean(1) - c)).sum(1) < 0
        F = F.copy()
        F[t] = np.where((F[t][:, 2] == F[t][:, 3])[:, None], F[t][:, [0, 2, 1, 1]], F[t][:, ::-1])
        return F

    def _over_shoulders(self, A, low):
        """Keeps long hair outside of the little body and its clothes."""
        fig = self.fig
        S = fig.around
        m = low > 0
        tri, _, dist, q = S.closest(A[m])
        n = S.TN[tri]
        sd = ((A[m] - q) * n).sum(1)
        want = .010
        A[m] += n * np.where((sd < want) & (dist < .12), want - sd, 0)[:, None]
        return A


def _same(P, n):
    """Strands with n points each."""
    i = np.round(np.linspace(0, P.shape[1] - 1, n)).astype(int)
    return P[:, i]


def _fan(r):
    return [[r[0], r[i], r[i + 1]] for i in range(1, len(r) - 1)]


def _compact(V, F):
    return V, F
