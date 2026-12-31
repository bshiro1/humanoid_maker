"""Reads any garment of the wardrobe and answers two questions: how far does it stand off the body at a place, and which colour is it there.

`Cut` is the shape, measured with rays from outside on the body the garment was made on: no list of garments, every new item works.
`Look` is the cloth as it is worn: colours, patterns and dyes of the wardrobe, reduced to a few flat colours."""
from __future__ import annotations

import functools

import cv2
import numpy as np

from .. import geom, model
from ..outfit import fabric, fit, library, paint, pattern
from . import palette as PL, template as T

PARTS = ("torso", "head", "arm.L", "arm.R", "leg.L", "leg.R")
ROUND = np.array([0, 35, 62, 90, 118, 145, 180, -145, -118, -90, -62, -35.0])  # the twelve columns of the torso and of skirts
NO_SKIRT = ("underwear_bottom", "underwear_top", "socks", "legwear", "shoes", "gloves", "neckwear", "necklace", "mask", "bracelet", "watch", "belt")
LINE = .90
HIP = .868  # height of the lowest torso row on the base body


@functools.lru_cache(maxsize=1)
def _shares():
    """Base vertex -> how much it belongs to each part (nv, 6)."""
    from .little import group

    b = model.base()
    G = np.zeros((len(b.deform_names), len(PARTS)), np.float32)
    for i, j in enumerate(b.deform_control):
        n = b.joint_names[j]
        s = ".L" if n.startswith("left") else ".R" if n.startswith("right") else ""
        k = {"torso": "torso", "shoulder": "torso", "neck": "head", "head": "head", "eye": "head", "arm": "arm" + s, "hand": "arm" + s, "leg": "leg" + s, "foot": "leg" + s}[group(n)]
        G[i, PARTS.index(k if k in PARTS else "head")] = 1
    return np.asarray(b.weights @ G, np.float32)


@functools.lru_cache(maxsize=4)
def frames(ref):
    """The reference body: skin points, normals and, for every tube of the template, its skin points and outward directions (places, columns, 3)."""
    X = T.template()
    R = library.bodies()[ref].astype(np.float64)
    out = {}
    for name, tube in (("torso", X.torso), ("arm", X.arm), ("leg", X.leg)):
        for q in ("L", "R"):
            B, C = (tube.B, tube.centre) if q == "L" else (X.mirrored(tube.B), X.mirrored(tube.centre))
            P, M = np.asarray(B @ R), np.asarray(C @ R)
            D = P - M
            if name == "torso":
                D[:, 1] = 0
            out[name + "." + q] = P.reshape(len(tube.t), -1, 3), geom.normalize(D).reshape(len(tube.t), -1, 3)
    return R, fit._ref(ref)[2], out


def near_skin(P, ref, k=16):
    """The skin points of the reference body around P: (base vertex ids (n, k), shares (n, k)). Loose things follow them."""
    d, j = fit._ref(ref)[1].query(P, k=k)
    s = np.clip(d[:, :1] * .5, .014, .08)
    w = np.exp(-.5 * ((d - d[:, :1]) / s) ** 2)
    return fit._coarse()[j], w / w.sum(1, keepdims=True)


def near_legs(P, ref, k=48):
    """As near_skin, for a skirt: both legs share its middle and the feet have no say, or its hem would be drawn in between the legs and follow the toes in every step."""
    ids, legs, crotch = fit._legs(ref, False)
    d, j = legs.query(P, k=k)
    w = np.exp(-.5 * ((d - d[:, :1]) / np.clip(.055 + .35 * d[:, :1], 0, .13)) ** 2)
    i, u = near_skin(P, ref, k)
    f = np.clip((crotch + .04 - P[:, 1:2]) / .10, 0, 1)
    f = f * f * (3 - 2 * f)
    return np.concatenate([i, ids[j]], 1), np.concatenate([u * (1 - f), w / w.sum(1, keepdims=True) * f], 1)


class Cut:
    """The shape of one garment."""

    def __init__(self, item):
        self.item, self.name = item, item.info.get("ref", "template")
        F, uvF, reg = item.lod(3)
        self.T, src = geom.triangulate(F)
        self.V = item.V.astype(np.float64)
        self.uvT, self.reg = item.uv[geom.triangulate(uvF)[0]].astype(np.float32), reg[src].astype(np.int32)
        self.R, self.N, self.tubes = frames(self.name)
        self.used = np.unique(self.T)
        i, w = near_skin(self.V[self.used], self.name, 12)
        share = np.zeros((len(self.V), len(PARTS)), np.float32)
        share[self.used] = np.einsum("nk,nkp->np", w, _shares()[i])
        self.share = share[self.T].mean(1)
        self._S = {}

    def surface(self, part):
        """Triangles of some parts of the body ("all", "torso", "torso+arm.L" ...) as a surface, and their numbers."""
        if part not in self._S:
            k = np.arange(len(self.T)) if part == "all" else np.nonzero((self.share[:, [PARTS.index(p) for p in part.split("+")]] > .15).any(1))[0]
            self._S[part] = (geom.Surface(self.V, self.T[k]) if len(k) else None), k
        return self._S[part]

    @functools.cached_property
    def reach(self):
        """How far the loosest cloth stands off the skin."""
        u = self.used[:: max(1, len(self.used) // 1500)]
        d = fit._ref(self.name)[0].closest(self.V[u])[2]
        return float(np.clip(np.percentile(d, 99) + .02, .045, .25))

    def cast(self, part, P, D, reach=None, inside=.02):
        """Looks from outside at skin points P, against the directions D. Returns stand-off (nan = nothing there), triangle, corner shares."""
        S, k = self.surface(part)
        reach = reach or self.reach
        n = len(P)
        if S is None or not n:
            return np.full(n, np.nan), np.full(n, -1), np.zeros((n, 3))
        d, t = S.raycast(P + D * reach, -D, 1e-6, reach + inside)
        off = np.where(t >= 0, reach - d, np.nan)
        tri = np.where(t >= 0, k[np.maximum(t, 0)], -1)
        return off, tri, self.shares(tri, P + D * np.nan_to_num(off)[:, None])

    def shares(self, tri, P):
        a, b, c = (self.V[self.T[np.maximum(tri, 0), i]] for i in range(3))
        n = np.cross(b - a, c - a)
        nn = np.maximum((n * n).sum(1), 1e-20)
        u = (np.cross(b - P, c - P) * n).sum(1) / nn
        v = (np.cross(c - P, a - P) * n).sum(1) / nn
        return np.clip(np.stack([u, v, 1 - u - v], 1), 0, 1)

    @functools.cached_property
    def spans(self):
        """tube -> what it covers. Limbs: (from, to) in the places of the tube. torso: lowest and highest covered place of the seven columns."""
        X, out = T.template(), {}
        for name, tube in (("arm", X.arm), ("leg", X.leg), ("torso", X.torso)):
            for q in ("L", "R"):
                P, D = self.tubes[name + "." + q]
                off = self.cast("torso" if name == "torso" else name + "." + q, P.reshape(-1, 3), D.reshape(-1, 3))[0]
                on = np.isfinite(off).reshape(P.shape[:2])
                if name == "torso":
                    lo, hi = np.full(7, np.nan), np.full(7, np.nan)
                    for c in range(7):
                        r = _run(on[:, c])
                        if r:
                            lo[c], hi[c] = tube.t[r[0]], tube.t[r[1]]
                    out["torso." + q] = lo, hi
                else:
                    r = _run(on.mean(1) >= .5)
                    out[name + "." + q] = (float(tube.t[r[0]]), float(tube.t[r[1]])) if r and r[1] - r[0] > 1 else None
        return out

    @functools.cached_property
    def skirt(self):
        """Cloth that hangs below the hips as one tube: heights (rows), distance from the middle line (rows, 12), hem of every column (nan = open there). None for trousers and short tops."""
        if self.item.slot in NO_SKIRT:
            return None
        X = T.template()
        b = model.base()
        scale = np.ptp(self.R[:, 1]) / np.ptp(b.V[:, 1])
        crotch, hip = float((X.spot_B[X.spots["X"]] @ self.R)[0, 1]), HIP * scale
        ax = X.torso.at(np.array([HIP]))[1] @ self.R
        S, _ = self.surface("all")
        if S is None:
            return None
        # cloth that closes between the legs belongs to trousers, shorts and suits
        z0 = float(ax[0, 2])
        o = np.array([[x, crotch - .12 * scale, z0 + z] for x in (-.004, .004) for z in (-.035, -.015, .005, .025)])
        shut = (S.raycast(o, np.tile([0, 1.0, 0], (len(o), 1)), 1e-6, .185 * scale)[1] >= 0).mean() >= .4
        o = np.array([[0, crotch - d * scale, z0 + z] for d in (.04, .06, .09) for z in (-.03, 0, .03)])
        near = np.zeros(len(o), bool)
        for k in (1.0, -1.0):  # the inner sides of two legs
            near |= S.raycast(o, np.tile([k, 0, 0], (len(o), 1)), 1e-6, .075 * scale)[1] >= 0
        if shut and (near.any() or self.V[self.used, 1].min() > crotch - .07 * scale):
            return self._flap(S, z0, hip, crotch, scale)
        y = np.arange(hip + .02, .012, -.02)
        C = np.stack([0 * y, y, np.full(len(y), z0)], 1)

        def look(deg):  # from outside at every height: is there cloth, and how far from the middle
            a = np.radians(deg)
            D = np.stack([np.sin(a), 0 * a, np.cos(a)], -1)
            d, t = S.raycast((C[:, None] + D[None] * .95).reshape(-1, 3), np.tile(-D, (len(y), 1)), 1e-6, .945)
            on = (t >= 0).reshape(len(y), -1, 3)
            return on, np.where(on, .95 - d.reshape(on.shape), 0).sum(2) / np.maximum(on.sum(2), 1)

        on, r = look((ROUND[:, None] + np.array([-4.0, 0, 4.0])).ravel())
        on = on.any(2)
        r = np.where(on, r, np.nan)
        back = look(np.array([174.0, 180, 186]))[0].sum(2)[:, 0] > 1
        rows = np.argmin(back) if not back.all() else len(y)  # closed at the back down to here
        if rows < 2:  # open behind: an apron, one panel in front of both legs
            f = on[:, 0]
            rows = int(np.argmin(f)) if not f.all() else len(y)
            if rows < 2 or y[rows - 1] > crotch - .05 * scale:
                return None
        hem = y[rows - 1]
        if hem > hip - .03:
            return None
        ends = np.full(12, np.nan)
        for j in range(12):
            c = on[:rows + 6, j]
            k = np.argmin(c) if not c.all() else len(c)
            if k > 1 or (len(c) > 4 and c[2:5].any() and (k := 2 + (np.argmin(c[3:]) if not c[3:].all() else len(c) - 3))):
                ends[j] = y[min(k, len(y)) - 1]
        ends[np.nan_to_num(ends, nan=-1) > hip - .025] = np.nan
        for i in range(len(y)):
            g = np.isfinite(r[i])
            r[i] = np.interp(np.arange(12), np.nonzero(g)[0], r[i][g], period=12) if g.any() else np.nan
        return dict(y=y[:rows + 6], r=r[:rows + 6], hem=ends, scale=scale, axis=float(ax[0, 2]), low=float(np.nanmedian(ends)) if np.isfinite(ends).any() else hem)

    def _flap(self, S, z0, hip, crotch, scale):
        """The part of a jacket that hangs over trousers of the same item: found by the step at its hem."""
        y = np.arange(hip + .02, crotch - .26 * scale, -.01)
        a = np.radians(ROUND)
        D = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
        C = np.stack([0 * y, y, np.full(len(y), z0)], 1)
        d, t = S.raycast((C[:, None] + D[None] * .95).reshape(-1, 3), np.tile(-D, (len(y), 1)), 1e-6, .945)
        r = np.where(t >= 0, .95 - d, np.nan).reshape(len(y), 12)
        step = np.nan_to_num(r[:-2] - r[2:], nan=0.0)
        k = step.argmax(0)
        good = (step.max(0) > .011 * scale) & (k > 2)
        if good.sum() < 7:
            return None
        hem = y[k + 1]
        mid = np.median(hem[good])
        good &= np.abs(hem - mid) < .07
        if good.sum() < 7 or mid > hip - .03:
            return None
        hem = np.interp(np.arange(12), np.nonzero(good)[0], hem[good], period=12)
        for i in range(len(y)):
            g = np.isfinite(r[i]) & (y[i] >= hem - .001)
            r[i] = np.interp(np.arange(12), np.nonzero(g)[0], r[i][g], period=12) if g.sum() > 3 else r[max(i - 1, 0)]
        return dict(y=y, r=r, hem=hem, scale=scale, axis=z0, low=float(mid), flap=True)

    # ---- pictures of the item, small
    @functools.cached_property
    def picture(self):
        p = self.item.picture("color")
        if p is None:
            return None
        p = cv2.medianBlur(cv2.medianBlur(cv2.resize(p[..., :3], (384, 384), interpolation=cv2.INTER_AREA), 5), 5)  # dirt and weave go, shapes stay
        return PL.to_linear(p / 255.0).astype(np.float32)

    @functools.cached_property
    def mask(self):
        m = self.item.picture("mask")
        return None if m is None else cv2.resize(m if m.ndim == 3 else np.dstack([m] * 1)[..., :1], (384, 384), interpolation=cv2.INTER_AREA).reshape(384, 384, -1).astype(np.float32) / 255

    @functools.cached_property
    def lines(self):
        """Where lapels, pockets, collars and plackets cast a thin shadow: places that are darker than what is around them."""
        a = self.item.picture("ao")
        if a is None:
            return None
        a = cv2.resize(a if a.ndim == 2 else a[..., 0], (768, 768), interpolation=cv2.INTER_AREA).astype(np.float32) / 255
        on = (a > .03).astype(np.float32)  # black = nothing there
        around = cv2.GaussianBlur(a * on, (0, 0), 11) / np.maximum(cv2.GaussianBlur(on, (0, 0), 11), 1e-3)
        inside = cv2.erode(on, np.ones((5, 5), np.uint8)) > 0
        return (a < LINE * around) & inside

    @functools.cached_property
    def alpha(self):
        m = self.item.picture("alpha")
        return None if m is None else cv2.resize(m if m.ndim == 2 else m[..., 0], (384, 384), interpolation=cv2.INTER_AREA).astype(np.float32) / 255


def _run(on, gap=2):
    """First and last place of the longest run of True, holes of up to `gap` places do not count."""
    i = np.nonzero(on)[0]
    if not len(i):
        return None
    cut = np.nonzero(np.diff(i) > gap + 1)[0]
    a, b = np.concatenate([[0], cut + 1]), np.concatenate([cut, [len(i) - 1]])
    k = int(np.argmax(i[b] - i[a]))
    return int(i[a[k]]), int(i[b[k]])


@functools.lru_cache(maxsize=96)
def _cut(id, stamp, without=()):
    return Cut(library.item(id).without(without) if without else library.item(id))


def cut(item) -> Cut:
    f = item.folder / "mesh.npz"
    return _cut(item.id, f.stat().st_mtime, tuple(item.info.get("without", ()))) if item.folder.parent == library.ITEMS else Cut(item)


# ---------------------------------------------------------------- colours
SHADER = {"metal": "metal", "leather": "leather", "plastic": "leather", "glass": "glass"}
_LOOKS = {}


def look(item, style):
    """The colours of a garment as it is worn (kept for the next time)."""
    c = cut(item)
    k = (item.id, id(c), repr(sorted((a, b) for a, b in style.items() if a in ("colors", "fabric", "lined", "pattern", "pattern_colors", "pattern_size", "fade"))))
    if k not in _LOOKS:
        if len(_LOOKS) > 200:
            _LOOKS.pop(next(iter(_LOOKS)))
        _LOOKS[k] = Look(c, style)
    return _LOOKS[k]


def _tones(c):
    """Colour as eyes see it, light and shade count half: folds that are painted into a picture are not colours of their own."""
    x = PL.lch(c)
    return np.stack([x[..., 0] * .46, x[..., 1] * np.cos(x[..., 2]), x[..., 1] * np.sin(x[..., 2])], -1)


class Look:
    def __init__(self, c: Cut, style):
        it = c.item
        self.cut, self.style = c, style
        self.colors, self.dyed = paint.dyes(it, style)
        d = style.get("pattern") or ""
        self.design = "" if d == "solid" else d
        self.cloth = [paint.region_cloth(it, r, style) for r in range(max(len(it.regions), int(c.reg.max()) + 1))]
        self.sheer = any(bool(q.get("see_through")) for q, _ in self.cloth[:1]) and c.alpha is None
        kinds = np.array([SHADER.get(q["shader"], "cloth") for q, _ in self.cloth])
        n = len(c.T)
        a, b, e = (c.V[c.T[:, i]] for i in range(3))
        area = np.linalg.norm(np.cross(b - a, e - a), axis=1)
        self.plain = c.picture is None and not self.design
        if self.plain:
            self.col, self.kind = np.stack([self._region(r) for r in range(len(self.cloth))]), list(kinds)
            w = np.bincount(c.reg, area, len(self.cloth))
        else:
            raw = self.raw(np.arange(n), np.full((n, 3), 1 / 3), (a + b + e) / 3, geom.normalize(np.cross(b - a, e - a)))
            self.col, lab = flat(raw, area)
            self.kind = [str(kinds[np.bincount(c.reg[lab == k], area[lab == k], len(kinds)).argmax()]) if (lab == k).any() else "cloth" for k in range(len(self.col))]
            w = np.bincount(lab, area, len(self.col))
        self.tone = _tones(self.col)
        self.weight = w / max(w.sum(), 1e-12)
        self.main = int(np.argmax(w))

    def _region(self, r):
        cloth, reg = self.cloth[r]
        d = int(reg.get("dye", 1)) - 1
        free = 0 <= d < 3
        h = self.colors[d] if free and (self.dyed[d] or not reg.get("color")) else reg.get("color") or ""
        return np.asarray(paint._hex(h or cloth["color"]), float)

    def raw(self, tri, w, P=None, N=None):
        """Linear colour at places on the garment, before it is made flat."""
        c, st = self.cut, self.style
        uv = (c.uvT[tri] * w[..., None]).sum(1)
        reg = c.reg[tri]
        px = lambda im: im[np.clip(((1 - uv[:, 1]) * im.shape[0]).astype(int), 0, im.shape[0] - 1), np.clip((uv[:, 0] * im.shape[1]).astype(int), 0, im.shape[1] - 1)]
        out = np.zeros((len(tri), 3))

        def drawn(ground, m):
            s, t = uv[m, 0] * c.item.metres, uv[m, 1] * c.item.metres
            more = dict(P=P[m], N=N[m], item=c.item) if pattern.needs_body(self.design) else {}
            col = [ground] + [paint._hex(x) if x else None for x in (st.get("pattern_colors") or [])]
            return pattern.paint(self.design, s, t, col, .004, st.get("pattern_size", 1.0), **more)

        base = lambda own, by_hand: own if by_hand or pattern.ground(self.design) is None else pattern.ground(self.design)
        if c.picture is not None:
            own = px(c.picture)
            out[:] = own
            have = c.item.info.get("colors", [])
            if (any(self.dyed) or self.design) and have:
                M = np.ones((len(tri), 1)) if c.mask is None else px(c.mask)[:, :len(have)]
                L = own @ np.array([.2126, .7152, .0722])
                new, rest = np.zeros_like(out), np.clip(1 - M.sum(1), 0, 1)
                for a in range(M.shape[1]):
                    p = M[:, a:a + 1]
                    if self.dyed[a] or (self.design and a == 0):
                        l0 = float(np.array(paint._hex(have[a])) @ [.2126, .7152, .0722])
                        k = np.clip(L / max(l0, .012), 0, 4)
                        k = (1 + (k - 1) * .25 if l0 < .03 else k) ** .85
                        q = np.asarray(paint._hex(self.colors[a]), float)
                        if self.design and a == 0:
                            q = drawn(np.asarray(base(q, self.dyed[0]), float), np.arange(len(tri)))
                        new += p * np.minimum(q * k[:, None], .92)
                    else:
                        new += p * own
                out = new + rest[:, None] * own
        for r in np.unique(reg):
            cloth, R = self.cloth[r]
            if c.picture is not None and not R.get("repaint"):
                continue
            m = np.nonzero(reg == r)[0]
            d = int(R.get("dye", 1)) - 1
            out[m] = drawn(np.asarray(base(self._region(r), self.dyed[0]), float), m) if self.design and d == 0 else self._region(r)
        return out

    def at(self, tri, w, P=None, N=None):
        """Number of the flat colour at places on the garment, -1 where there is a hole."""
        c = self.cut
        if self.plain:
            k = c.reg[tri].astype(int)
        else:
            x = _tones(self.raw(tri, w, P, N))
            k = np.argmin(((x[:, None] - self.tone[None]) ** 2).sum(2), 1)
        if c.alpha is not None:
            uv = (c.uvT[tri] * w[..., None]).sum(1)
            n = len(c.alpha)
            k = np.where(c.alpha[np.clip(((1 - uv[:, 1]) * n).astype(int), 0, n - 1), np.clip((uv[:, 0] * n).astype(int), 0, n - 1)] < .4, -1, k)
        return k

    def line(self, tri, w):
        """True where a seam or an edge of the cut is drawn."""
        c = self.cut
        if c.lines is None:
            return np.zeros(len(tri), bool)
        uv = (c.uvT[tri] * w[..., None]).sum(1)
        return c.lines[np.clip(((1 - uv[:, 1]) * 768).astype(int), 0, 767), np.clip((uv[:, 0] * 768).astype(int), 0, 767)]

    def key(self, k, deep=False):
        c = self.col[k]
        if deep:  # a seam: darker, on dark cloth lighter
            c = c * .52 if PL.lch(c)[0] > .42 else np.minimum(c * 2.1 + .012, 1)
        return PL.key(self.kind[k], c)


def flat(raw, weight, most=5, near=.062):
    """A few flat colours for many: returns (colours, number of each input)."""
    x = _tones(raw)
    w = weight / max(weight.sum(), 1e-12)
    c = [x[np.argmin(((x - np.average(x, axis=0, weights=w + 1e-9)) ** 2).sum(1))]]
    for _ in range(most + 2):
        d = np.sqrt(np.min([((x - q) ** 2).sum(1) for q in c], 0))
        k = np.argmax(d * np.minimum(w * len(w), 1) ** .25)
        if d[k] < near or len(c) >= most + 2:
            break
        c.append(x[k])
    c = np.array(c)
    for _ in range(5):
        lab = np.argmin(((x[:, None] - c[None]) ** 2).sum(2), 1)
        c = np.stack([np.average(x[lab == k], axis=0, weights=w[lab == k] + 1e-9) if (lab == k).any() else c[k] for k in range(len(c))])
    # colours that hardly show go to their neighbour, then the closest pairs until few are left
    size = np.bincount(lab, w, len(c))
    keep = list(range(len(c)))
    while len(keep) > 1:
        d = np.linalg.norm(c[keep][:, None] - c[keep][None], axis=2) + 9 * np.eye(len(keep))
        small = [i for i, k in enumerate(keep) if size[k] < .006 or size[k] < .025 and d[i].min() < .16]
        if small:
            i = min(small, key=lambda q: size[keep[q]])
            j = int(np.argmin(d[i]))
        else:
            i, j = np.unravel_index(np.argmin(d), d.shape)
            if d[i, j] > near * .8 and len(keep) <= most:
                break
            if size[keep[i]] > size[keep[j]]:
                i, j = j, i
        size[keep[j]] += size[keep[i]]
        keep.pop(int(i))
    lab = np.argmin(((x[:, None] - c[keep][None]) ** 2).sum(2), 1)
    out = np.empty((len(keep), 3))
    for k in range(len(keep)):
        m = lab == k
        if not m.any():
            out[k] = raw.mean(0)
            continue
        L = raw[m] @ np.array([.2126, .7152, .0722])
        out[k] = raw[m][L >= np.percentile(L, 45)].mean(0)  # painted folds make cloth darker than it is
    return out, lab
