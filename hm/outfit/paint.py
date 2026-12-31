"""Paints a garment: cloth, dye, pattern, prints, stitches, creases, wear and dirt become the pictures a renderer or a game engine needs.

`paint(item, style, size)` returns base_color (srgb uint8), normal (OpenGL uint8), orm (occlusion, roughness, metal uint8), alpha where there are
holes, and for close-ups `cover` (how much of the weave is hidden under ink, mud or snow).

style (all optional):
    colors      up to three '#rrggbb': dye of the first, second and third colour area of the item. '' keeps the original
    fabric      id from fabric.table(): cloth of the main region. '' keeps what the item is made of
    pattern     id from pattern.DESIGNS, drawn on the main colour area; pattern_colors, pattern_size (1 = normal)
    prints      list of prints, see prints.py
    fade dirt wet and the other states of state.py   0..1
    creases     -1 ironed .. 1 crumpled
    seed        any number: where stains, holes and creases fall
    tier        1-4: which baked normal map of the item is used
    fine        True: leave the weave out of the pictures, the renderer adds it from the tiling scan (tier 1)
"""
from __future__ import annotations

import concurrent.futures as cf
import functools
import threading

import cv2
import numpy as np

from .. import geom, model, noise
from . import fabric, library, pattern
from . import paint_kernels as K

LOW = 1024  # dirt, wear and body positions are worked out at this size (at twice this size for close-ups)
_pool, _lock = None, threading.Lock()


def pool():
    global _pool
    with _lock:
        if _pool is None:
            _pool = cf.ThreadPoolExecutor(4, thread_name_prefix="paint")
    return _pool


# ---------------------------------------------------------------- where every pixel lies
class Sheet:
    """Everything about an item that depends only on the picture size: which pixel shows which spot of the garment.

    mask, region (255 outside), panel: per pixel. Worked out when first asked for: P (metres on the reference body), N (outward normal), s, t (cloth metres, shifted per
    panel so that stripes meet at the side seams and the design is centred on the chest, t upwards), u, v (plain metres in the picture), edge and seam (metres to the next
    open edge and to the next seam), convex (-1 fold valley .. 1 ridge), strain (0..1: near joints, where cloth creases)."""

    def __init__(self, item, size):
        self.item, self.size = item, size
        self.texel = self.w = item.metres / size
        R = geom.UVRaster(item.uv, item.uvF, size)
        self.mask = R.mask
        tri = np.maximum(R.tri, 0)
        k, self.shift = shifts(item)
        reg = item.region[R.face_of_tri].astype(np.uint8)
        self.region = np.where(R.mask, reg[tri], 255).astype(np.uint8)
        self.panel = k[R.face_of_tri].astype(np.uint16)[tri]
        self.idx = np.flatnonzero(R.mask).astype(np.int32)
        if size <= LOW:
            self._r = R
        self.used = 0

    low = property(lambda s: s if s.size <= LOW else sheet(s.item, LOW if s.size <= 2 * LOW else 2 * LOW))

    def _interp(self, data, faces):
        R = self.__dict__.get("_r") or geom.UVRaster(self.item.uv, self.item.uvF, self.size)
        return R.interpolate(np.asarray(data, np.float32), faces)

    P = functools.cached_property(lambda s: s._interp(s.item.V, s.item.F))
    N = functools.cached_property(lambda s: s._interp(geom.vertex_normals(s.item.V.astype(np.float64), s.item.F), s.item.F))

    @functools.cached_property
    def _st(self):
        x = (np.arange(self.size, dtype=np.float32) + .5) * self.texel
        return np.meshgrid(x, (self.item.metres - x).astype(np.float32))

    u = property(lambda s: s._st[0])
    v = property(lambda s: s._st[1])
    s = functools.cached_property(lambda q: q.u + q.shift[q.panel, 0])
    t = functools.cached_property(lambda q: q.v + q.shift[q.panel, 1])

    def forget(self):
        """Large pictures only: drop what is quick to make again."""
        if self.size > LOW:
            for k in ("P", "N", "_st", "s", "t"):
                self.__dict__.pop(k, None)

    @functools.cached_property
    def spill(self):
        """Empty pixels next to the panels and the covered pixel each of them copies, so that mip-maps never pull in the background."""
        m = self.mask.astype(np.uint8)
        pad = max(4, self.size // 256)
        near = cv2.dilate(m, np.ones((2 * pad + 1,) * 2, np.uint8)) > m
        if not near.any():
            return np.zeros(0, np.int32), np.zeros(0, np.int32)
        _, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
        lut = np.zeros(lab.max() + 1, np.int32)
        lut[lab.ravel()[self.idx]] = self.idx
        dst = np.flatnonzero(near).astype(np.int32)
        return dst, lut[lab.ravel()[dst]]

    def _lines(self, edges):
        """Metres from every pixel to the nearest of these uv edges (k, 2, 2)."""
        im = np.full((self.size, self.size), 255, np.uint8)
        q = np.stack([edges[..., 0] * self.size, (1 - edges[..., 1]) * self.size], -1)
        cv2.polylines(im, list(np.round(q * 16).astype(np.int32)), False, 0, 1, cv2.LINE_8, 4)
        return cv2.distanceTransform(im, cv2.DIST_L2, 5) * self.texel if len(edges) else np.full(im.shape, 9.0, np.float32)

    @functools.cached_property
    def _borders(self):
        """(open edges, seams) as uv segments."""
        it = self.item
        F, U = geom.as_quads(it.F), geom.as_quads(it.uvF)
        a, b, ua, ub = [], [], [], []
        for i in range(4):
            j = (i + 1) % 4
            ok = F[:, i] != F[:, j]
            a.append(F[ok, i]), b.append(F[ok, j]), ua.append(U[ok, i]), ub.append(U[ok, j])
        a, b, ua, ub = (np.concatenate(x).astype(np.int64) for x in (a, b, ua, ub))
        def count(p, q, n):
            k = np.minimum(p, q) * n + np.maximum(p, q)
            _, inv, c = np.unique(k, return_inverse=True, return_counts=True)
            return c[inv.reshape(-1)]
        bare, cut = count(a, b, len(it.V)) == 1, count(ua, ub, len(it.uv)) == 1
        seg = np.stack([it.uv[ua], it.uv[ub]], 1)
        return seg[bare], seg[cut & ~bare]

    edge = functools.cached_property(lambda s: s._lines(s._borders[0]))
    seam = functools.cached_property(lambda s: s._lines(s._borders[1]))

    @functools.cached_property
    def convex(self):
        it = self.item
        V = it.V.astype(np.float64)
        A = geom.adjacency(len(V), it.F).tocsr().astype(np.float64)
        n = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
        N = geom.vertex_normals(V, it.F)
        d = A @ V / n[:, None] - V
        e = np.sqrt(np.maximum(geom.face_areas(V, it.F).mean(), 1e-9))
        h = -np.einsum("ij,ij->i", d, N) / (e * e) * 4
        for _ in range(3):
            h = .4 * h + .6 * (A @ h) / n
        c = np.clip(self._interp(h, it.F) / 90, -1, 1)
        nm = it.picture("normal")
        if nm is not None:
            q = min(self.size, 1024)
            nm = cv2.resize(nm[..., :3], (q, q), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
            s = nm[..., :2] / np.maximum(nm[..., 2:], .2)
            s = cv2.GaussianBlur(s, (0, 0), max(.0022 / (it.metres / q), .8))
            lap = (cv2.Sobel(s[..., 0], cv2.CV_32F, 1, 0, scale=.125) - cv2.Sobel(s[..., 1], cv2.CV_32F, 0, 1, scale=.125)) / (it.metres / q)
            c = np.clip(c + cv2.resize(np.clip(lap / 70, -1, 1), (self.size, self.size)), -1, 1)
        return (c * self.mask).astype(np.float32)

    @functools.cached_property
    def strain(self):
        """Creases gather at elbows, armpits, waist, crotch and knees."""
        J = joints(self.item)
        P = self.item.V.astype(np.float64)
        g = np.full(len(P), .10)
        for n, r, k in (("elbow", .085, 1.0), ("arm", .075, .75), ("leg", .10, .9), ("knee", .10, .8), ("hand", .07, .5), ("foot", .10, .7)):
            for side in ("left", "right"):
                c = J[f"{side}_{n}"]
                g = np.maximum(g, k * np.exp(-((P - c) ** 2).sum(1) / (2 * r * r)))
        w = J["spine_1"]
        g = np.maximum(g, .65 * np.exp(-((P[:, 1] - w[1]) / .07) ** 2) * (np.abs(P[:, 0]) < .25))
        return np.clip(self._interp(g, self.item.F), 0, 1)

    def runs(self, where=None, n=1 << 17):
        """Pixels in handy pieces."""
        i = self.idx if where is None else self.idx[where.ravel()[self.idx]]
        return [i[k:k + n] for k in range(0, len(i), n)]

    def spots(self, i):
        """s, t in metres for flat pixel numbers."""
        y, x = np.divmod(i, self.size)
        sh = self.shift[self.panel.ravel()[i]]
        return ((x + .5) * self.texel + sh[:, 0]).astype(np.float32), (self.item.metres - (y + .5) * self.texel + sh[:, 1]).astype(np.float32)

    def body(self, i, field):
        """Values of a picture-sized field of the low sheet (P, N ...) at flat pixel numbers."""
        L = self.low
        if L is self:
            return field.reshape(-1, field.shape[-1])[i]
        y, x = np.divmod(i, self.size)
        f = L.size / self.size
        return field.reshape(-1, field.shape[-1])[np.minimum((y * f).astype(np.int64), L.size - 1) * L.size + np.minimum((x * f).astype(np.int64), L.size - 1)]


@functools.lru_cache(maxsize=8)
def _sheet(id, stamp, size):
    return Sheet(library.item(id), size)


def _stored(item):
    return not (item.info.get("without") or item.info.get("painted")) and (item.folder.parent == library.ITEMS)


def sheet(item, size):
    if _stored(item):
        return _sheet(item.id, (item.folder / "mesh.npz").stat().st_mtime, size)
    k = item.__dict__.setdefault("_sheets", {})
    if size not in k:
        k[size] = Sheet(item, size)
    return k[size]


@functools.lru_cache(maxsize=64)
def _shifts(id, stamp):
    return _make_shifts(library.item(id))


def shifts(item):
    if _stored(item):
        return _shifts(item.id, (item.folder / "mesh.npz").stat().st_mtime)
    return item.__dict__.setdefault("_shifts", None) or item.__dict__.__setitem__("_shifts", _make_shifts(item)) or item.__dict__["_shifts"]


def _make_shifts(item):
    """Panel of every face and the shift (metres) that puts each panel at its place on the body: t grows upwards from the chest."""
    from . import atlas

    isl = atlas.islands(item.uv, item.uvF)
    n = isl.max() + 1
    c = item.uv[item.uvF].mean(1) * item.metres
    P = item.V[item.F].mean(1)
    w = geom.face_areas(item.V, item.F) + 1e-12
    W = np.bincount(isl, w, n)
    m = lambda x: np.bincount(isl, w * x, n) / W
    along = P[:, 1] - 1.30
    side = np.abs(m(P[:, 0])) > .12  # a sleeve or a trouser leg: centre it on itself
    s0 = np.where(side, m(c[:, 0]), m(c[:, 0]) - m(P[:, 0]))
    return isl, np.stack([-s0, _meet(item, isl, m(along) - m(c[:, 1]), W)], 1).astype(np.float32)


def _meet(item, isl, t0, area):
    """Moves the panels up or down until stripes and checks meet at the seams that run up the garment (side seams, trouser seams, sleeve seams)."""
    n = len(t0)
    if n < 2 or n > 400:
        return t0
    F, U = item.F, item.uvF
    f = np.repeat(np.arange(len(F)), 4)
    a, b, ua, ub = F.ravel(), np.roll(F, -1, 1).ravel(), U.ravel(), np.roll(U, -1, 1).ravel()
    ok = a != b
    f, a, b, ua, ub = f[ok], a[ok], b[ok], ua[ok], ub[ok]
    flip = a > b
    a, b, ua, ub = np.where(flip, b, a), np.where(flip, a, b), np.where(flip, ub, ua), np.where(flip, ua, ub)
    o = np.lexsort((b, a))
    f, a, b, ua, ub = f[o], a[o], b[o], ua[o], ub[o]
    p = np.flatnonzero((a[1:] == a[:-1]) & (b[1:] == b[:-1]))
    i, j = isl[f[p]], isl[f[p + 1]]
    q = i != j
    p, i, j = p[q], i[q], j[q]
    if not len(p):
        return t0
    e = (item.uv[ub] - item.uv[ua]) * item.metres
    mid = .5 * (item.uv[ub] + item.uv[ua])[:, 1] * item.metres
    ln = np.maximum(np.linalg.norm(e, axis=1), 1e-9)
    up, up2 = e[p, 1] / ln[p], e[p + 1, 1] / ln[p + 1]
    w = ln[p] * np.clip((np.abs(up) - .75) * 6, 0, 1) * np.clip((np.abs(up2) - .75) * 6, 0, 1) * (up * up2 > 0)
    A, r = np.diag(.03 * area / area.max() + 1e-4), (.03 * area / area.max() + 1e-4) * t0
    gap = mid[p + 1] - mid[p]  # t_i - t_j wanted
    np.add.at(A, (i, i), w), np.add.at(A, (j, j), w), np.add.at(A, (i, j), -w), np.add.at(A, (j, i), -w)
    np.add.at(r, i, w * gap), np.add.at(r, j, -w * gap)
    return np.linalg.solve(A, r)


@functools.lru_cache(maxsize=8)
def _joints(ref):
    b = model.base()
    V, J = library.bodies()[ref].astype(np.float64), np.asarray(b.joints, np.float64)
    out = {}
    for n, j in zip(b.joint_names, J):  # the joint moves like the skin around it
        w = np.exp(-((b.V - j) ** 2).sum(1) / (2 * .06 ** 2)) + 1e-12
        out[n] = j + (w[:, None] * (V - b.V)).sum(0) / w.sum()
    return out


def joints(item):
    """Joint positions of the body the item was made on."""
    return _joints(item.info.get("ref", "template"))


# ---------------------------------------------------------------- small helpers
def _hex(h):
    return fabric.to_linear(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8))


def lum(c):
    return c @ np.array([.2126, .7152, .0722], np.float32)


def _grow(img, size):
    if img.shape[0] != size or img.shape[1] != size:
        img = cv2.resize(img, (size, size), interpolation=cv2.INTER_CUBIC if img.shape[0] < size else cv2.INTER_AREA)
    return img


@functools.lru_cache(maxsize=1)
def _luts():
    x = np.arange(256, dtype=np.uint8)
    return fabric.to_linear(x), (fabric.to_srgb(np.arange(4096) / 4095.0) * 255 + .5).astype(np.uint8)


@functools.lru_cache(maxsize=1)
def crumpled():
    """A repeating crumpled sheet: slopes (h, w, 2) with a spread of 1 and heights. Eight creases fit across it."""
    h = cv2.imread(str(fabric.DATA / "crumple.png"), cv2.IMREAD_UNCHANGED).astype(np.float32)
    h = (h - h.mean()) / h.std()
    s = np.stack([np.roll(h, -1, 1) - np.roll(h, 1, 1), np.roll(h, 1, 0) - np.roll(h, -1, 0)], -1)
    return np.ascontiguousarray(s / s.std()).astype(np.float32), h


def region_cloth(item, r, style):
    """Fabric of region number r after the user's choice."""
    reg = item.regions[r] if r < len(item.regions) else item.regions[0]
    f = reg.get("fabric") or ""
    if style.get("fabric") and (r == 0 or reg.get("follows")):
        f = style["fabric"]
        if style.get("lined") and fabric.see_through(f):  # lace on a lining: nothing shines through
            return fabric.get(f) | {"named": True, "see_through": False, "alpha_mode": None, "lining": True}, reg
    return fabric.get(f or "twill") | {"named": bool(f)}, reg


def lining(c):
    """Linear colour of the lining under cloth of the colour c: deeper, but not under black lace, whose flowers would be lost."""
    c = np.asarray(c, np.float32)
    k = np.clip((lum(c) - .012) / .03, 0, 1)[..., None]
    return c * (1 - k + .50 * k) + (1 - k) * .030


def dyes(item, style):
    """The colour of the three areas: what the user chose, else what the item came with."""
    own = list(item.info.get("colors", []))
    new = list(style.get("colors") or [])
    return [(new[i] if i < len(new) and new[i] else (own[i] if i < len(own) else "")) for i in range(3)], [bool(i < len(new) and new[i]) for i in range(3)]


def see_through(item, style):
    """Can the skin be seen through this garment as it is styled? (open or clear cloth, holes)"""
    if item.info.get("see_through") or float(style.get("torn", 0) or 0) > .02 or float(style.get("burnt", 0) or 0) > .25:
        return True
    return any(bool(region_cloth(item, r, style)[0].get("see_through")) for r in range(len(item.regions)))


# ---------------------------------------------------------------- the painter
class Work:
    """The pictures while they are being painted: linear colour, slopes (dh/dx, dh/dy upwards), roughness, metal, occlusion, cover, alpha."""

    def __init__(self, S, style):
        z, n = np.zeros, (S.size, S.size)
        self.S, self.style, self.fine = S, style, bool(style.get("fine"))
        self.col, self.slope = np.full(n + (3,), .5, np.float32), z(n + (2,), np.float32)
        self.rough, self.metal, self.cover = np.full(n, .8, np.float32), z(n, np.float32), z(n, np.float32)
        self.alpha = None

    def holes(self):
        if self.alpha is None:
            self.alpha = np.ones((self.S.size, self.S.size), np.float32)
        return self.alpha

    def lay(self, m, color, rough=.9, tint=False, opacity=1.0, hard=1.0, hide=1.0, height=None, var=None):
        """Put a layer over the cloth, see paint_kernels.lay. m and the others may be of any smaller size."""
        m = np.ascontiguousarray(m, np.float32)
        one = np.ones(m.shape, np.float32) if var is None else np.ascontiguousarray(var, np.float32)
        h = m if height is None else np.ascontiguousarray(height, np.float32)
        K.lay(self.col, self.rough, self.metal, self.slope, self.cover, m, h, np.asarray(color, np.float32), bool(tint), float(opacity), float(hard), float(rough), float(hide if not tint else hide * 0), float(self.S.item.metres / m.shape[0]), height is not None, one)


def _unprinted(own, M, c0):
    """A photograph of printed cloth without its print: one area with only the broad light and dark left. Dyed as it is, flowers and leaves stay as blotches."""
    from scipy.ndimage import gaussian_filter

    n, k = own.shape[0], max(own.shape[0] // 128, 1)
    w = np.clip(M.astype(np.float32).sum(2), 0, 255)
    low = lambda a: a[: n // k * k, : own.shape[1] // k * k].reshape(n // k, k, -1, k).mean((1, 3))
    a, b = low(own.astype(np.float32).mean(2) * w), low(w)
    g = gaussian_filter(a, 5) / np.maximum(gaussian_filter(b, 5), .5)
    g = cv2.resize(g.astype(np.float32), (own.shape[1], n), interpolation=cv2.INTER_LINEAR).clip(0, 255)
    mean = float((g * w).sum() / max(w.sum(), 1))
    c0 = c0.copy()
    c0[0] = _hex("#" + 3 * f"{int(round(mean)):02x}")
    M = np.zeros_like(M)
    M[..., 0] = w.astype(np.uint8)
    return np.ascontiguousarray(np.repeat(np.rint(g).astype(np.uint8)[..., None], 3, 2)), M, c0


def paint(item, style=None, size=2048):
    style = dict(style or {})
    S = sheet(item, size)
    W = Work(S, style)
    m, n = S.mask, (size, size)
    lin, _ = _luts()
    colors, dyed = dyes(item, style)
    own = item.picture("color")
    design = style.get("pattern") or ""
    design = "" if design == "solid" else design
    tier = int(style.get("tier") or (1 if W.fine else 2))

    def drawn(ground, where):
        """The pattern on the wanted pixels."""
        c = [ground] + [_hex(x) if x else None for x in (style.get("pattern_colors") or [])]
        out = np.zeros(n + (3,), np.float32)
        flat, need = out.reshape(-1, 3), pattern.needs_body(design)
        L = S.low

        def job(i):
            s, t = S.spots(i)
            more = dict(P=S.body(i, L.P), N=S.body(i, L.N), item=item) if need else {}
            K.put(flat, i, pattern.paint(design, s, t, c, S.texel, style.get("pattern_size", 1.0), **more).astype(np.float32))

        if need:
            L.P, L.N  # made here once, not by four threads
        list(pool().map(job, S.runs(where)))
        return out

    own_ground = pattern.ground(design)
    ground = lambda i, base: _hex(colors[i]) if dyed[i] or own_ground is None else own_ground
    if own is not None:
        own = np.ascontiguousarray(_grow(own[..., :3], size))
        if any(dyed) or design:
            M, have = item.picture("mask"), item.info["colors"]
            M = np.full(n + (1,), 255, np.uint8) if M is None else np.ascontiguousarray(_grow(M if M.ndim == 3 else M[..., None], size).reshape(n + (-1,))[..., :len(have)])
            k = min(M.shape[2], len(have))
            c0, c1 = np.array([_hex(h) for h in have[:k]], np.float32), np.array([_hex(h) for h in colors[:k]], np.float32)
            on = np.array([2 if design and i + 1 in (style.get("flat") or ()) else dyed[i] or (design != "" and i == 0) for i in range(k)], np.int64)
            if style.get("plain"):
                own, M, c0 = _unprinted(own, M, c0)
            pat = drawn(ground(0, None), M[..., 0] > 0) if design else np.zeros((1, 1, 3), np.float32)
            K.recolor(own, M[..., :k], lin, c0, c1, on, pat, bool(design), W.col)
            del pat
        else:
            K.linear(own, lin, W.col)

    plan = []
    for r in np.unique(item.region):
        cloth, reg = region_cloth(item, int(r), style)
        plan.append((int(r), cloth))
        if own is None or reg.get("repaint"):
            d = int(reg.get("dye", 1)) - 1
            free = 0 <= d < 3
            h = colors[d] if free and (dyed[d] or not reg.get("color")) else reg.get("color") or ""
            if design and d == 0:
                g = _hex(h or cloth["color"]) if dyed[0] or own_ground is None else own_ground
                w = S.region == r
                pat = drawn(g, w)
                W.col[w] = pat[w]
                del pat
            else:
                K.fill_region(S.region, int(r), _hex(h or cloth["color"]).astype(np.float32), W.col)
        amount = 1.0 if own is None or style.get("fabric") else .75
        T = fabric.tile(cloth["id"], S.texel)
        gloss, solid = float(cloth.get("gloss", 1)), bool(cloth.get("metallic")) and not cloth.get("metal")
        if T is not None and not W.fine:
            if T["alpha"] is not None:
                W.holes()
            K.weave(S.region, int(r), _packed(cloth["id"], S.texel), item.metres / T["size"][0], item.metres / T["size"][1], amount, gloss, T["metal"] is not None, T["alpha"] is not None, solid, W.col, W.slope, W.rough, W.metal, W.alpha if W.alpha is not None else W.rough)
        else:  # close-ups: the shader brings the variation, the picture holds the average
            K.set_region(S.region, int(r), float(cloth["rough"]) * gloss, W.rough)
            K.set_region(S.region, int(r), 1.0 if solid or (W.fine and cloth.get("metal")) else 0.0, W.metal)
        if cloth.get("lustre") and not W.fine and T is not None and T["metal"] is None:  # satin throws its light back in its own colour; with a white shine it looks like latex. Blender has a shader of its own for that (tier 1)
            K.set_region(S.region, int(r), float(cloth["lustre"]), W.metal)

    for r, cloth in plan:
        if cloth.get("lining") and W.alpha is not None:
            w = S.region == r
            c, a = W.col[w], W.alpha[w][:, None]
            W.col[w], W.alpha[w] = c * a + lining(c) * (1 - a), 1.0
    if W.alpha is not None and all(c.get("lining") or not c.get("see_through") for _, c in plan):
        W.alpha = None

    nm = next((x for q in ([f"normal{tier}"] if tier > 2 else []) + ["normal"] if (x := item.picture(q)) is not None), None)
    if nm is not None:
        K.add_normal(W.slope, np.ascontiguousarray(_grow(nm[..., :3], size)), 1.0)
    a = item.picture("ao")
    ao = np.ones(n, np.float32) if a is None else cv2.resize(a if a.ndim == 2 else a[..., 0], n, interpolation=cv2.INTER_CUBIC).astype(np.float32) / 255
    if a is not None and not W.fine:  # with few triangles the edge of a lapel does not lie exactly where the dark below it begins
        r = max(1, round(.004 / item.metres * size))
        ao = np.maximum(ao, .9 * cv2.dilate(ao, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))))
    if a is not None:  # cloth throws light into its own folds: never black. A groove that is deep on the table stands open on another body, and showed as a black slit there
        ao = np.maximum(ao, .34 + .45 * ao)
    _creases(S, W, style, plan, ao)
    A = item.picture("alpha")
    if A is not None:
        W.holes()
        W.alpha *= _grow(A if A.ndim == 2 else A[..., 0], size).astype(np.float32) / 255
    if style.get("prints"):
        from . import prints

        prints.apply(item, S, W, style)
    if "stitch_pts" in item.mesh:
        from . import stitch

        W.col, W.slope, W.rough, ao = stitch.draw(item, style | _thread(item, style, S, W), S, W.col, W.slope, W.rough, ao)
    from . import state

    state.apply(item, S, W, style, ao, [c for _, c in plan])
    return _finish(S, W, ao)


@functools.lru_cache(maxsize=24)
def _packed(id, texel):
    T = fabric.tile(id, texel)
    h = T["rough"].shape
    z = np.zeros(h, np.float32)
    return np.ascontiguousarray(np.dstack([T["ratio"], T["slope"], T["rough"], z if T["metal"] is None else T["metal"], z + 1 if T["alpha"] is None else T["alpha"]]).astype(np.float32))


def _thread(item, style, S, W):
    """Sewing thread is dyed to match, but it is smoother and tighter than the cloth, so it always reads a little lighter (on white cloth: darker)."""
    if style.get("thread") or item.info.get("thread") or item.info.get("threads") or style.get("pattern") or item.picture("color") is not None:
        return {}
    i = S.idx[:: max(1, len(S.idx) // 5000)]
    i = i[S.region.ravel()[i] == 0]
    if not len(i):
        return {}
    c = np.median(W.col.reshape(-1, 3)[i], 0)
    c = c * .70 if lum(c) > .45 else c * 1.45 + .012
    return {"thread": "#%02x%02x%02x" % tuple(int(v) for v in fabric.to_srgb(np.clip(c, 0, 1)) * 255 + .5)}


def _creases(S, W, style, plan, ao):
    """Little creases that no pattern maker sews: more in linen than in wool, more at the elbow than on the back."""
    want = float(style.get("creases", 0) or 0)
    f = 1 + want * (1.0 if want < 0 else 1.8)
    if f <= .02 or S.item.moves != "cloth" or S.item.info.get("creases") == 0:
        return
    L = S.low
    q = 512
    st = cv2.resize(L.strain, (q, q), interpolation=cv2.INTER_AREA)
    reg = cv2.resize(S.region, (q, q), interpolation=cv2.INTER_NEAREST)
    amp, size = np.zeros((q, q), np.float32), .02
    for r, cloth in plan:
        k = float(cloth.get("crumple", 0))
        amp[reg == r] = k
        if r == 0 or k > .5:
            size = float(cloth.get("crease_size", .02))
    amp *= (.35 + 1.25 * st) * .16 * f * float(S.item.info.get("creases", 1))
    if amp.max() > .004:
        s, h = crumpled()
        K.crease(W.slope, ao, S.mask, s, h, amp, size * 8, size * 8, S.item.metres, 1.7, .35, float(int(style.get("seed", 0) or 0) % 97))


def _finish(S, W, ao):
    n, (_, out8) = (S.size, S.size), _luts()
    dst, src = S.spill
    col, nrm, orm = (np.zeros(n + (3,), np.uint8) for _ in range(3))
    K.shade_and_encode(W.col, ao, out8, .38, col)  # a little shade in the picture itself: folds swallow light
    K.encode_slope(W.slope, nrm)
    K.pack(ao, W.rough, W.metal, orm)
    off = ~S.mask
    col[off], nrm[off], orm[off] = 0, (128, 128, 255), (255, 200, 0)
    for x in (col, nrm, orm):
        K.bleed(x.reshape(-1, 3), dst, src)
    out = {"base_color": col, "normal": nrm, "orm": orm}
    if W.alpha is not None:
        a = (np.clip(W.alpha, 0, 1) * 255 + .5).astype(np.uint8)
        a[off] = 0
        K.bleed(a.reshape(-1, 1), dst, src)
        out["alpha"] = a
    if W.fine and W.cover.max() > .02:
        c = (np.clip(W.cover, 0, 1) * 255 + .5).astype(np.uint8)
        K.bleed(c.reshape(-1, 1), dst, src)
        out["cover"] = c
    S.forget()
    return out
