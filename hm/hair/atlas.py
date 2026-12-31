"""The texture shared by all game hair of a character. Real strands are drawn into its tiles as raw numbers (which strand, how far from the root,
how deep in the hair); colours are worked out afterwards, so a new hair colour does not need new strands."""
from __future__ import annotations

import math

import cv2
import numpy as np
from numba import njit, prange
from scipy.ndimage import gaussian_filter

from . import color as C
from . import kernels as K

# places in the atlas: left, bottom, right, top
CAP, BEARD = (.0, .60, .40, 1.0), (.40, .72, .68, 1.0)
BROW = {1: (.40, .66, .68, .72), -1: (.0, .54, .28, .60)}
LASH = {True: (.28, .54, .54, .60), False: (.54, .54, .68, .60)}
FILL = (.40, .60, .68, .66)
TILES = [(i * .085, .0, (i + 1) * .085, .54) for i in range(8)] + [(.68 + (i % 4) * .08, .5 * (1 - i // 4), .76 + (i % 4) * .08, 1 - .5 * (i // 4)) for i in range(8)]
CH = 6  # alpha, shade, grey lottery, root distance (square root of mm * 16), share of the length, height


@njit(cache=True, parallel=True, fastmath=True)
def _shrink(z, val, ss, out, r0, c0):
    """Average the drawing down to its final size. Channel 0 becomes the covered share of each pixel."""
    hh, ww, nc = z.shape[0] // ss, z.shape[1] // ss, val.shape[2]
    for y in prange(hh):
        for x in range(ww):
            n = 0
            for a in range(ss):
                for b in range(ss):
                    if z[y * ss + a, x * ss + b] < 1e8:
                        n += 1
                        for c in range(nc):
                            out[r0 + y, c0 + x, 1 + c] += val[y * ss + a, x * ss + b, c]
            if n:
                out[r0 + y, c0 + x, 0] = n / (ss * ss)
                for c in range(nc):
                    out[r0 + y, c0 + x, 1 + c] /= n


@njit(cache=True, parallel=True, fastmath=True)
def _small(out, q, low):
    """Reduced copy with colours weighted by coverage."""
    h, w, nc = out.shape
    for y in prange(low.shape[0]):
        for x in range(low.shape[1]):
            n = 0
            for a in range(y * q, min(y * q + q, h)):
                for b in range(x * q, min(x * q + q, w)):
                    n += 1
                    al = out[a, b, 0]
                    low[y, x, 0] += al
                    for c in range(1, nc):
                        low[y, x, c] += al * out[a, b, c]
            for c in range(nc):
                low[y, x, c] /= max(n, 1)


@njit(cache=True, parallel=True, fastmath=True)
def _compose(out, low, q, fill, dark, start, hole, lim, raw, which, one):
    """Put the drawing over a dark filling where hair is dense, and give empty pixels the colour of their neighbours."""
    h, w, nc = out.shape
    lh, lw = low.shape[0], low.shape[1]
    for y in prange(h):
        near = np.empty(nc)
        fy = min(max((y + .5) / q - .5, 0.0), lh - 1.001) if lh > 1 else 0.0
        i = int(fy)
        fy -= i
        i2 = min(i + 1, lh - 1)
        for x in range(w):
            fx = min(max((x + .5) / q - .5, 0.0), lw - 1.001) if lw > 1 else 0.0
            j = int(fx)
            fx -= j
            j2 = min(j + 1, lw - 1)
            for c in range(nc):
                near[c] = (low[i, j, c] * (1 - fx) + low[i, j2, c] * fx) * (1 - fy) + (low[i2, j, c] * (1 - fx) + low[i2, j2, c] * fx) * fy
            soft = near[0]
            al = out[y, x, 0]
            t = min(max((soft - start) / .42, 0.0), 1.0)
            base = t * t * (3 - 2 * t) * fill * (hole[y, x] if hole.shape[0] == h else 1.0)
            tot = al + (1 - al) * base
            k = al / max(tot, 1e-6) if al >= .02 or base > 0 else 0.0
            edge = min(min(y, h - 1 - y), min(x, w - 1 - x)) / lim
            raw[y, x, 0] = int(min(max(tot * min(edge, 1.0), 0.0), 1.0) * 255 + .5)
            for c in range(1, nc):
                v = near[c] / max(soft, 1e-4)
                if c == 5 and base > 0:
                    v *= dark
                v = out[y, x, c] * k + v * (1 - k)
                if c < 6:
                    raw[y, x, c] = int(min(max(v, 0.0), 1.0) * 255 + .5)
                else:
                    which[y, x] = int(v + .5)
            if one >= 0:
                which[y, x] = one


class Atlas:
    def __init__(self, size):
        self.n = size
        self.raw = np.zeros((size, size, CH), np.uint8)
        self.set = np.zeros((size, size), np.uint8)  # which colours a pixel uses

    def px(self, rect):
        n = self.n
        return round(rect[0] * n), round((1 - rect[3]) * n), round(rect[2] * n), round((1 - rect[1]) * n)

    def pad(self):
        return max(self.n / 1024 * 1.5, 1.5)

    def uv(self, rect, a, s):
        """Place in the texture of a point across (a) and along (s, root at the top) a tile."""
        x0, y0, x1, y1 = self.px(rect)
        p = self.pad()
        return np.stack([(x0 + p + np.asarray(a) * (x1 - x0 - 2 * p)) / self.n, 1 - (y0 + p + np.asarray(s) * (y1 - y0 - 2 * p)) / self.n], -1)

    def draw(self, rect, a, s, height, width, shade, lot, root_mm, along, which=0, fill=0.0, blur=5.0, thick=0.0, dark=.30, ss=2, start=.22, hole=None):
        """Strands (S, K): a, s in 0..1 inside the tile, height 0..1 (1 = on top), width in shares of the tile. which: colour set (number or per strand).
        thick: least width in pixels. ss: drawn that many times larger, so hairs much finer than a pixel still cover their true share of it.
        fill: how closed the dark layer below dense hair is, start: the density where it begins, hole: picture 0..1 that thins it out."""
        x0, y0, x1, y1 = self.px(rect)
        w, h = x1 - x0, y1 - y0
        p = self.pad()
        S, M = a.shape
        X = np.stack([p + a * (w - 2 * p), p + s * (h - 2 * p), 2 - height], -1).astype(np.float64)
        R = np.maximum(np.asarray(width) * (w - 2 * p) * .5, thick * .5).astype(np.float64)
        per = np.asarray(which)
        V = np.empty((S, M, 5 + (per.ndim > 0)), np.float32)
        V[..., 0], V[..., 1] = shade[:, None], lot[:, None]
        V[..., 2], V[..., 3], V[..., 4] = np.sqrt(np.clip(root_mm, 0, 4000)) / 63.3, along, height
        if per.ndim:
            V[..., 5] = per[:, None]
        out = np.zeros((h, w, 6 + (per.ndim > 0)), np.float32)
        bs = 1800 // ss
        for r0 in range(0, h, bs):
            for c0 in range(0, w, bs):
                hh, ww = min(bs, h - r0), min(bs, w - c0)
                x = (X - [c0, r0, 0]) * [ss, ss, 1]
                near = (x[..., 0].max(1) > -4) & (x[..., 0].min(1) < ww * ss + 4) & (x[..., 1].max(1) > -4) & (x[..., 1].min(1) < hh * ss + 4)
                if not near.any():
                    continue
                z = np.full((hh * ss, ww * ss), 1e9, np.float32)
                val = np.zeros(z.shape + (V.shape[2],), np.float32)
                tan = np.zeros(z.shape + (2,), np.float32)
                K.splat(np.ascontiguousarray(x[near]), np.ascontiguousarray(R[near] * ss), np.ascontiguousarray(V[near]), ww * ss, hh * ss, z, val, tan, 24, False, np.zeros((1, 1), np.int32))
                _shrink(z, val, ss, out, r0, c0)
        k = self.n / 4096
        q = 4
        low = np.zeros(((h + q - 1) // q, (w + q - 1) // q, out.shape[2]), np.float32)
        _small(out, q, low)
        for c in range(low.shape[2]):
            low[..., c] = gaussian_filter(low[..., c], (blur * k + .6) / q)
        _compose(out, low, q, float(fill), float(dark), float(start), np.ones((1, 1), np.float32) if hole is None else hole, 1.2 * k + .5, self.raw[y0:y1, x0:x1], self.set[y0:y1, x0:x1], -1 if per.ndim else int(per))

    def cover(self, rect):
        x0, y0, x1, y1 = self.px(rect)
        return self.raw[y0:y1, x0:x1, 0].mean() / 255


# ---------------------------------------------------------------- from numbers to colours
SET = ("s0", "s1", "s2", "r0", "r1", "r2", "t0", "t1", "t2", "w0", "w1", "w2", "var", "grey", "root_mm", "tip_from", "tip_soft", "sun", "own")


def color_row(t, root=None, root_mm=22.0, tip=None, tip_from=1.0, tip_soft=.4):
    s = np.asarray(t["sigma"], float)
    r = s * 1.14 if root is None else np.asarray(root, float)
    p = s if tip is None else np.asarray(tip, float)
    return np.r_[s, r, p, t.get("white", [.0145, .0165, .0205]), .12 + .85 * t["var"], t["grey"], root_mm, tip_from if tip is not None else 9.0, tip_soft, t.get("sun", 0), t.get("own", 0)]  # own: 1 = every white hair is seen by itself (stubble on skin), 0 = the usual share of this tier


@njit(cache=True, fastmath=True, inline="always")
def _ss(a, b, x):
    t = (x - a) / (b - a)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


@njit(cache=True, parallel=True, fastmath=True)
def _paint(raw, low, sets, T, lut, rough, col, orm, nor, strength, bulge, near, own):
    H, W = raw.shape[0], raw.shape[1]
    for y in prange(H):
        for x in range(W):
            t = T[sets[y, x]]
            u, g = raw[y, x, 1] / 255.0, raw[y, x, 2] / 255.0
            mm = (raw[y, x, 3] / 255.0 * 63.3) ** 2
            al, z = raw[y, x, 4] / 255.0, raw[y, x, 5] / 255.0
            k = math.exp((u - .5) * 1.9 * t[12])
            rw = 1 - _ss(t[14] * .7, t[14] * 1.25 + 1e-3, mm)
            tw = _ss(t[15] - .5 * t[16] - .01, t[15] + .5 * t[16] + .01, al) if t[15] < 5 else 0.0
            gw = _ss(.02, -.02, g - t[13]) if t[13] > 0 else 0.0
            if 0 < t[13] < .9:  # one painted hair stands for several, so none is quite white: it takes most of its grey from the hairs around it
                o_ = max(own, t[18])
                gw = (gw * o_ + near[y, x] * (1 - o_)) * (.62 + .33 * t[18]) + .015 * min(1.0, 2.5 * t[13])
            sun = 1 - .45 * t[17] * al
            occ = .30 + .70 * _ss(.0, .80, z)
            v0 = v1 = v2 = 0.0
            for c in range(3):
                s = t[c] * sun
                s = s + (t[6 + c] - s) * tw
                s = s + (t[3 + c] - s) * rw
                s = s * k
                v = .80 * math.exp(-math.sqrt(s) * 5.80 * .82) + .007  # like color.seen: the white shine of the surface keeps dark hair from turning red
                if gw > 0:  # white and dark hairs side by side: their light adds up. Mixing the pigment instead would give blond
                    v = v + ((.80 * math.exp(-math.sqrt(t[9 + c]) * 5.80 * .82) + .007) * min(math.exp((u - .5) * 1.0), 1.25) - v) * gw  # white hairs too catch more or less light: all equal they are a bathing cap
                v0, v1, v2 = (v, v1, v2) if c == 0 else (v0, v, v2) if c == 1 else (v0, v1, v)
            v = .30 * v0 + .59 * v1 + .11 * v2
            if v > .06:  # fair hair lets light through many times and ends pale gold, a card ends orange
                w = .040 * _ss(.06, .20, v) * (1 - _ss(.45, .70, v))
                v1, v2 = min(v1 + w, max(v1, .955 * v0)), min(v2 + w, max(v2, .89 * v0))  # white hair needs none of it, it would turn green
            k = (1.75 * (1 + .3 * math.exp(-v / .02)) / (1 + 2.3 * v) + .30 * _ss(.35, .90, v) / max(v, 1e-4)) * (.95 + .60 * _ss(.04, .16, v) * (1 - _ss(.40, .70, v))) * (1 - .35 * _ss(.58, .70, 1 - v1 / v0)) * occ  # measured: as bright as the strands of tier 1; one factor for all channels keeps the hue
            col[y, x, 0], col[y, x, 1], col[y, x, 2] = lut[min(int(v0 * k * 4095 + .5), 4095)], lut[min(int(v1 * k * 4095 + .5), 4095)], lut[min(int(v2 * k * 4095 + .5), 4095)]
            orm[y, x, 0] = min(int((.30 + .70 * _ss(.0, .75, z)) * 255), 255)
            orm[y, x, 1] = min(max(int((rough + .14 * (u - .5) + .42 * _ss(.75, .05, z)) * 255), 20), 255)
            orm[y, x, 2] = 0
            xa, xb, ya, yb = max(x - 1, 0), min(x + 1, W - 1), max(y - 1, 0), min(y + 1, H - 1)
            dx = (2.0 * raw[y, xb, 5] + raw[ya, xb, 5] + raw[yb, xb, 5] - 2.0 * raw[y, xa, 5] - raw[ya, xa, 5] - raw[yb, xa, 5]) / 2040.0
            dy = (2.0 * raw[yb, x, 5] + raw[yb, xa, 5] + raw[yb, xb, 5] - 2.0 * raw[ya, x, 5] - raw[ya, xa, 5] - raw[ya, xb, 5]) / 2040.0
            nx = -dx * strength - (float(low[y, xb]) - float(low[y, xa])) * bulge  # single hairs, and the round shape of whole locks
            ny = dy * strength + (float(low[yb, x]) - float(low[ya, x])) * bulge * .5
            q = 1 / math.sqrt(1 + nx * nx + ny * ny)
            nor[y, x, 0], nor[y, x, 1], nor[y, x, 2] = int((nx * q * .5 + .5) * 255 + .5), int((ny * q * .5 + .5) * 255 + .5), int((q * .5 + .5) * 255 + .5)


def paint(at, sets, rough=.42, tier=2):
    """All maps of an atlas: base_color, alpha, normal, orm and hair_data (depth, root to tip, strand)."""
    sets = np.asarray(sets, np.float64)
    n = at.n
    lin = np.linspace(0, 1, 4096)
    lut = np.clip(np.where(lin <= .0031308, lin * 12.92, 1.055 * lin ** (1 / 2.4) - .055) * 255 + .5, 0, 255).astype(np.uint8)
    col, orm, nor = (np.zeros((n, n, 3), np.uint8) for _ in range(3))
    k = n / 4096
    low = cv2.GaussianBlur(at.raw[..., 5].astype(np.float32) / 255, (0, 0), max(5.0 * k, .8))
    near = np.zeros((n, n), np.float32)  # share of white among the neighbours. The coarser the tier, the more real hairs one painted hair stands for: white stripes would look like straw
    if sets[:, 13].max() > 0:
        a = at.raw[..., 0].astype(np.float32)
        w = a * (at.raw[..., 2] < (sets[:, 13] * 255).astype(np.float32)[at.set])
        s = (0, 0), max(20.0 * k, 1.5)
        near = cv2.GaussianBlur(w, *s) / (cv2.GaussianBlur(a, *s) + 1e-2)
    _paint(at.raw, low, at.set, sets, lut, float(rough), col, orm, nor, 3.4 * (n / 2048) ** .5, 22.0 * k, near, {2: .50, 3: .24}.get(tier, .14))
    return dict(base_color=col, alpha=at.raw[..., 0].copy(), normal=nor, orm=orm, hair_data=at.raw[..., [5, 4, 1]].copy())
