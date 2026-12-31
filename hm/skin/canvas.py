"""The layers one skin texture is painted on, and the compiled loops that fill them at full resolution."""
from __future__ import annotations

import functools

import cv2
import numpy as np

from . import micro, pigment
from .atlas import atlas
from .kernels import _bil, _finish, _normals, _pigments, lay  # noqa: F401


@functools.lru_cache(maxsize=4)
def _bleed(part, size, pixels=12):
    """Which pixels just outside the islands copy which pixel inside."""
    m = micro.coverage(atlas(part, min(2048, max(size, 512))), size).astype(np.uint8)
    d, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    inside = np.flatnonzero(m)
    lut = np.zeros(lab.max() + 1, np.int64)
    lut[lab.ravel()[inside]] = inside
    out = np.flatnonzero((d > 0) & (d <= pixels))
    return out, lut[lab.ravel()[out]]


def up(a, size):
    return a if a.shape[0] == size else cv2.resize(a, (size, size), interpolation=cv2.INTER_LINEAR if a.shape[0] < size else cv2.INTER_AREA)


class Canvas:
    """One skin sheet (head or body) while it is being painted.

    Low-resolution control maps (C x C): lm, lb = log melanin and blood; amp = strength of the micro-relief; rough; oil.
    Full-size layers (S x S): h height in micrometres, mk pore/furrow/plate masks, M, B pigments, rgb linear colour.
    """

    def __init__(self, part, size, control=2048):
        self.part, self.size = part, size
        self.C = min(control, max(size, 512))
        self.A = atlas(part, self.C)
        z = lambda v: np.full((self.C, self.C), v, np.float32)
        self.lm, self.lb, self.amp, self.mot, self.rough, self.spec = z(0), z(0), z(1), z(1), z(.45), z(.5)
        self.poreness = z(1)
        self.wave = z(0)  # medium unevenness and lines, micrometres
        self.crepe = None  # strength of the net of fine old-age wrinkles
        self.fold = z(0)  # wide folds in micrometres; they move the geometry too
        self.lines = None  # depth of drawn lines at full size
        self.metal = None  # control map 0..1 of metallic make-up
        self.flakes = None  # full-size uint8, 255 on glitter
        self.film = 0.0  # 0..1 how much water or sweat covers the skin
        self.weights = {}
        self.tint = None  # (C, C, 3) multiplier for things that are not pigment

    def r(self, name):
        return self.A["r_" + name]

    def big(self, a):
        """Control map -> full size."""
        return up(np.asarray(a, np.float32), self.size)

    def small(self, a):
        """Full size -> control map."""
        return up(np.asarray(a, np.float32), self.C)

    def glaze(self, mask, tint):
        """Multiply the skin colour by `tint` where mask is 1 (soft things under the skin). Before `colour`."""
        if self.tint is None:
            self.tint = np.ones((self.C, self.C, 3), np.float32)
        self.tint *= np.exp(np.asarray(mask, np.float32)[..., None] * np.log(np.asarray(tint, np.float32)))

    def glaze_rgb(self, mask, tint):
        """The same after `colour`."""
        if getattr(self, "rgb", None) is None:
            return self.glaze(mask, tint)
        m = self.big(mask)
        for c in range(3):
            self.rgb[..., c] *= np.exp(m * np.float32(np.log(tint[c])))

    def paint_full(self, cover, colour, geo=0.0):
        """Lay a colour over the skin. cover: full-size 0..1. geo 1 = a stain that tints, 0 = opaque paint."""
        lay(self.rgb, np.asarray(cover, np.float32), np.asarray(colour, np.float32), float(geo))

    def paint_over(self, cover, colour, opacity=1.0, rough=None, cavity=0.0, geo=0.0, spec=None):
        """The same from a control map, optionally gathering in pores and lines, with its own shine."""
        c = np.clip(np.asarray(cover, np.float32), 0, 1)
        C = self.big(c)
        if cavity > 0:
            C = C * (1 - .45 * cavity + .45 * cavity * (self.mk[..., 1].astype(np.float32) + 1.3 * self.mk[..., 0]) / 128)
        self.paint_full(np.clip(C, 0, 1) * opacity, colour, geo)
        if rough is not None:
            self.rough = self.rough * (1 - c) + rough * c
        if spec is not None:
            self.spec = self.spec * (1 - c) + spec * c

    def relief(self, zoom=1.0, seed=1):
        self.h, self.mk, self.mask = micro.synthesise(self.A, self.weights, self.size, zoom, seed)
        self.h *= up(self.amp, self.size)
        if self.crepe is not None:
            h, mk, _ = micro.synthesise(self.A, {"crepe": np.ones_like(self.lm)}, self.size, 1.0, seed + 17)
            k = up(self.crepe, self.size)
            self.h += h * k
            np.maximum(self.mk[..., 1], (mk[..., 1] * np.clip(k, 0, 1)).astype(np.uint8), out=self.mk[..., 1])
        self.h += up(self.wave, self.size)

    def pigments(self, seed):
        S = self.size
        P = self.A["P"]
        self.M, self.B = np.full((S, S), .02, np.float32), np.full((S, S), .01, np.float32)
        _pigments(self.lm, self.lb, self.mot, *(np.ascontiguousarray(P[..., i]) for i in range(3)), self.mk, self.mask, self.poreness, seed, self.M, self.B)

    def colour(self):
        self.rgb = pigment.shade(self.M, self.B, self.mask)
        if self.tint is not None:
            for c in range(3):  # one colour at a time: at 8192 pixels all three together would need another 0.8 GB
                self.rgb[..., c] *= up(self.tint[..., c], self.size)

    def fill(self, img):
        """Bleed colours past the island edges so mip-maps stay clean."""
        o, i = _bleed(self.part, self.size)
        flat = img.reshape(self.size * self.size, -1)
        flat[o] = flat[i]
        return img

    def _grooves(self):
        """Light that enters a wrinkle bounces between its walls and comes out darker and redder. Once per canvas, a band of rows at a time."""
        if self.lines is None or getattr(self, "_grooved", False):
            return
        self._grooved = True
        for y in range(0, self.size, 256):
            G = self.lines[y:y + 256]
            r, c = np.nonzero(G > 3)
            if len(r):
                k = 1 - np.exp(-G[r, c] / 260)
                self.rgb[y + r, c] *= 1 - k[:, None] * np.array([.12, .20, .23], np.float32)

    def base_color(self, pore=.08, furrow=.05):
        self._grooves()
        out = np.zeros((self.size, self.size, 3), np.uint8)
        _finish(self.rgb, self.mk, self.mask, np.zeros((1, 1), np.float32) if self.lines is None else self.lines, pore, furrow, out)
        return self.fill(out)

    def normal(self):
        out = np.zeros((self.size, self.size, 3), np.uint8)
        _normals(self.h, self.A["J"], self.mask, out)
        out[~self.mask] = (128, 128, 255)
        return self.fill(out)

    def displacement(self):
        """uint16 map and the metres that its full range stands for (middle grey = no change)."""
        m = float(max(np.abs(self.h[self.mask]).max(), 1.0)) * 2.002
        d = np.clip(self.h / m + .5, 0, 1)
        d[~self.mask] = .5
        return self.fill((d * 65535 + .5).astype(np.uint16)), m * 1e-6
