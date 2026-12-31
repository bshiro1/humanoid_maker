"""Shapes drawn on the face as one sees it, not on the unfolded skin: the pulled-out tips of an eye liner.

A lid folds over itself, so a tip painted along the skin breaks where the fold hides a part of it. A make-up artist looks at the open eye and draws
the shape across the fold. The same here: a flat drawing is laid on this person's own face from in front of one spot.
"""
from __future__ import annotations

import cv2
import numpy as np

PX = 28.0  # pixels per millimetre of the drawing
OUTER, INNER = -.16, np.pi + .28  # the corners of the eye in eye coordinates


def places_of(ch, cv):
    """This person's surface point in millimetres for every pixel of the control maps."""
    from .follicles import _raster

    R, F = _raster(cv.C)
    return R.interpolate((ch.shape.V * 1000).astype(np.float32), F)


def curve(a, c, b, n=40):
    t = np.linspace(0, 1, n)[:, None]
    return (1 - t) ** 2 * np.asarray(a) + 2 * t * (1 - t) * np.asarray(c) + t ** 2 * np.asarray(b)


class Stencil:
    """o: the spot in eye coordinates (s millimetres from the lashes, angle round the eye). x points away from the nose, y up, in millimetres."""

    def __init__(self, cv, P, q, side, s, angle, reach=24.0):
        self.cv, self.P, self.q, self.side, self.reach = cv, P, q, side, reach
        self.o = self._at(q.eye(side, s, angle)[0])[0]
        uv = q.eye(side, np.array([.5, 3.0, 6.0]), np.full(3, angle))[0]
        yx = np.clip((uv[:, ::-1] * cv.C).astype(int), 0, cv.C - 1)
        n = cv.A["N"][yx[:, 0], yx[:, 1]].mean(0)
        n = n / np.linalg.norm(n) + [0, 0, 1.0]  # half from the front, half straight at the skin, always from eye level
        self.x = np.array([n[2], 0, -n[0]]) * side / np.hypot(n[0], n[2])
        self.y = np.array([0, 1.0, 0])
        self.img = np.zeros((int(2 * reach * PX),) * 2, np.uint8)

    def _at(self, uv):
        m = (np.atleast_2d(uv) * self.cv.C - .5).astype(np.float32)
        return cv2.remap(self.P, m[:, :1], m[:, 1:], cv2.INTER_LINEAR)[:, 0].astype(float)

    def flat(self, p):
        d = p - self.o
        return np.stack([d @ self.x, d @ self.y], -1)

    def eye(self, s, angle):
        """A point given in eye coordinates, on the drawing."""
        s, angle = np.broadcast_arrays(np.asarray(s, float), np.asarray(angle, float))
        return self.flat(self._at(self.q.eye(self.side, np.atleast_1d(s), np.atleast_1d(angle))[0]))

    def fill(self, points):
        p = (np.asarray(points, float) * [1, -1] + self.reach) * PX
        cv2.fillPoly(self.img, [np.round(p * 16).astype(np.int32)], 255, cv2.LINE_AA, 4)

    def spike(self, base, angle, length, width, bend=6.0):
        """A thin pointed stroke. base: where it starts, width: at the start."""
        a, b = np.radians(angle), np.radians(angle + bend)
        d, e = np.array([np.cos(a), np.sin(a)]), np.array([np.cos(b), np.sin(b)])
        base = np.asarray(base, float)
        n, tip = np.array([-d[1], d[0]]), base + e * length
        mid = base + d * length * .5
        self.fill(np.concatenate([curve(base + n * width / 2, mid + n * width * .22, tip), curve(tip, mid - n * width * .22, base - n * width / 2)]))
        k = np.linspace(0, 2 * np.pi, 24)
        self.fill(base + np.stack([np.cos(k), np.sin(k)], 1) * width / 2)

    def lay(self, C, soft):
        """Add the drawing to the full-size coverage C."""
        cv, k = self.cv, self.cv.size / self.cv.C
        near = (np.linalg.norm(self.P - self.o, axis=2) < self.reach * .97) & (cv.A["eye_s"] > -.8) & (cv.A["eye_s"] < 34) & (self.P[..., 0] * self.side > 0) & cv.A.mask
        if not near.any():
            return
        y, x = np.nonzero(near)
        y0, y1, x0, x1 = max(y.min() - 2, 0), min(y.max() + 3, cv.C), max(x.min() - 2, 0), min(x.max() + 3, cv.C)
        size = (int(round((x1 - x0) * k)), int(round((y1 - y0) * k)))
        P = cv2.resize(self.P[y0:y1, x0:x1], size, interpolation=cv2.INTER_LINEAR)
        ok = cv2.resize(near[y0:y1, x0:x1].astype(np.float32), size, interpolation=cv2.INTER_LINEAR)
        img = cv2.GaussianBlur(self.img, (0, 0), max(soft * .42, .02) * PX).astype(np.float32) / 255
        f = self.flat(P.reshape(-1, 3))
        m = ((f * [1, -1] + self.reach) * PX - .5).astype(np.float32).reshape(size[1], size[0], 2)
        got = cv2.remap(img, m[..., 0], m[..., 1], cv2.INTER_LINEAR) * ok
        a, b = int(round(y0 * k)), int(round(x0 * k))
        C[a:a + size[1], b:b + size[0]] = np.maximum(C[a:a + size[1], b:b + size[0]], got)


def wing(st, a, th, length, angle, slim=False):
    """The tip of a liner. st: stencil at the outer corner; a, th: angle round the eye and thickness of the line on the lid.
    slim: the upper edge stays with the lid longer and sweeps up late."""
    begin = float(np.clip(.50 + .055 * length, .5, 1.15)) * (.72 if slim else 1) if angle > 8 else .40
    thick = lambda x: np.interp(x, a[::-1], th[::-1])
    along = np.linspace(OUTER, begin, 24)
    root = st.eye(np.zeros(24) - .25, along)  # the lash line from the corner to where the tip leaves it
    top = st.eye(.92 * thick(begin), begin)[0]
    ahead = st.eye(.92 * thick(begin - .15), begin - .15)[0]
    r = np.radians(angle)
    corner = root[0]
    tip = corner + length * np.array([np.cos(r + .07), np.sin(r + .07)])
    d = (ahead - top) / max(np.linalg.norm(ahead - top), 1e-6)
    upper = curve(top, top + d * (.58 if slim else .42) * np.linalg.norm(tip - top), tip)
    lower = curve(tip, corner + .5 * length * np.array([np.cos(r - .08), np.sin(r - .08)]), corner)
    st.fill(np.concatenate([upper, lower, root]))
