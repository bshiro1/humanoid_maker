"""Face paint: war paint, skulls, clowns, animals, masks ... drawn on a flat unrolled front of the face, then wrapped onto it.

A design is a function that draws masks on a Sheet (0.1 mm per pixel) with face coordinates: x to the character's left, y up,
in millimetres on the template (pupils at x 31, y 1600; mouth at y 1532; nose tip y 1570; brows y 1618; hairline y 1675).
"""
from __future__ import annotations

import functools
import pathlib

import cv2
import numpy as np

from ..noise import fbm
from .draw import places

PX = 10  # pixels per millimetre
X0, X1, Y0, Y1 = -150, 150, 1440, 1710
RADIUS, AXIS = 115.0, 20.0


def unroll(x, z):
    return RADIUS * np.arctan2(x, z - AXIS)


@functools.lru_cache(maxsize=2)
def _sheet_xy(part, size):
    """Where every texture pixel of the head lies on the sheet, in pixels."""
    from .atlas import atlas

    A = atlas(part, size)
    P = A["P"] * 1000
    return (unroll(P[..., 0], P[..., 2]) - X0) * PX, (Y1 - P[..., 1]) * PX


class Sheet:
    def __init__(self, seed=0):
        self.shape = (Y1 - Y0) * PX, (X1 - X0) * PX
        self.r = np.random.default_rng(seed)

    def new(self, v=0):
        return np.full(self.shape, v, np.uint8)

    def pts(self, xy):
        """Face millimetres -> sheet pixels (fixed point with 4 fractional bits)."""
        xy = np.atleast_2d(np.asarray(xy, float))
        _, p, _ = places("head").front(xy)
        z = p[:, 2]
        s = unroll(xy[:, 0], z)
        return np.round(np.stack([(s - X0) * PX, (Y1 - xy[:, 1]) * PX], 1) * 16).astype(np.int32)

    def poly(self, m, xy, v=255, both=False, curve=False):
        for sd in (1, -1) if both else (1,):
            q = np.asarray(xy, float) * [sd, 1]
            if curve:
                q = closed(q)
            else:
                q = np.concatenate([np.linspace(q[i], q[(i + 1) % len(q)], 12, endpoint=False) for i in range(len(q))])
            cv2.fillPoly(m, [self.pts(q)], int(v), cv2.LINE_AA, 4)
        return m

    def line(self, m, xy, w, v=255, both=False, curve=True, tapered=False):
        for sd in (1, -1) if both else (1,):
            q = np.asarray(xy, float) * [sd, 1]
            q = opened(q) if curve and len(q) > 2 else np.concatenate([np.linspace(q[i], q[i + 1], 10) for i in range(len(q) - 1)])
            p = self.pts(q)
            n = len(p)
            for i in range(n - 1):
                k = 1.0 if not tapered else max(np.sin(np.pi * min(max((i + .5) / n, .02), .98)) ** .7, .12) if tapered == "both" else max(1 - i / n, .10)
                cv2.line(m, tuple(int(c) for c in p[i]), tuple(int(c) for c in p[i + 1]), int(v), max(1, int(round(w * PX * k))), cv2.LINE_AA, 4)
        return m

    def dot(self, m, x, y, r, v=255, both=False, squash=1.0):
        t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
        return self.poly(m, np.stack([x + r * np.cos(t), y + r * squash * np.sin(t)], 1), v, both)

    def noise(self, mm, seed, octaves=4):
        h, w = self.shape
        s = 5
        y, x = np.mgrid[0:h // s, 0:w // s].astype(np.float32) * s / PX
        n = fbm(np.stack([x, y, np.full_like(x, seed * 13.7)], -1), 1 / mm, octaves, seed=seed) / .33
        return cv2.resize(n.astype(np.float32), (w, h), interpolation=cv2.INTER_LINEAR)

    def xy(self):
        h, w = self.shape
        return np.meshgrid(np.arange(w) / PX + X0, Y1 - np.arange(h) / PX)


def closed(p, n=14):
    p = np.asarray(p, float)
    a, b, c, d = np.roll(p, 1, 0), p, np.roll(p, -1, 0), np.roll(p, -2, 0)
    t = np.linspace(0, 1, n, endpoint=False)[None, :, None]
    a, b, c, d = (q[:, None] for q in (a, b, c, d))
    return (.5 * (2 * b + (c - a) * t + (2 * a - 5 * b + 4 * c - d) * t ** 2 + (3 * b - a - 3 * c + d) * t ** 3)).reshape(-1, 2)


def opened(p, n=14):
    p = np.asarray(p, float)
    q = np.concatenate([[2 * p[0] - p[1]], p, [2 * p[-1] - p[-2]]])
    t = np.linspace(0, 1, n, endpoint=False)[:, None]
    out = [.5 * (2 * q[i + 1] + (q[i + 2] - q[i]) * t + (2 * q[i] - 5 * q[i + 1] + 4 * q[i + 2] - q[i + 3]) * t ** 2 + (3 * q[i + 1] - q[i] - 3 * q[i + 2] + q[i + 3]) * t ** 3) for i in range(len(p) - 1)]
    return np.concatenate(out + [p[-1:]])


EYE = [(14, 1599), (20, 1610), (31, 1614.5), (43, 1611), (51, 1601), (44, 1590), (31, 1585.5), (20, 1589)]
WIDE_EYE = [(10, 1600), (15, 1615), (29, 1623), (45, 1619), (56, 1604), (50, 1585), (34, 1577), (18, 1583)]


def flower(s, m, x, y, r, n=7, both=False, turn=0.0):
    for i in range(n):
        a = turn + 2 * np.pi * i / n
        s.dot(m, x + r * .62 * np.cos(a), y + r * .62 * np.sin(a), r * .36, both=both)
    return m


# ---- designs: each returns a list of (mask uint8, colour slot 1-3, finish)
def d_solid(s, F):
    return [(s.new(255), 1, "matte")]


def d_ghost(s, F):
    return [(np.clip(255 * (.62 + .15 * s.noise(22, 1)), 0, 255).astype(np.uint8), 1, "matte")]


def d_war_stripes(s, F):
    m = s.new()
    for i in range(3):
        s.line(m, [(19 + 2 * i, 1579 - 8.5 * i), (38, 1577 - 8.5 * i), (62, 1583 - 8.5 * i)], 4.6, both=True, tapered="both")
    return [(m, 1, "matte")]


def d_war_band(s, F):
    n = s.noise(3.2, 5)
    x, y = s.xy()
    top, low = 1622 + 2.6 * n + 1.2 * s.noise(1.1, 7), 1583 + 5.5 * s.noise(4.5, 6) + 5 * np.maximum(s.noise(2.0, 8), 0) - 2
    m = np.clip(np.minimum(top - y, y - low) / .5, 0, 1)
    drips = s.new()
    for i in range(9):
        cx = s.r.uniform(-58, 58)
        s.line(drips, [(cx, 1586), (cx + s.r.normal(0, .5), 1586 - s.r.uniform(6, 24))], s.r.uniform(1.0, 2.6), curve=False, tapered=True)
    return [(np.maximum((m * 255).astype(np.uint8), drips), 1, "matte")]


def d_eye_black(s, F):
    m = s.new()
    s.poly(m, [(20, 1584), (47, 1587), (46.5, 1577), (21, 1574.5)], both=True)
    return [(m, 1, "matte")]


def d_tribal(s, F):
    a, b = s.new(), s.new()
    s.line(a, [(0, 1672), (0, 1612)], 3.2, curve=False)
    s.line(a, [(0, 1520), (0, 1496)], 3.2, curve=False)
    for i in range(6):
        s.dot(a, 7 + 7.6 * i, 1632 + 5.0 * np.sin(i / 5 * np.pi * .8), 1.7, both=True)
    s.line(b, [(17, 1580), (36, 1571), (60, 1578)], 3.6, both=True, tapered="both")
    s.line(a, [(20, 1572), (38, 1563), (60, 1569)], 2.2, both=True, tapered="both")
    s.line(b, [(24, 1562), (40, 1554), (58, 1559)], 3.6, both=True, tapered="both")
    for i in range(5):
        s.dot(a, 27 + 6 * i, 1549 + .8 * i, 1.3, both=True)
    s.line(b, [(-13, 1506), (0, 1502), (13, 1506)], 2.4, tapered="both")
    return [(a, 1, "matte"), (b, 2, "matte")]


def _teeth(s, m, side=0):
    for u in np.linspace(-1, 1, 11):
        x = 30 * u
        if side and x * side < -1:
            continue
        k = 9.5 - 3.5 * abs(u)
        s.line(m, [(x, 1532 + k), (x * 1.01, 1532 - k)], .95, curve=False, tapered="both")
    lo, hi = (-34, 34) if not side else ((0, 34) if side > 0 else (-34, 0))
    s.line(m, [(lo, 1533 + (1.5 if lo else 0)), (.5 * (lo + hi), 1531.5), (hi, 1533 + (1.5 if hi else 0))], 1.5, tapered="both")


def d_skull(s, F, half=0):
    white, black = s.new(255), s.new()
    s.poly(black, WIDE_EYE, both=True, curve=True)
    s.poly(black, [(0, 1583), (5.5, 1572), (10.5, 1560), (4, 1557), (0, 1562)], both=True, curve=True)
    s.poly(black, [(63, 1577), (51, 1567), (41, 1551), (37, 1538), (45, 1532), (56, 1540), (70, 1560)], both=True, curve=True)
    s.poly(black, [(62, 1650), (56, 1632), (60, 1618), (76, 1612), (84, 1640)], both=True, curve=True)
    _teeth(s, black)
    for a in ([(12, 1668), (15, 1656), (12, 1649), (16, 1640)], [(-30, 1662), (-26, 1652), (-29, 1645)], [(4, 1504), (6, 1498), (3, 1493)]):
        s.line(black, a, .8, tapered=True, curve=False)
    soft = cv2.GaussianBlur(black, (0, 0), 9)
    black = np.maximum(black, (soft * .55).astype(np.uint8))
    if half:
        x, _ = s.xy()
        k = np.clip(x * half + .5 + .8 * s.noise(3, 4), 0, 1)
        white, black = (white * k).astype(np.uint8), (black * k).astype(np.uint8)
    return [(white, 1, "matte"), (black, 2, "matte")]


def d_half_skull(s, F):
    return d_skull(s, F, 1)


def d_sugar_skull(s, F):
    white, black, col = s.new(255), s.new(), s.new()
    s.poly(black, WIDE_EYE, both=True, curve=True)
    t = np.linspace(0, 2 * np.pi, 15, endpoint=False)
    for a in t:
        s.dot(col, 33 + 24.5 * np.cos(a), 1600.5 + 24.5 * np.sin(a), 5.0, both=True)
    s.poly(col, WIDE_EYE, 0, both=True, curve=True)
    for a in t:
        s.dot(black, 33 + 25.5 * np.cos(a), 1600.5 + 25.5 * np.sin(a), 1.15, both=True)
    s.poly(black, [(0, 1580), (6, 1570), (9.5, 1559), (3.5, 1558), (0, 1563)], both=True, curve=True)
    _teeth(s, black)
    flower(s, col, 0, 1650, 12, 8)
    s.dot(black, 0, 1650, 2.6)
    s.line(black, [(12, 1645), (24, 1652), (33, 1646), (30, 1640), (25, 1643)], 1.0, both=True, tapered=True)
    s.line(black, [(9, 1663), (20, 1667), (30, 1661)], 1.0, both=True, tapered=True)
    flower(s, col, 0, 1503, 7, 6)
    s.dot(black, 0, 1503, 1.6)
    s.line(black, [(49, 1553), (58, 1560), (66, 1553), (61, 1546), (56, 1551)], 1.1, both=True, tapered=True)
    for i in range(5):
        s.dot(col, 44 + 5 * i, 1541 - 2.2 * i, 1.3, both=True)
    return [(white, 1, "matte"), (col, 3, "matte"), (black, 2, "matte")]


def d_clown(s, F):
    white, red, blue = s.new(255), s.new(), s.new()
    s.poly(blue, [(23, 1612), (31, 1642), (39, 1612)], both=True)
    s.poly(blue, [(25, 1589), (31, 1566), (37, 1589)], both=True)
    t = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    s.poly(red, np.stack([42 * np.cos(t) * (1 + .06 * np.cos(2 * t)), 1531 + 14.5 * np.sin(t) + 5.5 * np.cos(t) ** 2], 1))
    s.dot(red, 48, 1564, 8.5, both=True)
    s.poly(red, [(0, 1583), (9, 1580), (14.5, 1571), (15, 1561), (8, 1556), (0, 1555)], both=True, curve=True)
    return [(white, 1, "matte"), (blue, 3, "matte"), (red, 2, "satin")]


def d_jester(s, F):
    x, y = s.xy()
    a = np.where((x > 0) ^ (y < 1540), 255, 0).astype(np.uint8)
    b, c = s.new(255), s.new()
    s.poly(c, [(31, 1645), (39, 1600), (31, 1556), (23, 1600)], both=True)
    return [(b, 1, "matte"), (a, 2, "matte"), (c, 3, "matte")]


def d_mime(s, F):
    white, black = s.new(255), s.new()
    s.poly(black, [(29.8, 1588), (31, 1566), (32.2, 1588)], both=True)
    s.poly(black, [(29.8, 1612), (31, 1631), (32.2, 1612)], both=True)
    return [(white, 1, "matte"), (black, 2, "matte")]


def d_camouflage(s, F):
    n1, n2 = s.noise(24, 2) + .35 * s.noise(7, 3), s.noise(21, 4) + .35 * s.noise(6, 5)
    return [(s.new(255), 1, "matte"), ((n1 > .32).astype(np.uint8) * 255, 2, "matte"), ((n2 > .48).astype(np.uint8) * 255, 3, "matte")]


def d_tiger(s, F):
    base, white, black = s.new(255), s.new(), s.new()
    s.poly(white, [(0, 1558), (18, 1556), (34, 1546), (36, 1528), (24, 1510), (0, 1498)], both=True, curve=True)
    s.poly(white, [(16, 1612), (30, 1626), (48, 1622), (44, 1613), (30, 1615)], both=True, curve=True)
    s.poly(white, [(20, 1586), (34, 1582), (50, 1588), (44, 1576), (28, 1573)], both=True, curve=True)
    white = cv2.GaussianBlur(white, (0, 0), 12)
    s.line(black, [(0, 1672), (0, 1650), (0, 1640)], 4.5, tapered=True)
    for i, (y, l) in enumerate(((1664, 22), (1652, 27), (1641, 24), (1631, 14))):
        s.line(black, [(6 + i, y), (15 + i, y + 3.5), (6 + l, y + 1)], 4.0, both=True, tapered=True)
    for y0, a, b in ((1590, (60, 1592), (83, 1601)), (1578, (54, 1576), (84, 1584)), (1564, (50, 1561), (82, 1566)), (1549, (47, 1546), (78, 1546)), (1534, (46, 1531), (72, 1524)), (1518, (36, 1515), (58, 1505))):
        s.line(black, [b, (.5 * (a[0] + b[0]), .5 * (a[1] + b[1]) + 2.5), a], 5.2, both=True, tapered=True)
    s.poly(black, [(0, 1574), (8, 1570), (10, 1563), (5, 1558.5), (0, 1557)], both=True, curve=True)
    s.line(black, [(0, 1557), (0, 1541)], 1.4, curve=False)
    for x, y in ((20, 1551), (26, 1548), (22, 1546), (29, 1543), (24.5, 1542)):
        s.dot(black, x, y, .9, both=True)
    return [(base, 1, "matte"), (white, 3, "matte"), (black, 2, "matte")]


def d_leopard(s, F):
    ring, core = s.new(), s.new()
    p = []
    for _ in range(4000):
        c = np.array([s.r.uniform(-88, 88), s.r.uniform(1492, 1680)])
        if all(np.hypot(*(c - q)) > 9.5 for q in p) and not (abs(c[0]) < 34 and 1518 < c[1] < 1545) and not (12 < abs(c[0]) < 50 and 1588 < c[1] < 1614):
            p.append(c)
    for c in p:
        r = s.r.uniform(2.2, 3.6)
        s.dot(core, c[0], c[1], r * .75)
        for a in np.arange(3) * 2.1 + s.r.uniform(0, 6):
            t = np.linspace(a, a + 1.35, 6)
            s.line(ring, np.stack([c[0] + r * np.cos(t), c[1] + r * np.sin(t)], 1), 1.5, tapered="both")
    return [(s.new(255), 1, "matte"), (core, 3, "matte"), (ring, 2, "matte")]


def d_cat(s, F):
    m, p = s.new(), s.new()
    s.poly(p, [(0, 1573), (7, 1570), (7.5, 1564), (0, 1558)], both=True, curve=True)
    s.line(m, [(0, 1558), (0, 1541)], 1.1, curve=False)
    for y, d in ((1558, 5), (1552, 0), (1546, -5)):
        s.line(m, [(24, y - 1), (42, y + d * .6 + 1.5), (66, y + d)], 1.15, both=True, tapered=True)
    for x, y in ((14, 1551), (18.5, 1548), (14.5, 1546)):
        s.dot(m, x, y, .75, both=True)
    return [(p, 2, "satin"), (m, 1, "matte")]


def d_butterfly(s, F):
    a, b, l = s.new(), s.new(), s.new()
    up = [(7, 1607), (12, 1628), (30, 1652), (62, 1660), (74, 1640), (68, 1615), (56, 1600), (48, 1597), (30, 1587), (13, 1592)]
    lo = [(9, 1592), (22, 1583), (44, 1587), (60, 1590), (64, 1570), (50, 1552), (34, 1556), (18, 1574)]
    s.poly(a, up, both=True, curve=True)
    s.poly(b, lo, both=True, curve=True)
    for w in (up, lo):
        q = closed(np.array(w, float))
        s.line(l, np.concatenate([q, q[:1]]), 1.5, both=True, curve=False)
    for e in ((34, 1640), (56, 1648), (66, 1632), (62, 1616)):
        s.line(l, [(16, 1606), (.55 * e[0] + 8, .5 * (e[1] + 1610) + 4), e], 1.3, both=True, tapered=True)
    for e in ((54, 1580), (52, 1562), (36, 1564)):
        s.line(l, [(18, 1588), (.5 * (e[0] + 18), .5 * (e[1] + 1588)), e], 1.1, both=True, tapered=True)
    s.line(l, [(0, 1622), (0, 1586)], 3.2, curve=False, tapered="both")
    s.line(l, [(1, 1620), (5, 1636), (12, 1642)], .9, both=True, tapered=True)
    return [(a, 1, "shimmer"), (b, 3, "shimmer"), (l, 2, "matte")]


def d_mask(s, F):
    a, l = s.new(), s.new()
    shape = [(0, 1614), (12, 1621), (32, 1629), (54, 1629), (74, 1618), (66, 1598), (50, 1580), (30, 1574), (14, 1583), (5, 1594), (0, 1597)]
    s.poly(a, shape, both=True, curve=False)
    a = cv2.GaussianBlur(a, (0, 0), 6)
    return [(np.where(a > 127, 255, 0).astype(np.uint8), 1, "satin")]


def d_runes(s, F):
    m, band = s.new(), s.new()
    s.poly(band, [(-70, 1618), (70, 1618), (72, 1586), (-72, 1586)])
    glyphs = [[(0, 0, 0, 8), (0, 8, 3, 5), (0, 5, 3, 2)], [(0, 0, 0, 8), (0, 8, 3, 6), (3, 6, 0, 4), (0, 4, 3, 0)], [(0, 0, 0, 8), (3, 0, 3, 8), (0, 5, 3, 3)], [(1.5, 0, 1.5, 8), (1.5, 8, 0, 6), (1.5, 8, 3, 6)], [(0, 0, 3, 8), (3, 0, 0, 8)], [(0, 0, 0, 8), (0, 8, 3, 4), (3, 4, 0, 1)], [(1.5, 0, 1.5, 8), (0, 5.5, 3, 2.5)]]
    for i in range(9):
        g = glyphs[s.r.integers(len(glyphs))]
        ox = -42 + 9.5 * i
        for a in g:
            s.line(m, [(ox + a[0] * 1.3, 1637 + a[1] * 1.3), (ox + a[2] * 1.3, 1637 + a[3] * 1.3)], 1.1, curve=False)
    for i in range(4):
        g = glyphs[s.r.integers(len(glyphs))]
        for a in g:
            s.line(m, [(48 + a[0] * 1.2, 1571 - 13 * i + a[1] * 1.1), (48 + a[2] * 1.2, 1571 - 13 * i + a[3] * 1.1)], 1.0, curve=False)
    s.line(m, [(0, 1520), (0, 1494)], 2.0, curve=False)
    return [(band, 1, "matte"), (m, 2, "matte")]


def d_flag(s, F):
    x, _ = s.xy()
    n = .8 * s.noise(5, 3)
    return [((x > 21 + n).astype(np.uint8) * 255, 1, "matte"), ((np.abs(x + n) <= 21).astype(np.uint8) * 255, 2, "matte"), ((x < -21 + n).astype(np.uint8) * 255, 3, "matte")]


def d_heart(s, F):
    t = np.linspace(0, 2 * np.pi, 60, endpoint=False)
    m = s.new()
    s.poly(m, np.stack([46 + .72 * 16 * np.sin(t) ** 3, 1568 + .72 * (13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t))], 1))
    return [(m, 1, "satin")]


def d_star(s, F):
    a = np.arange(10) * np.pi / 5 + np.pi / 2
    r = np.where(np.arange(10) % 2 == 0, 39, 16.5)
    big, small = s.new(), s.new()
    s.poly(big, np.stack([33 + r * np.cos(a), 1601 + r * np.sin(a)], 1))
    s.poly(small, np.stack([33 + .80 * r * np.cos(a), 1601 + .80 * r * np.sin(a)], 1))
    return [(big, 2, "matte"), (small, 1, "metallic")]


def d_lightning(s, F):
    a, b = s.new(), s.new()
    p = np.array([(14, 1668), (40, 1660), (30, 1625), (47, 1627), (22, 1556), (30, 1598), (11, 1595)], float)
    c = p.mean(0)
    s.poly(b, c + (p - c) * 1.12)
    s.poly(a, p)
    return [(b, 2, "matte"), (a, 1, "satin")]


def d_geisha(s, F):
    x, y = s.xy()
    m = np.clip((1668 - y + 1.5 * s.noise(6, 2)) / 3, 0, 1) * np.clip((92 - np.abs(x)) / 4, 0, 1)
    red = s.new()
    s.poly(red, [(40, 1607), (52, 1611), (60, 1618), (58, 1606), (50, 1599), (43, 1599)], both=True, curve=True)
    return [((m * 255).astype(np.uint8), 1, "matte"), (cv2.GaussianBlur(red, (0, 0), 14), 2, "matte")]


def d_zombie(s, F):
    a = np.clip(.62 + .30 * s.noise(17, 2) + .12 * s.noise(3, 3), 0, 1)
    b = np.clip((s.noise(13, 4) + .5 * s.noise(4, 5) - .55) / .6, 0, 1)
    hollow = s.new()
    s.poly(hollow, WIDE_EYE, both=True, curve=True)
    s.poly(hollow, [(62, 1574), (50, 1565), (40, 1549), (37, 1536), (46, 1532), (57, 1541), (68, 1558)], both=True, curve=True)
    hollow = cv2.GaussianBlur(hollow, (0, 0), 45)
    veins = s.new()
    for _ in range(26):
        p = np.array([s.r.uniform(-75, 75), s.r.uniform(1500, 1670)])
        a0 = s.r.uniform(0, 6.28)
        q = [p]
        for _ in range(6):
            a0 += s.r.normal(0, .55)
            q.append(q[-1] + s.r.uniform(3, 6) * np.array([np.cos(a0), np.sin(a0)]))
        s.line(veins, q, s.r.uniform(.5, 1.1), tapered=True)
    veins = cv2.GaussianBlur(veins, (0, 0), 3)
    return [((a * 255).astype(np.uint8), 1, "natural"), (np.maximum((b * 150).astype(np.uint8), (hollow * .8).astype(np.uint8)), 2, "stain"), ((veins * .6).astype(np.uint8), 2, "stain")]


def d_scales(s, F):
    x, y = s.xy()
    w, h = 4.6, 4.0
    row = np.floor(y / h)
    u = (x / w + .5 * (row % 2)) % 1 - .5
    v = (y / h) % 1
    d = np.sqrt((u * 1.0) ** 2 + ((1 - v) * .62) ** 2)
    edge = np.clip(np.abs(d - .50) / .07, 0, 1)
    X = np.abs(x)
    fade = np.clip((X - 44 - .35 * np.abs(y - 1600) * (y < 1600) + 5 * s.noise(8, 2)) / 26, 0, 1) + np.clip((y - 1648 + 5 * s.noise(8, 3)) / 16, 0, 1) * (X > 12)
    fade = np.clip(fade, 0, 1) ** 1.3
    keep = np.clip(fade * 1.7 - .5 * (np.sin(row * 12.9898 + np.floor(x / w + .5 * (row % 2)) * 78.233) * 43758.5453 % 1), 0, 1)
    return [((255 * edge * keep).astype(np.uint8), 1, "metallic")]


def d_circuit(s, F):
    m, g = s.new(), s.new()
    for sd in (1, -1):
        for _ in range(9):
            p = np.array([sd * s.r.uniform(60, 82), s.r.uniform(1512, 1660)])
            q = [p]
            d = np.array([-sd, 0.0])
            for _ in range(int(s.r.integers(2, 5))):
                q.append(q[-1] + d * s.r.uniform(5, 13))
                a = s.r.choice([-np.pi / 4, 0, np.pi / 4])
                d = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)])
                if abs(q[-1][0]) < 24:
                    break
            s.line(m, q, .8, curve=False)
            s.dot(m, q[-1][0], q[-1][1], 1.7)
            s.dot(g, q[-1][0], q[-1][1], .9)
    s.line(m, [(0, 1672), (0, 1640), (6, 1634), (6, 1626)], .8, curve=False)
    s.dot(m, 6, 1625, 1.7)
    m[g > 100] = 0
    return [(m, 1, "metallic")]


def d_seams(s, F):
    m = s.new()
    for p in ([(9, 1586), (22, 1578), (44, 1574), (70, 1584)], [(35, 1573), (35, 1545), (24, 1522), (24, 1490)], [(20, 1626), (20, 1672)], [(56, 1612), (74, 1622)]):
        s.line(m, p, .55, both=True, curve=False)
    for x, y in ((35, 1571), (24, 1520), (20, 1628), (57, 1612)):
        s.dot(m, x + 2.6, y, .8, both=True)
    return [(m, 1, "satin")]


def d_spiderweb(s, F):
    m = s.new()
    c = np.array([44.0, 1601])
    ang = np.radians(np.array([-75, -48, -20, 8, 36, 64, 95]))
    for a in ang:
        s.line(m, [c + 6 * np.array([np.cos(a), np.sin(a)]), c + 46 * np.array([np.cos(a), np.sin(a)])], .8, curve=False, tapered=True)
    for r in (13, 20, 28, 37):
        for a, b in zip(ang[:-1], ang[1:]):
            t = np.linspace(a, b, 7)
            sag = 1 - .16 * np.sin(np.linspace(0, np.pi, 7))
            s.line(m, np.stack([c[0] + r * sag * np.cos(t), c[1] + r * sag * np.sin(t)], 1), .65)
    return [(m, 1, "matte")]


def d_checkers(s, F):
    x, y = s.xy()
    return [(s.new(255), 1, "matte"), (((np.floor(x / 12) + np.floor(y / 12)) % 2 == 0).astype(np.uint8) * 255, 2, "matte")]


def d_splash(s, F):
    out = []
    for c in (1, 2, 3):
        m = s.new()
        for _ in range(5):
            p = np.array([s.r.uniform(-65, 65), s.r.uniform(1500, 1665)])
            R = s.r.uniform(5, 13)
            t = np.linspace(0, 2 * np.pi, 16, endpoint=False)
            s.poly(m, np.stack([p[0] + R * np.cos(t) * s.r.uniform(.6, 1.25, 16), p[1] + R * np.sin(t) * s.r.uniform(.6, 1.25, 16)], 1), curve=True)
            for _ in range(16):
                a, d = s.r.uniform(0, 6.28), R * s.r.uniform(1.1, 2.6)
                s.dot(m, p[0] + d * np.cos(a), p[1] + d * np.sin(a), s.r.uniform(.3, 1.6))
        out.append((m, c, "satin"))
    return out


def d_cracked_doll(s, F):
    black, red = s.new(), s.new()

    def crack(p, a, l, w):
        q = [np.array(p, float)]
        for _ in range(int(l / 3.2)):
            a += s.r.normal(0, .55)
            q.append(q[-1] + 3.2 * np.array([np.cos(a), np.sin(a)]))
            if s.r.random() < .28 and w > .5:
                crack(q[-1], a + s.r.choice([-1, 1]) * s.r.uniform(.6, 1.2), l * .45, w * .6)
        s.line(black, q, w, curve=False, tapered=True)

    for p, a, l in (((58, 1650), 3.7, 58), ((66, 1575), 3.0, 42), ((-60, 1530), .5, 38), ((-20, 1668), 4.9, 36), ((30, 1500), 1.4, 30)):
        crack(p, a, l, 1.1)
    s.dot(red, 46, 1565, 9, both=True)
    return [(s.new(255), 1, "satin"), (cv2.GaussianBlur(red, (0, 0), 28), 3, "matte"), (black, 2, "matte")]


def d_dots_line(s, F):
    m = s.new()
    for i in range(8):
        s.dot(m, 14 + 6.3 * i, 1627 + 6 * np.sin(i / 7 * np.pi * .85) - .7 * i, 1.3 - .05 * i, both=True)
    for i in range(4):
        s.dot(m, 0, 1634 + 6 * i, 1.6 - .25 * i)
        s.dot(m, 0, 1514 - 5 * i, 1.4 - .22 * i)
    return [(m, 1, "matte")]


DESIGNS = {k[2:]: f for k, f in list(globals().items()) if k.startswith("d_")}
BASE_FIRST = {"solid", "ghost", "skull", "half_skull", "sugar_skull", "clown", "jester", "mime", "camouflage", "tiger", "leopard", "flag", "geisha", "zombie", "checkers", "cracked_doll"}  # drawn below the other make-up


def apply(ch, cv, F, m):
    from .makeup import lay, lin

    s = Sheet(cv.seed % 100003)
    X, Y = _sheet_xy("head", cv.C)
    big = lambda a: cv2.resize(a, (cv.size, cv.size), interpolation=cv2.INTER_LINEAR) if cv.size != cv.C else a
    mx, my = big(X), big(Y)
    k, wear = m["paint_amount"], m["paint_wear"]
    keep = cv.big(F.front * step_(.25, -.9, -F.S) * step_(1440, 1490, F.y + .15 * np.abs(F.x)))
    gone = 1.0
    if wear > 0:
        n = F.noise(7, 301, 4) + .6 * F.noise(1.6, 302, 3)
        gone = cv.big(np.clip(1 - step_(1.25 - 1.9 * wear, 1.9 - 1.9 * wear, n), 0, 1).astype(np.float32))
    colours = {i: lin(m["paint_color" + ("" if i == 1 else str(i))]) for i in (1, 2, 3)}
    path = str(ch.values.get("face_paint.image") or "")
    if path and pathlib.Path(path).is_file():
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            layer_image(cv, img, mx, my, keep * gone * k)
    if m["face_paint"] == "none":
        return
    for mask, slot, finish in DESIGNS[m["face_paint"]](s, F):
        if min(mask.shape) and mask.min() == 255:
            C = keep * gone
        else:
            soft = max(1.0, .5 * PX * 230 / cv.size)  # do not alias on small textures
            C = cv2.remap(cv2.GaussianBlur(mask, (0, 0), soft), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT).astype(np.float32) / 255 * keep * gone
        lay(cv, None, colours[slot], finish, k, full=C)


def layer_image(cv, img, mx, my, keep):
    """A picture (RGB or RGBA) stretched over the sheet: 300 x 270 mm, face in the middle."""
    from .. import registry

    img = img.astype(np.float32) / (65535 if img.dtype == np.uint16 else 255)
    if img.ndim == 2:
        img = np.repeat(img[..., None], 3, -1)
    a = img[..., 3] if img.shape[2] == 4 else np.ones(img.shape[:2], np.float32)
    rgb = img[..., 2::-1]
    rgb = np.where(rgb <= .04045, rgb / 12.92, ((rgb + .055) / 1.055) ** 2.4).astype(np.float32)
    sx, sy = img.shape[1] / ((X1 - X0) * PX), img.shape[0] / ((Y1 - Y0) * PX)
    A = cv2.remap(a, mx * sx, my * sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * keep
    for c in range(3):
        cv.rgb[..., c] = cv.rgb[..., c] * (1 - A) + A * cv2.remap(rgb[..., c], mx * sx, my * sy, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def step_(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)
