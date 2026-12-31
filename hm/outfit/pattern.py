"""Colour patterns, drawn in metres of cloth so they keep their size on every garment.

A pattern is a function f(s, t, c, w) -> (..., 3) linear colour. s runs across the garment and t up it (metres, both 0 at the middle of the chest), c is a
list of linear colours, w is the size of one pixel in metres (for clean edges). Patterns that need to know where they are on the body also get P (metres
on the body), N (outward normal) and item. `DESIGNS` names them all; drawn motifs (roses, paisley ...) are repeating pictures from data/prints/patterns.npz
(made by tools/build_prints.py) whose colours are chosen here.

`paint` may be called from several threads at once."""
from __future__ import annotations

import functools
import pathlib

import cv2
import numpy as np

from . import paint_kernels as K

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "prints"


# ---------------------------------------------------------------- tools
def step(x, w):
    """0 to 1 at x = 0 with an edge about one pixel wide."""
    return np.clip(x / np.maximum(w, 1e-7) + .5, 0, 1)


def wave(x, period):
    """Distance from the middle of the nearest stripe, in the unit of x."""
    return np.abs((x / period + .5) % 1.0 - .5) * period


def band(x, period, width, w, shift=0.0):
    """1 inside stripes of `width` that repeat every `period`."""
    return step(width / 2 - wave(x - shift, period), w)


def mix(a, b, m):
    return a + (b - a) * np.asarray(m, np.float32)[..., None]


def solid(s, t, c, w):
    return np.broadcast_to(np.asarray(c[0], np.float32), s.shape + (3,)).copy()


def noise(s, t, freq, octaves=3, seed=0):
    """-1..1, freq in waves per metre."""
    o = np.empty(s.size, np.float32)
    K.noise2(np.ascontiguousarray(s, np.float32).ravel(), np.ascontiguousarray(t, np.float32).ravel(), float(freq), octaves, seed, o)
    return o.reshape(s.shape)


def cells(s, t, size, jitter=1.0, seed=0):
    """Distance to the nearest and second nearest point in units of `size`, and a random number for the cell."""
    a, b, i = (np.empty(s.size, np.float32) for _ in range(3))
    K.cells2(np.ascontiguousarray(s, np.float32).ravel(), np.ascontiguousarray(t, np.float32).ravel(), 1 / size, float(jitter), seed, a, b, i)
    return a.reshape(s.shape), b.reshape(s.shape), i.reshape(s.shape)


def lot(i, j=0.0, k=0.0):
    """A random number 0..1 for whole numbers."""
    x = np.sin(i * 127.1 + j * 311.7 + k * 74.7) * 43758.5453
    return x - np.floor(x)


def smooth(x):
    x = np.clip(x, 0, 1)
    return x * x * (3 - 2 * x)


def pick(c, i):
    return np.asarray(c, np.float32)[i]


# ---------------------------------------------------------------- stripes, checks, dots
def lines(period, width, axis="t", extra=()):
    def f(s, t, c, w):
        x = t if axis == "t" else s
        o = mix(solid(s, t, c, w), c[1], band(x, period, width, w))
        for per, wid, sh, i in extra:
            o = mix(o, c[i], band(x, per, wid, w, sh))
        return o

    return f


def plaid(threads, soft=0.0):
    """threads: [(period, width, shift, colour index)]. Both directions carry them, half see-through as in woven cloth."""

    def f(s, t, c, w):
        a, b = solid(s, t, c, w), solid(s, t, c, w)
        for per, wid, sh, i in threads:
            a, b = mix(a, c[i], band(s, per, wid, w + soft, sh)), mix(b, c[i], band(t, per, wid, w + soft, sh))
        twill = .5 + .5 * np.clip(np.sin((s + t) * 2 * np.pi / .0016) * 2, -1, 1) * np.clip(.0008 / w - .4, 0, 1)
        return mix(a, b, twill)

    return f


def woven(warp, weft, thread):
    """Real 2/2 twill from coloured threads: houndstooth, glen check and their family come out by themselves."""
    A, B = np.asarray(warp), np.asarray(weft)

    def f(s, t, c, w):
        i, j = np.floor(s / thread).astype(int), np.floor(t / thread).astype(int)
        top = (i + j) % 4 < 2
        return pick(c, np.where(top, A[i % len(A)], B[j % len(B)]))

    return f


def dots(period, r, colour=1):
    def f(s, t, c, w):
        row = np.floor(t / period * 2)
        x = (s / period + .5 * (row % 2)) % 1.0 - .5
        y = (t / period * 2) % 1.0 - .5
        return mix(solid(s, t, c, w), c[colour], step(r - np.hypot(x * period, y * period / 2), w))

    return f


def argyle(size):
    def f(s, t, c, w):
        u, v = s / size, t / (size * 1.6)
        d = np.abs((u + .5) % 1 - .5) + np.abs((v + .5) % 1 - .5)
        k = (np.floor(u + .5) + np.floor(v + .5)) % 2
        o = mix(solid(s, t, c, w), c[1], step((.5 - d) * size, w) * k)
        o = mix(o, c[2], step((.5 - d) * size, w) * (1 - k))
        for g in (u + v + .5, u - v + .5):
            o = mix(o, c[3], band(g * size, size, .0016, w, size / 2) * .9)
        return o

    return f


def chevron(period, width, many=1):
    def f(s, t, c, w):
        x = t + wave(s, period * 1.4)
        o = solid(s, t, c, w)
        for k in range(many):
            o = mix(o, c[k + 1], band(x, period * many, width, w, k * period))
        return o

    return f


def check(size):
    def f(s, t, c, w):
        a, b = step(wave(s, 2 * size) - size / 2, w), step(wave(t, 2 * size) - size / 2, w)
        return mix(solid(s, t, c, w), c[1], a * (1 - b) + b * (1 - a))

    return f


# ---------------------------------------------------------------- camouflage and animals
def camo(scale, blocky=0.0, cuts=(.06, .10, .22), flat=1.5, warp=.35):
    def f(s, t, c, w):
        if blocky:
            s, t = np.floor(s / blocky) * blocky, np.floor(t / blocky) * blocky
        o = solid(s, t, c, w)
        for i, cut in enumerate(cuts):
            q = i * 7.3
            a, b = s + q, t * flat + q * 1.7
            if not blocky:
                a, b = a + scale * warp * noise(a, b, 2.2 / scale, 2, 40 + i), b + scale * warp * noise(a + 9, b, 2.2 / scale, 2, 50 + i)
            n = noise(a, b, 1 / scale, 2 if not blocky else 3, 60 + i) + (.12 * noise(a, b, 9 / scale, 2, 70 + i) if not blocky else 0)
            o = mix(o, c[i + 1], step((n - cut) * scale, w * 1.5))
        return o

    return f


def leopard(size):
    def f(s, t, c, w):
        s, t = s + size * .25 * noise(s, t, 1.1 / size, 2, 5), t + size * .25 * noise(s + 3, t, 1.1 / size, 2, 6)
        a, b, i = cells(s, t * 1.12, size, .75, 7)
        n = noise(s, t, 5 / size, 2, 8)
        r = .27 + .09 * i + .05 * n
        ring = np.clip((.105 + .06 * n - np.abs(a - r)) * size, -1, 1)
        gap = noise(s, t, 2.3 / size, 1, int(9)) + .30  # rings are broken open
        o = mix(solid(s, t, c, w), c[2], step((r - a) * size, w * 2) * .85)
        o = mix(o, c[1], step(np.minimum(ring, gap * size * .4), w))
        a2, _, i2 = cells(s + .31, t, size * .52, .9, 11)
        return mix(o, c[1], step(np.minimum((.17 + .10 * i2 - a2) * size * .52, (a - .70) * size), w) * (i2 > .35))

    return f


def tiger(period):
    def f(s, t, c, w):
        n = noise(s, t, .30 / period, 3, 21)
        x = t + n * period * 1.4 + .35 * np.abs(s) + .15 * period * noise(s, t, 2.4 / period, 2, 22)
        q = noise(s * .55, t * 2.2, .42 / period, 2, 23)
        wid = period * (.16 + .42 * q)
        belly = smooth(1 - np.abs(s) / .13 + .3 * n) * .8
        o = mix(solid(s, t, c, w), c[2], belly * np.clip(1.1 - np.abs(t + .1) * 2.2, 0, 1))
        o = mix(o, np.asarray(c[0]) * .62, np.clip(.5 + noise(s, t, .8 / period, 2, 25), 0, 1) * .5)
        return mix(o, c[1], step(wid / 2 - wave(x, period), w * 1.4))

    return f


def zebra(period):
    def f(s, t, c, w):
        n = noise(s, t, .32 / period, 3, 31)
        x = t + n * period * 2.4 + .25 * s
        wid = period * (.44 + .34 * noise(s, t, .62 / period, 2, 32))
        return mix(solid(s, t, c, w), c[1], step(wid / 2 - wave(x, period), w))

    return f


def cow(s, t, c, w):
    n = noise(s, t, 7, 2, 41) + .16 * noise(s, t, 30, 2, 42) + .03 * noise(s, t, 180, 2, 43)
    return mix(solid(s, t, c, w), c[1], step((n - .13) * .10, w))


def giraffe(s, t, c, w):
    a = .008 * noise(s, t, 40, 2, 52)
    d1, d2, i = cells(s + a, t * .88 + a, .052, .75, 51)
    m = step((d2 - d1 - .13 - .05 * noise(s, t, 60, 2, 53)) * .052, w * 1.3)
    tone = np.asarray(c[1]) * (.72 + .45 * i)[..., None] * (1 + .22 * noise(s, t, 260, 2, 54))[..., None]
    return mix(solid(s, t, c, w), tone, m)


def snake(s, t, c, w):
    p = .0062
    row = np.floor(t / p * 1.0)
    x, y = (s / p + .5 * (row % 2)) % 1 - .5, (t / p) % 1 - .5
    i, j = np.floor(s / p + .5 * (row % 2)), row
    S, T = (i + .5 - .5 * (row % 2)) * p, (j + .5) * p
    d = np.abs((S / .074 + .5) % 1 - .5) + np.abs((T / .098 + .5) % 1 - .5) + .06 * noise(S, T, 45, 2, 56)
    o = pick(c, np.where(d < .20, 2, np.where(d < .33, 1, np.where(d > .72, 2, 0))))
    e = np.abs(x) ** 1.5 + np.abs(y) ** 1.5
    return o * ((.82 + .30 * lot(i, j)) * np.clip(1.22 - 1.05 * e * np.clip(.0025 / w, 0, 1), .25, 1.1))[..., None]


# ---------------------------------------------------------------- geometry
def _hex(x, y):
    """Nearest cell of a honeycomb with unit width: its number and the distance to its edge."""
    r3 = 3 ** .5
    a = np.stack([np.round(x), np.round(y / r3) * r3], -1)
    b = np.stack([np.floor(x) + .5, (np.floor(y / r3) + .5) * r3], -1)
    p = np.stack([x, y], -1)
    q = np.where((((p - a) ** 2).sum(-1) < ((p - b) ** 2).sum(-1))[..., None], a, b)
    d = np.abs(p - q)
    return q[..., 0], q[..., 1], .5 - np.maximum(d[..., 0], d[..., 0] * .5 + d[..., 1] * r3 / 2)


def hexagons(size):
    def f(s, t, c, w):
        i, j, d = _hex(s / size, t / size)
        o = pick(c, (lot(i, j) * 3).astype(int) + 1) * (.86 + .28 * lot(i, j, 2))[..., None]
        return mix(solid(s, t, c, w), o, step((d - .035) * size, w))

    return f


def honeycomb(size):
    def f(s, t, c, w):
        return mix(solid(s, t, c, w), c[1], step((.055 - _hex(s / size, t / size)[2]) * size, w))

    return f


def triangles(size):
    def f(s, t, c, w):
        h = size * 3 ** .5 / 2
        j = np.floor(t / h)
        y = t / h - j
        x = s / size + .5 * (j % 2)
        i = np.floor(x - y / 2 + .0)
        up = (x - y / 2 - i) < (1 - y)
        k = lot(i * 2 + up, j)
        return pick(c, np.minimum((k * len(c)).astype(int), len(c) - 1)) * (.84 + .30 * lot(i * 2 + up, j, 3))[..., None]

    return f


def cubes(size):
    def f(s, t, c, w):
        i, j, d = _hex(s / size, t / size)
        x, y = s / size - i, t / size - j
        a = np.arctan2(y, x)
        k = np.where((a > np.pi / 6) & (a < 5 * np.pi / 6), 0, np.where(np.abs(a) > np.pi / 2, 1, 2))
        k = np.where((a <= np.pi / 6) & (a > -np.pi / 2), 2, k)
        return pick(c, k)

    return f


def terrazzo(s, t, c, w):
    o = solid(s, t, c, w)
    for k, (size, keep, gap) in enumerate(((.046, .62, .17), (.022, .55, .20), (.010, .50, .24))):
        d1, d2, i = cells(s + k * 3.1, t + k * 1.7, size, 1.0, 81 + k)
        chip = step((d2 - d1 - gap - .25 * lot(np.floor(i * 9999), k)) * size, w)
        o = mix(o, pick(c, 1 + (i * 397 % 1 * (len(c) - 1)).astype(int)), chip * (i < keep))
    return o


def grid(size, width, glow=0.0):
    def f(s, t, c, w):
        d = np.minimum(wave(s, size), wave(t, size))
        o = solid(s, t, c, w)
        if glow:
            o = mix(o, c[1], np.exp(-d / glow) * .35)
        return mix(o, c[1], step(width / 2 - d, w))

    return f


# ---------------------------------------------------------------- paint and nature
def brush(s, t, c, w):
    o = solid(s, t, c, w)
    for k in range(7):
        a = (lot(k, 5) - .5) * .9
        x, y = s * np.cos(a) + t * np.sin(a) + k * 1.37, -s * np.sin(a) + t * np.cos(a) + k * .71
        W, H = .20, .062
        j = np.floor(y / H)
        x = x + lot(j, k) * W
        i = np.floor(x / W)
        u, v = (x / W - i - .5) * W, (y / H - j - .5) * H
        ln, th = W * (.26 + .16 * lot(i, j, k)), H * (.20 + .20 * lot(i, j, k + 9))
        hair = noise(u * .04 + i, v + j, 900, 2, 90 + k)  # bristles
        edge = np.minimum(ln - np.abs(u) + .016 * hair * np.sign(u) + .012 * (hair - .3), th - np.abs(v) + .0016 * hair)
        dry = step((.62 - np.abs(hair) * np.clip((u + ln) / (2 * ln), 0, 1) * 1.25) * .004, w)
        m = step(edge, w * 1.5) * dry * (lot(i, j, k + 20) < .62)
        tone = pick(c, 1 + (lot(i, j, k + 30) * (len(c) - 1)).astype(int)) * (1 + .16 * hair)[..., None]
        o = mix(o, tone, m * .96)
    return o


def splatter(s, t, c, w):
    o = solid(s, t, c, w)
    for k, (size, share, r) in enumerate(((.16, .55, .26), (.07, .60, .24), (.030, .55, .24), (.012, .42, .26))):
        n = noise(s, t, 1.6 / size, 3, 100 + k)
        d1, _, i = cells(s + k * 1.9 + n * size * .10, t + k * 2.7, size, 1.0, 110 + k)
        a = r * (.35 + .65 * lot(np.floor(i * 9999), 3)) + (.10 * noise(s, t, 5 / size, 2, 120 + k) if k < 2 else 0)
        o = mix(o, pick(c, 1 + (i * 733 % 1 * (len(c) - 1)).astype(int)), step((a - d1) * size, w) * (i < share))
    return o


def marble(s, t, c, w):
    n = noise(s, t, 5, 4, 130)
    x = s * .8 + t * .5 + .11 * n
    v = np.abs(np.sin(x * 22 + 2.2 * noise(s, t, 11, 4, 131)))
    thin = np.exp(-v / (.035 + .05 * np.clip(noise(s, t, 9, 2, 132) + .4, 0, 1)))
    v2 = np.abs(noise(s, t, 13, 4, 133))
    o = mix(solid(s, t, c, w), c[2], np.clip(.35 + .75 * noise(s, t, 4, 4, 134), 0, 1) * .8)
    return mix(mix(o, c[1], thin * .85), c[1], np.exp(-v2 / .018) * .55)


def galaxy(s, t, c, w):
    a, b = noise(s, t, 4.2, 5, 140), noise(s + 7, t, 5.5, 5, 141)
    k = noise(s + a * .05, t + b * .05, 9, 5, 142)
    o = mix(solid(s, t, c, w), c[1], smooth(.5 + 1.2 * a + .5 * k) * .95)
    o = mix(o, c[2], smooth(.15 + 1.5 * b + .6 * k) * .9)
    o = mix(o, c[3], smooth(-.35 + 1.6 * (a * .5 + b * .6) + .8 * k) * .9)
    for i, (size, r, share) in enumerate(((.045, .024, .5), (.016, .040, .45), (.007, .055, .35))):
        d1, _, q = cells(s + i, t, size, 1.0, 145 + i)
        o = mix(o, np.array([.95, .95, 1.0], np.float32), np.clip(np.exp(-(d1 * size / np.maximum(r * size * (.5 + q), w * .6)) ** 2) * (q < share) * np.clip((r * size / w) ** 1.0, .15, 1) * 1.3, 0, 1))
    return o


def tie_dye(s, t, c, w):
    n = noise(s, t, 17, 4, 150)
    r = np.hypot(s, t) + n * .05
    a = np.arctan2(t, s) + r * 9 + n * 1.2
    x = (a / (2 * np.pi) * len(c)) % len(c)
    i = np.floor(x).astype(int)
    q = smooth(x - i)
    o = pick(c, i % len(c)) * (1 - q[..., None]) + pick(c, (i + 1) % len(c)) * q[..., None]
    return mix(o, np.ones(3, np.float32) * .85, np.clip(noise(s, t, 50, 3, 151) * 1.2 - .1 + .35 * np.exp(-np.abs(np.sin(a * 6)) * 6), 0, .6))


def watercolour(s, t, c, w):
    o = solid(s, t, c, w)
    for k in range(6):
        d1, d2, i = cells(s + .02 * noise(s, t, 26, 4, 160 + k) + k, t + .02 * noise(s + 5, t, 26, 4, 170 + k), .13, .9, 180 + k)
        r = .30 + .20 * i
        m = smooth((r - d1) * 9) * (i < .60)
        rim = np.exp(-((r - d1) / .025) ** 2) * (i < .60)
        o = o * (1 - (1 - pick(c, 1 + (i * 911 % 1 * (len(c) - 1)).astype(int))) * (m * (.55 + .25 * noise(s, t, 30, 3, 190 + k)) + rim * .22)[..., None])
    return np.clip(o, 0, 1)


# ---------------------------------------------------------------- charts: colour by colour as a knitter or weaver counts them
def _chart(rows):
    return np.array([[int(x) for x in r] for r in rows], np.int64)


def chart(make, cw, ch, knitted=True):
    """make() -> whole numbers (rows from top to bottom, columns): colour of every stitch."""
    A = functools.lru_cache(maxsize=1)(make)

    def f(s, t, c, w):
        a = A()
        if knitted:  # every stitch is a V
            t = t + ch * (np.abs((s / cw) % 1 - .5) * 1.1 - .3)
        i, j = np.floor(s / cw).astype(int) % a.shape[1], np.floor(-t / ch).astype(int) % a.shape[0]
        return pick(c, a[j, i])

    return f


def _star(n):
    """The eight-petalled star of Scandinavian knitting."""
    k = np.arange(-n, n + 1)
    x, y = np.abs(np.meshgrid(k, k))
    a, b = np.maximum(x, y), np.minimum(x, y)
    return ((b >= 1) & (b <= a - 1) & (b >= a - n // 2)).astype(int)


def _nordic():
    W = 24
    R = np.zeros((56, W), int)
    s = _star(8)
    R[4:21, 0:17] = s
    for y, x in ((12, 20), (4, 20), (20, 20)):  # small crosses between the stars
        for d in range(-2, 3):
            R[y, (x + d) % W] = R[(y + d) % 56, x] = 2
    x = np.arange(W)
    for y, k in ((0, 1), (24, 1)):
        R[y] = k
    for d in range(3):
        R[26 + d, (x % 6 == d) | (x % 6 == 6 - d - 1)] = 2
    R[30] = 1
    for y in range(33, 53, 4):  # lice
        R[y, (x + 3 * ((y // 4) % 2)) % 6 == 0] = 1
    return R


def _fair_isle():
    W = 24
    x = np.arange(W)
    rows = []
    zig = lambda n, a, b: [np.where(np.abs((x % n) - n // 2) == k, a, b) for k in range(n // 2 + 1)]
    dia = lambda n, a, b: [np.where(np.abs((x % n) - n // 2) <= (k if k <= n // 2 else n - k), a, b) for k in range(n)]
    crossr = lambda n, a, b: [np.where((np.abs((x % n) - n // 2) == np.abs(k - n // 2)) | ((x % n) == n // 2), a, b) for k in range(n)]
    dot = lambda a, b, q=0: [np.where((x + q) % 4 < 2, a, b)]
    line = lambda a: [np.full(W, a)]
    rows += line(0) * 2 + dot(1, 0) + line(0) + line(2) + dia(8, 0, 2) + line(2) + line(0) + dot(3, 0, 2) + line(0) * 1
    rows += line(4) + zig(6, 1, 4) + line(4) + line(0) * 2 + dot(1, 0) + line(0) + line(1) + crossr(12, 2, 1) + line(1) + line(0) + dot(4, 0, 2) + line(0)
    rows += line(3) + zig(8, 0, 3)[::-1] + line(3) + line(0)
    return np.array(rows)


def _aztec():
    W, x = 32, np.arange(32)
    m = lambda n: np.abs((x % n) - n / 2 + .5)
    rows = []
    line = lambda a, k=1: [np.full(W, a)] * k
    tri = lambda n, a, b: [np.where(m(n) < k + 1, a, b) for k in range(n // 2)]
    def diamond(n, cs):
        out = []
        for k in range(n):
            q = np.minimum(k, n - 1 - k) - m(n)
            r = np.full(W, cs[0])
            for d, c in zip((-1, 1, 3, 5), cs[1:]):
                r = np.where(q >= d, c, r)
            out.append(r)
        return out
    zig = lambda n, a, b, h=2: [np.where((m(n) - k) % (n // 2) < h, a, b) for k in range(n // 2)]
    rows += line(1, 2) + line(0) + tri(8, 2, 0) + line(2) + line(4, 2) + zig(8, 3, 4) + line(4, 2) + line(0) + diamond(16, (0, 1, 2, 3, 1)) + line(0) + line(3) + line(1, 2) + tri(16, 4, 1) + line(4, 1) + line(0, 2) + zig(16, 2, 0, 3) + line(0) + line(3, 2)
    return np.array(rows)


# ---------------------------------------------------------------- world of cloth
def seigaiha(size):
    def f(s, t, c, w):
        h = size / 2
        o = solid(s, t, c, w)
        done = np.zeros(s.shape, bool)
        for k in range(3, -2, -1):  # rows of overlapping circles, the lower row lies on top
            j = np.floor(t / (h / 2)) - k + 1
            x = (s + .5 * size * (j % 2)) % size - size / 2
            d = np.hypot(x, t - j * (h / 2)) / h
            m = (d < 1) & ~done
            q = (d * 4.0) % 1
            col = mix(solid(s, t, c, w), c[1], np.clip(step((q - .42) * h / 4, w) * step((.92 - q) * h / 4, w), 0, 1))
            o = np.where(m[..., None], col, o)
            done |= m
        return o

    return f


def asanoha(size, width):
    def f(s, t, c, w):
        r3 = 3 ** .5
        d = np.full(s.shape, 9.0, np.float32)
        for a in (0, np.pi / 3, 2 * np.pi / 3):  # the lattice of triangles and the lines to their centres
            u = s * np.cos(a) + t * np.sin(a)
            v = -s * np.sin(a) + t * np.cos(a)
            d = np.minimum(d, wave(v, size * r3 / 2))
            d = np.minimum(d, wave(u, size / 2) + np.where(_inside(s, t, size, a), 0, 9))
        return mix(solid(s, t, c, w), c[1], step(width / 2 - d, w))

    return f


def _inside(s, t, size, a):
    """Where the short line of an asanoha leaf in direction a + 90 degrees belongs: from a triangle's corner to its centre."""
    r3 = 3 ** .5
    u, v = (s * np.cos(a) + t * np.sin(a)) / size, (-s * np.sin(a) + t * np.cos(a)) / size
    j = np.floor(v / (r3 / 2))
    y = v - j * r3 / 2
    k = np.round(u * 2)
    corner_low = (k + j) % 2 == 0
    return np.where(corner_low, y < r3 / 3 + 1e-6, y > r3 / 2 - r3 / 3 - 1e-6)


def ikat(size):
    def f(s, t, c, w):
        th = .0011
        i = np.floor(s / th)
        jit = (lot(i) - .5) * .0075 + .010 * noise(s, t * 0, 60, 2, 200) + .004 * (lot(np.floor(i / 5), 3) - .5)
        y = t + jit
        u, v = s / size, y / (size * 1.45)
        d = np.abs((u + .5) % 1 - .5) + np.abs((v + .5) % 1 - .5)
        e = np.minimum(d, 1 - d)
        soft = np.maximum(w, .0012)
        o = solid(s, t, c, w)
        for lim, k in ((.44, 1), (.34, 0), (.26, 2), (.15, 3), (.07, 0)):
            o = mix(o, c[k], step((lim - e) * size, soft))
        return o * (.90 + .16 * lot(i, 7))[..., None]

    return f


def batik(s, t, c, w):
    p = .092
    row = np.floor(t / p)
    x, y = ((s / p + .5 * (row % 2)) % 1 - .5) * p, ((t / p) % 1 - .5) * p
    r, a = np.hypot(x, y) / p, np.arctan2(y, x)
    o = solid(s, t, c, w)
    e = lambda q: step(q * p, w * 1.2)
    pet = .24 + .10 * np.abs(np.cos(4 * a)) ** .6
    o = mix(o, c[1], e(pet - r))
    o = mix(o, c[2], e(pet - .035 - r) * e(r - .11))
    o = mix(o, c[1], e(.012 - np.abs(np.abs(np.sin(4 * a)) * r * .8)) * e(pet - .05 - r) * e(r - .12))
    o = mix(o, c[3], e(.085 - r))
    o = mix(o, c[1], e(.012 - np.abs(r - .10)))
    o = mix(o, c[1], e(.017 - np.hypot(r - .425, (a / (2 * np.pi) * 24 % 1 - .5) * 2 * np.pi / 24 * .425)))
    q = np.hypot(((s / p + .5 * (row % 2)) % 1) - .0, ((t / p + .0) % 1) - 1)
    d1, d2, _ = cells(s + .004 * noise(s, t, 90, 2, 210), t, .060, 1.0, 211)  # wax cracks
    crack = np.exp(-np.maximum(d2 - d1, 0) * .060 / np.maximum(.00045, w * .7)) * np.clip(.4 + noise(s, t, 9, 2, 212), 0, 1)
    return mix(o, np.asarray(c[0]) * .35, crack * .8) * (1 + .10 * noise(s, t, 30, 4, 213))[..., None]


def fade(s, t, c, w):
    return mix(np.broadcast_to(np.asarray(c[1], np.float32), s.shape + (3,)), c[0], smooth((t + .35) / .7))


def fade3(s, t, c, w):
    q = np.clip((t + .38) / .62, 0, 1) * 2
    return np.where((q < 1)[..., None], mix(solid(s, t, [c[2]], w), c[1], smooth(q)), mix(solid(s, t, [c[1]], w), c[0], smooth(q - 1)))


# ---------------------------------------------------------------- placed on the body
def chest_band(s, t, c, w):
    o = mix(solid(s, t, c, w), c[1], step(.055 - np.abs(t - .01), w))
    return mix(o, c[2], step(.0045 - np.abs(np.abs(t - .01) - .066), w))


def half_half(s, t, c, w, P, N, item):
    return mix(solid(s, t, c, w), c[1], step(-P[..., 0], w))


def quartered(s, t, c, w, P, N, item):
    """The four fields of a coat of arms: below the belt the halves change places."""
    lo, hi = np.quantile(item.V[:, 1], [.01, .99])
    y = float(item.info.get("parting") or .5 * (lo + hi))
    return mix(solid(s, t, c, w), c[1], step(-P[..., 0], w) * step(P[..., 1] - y, w) + step(P[..., 0], w) * step(y - P[..., 1], w))


def colour_block(s, t, c, w, P, N, item):
    y, x = P[..., 1], np.abs(P[..., 0])
    lo, hi = np.quantile(item.V[:, 1], [.01, .99])
    h = (y - lo) / max(hi - lo, .05)
    arm = smooth((x - .20) / .004) * (y > 1.0)
    o = mix(solid(s, t, c, w), c[1], step((h - .68) * (hi - lo), w))
    o = mix(o, c[2], step((.36 - h) * (hi - lo), w))
    return mix(o, c[1], arm * (y > 1.0))


def racing_stripes(s, t, c, w, P, N, item):
    x = np.abs(P[..., 0])
    if item.slot == "bottom":
        return side_stripe(s, t, c, w, P, N, item)
    o = mix(solid(s, t, c, w), c[1], step(.019 - np.abs(x - .034), w))
    return mix(o, c[2], step(.0025 - np.abs(x - .061), w))



def side_stripe(s, t, c, w, P, N, item):
    """Down the outside of legs and body, and along the top of the sleeves."""
    from .paint import joints

    J = joints(item)
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    out = N[..., 0] * np.sign(P[..., 0])
    sh, el = J["left_arm"], J["left_elbow"]
    a = (el - sh) / np.linalg.norm(el - sh)
    arm = (x > sh[0] - .01) & (y > el[1] - .45) & ((x - sh[0]) * a[0] + (y - sh[1]) * a[1] > -.01) & (item.slot not in ("bottom", "shoes", "socks", "legwear"))
    up = np.array([-a[1], a[0]]) * np.sign(a[0])  # square to the arm, in the frontal plane, pointing up and out
    n_arm = np.stack([N[..., 0] * np.sign(P[..., 0]), N[..., 1]], -1) @ up
    around = np.where(arm, np.arctan2(N[..., 2], np.maximum(n_arm, 1e-3)), np.arctan2(N[..., 2], np.maximum(out, 1e-3)))
    r = np.where(arm, .055, np.where(y < J["left_leg"][1] - .05, .080, .11))
    side = np.where(arm, n_arm, out) > .25
    d = np.abs(around) * r
    o = mix(solid(s, t, c, w), c[1], step(.016 - d, w) * side)
    return mix(o, c[2], step(.0042 - np.abs(d - .0225), w) * side)


def flames(s, t, c, w, P, N, item):
    """Hot-rod flames that lick up from the lower edge."""
    lo, hi = np.quantile(item.V[:, 1], [.005, .995])
    x = np.arctan2(P[..., 0], P[..., 2] + .02) * .16 + np.where(np.abs(P[..., 0]) > .24, 3, 0)
    y = (P[..., 1] - lo) / max(.62 * (hi - lo), .10)
    sway = .022 * np.sin(y * 5 + 40 * x) + .012 * noise(x, y * .1, 18, 2, 220)
    q = (x + sway * y) / .050
    i = np.floor(q)
    f = q - i - .5
    top = .45 + .55 * lot(i, 3)
    o = solid(s, t, c, w)
    tongue = np.clip(1 - np.abs(f * 2) ** 1.25, 0, 1) ** .8
    for k, (g, b) in enumerate(((1.0, .16), (.80, .10), (.55, .03))):
        o = mix(o, c[k + 1], step((b * 1.2 + top * g * tongue - y) * .10, w * 1.2))
    return o


# ---------------------------------------------------------------- drawn motifs
@functools.lru_cache(maxsize=1)
def _file():
    import io

    return np.load(io.BytesIO((DATA / "patterns.npz").read_bytes()))  # the file itself is not kept open


@functools.lru_cache(maxsize=48)
def _picture(name, level):
    """Colour areas 1-4 and shade of a drawn pattern, reduced 2**level times."""
    if level == 0:
        return np.ascontiguousarray(_file()[name])
    a = _picture(name, level - 1)
    h, w = max(a.shape[0] // 2, 2), max(a.shape[1] // 2, 2)
    return np.ascontiguousarray(cv2.resize(a.astype(np.float32), (w, h), interpolation=cv2.INTER_AREA).clip(0, 255).astype(np.uint8))


@functools.lru_cache(maxsize=64)
def _size(name):
    return [float(x) for x in _file()[name + "_size"]]


def drawn(name):
    def f(s, t, c, w):
        W, H = _size(name)
        px = W / _picture(name, 0).shape[1]
        a = _picture(name, int(np.clip(np.log2(max(w / px, 1)), 0, 6)))
        q = np.empty((s.size, 5), np.float32)
        K.look_up(a, (s / W).ravel().astype(np.float32), (t / H).ravel().astype(np.float32), q)
        o = np.asarray(c[0], np.float32) * (1 - q[:, :4].sum(1).clip(0, 1))[:, None]
        for i in range(4):  # no matrix product here: OpenBLAS can lock up when several threads call it at once
            o += q[:, i:i + 1] * np.asarray(c[(i + 1) % len(c)], np.float32)
        return np.minimum(o * (q[:, 4:] * 2), .95).reshape(s.shape + (3,))

    return f


# ---------------------------------------------------------------- the list
_T, _G = .12, [1] * 4 + [0] * 4
_glen = _G * 6 + [1, 1, 0, 0] * 11
_pow = list(_glen)
for _k in (0, 1, 47, 48):
    _pow[_k] = 2
_x = lambda label, f, more=(), ground="", **k: (label, f, more, {"ground": ground} | k)
DESIGNS = {  # id: (label, function, default colours after the first, {"ground": colour when the garment's own is not chosen, "body": needs P N item, "ss": samples per pixel, "group"})
    "solid": _x("Plain", solid),
    "stripes": _x("Stripes", lines(.044, .022), ("#f2efe8",), "#22335a"), "breton": _x("Breton stripes", lines(.030, .010), ("#1e2a44",), "#f3efe5"), "thin_stripes": _x("Fine stripes", lines(.012, .004), ("#f2efe8",), "#3a5a86"), "wide_stripes": _x("Rugby stripes", lines(.14, .07), ("#f2efe8",), "#1f4a2f"),
    "retro_stripes": _x("Retro stripes", lines(.26, .030, extra=((.26, .030, .034, 2), (.26, .030, -.034, 3))), ("#d9782d", "#e7b647", "#a63c2a"), "#e9dcc2"), "pinstripe": _x("Pinstripes", lines(.018, .0012, "s"), ("#c9ccd1",), "#20242d"), "chalk_stripe": _x("Chalk stripes", lines(.030, .0030, "s"), ("#a9abb0",), "#34373e"),
    "vertical_stripes": _x("Vertical stripes", lines(.026, .013, "s"), ("#f2efe8",), "#3e6c8f"), "shirt_stripes": _x("Shirt stripes", lines(.008, .0028, "s"), ("#6d90c4",), "#f3f4f3"),
    "gingham": _x("Gingham", plaid([(.018, .009, 0, 1)]), ("#f7f5f0",), "#b2202c"), "windowpane": _x("Windowpane check", plaid([(.055, .0016, 0, 1)]), ("#d9d2c3",), "#39414f"), "tattersall": _x("Tattersall", plaid([(.024, .0012, 0, 1), (.024, .0012, .012, 2)]), ("#8c3a2e", "#33506f"), "#f2ecdd"),
    "plaid": _x("Lumberjack plaid", plaid([(_T, .048, 0, 1), (_T, .010, .045, 2)]), ("#17181a", "#e9e2d2"), "#a5231f"), "buffalo_check": _x("Buffalo check", plaid([(.076, .038, 0, 1)]), ("#121213",), "#a81e22"),
    "tartan": _x("Tartan", plaid([(_T, .040, 0, 1), (_T, .016, .034, 2), (_T, .003, .052, 3), (_T, .003, -.034, 3)]), ("#16324a", "#143d25", "#e6c34a"), "#8e1b20"), "madras": _x("Madras", plaid([(.09, .030, 0, 1), (.09, .012, .028, 2), (.09, .006, -.03, 3)], .0012), ("#e98a6d", "#4a8fb5", "#f3d47a"), "#f3e8cf"),
    "houndstooth": _x("Houndstooth", woven(_G, _G, .0019), ("#f1ece2",), "#161618", ss=2), "glen_check": _x("Glen check", woven(_glen, _glen, .00085), ("#3b3d42",), "#c4c2bc", ss=3), "prince_of_wales": _x("Prince of Wales check", woven(_pow, _pow, .00085), ("#4d4a45", "#35587e"), "#d2cbbd", ss=3),
    "argyle": _x("Argyle", argyle(.075), ("#2f4a6d", "#8c2f2b", "#efe7d6"), "#c9bfa9"), "chevron": _x("Chevron", chevron(.040, .020), ("#f2efe8",), "#2c5d63"), "missoni": _x("Knitted zigzag", chevron(.014, .014, 4), ("#d9772b", "#7a2f52", "#e8c46a", "#2f6f74"), "#f0e6d2"), "checkerboard": _x("Checkerboard", check(.030), ("#f2efe8",), "#141416"),
    "polka_dots": _x("Polka dots", dots(.034, .0068), ("#f7f5f0",), "#1e2f55"), "pin_dots": _x("Pin dots", dots(.013, .0016), ("#f7f5f0",), "#26345a"), "big_dots": _x("Big dots", dots(.075, .018), ("#f7f5f0",), "#b7282f"),
    "camo_woodland": _x("Woodland camouflage", camo(.17), ("#3f4a2a", "#5a4029", "#16170f"), "#8a8259"), "camo_digital": _x("Digital camouflage", camo(.13, .006), ("#66683f", "#4b4a33", "#23251a"), "#a39c78"), "camo_desert": _x("Desert camouflage", camo(.22, cuts=(.04, .20, .36)), ("#b08a5c", "#7d5a3a", "#e6d7b4"), "#d3bb8d"),
    "camo_urban": _x("Urban camouflage", camo(.16), ("#6b6e72", "#3c3f43", "#131416"), "#b4b7b9"), "camo_winter": _x("Winter camouflage", camo(.17, cuts=(.10, .24, .36)), ("#b9c0c4", "#7e888e", "#4a5258"), "#eceeed"), "camo_navy": _x("Navy camouflage", camo(.13, .006), ("#3c5677", "#22344f", "#10161f"), "#8294a8"), "camo_pink": _x("Pink camouflage", camo(.16), ("#d8628f", "#8c2f5c", "#3b1a2c"), "#f2b6cb"),
    "leopard": _x("Leopard", leopard(.036), ("#17100b", "#8a5426"), "#c99a5b"), "zebra": _x("Zebra", zebra(.045), ("#111111",), "#f1efea"), "tiger": _x("Tiger", tiger(.052), ("#120d0a", "#f0e6d2"), "#cf701f"), "cow": _x("Cow", cow, ("#1b1513",), "#f1eee8"), "giraffe": _x("Giraffe", giraffe, ("#8f4f22",), "#ecd9ac"), "snake": _x("Snake", snake, ("#6f5735", "#2a2119"), "#c9b88d"),
    "floral": _x("Flowers", drawn("floral"), ("#d9486a", "#f3c1cd", "#e9b53c", "#4f7d4c"), "#f6efe4"), "ditsy": _x("Tiny flowers", drawn("ditsy"), ("#e9e2d2", "#e8a24a", "#c2433f", "#6b8f63"), "#2b3b5c"), "roses": _x("Roses", drawn("roses"), ("#b01c33", "#e07a8b", "#2f5a35", "#6f9a5a"), "#16181d"), "tropical": _x("Tropical leaves", drawn("tropical"), ("#1f6b46", "#5fa35a", "#e8496f", "#f6b545"), "#0f2a3c"),
    "hibiscus": _x("Hibiscus", drawn("hibiscus"), ("#f3ede0", "#f0b14a", "#d8465a", "#9fd0cf"), "#1d6f86"), "paisley": _x("Paisley", drawn("paisley"), ("#e8c98a", "#1f3f5c", "#c8542f", "#f3e6cc"), "#7a1f2b"), "bandana": _x("Bandana", drawn("bandana"), ("#f5f2ea", "#111113", "#f5f2ea", "#f5f2ea"), "#a8161f"), "damask": _x("Damask", drawn("damask"), ("#b79a5b", "#cdb47a", "#b79a5b", "#8c7340"), "#3a2230"),
    "fair_isle": _x("Fair Isle", chart(_fair_isle, .0046, .0040), ("#f0e7d3", "#8c2f2b", "#d39a3b", "#2f5c57"), "#26375a", ss=2), "nordic": _x("Nordic stars", chart(_nordic, .0050, .0044), ("#f3efe6", "#b3242b"), "#23304d", ss=2),
    "stars": _x("Stars", drawn("stars"), ("#f5f3ee", "#f0c64b", "#f5f3ee", "#f5f3ee"), "#1c2748"), "hearts": _x("Hearts", drawn("hearts"), ("#c8203a", "#ee8fa3", "#c8203a", "#ee8fa3"), "#f7e7e6"), "skulls": _x("Skulls", drawn("skulls"), ("#f1efe9", "#b01b26", "#8d8d8d", "#f1efe9"), "#121214"), "moons": _x("Moons and stars", drawn("moons"), ("#efd79a", "#f7f3e6", "#8d86c9", "#efd79a"), "#1a1b3a"),
    "clouds": _x("Clouds", drawn("clouds"), ("#ffffff", "#e3eef7", "#f7d66a", "#ffffff"), "#6cb0dd"), "butterflies": _x("Butterflies", drawn("butterflies"), ("#e07b39", "#3d6fa8", "#c24a6e", "#1c1a1a"), "#f1ead9"), "cherries": _x("Cherries", drawn("cherries"), ("#b5121f", "#4c7f3a", "#6b4a2a", "#f6b9b9"), "#f8efe2"), "leaves": _x("Leaves", drawn("leaves"), ("#7d9a6c", "#c7a45a", "#4f6b55", "#a86b46"), "#f0ebde"),
    "flames": _x("Flames", flames, ("#c8231a", "#ef7a1a", "#f8cf3a"), "#111113", body=True), "bolts": _x("Lightning", drawn("bolts"), ("#f6d330", "#f3f1ea", "#f6d330", "#f3f1ea"), "#1b1c22"),
    "hexagons": _x("Hexagons", hexagons(.030), ("#2f6f8f", "#4fa3a5", "#1c3f5c"), "#e9e6dc"), "honeycomb": _x("Honeycomb", honeycomb(.020), ("#e0a02c",), "#1e1c18"), "triangles": _x("Triangles", triangles(.048), ("#e08a4b", "#d9c7a3", "#3a6f7a", "#264653"), "#f0e6d3"), "cubes": _x("Cubes", cubes(.046), ("#4a6a8c", "#27384f"), "#9fb7cc"),
    "memphis": _x("Memphis", drawn("memphis"), ("#ef5b6b", "#35b3b0", "#f6c445", "#16161a"), "#f6f1e7"), "terrazzo": _x("Terrazzo", terrazzo, ("#c9694c", "#3f6b62", "#e0b45a", "#7c8794", "#2e2b2a"), "#efe9de"), "cyber_grid": _x("Neon grid", grid(.036, .0012, .004), ("#22e0e6",), "#0c0d16"), "graph_paper": _x("Graph paper", grid(.010, .0006), ("#8fb4d6",), "#f7f7f3"),
    "brush_strokes": _x("Brush strokes", brush, ("#1b1d22", "#d9573f", "#3c6e8f", "#e6b450"), "#f3eee4"), "splatter": _x("Paint splatter", splatter, ("#e23b4e", "#2aa7c9", "#f4c22e", "#5cbf62"), "#f4f2ed"), "marble": _x("Marble", marble, ("#4a4a50", "#cfcac4"), "#f0eeea"), "galaxy": _x("Galaxy", galaxy, ("#2b1c66", "#8a2f8f", "#3f9ad6"), "#070916"),
    "tie_dye": _x("Tie-dye", tie_dye, ("#e84f8a", "#f5c33b", "#3aa6d8"), "#5a3fa0"), "watercolour": _x("Watercolour", watercolour, ("#6fa8c9", "#e59aa7", "#efc777", "#9fc6a3"), "#fbf9f4"), "ombre": _x("Colour fade", fade, ("#f2efe8",), "#2c5f86"), "gradient": _x("Fade in three colours", fade3, ("#e8717a", "#f7c873"), "#4a3f8f"),
    "circuit": _x("Circuit board", drawn("circuit"), ("#39d98a", "#d8b24a", "#9ff5c9", "#0a2018"), "#0c2a20"), "tribal": _x("Tribal", drawn("tribal"), ("#151515", "#b3201f", "#151515", "#151515"), "#e9e4d8"), "aztec": _x("Aztec", chart(_aztec, .0062, .0062, False), ("#a3321f", "#e2a13a", "#1f5a63", "#26211f"), "#efe3c8", ss=2), "ikat": _x("Ikat", ikat(.105), ("#1d3c66", "#c23b2c", "#e9b44c"), "#f1e9d8"),
    "batik": _x("Batik", batik, ("#e9d6a8", "#8c4a24", "#c77f34"), "#1f2b4d"), "waves": _x("Seigaiha waves", seigaiha(.060), ("#f2efe6",), "#1f3d6b"), "asanoha": _x("Hemp leaf (asanoha)", asanoha(.040, .0013), ("#f2efe6",), "#7a2436"),
    "colour_block": _x("Colour blocks", colour_block, ("#e4573d", "#f0e9dc"), "#22395e", body=True), "half_half": _x("Two halves", half_half, ("#f0ece2",), "#17181b", body=True), "quartered": _x("Four quarters (coat of arms)", quartered, ("#f0ece2",), "#8c1f24", body=True), "racing_stripes": _x("Racing stripes", racing_stripes, ("#f3f1ec", "#d2262c"), "#1d3f7a", body=True), "side_stripe": _x("Side stripes", side_stripe, ("#f3f1ec", "#f3f1ec"), "#17191d", body=True), "chest_band": _x("Chest band", chest_band, ("#f3f1ec", "#f3f1ec"), "#7c1f2b"),
}
GROUPS = {"Stripes": "stripes breton thin_stripes wide_stripes retro_stripes pinstripe chalk_stripe vertical_stripes shirt_stripes chest_band side_stripe racing_stripes", "Checks": "gingham buffalo_check plaid tartan madras tattersall windowpane glen_check prince_of_wales houndstooth argyle chevron missoni checkerboard",
          "Dots and motifs": "polka_dots pin_dots big_dots stars hearts skulls moons clouds butterflies cherries bolts flames bandana", "Plants": "floral ditsy roses hibiscus tropical leaves paisley damask", "Animals": "leopard zebra tiger cow giraffe snake", "Camouflage": "camo_woodland camo_digital camo_desert camo_urban camo_winter camo_navy camo_pink",
          "Shapes and art": "hexagons honeycomb triangles cubes memphis terrazzo brush_strokes splatter watercolour marble galaxy tie_dye ombre gradient colour_block half_half quartered circuit cyber_grid graph_paper", "Around the world": "fair_isle nordic aztec ikat batik waves asanoha tribal"}


def _linear(h):
    from .fabric import to_linear

    return to_linear(np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)], np.uint8))


def info(design):
    return DESIGNS.get(design, DESIGNS["solid"])[3]


def needs_body(design):
    return bool(info(design).get("body"))


def ground(design):
    """Linear colour of the ground when nobody chose one, or None."""
    h = info(design).get("ground") if design in DESIGNS else ""
    return _linear(h) if h else None


def group_of(design):
    return next((g for g, ids in GROUPS.items() if design in ids.split()), "Plain")


def paint(design, s, t, colors, texel, scale=1.0, **body):
    """Linear colour (..., 3) of a pattern. colors: linear, the first one is the ground; a missing one or None takes the pattern's own."""
    _, f, more, opt = DESIGNS.get(design, DESIGNS["solid"])
    c = [np.asarray(colors[0], np.float32)]
    for i, h in enumerate(more):
        c.append(np.asarray(colors[i + 1], np.float32) if i + 1 < len(colors) and colors[i + 1] is not None else _linear(h))
    s, t, w = np.asarray(s, np.float32) / scale, np.asarray(t, np.float32) / scale, texel / scale
    if opt.get("body"):
        return f(s, t, c, w, **body)
    n = opt.get("ss", 1)
    if n > 1 and w > .00018:
        k = [(i + .5) / n - .5 for i in range(n)]
        return sum(f(s + a * w, t + b * w, c, w / n) for a in k for b in k).astype(np.float32) / (n * n)
    return f(s, t, c, w).astype(np.float32)
