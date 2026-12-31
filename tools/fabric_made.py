"""The recipes for cloth, skins and metals that were not scanned. MADE: id -> (label, kind, default colour, function returning maps)."""
import colorsys
import pathlib

import cv2
import numpy as np
from scipy.spatial import cKDTree

import fabric_yarn as Y
from fabric_yarn import BASKET, PLAIN, TWILL, Cloth, blur, field, finish, knit, rough_field, weave

FAB = pathlib.Path(__file__).resolve().parents[1] / "data" / "fabrics"
rgb = lambda h: ((np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255) ** 2.2).astype(np.float32)
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))
mixc = lambda a, b, m: a + (b - a) * m[..., None]


def woolly(c, tone, count, length=(.0015, .005), lift=.25, light=.35, curl=1.0, width=.00002, strength=(.15, .6)):
    """Loose fibres over yarn: brightens the picture and rounds off the relief."""
    f = c.hairs(count, length, width, curl, strength=strength)
    c.z += np.where(c.covered, f * c.radius * lift, 0)
    f = f if tone.ndim == 2 else f[..., None]
    return tone * (1 - .5 * f) + (tone * .5 + light * .5) * f


# ---------------------------------------------------------------- knits
def rib(c, cols, rows, knits, purls, r=.27, deep=.9, twist=.0028, wide=1.12, **k):
    n = knits + purls
    s = c.size / cols
    wk, wp = wide, (n - wide * knits) / purls
    pos = np.array([(i + .5) * wk if i < knits else knits * wk + (i - knits + .5) * wp for i in range(n)])
    z = np.array([.5 if i < knits else -.5 for i in range(n)]) * deep * s
    w = np.array([wk if i < knits else wp for i in range(n)])
    knit(c, cols, rows, r, side=lambda i, j: 1 if j % n < knits else -1, place=lambda j, y, i: ((j // n) * n * s + pos[j % n] * s + 0 * y, z[j % n] + 0 * y, w[j % n]), **k)
    return c.yarn(twist, 2, groove=.2, vary=.03)


def rib_fine():
    c = Cloth(2048, .048, seed=1)
    t = rib(c, 32, 40, 2, 2, r=.28, deep=.55, twist=.002)
    return finish(c, c.z, woolly(c, t * .5, 5000, (.001, .003)), .82, shade=((1.0, .8), (3.0, .5)))


def rib_wide():
    c = Cloth(2048, .084, seed=2)
    t = rib(c, 24, 28, 4, 2, r=.275, deep=.75, twist=.004)
    return finish(c, c.z, woolly(c, t * .5, 7000), .85, shade=((1.0, .8), (4.0, .5)))


def rib_knit():
    c = Cloth(2048, .0576, seed=31)
    t = rib(c, 24, 30, 2, 2, r=.28, deep=.70, twist=.003)
    return finish(c, c.z, woolly(c, t * .5, 6000, (.001, .004)), .85, shade=((1.0, .8), (3.5, .5)))


def stockinette():
    c = knit(Cloth(2048, .096, seed=3), 24, 32, .272)
    return finish(c, c.z, woolly(c, c.yarn(.0045, 3, vary=.03) * .5, 9000), .85, shade=((1.0, .9), (2.5, .4)))


def jersey():
    """T-shirt cloth: loops half a millimetre wide."""
    c = knit(Cloth(2048, .0468, seed=71), 90, 118, .30, jitter=.05)
    x, y = c.xy()
    t = c.yarn(.0010, 0, vary=.05, colour=.16)
    slub = field(c.shape, 900, 26, 3, 0) * .5 + field(c.shape, 420, 420, 4) * .5
    f = c.hairs(5200, (.0006, .0035), .000016, 1.4, strength=(.12, .55))
    h = c.z * (1 + .10 * slub) + f * .00004
    return finish(c, h, t * .5 * (1 + .030 * slub) * (1 - .25 * f) + .16 * f, .82, shade=((1.0, .75), (3.0, .35)))


def lycra():
    """Shiny swimwear and sports knit: very fine loops of smooth filament."""
    c = knit(Cloth(2048, .0208, seed=72), 104, 128, .31, depth=.30, flat=.5, jitter=.015)
    t = c.yarn(.0009, 0, vary=.02, colour=.12, fibre=.12)
    return finish(c, c.z, t * .5, .46 + .05 * field(c.shape, 60, 12, 3, 90), shade=((1.0, .6),))


def taffeta():
    """Plain nylon: flat filament yarns, five to the millimetre."""
    c = weave(Cloth(2048, .0200, seed=73), 120, 104, PLAIN, rw=.56, rf=.56, amp=.36, flat=.45, slub=.015, wander=.05, jitter=.02)
    t = c.yarn(.004, 0, vary=.02, colour=.10, fibre=.14)
    pk = rough_field(c.shape, 900, 120, 2)
    return finish(c, c.z + .000016 * pk, t * .5, .44 + .03 * pk, shade=((1.0, .7),))


def cable_knit():
    cols, rows = 20, 32
    c = Cloth(2048, .090, .0896, seed=4)
    s, h = c.size / cols, c.tall / rows
    in_cable = lambda j: (j % 10 >= 2) & (j % 10 <= 7)

    def place(j, y, i):
        g, k = j % 10, j // 10
        ph = 2 * np.pi * y / (16 * h) * np.where(k % 2, -1, 1) + k * 1.2
        strand = np.where(g <= 4, 1.0, -1.0)
        cw = np.tanh(2.3 * np.cos(ph)) / np.tanh(2.3)
        within = np.where(g <= 4, g - 3, g - 6)
        x = np.where(in_cable(j), (k * 10 + 5) * s + strand * 1.5 * s * cw * -1 + within * s * (.96 - .22 * np.abs(np.sin(ph)) ** 2), (j + .5) * s)
        z = np.where(in_cable(j), 1.05 * s + strand * 1.0 * s * np.sin(ph) * np.where(k % 2, -1, 1) - .16 * s * within ** 2, -.35 * s)
        return x, z, np.where(in_cable(j), 1.0, 1.0)

    knit(c, cols, rows, .275, side=lambda i, j: 1 if in_cable(j) else -1, place=place)
    return finish(c, c.z, woolly(c, c.yarn(.005, 3, vary=.02) * .52, 8000), .86, shade=((1.0, .8), (3.0, .5), (7.0, .35)))


def fisherman_knit():
    c = Cloth(2048, .090, seed=5)
    cols, rows, s = 20, 20, .0045
    wide = np.array([1.35, .65])
    knit(c, cols, rows, .30, side=lambda i, j: 1 if j % 2 == 0 else -1, alpha=.17, beta=.98,
         place=lambda j, y, i: ((j // 2 * 2 + np.where(j % 2, 1.675, .675)) * s + 0 * y, np.where(j % 2, -.75, .55) * s + 0 * y, wide[j % 2]))
    return finish(c, c.z, woolly(c, c.yarn(.0055, 3, vary=.03) * .5, 9000, (.002, .006)), .87, shade=((1.0, .8), (4.0, .6)))


def pique():
    c = Cloth(2048, .040, seed=6)
    cols, rows = 44, 56
    s = c.size / cols
    up = lambda i, j: ((i // 2 + j) % 2) == 0
    knit(c, cols, rows, .30, place=lambda j, y, i: ((j + .5) * s + 0 * y, np.where((i // 2 + j) % 2 == 0, .34, -.30) * s + 0 * y, np.where((i // 2 + j) % 2 == 0, 1.12, .9)), tuck=lambda i, j: 1.5 if up(i, j) else .95)
    return finish(c, c.z, woolly(c, c.yarn(.0016, 2, vary=.02) * .55, 2500, (.0006, .002)), .8, shade=((1.0, .9), (3.0, .7)))


def open_knit():
    c = knit(Cloth(2048, .080, seed=7), 16, 18, .125, alpha=.24, beta=1.05, depth=.9)
    return finish(c, c.z, c.yarn(.003, 2, vary=.03) * .55, .8, alpha=c.covered, shade=((1.0, .8),), deep=.001)


def neoprene():
    c = knit(Cloth(2048, .026, seed=8), 72, 92, .33, depth=.25, flat=.5)
    return finish(c, blur(c.z, 1.5), c.yarn(.001, 0, vary=.01, colour=.08) * .3, .62, shade=((1.0, .5),))


def athletic_mesh():
    c = knit(Cloth(2048, .036, seed=9), 60, 72, .33, depth=.3, flat=.55)
    t = c.yarn(.001, 0, vary=.01, colour=.1) * .5
    x, y = c.xy()
    p = .003
    d = np.full(c.shape, 1.0, np.float32)
    for ox in (0, .5):
        u, v = (x / p + ox) % 1 - .5, (y / (p * 1.5) + ox) % 1 - .5
        d = np.minimum(d, np.hypot(u * p, v * p * 1.5 * .85))
    d += .00007 * field(c.shape, 14, seed=2)
    a = np.clip((d - .00068) / .00006, 0, 1)
    h = c.z + .00016 * np.exp(-((d - .0009) / .0003) ** 2)
    return finish(c, h, t, .58, alpha=a, shade=((1.0, .7),), deep=.0004)


# ---------------------------------------------------------------- weaves
def oxford():
    c = weave(Cloth(2048, .032, seed=11), 120, 56, [[1, 1, 0, 0], [0, 0, 1, 1]], rw=.5, rf=.52, amp=.45, flat=.7, slub=.05)
    t = c.yarn(.0009, 0, vary=.05, colour=.16)
    t = np.where((c.who >= c.ends)[..., None], rgb("#f3f4f4"), rgb("#7ea0c8")) * t[..., None]
    return finish(c, c.z, woolly(c, t, 1200, (.0006, .002)), .78, shade=((1.0, .9),))


def chambray():
    c = weave(Cloth(2048, .036, seed=12), 120, 104, PLAIN, rw=.5, rf=.5, amp=.4, flat=.7, slub=.10, wander=.2)
    t = c.yarn(.001, 0, vary=.10, colour=.2)
    t = np.where((c.who >= c.ends)[..., None], rgb("#dfe4e8"), rgb("#4b6d95")) * t[..., None]
    return finish(c, c.z, woolly(c, t, 1500, (.0006, .002)), .8, shade=((1.0, .9),))


def flannel():
    c = weave(Cloth(2048, .044, seed=13), 88, 80, TWILL, rw=.52, rf=.52, amp=.4, flat=.7, slub=.10, wander=.2)
    t = c.yarn(.0016, 0, vary=.06, colour=.2) * .5
    f = c.hairs(26000, (.001, .0045), .000022, 1.2, strength=(.2, .8))
    h = blur(np.maximum(c.z, -2 * c.radius), 5) + f * .00012 + .00003 * rough_field(c.shape, 400, 20, 3)
    n = blur(f, 9)
    t = blur(t, 3) * (1 - .35 * f) + .72 * f * .35 + .10 * (n - n.mean())
    return finish(c, h, t, .92, shade=((1.0, .5),))


def felt():
    """Pressed wool of hats: short matted fibres, no weave. (The scan that was used before is a knitted cloth with a wave of 6 mm: hats looked scaly.)"""
    c = Cloth(2048, .125, ss=1, seed=71)
    fine, long = c.hairs(70000, (.0012, .0045), .000045, 1.8, strength=(.15, .8)), c.hairs(15000, (.003, .008), .00008, 1.8, strength=(.2, .7))
    dense, uneven = field(c.shape, 22, seed=3), field(c.shape, 90, seed=4)
    h = .000034 * blur(fine, .8) + .000042 * blur(long, 1.0) + .000014 * dense + .000024 * uneven
    t = .5 * (1 + .16 * (fine - fine.mean()) + .12 * (long - long.mean()) + .022 * dense + .022 * uneven)
    return finish(c, h, t, np.clip(.86 + .02 * dense, .5, .98), shade=((.0004, .5),))


def tweed():
    c = weave(Cloth(2048, .0768, seed=14), 64, 64, TWILL, rw=.53, rf=.53, amp=.5, flat=.8, slub=.12, wander=.2)
    t = c.yarn(.0035, 2, vary=.08, colour=.3)
    rng = c.rng
    pal = np.array([rgb(h) for h in ("#6d5b45", "#4b3d2f", "#8d7a5d", "#5b5a48", "#3c342c")])
    who = np.where(c.covered, c.who, 0)
    base = np.where((who >= c.ends)[..., None], pal[rng.integers(2, 5, 200)][who % 200], pal[rng.integers(0, 3, 200)][who % 200])
    nep = field(c.shape, 26, 14, 5)
    hue = field(c.shape, 60, 60, 6)
    fl = np.stack([rgb(h) for h in ("#b0472c", "#c99a3a", "#4e6f86", "#d8cdb5")])[np.clip(((hue + 2) * 1.0).astype(int), 0, 3)]
    base = mixc(base, fl, np.clip((nep - 1.9) * 3, 0, 1) * .85)
    t = base * t[..., None]
    return finish(c, c.z, woolly(c, t, 16000, (.002, .006), light=.30, strength=(.15, .5)), .9, shade=((1.0, .9),))


def houndstooth_wool():
    c = weave(Cloth(2048, .0512, seed=15), 64, 64, TWILL, rw=.53, rf=.53, amp=.45, flat=.75, slub=.06, wander=.1)
    t = c.yarn(.0025, 2, vary=.05, colour=.2)
    who = np.where(c.covered, c.who, 0)
    k = np.where(who >= c.ends, who - c.ends, who) % 8 < 4
    t = np.where(k[..., None], rgb("#1d1c1d"), rgb("#e9e4d9")) * t[..., None]
    return finish(c, c.z, woolly(c, t, 9000, (.0015, .004), strength=(.1, .4)), .88, shade=((1.0, .9),))


def seersucker():
    c = weave(Cloth(2048, .048, seed=16), 192, 168, PLAIN, rw=.5, rf=.5, amp=.4, flat=.7, slub=.06)
    t = c.yarn(.0009, 0, vary=.05, colour=.12)
    x, y = c.xy()
    p = .008
    b = smooth((np.abs((x / p) % 1 - .5) - .25) * 14 + .5)
    who = np.where(c.covered, c.who, 0)
    blue = (who < c.ends) & ((((who + .5) / c.ends * c.size / p) % 1 - .5) ** 2 < .0625)
    t = np.where(blue[..., None], rgb("#5d86b8"), rgb("#f1f1ee")) * t[..., None]
    pk = field(c.shape, 150, 62, 3, 0) * .55 + field(c.shape, 70, 40, 4, 0) * .3
    return finish(c, c.z + .00042 * pk * b, t * (1 + .10 * np.clip(pk, -1.5, 1.5) * b)[..., None], .8, shade=((1.0, .8), (.0008, .5)))


def ripstop():
    n = 200
    c = Cloth(2048, .020, seed=17)
    weave(c, n, n, PLAIN, rw=.55, rf=.55, amp=.4, flat=.55, slub=.01, wander=.05, jitter=.02)
    t = c.yarn(.0005, 0, vary=.02, colour=.10)
    x, y = c.xy()
    g = np.maximum(np.exp(-(((x / .005) % 1 - .5) * .005 / .00017) ** 4), np.exp(-(((y / .005) % 1 - .5) * .005 / .00017) ** 4))
    return finish(c, c.z * (1 + .8 * g) + g * .00011 + .00002 * rough_field(c.shape, 900, 200, 2), t * .5 * (1 + .10 * g), .5 - .06 * g, shade=((1.0, .7), (.0002, .4)))


def canvas():
    c = weave(Cloth(2048, .048, seed=18), 88, 84, PLAIN, rw=.53, rf=.53, amp=.55, flat=.8, slub=.10, wander=.12)
    return finish(c, c.z, woolly(c, c.yarn(.0018, 2, vary=.07, colour=.2) * .45, 2500, (.0008, .003)), .88, shade=((1.0, 1.0),))


def cordura():
    c = weave(Cloth(2048, .040, seed=19), 80, 80, BASKET, rw=.55, rf=.55, amp=.45, flat=.7, slub=.02, wander=.06)
    return finish(c, c.z, c.yarn(.004, 0, vary=.02, colour=.22, fibre=.16) * .4, .6, shade=((1.0, 1.1),))


def webbing():
    c = weave(Cloth(2048, .040, seed=20), 72, 26, PLAIN, rw=.66, rf=.42, amp=.85, flat=.8, slub=.01, wander=.05, jitter=.02)
    return finish(c, c.z, c.yarn(.006, 0, vary=.02, colour=.24, fibre=.18) * .4, .52, shade=((1.0, 1.2),))


def straw():
    c = weave(Cloth(2048, .084, seed=21), 24, 24, TWILL, rw=.47, rf=.47, amp=.22, flat=.16, slub=.05, wander=.08)
    t = c.yarn(.5, 0, vary=.13, colour=.22, fibre=.05, fine=.0002, long=.01, counter=0)
    split = np.clip(np.abs(field(c.shape, 300, 3, 5)) - 2.2, 0, 1)
    return finish(c, c.z, t[..., None] * rgb("#d9b777") * np.array([1.0, .97, .9]) * (1 - .4 * split)[..., None], .55, shade=((.0005, 1.0), (.0015, .6)))


def gauze():
    c = weave(Cloth(2048, .040, seed=22), 38, 36, PLAIN, rw=.20, rf=.20, amp=.6, flat=.8, slub=.18, wander=.7)
    t = c.yarn(.002, 0, vary=.04, colour=.15) * .75
    f = c.hairs(1500, (.001, .005), .00002)
    return finish(c, np.where(c.covered, c.z, 0), t, .9, alpha=np.maximum(c.covered, f * .5), shade=((1.0, .6),), deep=.0004)


def organza():
    c = weave(Cloth(2048, .020, seed=23), 100, 100, PLAIN, rw=.18, rf=.18, amp=.4, flat=.9, slub=.02, wander=.12)
    return finish(c, np.where(c.covered, c.z, 0), c.yarn(.001, 0, vary=.02, colour=.08) * .7, .38, alpha=c.covered, shade=((1.0, .3),), deep=.0001)


def chiffon():
    c = weave(Cloth(2048, .020, seed=24), 96, 92, PLAIN, rw=.27, rf=.27, amp=.5, flat=.9, slub=.04, wander=.22, jitter=.05)
    h = np.where(c.covered, c.z, 0) + .00006 * field(c.shape, 160, 90, 4)
    return finish(c, h, c.yarn(.0006, 2, vary=.02, colour=.08) * .65, .62, alpha=c.covered, shade=((1.0, .3),), deep=.0001)


def surgical():
    c = Cloth(2048, .024, seed=25)
    a = c.hairs(9000, (.004, .014), .00002, .5, strength=(.5, 1))
    b = c.hairs(6000, (.003, .010), .000018, .7, strength=(.4, 1))
    x, y = c.xy()
    d = np.full(c.shape, 1.0, np.float32)
    for o in (0, .5):
        d = np.minimum(d, np.hypot((((x / .0012 + o) % 1) - .5) * .0012 / 1.5, (((y / .0016 + o) % 1) - .5) * .0016))
    p = np.clip((.00028 - d) / .00005, 0, 1)
    h = blur(np.maximum(a, b), .8) * .00004 * (1 - p) - p * .00005 + .00003 * field(c.shape, 200, seed=3)
    t = .42 + .24 * np.maximum(a, .7 * b) * (1 - p) + .05 * p + .02 * field(c.shape, 90, seed=8)
    return finish(c, h, t, .78 - .2 * p, shade=((.0001, .5),))


# ---------------------------------------------------------------- open work
def net_lines(c, cell, tall, half, sag=0.0, straight=0.0):
    """Threads of a diamond or six-sided net: neighbours meet at the knots."""
    n, m = round(c.size / cell), round(c.tall / tall)
    out = []
    t = np.linspace(0, m, m * 24 + 1)
    w = np.abs((t % 1) - .5) * 2  # 1 at whole numbers, 0 between
    if straight:
        w = np.clip((w - straight / 2) / (1 - straight), 0, 1)
    w = w * w * (3 - 2 * w) * sag + w * (1 - sag)
    for k in range(n):
        for s in (-1, 1):
            x = (k + .5) * cell + s * (cell / 2 - half) * (1 - w) if True else 0
            out.append(np.stack([x, t * tall, .35 * half * np.sin(t * np.pi * 2 + k * s)], -1))
    return out


def fishnet():
    c = Cloth(1536, .040, seed=31)
    c.lay(net_lines(c, .010, .010, .00042, .25), .00042, flat=.85)
    t = c.yarn(.0016, 2, vary=.02, colour=.2) * .4
    for ox, oy in ((0, .5), (.5, 0)):
        c.stamp([((i + ox) * .010, (j + oy) * .010) for i in range(4) for j in range(4)], (.0012, .0012), lambda u, v, k: ((u / .00095) ** 2 + (v / .00115) ** 2 < 1, .0003 + .0006 * np.sqrt(np.maximum(1 - (u / .00095) ** 2 - (v / .00115) ** 2, 0))))
    knot = field(c.shape, 14, 5, 3, 35)
    h = c.z + .00005 * knot
    return finish(c, np.where(c.covered, h, 0), np.where(c.covered, t, .4), .6, alpha=c.covered, shade=((1.0, .7),), deep=.0005)


def tulle():
    c = Cloth(2048, .024, seed=32)
    c.lay(net_lines(c, .0012, .0012, .00006, .1, .35), .00005, flat=.9)
    return finish(c, np.where(c.covered, c.z, 0), c.yarn(.0008, 0, vary=.02, colour=.1) * .6, .55, alpha=c.covered, shade=((1.0, .2),), deep=.0001)


def fringe():
    """Twisted silk threads that hang side by side, with gaps between them (dresses of the twenties, shawls)."""
    c = Cloth(2048, .0288, .048, seed=44)
    n, m = 12, 40
    y = np.linspace(0, c.tall, m + 1)
    turn = 2 * np.pi * y / c.tall
    lines = []
    for k in range(n):
        a, b, p, q = c.rng.uniform(.00012, .00034), c.rng.uniform(.00005, .00016), *c.rng.uniform(0, 6.3, 2)
        x = (k + .5) * c.size / n + a * np.sin(turn + p) + b * np.sin(2 * turn + q)
        lines.append(np.stack([x, y, .0002 * np.sin(turn + q)], 1))
    c.lay(lines, [float(r) for r in c.rng.uniform(.00080, .00098, n)], flat=.85)
    t = c.yarn(.0024, 2, groove=.30, vary=.10, colour=.18)
    return finish(c, np.where(c.covered, c.z, 0), np.where(c.covered, t, .4), .50, alpha=c.covered, shade=((1.0, .9),), deep=.0006)


def fringe_suede():
    """Strips cut into suede with scissors: flat, dull, five millimetres wide."""
    c = Cloth(2048, .0288, .048, seed=45)
    n, y = 6, np.linspace(0, .048, 33)
    turn = 2 * np.pi * y / c.tall
    c.lay([np.stack([(k + .5) * c.size / n + .00022 * np.sin(turn + p) + .00010 * np.sin(2 * turn + q), y, .0003 * np.sin(turn + q)], 1) for k, (p, q) in enumerate(c.rng.uniform(0, 6.3, (n, 2)))], .0021, flat=.22)
    nap = field(c.shape, 26, 9, 5, 12)
    return finish(c, np.where(c.covered, c.z + .00003 * nap, 0), np.where(c.covered, .42 + .035 * nap + .03 * field(c.shape, 260, seed=6), .3), .93, alpha=c.covered, shade=((.0008, .8),), deep=.0006)


def _wrap_fill(shape, polys, thick=0, closed=True):
    """Polygons in tile units (0..1, y down) drawn with repeats. thick > 0: outline in pixels."""
    H, W = shape
    im = np.zeros(shape, np.uint8)
    for p in polys:
        p = np.asarray(p, float)
        for dx in (-1, 0, 1):
            for dy in (-1, 0, 1):
                q = (p + [dx, dy]) * [W, H]
                if q[:, 0].max() < -20 or q[:, 1].max() < -20 or q[:, 0].min() > W + 20 or q[:, 1].min() > H + 20:
                    continue
                q = np.round(q * 16).astype(np.int32)
                if thick:
                    cv2.polylines(im, [q], closed, 255, int(thick), cv2.LINE_AA, 4)
                else:
                    cv2.fillPoly(im, [q], 255, cv2.LINE_AA, 4)
    return im


def wrap_distance(mask):
    """Distance in pixels inside a mask that repeats."""
    k = min(256, mask.shape[0] // 2, mask.shape[1] // 2)
    p = np.pad((mask > 127).astype(np.uint8), k, mode="wrap")
    return cv2.distanceTransform(p, cv2.DIST_L2, 5)[k:-k, k:-k].astype(np.float32)


def flower(cx, cy, r, petals=5, depth=.35, turn=0.0, n=140, notch=.0):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    q = np.abs(np.cos(petals / 2 * (a - turn)))
    rr = r * (1 - depth + depth * q ** .55 - notch * np.exp(-((1 - q) * 0 + (np.abs(np.sin(petals / 2 * (a - turn))) / .16)) ** 2))
    return np.stack([cx + rr * np.cos(a), cy + rr * np.sin(a)], -1)


def leaf(x, y, a, length, width, bend=.15, n=30):
    t = np.linspace(0, 1, n)
    w = width * np.sin(np.pi * t ** .8) ** .9
    mx, my = length * t, bend * length * np.sin(np.pi * t)
    p = np.concatenate([np.stack([mx, my + w], -1), np.stack([mx, my - w], -1)[::-1]])
    ca, sa = np.cos(a), np.sin(a)
    return np.stack([x + p[:, 0] * ca - p[:, 1] * sa, y + p[:, 0] * sa + p[:, 1] * ca], -1), np.stack([x + mx * ca - my * sa, y + mx * sa + my * ca], -1)


def lace(c, fills, cords, cell, cord=.00055, thread=.00006, fine=(.00042, .00042), veins=()):
    """Net ground, patterned areas filled with a tighter net and outlined by a thicker thread."""
    ground = Cloth(c.W // c.ss, c.size, c.tall, c.ss, c.seed + 1)
    n = max(4, round(c.size / cell))
    ground.lay(net_lines(ground, c.size / n, c.tall / max(4, round(c.tall / cell)), thread * 1.2, .1, .35), thread, flat=.9)
    tone = ground.yarn(.0008, 0, vary=.02, colour=.1)
    h, a = np.where(ground.covered, ground.z, -.0002), ground.covered.astype(np.float32)
    F = _wrap_fill(c.shape, fills)
    inside = np.clip(blur(F.astype(np.float32) / 255, 1), 0, 1)
    x, y = c.xy()
    u, v = np.abs((x / fine[0]) % 1 - .5) * 2, np.abs(((y / fine[1]) + .5 * np.floor(x / fine[0])) % 1 - .5) * 2
    dense = np.clip((np.maximum(u, v) - .34) * 6, 0, 1)
    dn = .00016 * np.maximum(u, v)
    a = np.maximum(a * (1 - inside), inside * np.maximum(dense, .15))
    h = np.where(inside > .5, dn, h)
    tone = np.where(inside > .5, .9 + .12 * dense, tone)
    w = int(max(1, round(cord / c.px)))
    O = np.maximum(_wrap_fill(c.shape, fills, w), _wrap_fill(c.shape, cords, w, False)) if cords else _wrap_fill(c.shape, fills, w)
    if len(veins):
        O = np.maximum(O, _wrap_fill(c.shape, veins, max(1, w // 2), False))
    d = wrap_distance(O) * c.px
    twist = np.sin((x + y) / .00042 * 2 * np.pi + 2 * field(c.shape, 60, seed=4))
    rope = .00030 * np.sqrt(np.clip(1 - (1 - np.clip(d / (cord / 2), 0, 1)) ** 2, 0, 1)) + .00003 * twist
    on = O / 255.0
    a = np.maximum(a, on)
    h = np.where(on > .5, .00010 + rope, h)
    tone = np.where(on > .5, 1.05 + .06 * twist, tone)
    c.radius = .0002
    return finish(c, h.astype(np.float32), tone * .62, .62, alpha=a, shade=((.0002, .7),), deep=.0003)


def lace_floral():
    c = Cloth(2048, .100, seed=33)
    F, C, vein = [], [], []
    for cx, cy, r, t in ((.25, .25, .115, 0), (.75, .75, .115, .4), (.75, .22, .062, .2), (.25, .73, .062, .9)):
        F.append(flower(cx, cy, r, 5 if r > .1 else 6, .42, t))
        F.append(flower(cx, cy, r * .28, 6, .2, t))
        for k in range(5 if r > .1 else 6):
            a = t + (k * 2) * np.pi / (5 if r > .1 else 6)
            for s in (-.16, 0, .16):
                vein.append(np.stack([cx + np.cos(a + s * np.linspace(.4, 1, 8)) * r * np.linspace(.33, .8 - abs(s), 8), cy + np.sin(a + s * np.linspace(.4, 1, 8)) * r * np.linspace(.33, .8 - abs(s), 8)], -1))
    for cx, cy, r in ((.50, .08, .030), (.02, .50, .034), (.52, .50, .036), (.98, .96, .028), (.08, .93, .024), (.45, .72, .024), (.93, .45, .024), (.55, .28, .022)):  # small blossoms between the roses
        F.append(flower(cx, cy, r, 5, .40, cx * 9)), F.append(flower(cx, cy, r * .30, 6, .2, 0))
        for k in range(3):
            p, m = leaf(cx, cy, cx * 7 + k * 2.1, r * 2.3, r * .42, .18)
            F.append(p), vein.append(m)
    for cx, cy, a0 in ((.25, .25, .6), (.75, .75, .6), (.25, .25, 3.7), (.75, .75, 3.7), (.25, .25, 5.3), (.75, .75, 2.2)):
        t = np.linspace(0, 1, 40)
        x, y = cx + np.cos(a0) * (.12 + .30 * t) + .05 * np.sin(5 * t), cy + np.sin(a0) * (.12 + .30 * t) + .06 * np.sin(4 * t + 1)
        C.append(np.stack([x, y], -1))
        for k in range(4, 38, 7):
            for s in (1, -1):
                p, m = leaf(x[k], y[k], a0 + s * .95 + .3 * np.sin(k), .060, .014, .15 * s)
                F.append(p), vein.append(m)
    return lace(c, F, C, .0018, veins=vein)


def lace_chantilly():
    c = Cloth(2048, .120, seed=34)
    F, C, V = [], [], []
    for cx, cy, s in ((.25, .32, 1), (.75, .82, -1)):
        t = np.linspace(0, 1, 60)
        x, y = cx + s * (.10 * np.sin(t * 5.2)) * (1 - .3 * t), cy + .30 - .56 * t
        C.append(np.stack([x, y], -1))
        for k in range(5, 56, 6):
            q = 1 if (k // 6) % 2 else -1
            p, m = leaf(x[k], y[k], -np.pi / 2 + q * 1.0, .052, .011, .2 * q)
            F.append(p), V.append(m)
        F.append(flower(x[-1], y[-1], .055, 7, .35, .3)), F.append(flower(x[-1], y[-1], .018, 6, .2))
        F.append(flower(cx + s * .16, cy + .02, .034, 5, .4, .8)), F.append(flower(cx - s * .17, cy - .12, .028, 5, .4, .2))
    F += [flower((i + .5 * (j % 2)) / 12 + .02, (j + .5) / 12, .0062, 5, 0) for i in range(12) for j in range(12)]
    return lace(c, F, C, .0013, cord=.00042, thread=.00004, veins=V)


def lace_geometric():
    c = Cloth(1536, .048, seed=35)
    x, y = c.xy()
    p = .024
    d = np.full(c.shape, 9.0, np.float32)
    ring = lambda u, v, r: np.abs(np.hypot(u, v) - r)
    for ox, oy in ((0, 0), (.5, .5)):
        u, v = ((x / p + ox) % 1 - .5) * p, ((y / p + oy) % 1 - .5) * p
        a, r = np.arctan2(v, u), np.hypot(u, v)
        d = np.minimum(d, ring(u, v, .0079) - .00025)
        d = np.minimum(d, ring(u, v, .0021))
        k = np.abs((a / (2 * np.pi) * 12) % 1 - .5) / 12 * 2 * np.pi * r
        d = np.minimum(d, np.where((r > .0021) & (r < .0079), k, 9))
        pet = np.abs(r - (.0050 + .0014 * np.cos(12 * a)))
        d = np.minimum(d, pet)
    for ox, oy in ((.5, 0), (0, .5)):
        u, v = ((x / p + ox) % 1 - .5) * p, ((y / p + oy) % 1 - .5) * p
        d = np.minimum(d, ring(u, v, .0036)), 
        d = np.minimum(d[0], np.where(np.hypot(u, v) < .0036, np.minimum(np.abs(u), np.abs(v)), 9))
    r = .00048 * (1 + .10 * field(c.shape, 18, seed=2))
    q = np.clip(1 - (d / r) ** 2, 0, 1)
    wrapd = np.sin((x * .8 + y * 1.3) / .00036 * 2 * np.pi + field(c.shape, 40, seed=3))
    h = .00045 * np.sqrt(q) + .00004 * wrapd * (q > 0)
    c.radius = .0004
    return finish(c, h, (.85 + .1 * wrapd) * .62, .66, alpha=d < r, shade=((1.0, .7),), deep=.0004)


# ---------------------------------------------------------------- shiny things
def voronoi(c, count, seed=0, jitter=None):
    """Nearest cell of every pixel (at a quarter of the work: half size), distance to it and to the next one, in metres."""
    rng = np.random.default_rng(seed)
    P = rng.random((count, 2)) * [c.size, c.tall]
    t = cKDTree(P, boxsize=[c.size, c.tall])
    x, y = c.xy()
    d, i = t.query(np.stack([x.ravel(), y.ravel()], -1).astype(np.float64) % [c.size - 1e-9, c.tall - 1e-9], k=2, workers=4)
    return i[:, 0].reshape(c.shape), d[:, 0].reshape(c.shape).astype(np.float32), d[:, 1].reshape(c.shape).astype(np.float32), P


def sequins():
    """Every sequin hangs at an angle of its own: a few throw the light at the eye, the others stay dark. All tilted alike they are fish scales."""
    c = Cloth(2048, .088, .0896, seed=41)
    nx, ny, r = 20, 28, .0027
    pos = [((i + .5 * (j % 2) + .5) * c.size / nx + c.rng.normal(0, .00016), (j + .5) * c.tall / ny + c.rng.normal(0, .00014)) for j in range(ny) for i in range(nx)]
    T = c.rng.normal(0, .15, (len(pos), 2)) * np.where(c.rng.random(len(pos)) < .16, 2.0, 1.0)[:, None]

    def disc(u, v, k):
        d = np.hypot(u, v)
        return (d < r) & (np.hypot(u, v + r * .72) > .00032), .00050 * v / r + T[k, 0] * u + T[k, 1] * v + .00010 * (d / r) ** 6 - .00010 * np.exp(-((d - r * .45) / .0002) ** 2)

    c.stamp(pos, (r, r), disc)
    m = c.covered
    d = np.hypot(c.across, c.along)
    n = len(pos)
    who = np.where(m, c.who, 0)
    t = np.clip(np.exp(c.rng.normal(-.06, .34, n)), .35, 1.32)[who] * (.90 + .10 * smooth((r - d) / .0002))
    dull = c.rng.uniform(.10, .24, n)[who]
    scratch = np.abs(field(c.shape, 60, 2, 6, 25))
    gap = ~m
    return finish(c, np.where(m, c.z, -.0006).astype(np.float32), np.where(gap, .18, t * .75), np.where(gap, .8, dull + .05 * np.clip(scratch - 1.2, 0, 1)), metal=np.where(gap, 0, 1.0), shade=((.0005, .7),), slope_limit=1.2)


def lame():
    c = weave(Cloth(2048, .024, seed=42), 80, 80, PLAIN, rw=.54, rf=.54, amp=.4, flat=.6, slub=.01, wander=.08)
    t = c.yarn(.0012, 0, vary=.03, colour=.1)
    i, d1, d2, P = voronoi(c, 11000, 3)
    N = c.rng.normal(0, .24, (len(P), 2)).astype(np.float32)
    x, y = c.xy()
    u, v = (x - P[i, 0] + c.size / 2) % c.size - c.size / 2, (y - P[i, 1] + c.tall / 2) % c.tall - c.tall / 2
    h = c.z * .35 + (N[i, 0] * u + N[i, 1] * v).astype(np.float32)
    b = (1 + .22 * c.rng.standard_normal(len(P)))[i]
    return finish(c, h, np.clip(t * b, .1, 2) * .62, .20 + .12 * (d2 - d1 < .00003), metal=1.0, shade=((.0002, .5),), slope_limit=.8)


def holo_foil():
    c = Cloth(1024, .20, seed=43)
    a, b = field(c.shape, 260, seed=1), field(c.shape, 120, seed=2)
    h = .0010 * a + .00035 * np.abs(b) + .00010 * field(c.shape, 40, 12, 3, 20)
    x, y = c.xy()
    hue = (x / .10 + y / .20 + .28 * a + .12 * b) % 1.0
    lut = np.array([colorsys.hsv_to_rgb(k / 256, .42, .95) for k in range(256)], np.float32) ** 2.0
    lut = np.stack([cv2.GaussianBlur(np.tile(lut[:, i], 3)[None], (0, 0), 6)[0][256:512] for i in range(3)], -1)
    return finish(c, h, lut[(hue * 255.99).astype(int)] * .9, .13, metal=1.0, shade=((.002, .2),))


def snap(x):
    """0 in the middle of each unit, .5 at its edges."""
    return np.abs(x - np.round(x))


def puff(c, lines, height, soft, gather, gather_len, crumple=0.0, power=.6):
    """Padding between seams. lines: list of (distance to the seam (m), position along the seam (m))."""
    d = np.min([q[0] for q in lines], 0)
    h = height * (1 - np.exp(-(d / soft) ** (power * 1.6))) ** power
    for k, (q, l) in enumerate(lines):  # little folds where the seam pulls the cloth in
        n = field(c.shape, 9000 * 0 + soft * 1.3 / c.px, gather_len / c.px, 20 + k, l)
        h = h + gather * n * np.exp(-q / (soft * .9)) * np.clip(q / .0015, 0, 1)
    if crumple:
        a, b = field(c.shape, .030 / c.px, .012 / c.px, 31, 20), field(c.shape, .018 / c.px, .008 / c.px, 32, -35)
        h = h + crumple * (np.abs(a) * .7 + np.abs(b) * .4) * np.clip(d / soft, 0, 1)
    return d, h


def seam_thread(c, d, along, h, tone, pitch=.0030, width=.00042):
    on = np.clip((width - d) / (c.px * 1.5), 0, 1) * np.clip((.34 - np.abs((along / pitch) % 1 - .5)) * pitch / (c.px * 1.5) * 1.0 + .5, 0, 1)
    return h + on * .00045, tone * (1 + .25 * on), on


def quilted_diamond():
    c = Cloth(2048, .1697, seed=51)
    x, y = c.xy()
    p = c.size / 3 / np.sqrt(2)
    a, b = (x + y) / np.sqrt(2), (x - y) / np.sqrt(2)
    d1, d2 = snap(a / p) * p, snap(b / p) * p
    d, h = puff(c, [(d1, 45), (d2, -45)], .0052, .009, .00022, .0035, .0004)
    h, t, on = seam_thread(c, np.minimum(d1, d2), np.where(d1 < d2, b, a), h, np.full(c.shape, .5, np.float32))
    w = field(c.shape, 5, 1.5, 7, 0) + field(c.shape, 1.5, 5, 8, 0)
    return finish(c, h + .000012 * w, t * (1 + .02 * w), .5, shade=((.002, .5), (.006, .35)))


def puffer():
    c = Cloth(2048, .240, seed=52)
    x, y = c.xy()
    p = .060
    d1 = snap(y / p) * p
    d, h = puff(c, [(d1, 90)], .0135, .016, .0011, .0075, .0006, .55)
    h, t, on = seam_thread(c, d1, x, h, np.full(c.shape, .5, np.float32))
    w = field(c.shape, 5, 1.5, 7, 0) + field(c.shape, 1.5, 5, 8, 0)
    return finish(c, h + .00001 * w, t * (1 + .015 * w), .42, shade=((.003, .5), (.012, .35)))


def quilted_onion():
    c = Cloth(2048, .140, seed=53)
    x, y = c.xy()
    p, A = .035, .0135
    s = np.sin(2 * np.pi * x / .070)
    ds = np.cos(2 * np.pi * x / .070) * 2 * np.pi / .070 * A
    k = np.round(y / p)
    best = np.full(c.shape, 9.0, np.float32)
    for q in (-1, 0, 1):
        yk = (k + q) * p + np.where((k + q) % 2 == 0, A, -A) * s
        best = np.minimum(best, np.abs(y - yk) / np.sqrt(1 + ds * ds))
    d, h = puff(c, [(best, 90)], .0046, .0085, .00030, .0040, .0003)
    h, t, on = seam_thread(c, best, x * 1.35, h, np.full(c.shape, .5, np.float32))
    w = field(c.shape, 5, 1.5, 7, 0) + field(c.shape, 1.5, 5, 8, 0)
    return finish(c, h + .000012 * w, t * (1 + .02 * w), .5, shade=((.002, .5), (.006, .35)))


# ---------------------------------------------------------------- leather, skins, fur
def scanned(c, id):
    """A scan of this library as a base: colour ratio, height and roughness, stretched over the whole tile."""
    rd = lambda n: cv2.imread(str(FAB / id / n), cv2.IMREAD_UNCHANGED)
    a = (rd("albedo.jpg")[..., ::-1] / 255.0).astype(np.float32) ** 2.2
    n = rd("normal.jpg")[..., ::-1].astype(np.float32) / 127.5 - 1
    up = lambda q: cv2.resize(q, (c.W, c.H), interpolation=cv2.INTER_CUBIC)
    h = integrate(-n[..., :2] / np.maximum(n[..., 2:], .2), c.size / n.shape[1])
    return up(a / a.mean((0, 1))), up(h), up(rd("rough.jpg").astype(np.float32) / 255)


def integrate(slope, px):
    """Height (metres) of a repeating surface from its slopes. slope (H, W, 2): dh/dx, dh/dy with y upwards."""
    H, W = slope.shape[:2]
    fx, fy = np.fft.rfftfreq(W)[None] * 2 * np.pi, np.fft.fftfreq(H)[:, None] * 2 * np.pi
    p, q = np.fft.rfft2(slope[..., 0]), np.fft.rfft2(-slope[..., 1])
    k = fx * fx + fy * fy
    k[0, 0] = 1
    z = (-1j * fx * p - 1j * fy * q) / k
    z[0, 0] = 0
    return (np.fft.irfft2(z, (H, W)) * px).astype(np.float32)


def padded_leather():
    c = Cloth(2048, .2546, seed=54)
    x, y = c.xy()
    p = c.size / 4 / np.sqrt(2)
    a, b = (x + y) / np.sqrt(2), (x - y) / np.sqrt(2)
    d1, d2 = snap(a / p) * p, snap(b / p) * p
    d, h = puff(c, [(d1, 45), (d2, -45)], .0075, .013, .00020, .0045, 0)
    col, lh, r = scanned(c, "leather")
    h, t, on = seam_thread(c, np.minimum(d1, d2), np.where(d1 < d2, b, a), h, np.full(c.shape, .4, np.float32), .0045, .0006)
    return finish(c, h + lh, t[..., None] * np.clip(col, .3, 2), r * (1 + .15 * np.exp(-d / .004)), shade=((.002, .5), (.008, .4)))


def embossed_leather():
    c = Cloth(2048, .160, seed=55)
    F, L = [], []
    t = np.linspace(0, 1, 90)
    for cx, cy, s, turn in ((.25, .25, 1, 0), (.75, .75, 1, 0), (.75, .25, -1, np.pi), (.25, .75, -1, np.pi)):
        a = turn + s * (t * 2 * np.pi * 1.35)
        r = .235 * (1 - t) ** .85 + .012
        x, y = cx + r * np.cos(a), cy + r * np.sin(a) * s
        w = .016 * (1 - t * .75)
        nx, ny = np.gradient(y), -np.gradient(x)
        q = np.hypot(nx, ny) + 1e-9
        F.append(np.concatenate([np.stack([x + nx / q * w, y + ny / q * w], -1), np.stack([x - nx / q * w, y - ny / q * w], -1)[::-1]]))
        for k in range(4, 74, 9):
            an = np.arctan2(ny[k], nx[k])
            for m, ln in ((0, .072), (np.pi, .040)):
                l, mid = leaf(x[k], y[k], an + m + .75 * s * (1 if m == 0 else -1), ln * (1 - .45 * t[k]), ln * .23, .28 * s)
                F.append(l), L.append(mid)
        F.append(flower(cx, cy, .036, 6, .35, turn))
    M = _wrap_fill(c.shape, F)
    d = wrap_distance(M) * c.px
    edge = wrap_distance(_wrap_fill(c.shape, F, 3)) * c.px
    h = .00095 * smooth(d / .0011) + .00025 * smooth(d / .004) - .00035 * np.clip(edge / .0003, 0, 1)
    v = _wrap_fill(c.shape, L, 5, False) / 255.0
    h = h - .0003 * blur(v, 2)
    i, d1, d2, P = voronoi(c, 26000, 5)
    out = d <= 0
    h = np.where(out, h - .00022 * np.exp(-(d1 / .00030) ** 2), h)
    col, lh, r = scanned(c, "leather_grain")
    tone = np.where(out, .20, .36) * (1 + .1 * smooth(d / .003)) * (1 - .25 * v)
    return finish(c, blur(h.astype(np.float32), 1.5) + lh * .5, tone[..., None] * np.clip(col, .5, 1.6) * np.array([1.08, .98, .9]), np.where(out, .62, .42), shade=((.0006, .7), (.002, .4)))


def snakeskin():
    c = Cloth(2048, .096, seed=56)
    nx, ny = 14, 22
    sx, sy = c.size / nx, c.tall / ny
    pos = [((i + .5 * (j % 2) + .5) * sx, (j + .5) * sy) for j in range(ny) for i in range(nx)]
    a, b = sx * .53, sy * 1.12

    def scale(u, v, k):
        e = (np.abs(u) / a) ** 1.7 + (np.abs(v) / b) ** 1.55
        return e < 1, .00062 * np.sqrt(np.clip(1 - e, 0, 1)) + .00020 * v / b + .00010 * np.exp(-(u / .00035) ** 2) * np.clip(1 - e, 0, 1)

    c.stamp(pos, (a, b), scale)
    m = c.covered
    P = np.array(pos)
    f = field((c.H, c.W), 520, 380, 9)[(P[:, 1] / c.px).astype(int) % c.H, (P[:, 0] / c.px).astype(int) % c.W]
    g = field((c.H, c.W), 170, 170, 10)[(P[:, 1] / c.px).astype(int) % c.H, (P[:, 0] / c.px).astype(int) % c.W]
    pal = np.where((f > .35)[:, None], rgb("#4a3524"), np.where((f > -.05)[:, None], rgb("#1f1712"), np.where((g > .9)[:, None], rgb("#7d6243"), rgb("#c9b48c"))))
    pal = pal * (1 + .10 * c.rng.standard_normal((len(P), 1)))
    e = np.clip((np.abs(c.across) / a) ** 1.7 + (np.abs(c.along) / b) ** 1.55, 0, 1)
    t = pal[np.where(m, c.who, 0)] * (1.12 - .45 * e ** 3)[..., None] * (1 + .06 * field(c.shape, 14, 3, 3, 90))[..., None]
    return finish(c, np.where(m, c.z, -.0002).astype(np.float32), np.where(m[..., None], t, .03), np.where(m, .34 + .2 * e, .7), shade=((.0004, .8),))


def fur(c, count, length, radius, lean, clump, clumps, seed, tone=(.22, .78), curl=.25, points=9):
    """Hair lying down the cloth in tufts."""
    rng = np.random.default_rng(seed)
    root = rng.random((count, 2)) * [c.size, c.tall]
    ln = rng.uniform(*length, count)
    C = rng.random((clumps, 2)) * [c.size, c.tall]
    _, i = cKDTree(C, boxsize=[c.size, c.tall]).query(root, workers=4)
    to = (C[i] - root + [c.size / 2, c.tall / 2]) % [c.size, c.tall] - [c.size / 2, c.tall / 2]
    ang = np.pi / 2 + (rng.normal(0, .30, clumps)[i] + rng.normal(0, .16, count))
    t = np.linspace(0, 1, points)
    bend = rng.normal(0, curl, clumps)[i][:, None] + rng.normal(0, curl * .5, (count, 1))
    a = ang[:, None] + bend * t[None] * 1.6
    step = np.stack([np.cos(a), np.sin(a)], -1) * (ln / (points - 1))[:, None, None]
    P = root[:, None] + np.cumsum(step, 1) + to[:, None] * (clump * t ** 1.3)[None, :, None]
    lift = rng.random((count, 1)) * lean
    z = lift * .55 + (lean * .75 * np.sin(np.minimum(t * 1.15, 1) * np.pi / 2))[None] * rng.uniform(.75, 1.1, (count, 1))
    R = radius * np.clip(1.15 - t ** 3, .15, 1)[None] * rng.uniform(.7, 1.2, (count, 1))
    c.lay(list(np.concatenate([P, z[..., None]], -1)), list(R), None, 1.0, [t] * count)
    m = c.covered
    v = (1 + .10 * rng.standard_normal(count))[np.where(m, c.who, 0)] * (1 + .10 * rng.standard_normal(clumps))[i][np.where(m, c.who, 0)]
    b = (tone[0] + (tone[1] - tone[0]) * c.along ** .8) * v
    c.radius = radius
    return np.where(m, c.z, 0).astype(np.float32), np.where(m, b, tone[0] * .6).astype(np.float32)


def fur_short():
    c = Cloth(2048, .070, seed=57)
    h, t = fur(c, 42000, (.007, .013), .000045, .0028, .30, 900, 3)
    return finish(c, h, t * .62, .55, shade=((.00025, .6), (.001, .5)), slope_limit=1.3)


def fur_long():
    c = Cloth(2048, .140, seed=58)
    h, t = fur(c, 46000, (.032, .055), .00007, .007, .62, 420, 4, (.14, .82), .35, 13)
    return finish(c, h, t * .62, .5, shade=((.0005, .6), (.003, .5)), slope_limit=1.3)


def feathers():
    c = Cloth(2048, .120, seed=59)
    nx, ny = 8, 9
    pos = [((i + .5 * (j % 2) + .5) * c.size / nx + c.rng.normal(0, .0009), (j + .5) * c.tall / ny + c.rng.normal(0, .0008)) for j in range(ny) for i in range(nx)]
    W, H = .0105, .0200
    tilt = c.rng.normal(0, .10, len(pos))
    split = c.rng.uniform(-.7, .9, (len(pos), 3))

    def f(u, v, k):
        ca, sa = np.cos(tilt[k]), np.sin(tilt[k])
        a, b = u * ca + v * sa, -u * sa + v * ca
        q = (b + H) / (2 * H)
        w = W * np.sqrt(np.clip(1 - np.clip((q - .55) / .45, 0, 1) ** 2.4, 0, 1)) * np.clip(q * 6, 0, 1)
        m = (np.abs(a) < w) & (q > 0) & (q < 1)
        for s in split[k]:  # barbs that came apart
            l = b - np.abs(a) * .9 - s * H
            m &= ~((np.abs(l) < .00028 * np.clip(np.abs(a) / W * 2.2 - .6, 0, 1)) & (np.sign(a) == np.sign(s)))
        return m, .0016 * (b / H) + .0008 * np.cos(np.clip(a / W, -1, 1) * 1.3)

    c.stamp(pos, (W * 1.2, H * 1.1), f)
    m = c.covered
    k = np.where(m, c.who, 0)
    ca, sa = np.cos(tilt[k]), np.sin(tilt[k])
    a, b = c.across * ca + c.along * sa, -c.across * sa + c.along * ca
    ph = (b - np.abs(a) * 1.05) / .00034 + .5 * field(c.shape, 60, seed=3)
    barb = np.abs(np.sin(np.pi * ph))
    shaft = np.exp(-(a / .00030) ** 2)
    h = np.where(m, c.z + .00006 * barb + .00035 * shaft, -.002)
    t = (.42 + .34 * barb ** .7 + .06 * field(c.shape, 30, 8, 5, 60)) * (1 + .08 * c.rng.standard_normal(len(pos)))[k] * (1 - .22 * np.clip(-b / H, 0, 1))
    return finish(c, h.astype(np.float32), np.where(m, t * (1 - shaft) + .75 * shaft, .2) * .75, .52, shade=((.0006, .6), (.002, .5)), slope_limit=1.5)


# ---------------------------------------------------------------- metal and hard things
def scratches(c, count, length, seed, width=.00004, spread=180, direction=0):
    r = np.random.default_rng(seed)
    keep, c.rng = c.rng, r
    s = c.hairs(count, length, width, .05, direction, spread, (.15, 1.0), 5)
    c.rng = keep
    return s


def scale_mail():
    c = Cloth(2048, .160, seed=61)
    nx, ny = 8, 10
    pos = [((i + .5 * (j % 2) + .5) * c.size / nx, (j + .5) * c.tall / ny) for j in range(ny) for i in range(nx)]
    W, H = .0112, .0158
    T = c.rng.normal(0, .035, (len(pos), 2))

    def f(u, v, k):
        e = np.where(v > 0, (np.abs(u) / W) ** 2.2 + (np.abs(v) / H) ** 2.2, np.maximum(np.abs(u) / W, np.abs(v) / H) ** 6)
        return e < 1, .0030 * v / H + .0016 * np.cos(np.clip(u / W, -1, 1) * 1.35) + T[k, 0] * u + T[k, 1] * v + .00035 * np.exp(-(u / .0009) ** 2) - .0003 * smooth((e - .86) / .14)

    c.stamp(pos, (W, H), f)
    m, k = c.covered, np.where(c.covered, c.who, 0)
    e = np.where(c.along > 0, (np.abs(c.across) / W) ** 2.2 + (np.abs(c.along) / H) ** 2.2, 0)
    s, n = scratches(c, 2200, (.002, .014), 5), rough_field(c.shape, 400, 6, 3)
    rust = np.clip(rough_field(c.shape, 700, 5, 8, 1.2) - 1.1, 0, 1) * .5
    t = (.50 + .035 * n + .18 * smooth((e - .80) / .2) + .10 * s) * (1 + .07 * c.rng.standard_normal(len(pos)))[k]
    col = mixc(t[..., None] * np.array([1.0, .99, .97]), rgb("#5a3520"), rust)
    return finish(c, np.where(m, c.z + .00004 * n - .00006 * s, -.003).astype(np.float32), np.where(m[..., None], col, .05), np.where(m, .34 + .05 * n + .1 * s + .3 * rust, .8), metal=np.where(m, 1 - rust, .6), shade=((.0012, .5), (.004, .4)))


def plate_steel():
    c = Cloth(2048, .30, ss=1, seed=62)
    n, s = rough_field(c.shape, 900, 4, 3), scratches(c, 2600, (.004, .05), 5, .00016)
    fine = field(c.shape, 60, 1.2, 4, 0) + field(c.shape, 60, 1.2, 6, 14)
    h = .00025 * field(c.shape, 330, seed=2) + .0000025 * fine - .000012 * s
    return finish(c, h, .56 + .015 * n + .012 * fine + .05 * s, np.clip(.24 + .05 * n + .03 * fine + .16 * s, .08, .7), metal=1.0, shade=())


def battered_steel():
    c = Cloth(2048, .30, ss=1, seed=63)
    i, d1, d2, P = voronoi(c, 240, 7)
    size = c.rng.uniform(.004, .014, 240)
    dent = -np.exp(-(d1 / size[i]) ** 2 * 1.5) * size[i] * .10 * (c.rng.random(240) < .75)[i]
    n, s, s2 = rough_field(c.shape, 700, 3, 3, 1.1), scratches(c, 5200, (.003, .05), 5, .00018), scratches(c, 260, (.01, .08), 9, .0007)
    pit = np.clip(rough_field(c.shape, 260, 3, 12, .9) - 1.35, 0, 1)
    h = dent + .0005 * field(c.shape, 200, seed=2) - .000016 * s - .0001 * s2 - .00012 * pit
    grime = np.clip(-dent / .0006 * .5 + .35 * n - .1 + pit, 0, 1)
    t = (.46 + .03 * n + .12 * s + .2 * s2) * (1 - .55 * grime)
    col = mixc(t[..., None] * np.array([1, .98, .95]), rgb("#4b2f1e"), np.clip(pit * 1.3 + grime * .15, 0, .75))
    return finish(c, h.astype(np.float32), col, np.clip(.36 + .07 * n + .22 * grime + .1 * s, .1, .9), metal=np.clip(1 - 1.2 * pit, 0, 1), shade=((.002, .3),))


def brushed_gold():
    c = Cloth(2048, .12, ss=1, seed=64)
    b = field(c.shape, 500, 1.1, 4, 0) * .7 + field(c.shape, 160, 2.5, 5, 0) * .5
    s = scratches(c, 700, (.004, .03), 5, .00008, 6, 0)
    return finish(c, .0000026 * b - .000004 * s, (.62 * (1 + .045 * b + .06 * s))[..., None] * np.array([1.25, .95, .50]), np.clip(.27 + .045 * b + .1 * s, .08, .7), metal=1.0, shade=())


def wood():
    c = Cloth(2048, .28, ss=1, seed=65)
    x, y = c.xy()
    w = field(c.shape, 900, 260, 1, 90) * .010 + field(c.shape, 420, 90, 2, 90) * .003
    r = (x + w) / (c.size / 22)
    ring = (r % 1) ** 2.2
    pore = np.clip(field(c.shape, 46, 1.6, 4, 90) - 1.15, 0, 1) * (.35 + .65 * np.exp(-(((r % 1) - .15) / .25) ** 2))
    fibre = field(c.shape, 200, 1.4, 5, 90)
    ray = np.clip(field(c.shape, 60, 6, 9, 80) - 1.6, 0, 1)
    base = mixc(np.broadcast_to(rgb("#b98a58"), c.shape + (3,)), rgb("#7f5430"), np.clip(.75 * ring + .10 * fibre + .10 * rough_field(c.shape, 900, 40, 7), 0, 1))
    base = mixc(base, rgb("#3f2817"), pore * .8)
    return finish(c, -.00010 * pore + .00001 * fibre - .00002 * ring, base * (1 + .18 * ray)[..., None], .46 + .18 * pore + .04 * fibre, shade=((.0006, .4),))


def bone():
    c = Cloth(2048, .14, ss=1, seed=66)
    n, l = rough_field(c.shape, 800, 6, 3), field(c.shape, 380, 7, 4, 90)
    crack = np.clip(field(c.shape, 300, 2.2, 5, 88) - 2.1, 0, 1)
    pore = np.clip(field(c.shape, 14, 4, 6, 90) - 2.0, 0, 1) * np.clip(field(c.shape, 300, seed=7) + .2, 0, 1)
    t = mixc(np.broadcast_to(rgb("#e6dac0"), c.shape + (3,)), rgb("#b89a6c"), np.clip(.22 + .13 * n + .10 * l, 0, 1))
    t = mixc(t, rgb("#5e4a30"), np.clip(crack + pore, 0, 1) * .75)
    return finish(c, .00016 * n + .00003 * l - .0002 * crack - .00022 * pore, t, np.clip(.46 + .06 * n + .25 * crack, .2, .9), shade=((.0008, .5),))


def bubble():
    c = Cloth(1536, .060, .0624, seed=67)
    nx, ny = 5, 6
    pos = [((i + .5 * (j % 2) + .5) * c.size / nx, (j + .5) * c.tall / ny) for j in range(ny) for i in range(nx)]
    r = .0049
    v_ = c.rng.uniform(.85, 1.1, len(pos))
    c.stamp(pos, (r, r), lambda u, v, k: (np.hypot(u, v) < r, .0034 * v_[k] * np.clip(1 - (np.hypot(u, v) / r) ** 2.6, 0, 1) ** .6))
    m = c.covered
    d = np.hypot(c.across, c.along)
    film = .00010 * field(c.shape, 70, 26, 3, 30) + .00016 * np.abs(field(c.shape, 120, seed=4))
    h = np.where(m, c.z + .00012 * field(c.shape, 50, seed=9) * (1 - (d / r) ** 4), film)
    a = np.where(m, .16 + .5 * smooth((d / r - .72) / .28) ** 2, .15)
    out = finish(c, h.astype(np.float32), .8, .10, shade=(), slope_limit=2.0)
    out["alpha"] = cv2.resize(a.astype(np.float32), out["rough"].shape[::-1], interpolation=cv2.INTER_AREA)
    return out


MADE = {
    "jersey": ("Cotton jersey", "cotton", "#c9c4ba", jersey), "lycra": ("Lycra", "lycra", "#20242c", lycra), "nylon": ("Nylon taffeta", "nylon", "#2c3440", taffeta),
    "rib_fine": ("Fine ribbed knit", "knit", "#d9d3c7", rib_fine), "rib_knit": ("Ribbed knit", "knit", "#a05237", rib_knit), "rib_wide": ("Wide ribbed knit", "knit", "#5d6670", rib_wide), "sweater_knit": ("Classic sweater knit", "knit", "#cfc4b0", stockinette), "cable_knit": ("Cable knit", "knit", "#e6dcc8", cable_knit), "fisherman_knit": ("Fisherman knit", "knit", "#2d3b50", fisherman_knit),
    "pique": ("Polo pique", "cotton", "#e9e9e6", pique), "open_knit": ("Open crochet knit", "openwork", "#e4d9c3", open_knit), "neoprene": ("Neoprene", "neoprene", "#1b1d20", neoprene), "athletic_mesh": ("Athletic mesh", "mesh", "#e8eaec", athletic_mesh),
    "oxford": ("Oxford cloth", "cotton", None, oxford), "chambray": ("Chambray", "cotton", None, chambray), "flannel": ("Brushed flannel", "flannel", "#8a8f96", flannel), "felt": ("Felt", "wool", None, felt), "tweed": ("Tweed", "wool", None, tweed), "houndstooth_wool": ("Woven houndstooth", "wool", None, houndstooth_wool), "seersucker": ("Seersucker", "cotton", None, seersucker),
    "ripstop": ("Ripstop nylon", "nylon", "#4d5a45", ripstop), "canvas": ("Canvas", "denim", "#b9a582", canvas), "cordura": ("Pack nylon", "nylon", "#2b2d2b", cordura), "webbing": ("Webbing", "nylon", "#26282a", webbing), "straw": ("Woven straw", "straw", None, straw), "gauze": ("Bandage gauze", "openwork", "#efeae0", gauze),
    "organza": ("Organza", "sheer", "#eef0f2", organza), "chiffon": ("Chiffon", "sheer", "#d9b7bf", chiffon), "tulle": ("Tulle", "sheer", "#f2f0ee", tulle), "surgical": ("Surgical paper cloth", "paper", "#8fc3d6", surgical), "fishnet": ("Fishnet", "openwork", "#141416", fishnet),
    "lace_floral": ("Rose lace", "openwork", "#f1ece2", lace_floral), "lace_chantilly": ("Chantilly lace", "openwork", "#151417", lace_chantilly), "lace_geometric": ("Ring lace", "openwork", "#efe9de", lace_geometric), "sequins": ("Sequins", "sequin", "#c9a34a", sequins), "lame": ("Glitter lame", "sequin", "#c8c9cf", lame), "holo_foil": ("Holographic foil", "foil", None, holo_foil), "fringe": ("Silk fringe", "openwork", "#c9b48a", fringe), "fringe_suede": ("Suede fringe", "openwork", "#8a5a3a", fringe_suede),
    "quilted_diamond": ("Quilted nylon, diamonds", "nylon", "#3a4236", quilted_diamond), "puffer": ("Puffer nylon", "nylon", "#20242c", puffer), "quilted_onion": ("Quilted nylon, onion", "nylon", "#6a5f45", quilted_onion), "padded_leather": ("Padded leather", "leather", "#1c1a19", padded_leather), "embossed_leather": ("Tooled leather", "leather", "#6b4226", embossed_leather),
    "snakeskin": ("Snake skin", "leather", None, snakeskin), "fur_short": ("Short fake fur", "fur", "#8d7a66", fur_short), "fur_long": ("Long fake fur", "fur", "#c9bfb2", fur_long), "feathers": ("Feathers", "feather", "#e9e6e1", feathers), "scale_mail": ("Scale mail", "metal", None, scale_mail), "plate_steel": ("Polished plate steel", "metal", None, plate_steel),
    "battered_steel": ("Battered steel", "metal", None, battered_steel), "brushed_gold": ("Brushed gold", "metal", None, brushed_gold), "wood": ("Oak wood", "wood", None, wood), "bone": ("Bone", "bone", None, bone), "bubble": ("Bubble plastic", "film", "#eef4f6", bubble),
}
