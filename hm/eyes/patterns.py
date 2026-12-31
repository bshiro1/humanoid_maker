"""Contact lenses and artificial irises: drawings made of rings, spokes and dots."""
from __future__ import annotations

import numpy as np

from . import colour

TAU = 2 * np.pi
CONTACTS = [("none", "None"), ("circle", "Circle lens (bigger iris)"), ("tint", "Coloured lens"), ("sparkle", "Doll sparkle"), ("white_out", "White-out"), ("black_out", "Black-out"), ("mesh", "White mesh"), ("wolf", "Wolf"), ("cat", "Cat slit"), ("reptile", "Reptile"),
            ("zombie", "Zombie"), ("vampire", "Vampire"), ("spiral", "Spiral"), ("hypno", "Rings"), ("flame", "Flame"), ("star", "Star"), ("crosshair", "Crosshair"), ("hearts", "Hearts"), ("rainbow", "Rainbow")]
ARTIFICIAL = [("none", "None"), ("glass", "Glass eye"), ("camera", "Camera lens"), ("steel", "Brushed steel"), ("ring_light", "Ring light"), ("circuit", "Circuit"), ("hologram", "Hologram"), ("clockwork", "Clockwork"), ("gem", "Cut gem"), ("led", "LED dots")]


def smooth(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def band(x, a, b, s=.06):
    return smooth(a - s, a + s, x) * smooth(b + s, b - s, x)


def _wob(th, seed, k=(5, 11, 23)):
    r = np.random.default_rng(seed)
    return sum(r.normal(0, 1) / (i + 1) ** .5 * np.sin(n * th + r.uniform(0, TAU)) for i, n in enumerate(k))


def _over(rgb, al, c, a):
    a = np.clip(a, 0, 1)
    n = a + al * (1 - a)
    m = np.where(n > 1e-6, a / np.maximum(n, 1e-6), 0)[..., None]
    return rgb * (1 - m) + np.asarray(c, float) * m, n


def contact(style, r, th, tint, pupil_mm=1.9):
    """Print of a contact lens. r: mm from the centre, th: angle. Returns linear rgb and opacity (0 = clear)."""
    rgb, al = np.zeros(r.shape + (3,)), np.zeros(r.shape)
    tint = np.asarray(tint, float)
    dark = np.array([.006, .005, .005])
    dots = .5 + .5 * np.sin(r * 34 + 2 * np.cos(th * 3)) * np.sin(th * 96)  # dot-matrix print
    fib = .5 + .5 * np.sin(th * 71 + 3 * np.sin(r * 2.1 + _wob(th, 3)) + 1.3 * _wob(th, 4, (31, 47)))
    hole = max(pupil_mm + .15, 2.0)
    if style == "circle":
        rgb, al = _over(rgb, al, dark, smooth(5.0, 6.2, r + .10 * _wob(th, 1, (40, 57))) * smooth(7.3, 6.8, r) * (.55 + .45 * smooth(.35, .65, dots + (r - 5.6) * .8)) * .93)
    elif style == "tint":
        rgb, al = _over(rgb, al, tint * (.35 + .9 * fib)[..., None], band(r, hole + .25 + .22 * fib, 6.15, .18) * (.62 + .25 * smooth(.3, .6, dots)))
        rgb, al = _over(rgb, al, tint * .08, band(r, 5.65, 6.75, .22) * .88)
    elif style == "sparkle":
        rgb, al = _over(rgb, al, tint * (.5 + .8 * fib)[..., None], band(r, hole + .3, 6.4, .25) * .72)
        k = np.abs((th * 12 / TAU) % 1 - .5) * 2
        rgb, al = _over(rgb, al, tint * .4 + .55, smooth(.75, 1, k) * band(r, 3.4, 5.6, .5) * .75)
        rgb, al = _over(rgb, al, dark, band(r, 6.0, 7.1, .2) * .95)
    elif style == "white_out":
        rgb, al = _over(rgb, al, (.72, .72, .70), smooth(.75, 1.0, r) * smooth(6.7, 6.4, r) * .97)
        rgb, al = _over(rgb, al, (.40, .41, .42), band(r, 6.2, 6.6, .12) * .5)
    elif style == "black_out":
        rgb, al = _over(rgb, al, dark, smooth(7.0, 6.75, r))
    elif style == "mesh":
        g = np.maximum(np.abs(np.sin(r * np.cos(th) * 7.2)), np.abs(np.sin(r * np.sin(th) * 7.2)))
        rgb, al = _over(rgb, al, (.70, .70, .69), (.25 + .75 * smooth(.80, .92, g)) * smooth(6.8, 6.5, r) * .95)
    elif style in ("wolf", "reptile", "cat"):
        base = tint if style == "cat" else np.array([.60, .33, .03]) if style == "wolf" else np.array([.32, .42, .02])
        rgb, al = _over(rgb, al, base * (.35 + 1.0 * fib * smooth(6.2, 3.0, r) + .25)[..., None], smooth(6.6, 6.3, r) * .95)
        rgb, al = _over(rgb, al, dark, smooth(5.2, 6.1, r + .12 * _wob(th, 8, (29, 43))) * smooth(6.9, 6.6, r) * .96)
        x, y = np.abs(r * np.cos(th)), np.abs(r * np.sin(th))
        slit = 1.25 if style == "cat" else .85
        d = x - slit * np.clip(1 - (y / 5.0) ** 2, 0, 1) if style != "wolf" else r - 1.7
        rgb, al = _over(rgb, al, base * [1.2, .55, .1], smooth(.9, .0, d) * .55 * (r < 5.6))
        rgb, al = _over(rgb, al, dark * .5, smooth(.07, -.05, d))
    elif style == "zombie":
        rgb, al = _over(rgb, al, (.55, .57, .50), smooth(6.9, 6.5, r) * (.86 + .08 * _wob(th, 5)))
        rgb, al = _over(rgb, al, (.16, .15, .11), smooth(.62, .98, fib) * band(r, 1.6, 6.0, .8) * .55)
        rgb, al = _over(rgb, al, (.05, .05, .045), smooth(1.35, 1.0, r + .10 * _wob(th, 6)) * .85)
    elif style == "vampire":
        rgb, al = _over(rgb, al, np.array([.50, .012, .010]) * (.35 + .95 * fib)[..., None], band(r, hole, 6.4, .2) * .95)
        rgb, al = _over(rgb, al, dark, smooth(4.6, 6.0, r + .3 * fib) * smooth(6.9, 6.6, r) * .95)
    elif style == "spiral":
        k = (th / TAU * 3 + np.log(np.maximum(r, .3)) * 1.35) % 1
        rgb, al = _over(rgb, al, (.72, .72, .70), smooth(6.8, 6.5, r) * .97)
        rgb, al = _over(rgb, al, dark, band(k, .25, .75, .04) * smooth(6.8, 6.5, r))
    elif style == "hypno":
        rgb, al = _over(rgb, al, (.72, .72, .70), smooth(6.8, 6.5, r) * .97)
        rgb, al = _over(rgb, al, tint * .6, band((r / 1.25) % 1, .28, .72, .06) * smooth(6.8, 6.5, r))
    elif style == "flame":
        f = r + 1.1 * np.abs(((th * 11 / TAU + .12 * _wob(th, 9)) % 1) - .5) * 2 + .25 * _wob(th, 10, (17, 29))
        rgb, al = _over(rgb, al, (.75, .10, .008), smooth(6.7, 6.4, r))
        rgb, al = _over(rgb, al, (.90, .50, .03), smooth(5.4, 3.6, f) * smooth(6.7, 6.4, r))
        rgb, al = _over(rgb, al, dark, smooth(6.0, 6.5, r) * smooth(6.9, 6.7, r))
        rgb, al = _over(rgb, al, dark, smooth(hole + .1, hole - .1, r))
    elif style in ("star", "hearts"):
        from . import pupil

        rgb, al = _over(rgb, al, tint * (.6 + .5 * fib)[..., None], smooth(6.6, 6.3, r) * .92)
        o = pupil.outline("star" if style == "star" else "heart", 2.6, th.ravel()).reshape(th.shape)
        rgb, al = _over(rgb, al, dark if style == "star" else (.45, .01, .03), smooth(.06, -.06, r - o))
        rgb, al = _over(rgb, al, dark, band(r, 6.0, 6.6, .12))
    elif style == "crosshair":
        x, y = np.abs(r * np.cos(th)), np.abs(r * np.sin(th))
        ln = np.maximum(smooth(.13, .05, np.minimum(x, y)) * (r > .7) * (r < 6.2), np.maximum(band(r, 3.0, 3.16, .05), band(r, 5.4, 5.62, .05)))
        tick = smooth(.10, .04, np.minimum(x, y)) * 0 + smooth(.93, .97, np.cos(th * 24)) * band(r, 4.9, 5.4, .05)
        rgb, al = _over(rgb, al, tint, np.maximum(ln, tick) * .95)
    elif style == "rainbow":
        h = (th / TAU * 6)[..., None]
        c = np.clip(np.abs((h + np.array([0, 4, 2])) % 6 - 3) - 1, 0, 1) ** 1.6
        rgb, al = _over(rgb, al, c * (.35 + .6 * fib)[..., None], band(r, hole + .1, 6.4, .2) * .92)
        rgb, al = _over(rgb, al, dark, band(r, 6.2, 6.7, .12) * .8)
    return rgb.astype(np.float32), al.astype(np.float32)


def artificial(style, shape, r0, r1, tint, pal, seed=0):
    """Made irises in the layout of iris.py. Returns linear rgb, light (linear rgb, 0 = none) and relief in mm."""
    H, W = shape
    r = (r1 - (np.arange(H) + .5) / H * (r1 - r0))[:, None] * np.ones((1, W))
    th = ((1 - (np.arange(W) + .5) / W) * TAU)[None] * np.ones((H, 1))
    tint = np.asarray(tint, float)
    rng = np.random.default_rng(seed)
    e, z = np.zeros((H, W, 3)), np.zeros((H, W))
    steel = np.array([.42, .43, .45])
    brush = np.interp(np.arange(W), np.arange(0, W + 1, 4), rng.uniform(.75, 1.1, W // 4 + 1))[None]
    rgb = np.ones((H, W, 3)) * .02
    edge = smooth(5.7, 6.0, r)
    if style == "camera":
        rgb = np.ones((H, W, 3)) * np.array([.012, .012, .015])
        blade = (th * 7 / TAU + (r - 2) * .16) % 1
        m = band(r, 1.8, 3.6)
        rgb = rgb * (1 - m[..., None]) + (np.array([.055, .056, .062]) * (.55 + .8 * blade)[..., None]) * m[..., None]
        z += .10 * blade * m
        for a, b, c in ((3.62, 3.78, .30), (4.55, 4.64, .16), (5.35, 5.62, .36)):
            q = band(r, a, b, .02)[..., None]
            rgb = rgb * (1 - q) + steel * c * q
            z += .09 * q[..., 0]
        z -= .16 * band(r, 3.8, 4.55, .05)
        e += (band(r, 4.98, 5.10, .02) * (smooth(.2, .5, np.sin(th * 3 + .4))))[..., None] * tint
        e += (band(r, 5.44, 5.54, .02) * smooth(.94, .98, np.cos(th - 1.1)))[..., None] * np.array([1, .02, .02])
    elif style == "steel":
        rgb = steel * (.40 + .55 * brush * (.8 + .2 * np.sin(th * 2 + .5)))[..., None]
        for a in (2.35, 3.6, 5.2):
            q = band(r, a, a + .10, .02)
            rgb, z = rgb * (1 - .85 * q[..., None]), z - .10 * q
        bolt = band(r, 4.15, 4.65, .04) * smooth(.955, .97, np.cos((th * 6) % TAU - np.pi) * .5 + .5)
        rgb, z = rgb * (1 - .75 * bolt[..., None]), z - .10 * bolt
        e += (band(r, 2.38, 2.44, .02))[..., None] * tint
    elif style == "ring_light":
        rgb = np.ones((H, W, 3)) * np.array([.010, .011, .013]) + (steel * .05 * brush[..., None])
        for a, b, k in ((2.55, 2.75, 1), (4.25, 4.85, 1), (5.45, 5.52, .5)):
            e += (band(r, a, b, .05) * k)[..., None] * tint
    elif style == "circuit":
        rgb = np.array([.004, .018, .016]) * (1 + .6 * brush[..., None])
        for i in range(90):
            a, q, w = rng.uniform(0, TAU), np.sort(rng.uniform(2.3, 5.6, 2)), .028
            d = np.abs((th - a + np.pi) % TAU - np.pi) * r
            e += (smooth(w, w * .3, d) * band(r, q[0], q[1], .02))[..., None] * tint * rng.uniform(.3, 1)
            sp = rng.uniform(.05, .35)
            e += (smooth(w, w * .3, np.abs(r - q[1])) * band((th - a) % TAU, 0, sp, .01))[..., None] * tint * .7
            e += smooth(.075, .045, np.hypot(d, r - q[0]))[..., None] * tint
    elif style == "hologram":
        rgb = tint * .02 + np.ones((H, W, 3)) * .003
        e += (.30 * band((r * 3.4) % 1, .1, .32, .06) * band(r, 2.2, 5.7) + .75 * band(r, 5.5, 5.62, .03) + .6 * band(r, 2.25, 2.34, .03))[..., None] * tint
        e += (smooth(.86, .95, np.cos(th * 60)) * band(r, 4.6, 5.0, .02) + smooth(.75, .85, np.cos(th * 4 + r)) * band(r, 3.0, 3.6, .04) * .8)[..., None] * tint
    elif style == "clockwork":
        brass = np.array([.50, .30, .085])
        rgb = brass * (.10 + .10 * brush[..., None])
        for R, n, w in ((3.2, 26, .28), (4.9, 44, .34)):
            t = R + .16 * np.sign(np.sin(th * n))
            q = band(r, R - w - .25, t, .02)
            rgb = rgb * (1 - q[..., None]) + brass * (.75 * brush)[..., None] * q[..., None]
            z += .16 * q
        sp = smooth(.55, .7, np.cos(th * 5)) * band(r, 3.35, 4.45, .05)
        rgb, z = rgb * (1 - sp[..., None]) + brass * .5 * sp[..., None], z + .08 * sp
        e += (band(r, 5.52, 5.6, .03) * .35)[..., None] * tint
    elif style == "gem":
        k = ((th * 8 / TAU) % 1 - .5) * 2
        f = np.minimum(np.abs(k) * 1.4 + (r - 2) * .30, 1.6)
        tone = .25 + .75 * ((np.floor(th * 16 / TAU) * 7 + np.floor(f * 3) * 5) % 9) / 8
        rgb = tint * (.10 + .9 * tone[..., None] ** 1.6)
        z = .22 * np.abs(k) * smooth(2, 5, r) - .10 * np.abs((r - 3.6))
        e += tint * (.05 * tone[..., None])
    elif style == "led":
        rgb = np.ones((H, W, 3)) * .008
        for R, n in ((2.6, 16), (3.4, 22), (4.2, 28), (5.0, 34)):
            d = np.hypot(((th * n / TAU) % 1 - .5) * TAU * R / n, r - R)
            e += smooth(.24, .14, d)[..., None] * tint * rng.uniform(.35, 1, n)[(th * n / TAU).astype(int) % n][..., None]
    rgb = rgb * (1 - edge[..., None]) + .006 * edge[..., None]
    e = e * (1 - edge[..., None])
    return np.maximum(rgb, 0).astype(np.float32), np.maximum(e, 0).astype(np.float32), z.astype(np.float32)
