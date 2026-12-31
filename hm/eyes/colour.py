"""Colour tools and the eye colour presets. Presets are measured-looking CIELAB numbers; everything else is derived."""
from __future__ import annotations

import functools

import numba as nb
import numpy as np

F = np.float32
_M1 = np.array([[0.4122214708, 0.5363325363, 0.0514459929], [0.2119034982, 0.6806995451, 0.1073969566], [0.0883024619, 0.2817188376, 0.6299787005]])
_M2 = np.array([[0.2104542553, 0.7936177850, -0.0040720468], [1.9779984951, -2.4285922050, 0.4505937099], [0.0259040371, 0.7827717662, -0.8086757660]])
M1I, M2I = np.linalg.inv(_M1), np.linalg.inv(_M2)


def srgb_to_lin(c):
    c = np.asarray(c, F)
    return np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4).astype(F)


def lin_to_srgb(c):
    c = np.clip(c, 0, 1)
    return np.where(c <= 0.0031308, c * 12.92, 1.055 * np.power(c, 1 / 2.4) - 0.055).astype(F)


@functools.lru_cache(maxsize=1)
def _encode_lut():
    return (lin_to_srgb(np.linspace(0, 1, 16385)) * 255 + .5).astype(np.uint8)


def to_srgb8(lin):
    """Linear float image -> sRGB uint8, fast."""
    a = np.ascontiguousarray(lin, np.float32)
    out = np.empty(a.shape, np.uint8)
    _encode(a.ravel(), _encode_lut(), out.ravel())
    return out


@nb.njit(cache=True, fastmath=True, parallel=True)
def _encode(a, lut, out):
    n = len(a)
    for t in nb.prange(64):
        for i in range(n * t // 64, n * (t + 1) // 64):
            out[i] = lut[int(min(max(a[i], 0.0), 1.0) * 16384 + .5)]


def lin_to_oklab(c):
    return np.cbrt(np.maximum(c, 0) @ _M1.T) @ _M2.T


def oklab_to_lin(c):
    return np.maximum((c @ M2I.T) ** 3 @ M1I.T, 0)


_X = np.array([[3.2404542, -1.5371385, -0.4985314], [-0.9692660, 1.8760108, 0.0415560], [0.0556434, -0.2040259, 1.0572252]])


def lab_to_lin(Lab):
    """CIELAB (D65) -> linear Rec.709"""
    L, a, b = np.moveaxis(np.asarray(Lab, np.float64), -1, 0)
    fy = (L + 16) / 116
    f = np.stack([fy + a / 500, fy, fy - b / 200], -1)
    xyz = np.where(f > 6 / 29, f ** 3, 3 * (6 / 29) ** 2 * (f - 4 / 29)) * np.array([0.95047, 1.0, 1.08883])
    return np.clip(xyz @ _X.T, 0, 1)


def lin_to_lab(c):
    xyz = np.asarray(c, np.float64) @ np.linalg.inv(_X).T / np.array([0.95047, 1.0, 1.08883])
    f = np.where(xyz > (6 / 29) ** 3, np.cbrt(np.maximum(xyz, 1e-9)), xyz / (3 * (6 / 29) ** 2) + 4 / 29)
    return np.stack([116 * f[..., 1] - 16, 500 * (f[..., 0] - f[..., 1]), 200 * (f[..., 1] - f[..., 2])], -1)


def ramp(x, stops):
    """x -> colours in OKLab. stops = [(position, L, a, b), ...] in CIELAB."""
    p = np.array([s[0] for s in stops])
    c = lin_to_oklab(lab_to_lin(np.array([s[1:] for s in stops], np.float64)))
    return np.stack([np.interp(x, p, c[:, k]) for k in range(3)], -1)


# ---------------------------------------------------------------- palettes
def _stops(mid, dark):
    """Five tones from the bottom of a hole to the brightest fibre. Pale irises have whitish fibres, brown ones golden."""
    L, a, b = mid
    lo = ((0, .36, .35, .45), (.25, .66, .75, .92), (.55, 1, 1, 1), (.8, 1.24, 1.02, .80), (1, 1.50, .85, .44))
    hi = ((0, .25, .40, .26), (.25, .57, .73, .61), (.55, 1, 1, 1), (.8, 1.30, .96, 1.12), (1, 1.62, .80, 1.18))
    out = []
    for q, w in zip(lo, hi):
        f = [q[i] * (1 - dark) + w[i] * dark for i in range(4)]
        out.append((q[0], min(L * f[1], 93), a * f[2], b * f[3]))
    return out


def _warm(c):
    return 24 + (c[0] - 24) * .56 if c[0] > 24 else c[0], c[1] * .64, c[2] * .70  # measured in a film picture: light brown came out at a* 19, b* 26 (photographs: 10 to 14, 16 to 22), an orange marble


def palette(outer, inner, pigment=(52, 6, 30), pig_d=.1, abl_d=.1, limb=None, limb_d=.75, exact=False):
    """outer: main colour, inner: around the pupil, pigment: the golden-brown patch around the collarette and how far it reaches,
    abl_d: how much of the iris the velvety front layer covers (0 blue, 1 brown), limb: the dark ring."""
    k = float(np.clip((abl_d - .25) / .5, 0, 1))
    L, a, b = outer
    if not exact and L > 40 and a < 0 and np.hypot(a, b) < 24:  # pale eyes of people: from a metre away they read as grey with a hint of colour, and the chart colours were taken in full light
        L, a, b = 40 + (L - 40) * .62, a * .82, b * .82
        outer = (L, a, b)
    elif not exact and L > 28 and a > 5 and np.hypot(a, b) < 44:  # light brown, amber, honey: behind the cornea and under the lids they are a dark warm brown, on the bright chart they glow orange
        outer, inner = _warm(outer), _warm(inner)
        L, a, b = outer
    elif not exact and a > 5 and np.hypot(a, b) < 30:  # brown and dark brown: light through the cornea makes them redder too
        outer, inner = (L, a * .80, b * .92), (inner[0], inner[1] * .80, inner[2] * .92)
        L, a, b = outer
    if not exact and pigment[1] > 9 and np.hypot(*pigment[1:]) < 50:  # the brown around the pupil of hazel eyes
        pigment = _warm(pigment)
    return dict(cil=_stops(outer, k), pup=[(0, inner[0] * .34, inner[1] * .5, inner[2] * .45), (.5, *inner), (1, min(inner[0] * (1.52 + .2 * k), 90), inner[1] * 1.05, inner[2] * 1.45)],
                abl=[(0, L * .62, a * .8, b * .66), (1, min(L * 1.37, 90), a * 1.1, b * 1.34)], abl_d=abl_d, pig=pigment, pig_d=pig_d,
                limb=limb or (L * .40, a * .4, b * .42 - 2 * (1 - k)), limb_d=limb_d, mid=outer, inner=inner)


_B = (56, 3, 27)  # lipochrome in pale eyes
_N = (40, 15, 33)  # brown pigment in hazel eyes
PRESETS = {  # id: (label, palette)
    "ice_blue": ("Ice blue", palette((60, -4, -9), (54, -3, -5.5), _B, .05, .05, (27, -4, -11), .62)),
    "light_blue": ("Light blue", palette((55, -4, -9.5), (50, -3, -5.5), _B, .12, .06, (24, -2, -8), .66)),
    "blue": ("Blue", palette((48, -4, -10.5), (44, -3, -6.5), _B, .17, .10, (21, -1.5, -8), .70)),
    "deep_blue": ("Deep blue", palette((38, -3, -14.5), (35, -2, -10), _B, .08, .12, (15, 0, -11), .80)),
    "blue_grey": ("Blue-grey", palette((47, -4, -9), (43, -4, -5), _B, .14, .10, (20, -2, -7), .75)),
    "grey": ("Grey", palette((50, -3, -4), (45, -2, -1), (52, 5, 24), .20, .10, (22, -1, -4), .72)),
    "dark_grey": ("Dark grey", palette((36, -2, -5), (32, -1, 0), (42, 5, 20), .15, .18, (14, 0, -4), .8)),
    "blue_green": ("Blue-green", palette((46, -7, -4), (42, -4, 4), (52, 1, 30), .36, .12, (19, -4, -6), .78)),
    "turquoise": ("Turquoise", palette((56, -19, -11), (50, -13, 0), (58, -3, 30), .24, .06, (22, -7, -11), .78)),
    "grey_green": ("Grey-green", palette((47, -6, 5), (43, -3, 10), (52, 4, 29), .32, .15, (20, -2, -1), .75)),
    "light_green": ("Light green", palette((53, -7, 14), (47, -3, 18), (53, 6, 34), .36, .14, (24, -5, 3), .7)),
    "green": ("Green", palette((44, -6, 12), (40, -2, 17), (49, 8, 33), .42, .22, (18, -4, 1), .78)),
    "deep_green": ("Deep green", palette((36, -13, 13), (32, -6, 15), (42, 8, 32), .34, .28, (13, -5, 2), .84)),
    "olive": ("Olive", palette((40, -3, 21), (36, 3, 22), (42, 11, 33), .48, .42, (16, 0, 3), .8)),
    "hazel_blue": ("Hazel with a blue rim", palette((44, -6, -7), (40, 6, 22), _N, .88, .20, (18, -2, -7), .8)),
    "hazel_green": ("Green hazel", palette((44, -6, 16), (38, 8, 25), _N, .80, .34, (16, 0, 1), .8)),
    "hazel": ("Hazel", palette((42, -1, 18), (35, 9, 24), (42, 15, 35), .78, .48, (15, 2, 3), .8)),
    "amber": ("Amber", palette((46, 10, 34), (41, 11, 31), (50, 16, 45), .35, .60, (15, 5, 6), .8)),
    "honey": ("Honey", palette((54, 9, 40), (47, 12, 36), (56, 14, 48), .30, .52, (20, 6, 9), .75)),
    "light_brown": ("Light brown", palette((36, 14, 28), (32, 14, 25), (40, 17, 35), .25, .78, (12, 5, 5), .82)),
    "brown": ("Brown", palette((27, 11.5, 18), (24, 11, 16), (33, 14.5, 25), .22, .90, (8, 4, 4), .85)),
    "chestnut": ("Chestnut", palette((28, 13, 18), (25, 12, 15.5), (35, 16, 24), .20, .88, (9, 6, 5), .85)),
    "copper": ("Copper", palette((38, 23, 36), (34, 20, 30), (44, 24, 42), .25, .62, (14, 8, 8), .8)),
    "dark_brown": ("Dark brown", palette((16.5, 10, 12.5), (15, 9, 11), (20, 12, 17), .20, .97, (5, 3, 2), .8)),
    "near_black": ("Almost black", palette((9.5, 6, 6.5), (9, 6, 6), (12, 8, 9), .1, 1.0, (3, 2, 1), .7)),
    # unusual, but each has been seen in people or is a common request
    "violet": ("Violet", palette((42, 13, -23), (38, 9, -14), _B, .04, .10, (15, 7, -16), .85)),
    "lavender": ("Lavender", palette((60, 11, -17), (53, 7, -9), _B, .04, .05, (26, 8, -16), .7)),
    "albino_pink": ("Albino pink", palette((62, 15, 1), (50, 31, 12), (54, 34, 14), .45, .05, (42, 16, 0), .35)),
    "silver": ("Silver", palette((68, -1, -3), (62, -1, -1), _B, .0, .05, (27, 0, -4), .8)),
    "white": ("White", palette((84, -1, 0), (80, -1, 1), _B, .0, .10, (52, -1, -2), .55)),
    "gold": ("Gold", palette((60, 7, 55), (52, 14, 50), (60, 14, 60), .25, .30, (20, 8, 16), .85)),
    "yellow": ("Yellow", palette((68, -3, 64), (60, 9, 58), (64, 14, 62), .30, .20, (24, 6, 18), .85)),
    "orange": ("Orange", palette((54, 32, 54), (48, 34, 46), (58, 30, 60), .25, .30, (17, 13, 13), .85)),
    "red": ("Red", palette((34, 48, 32), (30, 42, 27), (44, 44, 42), .20, .35, (9, 14, 7), .9)),
    "crimson": ("Crimson", palette((20, 35, 18), (18, 30, 15), (28, 38, 26), .15, .60, (5, 8, 3), .9)),
    "pink": ("Pink", palette((63, 32, -3), (56, 34, 2), _B, .0, .10, (26, 24, -6), .8)),
    "purple": ("Purple", palette((32, 32, -37), (28, 26, -28), _B, .0, .20, (10, 14, -17), .9)),
    "electric_blue": ("Electric blue", palette((58, -12, -44), (52, -14, -34), _B, .0, .05, (15, 5, -27), .9)),
    "neon_green": ("Neon green", palette((70, -47, 53), (62, -36, 48), (74, -18, 66), .20, .10, (20, -15, 12), .9)),
    "black": ("Pure black", palette((3.5, 0, 0), (3, 0, 0), _B, .0, 1.0, (1.5, 0, 0), .5)),
}

ODDS = {  # how common each natural colour is per ancestry group (order of Character.ancestry)
    0: dict(brown=.36, dark_brown=.28, light_brown=.13, hazel=.08, amber=.03, chestnut=.05, hazel_green=.03, green=.02, grey_green=.01, near_black=.01),
    1: dict(dark_brown=.67, brown=.14, near_black=.16, light_brown=.02, chestnut=.01),
    2: dict(blue=.10, light_blue=.08, ice_blue=.02, deep_blue=.03, blue_grey=.08, grey=.05, blue_green=.04, green=.06, grey_green=.04, light_green=.01, olive=.03, hazel=.09, hazel_green=.05, hazel_blue=.03, amber=.02, honey=.01, light_brown=.09,
            brown=.12, chestnut=.03, dark_brown=.02),
    3: dict(dark_brown=.69, near_black=.19, brown=.10, light_brown=.01, chestnut=.01),
}
_DARK = {"brown", "dark_brown", "near_black", "chestnut", "light_brown"}


def natural(ancestry, rng):
    """Picks a natural colour id. Dark colours are dominant in mixed families."""
    p = {}
    for g, odds in ODDS.items():
        w = float(ancestry[g])
        for k, v in odds.items():
            p[k] = p.get(k, 0) + v * w * (1 if k in _DARK else w)
    ks = sorted(p)
    v = np.array([p[k] for k in ks])
    return ks[int(rng.choice(len(ks), p=v / v.sum()))]


def custom(outer_hex, inner_hex, ring_hex):
    """A palette from three '#rrggbb' colours."""
    from ..registry import linear

    lab = lambda h: tuple(float(x) for x in lin_to_lab(np.array(linear(h))))
    o, i, r = lab(outer_hex), lab(inner_hex), lab(ring_hex)
    warm = np.clip((o[2] + o[1]) / 30, 0, 1) * np.clip((48 - o[0]) / 25, 0, 1)
    return palette(o, i, i, .0, float(.10 + .8 * warm), r, .9, exact=True)


def adjust(pal, brightness=0.0, saturation=0.0, depth=0.0):
    """brightness, saturation, depth -1..1. Depth spreads the tones, so holes get darker and fibres brighter."""
    if not (brightness or saturation or depth):
        return pal
    f, s, d = 1.75 ** brightness, max(1 + saturation * (1.0 if saturation > 0 else .95), 0), 1 + .45 * depth
    mid = pal["mid"][0]
    one = lambda L, a, b: (float(np.clip((mid + (L - mid) * d) * f, 1, 96)), a * s * f ** .35, b * s * f ** .35)
    out = dict(pal)
    for k in ("cil", "pup", "abl"):
        out[k] = [(q[0], *one(*q[1:])) for q in pal[k]]
    for k in ("pig", "limb", "mid", "inner"):
        out[k] = one(*pal[k])
    return out


def average(pal, central=0.0):
    """Mean linear RGB of the coloured part, for tiers that paint the iris as one flat colour."""
    k = min(pal["abl_d"], 1) * (.55 + .45 * min(pal["abl_d"], 1))
    main = lab_to_lin(np.array(pal["mid"])) * (1 - k) + lab_to_lin(np.array(pal["mid"]) * [1.02, 1, 1]) * k
    c = .62 * main + .20 * lab_to_lin(np.array(pal["inner"])) + .18 * lab_to_lin(np.array(pal["limb"]))
    g = np.clip((pal["pig_d"] + central) * .30, 0, .45)
    return tuple(float(x) for x in c * (1 - g) + lab_to_lin(np.array(pal["pig"])) * g)
