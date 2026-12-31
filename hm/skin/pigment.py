"""Skin colour from its two pigments: melanin and blood.

The formula is a fit to a light-transport simulation of layered skin that was itself fitted to 15,256 measured skin
spectra (International Skin Spectra Archive), so every tone between the lightest and the darkest measured skin is a colour
that exists, and changing the amount of blood (a blush, pale lips) moves the colour the way it does on real people.
On top of it lies a correction per melanin level: with the usual amount of blood the colour is the median of the 2,700 measured cheeks of the same
brightness ("cheeks" in data/skin/pigment.json, without the shine of the surface). The formula alone was too orange for dark and too pale for light skin.
m: melanin fraction of the epidermis (0.008 very light .. 0.17 very dark). b: blood fraction of the dermis (0.004 pale .. 0.05 flushed).
"""
from __future__ import annotations

import functools
import json
import pathlib

import numba as nb
import numpy as np

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "skin"
NM, NB = 384, 128
M0, M1, B1 = np.log(.0015), np.log(.45), .16  # the table covers m in [e^M0, e^M1], b in [0, B1]


@functools.lru_cache(maxsize=1)
def _fit():
    return json.loads((DATA / "pigment.json").read_text())


TYPICAL = .0105  # blood of a normal cheek
CALM = .26  # how much of the colourfulness of the darkest skin is left to the contrast curve of the picture


def _formula(m, b):
    m, b = np.asarray(m, float), np.asarray(b, float)
    out = []
    for ch in "RGB":
        q = _fit()[ch]
        c = q["c"]
        x, y = m ** q["p"], b ** q["q"]
        out.append(np.exp(c[0] + c[1] * x + c[2] * y + c[3] * x * y + c[4] * x * x + c[5] * y * y))
    return np.stack(np.broadcast_arrays(*out), -1)


@functools.lru_cache(maxsize=1)
def _real():
    """(ln m, ln of a factor per channel): from the formula's usual colour to the median of real cheeks of the same brightness."""
    q, w = np.array(_fit()["cheeks"]), np.array([.2126, .7152, .0722])
    x = np.linspace(np.log(.003), np.log(.45), 90)
    C = _formula(np.clip(np.exp(x), .004, .24), np.full(90, TYPICAL))
    y, k = np.log(C @ w), np.log(q)
    T = np.exp(np.stack([np.polyval(np.polyfit(k[:, 0], k[:, c], 3), np.clip(y, k[0, 0], k[-1, 0])) for c in (1, 2, 3)], -1))
    return x, np.log(T * (np.exp(y) / (T @ w))[:, None] / C)


def rgb(m, b):
    """Diffuse colour (linear RGB) for melanin and blood fractions."""
    m, b = np.asarray(m, float), np.asarray(b, float)
    x, k = _real()
    l = np.log(np.maximum(m, 1e-6))
    C = _formula(m, b) * np.exp(np.stack([np.interp(l, x, k[:, c]) for c in range(3)], -1))
    # The contrast curve of films, game engines and our own pictures makes dark tones half as colourful again as they are, light ones hardly: measured brown
    # skin came out orange (chroma 40, photographs of such faces 25 to 32). Take that much out beforehand, at the same brightness.
    t = np.clip((l - np.log(.018)) / (np.log(.095) - np.log(.018)), 0, 1)
    s, Y = CALM * t * t * (3 - 2 * t), C @ np.array([.2126, .7152, .0722])
    return Y[..., None] + (C - Y[..., None]) * (1 - s[..., None] if np.ndim(s) else 1 - s)


@functools.lru_cache(maxsize=1)
def table():
    m = np.exp(np.linspace(M0, M1, NM))
    b = np.linspace(0, 1, NB) ** 2 * B1
    # the fit is only valid inside the measured range; beyond it follow the slope at the edge so it stays monotonic
    T = rgb(np.clip(m, .004, .24)[:, None], np.clip(b, .001, .09)[None, :])
    over = np.maximum(m / .24, 1)[:, None, None]
    T = T * over ** np.array([-.55, -.45, -.30])
    T = T * np.maximum(b / .09, 1)[None, :, None] ** np.array([-.25, -.6, -.5])
    return T.astype(np.float32)


@nb.njit(cache=True, parallel=True)
def _shade(M, B, T, mask, out):
    k = (NM - 1) / (M1 - M0)
    for y in nb.prange(M.shape[0]):
        for x in range(M.shape[1]):
            if not mask[y, x]:
                continue
            i = min(max((np.log(max(M[y, x], 1e-6)) - M0) * k, 0.0), NM - 1.001)
            j = min(np.sqrt(max(B[y, x], 0.0) / B1) * (NB - 1), NB - 1.001)
            a, c = int(i), int(j)
            f, g = i - a, j - c
            for ch in range(3):
                out[y, x, ch] = (1 - f) * ((1 - g) * T[a, c, ch] + g * T[a, c + 1, ch]) + f * ((1 - g) * T[a + 1, c, ch] + g * T[a + 1, c + 1, ch])


def shade(M, B, mask=None):
    """(H, W) pigment maps -> (H, W, 3) linear float32."""
    M, B = np.asarray(M, np.float32), np.asarray(B, np.float32)
    out = np.zeros(M.shape + (3,), np.float32)
    _shade(M, B, table(), np.ones(M.shape, np.bool_) if mask is None else mask, out)
    return out


def solve(target, blood=None):
    """Pigments closest to a wanted linear colour, and what is left over as a multiplier (for blue or green beings). blood: keep this much of it."""
    t = np.maximum(np.asarray(target, float), 1e-4)
    m = np.exp(np.linspace(np.log(.006), np.log(.22), 160))
    b = np.linspace(.003, .035, 60) if blood is None else np.array([float(blood)])
    C = rgb(m[:, None], b[None])
    if blood is None:
        e = ((np.log(C) - np.log(t)) ** 2 * [1, 1, .7]).sum(-1)
    else:  # as light as the wanted colour
        w = np.array([.25, .65, .10])
        e = np.abs(np.log(C @ w) - np.log(t @ w))
    i, j = np.unravel_index(np.argmin(e), e.shape)
    return float(m[i]), float(b[j]), t / C[i, j]


def foreign(k):
    """0 for a skin colour people have .. 1 for green, blue or crimson beings. k: the multiplier from solve()."""
    q = np.log(np.maximum(np.asarray(k, float), 1e-3))
    return float(np.clip((np.abs(q - q.mean()).max() - .22) / .33, 0, 1))


def scatter(m, b):
    """How far light spreads under the skin, per colour channel, in millimetres (for a random-walk skin shader). Dark skin swallows most of the light that
    comes back up after a long way, so its edges glow less."""
    q = json.loads((DATA / "scatter.json").read_text())
    out = []
    for c in range(3):
        k = [s for s in q if (s["radius_skin_mm"][c] or 0) > 0]
        d = np.array([(np.log(s["mel"] / m)) ** 2 + (40 * (s["blood"] - b)) ** 2 for s in k])
        w = 1 / (d + .02)
        out.append(float(np.exp((np.log([s["radius_skin_mm"][c] for s in k]) * w).sum() / w.sum())))
    k = 1 - .45 * float(np.clip((np.log(m) - np.log(.02)) / (np.log(.12) - np.log(.02)), 0, 1))
    return tuple(k * x for x in out)
