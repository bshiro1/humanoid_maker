"""Where the red of the lips begins on this person.

The template marks one lip line for everybody. On a real face the red starts where the skin rolls over into the lip, and that edge lies up to
two and a half millimetres beside the template's line, differently for every face. If the red ignores it, a strip of bare skin shines on the rolled edge.
"""
from __future__ import annotations

import functools
import pathlib

import numpy as np

FILE = pathlib.Path(__file__).resolve().parents[2] / "data" / "skin" / "lipline.npz"
KNOTS = np.linspace(-1, 1, 81)
BEGIN = .34  # share of the bend that lies outside the red: the pale raised rim


@functools.lru_cache(maxsize=1)
def _columns():
    z = np.load(FILE)
    return z["col"], z["u"].astype(float), z["up"]


def _step(a, c, x):
    t = np.clip((np.asarray(x, float) - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def _edges(V):
    """Millimetres from the template's line to the rolled edge at every border point; negative = further out on the skin."""
    col = _columns()[0]
    P = V[col].astype(float) * 1000
    m = P.shape[1] // 2
    t = np.arange(m - 4, m + 4, 1 / 16)
    i, f = np.floor(t).astype(int), (t % 1)[:, None]
    p = [P[:, np.clip(i + k, 0, P.shape[1] - 1)] for k in (-1, 0, 1, 2)]  # the smooth surface is a cubic B-spline along the column
    C = ((1 - f) ** 3 * p[0] + (3 * f ** 3 - 6 * f ** 2 + 4) * p[1] + (-3 * f ** 3 + 3 * f ** 2 + 3 * f + 1) * p[2] + f ** 3 * p[3]) / 6
    d1 = np.gradient(C, axis=1)
    L = np.linalg.norm(d1, axis=2)
    s = np.cumsum(L, 1)
    s -= s[:, [len(t) // 2]]
    T = d1 / np.maximum(L, 1e-9)[..., None]
    turn = np.gradient(T, axis=1)
    out = np.array([0.0, 0.0, 1.0]) - T * T[..., 2:]
    bend = np.maximum(-(turn * out).sum(2) / np.maximum(np.linalg.norm(out, axis=2), .2), 0)
    bend *= _step(-4.6, -3.0, s) * (1 - _step(1.6, 3.6, s))
    c = np.cumsum(bend, 1)
    k = (c >= BEGIN * c[:, -1:]).argmax(1)
    return s[np.arange(len(s)), k], c[:, -1]


def shift(ch):
    """(upper, lower) shift in millimetres at KNOTS (mouth corner to mouth corner)."""
    def make():
        _, u, up = _columns()
        e, w = _edges(ch.shape.V)
        res = []
        for lip, keep in ((up, 1.0), (~up, .55)):  # the lower lip has a much softer edge
            d = KNOTS[:, None] - u[lip][None]
            k = np.exp(-.5 * (d / .075) ** 2) * (w[lip] + .02)
            v = (k * e[lip]).sum(1) / np.maximum(k.sum(1), 1e-9)
            v = .8 * v + .2 * v[::-1]
            for _ in range(3):  # no corners in the border, however thin the lips are
                v = np.concatenate([v[:1], .25 * v[:-2] + .5 * v[1:-1] + .25 * v[2:], v[-1:]])
            v = (v[None] + .36 * np.abs(np.arange(len(v))[:, None] - np.arange(len(v))[None])).min(1)  # nor cliffs
            res.append(np.clip(v * keep, -2.6, .7) * (1 - _step(.78, .97, np.abs(KNOTS))))
        return tuple(res)

    return ch.cached("lip line", make, ch.shape.V[_columns()[0]].tobytes())


def edge(ch):
    """f(u, upper): the shift at lip coordinate u, for drawing lines: s on the template = s in the red + shift."""
    hi, lo = shift(ch)
    return lambda u, upper: np.interp(u, KNOTS, hi if upper else lo)


def field(ch, A):
    """Millimetres inside this person's lip border (negative = skin around it), for every pixel of an atlas."""
    S, u, y = A["lip_s"], A["lip_u"], A["lip_y"]
    hi, lo = shift(ch)
    out = S.copy()
    near = (S > -12) & (np.abs(u) < 1.02)
    s, x = S[near], u[near]
    k = _step(-.8, .8, y[near])
    out[near] = s - ((1 - k) * np.interp(x, KNOTS, lo) + k * np.interp(x, KNOTS, hi)) * (1 - _step(-6, -12, s)) * (1 - _step(7, 12, s))
    return out
