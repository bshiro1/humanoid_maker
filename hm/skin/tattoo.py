"""Tattoos: designs drawn as pictures and wrapped onto a place of the body. Four slots, each with design or own image, place, size, turn, colour and age."""
from __future__ import annotations

import functools
import pathlib

import cv2
import numpy as np

from .draw import places
from .looks import TATTOO_PLACES as PLACES

N = 1536  # pixels of a design picture
SLOTS = 4


def _canvas():
    return np.zeros((N, N), np.uint8)


def _p(xy):
    """-1..1, y up -> fixed-point pixels"""
    a = np.atleast_2d(np.asarray(xy, float))
    return np.round(np.stack([(a[:, 0] * .5 + .5) * N, (.5 - a[:, 1] * .5) * N], 1) * 16).astype(np.int32)


def _poly(m, xy, v=255):
    cv2.fillPoly(m, [_p(xy)], int(v), cv2.LINE_AA, 4)


def _line(m, xy, w, v=255, taper=None):
    p = _p(xy)
    n = len(p) - 1
    for i in range(n):
        k = 1.0 if taper is None else max(1 - i / n, .08) if taper == "end" else max(np.sin(np.pi * (i + .5) / n) ** .8, .10)
        cv2.line(m, tuple(map(int, p[i])), tuple(map(int, p[i + 1])), int(v), max(1, int(w * N / 2 * k)), cv2.LINE_AA, 4)


def _circle(m, x, y, r, w=None, v=255):
    t = np.linspace(0, 2 * np.pi, 121)
    q = np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)
    _poly(m, q, v) if w is None else _line(m, q, w, v)


def _curve(p, n=16, closed=False):
    from .facepaint import closed as cl
    from .facepaint import opened

    return cl(p, n) if closed else opened(p, n)


def t_band(r):
    m = _canvas()
    m[int(N * .42):int(N * .58)] = 255
    m[int(N * .36):int(N * .385)] = 255
    m[int(N * .615):int(N * .64)] = 255
    return m


def t_barbed_wire(r):
    m = _canvas()
    x = np.linspace(-1, 1, 200)
    for s in (1, -1):
        _line(m, np.stack([x, .035 * s * np.sin(x * np.pi * 6)], 1), .022)
    for c in np.arange(-5, 6) / 6 + 1 / 12:
        for a in (.9, 2.2, -.7, -2.4):
            _line(m, [(c, 0), (c + .11 * np.cos(a), .11 * np.sin(a))], .016, taper="end")
        for d in (-.018, 0, .018):
            _line(m, [(c + d, -.05), (c + d + .01, .05)], .014)
    return m


def t_tribal(r):
    m = _canvas()
    for sx in (1, -1):
        for k, (a, l, w) in enumerate(((.2, .85, .17), (1.0, .62, .13), (1.75, .75, .14), (-.65, .66, .14), (-1.35, .52, .11))):
            t = np.linspace(0, 1, 40)
            ang = a + 1.15 * t ** 1.3 * (1 if k % 2 == 0 else -1)
            x, y = np.cumsum(np.cos(ang)) * l / 40, np.cumsum(np.sin(ang)) * l / 40
            _line(m, np.stack([sx * (.05 + x), y - .02], 1), w, taper="end")
            j = int(12 + 3 * k)
            _line(m, np.stack([sx * (.05 + x[j] + .22 * t * np.cos(ang[j] + 1.2)), y[j] - .02 + .22 * t * np.sin(ang[j] + 1.2)], 1), w * .55, taper="end")
    _poly(m, [(0, .32), (.075, 0), (0, -.42), (-.075, 0)])
    return m


def t_mandala(r):
    m = _canvas()
    for R, n, k in ((.86, 24, .10), (.62, 16, .12), (.38, 8, .13)):
        for i in range(n):
            a = 2 * np.pi * i / n
            c, s = np.cos(a), np.sin(a)
            t = np.linspace(0, 2 * np.pi, 40)
            u, v = R + k * np.cos(t), k * .62 * np.sin(t) * (1 - .55 * np.cos(t))
            _line(m, np.stack([u * c - v * s, u * s + v * c], 1), .011)
            _circle(m, (R + k * .1) * c, (R + k * .1) * s, .020)
        _circle(m, 0, 0, R - k - .012, .010)
    for i in range(16):
        a = 2 * np.pi * i / 16
        _line(m, [(.06 * np.cos(a), .06 * np.sin(a)), (.22 * np.cos(a), .22 * np.sin(a))], .016, taper="end")
    _circle(m, 0, 0, .06)
    return m


def t_rose(r):
    m = _canvas()
    for k in range(6):
        R, n = .10 + .105 * k, 3 + (k > 1) + (k > 3)
        for i in range(n):
            a = 2 * np.pi * i / n + k * .9
            t = np.linspace(-.95, .95, 30) * np.pi / n * 1.25
            q = R * (1 + .10 * np.cos(t * n * .8) - .16 * np.abs(t / t.max()) ** 3)
            _line(m, np.stack([q * np.cos(a + t), .15 + q * np.sin(a + t)], 1), .020, taper="both")
            for j in range(5):
                b = a + t[6 + 4 * j]
                _line(m, [((R - .01) * np.cos(b), .15 + (R - .01) * np.sin(b)), ((R - .055) * np.cos(b + .08), .15 + (R - .055) * np.sin(b + .08))], .008, taper="end")
    for sx, y0, tilt in ((1, -.42, -.35), (-1, -.50, -.2)):
        t = np.linspace(0, 1, 30)
        top, low = np.stack([sx * (.12 + .68 * t), y0 + tilt * t + .20 * np.sin(np.pi * t)], 1), np.stack([sx * (.12 + .68 * t), y0 + tilt * t - .10 * np.sin(np.pi * t)], 1)
        for q in (top, low, .5 * (top + low)):
            _line(m, q, .014)
        for j in range(3, 27, 4):
            c = .5 * (top[j] + low[j])
            _line(m, [c, top[min(j + 3, 29)]], .008)
            _line(m, [c, low[min(j + 3, 29)]], .008)
    _line(m, _curve([(.02, -.40), (.05, -.65), (-.02, -.95)]), .026)
    return m


def t_skull(r):
    m = _canvas()
    _line(m, _curve([(0, .86), (.42, .76), (.62, .42), (.58, .08), (.42, -.10), (.38, -.34), (.30, -.44), (0, -.48), (-.30, -.44), (-.38, -.34), (-.42, -.10), (-.58, .08), (-.62, .42), (-.42, .76)], closed=True).tolist() + [(0, .86)], .026)
    for s in (1, -1):
        _poly(m, _curve([(s * .11, .20), (s * .16, .36), (s * .36, .38), (s * .44, .20), (s * .32, .05), (s * .15, .08)], closed=True))
        _poly(m, [(s * .02, .06), (s * .09, -.10), (s * .02, -.07)])
        _line(m, _curve([(s * .46, -.02), (s * .36, -.12), (s * .33, -.26)]), .012, taper="both")
        for j in range(7):
            _line(m, [(s * (.50 + .012 * j), .60 - .06 * j), (s * (.42 + .012 * j), .55 - .06 * j)], .008, taper="end")
    for x in np.linspace(-.24, .24, 7):
        _line(m, [(x, -.24), (x, -.46)], .013)
    _line(m, _curve([(-.30, -.32), (0, -.36), (.30, -.32)]), .014)
    _line(m, _curve([(.10, .85), (.16, .70), (.10, .62), (.17, .52)]), .010, taper="end")
    return m


def t_snake(r):
    m = _canvas()
    t = np.linspace(0, 1, 260)
    x, y = .52 * np.sin(t * np.pi * 3.2) * (1 - .35 * t), 1.7 * t - .92
    w = .085 * np.sin(np.clip(t * 1.02 + .03, 0, 1) * np.pi) ** .45
    d = np.stack([np.gradient(x), np.gradient(y)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    c = np.stack([x, y], 1)
    L, R = c + n * w[:, None], c - n * w[:, None]
    _line(m, L, .014)
    _line(m, R, .014)
    for i in range(8, 236, 5):
        _line(m, [c[i], L[i + 3]], .008)
        _line(m, [c[i], R[i + 3]], .008)
        if i % 10 == 3:
            _poly(m, [c[i], L[i + 2], c[i + 5], R[i + 2]], 160)
    h = c[-1]
    _poly(m, _curve([h + [-.05, -.05], h + [-.085, .04], h + [0, .14], h + [.085, .04], h + [.05, -.05]], closed=True))
    _circle(m, h[0] - .035, h[1] + .045, .012, None, 0)
    _circle(m, h[0] + .035, h[1] + .045, .012, None, 0)
    _line(m, [h + [0, .13], h + [0, .21]], .008)
    for s in (1, -1):
        _line(m, [h + [0, .21], h + [s * .03, .26]], .007)
    return m


def t_dragon(r):
    m = t_snake(r)
    t = np.linspace(0, 1, 260)
    x, y = .52 * np.sin(t * np.pi * 3.2) * (1 - .35 * t), 1.7 * t - .92
    d = np.stack([np.gradient(x), np.gradient(y)], 1)
    d /= np.linalg.norm(d, axis=1, keepdims=True)
    n = np.stack([-d[:, 1], d[:, 0]], 1)
    w = .085 * np.sin(np.clip(t * 1.02 + .03, 0, 1) * np.pi) ** .45
    for i in range(14, 246, 7):  # back spines
        b = np.array([x[i], y[i]]) + n[i] * w[i]
        _poly(m, [b - d[i] * .026, b + n[i] * .075 - d[i] * .04, b + d[i] * .026])
    for i, s in ((70, -1), (78, -1), (170, -1), (178, -1)):
        b = np.array([x[i], y[i]]) + n[i] * w[i] * s
        k = b + n[i] * s * .16 + d[i] * .05
        _line(m, [b, k, k + d[i] * .10 + n[i] * s * .02], .045)
        for a in (-.05, 0, .05):
            _line(m, [k + d[i] * .10, k + d[i] * .19 + n[i] * (a + .02 * s)], .016, taper="end")
    h = np.array([x[-1], y[-1]])
    for s in (1, -1):
        _line(m, _curve([h + [s * .05, .0], h + [s * .15, -.04], h + [s * .21, .06], h + [s * .30, .03]]), .022, taper="end")
        _line(m, _curve([h + [s * .06, .10], h + [s * .18, .16], h + [s * .24, .26]]), .010, taper="end")
    return m


def t_koi_waves(r):
    m = _canvas()
    for j in range(7):
        y0 = -.9 + .28 * j
        for i in range(6):
            cx = -1 + .4 * i + (.2 if j % 2 else 0)
            for R in (.18, .13, .08, .035):
                t = np.linspace(0, np.pi, 40)
                _line(m, np.stack([cx + R * np.cos(t), y0 + R * np.sin(t)], 1), .013)
    return m


def t_compass(r):
    m = _canvas()
    _circle(m, 0, 0, .72, .014)
    _circle(m, 0, 0, .64, .008)
    for i in range(32):
        a = i * np.pi / 16
        _line(m, [(.64 * np.cos(a), .64 * np.sin(a)), (.72 * np.cos(a), .72 * np.sin(a))], .010 if i % 4 else .02)
    for k, L, W in ((1, .56, .10), (0, .95, .14)):
        for i in range(4):
            a = np.pi / 2 * i + np.pi / 4 * k
            c, s = np.cos(a), np.sin(a)
            tip, l, rr = (L * c, L * s), (W * np.cos(a + np.pi / 4), W * np.sin(a + np.pi / 4)), (W * np.cos(a - np.pi / 4), W * np.sin(a - np.pi / 4))
            _poly(m, [(0, 0), l, tip])
            _poly(m, [(0, 0), rr, tip], 0)
            _line(m, [(0, 0), rr, tip, (0, 0)], .010)
    return m


def t_anchor(r):
    m = _canvas()
    _circle(m, 0, .74, .12, .045)
    _line(m, [(0, .62), (0, -.72)], .085)
    _line(m, [(-.32, .42), (.32, .42)], .075)
    _line(m, _curve([(-.60, -.22), (-.46, -.58), (0, -.76), (.46, -.58), (.60, -.22)]), .085)
    for s in (1, -1):
        _poly(m, [(s * .46, -.24), (s * .74, -.28), (s * .62, .02)])
    _line(m, _curve([(.10, .80), (.36, .62), (.14, .30), (-.22, .05), (-.10, -.25), (.24, -.42), (.12, -.70), (-.20, -.88)]), .030)
    return m


def t_wings(r):
    m = _canvas()
    for s in (1, -1):
        for row, (n, L0, L1, a0, a1) in enumerate(((11, .95, .30, .50, -1.25), (9, .58, .22, .62, -1.05), (7, .34, .14, .75, -.8))):
            for i in range(n):
                k = i / (n - 1)
                a, L = a0 + (a1 - a0) * k, L0 + (L1 - L0) * k
                b = np.array([.06 + .22 * (1 - k), .34 - .42 * k])
                t = np.linspace(0, 1, 24)
                q = b + np.stack([np.cos(a - .35 * t) * L * t, np.sin(a - .35 * t) * L * t], 1)
                nrm = np.array([-np.sin(a), np.cos(a)]) * .042 * L ** .4
                o = np.concatenate([q + nrm * np.sin(np.pi * np.clip(t * .9 + .08, 0, 1))[:, None], (q - nrm * np.sin(np.pi * np.clip(t * .9 + .08, 0, 1))[:, None])[::-1]])
                _poly(m, o * [s, 1], 0)
                _line(m, np.concatenate([o, o[:1]]) * [s, 1], .009)
                _line(m, q[:20] * [s, 1], .006)
    return m


def t_cross(r):
    m = _canvas()
    for w, v in ((.15, 255), (.105, 0), (.07, 255)):
        _line(m, [(0, .85), (0, -.85)], w, v)
        _line(m, [(-.50, .32), (.50, .32)], w, v)
    return m


def t_heart(r):
    m = _canvas()
    t = np.linspace(0, 2 * np.pi, 120)
    q = np.stack([16 * np.sin(t) ** 3, 13 * np.cos(t) - 5 * np.cos(2 * t) - 2 * np.cos(3 * t) - np.cos(4 * t)], 1) / 17
    _poly(m, q)
    _poly(m, q * .90, 0)
    _poly(m, q * .84)
    return m


def t_stars(r):
    m = _canvas()
    for x, y, s in ((-.62, .52, .28), (-.10, .20, .21), (.30, -.14, .16), (.60, -.46, .11), (.36, .52, .09), (-.55, -.12, .08), (-.05, -.55, .07)):
        a = np.arange(10) * np.pi / 5 + np.pi / 2
        q = np.where(np.arange(10) % 2 == 0, s, s * .42)
        _poly(m, np.stack([x + q * np.cos(a), y + q * np.sin(a)], 1))
    return m


def t_moon(r):
    m = _canvas()
    _circle(m, -.05, 0, .78)
    _circle(m, .27, .13, .66, None, 0)
    for x, y, s in ((.36, .34, .15), (.62, -.05, .08), (.30, -.32, .10)):
        a = np.arange(8) * np.pi / 4 + np.pi / 2
        q = np.where(np.arange(8) % 2 == 0, s, s * .24)
        _poly(m, np.stack([x + q * np.cos(a), y + q * np.sin(a)], 1))
    return m


def t_geometric(r):
    m = _canvas()
    for k in (1, .78, .56):
        a = np.arange(4) * 2 * np.pi / 3 + np.pi / 2
        _line(m, np.stack([k * .9 * np.cos(a), k * .9 * np.sin(a) - .12], 1), .014)
    a = np.arange(7) * np.pi / 3
    h = np.stack([.62 * np.cos(a), .62 * np.sin(a) - .12], 1)
    _line(m, h, .010)
    for i in range(6):
        for j in range(i + 1, 6):
            _line(m, [h[i], h[j]], .006)
    _circle(m, 0, -.12, .95, .008)
    return m


def t_polynesian(r):
    m = _canvas()
    rows = 9
    for j in range(rows):
        y0, y1 = 1 - 2 * j / rows, 1 - 2 * (j + 1) / rows
        h = y0 - y1
        kind = (0, 1, 2, 3, 1, 0, 4, 2, 1)[j]
        n = 12
        for i in range(n):
            x0, x1 = -1 + 2 * i / n, -1 + 2 * (i + 1) / n
            c = .5 * (x0 + x1)
            if kind == 0:
                _poly(m, [(x0, y1 + .02), (x1, y1 + .02), (c, y0 - .03)])
            elif kind == 1:
                _poly(m, [(x0 + .01, y1 + .03), (x1 - .01, y1 + .03), (x1 - .01, y0 - .03), (x0 + .01, y0 - .03)], 255 if i % 2 else 0)
                _line(m, [(x0, y0 - .5 * h), (x1, y0 - .5 * h)], .012, 255 if i % 2 == 0 else 0)
            elif kind == 2:
                _line(m, [(x0, y1 + .04), (c, y0 - .05), (x1, y1 + .04)], .030)
            elif kind == 3:
                _circle(m, c, .5 * (y0 + y1), h * .36, .020)
                _circle(m, c, .5 * (y0 + y1), h * .14)
            else:
                _poly(m, [(x0, .5 * (y0 + y1)), (c, y0 - .03), (x1, .5 * (y0 + y1)), (c, y1 + .03)])
        _line(m, [(-1, y1), (1, y1)], .016)
    return m


def t_circuit(r):
    m = _canvas()
    for _ in range(46):
        p = np.round(r.uniform(-.9, .9, 2) * 14) / 14
        q, d = [p], np.array([(1, 0), (0, 1), (-1, 0), (0, -1)][r.integers(4)], float)
        for _ in range(int(r.integers(2, 6))):
            q.append(q[-1] + d * r.integers(1, 4) / 14)
            a = r.choice([-np.pi / 4, np.pi / 4, 0])
            d = np.array([d[0] * np.cos(a) - d[1] * np.sin(a), d[0] * np.sin(a) + d[1] * np.cos(a)])
        _line(m, q, .012)
        _circle(m, *q[-1], .026)
        _circle(m, *q[-1], .011, None, 0)
        _circle(m, *q[0], .018)
    return m


def t_runes(r):
    m = _canvas()
    G = [[(0, 0, 0, 2), (0, 2, 1, 1.2), (0, 1.2, 1, .4)], [(0, 0, 0, 2), (0, 2, 1, 1.5), (1, 1.5, 0, 1), (0, 1, 1, 0)], [(0, 0, 0, 2), (1, 0, 1, 2), (0, 1.3, 1, .7)], [(.5, 0, .5, 2), (.5, 2, 0, 1.4), (.5, 2, 1, 1.4)], [(0, 0, 1, 2), (1, 0, 0, 2)], [(0, 0, 0, 2), (0, 2, 1, 1), (1, 1, 0, .2)], [(.5, 0, .5, 2), (0, 1.4, 1, .6)], [(0, 0, .5, 2), (.5, 2, 1, 0)]]
    for i in range(8):
        for a in G[int(r.integers(len(G)))]:
            x, y = -.93 + .24 * i, -.17
            _line(m, [(x + a[0] * .15, y + a[1] * .17), (x + a[2] * .15, y + a[3] * .17)], .026)
    return m


def t_bullet_lines(r):
    m = _canvas()
    for i in range(5):
        _line(m, [(-.5 + .22 * i, -.5), (-.5 + .22 * i, .5)], .05)
    _line(m, [(-.66, -.42), (.55, .42)], .05)
    return m


def t_teardrop(r):
    m = _canvas()
    _poly(m, _curve([(0, .85), (.20, .25), (.42, -.25), (.30, -.66), (0, -.80), (-.30, -.66), (-.42, -.25), (-.20, .25)], closed=True))
    return m


def t_feather(r):
    m = _canvas()
    t = np.linspace(0, 1, 60)
    c = np.stack([.10 * np.sin(t * 2.6), 1.8 * t - .9], 1)
    _line(m, c, .018)
    for s in (1, -1):
        for i in range(12, 59):
            L = .34 * np.sin(np.pi * (i - 8) / 54) ** .6
            if r.random() < .06:
                continue
            _line(m, _curve([c[i], c[i] + [s * L * .6, .10], c[i] + [s * L, .22]], 8), .010, taper="end")
    return m


def t_lotus(r):
    m = _canvas()
    for a, L, W in ((0, .82, .20), (.42, .78, .19), (-.42, .78, .19), (.84, .70, .17), (-.84, .70, .17), (1.25, .60, .14), (-1.25, .60, .14)):
        t = np.linspace(0, 1, 30)
        u, w = L * t, W * np.sin(np.pi * t ** .8)
        d, n = np.array([np.sin(a), np.cos(a)]), np.array([np.cos(a), -np.sin(a)])
        o = np.concatenate([np.outer(u, d) + np.outer(w, n), (np.outer(u, d) - np.outer(w, n))[::-1]]) + [0, -.35]
        _poly(m, o, 0)
        _line(m, np.concatenate([o, o[:1]]), .014)
        _line(m, np.outer(u[4:22], d) + [0, -.35], .007, taper="end")
    for x in (-.3, 0, .3):
        _circle(m, x, -.62 - .08 * (x == 0), .025)
    return m


def t_barcode(r):
    m = _canvas()
    x = -.8
    while x < .8:
        w = r.choice([.012, .02, .034, .05])
        _poly(m, [(x, -.38), (x + w, -.38), (x + w, .45), (x, .45)])
        x += w + r.choice([.014, .022, .036])
    cv2.putText(m, "".join(str(d) for d in r.integers(0, 10, 12)), (int(N * .13), int(N * .77)), cv2.FONT_HERSHEY_SIMPLEX, 2.9, 255, 7, cv2.LINE_AA)
    return m


def t_text(r, words="freedom"):
    from PIL import Image, ImageDraw, ImageFont

    im = Image.new("L", (N, N))
    f = None
    for n in ("segoesc.ttf", "Gabriola.ttf", "georgiai.ttf", "DejaVuSerif-Italic.ttf"):
        try:
            f = ImageFont.truetype(n, 260)
            break
        except OSError:
            continue
    f = f or ImageFont.load_default(260)
    lines = (words or "freedom").split("|")
    d = ImageDraw.Draw(im)
    w = max(d.textlength(t, font=f) for t in lines)
    if w > N * .94:
        f = f.font_variant(size=max(20, int(260 * N * .94 / w)))
    h = f.size * 1.25
    for i, t in enumerate(lines):
        d.text((N / 2, N / 2 + (i - (len(lines) - 1) / 2) * h), t, 255, f, "mm")
    return np.asarray(im)


DESIGNS = {k[2:]: f for k, f in list(globals().items()) if k.startswith("t_")}


@functools.lru_cache(maxsize=12)
def picture(design, seed, words, path):
    """Mask (N, N) float 0..1, or (H, W, 4) linear colour for an own image."""
    if path and pathlib.Path(path).is_file():
        img = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
        if img is not None:
            img = img.astype(np.float32) / (65535 if img.dtype == np.uint16 else 255)
            if img.ndim == 2:
                img = np.repeat(img[..., None], 3, -1)
            a = img[..., 3:4] if img.shape[2] == 4 else np.clip(1.15 - img[..., :3].min(-1, keepdims=True), 0, 1)
            return np.concatenate([np.where(img[..., 2::-1] <= .04045, img[..., 2::-1] / 12.92, ((img[..., 2::-1] + .055) / 1.055) ** 2.4), a], -1).astype(np.float32)
    r = np.random.default_rng(seed)
    m = DESIGNS[design](r, words) if design == "text" else DESIGNS[design](r)
    return m.astype(np.float32) / 255


def _frame(place, ch):
    """Which canvas, centre, right and up directions, radius of the wrap (0 = flat) and outward normal on the template (mm)."""
    from .. import model

    b = model.base()
    J = {n: b.joints[i].astype(float) * 1000 for i, n in enumerate(b.joint_names)}
    base, _, side = place.rpartition("_")
    if side not in ("left", "right"):
        base, side = place, ""
    sd = 1 if side == "left" else -1
    n = lambda a: a / np.linalg.norm(a)
    head = {"face": (44 * sd, 1558), "forehead": (0, 1652), "under_eye": (43 * sd, 1583), "temple": (58 * sd, 1606)}
    if base in head or place in head:
        q = places("head")
        c = q.front(np.array([head.get(base, head.get(place))], float))[1][0]
        N_ = q.N[np.argmin(np.linalg.norm(q.P - c, axis=1))]
        up = n(np.array([0, 1.0, 0]) - N_ * N_[1])
        return "head", c, np.cross(up, N_), up, 0, N_
    if base in ("neck",) or place == "neck_back":
        q = places("head")
        d = np.array([sd * .92, 0, .25]) if place != "neck_back" else np.array([0, 0, -1.0])
        c = q.at(np.array([[0, 1478, 15]]) + d * 60)[1][0]
        return "head", c, np.cross([0, 1, 0], n(d)), np.array([0, 1.0, 0]), 58, n(d)
    q = places("body")
    get = lambda *k: next(J[f"{side}_{x}"] for x in k if f"{side}_{x}" in J)
    if base.startswith(("forearm", "upper_arm", "thigh", "calf", "hand", "shoulder")):
        if base.startswith("forearm"):
            a, e = get("forearm", "lower_arm", "elbow"), get("hand")
        elif base in ("upper_arm", "shoulder"):
            a, e = get("arm", "upper_arm"), get("forearm", "lower_arm", "elbow")
        elif base == "thigh":
            a, e = get("leg", "thigh", "upper_leg"), get("shin", "lower_leg", "knee")
        elif base == "calf":
            a, e = get("shin", "lower_leg", "knee"), get("foot")
        else:
            a, e = get("hand"), get("hand_middle_1")
        ax = n(e - a)
        palm = q.field("r_palm") > .6
        near = palm & (np.linalg.norm(q.P - get("hand_middle_1"), axis=1) < 60)
        inner = n(q.N[near].mean(0))
        t = {"forearm": .48, "forearm_outer": .45, "upper_arm": .55, "shoulder": .16, "thigh": .45, "calf": .38, "hand": .62}[base]
        out = {"forearm": inner, "forearm_outer": -inner, "hand": -inner, "upper_arm": np.array([sd * .95, .2, .3]), "shoulder": np.array([sd * .85, .45, .3]), "thigh": np.array([sd * .55, 0, .85]), "calf": np.array([sd * .75, 0, -.6])}[base]
        out = n(out - ax * (out @ ax))
        mid = a + (e - a) * t
        c = q.at(mid + out * {"thigh": 80, "calf": 55, "hand": 14, "shoulder": 52}.get(base, 42))[1][0]
        rad = 0 if base in ("hand", "shoulder") else float(np.linalg.norm((c - mid) - ax * ((c - mid) @ ax)))
        up = -ax
        return "body", c, np.cross(up, out), up, rad, out
    spots = {"chest": (0, 1335, 1), "chest_left": (78, 1330, 1), "chest_right": (-78, 1330, 1), "belly": (0, 1110, 1), "back": (0, 1230, -1), "upper_back": (0, 1345, -1), "lower_back": (0, 1050, -1)}
    x, y, z = spots[place]
    ok = np.nonzero(q.N[:, 2] * z > .3)[0]
    i = ok[np.argmin(((q.P[ok][:, :2] - [x, y]) ** 2).sum(1))]
    out = np.array([0, 0, float(z)])
    return "body", q.P[i], np.cross([0, 1.0, 0], out), np.array([0, 1.0, 0]), 0, out


def apply(ch, cv):
    """Ink lies in the skin: it darkens it and leaves the relief alone."""
    from .. import registry

    v = ch.values
    for i in range(1, SLOTS + 1):
        k = f"tattoo{i}."
        design, path = v[k + "design"], v[k + "image"]
        if design == "none" and not path:
            continue
        part, c, right, up, rad, out = _frame(v[k + "place"], ch)
        if part != cv.part:
            continue
        size = PLACES[v[k + "place"]][1] * float(np.exp(.8 * v[k + "size"])) / 2
        D = cv.A["P"] * 1000 - np.asarray(c, np.float32)
        a, h = D @ np.asarray(right, np.float32), D @ np.asarray(up, np.float32)
        depth = D @ np.asarray(out, np.float32)
        if rad:  # around a limb: measure along the skin instead of straight through
            a = rad * np.arctan2(a, depth + rad)
            radial = D - h[..., None] * np.asarray(up, np.float32) + rad * np.asarray(out, np.float32)
            far = np.linalg.norm(radial, axis=-1)
            facing = np.clip(((cv.A["N"] * radial).sum(-1) / np.maximum(far, 1e-3) - .10) / .2, 0, 1) * (far < rad * 1.75)  # only the skin of this limb
            if design in ("band", "barbed_wire", "polynesian"):  # goes all the way round
                size = np.pi * rad
        else:
            facing = np.clip((cv.A["N"] @ np.asarray(out, np.float32) - .05) / .2, 0, 1) * (np.abs(depth) < size * 1.6)
        t = np.radians(v[k + "turn"])
        x, y = (np.cos(t) * a + np.sin(t) * h) / size, (-np.sin(t) * a + np.cos(t) * h) / size
        if v[k + "flip"]:
            x = -x
        img = picture(design if design != "none" else "stars", ch.face_seed % 1000 + i, v[k + "text"], path)
        H, W = img.shape[:2]
        near = (np.abs(x) < 1.02) & (np.abs(y) < 1.02) & (facing > 0)
        if not near.any():
            continue
        mx, my = cv.big(np.clip(x, -1.2, 1.2) * .5 + .5) * W, cv.big(.5 - np.clip(y, -1.2, 1.2) * .5) * H
        face = cv.big(facing * near)
        age = v[k + "faded"]
        blur = max(.6 + 5.5 * age, .45 * (W / 2 / size) * np.sqrt(np.median(np.abs(cv.A["J"][..., 0] * cv.A["J"][..., 3] - cv.A["J"][..., 1] * cv.A["J"][..., 2])[cv.A.mask])) / cv.size)
        if img.ndim == 2:
            C = cv2.remap(cv2.GaussianBlur(img, (0, 0), blur), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * face
            ink = np.array(registry.linear(v[k + "color"]), np.float32) if v[k + "color"] else np.array([.012, .014, .018], np.float32)
            ink = ink * (1 - age) + np.array([.055, .075, .085], np.float32) * age
            cv.paint_full(C * (.90 - .45 * age), ink, geo=.55)
        else:
            A = cv2.remap(cv2.GaussianBlur(img[..., 3], (0, 0), blur), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT) * face * (.92 - .4 * age)
            for q in range(3):
                col = cv2.remap(img[..., q], mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
                cv.rgb[..., q] = np.exp((1 - A) * np.log(np.maximum(cv.rgb[..., q], 1e-4)) + A * np.log(np.maximum(col, .01) * .8 + .2 * cv.rgb[..., q]))
