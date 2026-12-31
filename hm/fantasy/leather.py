"""Thick hide: coarse cells with deep furrows between them, like the skin of a toad or an elephant, and warts here and there. Drawn at full resolution."""
from __future__ import annotations

import numba as nb
import numpy as np

from ..skin.kernels import _bil
from .kernels import ENC, LUT, _cell, _st, perlin
from .sculpt import step


@nb.njit(cache=True, parallel=True)
def _hide(Px, Py, Pz, mask, on, wart, seed, fine, rgb, rough, h, keep):
    S = mask.shape[0]
    for y in nb.prange(S):
        v = (y + .5) / S
        for x in range(S):
            if not mask[y, x]:
                continue
            u = (x + .5) / S
            a, w = _bil(on, u, v), _bil(wart, u, v)
            if a < .02 and w < .02:
                continue
            X, Y, Z = _bil(Px, u, v), _bil(Py, u, v), _bil(Pz, u, v)
            n1, n2 = perlin(X * 1.3, Y * 1.3, Z * 1.3, seed), perlin(X * 3.4, Y * 3.4, Z * 3.4, seed + 1)
            g = perlin(X * 30, Y * 30, Z * 30, seed + 6) if fine else 0.0
            hh, k, dry = 0.0, 1.0, 0.0
            if a >= .02:
                wx, wy, wz = X + .10 * n2, Y + .10 * perlin(X * 3.4 + 9, Y * 3.4, Z * 3.4, seed + 2), Z + .08 * n1
                d1, d2, rid, _, _, _ = _cell(wx * 3.9, wy * 3.9, wz * 3.9, seed)
                big = 1 - _st(.0, .20, d2 - d1)  # furrows round cells of two to three millimetres, not everywhere equally deep
                deep = .45 + .55 * _st(-.25, .35, n1 + .4 * n2)
                e1, e2, r2, _, _, _ = _cell(wx * 10.5, wy * 10.5, wz * 10.5, seed + 5)
                small = 1 - _st(.0, .26, e2 - e1)
                hh = a * (-115 * big * deep - 42 * small + 34 * (rid - .5) + 16 * (r2 - .5) + 9 * g)
                k = 1 - a * (.20 * big * deep + .09 * small - .10 * (rid - .5))
                dry = a * (.05 + .10 * big * deep)
            if w >= .02:  # warts: rough domes of one to four millimetres with a furrow round them
                f1, f2, r3, _, _, _ = _cell(X * .95, Y * .95, Z * .95, seed + 8)
                if r3 < w:
                    R = .10 + .22 * r3 / max(w, .05)
                    q = f1 / R + .10 * n2 + .05 * g
                    dome = max(1 - q * q, 0.0) ** .6
                    ring = np.exp(-((q - 1.08) / .16) ** 2)
                    hh = hh * (1 - .7 * dome) + (420 * dome + 120 * dome * n2 + 30 * g * dome - 70 * ring) * (.6 + R * 2.0)
                    k *= 1 - .16 * dome - .16 * ring
            for c in range(3):
                q = LUT[rgb[y, x, c]] * k
                rgb[y, x, c] = ENC[int(np.sqrt(min(max(q, 0.0), 1.0)) * 4096 + .5)]
            rough[y, x] = int(min(max(rough[y, x] / 255.0 + dry, .05), .97) * 255 + .5)
            h[y, x] += hh
            keep[y, x] *= 1 - .25 * min(a, 1.0)


def apply(p, mask, amount, warts, seed, rgb, rough, h, keep):
    """amount 0..1.2: how coarse the hide is. warts 0..1"""
    from .skin import openings

    f = p.fbm(.5, seed + 3)
    if p.part == "head":
        on = .75 + .25 * step(162, 165, p.y) + .30 * step(150, 146, p.y) + .25 * np.exp(-((p.ax - 1.2) / 1.6) ** 2 - ((p.y - 158) / 2.5) ** 2) * step(12, 14, p.z) - .35 * step(3.6, 2.0, np.hypot(p.ax - 3.1, (p.y - 160.2) * 1.3)) * step(8, 10, p.z)
        on = on * openings(p)
        w = np.clip(.10 + .5 * f + .25 * step(3.5, 0, p.ax) * step(12, 14, p.z), 0, 1) * openings(p)
    else:
        on = .55 + .45 * step(.2, -.6, p.N[..., 2]) + .35 * p.arm * step(5, 25, p.t) + .25 * step(50, 20, p.y)
        on = on * openings(p)
        w = np.clip(.06 + .5 * f, 0, 1)
    c = lambda a: np.ascontiguousarray(a, dtype=np.float32)
    _hide(p.x, p.y, p.z, mask, c(np.clip(on * amount * (1 + .5 * f), 0, 1.3)), c(np.clip(w * warts, 0, .9)), int(seed), mask.shape[0] >= 2048, rgb, rough, h, keep)
