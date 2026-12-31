"""Skin micro-relief: pores, furrows and the small plates between them.

Real skin is a net of furrows that meet in pores, with softly domed plates in between and finer lines on the plates. Each
skin area has its own recipe (pore size and density, line spacing, how strongly lines follow one direction). A recipe is
grown once as a seamless tile with exact geometry, then `synthesise` covers the face or body with it: patches of the tiles
are laid along the flow of the skin, at true scale, and cross-fade into each other so no repetition can be seen.
Depths were calibrated against a public head scan (band energies 0.1-2 mm) and published roughness values.
"""
from __future__ import annotations

import functools
import hashlib
import json
import pathlib

import numpy as np

from .micro_kernels import PIX, SIZE, _lay, _pits, _plates

CACHE = pathlib.Path(__file__).resolve().parents[2] / "data" / "cache"

# spacing mm, depth um, width mm of main and fine furrows; stretch = plates longer along the flow; pores per cm2, radius mm, depth um; waves um
RECIPES = {
    "cheek": dict(s1=.52, d1=17, w1=.050, s2=.20, d2=6.0, w2=.028, stretch=1.30, follow=.40, pores=125, pr=.095, prs=.38, pd=50, waves=7.0),
    "nose": dict(s1=.46, d1=9, w1=.055, s2=.19, d2=3.5, w2=.030, stretch=1.10, follow=.10, pores=150, pr=.140, prs=.32, pd=78, waves=6.0),
    "forehead": dict(s1=.56, d1=19, w1=.050, s2=.21, d2=6.5, w2=.028, stretch=1.75, follow=.60, pores=75, pr=.080, prs=.38, pd=38, waves=7.0),
    "chin": dict(s1=.50, d1=18, w1=.055, s2=.20, d2=6.0, w2=.030, stretch=1.25, follow=.35, pores=110, pr=.115, prs=.36, pd=60, waves=11.0),
    "lid": dict(s1=.36, d1=20, w1=.045, s2=.15, d2=7.0, w2=.025, stretch=2.6, follow=.80, pores=10, pr=.05, prs=.3, pd=10, waves=8.0),
    "neck": dict(s1=.66, d1=23, w1=.060, s2=.25, d2=8.0, w2=.032, stretch=2.0, follow=.70, pores=40, pr=.09, prs=.35, pd=20, waves=10.0),
    "body": dict(s1=.78, d1=25, w1=.075, s2=.30, d2=9.0, w2=.040, stretch=1.6, follow=.50, pores=20, pr=.11, prs=.3, pd=18, waves=8.0),
    "hand": dict(s1=.90, d1=42, w1=.090, s2=.34, d2=13.0, w2=.045, stretch=1.35, follow=.30, pores=12, pr=.11, prs=.3, pd=18, waves=10.0),
    "lips": dict(s1=.40, d1=12, w1=.055, s2=.17, d2=4.5, w2=.030, stretch=2.6, follow=.85, pores=.1, pr=.05, prs=.1, pd=2, waves=13.0),
    "crepe": dict(s1=1.55, d1=62, w1=.13, s2=.62, d2=20.0, w2=.07, stretch=2.0, follow=.75, pores=.1, pr=.05, prs=.1, pd=2, waves=26.0),
    "smooth": dict(s1=.44, d1=6, w1=.060, s2=.19, d2=2.4, w2=.035, stretch=1.3, follow=.3, pores=6, pr=.06, prs=.3, pd=8, waves=5.0),
}
NAMES = list(RECIPES)


@functools.lru_cache(maxsize=1)
def _wavelength(n):
    k = np.hypot(np.fft.fftfreq(n, PIX)[:, None], np.fft.rfftfreq(n, PIX)[None])
    return (1 / np.maximum(k, 1e-6)).astype(np.float32)


def _noise(n, lo, hi, r, power=0.0):
    """Periodic noise with wavelengths between lo and hi millimetres, unit variance."""
    from scipy import fft

    lam = _wavelength(n)
    band = np.exp(-.5 * (np.log(lam / np.sqrt(lo * hi)) / (.5 * np.log(hi / lo) + 1e-6)) ** 4) * lam ** power
    band[0, 0] = 0
    x = fft.irfft2(fft.rfft2(r.standard_normal((n, n), np.float32), workers=8) * band.astype(np.float32), s=(n, n), workers=8)
    return (x / x.std()).astype(np.float32)


def _points(spacing, stretch, r, box):
    """Blue-noise points in a periodic box whose x axis is squeezed by `stretch`."""
    w, h = box / stretch, box
    n = max(8, int(w * h / (spacing ** 2 * .866)))
    # jittered grid, then a few relaxation steps against the nearest neighbours
    p = np.stack([r.random(n) * w, r.random(n) * h], 1)
    from scipy.spatial import cKDTree

    for _ in range(9):
        t = cKDTree(p, boxsize=(w, h))
        d, j = t.query(p, k=7, workers=8)
        v = p[:, None] - p[j[:, 1:]]
        v -= np.round(v / [w, h]) * [w, h]
        push = v / np.maximum(d[:, 1:, None], 1e-6) * np.clip(spacing * .95 - d[:, 1:, None], 0, None)
        p = (p + .32 * push.sum(1)) % [w, h]
        p[p[:, 0] >= w, 0], p[p[:, 1] >= h, 1] = 0, 0
    p = (p + r.standard_normal(p.shape) * spacing * .10) % [w, h]
    return np.minimum(p, np.array([w, h]) * (1 - 1e-9)), (w, h)


def _net(spacing, width, stretch, follow, seed, warp, junctions=True):
    """Furrow profile 0..1, domed plates 0..1, a random number per plate, and the junctions where three plates meet."""
    from scipy.spatial import Voronoi

    r = np.random.default_rng(seed)
    box = PIX * SIZE
    p, (w, h) = _points(spacing, stretch, r, box)
    gw, gh = max(3, int(w / (spacing * 1.05))), max(3, int(h / (spacing * 1.05)))
    c = np.minimum((p[:, 1] / h * gh).astype(int), gh - 1) * gw + np.minimum((p[:, 0] / w * gw).astype(int), gw - 1)
    order = np.argsort(c, kind="stable")
    start = np.searchsorted(c[order], np.arange(gw * gh + 1))
    prof, dome, cell = _plates(p, start, order, gw, gh, w, h, stretch, warp[0], warp[1], box, width, follow, spacing, np.random.default_rng(seed + 1).random(4096), np.random.default_rng(seed + 2).random(len(p)))
    if not junctions:
        return prof, dome, cell, None
    m = 2.5 * spacing  # periodic margin for the diagram
    P9 = np.concatenate([p + [i * w, k * h] for i in (-1, 0, 1) for k in (-1, 0, 1)])
    P9 = P9[(P9[:, 0] > -m) & (P9[:, 0] < w + m) & (P9[:, 1] > -m) & (P9[:, 1] < h + m)]
    vv = Voronoi(P9).vertices
    vv = vv[(vv[:, 0] >= 0) & (vv[:, 0] < w) & (vv[:, 1] >= 0) & (vv[:, 1] < h)] * [stretch, 1]
    return prof, dome, cell, vv


def grow(name, seed=0):
    """Height in micrometres, pore mask 0..1, furrow mask 0..1, random number per plate."""
    q = RECIPES[name]
    s = int.from_bytes(hashlib.sha256(f"{name}{seed}".encode()).digest()[:4], "little")
    r = np.random.default_rng(s)
    w1 = [_noise(SIZE, 1.4, 4.5, r) * .060 * q["s1"] / .6 + _noise(SIZE, .22, .6, r) * .0085 for _ in range(2)]
    w2 = [w1[i] + _noise(SIZE, .15, .45, r) * .006 for i in range(2)]
    f1, dome, cell, junction = _net(q["s1"], q["w1"], q["stretch"], q["follow"], s + 11, w1)
    f2, dome2, _, _ = _net(q["s2"], q["w2"], q["stretch"] ** .8, q["follow"] * .7, s + 12, w2, False)
    fade = np.clip(.75 + .35 * _noise(SIZE, 1.5, 5, r), .25, 1.35)  # some areas have fainter lines
    h = q["waves"] * (.75 * _noise(SIZE, 1.1, 3.6, r) + .35 * _noise(SIZE, .45, 1.1, r))
    h -= q["d1"] * f1 * fade
    h += .80 * q["d1"] * (dome - .6)
    h += .45 * q["d2"] * (dome2 - .6)
    h -= q["d2"] * f2 * (1 - .6 * f1) * (.6 + .8 * cell) * fade
    h += (cell - .5) * q["d1"] * .35 * dome  # plates sit at slightly different heights
    h += .9 * _noise(SIZE, .05, .16, r)
    # pores sit where furrows meet
    area = (PIX * SIZE / 10) ** 2
    want = int(q["pores"] * area)
    order = r.permutation(len(junction))
    from scipy.spatial import cKDTree

    J = junction[order]
    keep, rmin = [], .55 * 10 / np.sqrt(q["pores"])
    t = cKDTree(J)
    dead = np.zeros(len(J), bool)
    for i in range(len(J)):
        if dead[i]:
            continue
        keep.append(i)
        dead[t.query_ball_point(J[i], rmin)] = True
        if len(keep) >= want:
            break
    K = J[keep] - 0  # junctions were found before the warp, move them with it
    ix = lambda a: np.minimum((a / PIX).astype(int), SIZE - 1)
    K = np.stack([K[:, 0] - w1[0][ix(K[:, 1]), ix(K[:, 0])], K[:, 1] - w1[1][ix(K[:, 1]), ix(K[:, 0])]], 1) % (PIX * SIZE)
    n = len(K)
    R = q["pr"] * np.exp(q["prs"] * np.clip(r.standard_normal(n), -2, 2.2))
    D = q["pd"] * (R / q["pr"]) ** 1.1 * r.uniform(.45, 1.35, n)
    mask = np.zeros((SIZE, SIZE), np.float32)
    h = h.astype(np.float32)
    _pits(h, mask, K[:, 0], K[:, 1], R, D.astype(np.float64), r.uniform(1, 1.45, n), r.normal(0, .5, n), r.uniform(-1, 1, n))
    h -= h.mean()
    return h, mask, np.clip(f1, 0, 1), cell


@functools.lru_cache(maxsize=1)
def library():
    """All recipes stacked: height float32 (K, N, N), masks uint8 (K, N, N, 3) = pore, furrow, plate."""
    key = hashlib.sha256(json.dumps([RECIPES, PIX, SIZE, 10], sort_keys=True).encode()).hexdigest()[:12]
    f = CACHE / f"skin_micro_{key}.npz"
    if f.exists():
        z = np.load(f)
        return z["h"].astype(np.float32) * .01, z["m"]
    H, M = [], []
    for n in NAMES:
        h, p, w, c = grow(n)
        H.append(np.clip(np.round(h * 100), -32000, 32000).astype(np.int16))
        M.append((np.stack([p, w, c], -1) * 255).astype(np.uint8))
    H, M = np.stack(H), np.stack(M)
    CACHE.mkdir(parents=True, exist_ok=True)
    np.savez(f, h=H, m=M)
    for old in CACHE.glob("skin_micro_*.npz"):  # made from recipes that no longer exist
        if old != f:
            old.unlink(missing_ok=True)
    return H.astype(np.float32) * .01, M


@functools.lru_cache(maxsize=8)
def _mip(level):
    """The library at 1/2^level of its resolution (averaged), so small textures do not alias."""
    H, M = library()
    if level == 0:
        return H, M
    h, m = _mip(level - 1)
    n = h.shape[1] // 2
    h2 = h.reshape(len(h), n, 2, n, 2).mean((2, 4))
    m2 = m.reshape(len(m), n, 2, n, 2, 3).astype(np.float32).mean((2, 4))
    return h2, np.round(m2).astype(np.uint8)


def coverage(atlas, size):
    """Bool image of the pixels that belong to skin at any size."""
    import cv2

    if size == atlas.size:
        return atlas.mask
    return cv2.dilate(cv2.resize(atlas.mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST), np.ones((5, 5), np.uint8)) > 0


def synthesise(atlas, weights, size, zoom=1.0, seed=1, patch_mm=8.0):
    """weights: dict recipe -> (c, c) map. Returns height in micrometres (S, S) and masks uint8 (S, S, 3): pore, furrow, plate."""
    J = atlas["J"]
    scale = float(np.sqrt(np.median(np.abs(J[..., 0] * J[..., 3] - J[..., 1] * J[..., 2])[atlas.mask])))  # mm per image width
    level = int(np.clip(np.round(np.log2(scale / size / (PIX * zoom))), 0, 6))
    H, M = _mip(level)
    W = np.zeros(J.shape[:2] + (len(NAMES),), np.float32)
    for k, w in weights.items():
        W[..., NAMES.index(k)] = np.maximum(w, 0) ** 1.5
    mask = coverage(atlas, size)
    h, m = np.zeros((size, size), np.float32), np.zeros((size, size, 3), np.uint8)
    _lay(H, M, PIX * 2 ** level, J, W, mask, float(zoom), patch_mm / scale, int(seed), 0, size, h, m)
    return h, m, mask
