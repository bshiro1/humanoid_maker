"""Seamless 3D noise evaluated on surface positions (centimetres), so textures never show UV seams.

Everything here is compiled with numba and runs on the CPU, which keeps the GPU free.
All functions are deterministic for a given integer seed.
"""
from __future__ import annotations

import numba as nb
import numpy as np

THREADS = max(1, min(12, nb.config.NUMBA_DEFAULT_NUM_THREADS - 2))
nb.set_num_threads(max(1, min(THREADS, nb.config.NUMBA_NUM_THREADS)))

_M = 0xFFFFFFFF


@nb.njit(fastmath=True, inline="always", cache=True)
def hash3(x, y, z, s):
    n = (x * 374761393 + y * 668265263 + z * 1274126177 + s * 974711) & _M
    n = ((n ^ (n >> 13)) * 1274126177) & _M
    n = ((n ^ (n >> 15)) * 668265263) & _M
    return (n ^ (n >> 16)) & _M


@nb.njit(fastmath=True, inline="always", cache=True)
def _grad(h, x, y, z):
    h &= 15
    u = x if h < 8 else y
    v = y if h < 4 else (x if (h == 12 or h == 14) else z)
    return (u if (h & 1) == 0 else -u) + (v if (h & 2) == 0 else -v)


@nb.njit(fastmath=True, inline="always", cache=True)
def perlin(x, y, z, s):
    """Gradient noise, roughly in [-1, 1], standard deviation near 0.27."""
    xi = int(np.floor(x))
    yi = int(np.floor(y))
    zi = int(np.floor(z))
    fx = x - xi
    fy = y - yi
    fz = z - zi
    u = fx * fx * fx * (fx * (fx * 6 - 15) + 10)
    v = fy * fy * fy * (fy * (fy * 6 - 15) + 10)
    w = fz * fz * fz * (fz * (fz * 6 - 15) + 10)
    a00 = _grad(hash3(xi, yi, zi, s), fx, fy, fz)
    a10 = _grad(hash3(xi + 1, yi, zi, s), fx - 1, fy, fz)
    a01 = _grad(hash3(xi, yi + 1, zi, s), fx, fy - 1, fz)
    a11 = _grad(hash3(xi + 1, yi + 1, zi, s), fx - 1, fy - 1, fz)
    b00 = _grad(hash3(xi, yi, zi + 1, s), fx, fy, fz - 1)
    b10 = _grad(hash3(xi + 1, yi, zi + 1, s), fx - 1, fy, fz - 1)
    b01 = _grad(hash3(xi, yi + 1, zi + 1, s), fx, fy - 1, fz - 1)
    b11 = _grad(hash3(xi + 1, yi + 1, zi + 1, s), fx - 1, fy - 1, fz - 1)
    x0 = a00 + u * (a10 - a00)
    x1 = a01 + u * (a11 - a01)
    y0 = x0 + v * (x1 - x0)
    x0 = b00 + u * (b10 - b00)
    x1 = b01 + u * (b11 - b01)
    y1 = x0 + v * (x1 - x0)
    return y0 + w * (y1 - y0)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _fbm(P, freq, octaves, lacunarity, gain, seed, ridged, out):
    n = P.shape[0]
    for i in nb.prange(n):
        x = P[i, 0] * freq
        y = P[i, 1] * freq
        z = P[i, 2] * freq
        amp = 1.0
        total = 0.0
        norm = 0.0
        for o in range(octaves):
            v = perlin(x, y, z, seed + o * 131)
            if ridged:
                v = 1.0 - 2.0 * abs(v)
            total += v * amp
            norm += amp
            amp *= gain
            x = x * lacunarity + 17.13
            y = y * lacunarity + 31.71
            z = z * lacunarity + 7.77
        out[i] = total / norm


def fbm(P, freq=1.0, octaves=4, lacunarity=2.03, gain=0.5, seed=0, ridged=False):
    """Fractal noise at points P (..., 3). `freq` is cycles per unit (per centimetre for skin)."""
    P = np.ascontiguousarray(P, dtype=np.float32)
    shape = P.shape[:-1]
    flat = P.reshape(-1, 3)
    out = np.empty(flat.shape[0], np.float32)
    _fbm(flat, float(freq), int(octaves), float(lacunarity), float(gain), int(seed), bool(ridged), out)
    return out.reshape(shape)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _warp(P, freq, amount, octaves, seed, out):
    n = P.shape[0]
    for i in nb.prange(n):
        for c in range(3):
            x = P[i, 0] * freq + c * 19.19
            y = P[i, 1] * freq + c * 7.31
            z = P[i, 2] * freq + c * 3.77
            amp = 1.0
            t = 0.0
            for o in range(octaves):
                t += perlin(x, y, z, seed + c * 977 + o * 131) * amp
                amp *= 0.5
                x *= 2.03
                y *= 2.03
                z *= 2.03
            out[i, c] = P[i, c] + amount * t


def warp(P, freq, amount, octaves=2, seed=0):
    """Domain warp: moves points by smooth vector noise of size `amount`."""
    P = np.ascontiguousarray(P, dtype=np.float32)
    flat = P.reshape(-1, 3)
    out = np.empty_like(flat)
    _warp(flat, float(freq), float(amount), int(octaves), int(seed), out)
    return out.reshape(P.shape)


@nb.njit(parallel=True, fastmath=True, cache=True)
def _worley(P, freq, jitter, seed, F1, F2, ID):
    n = P.shape[0]
    for i in nb.prange(n):
        x = P[i, 0] * freq
        y = P[i, 1] * freq
        z = P[i, 2] * freq
        xi = int(np.floor(x))
        yi = int(np.floor(y))
        zi = int(np.floor(z))
        d1 = 1e9
        d2 = 1e9
        best = 0
        for a in range(-1, 2):
            for b in range(-1, 2):
                for c in range(-1, 2):
                    h = hash3(xi + a, yi + b, zi + c, seed)
                    h2 = hash3(h & 0xFFFF, h >> 16, 11, seed)
                    px = xi + a + 0.5 + jitter * ((h & 1023) / 1023.0 - 0.5)
                    py = yi + b + 0.5 + jitter * (((h >> 10) & 1023) / 1023.0 - 0.5)
                    pz = zi + c + 0.5 + jitter * ((h2 & 1023) / 1023.0 - 0.5)
                    d = (px - x) ** 2 + (py - y) ** 2 + (pz - z) ** 2
                    if d < d1:
                        d2 = d1
                        d1 = d
                        best = h2
                    elif d < d2:
                        d2 = d
        F1[i] = np.sqrt(d1)
        F2[i] = np.sqrt(d2)
        ID[i] = (best & 0xFFFFFF) / 16777215.0


def worley(P, freq=1.0, jitter=1.0, seed=0):
    """Cellular noise. Returns (F1, F2, cell_id) where cell_id is a stable random value in [0, 1]."""
    P = np.ascontiguousarray(P, dtype=np.float32)
    shape = P.shape[:-1]
    flat = P.reshape(-1, 3)
    n = flat.shape[0]
    F1 = np.empty(n, np.float32)
    F2 = np.empty(n, np.float32)
    ID = np.empty(n, np.float32)
    _worley(flat, float(freq), float(jitter), int(seed), F1, F2, ID)
    return F1.reshape(shape), F2.reshape(shape), ID.reshape(shape)


def smoothstep(a, b, x):
    t = np.clip((x - a) / (b - a if b != a else 1e-9), 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)
