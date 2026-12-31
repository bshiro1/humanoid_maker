"""Compiled loops of the micro-relief generator."""
from __future__ import annotations

import numba as nb
import numpy as np

PIX, SIZE = 0.0225, 1536  # millimetres per pixel, pixels: 34.6 mm square


@nb.njit(cache=True, parallel=True)
def _plates(p, start, order, gw, gh, w, h, stretch, wx, wy, box, width, follow, spacing, rnd, crnd):
    """For every pixel the three nearest plate centres in a periodic box, and from them the furrow profile and the plate dome."""
    n = wx.shape[0]
    prof, dome, cell = np.zeros((n, n), np.float32), np.zeros((n, n), np.float32), np.zeros((n, n), np.float32)
    for y in nb.prange(n):
        d = np.empty(3)
        vx, vy = np.empty(3), np.empty(3)
        ids = np.empty(3, np.int64)
        for x in range(n):
            px = (((x + .5) * PIX + wx[y, x]) % box) / stretch
            py = ((y + .5) * PIX + wy[y, x]) % box
            gx, gy = int(px / w * gw), int(py / h * gh)
            d[:] = 1e9
            for iy in range(-2, 3):
                for ix in range(-2, 3):
                    c = ((gy + iy) % gh) * gw + (gx + ix) % gw
                    for k in range(start[c], start[c + 1]):
                        i = order[k]
                        ax, ay = px - p[i, 0], py - p[i, 1]
                        ax -= np.round(ax / w) * w
                        ay -= np.round(ay / h) * h
                        q = ax * ax + ay * ay
                        if q < d[2]:
                            j = 2
                            while j > 0 and q < d[j - 1]:
                                d[j], vx[j], vy[j], ids[j] = d[j - 1], vx[j - 1], vy[j - 1], ids[j - 1]
                                j -= 1
                            d[j], vx[j], vy[j], ids[j] = q, ax * stretch, ay, i
            best, edge = 0.0, 9.0
            for b in (1, 2):
                dx, dy = vx[0] - vx[b], vy[0] - vy[b]
                L = np.sqrt(dx * dx + dy * dy) + 1e-9
                e = abs((vx[b] ** 2 + vy[b] ** 2 - vx[0] ** 2 - vy[0] ** 2) / (2 * L))
                lo, hi = min(ids[0], ids[b]), max(ids[0], ids[b])
                amp = .40 + .80 * rnd[(lo * 7919 + hi * 104729) % 4096]
                amp *= 1 - follow + follow * (abs(dy) / L) ** 1.5 * 1.25  # deeper when the furrow runs along the flow
                g = amp * np.exp(-(e / (width * (.75 + .5 * amp))) ** 1.35)
                best, edge = max(best, g), min(edge, e)
            prof[y, x] = best
            dome[y, x] = 1 - np.exp(-edge / (spacing * .17))
            cell[y, x] = crnd[ids[0]]
    return prof, dome, cell


@nb.njit(cache=True)
def _pits(h, mask, X, Y, R, D, asp, ang, tilt):
    n = h.shape[0]
    for i in range(len(X)):
        r = R[i]
        k = int(np.ceil(4.2 * r * asp[i] / PIX))
        cx, cy = X[i] / PIX, Y[i] / PIX
        ca, sa = np.cos(ang[i]), np.sin(ang[i])
        for yy in range(int(cy) - k, int(cy) + k + 1):
            for xx in range(int(cx) - k, int(cx) + k + 1):
                dx, dy = (xx + .5 - cx) * PIX, (yy + .5 - cy) * PIX
                u, v = (ca * dx + sa * dy) / asp[i], -sa * dx + ca * dy
                q = np.sqrt(u * u + v * v) / r
                q *= 1 + .07 * np.sin(2 * np.arctan2(v, u) + 7.1 * i) + .05 * np.sin(5 * np.arctan2(v, u) + 3.3 * i)
                hole = 1 / (1 + q ** 4)
                slope = 1 + tilt[i] * u / r * .35 if q < 1.4 else 1.0
                dip = np.exp(-(q / 2.3) ** 2)
                y0, x0 = yy % n, xx % n
                h[y0, x0] -= D[i] * (.78 * hole * slope + .22 * dip)
                m = 1 / (1 + (q * 1.08) ** 6)
                if m > mask[y0, x0]:
                    mask[y0, x0] = m


@nb.njit(cache=True)
def _hash(i, j, k):
    n = (i * 374761393 + j * 668265263 + k * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 13)) * 1274126177) & 0xFFFFFFFF
    n = ((n ^ (n >> 15)) * 668265263) & 0xFFFFFFFF
    return ((n ^ (n >> 16)) & 0xFFFFFFFF) / 4294967296.0


@nb.njit(cache=True, parallel=True)
def _lay(H, M, pix, J, W, mask, zoom, grid, seed, y0, y1, out_h, out_m):
    """H (K,N,N), M (K,N,N,3) tiles; J (c,c,4) mm along/across the flow per unit of image; W (c,c,K) recipe weights; mask (S,S)."""
    K, N = H.shape[0], H.shape[1]
    c, S = J.shape[0], mask.shape[0]
    r3 = np.sqrt(3.0)
    for y in nb.prange(y0, y1):
        for x in range(S):
            if not mask[y, x]:
                continue
            u, v = (x + .5) / S, (y + .5) / S
            gx, gy = (u - v / r3) / grid, 2 * v / r3 / grid
            ix, iy = int(np.floor(gx)), int(np.floor(gy))
            fx, fy = gx - ix, gy - iy
            if fx + fy < 1:
                cells = ((ix, iy, 1 - fx - fy), (ix + 1, iy, fx), (ix, iy + 1, fy))
            else:
                cells = ((ix + 1, iy + 1, fx + fy - 1), (ix, iy + 1, 1 - fx), (ix + 1, iy, 1 - fy))
            tot = 0.0
            h = p = f = q = 0.0
            for a, b, w in cells:
                w = w ** 7
                if w < 1e-4:
                    continue
                r1, r2, r3_, r4, r5 = _hash(a, b, seed), _hash(a, b, seed + 1), _hash(a, b, seed + 2), _hash(a, b, seed + 3), _hash(a, b, seed + 4)
                # centre of this patch in the image
                cv = b * grid * r3 / 2
                cu = a * grid + cv / r3
                ju, jv = min(max(int(cu * c), 0), c - 1), min(max(int(cv * c), 0), c - 1)
                j = J[jv, ju]
                # choose a recipe with the odds of this place
                s, k = 0.0, K - 1
                for i in range(K):
                    s += W[jv, ju, i]
                z = 0.0
                for i in range(K):
                    z += W[jv, ju, i]
                    if r1 * s < z:
                        k = i
                        break
                du, dv = u - cu, v - cv
                mx, my = (j[0] * du + j[1] * dv), (j[2] * du + j[3] * dv)
                t = (r2 - .5) * .5
                ct, st = np.cos(t), np.sin(t)
                X = (ct * mx - st * my) / (zoom * pix)
                Y = (st * mx + ct * my) / (zoom * pix)
                if r5 < .5:
                    X = -X
                X += r3_ * N
                Y += r4 * N
                xi, yi = int(np.floor(X)), int(np.floor(Y))
                ax, ay = X - xi, Y - yi
                x0, y0_ = xi % N, yi % N
                x1, y1_ = (x0 + 1) % N, (y0_ + 1) % N
                w00, w10, w01, w11 = (1 - ax) * (1 - ay), ax * (1 - ay), (1 - ax) * ay, ax * ay
                h += w * (w00 * H[k, y0_, x0] + w10 * H[k, y0_, x1] + w01 * H[k, y1_, x0] + w11 * H[k, y1_, x1])
                A, B, C, D = M[k, y0_, x0], M[k, y0_, x1], M[k, y1_, x0], M[k, y1_, x1]
                p += w * (w00 * A[0] + w10 * B[0] + w01 * C[0] + w11 * D[0])
                f += w * (w00 * A[1] + w10 * B[1] + w01 * C[1] + w11 * D[1])
                q += w * (w00 * A[2] + w10 * B[2] + w01 * C[2] + w11 * D[2])
                tot += w
            out_h[y, x] = h / tot * zoom
            out_m[y, x, 0], out_m[y, x, 1], out_m[y, x, 2] = int(p / tot + .5), int(f / tot + .5), int(q / tot + .5)
