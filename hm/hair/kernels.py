"""The fast loops: walking hair over the body, gathering it into locks, curling, trimming. All lengths in metres."""
from __future__ import annotations

import math

import numpy as np
from numba import njit, prange

from .space import value3

# columns of the per-strand table that `march` reads
COL = {n: i for i, n in enumerate(("L", "side", "u", "r0", "r1", "rl", "grav", "g0", "g1", "hold", "floor", "stiff", "layer", "lmax", "clear", "turn", "fb", "wx", "wy", "wz", "ww", "amp", "nsize", "seed", "grid", "bow"))}


@njit(cache=True, fastmath=True, inline="always")
def _tri4(g, o, inv, x, y, z):
    nx, ny, nz = g.shape[0], g.shape[1], g.shape[2]
    a, b, c = (x - o[0]) * inv, (y - o[1]) * inv, (z - o[2]) * inv
    a = min(max(a, 0.0), nx - 1.001)
    b = min(max(b, 0.0), ny - 1.001)
    c = min(max(c, 0.0), nz - 1.001)
    i, j, k = int(a), int(b), int(c)
    a -= i
    b -= j
    c -= k
    r0 = r1 = r2 = r3 = 0.0
    for di in range(2):
        wa = a if di else 1 - a
        for dj in range(2):
            wb = wa * (b if dj else 1 - b)
            for dk in range(2):
                w = wb * (c if dk else 1 - c)
                q = g[i + di, j + dj, k + dk]
                r0 += w * q[0]
                r1 += w * q[1]
                r2 += w * q[2]
                r3 += w * q[3]
    return r0, r1, r2, r3


@njit(cache=True, fastmath=True, inline="always")
def dist(gh, oh, ih, gb, ob, ib, x, y, z):
    """Distance to the body and its unit gradient. Fine grid around the head, coarse grid elsewhere; outside both the distance is extended."""
    ux, uy, uz = oh[0] + (gh.shape[0] - 1.01) / ih, oh[1] + (gh.shape[1] - 1.01) / ih, oh[2] + (gh.shape[2] - 1.01) / ih
    if oh[0] < x < ux and oh[1] < y < uy and oh[2] < z < uz:
        d, a, b, c = _tri4(gh, oh, ih, x, y, z)
        n = math.sqrt(a * a + b * b + c * c) + 1e-9
        return d, a / n, b / n, c / n
    if y > ob[1] + (gb.shape[1] - 1.01) / ib:  # above the coarse grid: nearest point of the head grid
        qx, qy, qz = min(max(x, oh[0]), ux), min(max(y, oh[1]), uy), min(max(z, oh[2]), uz)
        d, a, b, c = _tri4(gh, oh, ih, qx, qy, qz)
    else:
        qx = min(max(x, ob[0]), ob[0] + (gb.shape[0] - 1.01) / ib)
        qy = max(y, ob[1])
        qz = min(max(z, ob[2]), ob[2] + (gb.shape[2] - 1.01) / ib)
        d, a, b, c = _tri4(gb, ob, ib, qx, qy, qz)
    n = math.sqrt(a * a + b * b + c * c) + 1e-9
    a, b, c = a / n, b / n, c / n
    ox, oy, oz = x - qx, y - qy, z - qz
    o = math.sqrt(ox * ox + oy * oy + oz * oz)
    if o > 1e-6:
        k = max(d, 1e-3)
        a, b, c = a * k + ox, b * k + oy, c * k + oz
        n = math.sqrt(a * a + b * b + c * c) + 1e-9
        a, b, c = a / n, b / n, c / n
        d = n if d > 0 else d + o
    return d, a, b, c


@njit(cache=True, fastmath=True, inline="always")
def _s(a, b, x):
    t = (x - a) / (b - a)
    t = 0.0 if t < 0 else 1.0 if t > 1 else t
    return t * t * (3 - 2 * t)


@njit(cache=True, parallel=True, fastmath=True)
def march(P0, D0, Q, K, comb, co, ci, A, gh, oh, ih, gb, ob, ib, hmax, out):
    """Walk every strand: combing direction + rise above the skin + gravity + noise, kept off the body and off the hair below it."""
    for i in prange(len(P0)):
        q = Q[i]
        L, side, u, r0, r1, rl, grav, g0, g1 = q[0], q[1], q[2], q[3], q[4], q[5], q[6], q[7], q[8]
        hold, floor, stiff, layer, lmax, clear, turn, fb = q[9], q[10], q[11], q[12], q[13], q[14], q[15], q[16]
        wx, wy, wz, ww, amp, nsize, seed, gi, bow = q[17], q[18], q[19], q[20], q[21], q[22], q[23], int(q[24]), q[25]
        x, y, z = P0[i, 0], P0[i, 1], P0[i, 2]
        dx, dy, dz = D0[i, 0], D0[i, 1], D0[i, 2]
        out[i, 0, 0], out[i, 0, 1], out[i, 0, 2] = x, y, z
        ds = L / (K - 1)
        m = max(1, int(math.ceil(ds / hmax)))
        h = ds / m
        s = trav = 0.0
        bend = 1 - math.exp(-h / stiff)
        for k in range(1, K):
            for _ in range(m):
                d, nx, ny, nz = dist(gh, oh, ih, gb, ob, ib, x, y, z)
                near = math.exp(-max(d, 0.0) / .02)
                hx = A[0, 0] * x + A[0, 1] * y + A[0, 2] * z + A[0, 3]
                hy = A[1, 0] * x + A[1, 1] * y + A[1, 2] * z + A[1, 3]
                hz = A[2, 0] * x + A[2, 1] * y + A[2, 2] * z + A[2, 3]
                cx, cy, cz, _w = _tri4(comb[gi], co, ci, hx * side, hy, hz)
                cx *= side
                b = (cx * nx + cy * ny + cz * nz) * near
                cx, cy, cz = cx - b * nx, cy - b * ny, cz - b * nz
                b = 1 / (math.sqrt(cx * cx + cy * cy + cz * cz) + 1e-9)
                rise = r1 + (r0 - r1) * math.exp(-s / rl)
                wc = max(math.exp(-(s / hold) ** 2), floor)
                e = wc * math.cos(rise)
                f = math.sin(rise) * (.35 + .65 * near) * wc
                tx, ty, tz = cx * b * e + nx * f, cy * b * e + ny * f, cz * b * e + nz * f
                g = grav * (.12 + .88 * _s(g0, g1, s))
                ty -= g
                if ww > 0 and s > .05:
                    a = _s(.05, .16, s) * _s(wy + .30, wy + .12, y) * ww  # hanging hair heads for its place in front of or behind the shoulder
                    vx, vy, vz = wx - x, min(wy - y, -.02), wz - z
                    b = a / math.sqrt(vx * vx + vy * vy + vz * vz)
                    tx, ty, tz = tx * (1 - .6 * a) + vx * b, ty * (1 - .6 * a) + vy * b, tz * (1 - .6 * a) + vz * b
                if turn != 0:
                    a = turn * _s(.55 * L, L, s)
                    tx, ty, tz = tx - nx * a, ty - ny * a * .3, tz - nz * a
                if bow != 0:  # a slow sideways sweep, different in every lock
                    a = bow * s / .1
                    tx, tz = tx + (ny * cz - nz * cy) * a, tz + (nx * cy - ny * cx) * a
                if amp > 0:
                    a, b = 1 / nsize, seed
                    tx += amp * value3(x * a + b, y * a + s * .35 * a, z * a, 11)
                    ty += amp * value3(x * a + b, y * a + s * .35 * a, z * a, 23)
                    tz += amp * value3(x * a + b, y * a + s * .35 * a, z * a, 37)
                dx, dy, dz = dx + (tx - dx) * bend, dy + (ty - dy) * bend, dz + (tz - dz) * bend
                b = 1 / (math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9)
                dx, dy, dz = dx * b, dy * b, dz * b
                ax, ay, az = x + dx * h, y + dy * h, z + dz * h
                d, nx, ny, nz = dist(gh, oh, ih, gb, ob, ib, ax, ay, az)
                if d < .02:
                    trav += h
                off = .0005 + (clear - .0005) * _s(0.0, .02 + 12 * clear, s) + min(trav * layer, lmax) * (.15 + .85 * u)  # waves need room, but not at the root
                push = off - d
                if push > 0:
                    push *= min(1.0, .35 + s / .010)
                    a = _s(.10, .20, s) if fb != 0 and hy < 3 else 0.0  # hair on a shoulder slides to the front or the back
                    if a > 0:
                        ux, uy, uz = nx * .12, ny * .25, fb
                        b = 1 / math.sqrt(ux * ux + uy * uy + uz * uz)
                        ux, uy, uz = ux * b, uy * b, uz * b
                        c = max(ux * nx + uy * ny + uz * nz, .35)
                        b = min(push / c, .005) * a
                        push *= 1 - .75 * a
                        ax, ay, az = ax + ux * b, ay + uy * b, az + uz * b
                    ax, ay, az = ax + nx * push, ay + ny * push, az + nz * push
                dx, dy, dz = ax - x, ay - y, az - z
                b = 1 / (math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9)
                dx, dy, dz = dx * b, dy * b, dz * b
                x, y, z = x + dx * h, y + dy * h, z + dz * h
                s += h
            out[i, k, 0], out[i, k, 1], out[i, k, 2] = x, y, z


@njit(cache=True, parallel=True, fastmath=True)
def gather(P0, N0, T, stop, u, layer, lmax, clear, lift, curve, K, A, gh, oh, ih, gb, ob, ib, out, end):
    """Walk every strand over the scalp to its tie point T[i]. out (N, K, 3) uniform along the way; end = length walked."""
    M = 400
    for i in prange(len(P0)):
        buf = np.empty((M, 3))
        x, y, z = P0[i, 0], P0[i, 1], P0[i, 2]
        buf[0, 0], buf[0, 1], buf[0, 2] = x, y, z
        r = math.sqrt((T[i, 0] - x) ** 2 + (T[i, 1] - y) ** 2 + (T[i, 2] - z) ** 2)
        h = min(max(r / 60, .0008), .004)
        dx, dy, dz = N0[i, 0], N0[i, 1], N0[i, 2]
        m, trav = 1, 0.0
        best, bm, hit = 1e9, 1, False
        for k in range(1, M):
            d, nx, ny, nz = dist(gh, oh, ih, gb, ob, ib, x, y, z)
            vx, vy, vz = T[i, 0] - x, T[i, 1] - y, T[i, 2] - z
            r = math.sqrt(vx * vx + vy * vy + vz * vz)
            if r < max(stop, h * 1.2):
                hit = True
                break
            if r < best:
                best, bm = r, m
            elif best < .04 and r > best + .010:  # went past the tie: without this it would circle the neck
                break
            vx, vy, vz = vx / r, vy / r, vz / r
            far = _s(.012, .05, r)
            b = (vx * nx + vy * ny + vz * nz) * far
            vx, vy, vz = vx - b * nx, vy - b * ny, vz - b * nz
            b = 1 / (math.sqrt(vx * vx + vy * vy + vz * vz) + 1e-9)
            f = lift[i] * math.exp(-trav / .008)
            g = curve[i] * _s(.0, .05, r)
            tx, ty, tz = vx * b + nx * f, vy * b + ny * f - g, vz * b + nz * f
            b = 1 / (math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-9)
            e = .30 if k > 3 else .8
            dx, dy, dz = dx + (tx * b - dx) * e, dy + (ty * b - dy) * e, dz + (tz * b - dz) * e
            ax, ay, az = x + dx * h, y + dy * h, z + dz * h
            d, nx, ny, nz = dist(gh, oh, ih, gb, ob, ib, ax, ay, az)
            trav += h
            push = clear + min(trav * layer, lmax) * (.15 + .85 * u[i]) - d
            if push > 0:
                push *= min(1.0, .4 + trav / .008)
                ax, ay, az = ax + nx * push, ay + ny * push, az + nz * push
            dx, dy, dz = ax - x, ay - y, az - z
            b = 1 / (math.sqrt(dx * dx + dy * dy + dz * dz) + 1e-9)
            dx, dy, dz = dx * b, dy * b, dz * b
            x, y, z = x + dx * h, y + dy * h, z + dz * h
            buf[k, 0], buf[k, 1], buf[k, 2] = x, y, z
            m = k + 1
        if not hit:
            m = max(bm, 2)
        end[i] = (m - 1) * h
        for k in range(K):
            f = k / (K - 1) * (m - 1)
            a = min(int(f), max(m - 2, 0))
            f -= a
            b = min(a + 1, m - 1)
            for c in range(3):
                out[i, k, c] = buf[a, c] * (1 - f) + buf[b, c] * f


@njit(cache=True, fastmath=True, inline="always")
def _at(C, ds, s, K):
    """Point at arc length s on a uniform polyline, straight on beyond its tip."""
    f = s / ds
    a = min(int(f), K - 2)
    f -= a
    return C[a, 0] + (C[a + 1, 0] - C[a, 0]) * f, C[a, 1] + (C[a + 1, 1] - C[a, 1]) * f, C[a, 2] + (C[a + 1, 2] - C[a, 2]) * f


@njit(cache=True, parallel=True, fastmath=True)
def clump(P, ds, own, C, dc, a, shape, start, ref, tight, first):
    """Pull strand i toward curve C[own[i]] at equal distance from the root. tight = share of the root offset kept at the tip."""
    K, KC = P.shape[1], C.shape[1]
    for i in prange(len(P)):
        if a[i] <= 0:
            continue
        c = own[i]
        ox, oy, oz = P[i, first, 0] - C[c, first, 0], P[i, first, 1] - C[c, first, 1], P[i, first, 2] - C[c, first, 2]
        inv = 1 / max(ref[i] - start, 1e-5)
        end = dc[c] * (KC - 1)
        for k in range(1, K):
            s = k * ds[i]
            t = (s - start) * inv
            if t <= 0:
                continue
            w = a[i] * (min(t, 1.0) ** shape)
            if s > end:  # longer than the middle hair of its lock: the tip goes its own way
                w *= max(0.0, 1 - (s - end) / (.30 * end))
                if w <= 0:
                    break
            x, y, z = _at(C[c], dc[c], s, KC)
            g = tight[i]
            P[i, k, 0] += w * (x + ox * g - P[i, k, 0])
            P[i, k, 1] += w * (y + oy * g - P[i, k, 1])
            P[i, k, 2] += w * (z + oz * g - P[i, k, 2])


@njit(cache=True, parallel=True, fastmath=True)
def frames(C, N0, T, N, B):
    """Tangent and two normals that do not spin along each curve, starting from the side N0."""
    K = C.shape[1]
    for i in prange(len(C)):
        nx, ny, nz = N0[i, 0], N0[i, 1], N0[i, 2]
        for k in range(K):
            a, b = max(k - 1, 0), min(k + 1, K - 1)
            tx, ty, tz = C[i, b, 0] - C[i, a, 0], C[i, b, 1] - C[i, a, 1], C[i, b, 2] - C[i, a, 2]
            e = 1 / (math.sqrt(tx * tx + ty * ty + tz * tz) + 1e-12)
            tx, ty, tz = tx * e, ty * e, tz * e
            e = nx * tx + ny * ty + nz * tz
            nx, ny, nz = nx - e * tx, ny - e * ty, nz - e * tz
            e = math.sqrt(nx * nx + ny * ny + nz * nz)
            if e < 1e-6:
                nx, ny, nz = ty, tz, tx
                e = nx * tx + ny * ty + nz * tz
                nx, ny, nz = nx - e * tx, ny - e * ty, nz - e * tz
                e = math.sqrt(nx * nx + ny * ny + nz * nz)
            nx, ny, nz = nx / e, ny / e, nz / e
            T[i, k, 0], T[i, k, 1], T[i, k, 2] = tx, ty, tz
            N[i, k, 0], N[i, k, 1], N[i, k, 2] = nx, ny, nz
            B[i, k, 0], B[i, k, 1], B[i, k, 2] = ty * nz - tz * ny, tz * nx - tx * nz, tx * ny - ty * nx


@njit(cache=True, parallel=True, fastmath=True)
def spiral(dc, KO, R, wl, ph, hand, flat, start, ramp, grow, N, B, O):
    """Offsets of a helix (flat < 1: an S-wave) around each lock centre, on the centre's own spacing."""
    for c in prange(len(R)):
        a = ph[c]
        for k in range(KO):
            s = k * dc[c]
            e = _s(start[c], start[c] + ramp[c], s)
            w = wl[c] * (1 + grow[c] * s / (KO * dc[c]))
            a += hand[c] * 2 * math.pi * dc[c] / w * (k > 0)
            r = R[c] * e
            p, q = r * math.cos(a), r * math.sin(a) * flat[c]
            kk = min(k, N.shape[1] - 1)
            for d in range(3):
                O[c, k, d] = p * N[c, kk, d] + q * B[c, kk, d]


@njit(cache=True, parallel=True, fastmath=True)
def add_offsets(P, ds, own, O, dc, amount, shift):
    K, KC = P.shape[1], O.shape[1]
    for i in prange(len(P)):
        c = own[i]
        for k in range(1, K):
            f = max(k * ds[i] + shift[i] * min(1.0, k * ds[i] / .02), 0.0) / dc[c]
            a = min(int(f), KC - 2)
            f = min(f - a, 1.0)
            for d in range(3):
                P[i, k, d] += amount[i] * (O[c, a, d] * (1 - f) + O[c, a + 1, d] * f)


@njit(cache=True, parallel=True, fastmath=True)
def frizz(P, ds, amp, size, ramp, seed):
    """Slow personal wander of every hair."""
    K = P.shape[1]
    for i in prange(len(P)):
        if amp[i] <= 0:
            continue
        inv, y = 1 / size[i], i * .731
        ox, oy, oz = value3(0.0, y, 0.0, seed), value3(0.0, y, 40.0, seed), value3(0.0, y, 80.0, seed)
        for k in range(1, K):
            s = k * ds[i]
            e = amp[i] * min(1.0, s / ramp)
            P[i, k, 0] += e * (value3(s * inv, y, 0.0, seed) - ox)
            P[i, k, 1] += e * (value3(s * inv, y, 40.0, seed) - oy)
            P[i, k, 2] += e * (value3(s * inv, y, 80.0, seed) - oz)


@njit(cache=True, parallel=True, fastmath=True)
def push_out(P, clear, gh, oh, ih, gb, ob, ib, rounds, first):
    K = P.shape[1]
    for i in prange(len(P)):
        for k in range(first, K):
            for _ in range(rounds):
                d, nx, ny, nz = dist(gh, oh, ih, gb, ob, ib, P[i, k, 0], P[i, k, 1], P[i, k, 2])
                e = clear[i] - d
                if e > 0:
                    P[i, k, 0] += e * nx
                    P[i, k, 1] += e * ny
                    P[i, k, 2] += e * nz


@njit(cache=True, parallel=True, fastmath=True)
def smooth(P, rounds, w):
    K = P.shape[1]
    for i in prange(len(P)):
        for _ in range(rounds):
            px, py, pz = P[i, 0, 0], P[i, 0, 1], P[i, 0, 2]
            for k in range(1, K - 1):
                cx, cy, cz = P[i, k, 0], P[i, k, 1], P[i, k, 2]
                P[i, k, 0] += w * (.5 * (px + P[i, k + 1, 0]) - cx)
                P[i, k, 1] += w * (.5 * (py + P[i, k + 1, 1]) - cy)
                P[i, k, 2] += w * (.5 * (pz + P[i, k + 1, 2]) - cz)
                px, py, pz = cx, cy, cz


@njit(cache=True, parallel=True, fastmath=True)
def resample(P, L, M, out, ease):
    """M points between the root and arc length L[i] (never beyond the tip). ease > 1 packs points toward the root."""
    K = P.shape[1]
    for i in prange(len(P)):
        A = np.empty(K)
        A[0] = 0.0
        for k in range(1, K):
            A[k] = A[k - 1] + math.sqrt((P[i, k, 0] - P[i, k - 1, 0]) ** 2 + (P[i, k, 1] - P[i, k - 1, 1]) ** 2 + (P[i, k, 2] - P[i, k - 1, 2]) ** 2)
        e = min(L[i], A[K - 1] * .9999)
        L[i] = e
        j = 0
        for m in range(M):
            t = e * (m / (M - 1)) ** ease
            while j < K - 2 and A[j + 1] < t:
                j += 1
            f = (t - A[j]) / max(A[j + 1] - A[j], 1e-9)
            f = min(max(f, 0.0), 1.0)
            for d in range(3):
                out[i, m, d] = P[i, j, d] * (1 - f) + P[i, j + 1, d] * f


@njit(cache=True, parallel=True, fastmath=True)
def resample_rooted(P, L, M, out, a, clear, gh, oh, ih, gb, ob, ib):
    """Like resample, with three extra points close to the root (a metres and on) that stand clear of the skin. Without them the first piece of a long
    hair is a centimetre long, grazes under the skin, and every parting and hairline looks bare."""
    K = P.shape[1]
    for i in prange(len(P)):
        A = np.empty(K)
        A[0] = 0.0
        for k in range(1, K):
            A[k] = A[k - 1] + math.sqrt((P[i, k, 0] - P[i, k - 1, 0]) ** 2 + (P[i, k, 1] - P[i, k - 1, 1]) ** 2 + (P[i, k, 2] - P[i, k - 1, 2]) ** 2)
        e = min(L[i], A[K - 1] * .9999)
        L[i] = e
        rooted = M > 9 and e / (M - 1) > 1.3 * a
        j = 0
        for m in range(M):
            if not rooted:
                t = e * m / (M - 1)
            elif m < 4:
                t = a * (0.0 if m == 0 else 1.0 if m == 1 else 2.6 if m == 2 else 5.0)
            else:
                t = 5.0 * a + (e - 5.0 * a) * (m - 3) / (M - 4)
            while j < K - 2 and A[j + 1] < t:
                j += 1
            f = (t - A[j]) / max(A[j + 1] - A[j], 1e-9)
            f = min(max(f, 0.0), 1.0)
            x, y, z = (P[i, j, 0] * (1 - f) + P[i, j + 1, 0] * f, P[i, j, 1] * (1 - f) + P[i, j + 1, 1] * f, P[i, j, 2] * (1 - f) + P[i, j + 1, 2] * f)
            if rooted and 0 < m < 5:
                d, nx, ny, nz = dist(gh, oh, ih, gb, ob, ib, x, y, z)
                push = clear * (.7 + .3 * m) - d
                if push > 0:
                    x, y, z = x + nx * push, y + ny * push, z + nz * push
            out[i, m, 0], out[i, m, 1], out[i, m, 2] = x, y, z


@njit(cache=True, parallel=True, fastmath=True)
def upsample(P, M, out):
    """Catmull-Rom to M points per strand (same uniform parameter)."""
    K = P.shape[1]
    for i in prange(len(P)):
        for m in range(M):
            f = m / (M - 1) * (K - 1)
            a = min(int(f), K - 2)
            f -= a
            i0, i1, i2, i3 = max(a - 1, 0), a, a + 1, min(a + 2, K - 1)
            for d in range(3):
                p0, p1, p2, p3 = P[i, i0, d], P[i, i1, d], P[i, i2, d], P[i, i3, d]
                out[i, m, d] = p1 + .5 * f * (p2 - p0 + f * (2 * p0 - 5 * p1 + 4 * p2 - p3 + f * (3 * (p1 - p2) + p3 - p0)))


@njit(cache=True, parallel=True, fastmath=True)
def splat(X, R, C, W, H, zbuf, rgb, tan, bands, aid, ids):
    """Rasterise strands. X (S, K, 3): pixel x, pixel y (down), depth (smaller = nearer); R radius in pixels; C (S, K, k) values to write."""
    S, K, nc = X.shape[0], X.shape[1], C.shape[2]
    for b in prange(bands):
        y0, y1 = H * b // bands, H * (b + 1) // bands
        for i in range(S):
            for k in range(K - 1):
                ax, ay, az, bx, by, bz = X[i, k, 0], X[i, k, 1], X[i, k, 2], X[i, k + 1, 0], X[i, k + 1, 1], X[i, k + 1, 2]
                r = .5 * (R[i, k] + R[i, k + 1])
                if max(ay, by) + r + 1 < y0 or min(ay, by) - r - 1 > y1 or max(ax, bx) < -1 or min(ax, bx) > W + 1:
                    continue
                ex, ey = bx - ax, by - ay
                n = int(max(abs(ex), abs(ey))) + 1
                ln = math.sqrt(ex * ex + ey * ey) + 1e-9
                cov = max(2 * r, 1e-4)
                for q in range(n):
                    t = (q + .5) / n
                    x, y, z = ax + ex * t, ay + ey * t, az + (bz - az) * t
                    if cov < 1:  # thinner than a pixel: hit it with the matching chance
                        h = math.sin(x * 12.9898 + y * 78.233 + i * 37.719) * 43758.5453
                        if h - math.floor(h) > cov:
                            continue
                        w = 0
                    else:
                        w = int(r)
                    for o in range(-w, w + 1):
                        if abs(ex) > abs(ey):
                            px, py = int(x), int(y + o)
                        else:
                            px, py = int(x + o), int(y)
                        if y0 <= py < y1 and 0 <= px < W and z < zbuf[py, px]:
                            zbuf[py, px] = z
                            tan[py, px, 0], tan[py, px, 1] = ex / ln, ey / ln
                            if aid:
                                ids[py, px] = i
                            for c in range(nc):
                                rgb[py, px, c] = C[i, k, c] * (1 - t) + C[i, k + 1, c] * t
