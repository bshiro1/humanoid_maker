"""Reduces a mesh to very few triangles (quadric errors, best new places for the points).

Unlike hm/lod.py it needs no picture coordinates, joins and removes small loose parts and goes down to a handful of triangles:
made for flat colours, where only the shape counts."""
from __future__ import annotations

import heapq

import numba as nb
import numpy as np


@nb.njit(cache=True)
def _best(Q, V, u, v, lu, lv):
    """Place with the smallest error for the pair u, v: (error, x, y, z)."""
    q = Q[u] + Q[v]
    mx, my, mz = .5 * (V[u, 0] + V[v, 0]), .5 * (V[u, 1] + V[v, 1]), .5 * (V[u, 2] + V[v, 2])
    if lu or lv:
        k = u if lu else v
        x, y, z = V[k, 0], V[k, 1], V[k, 2]
    else:
        e = 2e-3 * (q[0] + q[4] + q[7]) + 1e-18
        a, b, c, d, f, i = q[0] + e, q[1], q[2], q[4] + e, q[5], q[7] + e
        r0, r1, r2 = e * mx - q[3], e * my - q[6], e * mz - q[8]
        A, B, C = d * i - f * f, c * f - b * i, b * f - c * d
        det = a * A + b * B + c * C
        if abs(det) < 1e-40:
            x, y, z = mx, my, mz
        else:
            x = (A * r0 + B * r1 + C * r2) / det
            y = (B * r0 + (a * i - c * c) * r1 + (b * c - a * f) * r2) / det
            z = (C * r0 + (b * c - a * f) * r1 + (a * d - b * b) * r2) / det
            l2 = (V[u, 0] - V[v, 0]) ** 2 + (V[u, 1] - V[v, 1]) ** 2 + (V[u, 2] - V[v, 2]) ** 2
            if (x - mx) ** 2 + (y - my) ** 2 + (z - mz) ** 2 > 2.0 * l2:
                x, y, z = mx, my, mz
    err = q[0] * x * x + q[4] * y * y + q[7] * z * z + 2 * (q[1] * x * y + q[2] * x * z + q[5] * y * z + q[3] * x + q[6] * y + q[8] * z) + q[9]
    return max(err, 0.0), x, y, z


@nb.njit(cache=True)
def _flips(V, T, live, head, nxt, u, v, x, y, z, nmin):
    """Would a triangle around u (without v) turn over or become a needle when u goes to x, y, z?"""
    c = head[u]
    while c >= 0:
        t, k = c // 3, c % 3
        c = nxt[c]
        if not live[t]:
            continue
        a, b = T[t, (k + 1) % 3], T[t, (k + 2) % 3]
        if a == v or b == v:
            continue
        e0, e1, e2 = V[b, 0] - V[a, 0], V[b, 1] - V[a, 1], V[b, 2] - V[a, 2]
        o0, o1, o2 = V[u, 0] - V[a, 0], V[u, 1] - V[a, 1], V[u, 2] - V[a, 2]
        n0, n1, n2 = x - V[a, 0], y - V[a, 1], z - V[a, 2]
        a0, a1, a2 = e1 * o2 - e2 * o1, e2 * o0 - e0 * o2, e0 * o1 - e1 * o0
        b0, b1, b2 = e1 * n2 - e2 * n1, e2 * n0 - e0 * n2, e0 * n1 - e1 * n0
        la, lb = np.sqrt(a0 * a0 + a1 * a1 + a2 * a2), np.sqrt(b0 * b0 + b1 * b1 + b2 * b2)
        long = max(e0 * e0 + e1 * e1 + e2 * e2, n0 * n0 + n1 * n1 + n2 * n2)
        was = max(e0 * e0 + e1 * e1 + e2 * e2, o0 * o0 + o1 * o1 + o2 * o2)
        if lb < .03 * long and lb < la and la > .05 * was:
            return True
        if a0 * b0 + a1 * b1 + a2 * b2 < nmin * la * lb:
            return True
    return False


@nb.njit(cache=True)
def _run(V, T, Q, S, target, nmin, even, lock, into):
    nv, nt = len(V), len(T)
    head, nxt = np.full(nv, -1, np.int64), np.full(3 * nt, -1, np.int64)
    live, dead, ver = np.ones(nt, np.bool_), np.zeros(nv, np.bool_), np.zeros(nv, np.int64)
    n = 0
    heap = [(0.0, 0, 0, 0, 0)]
    heap.pop()
    for t in range(nt):
        if T[t, 0] == T[t, 1] or T[t, 1] == T[t, 2] or T[t, 2] == T[t, 0]:
            live[t] = False
            continue
        n += 1
        for k in range(3):
            c = 3 * t + k
            nxt[c] = head[T[t, k]]
            head[T[t, k]] = c
    for t in range(nt):
        if live[t]:
            for k in range(3):
                a, b = T[t, k], T[t, (k + 1) % 3]
                u, v = min(a, b), max(a, b)
                if lock[u] and lock[v]:
                    continue
                l2 = (V[u, 0] - V[v, 0]) ** 2 + (V[u, 1] - V[v, 1]) ** 2 + (V[u, 2] - V[v, 2]) ** 2
                heapq.heappush(heap, (_best(Q, V, u, v, lock[u], lock[v])[0] + even * l2 * (S[u] + S[v]), u, v, 0, 0))
    while n > target and len(heap):
        _, u, v, a, b = heapq.heappop(heap)
        if dead[u] or dead[v] or ver[u] != a or ver[v] != b:
            continue
        if lock[v]:
            u, v = v, u
        _, x, y, z = _best(Q, V, u, v, lock[u], lock[v])
        ok = False
        for turn in range(2):
            if turn == 1:
                if lock[u]:
                    break
                x, y, z = .5 * (V[u, 0] + V[v, 0]), .5 * (V[u, 1] + V[v, 1]), .5 * (V[u, 2] + V[v, 2])
            if not _flips(V, T, live, head, nxt, u, v, x, y, z, nmin) and not _flips(V, T, live, head, nxt, v, u, x, y, z, nmin):
                ok = True
                break
        if not ok:
            continue
        V[u, 0], V[u, 1], V[u, 2] = x, y, z
        Q[u] += Q[v]
        S[u] += S[v]
        dead[v] = True
        into[v] = u
        c, last = head[v], -1
        while c >= 0:
            t = c // 3
            if live[t]:
                if T[t, 0] == u or T[t, 1] == u or T[t, 2] == u:
                    live[t] = False
                    n -= 1
                else:
                    T[t, c % 3] = u
            last = c
            c = nxt[c]
        if last >= 0:
            nxt[last] = head[u]
            head[u] = head[v]
        # drop dead corners, and triangles that are there twice
        prev, c = -1, head[u]
        while c >= 0:
            if not live[c // 3]:
                if prev < 0:
                    head[u] = nxt[c]
                else:
                    nxt[prev] = nxt[c]
            else:
                prev = c
            c = nxt[c]
        c = head[u]
        while c >= 0:
            t, k = c // 3, c % 3
            d = nxt[c]
            while d >= 0 and live[t]:
                s, j = d // 3, d % 3
                if live[s]:
                    a0, a1, b0, b1 = T[t, (k + 1) % 3], T[t, (k + 2) % 3], T[s, (j + 1) % 3], T[s, (j + 2) % 3]
                    if a0 == b0 and a1 == b1:  # (two that look away from each other stay: a thin sheet has two sides)
                        live[s] = False
                        n -= 1
                d = nxt[d]
            c = nxt[c]
        ver[u] += 1
        c = head[u]
        while c >= 0:
            t = c // 3
            if live[t]:
                for k in range(1, 3):
                    w = T[t, (c % 3 + k) % 3]
                    if lock[u] and lock[w]:
                        continue
                    l2 = (V[u, 0] - V[w, 0]) ** 2 + (V[u, 1] - V[w, 1]) ** 2 + (V[u, 2] - V[w, 2]) ** 2
                    heapq.heappush(heap, (_best(Q, V, u, w, lock[u], lock[w])[0] + even * l2 * (S[u] + S[w]), u, w, ver[u], ver[w]))
            c = nxt[c]
    return live


def simplify(V, T, target, group=None, lock=None, border=1.0, between=.5, even=2e-3, weight=None, limits=(.15, -.35, -1.1)):
    """V (n, 3), T (m, 3) -> (new places of all points, triangles, which old triangle each one was, point -> point it was joined with).

    group: number per triangle, lines between groups are kept (between = how strongly), border: the same for open edges.
    lock: points that must stay. weight: importance per triangle. Points that lie on each other should be welded before."""
    V, T = np.array(V, np.float64), np.array(T, np.int64).reshape(-1, 3)
    n = len(V)
    into, face = np.arange(n), np.arange(len(T))
    lock = np.zeros(n, bool) if lock is None else np.asarray(lock, bool)
    mid = V.mean(0)
    size = max(float(np.ptp(V, axis=0).max()), 1e-9)
    V = (V - mid) / size
    for nmin in limits:
        if len(T) <= target:
            break
        a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
        N = np.cross(b - a, c - a)
        l = np.linalg.norm(N, axis=1)
        N = N / np.maximum(l, 1e-20)[:, None]
        w = .5 * l * (1 if weight is None else np.asarray(weight, float)[face])
        Q, S = np.zeros((n, 10)), np.zeros(n)

        def put(i, N, d, w):
            q = np.stack([N[:, 0] ** 2, N[:, 0] * N[:, 1], N[:, 0] * N[:, 2], N[:, 0] * d, N[:, 1] ** 2, N[:, 1] * N[:, 2], N[:, 1] * d, N[:, 2] ** 2, N[:, 2] * d, d * d], 1) * w[:, None]
            np.add.at(Q, i, q)

        d = -(N * a).sum(1)
        for k in range(3):
            put(T[:, k], N, d, w)
            np.add.at(S, T[:, k], w)
        # open edges and lines between colours: a plane that stands on the face
        E = np.concatenate([np.stack([T[:, k], T[:, (k + 1) % 3], np.arange(len(T))], 1) for k in range(3)])
        lo, hi = np.minimum(E[:, 0], E[:, 1]), np.maximum(E[:, 0], E[:, 1])
        _, inv, cnt = np.unique(lo * n + hi, return_inverse=True, return_counts=True)
        s = np.where(cnt[inv] == 1, border, 0.0)
        if group is not None:
            g = np.asarray(group)[face][E[:, 2]]
            mn, mx = np.full(len(cnt), np.iinfo(np.int64).max), np.full(len(cnt), np.iinfo(np.int64).min)
            np.minimum.at(mn, inv, g), np.maximum.at(mx, inv, g)
            s = np.maximum(s, np.where(mn[inv] != mx[inv], between, 0))
        m = np.nonzero(s > 0)[0]
        if len(m):
            p, q, f = V[E[m, 0]], V[E[m, 1]], E[m, 2]
            r = np.cross(q - p, N[f])
            L = np.linalg.norm(r, axis=1)
            r = r / np.maximum(L, 1e-20)[:, None]
            wt = s[m] * L * L * (1 if weight is None else np.asarray(weight, float)[face[f]])
            for i in (E[m, 0], E[m, 1]):
                put(i, r, -(r * p).sum(1), wt)
        T = np.ascontiguousarray(T)
        live = _run(V, T, Q, S, int(target), float(nmin), float(even), lock, into)
        T, face = T[live], face[live]
    while True:  # follow the chain of joins
        j = into[into]
        if (j == into).all():
            break
        into = j
    return V * size + mid, T, face, into


def weld(V, step=2e-5):
    """Points that lie on each other: (first point of every place, number of the place per point)."""
    _, first, inv = np.unique(np.round(np.asarray(V) / step).astype(np.int64), axis=0, return_index=True, return_inverse=True)
    return first, inv.reshape(-1)
