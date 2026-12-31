"""Fewer triangles, same model: quadric simplification by half-edge collapse.

Every surviving vertex is one of the original vertices, so skin weights, expressions, UVs and any other per-vertex data
stay exact: just index them with `LOD.vertices`. UV seams, open borders and material borders keep their shape.

    L = simplify(V, F, uv, uvF, target=8000, importance=w, mirror=b.mirror)
    V[L.vertices], L.F, uv[L.uvs], L.uvF, fmat[L.face_source]
"""
from __future__ import annotations

import dataclasses
import heapq

import numba as nb
import numpy as np

from . import geom


@dataclasses.dataclass
class LOD:
    vertices: np.ndarray  # ids of the kept vertices in the input
    F: np.ndarray  # (m, 4) into `vertices`, triangles (last index repeated)
    uvs: np.ndarray  # ids of the kept uvs in the input
    uvF: np.ndarray  # (m, 4) into `uvs`
    face_source: np.ndarray  # input face each triangle came from
    error: float  # largest accepted collapse error in metres


@nb.njit(cache=True)
def _add_plane(Q, v, a, b, c, d, w):
    Q[v, 0] += w * a * a; Q[v, 1] += w * a * b; Q[v, 2] += w * a * c; Q[v, 3] += w * a * d
    Q[v, 4] += w * b * b; Q[v, 5] += w * b * c; Q[v, 6] += w * b * d
    Q[v, 7] += w * c * c; Q[v, 8] += w * c * d; Q[v, 9] += w * d * d
    Q[v, 10] += w


@nb.njit(cache=True)
def _err(Q, u, v, p, size):
    """Mean squared distance to the surface that u and v stand for. size > 0: the sum over that surface instead, in units of `size` square metres."""
    x, y, z = p[0], p[1], p[2]
    q0 = Q[u, 0] + Q[v, 0]; q1 = Q[u, 1] + Q[v, 1]; q2 = Q[u, 2] + Q[v, 2]; q3 = Q[u, 3] + Q[v, 3]; q4 = Q[u, 4] + Q[v, 4]
    q5 = Q[u, 5] + Q[v, 5]; q6 = Q[u, 6] + Q[v, 6]; q7 = Q[u, 7] + Q[v, 7]; q8 = Q[u, 8] + Q[v, 8]; q9 = Q[u, 9] + Q[v, 9]
    e = q0 * x * x + 2 * q1 * x * y + 2 * q2 * x * z + 2 * q3 * x + q4 * y * y + 2 * q5 * y * z + 2 * q6 * y + q7 * z * z + 2 * q8 * z + q9
    return max(e, 0.0) / (size if size > 0 else max(Q[u, 10] + Q[v, 10], 1e-20))


@nb.njit(cache=True)
def _nrm(a, b, c):
    ux, uy, uz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    vx, vy, vz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    return uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx


@nb.njit(cache=True)
def _uva(a, b, c):
    return (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])


@nb.njit(cache=True)
def _corners(u, head, nxt, dead, T, out):
    """Live triangles of u; also unlinks dead ones."""
    n, prev, k = 0, -1, head[u]
    while k >= 0:
        t = k // 3
        if dead[t]:
            if prev < 0:
                head[u] = nxt[k]
            else:
                nxt[prev] = nxt[k]
        else:
            if n < len(out):
                out[n] = k
            n += 1
            prev = k
        k = nxt[k]
    return min(n, len(out))


@nb.njit(cache=True)
def _allowed(u, v, V, UV, T, TU, head, nxt, dead, kind, edge_special, nmin, b1, b2):
    """Can u move onto v? edge_special: is u-v a seam or border edge."""
    if kind[u] == 2:
        return False
    if kind[u] == 1 and not edge_special:
        return False
    n1 = _corners(u, head, nxt, dead, T, b1)
    n2 = _corners(v, head, nxt, dead, T, b2)
    if n1 >= len(b1) or n2 >= len(b2):
        return False
    # link condition: neighbours shared by u and v must be exactly the tips of the removed triangles
    shared = 0
    for i in range(n1):
        t = b1[i] // 3
        if T[t, 0] == v or T[t, 1] == v or T[t, 2] == v:
            shared += 1
    common = 0
    for i in range(n1):
        t, c = b1[i] // 3, b1[i] % 3
        for s in (1, 2):
            w = T[t, (c + s) % 3]
            if w == v:
                continue
            seen = False  # count each neighbour once
            for i2 in range(i + 1):
                t2, c2 = b1[i2] // 3, b1[i2] % 3
                for s2 in (1, 2):
                    if i2 == i and s2 >= s:
                        break
                    if T[t2, (c2 + s2) % 3] == w:
                        seen = True
            if seen:
                continue
            for j in range(n2):
                q = b2[j] // 3
                if T[q, 0] == w or T[q, 1] == w or T[q, 2] == w:
                    common += 1
                    break
    if common != shared or shared == 0:
        return False
    if n1 == shared:  # would delete the last triangles of this patch
        return False
    pv = V[v]
    for i in range(n1):
        t, c = b1[i] // 3, b1[i] % 3
        if T[t, 0] == v or T[t, 1] == v or T[t, 2] == v:
            continue
        a, b = T[t, (c + 1) % 3], T[t, (c + 2) % 3]
        ox, oy, oz = _nrm(V[u], V[a], V[b])
        nx, ny, nz = _nrm(pv, V[a], V[b])
        lo, ln = np.sqrt(ox * ox + oy * oy + oz * oz), np.sqrt(nx * nx + ny * ny + nz * nz)
        # longest edge, to refuse slivers
        l2 = max((pv[0] - V[a][0]) ** 2 + (pv[1] - V[a][1]) ** 2 + (pv[2] - V[a][2]) ** 2, (pv[0] - V[b][0]) ** 2 + (pv[1] - V[b][1]) ** 2 + (pv[2] - V[b][2]) ** 2)
        if ln < 0.035 * l2:
            return False
        if ox * nx + oy * ny + oz * nz < nmin * lo * ln:
            return False
        # the uv triangle must not flip either
        m = -1
        for j in range(n1):
            q, d = b1[j] // 3, b1[j] % 3
            if (T[q, 0] == v or T[q, 1] == v or T[q, 2] == v) and TU[q, d] == TU[t, c]:
                for e in range(3):
                    if T[q, e] == v:
                        m = TU[q, e]
        if m < 0:
            return False
        ua, ub = UV[TU[t, (c + 1) % 3]], UV[TU[t, (c + 2) % 3]]
        was, now = _uva(UV[TU[t, c]], ua, ub), _uva(UV[m], ua, ub)
        if was * now <= 0 and was != 0:  # without a picture every one of these areas is 0
            return False
    return True


@nb.njit(cache=True)
def _best(u, V, UV, T, TU, Q, imp, head, nxt, dead, kind, mirror, nmin, sharp, size, b1, b2, b3):
    n = _corners(u, head, nxt, dead, T, b3)
    bc, bv = np.inf, -1
    if kind[u] == 2 or n >= len(b3):
        return bc, bv
    for i in range(n):
        t, c = b3[i] // 3, b3[i] % 3
        for s in (1, 2):
            v = T[t, (c + s) % 3]
            if len(mirror) and mirror[u] == u and mirror[v] != v:
                continue
            if len(mirror) and mirror[u] == v:
                continue
            l2 = (V[u][0] - V[v][0]) ** 2 + (V[u][1] - V[v][1]) ** 2 + (V[u][2] - V[v][2]) ** 2
            e = _err(Q, u, v, V[v], size) * max(imp[u], .25 * imp[v]) + sharp * l2 * imp[u]
            if e >= bc:
                continue
            sp = False
            if kind[u] == 1:  # is this a seam or border edge?
                cnt, ua, ub = 0, -1, -1
                sp = False
                for j in range(n):
                    q, d = b3[j] // 3, b3[j] % 3
                    for e2 in range(3):
                        if T[q, e2] == v:
                            if cnt == 0:
                                ua, ub = TU[q, d], TU[q, e2]
                            elif TU[q, d] != ua or TU[q, e2] != ub:
                                sp = True
                            cnt += 1
                if cnt == 1:
                    sp = True
                if not sp:
                    continue
                if kind[v] == 0:
                    continue
            if _allowed(u, v, V, UV, T, TU, head, nxt, dead, kind, sp, nmin, b1, b2):
                bc, bv = e, v
    return bc, bv


@nb.njit(cache=True)
def _collapse(u, v, T, TU, head, nxt, dead, b1):
    n = _corners(u, head, nxt, dead, T, b1)
    # uv of u -> uv of v on the same side
    mu, mv, k = np.zeros(8, np.int32), np.zeros(8, np.int32), 0
    removed = 0
    for i in range(n):
        t, c = b1[i] // 3, b1[i] % 3
        for e in range(3):
            if T[t, e] == v and k < 8:
                mu[k], mv[k] = TU[t, c], TU[t, e]
                k += 1
                dead[t] = True
                removed += 1
    for i in range(n):
        t, c = b1[i] // 3, b1[i] % 3
        if dead[t]:
            continue
        T[t, c] = v
        for j in range(k):
            if mu[j] == TU[t, c]:
                TU[t, c] = mv[j]
                break
        nxt[b1[i]] = head[v]
        head[v] = b1[i]
    head[u] = -1
    return removed


@nb.njit(cache=True)
def _run(V, UV, T, TU, Q, imp, kind, mirror, target, max_err, nmin, sharp, size):
    nv, nt = len(V), len(T)
    head, nxt = np.full(nv, -1, np.int32), np.full(3 * nt, -1, np.int32)
    for t in range(nt):
        for c in range(3):
            nxt[3 * t + c] = head[T[t, c]]
            head[T[t, c]] = 3 * t + c
    dead, gone = np.zeros(nt, np.bool_), np.zeros(nv, np.bool_)
    b1, b2, b3, ring = np.zeros(96, np.int32), np.zeros(96, np.int32), np.zeros(96, np.int32), np.zeros(400, np.int32)
    stamp = np.zeros(nv, np.int64)
    heap = [(0.0, np.int64(0), np.int64(0), np.int64(-1))]
    heap.pop()
    for u in range(nv):
        if head[u] >= 0:
            c, v = _best(u, V, UV, T, TU, Q, imp, head, nxt, dead, kind, mirror, nmin, sharp, size, b1, b2, b3)
            if v >= 0:
                heap.append((c, np.int64(u), np.int64(0), np.int64(v)))
    heapq.heapify(heap)
    live, worst = nt, 0.0
    sym = len(mirror) > 0
    while live > target and heap:
        c, u, s, v = heapq.heappop(heap)
        if gone[u] or gone[v] or s != stamp[u]:
            continue
        if c > max_err:
            break
        pairs = 1
        mu = mv = -1
        if sym and mirror[u] != u:
            mu, mv = mirror[u], mirror[v]
            if gone[mu] or gone[mv] or kind[mu] == 2:
                continue
            pairs = 2
        ok = True
        for k in range(pairs):
            a, b = (u, v) if k == 0 else (mu, mv)
            # check again, neighbours may have changed; a pair is only collapsed when both sides can
            c2, v2 = _best(a, V, UV, T, TU, Q, imp, head, nxt, dead, kind, mirror, nmin, sharp, size, b1, b2, b3)
            if v2 != b:
                if k == 0:
                    ok = False
                    if v2 >= 0:
                        stamp[u] += 1
                        heapq.heappush(heap, (c2, np.int64(u), stamp[u], np.int64(v2)))
                    break
                n = _corners(a, head, nxt, dead, T, b3)
                sp = kind[a] == 1
                if not _allowed(a, b, V, UV, T, TU, head, nxt, dead, kind, sp, nmin, b1, b2):
                    ok = False
                    break
        if not ok:
            continue
        for k in range(pairs):
            a, b = (u, v) if k == 0 else (mu, mv)
            live -= _collapse(a, b, T, TU, head, nxt, dead, b1)
            gone[a] = True
            for i in range(11):
                Q[b, i] += Q[a, i]
            imp[b] = max(imp[b], imp[a] * .9)
        worst = max(worst, c)
        for k in range(pairs):
            b = v if k == 0 else mv
            n = _corners(b, head, nxt, dead, T, b1)
            m = 1
            ring[0] = b
            for i in range(n):
                t, cc = b1[i] // 3, b1[i] % 3
                for s2 in (1, 2):
                    if m < len(ring):
                        ring[m] = T[t, (cc + s2) % 3]
                        m += 1
            for i in range(m):
                w = ring[i]
                dup = False
                for j in range(i):
                    if ring[j] == w:
                        dup = True
                        break
                if dup or gone[w]:
                    continue
                c2, v2 = _best(w, V, UV, T, TU, Q, imp, head, nxt, dead, kind, mirror, nmin, sharp, size, b2, b3, b1)
                stamp[w] += 1
                if v2 >= 0:
                    heapq.heappush(heap, (c2, np.int64(w), stamp[w], np.int64(v2)))
    return dead, worst


def simplify(V, F, uv=None, uvF=None, target=5000, importance=None, mirror=None, lock=None, fmat=None, max_error=1e9, border_weight=6.0, normal_limit=0.25, even=2e-4, total=False) -> LOD:
    """target: triangle count. importance: per-vertex weight (1 = normal, 10 = keep detail here, 0.2 = spend less).
    mirror: index of the opposite vertex, keeps the result symmetrical. lock: bool mask of vertices that must stay.
    even: larger values prefer evenly sized triangles over the tightest fit.
    total: count the error of the whole surface that a point stands for and not its mean. Better for few triangles: small detail goes first and large areas keep their shape."""
    V = np.ascontiguousarray(V, np.float64)
    F = geom.as_quads(F)
    if uv is None:
        uv, uvF = np.zeros((len(V), 2)), F
        flat = True
    else:
        flat = False
    T, src = geom.triangulate(F)
    TU, _ = geom.triangulate(geom.as_quads(uvF))
    T, TU = T.astype(np.int32).copy(), TU.astype(np.int32).copy()
    UV = np.ascontiguousarray(uv, np.float64)
    if flat:  # nothing that could flip
        UV = np.zeros((len(V), 2))
    nv = len(V)
    imp = np.ones(nv) if importance is None else np.asarray(importance, np.float64).copy()
    # planes
    a, b, c = V[T[:, 0]], V[T[:, 1]], V[T[:, 2]]
    n = np.cross(b - a, c - a)
    area = np.linalg.norm(n, axis=1)
    n = n / np.maximum(area, 1e-20)[:, None]
    Q = np.zeros((nv, 11))
    _planes(Q, T, n, -np.einsum("ij,ij->i", n, a), area / 2)
    # special edges: borders, uv seams, material borders
    E = np.concatenate([T[:, [0, 1]], T[:, [1, 2]], T[:, [2, 0]]])
    EU = np.concatenate([TU[:, [0, 1]], TU[:, [1, 2]], TU[:, [2, 0]]])
    ti = np.tile(np.arange(len(T)), 3)
    sw = E[:, 0] > E[:, 1]
    E[sw], EU[sw] = E[sw][:, ::-1], EU[sw][:, ::-1]
    o = np.lexsort((E[:, 1], E[:, 0]))
    E, EU, ti = E[o], EU[o], ti[o]
    new = np.r_[True, np.any(E[1:] != E[:-1], 1)]
    gid = np.cumsum(new) - 1
    cnt = np.bincount(gid)
    first = np.nonzero(new)[0]
    border = cnt == 1
    many = cnt > 2
    two = np.nonzero(cnt == 2)[0]
    seam = np.zeros(len(cnt), bool)
    f0, f1 = first[two], first[two] + 1
    seam[two] = np.any(EU[f0] != EU[f1], 1)
    if fmat is not None:
        fm = np.asarray(fmat)[src]
        seam[two] |= fm[ti[f0]] != fm[ti[f1]]
        # a material border that is not a uv seam: treat its vertices as locked corners unless they lie on it
    special = border | seam | many
    ends = E[first[special]]
    deg = np.bincount(ends.ravel(), minlength=nv)
    kind = np.zeros(nv, np.int32)
    kind[deg > 0] = 1
    kind[(deg > 0) & (deg != 2)] = 2
    kind[np.unique(E[first[many]].ravel())] = 2
    if fmat is not None:  # vertices where a material border is not also a uv seam cannot use the seam rule
        mb = np.zeros(len(cnt), bool)
        mb[two] = (fm[ti[f0]] != fm[ti[f1]]) & ~np.any(EU[f0] != EU[f1], 1)
        kind[np.unique(E[first[mb]].ravel())] = 2
    if lock is not None:
        kind[np.asarray(lock)] = 2
    # constraint planes along special edges hold their curve in place
    se = first[special]
    p, q, nn = V[E[se, 0]], V[E[se, 1]], n[ti[se]]
    d = q - p
    ln = np.linalg.norm(d, axis=1)
    m = np.cross(d / np.maximum(ln, 1e-20)[:, None], nn)
    _edge_planes(Q, E[se], m, -np.einsum("ij,ij->i", m, p), ln * ln * border_weight)
    mir = np.zeros(0, np.int32) if mirror is None else np.asarray(mirror, np.int32)
    dead, worst = _run(V, UV, T, TU, Q, imp, kind, mir, int(target), float(max_error) ** 2, float(normal_limit), float(even), float(area.sum() / 2 / max(target, 1)) if total else 0.0)
    k = ~dead
    vid, f = np.unique(T[k], return_inverse=True)
    uid, uf = np.unique(TU[k], return_inverse=True)
    f, uf = f.reshape(-1, 3), uf.reshape(-1, 3)
    return LOD(vid, geom.as_quads(f), uid, geom.as_quads(uf), src[k], float(np.sqrt(worst)))


@nb.njit(cache=True)
def _planes(Q, T, n, d, w):
    for t in range(len(T)):
        for c in range(3):
            _add_plane(Q, T[t, c], n[t, 0], n[t, 1], n[t, 2], d[t], w[t])


@nb.njit(cache=True)
def _edge_planes(Q, E, n, d, w):
    for t in range(len(E)):
        for c in range(2):
            _add_plane(Q, E[t, c], n[t, 0], n[t, 1], n[t, 2], d[t], w[t])
            Q[E[t, c], 10] -= w[t]  # these planes constrain, they must not dilute the average
