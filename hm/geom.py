"""Mesh operations used everywhere: normals, subdivision, closest point, ray casts, smoothing, transfer.

Faces are (F, 4) int arrays. A triangle is stored as a quad whose last index repeats the third one,
so every routine deals with a single layout.
"""
from __future__ import annotations

import numba as nb
import numpy as np
import scipy.sparse as sp

from . import noise as _noise  # sets the thread count

# ---------------------------------------------------------------- basics


def is_tri(faces):
    return faces[:, 3] == faces[:, 2]


def triangulate(faces):
    """Returns (tris, face_of_tri). Quads split along 0-2."""
    f = np.asarray(faces)
    if f.shape[1] == 3:
        return f.astype(np.int32), np.arange(len(f), dtype=np.int32)
    t = is_tri(f)
    a = f[:, [0, 1, 2]]
    b = f[~t][:, [0, 2, 3]]
    idx = np.arange(len(f), dtype=np.int32)
    return np.concatenate([a, b]).astype(np.int32), np.concatenate([idx, idx[~t]])


def as_quads(faces):
    f = np.asarray(faces, dtype=np.int32)
    if f.shape[1] == 4:
        return f
    return np.concatenate([f, f[:, 2:3]], axis=1)


def normalize(v, eps=1e-12):
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, eps)


@nb.njit(cache=True, fastmath=True)
def _vnormals(V, T, N):
    for k in range(T.shape[0]):
        a, b, c = T[k, 0], T[k, 1], T[k, 2]
        ux = V[b, 0] - V[a, 0]
        uy = V[b, 1] - V[a, 1]
        uz = V[b, 2] - V[a, 2]
        vx = V[c, 0] - V[a, 0]
        vy = V[c, 1] - V[a, 1]
        vz = V[c, 2] - V[a, 2]
        nx = uy * vz - uz * vy
        ny = uz * vx - ux * vz
        nz = ux * vy - uy * vx
        for q in (a, b, c):
            N[q, 0] += nx
            N[q, 1] += ny
            N[q, 2] += nz
    for i in range(N.shape[0]):
        length = np.sqrt(N[i, 0] ** 2 + N[i, 1] ** 2 + N[i, 2] ** 2)
        if length > 1e-20:
            N[i, 0] /= length
            N[i, 1] /= length
            N[i, 2] /= length


def vertex_normals(V, faces):
    T, _ = triangulate(faces)
    V = np.ascontiguousarray(V, dtype=np.float64)
    N = np.zeros_like(V)
    _vnormals(V, T, N)
    return N.astype(np.float32)


def face_areas(V, faces):
    T, fi = triangulate(faces)
    a = 0.5 * np.linalg.norm(np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]]), axis=1)
    out = np.zeros(len(faces))
    np.add.at(out, fi, a)
    return out


def unique_edges(faces):
    """Returns (edges (E,2) sorted, face_edge (F,4) index into edges, -1 for the missing side of a triangle)."""
    f = np.asarray(faces)
    n = len(f)
    t = is_tri(f)
    pairs = np.stack([f[:, [0, 1]], f[:, [1, 2]], f[:, [2, 3]], f[:, [3, 0]]], axis=1).reshape(-1, 2)
    pairs = np.sort(pairs, axis=1)
    valid = pairs[:, 0] != pairs[:, 1]
    uniq, inv = np.unique(pairs[valid], axis=0, return_inverse=True)
    fe = np.full(n * 4, -1, np.int64)
    fe[valid] = inv.reshape(-1)
    fe = fe.reshape(n, 4)
    assert (fe[~t] >= 0).all()
    return uniq.astype(np.int32), fe


def adjacency(nv, faces):
    """Symmetric 0/1 vertex adjacency (CSR)."""
    e, _ = unique_edges(faces)
    d = np.ones(len(e))
    A = sp.coo_matrix((d, (e[:, 0], e[:, 1])), shape=(nv, nv))
    A = (A + A.T).tocsr()
    A.data[:] = 1.0
    return A


def boundary_edges(faces):
    e, fe = unique_edges(faces)
    cnt = np.bincount(fe[fe >= 0], minlength=len(e))
    return e[cnt == 1]


def laplacian_smooth(V, faces, iterations=10, lam=0.5, mask=None):
    A = adjacency(len(V), faces)
    deg = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    W = sp.diags(1.0 / deg) @ A
    X = np.asarray(V, dtype=np.float64).copy()
    w = lam if mask is None else (lam * np.asarray(mask, dtype=np.float64))[:, None]
    for _ in range(iterations):
        X += w * (W @ X - X)
    return X


def connected_components(nv, faces):
    n, lab = sp.csgraph.connected_components(adjacency(nv, faces), directed=False)
    return n, lab


def compact(V, faces, *per_vertex):
    """Drops vertices no face uses. Returns (V, faces, old_index, *per_vertex)."""
    used = np.unique(np.asarray(faces))
    remap = np.full(len(V), -1, np.int64)
    remap[used] = np.arange(len(used))
    return (V[used], remap[faces].astype(np.int32), used) + tuple(p[used] for p in per_vertex)


# ---------------------------------------------------------------- Catmull-Clark as a linear operator


def subdivide(nv, faces):
    """One Catmull-Clark step.

    Returns (S, new_faces, linear_S). `S @ positions` gives smooth positions; because it is linear the same
    matrix also carries blendshape deltas and skin weights. `linear_S` only splits, for UVs and masks.
    New vertices are ordered: original vertices, edge points, face points.
    """
    f = np.asarray(faces)
    t = is_tri(f)
    nf = len(f)
    e, fe = unique_edges(f)
    ne = len(e)
    corner = np.where(t[:, None] & (np.arange(4) == 3)[None, :], False, True)
    k = np.where(t, 3, 4).astype(np.float64)

    fr = np.repeat(np.arange(nf), 4)[corner.ravel()]
    fc = f.ravel()[corner.ravel()]
    F = sp.csr_matrix((1.0 / k[fr], (fr, fc)), shape=(nf, nv))

    ecount = np.bincount(fe[fe >= 0], minlength=ne)
    bnd = ecount != 2
    mid = sp.csr_matrix((np.full(2 * ne, 0.5), (np.repeat(np.arange(ne), 2), e.ravel())), shape=(ne, nv))
    fr2 = np.repeat(np.arange(nf), 4)[(fe >= 0).ravel()]
    er2 = fe.ravel()[(fe >= 0).ravel()]
    EF = sp.csr_matrix((np.full(len(er2), 0.5), (er2, fr2)), shape=(ne, nf))
    inner = sp.diags((~bnd).astype(float))
    E = sp.diags(bnd.astype(float)) @ mid + inner @ (0.5 * mid + 0.5 * (EF @ F))

    # vertex points
    VE = sp.csr_matrix((np.ones(2 * ne), (e.ravel(), np.repeat(np.arange(ne), 2))), shape=(nv, ne))
    val = np.asarray(VE.sum(1)).ravel()
    VF = sp.csr_matrix((np.ones(len(fr)), (fc, fr)), shape=(nv, nf))
    fval = np.maximum(np.asarray(VF.sum(1)).ravel(), 1)
    is_b = np.zeros(nv, bool)
    is_b[e[bnd].ravel()] = True
    n = np.maximum(val, 1)
    interior = (~is_b) & (val >= 3)
    Vi = sp.diags(np.where(interior, 1.0 / n, 0)) @ (sp.diags(1.0 / fval) @ VF @ F) \
        + sp.diags(np.where(interior, 2.0 / n, 0)) @ (sp.diags(1.0 / n) @ VE @ mid) \
        + sp.diags(np.where(interior, (n - 3.0) / n, 0))
    VEb = VE @ sp.diags(bnd.astype(float))
    nb_ = np.asarray(VEb.sum(1)).ravel()
    reg = is_b & (nb_ == 2)
    Vb = sp.diags(np.where(reg, 0.25, 0)) @ (VEb @ mid) + sp.diags(np.where(reg, 0.5, 0))
    rest = ~(interior | reg)
    Vp = Vi + Vb + sp.diags(rest.astype(float))

    S = sp.vstack([Vp, E, F]).tocsr().astype(np.float32)
    L = sp.vstack([sp.identity(nv), mid, F]).tocsr().astype(np.float32)

    fid = nv + ne + np.arange(nf)
    eid = nv + fe
    quads = []
    for i in range(4):
        prev = (i + 3) % 4
        ok = np.ones(nf, bool) if i < 3 else ~t
        ep = eid[:, prev].copy()
        if i == 0:
            ep = np.where(t, eid[:, 3], ep)  # triangle: side 2 is missing, side 3 closes the loop
        quads.append(np.stack([f[:, i], eid[:, i], fid, ep], axis=1)[ok])
    if t.any():
        q2 = np.stack([f[:, 2], np.where(t, eid[:, 3], eid[:, 2]), fid, eid[:, 1]], axis=1)
        full = np.stack([f[:, 2], eid[:, 2], fid, eid[:, 1]], axis=1)
        quads[2] = np.where(t[:, None], q2, full)
    # keep children of one parent face together, so face ranges and materials survive subdivision
    order = np.concatenate([np.nonzero(np.ones(nf, bool) if i < 3 else ~t)[0] * 4 + i for i in range(4)])
    new = np.concatenate(quads)[np.argsort(order, kind="stable")].astype(np.int32)
    return S, new, L


def child_faces(faces):
    """Parent face index for each face produced by `subdivide`."""
    t = is_tri(np.asarray(faces))
    return np.repeat(np.arange(len(faces)), np.where(t, 3, 4))


# ---------------------------------------------------------------- BVH


@nb.njit(cache=True)
def _build_bvh(cmin, cmax, cen, leaf):
    n = cen.shape[0]
    order = np.arange(n)
    maxn = 2 * n + 1
    bmin = np.empty((maxn, 3))
    bmax = np.empty((maxn, 3))
    left = np.full(maxn, -1, np.int64)
    start = np.zeros(maxn, np.int64)
    count = np.zeros(maxn, np.int64)
    stack = np.empty((128, 3), np.int64)
    top = 0
    stack[0, 0] = 0
    stack[0, 1] = 0
    stack[0, 2] = n
    top = 1
    used = 1
    while top > 0:
        top -= 1
        node, s, e = stack[top, 0], stack[top, 1], stack[top, 2]
        for k in range(3):
            lo = 1e300
            hi = -1e300
            for i in range(s, e):
                q = order[i]
                if cmin[q, k] < lo:
                    lo = cmin[q, k]
                if cmax[q, k] > hi:
                    hi = cmax[q, k]
            bmin[node, k] = lo
            bmax[node, k] = hi
        m = e - s
        if m <= leaf:
            start[node] = s
            count[node] = m
            continue
        ax = 0
        ext = -1.0
        for k in range(3):
            lo = 1e300
            hi = -1e300
            for i in range(s, e):
                v = cen[order[i], k]
                if v < lo:
                    lo = v
                if v > hi:
                    hi = v
            if hi - lo > ext:
                ext = hi - lo
                ax = k
        seg = order[s:e]
        vals = np.empty(m)
        for i in range(m):
            vals[i] = cen[seg[i], ax]
        o = np.argsort(vals)
        order[s:e] = seg[o]
        mid = s + m // 2
        left[node] = used
        stack[top, 0] = used
        stack[top, 1] = s
        stack[top, 2] = mid
        stack[top + 1, 0] = used + 1
        stack[top + 1, 1] = mid
        stack[top + 1, 2] = e
        top += 2
        used += 2
    return order, bmin[:used], bmax[:used], left[:used], start[:used], count[:used]


@nb.njit(cache=True, fastmath=True, inline="always")
def _closest_tri(px, py, pz, a, b, c):
    """Closest point on a triangle, returned as barycentrics (Ericson, Real-Time Collision Detection)."""
    abx, aby, abz = b[0] - a[0], b[1] - a[1], b[2] - a[2]
    acx, acy, acz = c[0] - a[0], c[1] - a[1], c[2] - a[2]
    apx, apy, apz = px - a[0], py - a[1], pz - a[2]
    d1 = abx * apx + aby * apy + abz * apz
    d2 = acx * apx + acy * apy + acz * apz
    if d1 <= 0 and d2 <= 0:
        return 1.0, 0.0, 0.0
    bpx, bpy_, bpz = px - b[0], py - b[1], pz - b[2]
    d3 = abx * bpx + aby * bpy_ + abz * bpz
    d4 = acx * bpx + acy * bpy_ + acz * bpz
    if d3 >= 0 and d4 <= d3:
        return 0.0, 1.0, 0.0
    vc = d1 * d4 - d3 * d2
    if vc <= 0 and d1 >= 0 and d3 <= 0:
        v = d1 / (d1 - d3)
        return 1.0 - v, v, 0.0
    cpx, cpy, cpz = px - c[0], py - c[1], pz - c[2]
    d5 = abx * cpx + aby * cpy + abz * cpz
    d6 = acx * cpx + acy * cpy + acz * cpz
    if d6 >= 0 and d5 <= d6:
        return 0.0, 0.0, 1.0
    vb = d5 * d2 - d1 * d6
    if vb <= 0 and d2 >= 0 and d6 <= 0:
        w = d2 / (d2 - d6)
        return 1.0 - w, 0.0, w
    va = d3 * d6 - d5 * d4
    if va <= 0 and (d4 - d3) >= 0 and (d5 - d6) >= 0:
        w = (d4 - d3) / ((d4 - d3) + (d5 - d6))
        return 0.0, 1.0 - w, w
    denom = 1.0 / (va + vb + vc)
    v = vb * denom
    w = vc * denom
    return 1.0 - v - w, v, w


@nb.njit(cache=True, parallel=True)
def _closest(Q, QN, V, T, TN, order, bmin, bmax, left, start, count, maxd, normal_limit, tri, bary, dist):
    for i in nb.prange(Q.shape[0]):
        px, py, pz = Q[i, 0], Q[i, 1], Q[i, 2]
        best = maxd * maxd
        bt = -1
        b0 = b1 = b2 = 0.0
        stack = np.empty(96, np.int64)
        stack[0] = 0
        top = 1
        while top > 0:
            top -= 1
            node = stack[top]
            d = 0.0
            for k in range(3):
                q = Q[i, k]
                if q < bmin[node, k]:
                    d += (bmin[node, k] - q) ** 2
                elif q > bmax[node, k]:
                    d += (q - bmax[node, k]) ** 2
            if d >= best:
                continue
            if left[node] < 0:
                for j in range(start[node], start[node] + count[node]):
                    t = order[j]
                    if normal_limit > -1.0:
                        if QN[i, 0] * TN[t, 0] + QN[i, 1] * TN[t, 1] + QN[i, 2] * TN[t, 2] < normal_limit:
                            continue
                    a, b, c = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
                    w0, w1, w2 = _closest_tri(px, py, pz, a, b, c)
                    dx = px - (w0 * a[0] + w1 * b[0] + w2 * c[0])
                    dy = py - (w0 * a[1] + w1 * b[1] + w2 * c[1])
                    dz = pz - (w0 * a[2] + w1 * b[2] + w2 * c[2])
                    dd = dx * dx + dy * dy + dz * dz
                    if dd < best:
                        best = dd
                        bt = t
                        b0, b1, b2 = w0, w1, w2
            else:
                L = left[node]
                dl = 0.0
                dr = 0.0
                for k in range(3):
                    q = Q[i, k]
                    ml = 0.5 * (bmin[L, k] + bmax[L, k])
                    mr = 0.5 * (bmin[L + 1, k] + bmax[L + 1, k])
                    dl += (q - ml) ** 2
                    dr += (q - mr) ** 2
                if dl < dr:
                    stack[top] = L + 1
                    stack[top + 1] = L
                else:
                    stack[top] = L
                    stack[top + 1] = L + 1
                top += 2
        tri[i] = bt
        bary[i, 0] = b0
        bary[i, 1] = b1
        bary[i, 2] = b2
        dist[i] = np.sqrt(best)


@nb.njit(cache=True, fastmath=True)
def _raycast_one(ox, oy, oz, dx, dy, dz, tmin, tmax, V, T, order, bmin, bmax, left, start, count, any_hit):
    ix = 1.0 / dx if abs(dx) > 1e-12 else 1e12
    iy = 1.0 / dy if abs(dy) > 1e-12 else 1e12
    iz = 1.0 / dz if abs(dz) > 1e-12 else 1e12
    best = tmax
    hit = -1
    stack = np.empty(96, np.int64)
    stack[0] = 0
    top = 1
    while top > 0:
        top -= 1
        node = stack[top]
        t1 = (bmin[node, 0] - ox) * ix
        t2 = (bmax[node, 0] - ox) * ix
        lo = min(t1, t2)
        hi = max(t1, t2)
        t1 = (bmin[node, 1] - oy) * iy
        t2 = (bmax[node, 1] - oy) * iy
        lo = max(lo, min(t1, t2))
        hi = min(hi, max(t1, t2))
        t1 = (bmin[node, 2] - oz) * iz
        t2 = (bmax[node, 2] - oz) * iz
        lo = max(lo, min(t1, t2))
        hi = min(hi, max(t1, t2))
        if hi < max(lo, tmin) or lo > best:
            continue
        if left[node] < 0:
            for j in range(start[node], start[node] + count[node]):
                t = order[j]
                a, b, c = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
                e1x, e1y, e1z = b[0] - a[0], b[1] - a[1], b[2] - a[2]
                e2x, e2y, e2z = c[0] - a[0], c[1] - a[1], c[2] - a[2]
                hx = dy * e2z - dz * e2y
                hy = dz * e2x - dx * e2z
                hz = dx * e2y - dy * e2x
                det = e1x * hx + e1y * hy + e1z * hz
                if abs(det) < 1e-14:
                    continue
                f = 1.0 / det
                sx, sy, sz = ox - a[0], oy - a[1], oz - a[2]
                u = f * (sx * hx + sy * hy + sz * hz)
                if u < -1e-7 or u > 1.0000001:
                    continue
                qx = sy * e1z - sz * e1y
                qy = sz * e1x - sx * e1z
                qz = sx * e1y - sy * e1x
                v = f * (dx * qx + dy * qy + dz * qz)
                if v < -1e-7 or u + v > 1.0000001:
                    continue
                d = f * (e2x * qx + e2y * qy + e2z * qz)
                if d > tmin and d < best:
                    best = d
                    hit = t
                    if any_hit:
                        return best, hit
        else:
            stack[top] = left[node]
            stack[top + 1] = left[node] + 1
            top += 2
    return best, hit


@nb.njit(cache=True, parallel=True, fastmath=True)
def _raycast(O, D, tmin, tmax, V, T, order, bmin, bmax, left, start, count, dist, tri):
    for i in nb.prange(O.shape[0]):
        d, h = _raycast_one(O[i, 0], O[i, 1], O[i, 2], D[i, 0], D[i, 1], D[i, 2], tmin, tmax,
                            V, T, order, bmin, bmax, left, start, count, False)
        dist[i] = d
        tri[i] = h


@nb.njit(cache=True, parallel=True, fastmath=True)
def _ao(P, N, nrays, maxd, bias, V, T, order, bmin, bmax, left, start, count, out, inward):
    ga = np.pi * (3.0 - np.sqrt(5.0))
    for i in nb.prange(P.shape[0]):
        nx, ny, nz = N[i, 0], N[i, 1], N[i, 2]
        if inward:
            nx, ny, nz = -nx, -ny, -nz
        if abs(nz) < 0.9:
            tx, ty, tz = ny, -nx, 0.0
        else:
            tx, ty, tz = 0.0, nz, -ny
        k = 1.0 / np.sqrt(tx * tx + ty * ty + tz * tz + 1e-20)
        tx, ty, tz = tx * k, ty * k, tz * k
        bx = ny * tz - nz * ty
        by = nz * tx - nx * tz
        bz = nx * ty - ny * tx
        rot = ((i * 2654435761) & 0xFFFF) / 65536.0 * 6.2831853
        acc = 0.0
        for r in range(nrays):
            u = (r + 0.5) / nrays
            c = np.sqrt(1.0 - u)
            s = np.sqrt(u)
            ph = r * ga + rot
            lx, ly = s * np.cos(ph), s * np.sin(ph)
            dx = lx * tx + ly * bx + c * nx
            dy = lx * ty + ly * by + c * ny
            dz = lx * tz + ly * bz + c * nz
            d, h = _raycast_one(P[i, 0] + nx * bias, P[i, 1] + ny * bias, P[i, 2] + nz * bias,
                                dx, dy, dz, 0.0, maxd, V, T, order, bmin, bmax, left, start, count, False)
            if inward:
                acc += d
            elif h < 0:
                acc += 1.0
            else:
                acc += (d / maxd) ** 0.5 * 0.5
        out[i] = acc / nrays


class Surface:
    """A triangle surface with a BVH: closest point, ray casts, ambient occlusion, thickness, attribute transfer."""

    def __init__(self, V, faces, leaf=4):
        self.V = np.ascontiguousarray(V, dtype=np.float64)
        self.T, self.face_of_tri = triangulate(as_quads(faces))
        tv = self.V[self.T]
        self.TN = normalize(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]))
        self._b = _build_bvh(tv.min(1), tv.max(1), tv.mean(1), leaf)

    def closest(self, Q, normals=None, normal_limit=-1.0, max_dist=1e9):
        """Closest point for each query. Returns (tri, bary, dist, point). tri is -1 when nothing qualifies."""
        Q = np.ascontiguousarray(Q, dtype=np.float64)
        n = len(Q)
        QN = np.zeros((n, 3)) if normals is None else np.ascontiguousarray(normals, dtype=np.float64)
        if normals is None:
            normal_limit = -1.0
        tri = np.empty(n, np.int64)
        bary = np.empty((n, 3))
        dist = np.empty(n)
        _closest(Q, QN, self.V, self.T, self.TN, *self._b, float(max_dist), float(normal_limit), tri, bary, dist)
        pts = np.einsum("nk,nkd->nd", bary, self.V[self.T[np.maximum(tri, 0)]])
        return tri, bary, dist, pts

    def raycast(self, O, D, tmin=1e-6, tmax=1e9):
        O = np.ascontiguousarray(O, dtype=np.float64)
        D = np.ascontiguousarray(D, dtype=np.float64)
        dist = np.empty(len(O))
        tri = np.empty(len(O), np.int64)
        _raycast(O, D, float(tmin), float(tmax), self.V, self.T, *self._b, dist, tri)
        return dist, tri

    def ambient_occlusion(self, P, N, rays=48, max_dist=5.0, bias=0.01):
        out = np.empty(len(P))
        _ao(np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(N, dtype=np.float64), int(rays),
            float(max_dist), float(bias), self.V, self.T, *self._b, out, False)
        return out

    def thickness(self, P, N, rays=32, max_dist=6.0, bias=0.01):
        out = np.empty(len(P))
        _ao(np.ascontiguousarray(P, dtype=np.float64), np.ascontiguousarray(N, dtype=np.float64), int(rays),
            float(max_dist), float(bias), self.V, self.T, *self._b, out, True)
        return out

    def signed_distance(self, Q):
        """Positive outside. Sign from the nearest face normal, which is reliable close to the surface."""
        tri, _, dist, pts = self.closest(Q)
        s = np.sign(np.einsum("nd,nd->n", np.asarray(Q) - pts, self.TN[tri]))
        return np.where(s >= 0, dist, -dist), pts, tri


def transfer_matrix(tri, bary, T, nv):
    """Sparse matrix M such that `M @ vertex_data` interpolates vertex data at closest-point hits."""
    n = len(tri)
    ok = tri >= 0
    rows = np.repeat(np.arange(n)[ok], 3)
    return sp.csr_matrix((bary[ok].ravel(), (rows, T[tri[ok]].ravel())), shape=(n, nv))


# ---------------------------------------------------------------- UV rasteriser


@nb.njit(cache=True, fastmath=True)
def _raster(UV, W, H, tri_out, bary_out, y0, y1):
    for t in range(UV.shape[0]):
        ax, ay = UV[t, 0, 0] * W - 0.5, (1.0 - UV[t, 0, 1]) * H - 0.5
        bx, by = UV[t, 1, 0] * W - 0.5, (1.0 - UV[t, 1, 1]) * H - 0.5
        cx, cy = UV[t, 2, 0] * W - 0.5, (1.0 - UV[t, 2, 1]) * H - 0.5
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        lo_y = max(int(np.ceil(min(ay, by, cy) - 0.01)), y0)
        hi_y = min(int(np.floor(max(ay, by, cy) + 0.01)), y1 - 1)
        lo_x = max(int(np.ceil(min(ax, bx, cx) - 0.01)), 0)
        hi_x = min(int(np.floor(max(ax, bx, cx) + 0.01)), W - 1)
        inv = 1.0 / area
        for y in range(lo_y, hi_y + 1):
            for x in range(lo_x, hi_x + 1):
                w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * inv
                w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * inv
                w2 = 1.0 - w0 - w1
                if w0 >= -1e-4 and w1 >= -1e-4 and w2 >= -1e-4:
                    tri_out[y, x] = t
                    bary_out[y, x, 0] = w0
                    bary_out[y, x, 1] = w1


@nb.njit(cache=True, parallel=True)
def _raster_par(UV, W, H, tri_out, bary_out, bands):
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        _raster(UV, W, H, tri_out, bary_out, b * step, min(H, (b + 1) * step))


@nb.njit(cache=True, parallel=True, fastmath=True)
def _interp(tri, bary, C, out):
    H, W = tri.shape
    K = C.shape[2]
    for y in nb.prange(H):
        for x in range(W):
            t = tri[y, x]
            if t < 0:
                for k in range(K):
                    out[y, x, k] = 0
                continue
            a, b = bary[y, x, 0], bary[y, x, 1]
            c = 1.0 - a - b
            for k in range(K):
                out[y, x, k] = a * C[t, 0, k] + b * C[t, 1, k] + c * C[t, 2, k]


class UVRaster:
    """Rasterises a mesh into UV space once, then interpolates any number of per-corner attributes."""

    def __init__(self, uv, uv_faces, width, height=None):
        height = height or width
        self.uvT, self.face_of_tri = triangulate(as_quads(uv_faces))
        U = np.ascontiguousarray(np.asarray(uv, dtype=np.float32)[self.uvT])
        self.tri = np.full((height, width), -1, np.int32)
        self.bary = np.zeros((height, width, 2), np.float32)
        _raster_par(U, width, height, self.tri, self.bary, 48)
        self.mask = self.tri >= 0

    def interpolate(self, data, faces):
        """`data` is per vertex of the 3D mesh, `faces` its faces (same order as uv_faces)."""
        T, _ = triangulate(as_quads(faces))
        d = np.asarray(data, dtype=np.float32)
        squeeze = d.ndim == 1
        if squeeze:
            d = d[:, None]
        out = np.empty(self.tri.shape + (d.shape[1],), np.float32)
        _interp(self.tri, self.bary, np.ascontiguousarray(d[T]), out)
        return out[..., 0] if squeeze else out


def dilate(img, mask, pixels=16):
    """Bleeds colours outward from the covered area, so mip-maps never pull in the background."""
    import cv2

    img = np.ascontiguousarray(img)
    out = img.copy()
    m = mask.astype(np.uint8)
    if m.all() or not m.any():
        return out
    _, lab = cv2.distanceTransformWithLabels(1 - m, cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    d = cv2.distanceTransform(1 - m, cv2.DIST_L2, 3)
    ys, xs = np.nonzero(m)
    lut = np.zeros(lab.max() + 1, np.int64)
    lut[lab[ys, xs]] = ys * m.shape[1] + xs
    fill = (d > 0) & (d <= pixels)
    flat = out.reshape(m.shape[0] * m.shape[1], -1)
    flat[np.nonzero(fill.ravel())[0]] = flat[lut[lab[fill]]]
    return out
