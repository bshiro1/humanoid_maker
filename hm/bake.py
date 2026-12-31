"""Texture work that depends on the mesh: tangents, normal maps for reduced meshes, occlusion, padding around the uv islands.

Every tier uses the same uv layout, so a point in the texture is the same point of skin on every mesh. That makes baking a matter of
drawing both meshes into the texture and writing the detailed surface's normal in the terms of the simple one. No ray casting.
Tangents follow MikkTSpace on the triangulated mesh, which is what Blender, Unity, Unreal, Godot and glTF expect (green up).
"""
from __future__ import annotations

import numba as nb
import numpy as np

from . import geom


# ---------------------------------------------------------------- normals and tangents
@nb.njit(cache=True)
def _angle_normals(V, T, out):
    for t in range(len(T)):
        a, b, c = V[T[t, 0]], V[T[t, 1]], V[T[t, 2]]
        u, v, w = b - a, c - b, a - c
        n = np.cross(u, -w)
        l = np.sqrt((n * n).sum())
        if l < 1e-20:
            continue
        n = n / l
        lu, lv, lw = np.sqrt((u * u).sum()), np.sqrt((v * v).sum()), np.sqrt((w * w).sum())
        ca = -(u * w).sum() / max(lu * lw, 1e-20)
        cb = -(u * v).sum() / max(lu * lv, 1e-20)
        cc = -(v * w).sum() / max(lv * lw, 1e-20)
        out[T[t, 0]] += n * np.arccos(min(max(ca, -1.0), 1.0))
        out[T[t, 1]] += n * np.arccos(min(max(cb, -1.0), 1.0))
        out[T[t, 2]] += n * np.arccos(min(max(cc, -1.0), 1.0))
    for i in range(len(out)):
        l = np.sqrt((out[i] * out[i]).sum())
        if l > 1e-20:
            out[i] /= l


def smooth_normals(V, faces):
    """Vertex normals weighted by corner angle: the same ones Blender makes for a smooth mesh."""
    V = np.ascontiguousarray(V, np.float64)
    out = np.zeros_like(V)
    f = geom.as_quads(faces)
    if (f[:, 2] == f[:, 3]).all():
        _angle_normals(V, np.ascontiguousarray(f[:, :3], np.int64), out)
        return out
    # quads: corner angles and one normal per polygon
    tri = f[:, 2] == f[:, 3]
    n = np.cross(V[f[:, 2]] - V[f[:, 0]], V[f[:, 3]] - V[f[:, 1]])
    n[tri] = np.cross(V[f[tri, 1]] - V[f[tri, 0]], V[f[tri, 2]] - V[f[tri, 0]])
    n = geom.normalize(n)
    for c in range(4):
        i = f[:, c]
        nx, pv = f[:, (c + 1) % 4].copy(), f[:, (c + 3) % 4].copy()
        if c == 2:
            nx[tri] = f[tri, 0]
        if c == 0:
            pv[tri] = f[tri, 2]
        u, v = geom.normalize(V[nx] - V[i]), geom.normalize(V[pv] - V[i])
        a = np.arccos(np.clip(np.einsum("ij,ij->i", u, v), -1, 1))
        if c == 3:
            a[tri] = 0
        for k in range(3):
            out[:, k] += np.bincount(i, a * n[:, k], minlength=len(V))
    return geom.normalize(out)


@nb.njit(cache=True)
def _mikk(P, N, UV, K, nk, tan, sign):
    """P, N (m, 3, 3), UV (m, 3, 2) per corner; K (m, 3) number of the shared (vertex, uv) pair. Adds up angle weighted tangents."""
    acc = np.zeros((nk, 2, 3))
    face = np.zeros((len(P), 3))
    good = np.zeros(len(P), np.int8)
    for t in range(len(P)):
        d1, d2 = P[t, 1] - P[t, 0], P[t, 2] - P[t, 0]
        s1, t1 = UV[t, 1, 0] - UV[t, 0, 0], UV[t, 1, 1] - UV[t, 0, 1]
        s2, t2 = UV[t, 2, 0] - UV[t, 0, 0], UV[t, 2, 1] - UV[t, 0, 1]
        area = s1 * t2 - t1 * s2
        o = 1 if area > 0 else 0
        sign[t] = 1.0 if o else -1.0
        if abs(area) < 1e-14:
            continue
        v = (t2 * d1 - t1 * d2) * (1.0 if o else -1.0)
        l = np.sqrt((v * v).sum())
        if l < 1e-20:
            continue
        v = v / l
        face[t], good[t] = v, 1
        for c in range(3):
            n = N[t, c]
            x = v - n * (n * v).sum()
            l = np.sqrt((x * x).sum())
            if l < 1e-12:
                continue
            a, b = P[t, (c + 2) % 3] - P[t, c], P[t, (c + 1) % 3] - P[t, c]
            a, b = a - n * (n * a).sum(), b - n * (n * b).sum()
            la, lb = np.sqrt((a * a).sum()), np.sqrt((b * b).sum())
            if la < 1e-20 or lb < 1e-20:
                continue
            ang = np.arccos(min(max((a * b).sum() / (la * lb), -1.0), 1.0))
            acc[K[t, c], o] += x / l * ang
    for t in range(len(P)):
        o = 1 if sign[t] > 0 else 0
        for c in range(3):
            v = acc[K[t, c], o]
            l = np.sqrt((v * v).sum())
            if l < 1e-12:  # nothing usable here: any direction in the surface will do
                v = acc[K[t, c], 1 - o]
                l = np.sqrt((v * v).sum())
            if l < 1e-12:
                n = N[t, c]
                v = np.array([1.0, 0.0, 0.0]) if abs(n[0]) < .8 else np.array([0.0, 1.0, 0.0])
                v = v - n * (n * v).sum()
                l = np.sqrt((v * v).sum())
            tan[t, c] = v / max(l, 1e-20)


def tangents(P, N, UV, key):
    """MikkTSpace tangents for triangles. P, N (m, 3, 3), UV (m, 3, 2), key (m, 3): equal numbers share a vertex and a uv.
    Returns (m, 3, 4): xyz and the sign of the bitangent, bitangent = sign * cross(normal, tangent)."""
    m = len(P)
    tan, sign = np.zeros((m, 3, 3)), np.ones(m)
    _mikk(np.ascontiguousarray(P, np.float64), np.ascontiguousarray(N, np.float64), np.ascontiguousarray(UV, np.float64), np.ascontiguousarray(key, np.int64), int(key.max()) + 1 if m else 0, tan, sign)
    return np.concatenate([tan, np.repeat(sign[:, None, None], 3, 1)], 2)


class Corners:
    """A mesh as loose triangles with everything a shader needs in each corner."""

    def __init__(self, V, F, uv, uvF, N=None):
        T, self.face = geom.triangulate(geom.as_quads(F))
        TU, _ = geom.triangulate(geom.as_quads(uvF))
        N = smooth_normals(V, F) if N is None else np.asarray(N, np.float64)
        self.T, self.TU = T, TU
        self.P, self.N, self.UV = np.asarray(V, np.float64)[T], N[T], np.asarray(uv, np.float64)[TU]
        key = T.astype(np.int64) * (int(TU.max()) + 1 if len(TU) else 1) + TU
        self.key = np.unique(key, return_inverse=True)[1].reshape(-1, 3)
        self.tan = tangents(self.P, self.N, self.UV, self.key)


# ---------------------------------------------------------------- drawing into the texture
@nb.njit(cache=True, fastmath=True)
def _raster(UV, W, H, tri, bary, y0, y1):
    for t in range(len(UV)):
        ax, ay = UV[t, 0, 0] * W - .5, (1 - UV[t, 0, 1]) * H - .5
        bx, by = UV[t, 1, 0] * W - .5, (1 - UV[t, 1, 1]) * H - .5
        cx, cy = UV[t, 2, 0] * W - .5, (1 - UV[t, 2, 1]) * H - .5
        area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
        if abs(area) < 1e-12:
            continue
        inv = 1 / area
        ya, yb = max(int(np.ceil(min(ay, by, cy) - .01)), y0), min(int(np.floor(max(ay, by, cy) + .01)), y1 - 1)
        xa, xb = max(int(np.ceil(min(ax, bx, cx) - .01)), 0), min(int(np.floor(max(ax, bx, cx) + .01)), W - 1)
        for y in range(ya, yb + 1):
            for x in range(xa, xb + 1):
                w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * inv
                w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * inv
                if w0 >= -1e-4 and w1 >= -1e-4 and 1 - w0 - w1 >= -1e-4:
                    tri[y, x], bary[y, x, 0], bary[y, x, 1] = t, w0, w1


@nb.njit(cache=True, parallel=True)
def _raster_all(UV, W, H, tri, bary, bands):
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        _raster(UV, W, H, tri, bary, b * step, min(H, (b + 1) * step))


def raster(UV, size):
    """Which triangle covers each texel, and where in it. UV (m, 3, 2)."""
    tri, bary = np.full((size, size), -1, np.int32), np.zeros((size, size, 2), np.float32)
    _raster_all(np.ascontiguousarray(UV, np.float32), size, size, tri, bary, 40)
    return tri, bary


@nb.njit(cache=True, parallel=True, fastmath=True)
def _object_normals(tri, bary, N, T, detail, strength, out):
    """World direction of the detailed surface in every texel: its smooth normal turned by the detail map."""
    H, W = tri.shape
    has = detail.shape[0] == H
    for y in nb.prange(H):
        for x in range(W):
            t = tri[y, x]
            if t < 0:
                continue
            a, b = bary[y, x, 0], bary[y, x, 1]
            c = 1 - a - b
            nx, ny, nz = (a * N[t, 0, 0] + b * N[t, 1, 0] + c * N[t, 2, 0], a * N[t, 0, 1] + b * N[t, 1, 1] + c * N[t, 2, 1], a * N[t, 0, 2] + b * N[t, 1, 2] + c * N[t, 2, 2])
            if has:
                tx, ty, tz = (a * T[t, 0, 0] + b * T[t, 1, 0] + c * T[t, 2, 0], a * T[t, 0, 1] + b * T[t, 1, 1] + c * T[t, 2, 1], a * T[t, 0, 2] + b * T[t, 1, 2] + c * T[t, 2, 2])
                s = T[t, 0, 3]
                bx, by, bz = s * (ny * tz - nz * ty), s * (nz * tx - nx * tz), s * (nx * ty - ny * tx)
                dx, dy, dz = (detail[y, x, 0] / 127.5 - 1) * strength, (detail[y, x, 1] / 127.5 - 1) * strength, max(detail[y, x, 2] / 127.5 - 1, .05)
                nx, ny, nz = dx * tx + dy * bx + dz * nx, dx * ty + dy * by + dz * ny, dx * tz + dy * bz + dz * nz
            l = 1 / max(np.sqrt(nx * nx + ny * ny + nz * nz), 1e-12)
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = nx * l, ny * l, nz * l


@nb.njit(cache=True, parallel=True, fastmath=True)
def _to_tangent(tri, bary, N, T, world, out):
    """The other way round: a direction in the terms of the simple mesh's interpolated, not normalised, basis."""
    H, W = tri.shape
    for y in nb.prange(H):
        for x in range(W):
            t = tri[y, x]
            if t < 0:
                continue
            a, b = bary[y, x, 0], bary[y, x, 1]
            c = 1 - a - b
            nx, ny, nz = (a * N[t, 0, 0] + b * N[t, 1, 0] + c * N[t, 2, 0], a * N[t, 0, 1] + b * N[t, 1, 1] + c * N[t, 2, 1], a * N[t, 0, 2] + b * N[t, 1, 2] + c * N[t, 2, 2])
            tx, ty, tz = (a * T[t, 0, 0] + b * T[t, 1, 0] + c * T[t, 2, 0], a * T[t, 0, 1] + b * T[t, 1, 1] + c * T[t, 2, 1], a * T[t, 0, 2] + b * T[t, 1, 2] + c * T[t, 2, 2])
            s = T[t, 0, 3]
            bx, by, bz = s * (ny * tz - nz * ty), s * (nz * tx - nx * tz), s * (nx * ty - ny * tx)
            gx, gy, gz = world[y, x, 0], world[y, x, 1], world[y, x, 2]
            # rows of the inverse of [T B N] are cross products over the determinant
            ux, uy, uz = by * nz - bz * ny, bz * nx - bx * nz, bx * ny - by * nx
            vx, vy, vz = ny * tz - nz * ty, nz * tx - nx * tz, nx * ty - ny * tx
            wx, wy, wz = ty * bz - tz * by, tz * bx - tx * bz, tx * by - ty * bx
            det = tx * ux + ty * uy + tz * uz
            if abs(det) < 1e-9:
                out[y, x, 0], out[y, x, 1], out[y, x, 2] = 128, 128, 255
                continue
            p, q, r = (gx * ux + gy * uy + gz * uz) / det, (gx * vx + gy * vy + gz * vz) / det, (gx * wx + gy * wy + gz * wz) / det
            l = 1 / max(np.sqrt(p * p + q * q + r * r), 1e-12)
            p, q, r = p * l, q * l, r * l
            if r < .5:  # more than 60 degrees away: inside a fold the simple mesh does not have. Told in full, its flat faces were black or red patches (the upper lid at tier 3)
                s = .42 + .08 * (max(r, -.5) + .5)
                k = np.sqrt((1 - s * s) / max(p * p + q * q, 1e-12))
                p, q, r = p * k, q * k, s
            out[y, x, 0], out[y, x, 1], out[y, x, 2] = np.uint8(p * 127.5 + 128), np.uint8(q * 127.5 + 128), np.uint8(min(r * 127.5 + 128, 255))


def rebase_normals(high: Corners, low: Corners, size, detail=None, strength=1.0):
    """Normal map (size, size, 3) uint8 that makes the simple mesh `low` shade like `high` plus its own detail normal map."""
    ht, hb = raster(high.UV, size)
    world = np.zeros((size, size, 3), np.float32)
    d = np.zeros((1, 1, 3), np.uint8) if detail is None else fit_image(detail, size)[..., :3]
    _object_normals(ht, hb, high.N.astype(np.float32), high.tan.astype(np.float32), np.ascontiguousarray(d), float(strength), world)
    lt, lb = raster(low.UV, size)
    if ((lt >= 0) & (ht < 0)).any():  # simplified seams reach a little over the old ones
        world = pad(world, ht >= 0, smooth=False)
    out = np.full((size, size, 3), (128, 128, 255), np.uint8)
    _to_tangent(lt, lb, low.N.astype(np.float32), low.tan.astype(np.float32), world, out)
    return pad(out, lt >= 0, smooth=False), lt >= 0


def shade_normals(low: Corners, normal_map):
    """What a game engine makes of a mesh and its normal map: world normal per texel. For tests."""
    size = len(normal_map)
    t, b = raster(low.UV, size)
    out = np.zeros((size, size, 3), np.float32)
    _object_normals(t, b, low.N.astype(np.float32), low.tan.astype(np.float32), np.ascontiguousarray(normal_map[..., :3]), 1.0, out)
    return out, t >= 0


# ---------------------------------------------------------------- images
def fit_image(a, size):
    """uint8 image at (size, size)."""
    import cv2

    a = np.asarray(a)
    if a.ndim == 2:
        a = a[..., None]
    if a.dtype == np.uint16:
        a = (a / 257.0 + .5).astype(np.uint8)
    elif a.dtype != np.uint8:
        a = (np.clip(a, 0, 1) * 255 + .5).astype(np.uint8)
    if a.shape[:2] != (size, size):
        a = cv2.resize(np.ascontiguousarray(a), (size, size), interpolation=cv2.INTER_AREA if a.shape[0] > size else cv2.INTER_LINEAR)
        a = a[..., None] if a.ndim == 2 else a
    return np.ascontiguousarray(a)


def pad(img, mask, smooth=True, near=8):
    """Fill everything outside the mask from what is inside, so mip maps and texture compression never see a background colour.
    The first `near` pixels copy the edge; `smooth` blurs the rest of the way out, which also packs smaller."""
    import cv2

    m = np.asarray(mask)
    if m.all() or not m.any():
        return img
    a = np.ascontiguousarray(img)
    flat = a.reshape(a.shape[0], a.shape[1], -1)
    _, lab = cv2.distanceTransformWithLabels((~m).astype(np.uint8), cv2.DIST_L2, 5, labelType=cv2.DIST_LABEL_PIXEL)
    ys, xs = np.nonzero(m)
    lut = np.zeros(lab.max() + 1, np.int64)
    lut[lab[ys, xs]] = ys * m.shape[1] + xs
    out = flat.copy()
    hole = np.nonzero(~m.ravel())[0]
    if smooth:  # pull colours down a pyramid, push them back up into the holes
        out = _pull_push(flat, m)
        d = cv2.distanceTransform((~m).astype(np.uint8), cv2.DIST_L2, 3)
        hole = np.nonzero(((d > 0) & (d <= near)).ravel())[0]
    out.reshape(-1, flat.shape[2])[hole] = flat.reshape(-1, flat.shape[2])[lut[lab.ravel()[hole]]]
    return out.reshape(a.shape)


def _pull_push(a, m):
    import cv2

    col, w = [a.astype(np.float32) * m[..., None]], [m.astype(np.float32)]
    while min(col[-1].shape[:2]) > 2:
        c = cv2.resize(col[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        k = cv2.resize(w[-1], None, fx=.5, fy=.5, interpolation=cv2.INTER_AREA)
        c = c[..., None] if c.ndim == 2 else c
        s = 1 / np.maximum(k, 1e-6)
        s = np.where(k > 0, s, 0)
        col.append(c * s[..., None])  # full strength wherever there is any colour at all
        w.append((k > 0).astype(np.float32))
    x = col[-1] / np.maximum(w[-1], 1e-6)[..., None]
    for c, k in zip(col[-2::-1], w[-2::-1]):
        up = cv2.resize(x, (c.shape[1], c.shape[0]), interpolation=cv2.INTER_LINEAR)
        up = up[..., None] if up.ndim == 2 else up
        x = np.where(k[..., None] > 0, c, up)
    return (x + .5).astype(np.uint8) if a.dtype == np.uint8 else (x + .5).astype(np.uint16) if a.dtype == np.uint16 else x.astype(a.dtype)


# ---------------------------------------------------------------- occlusion
def vertex_occlusion(V, F, rays=40, reach=.35, ids=None):
    """How open the surroundings of each vertex are, 0 closed to 1 open."""
    N = geom.vertex_normals(V, F)
    s = geom.Surface(V, F)
    out = np.ones(len(V), np.float32)
    ids = np.unique(F) if ids is None else ids
    out[ids] = s.ambient_occlusion(np.asarray(V)[ids], N[ids], rays, reach, .0015)
    return out


def paint(values, faces, uv, uvF, size):
    """Per-vertex numbers drawn into a texture. Returns image (size, size) float32 and mask."""
    T, _ = geom.triangulate(geom.as_quads(faces))
    TU, _ = geom.triangulate(geom.as_quads(uvF))
    t, b = raster(np.asarray(uv)[TU], size)
    out = np.zeros((size, size, 1), np.float32)
    geom._interp(t, b, np.ascontiguousarray(np.asarray(values, np.float32)[T][..., None]), out)
    return out[..., 0], t >= 0
