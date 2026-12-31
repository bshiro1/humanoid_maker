"""Eyeball geometry. Every mesh uses the profile the eyelids rest on (hm.model.eye_radius), a hair larger so no gap shows."""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import model
from ..scene import Mesh
from . import iris, pupil, sclera

TAU = 2 * np.pi
GROW = .00016  # metres: the lids keep .3 mm distance, the tear film fills the rest
SIDES = (("l", 1.0), ("r", -1.0))


@functools.lru_cache(maxsize=1)
def _profile():
    """Rise over the sphere for each angle, with the crease at the edge of the cornea rounded off."""
    a = np.linspace(-.9, .9, 3601)
    h = model.CORNEA_RISE * np.clip(1 - (a / model.CORNEA_ANGLE) ** 2, 0, 1)
    k = np.exp(-.5 * (np.arange(-150, 151) * (a[1] - a[0]) / .030) ** 2)
    return a, np.convolve(h, k / k.sum(), "same")


def surface_radius(angle, r, bulge=1.0):
    a, h = _profile()
    return r + GROW + bulge * np.interp(np.abs(angle), a, h)


def eye_bone(side):
    return model.base().deform_names.index("left_eye" if side > 0 else "right_eye")


def rigid(n, side):
    nb = len(model.base().deform_names)
    return sp.csr_matrix((np.ones(n, np.float32), (np.arange(n), np.full(n, eye_bone(side)))), shape=(n, nb))


def grid_faces(rows, segs, wrap=True):
    """Quads of a (rows x segs) vertex grid whose rows go outward and whose segments go counter-clockwise."""
    i, j = np.meshgrid(np.arange(rows - 1), np.arange(segs if wrap else segs - 1), indexing="ij")
    k = (j + 1) % segs if wrap else j + 1
    return np.stack([i * segs + j, (i + 1) * segs + j, (i + 1) * segs + k, i * segs + k], -1).reshape(-1, 4)


def dome(angles, segs, back=True):
    """Directions and faces of a sphere made of rings around +Z. Vertex 0 is the front pole, the last one the back pole."""
    th = np.arange(segs) / segs * TAU
    a = np.asarray(angles, float)
    D = np.stack([np.sin(a)[:, None] * np.cos(th), np.sin(a)[:, None] * np.sin(th), np.repeat(np.cos(a)[:, None], segs, 1)], -1).reshape(-1, 3)
    D = np.concatenate([[[0, 0, 1.0]], D] + ([[[0, 0, -1.0]]] if back else []))
    j = np.arange(segs)
    k = (j + 1) % segs
    F = [np.stack([np.zeros(segs, int), 1 + j, 1 + k, 1 + k], 1), 1 + grid_faces(len(a), segs)]
    if back:
        o = 1 + (len(a) - 1) * segs
        n = len(D) - 1
        F.append(np.stack([o + j, np.full(segs, n), o + k, o + k], 1))
    ang = np.concatenate([[0], np.repeat(a, segs), [np.pi] if back else []])
    phi = np.concatenate([[0], np.tile(th, len(a)), [0] if back else []])
    return D, np.concatenate(F), ang, phi


def front_uv(ang, phi, share):
    f = .5 * sclera.tex_radius(ang * sclera.BALL, share)
    return np.stack([.5 + f * np.cos(phi), .5 + f * np.sin(phi)], 1)


def place(P, F, c, side):
    """Puts a mesh made for the left eye (metres around the eyeball centre) into the head; mirrored for the right eye."""
    P = np.asarray(P, float) * [side, 1, 1] + np.asarray(c, float)
    F = np.asarray(F)
    if side < 0:
        tri = F[:, 2] == F[:, 3]
        F = np.where(tri[:, None], F[:, [0, 2, 1, 1]], F[:, [0, 3, 2, 1]])
    return P.astype(np.float32), F.astype(np.int32)


def flip_uv(F, side):
    F = np.asarray(F)
    if side < 0:
        tri = F[:, 2] == F[:, 3]
        F = np.where(tri[:, None], F[:, [0, 2, 1, 1]], F[:, [0, 3, 2, 1]])
    return F.astype(np.int32)


def shell(name, role, c, r, side, material, share, angles, segs, bulge=1.0, back=True):
    D, F, ang, phi = dome(angles, segs, back)
    P = D * surface_radius(ang, r, bulge)[:, None]
    V, Fv = place(P, F, c, side)
    m = Mesh(name, role, V, Fv, front_uv(ang, phi, share).astype(np.float32), Fv.copy(), material, rigid(len(V), side))
    return m, ang, phi


def iris_depth(r):
    """Height of the pupil edge and of the iris root above the eyeball centre, metres."""
    apex = r + model.CORNEA_RISE
    return apex - .00288, apex - .00318


def iris_mesh(name, role, c, r, side, material, st, shape, pupil_mm, root_mm, rows=84, segs=432, turn=0.0, relief=1.0):
    """The coloured disc as real geometry: folds and holes, a rounded pupil edge that turns backward, and the lens behind it.

    Two materials: the iris (polar picture from iris.py) and the lens."""
    import cv2

    th = np.arange(segs) / segs * TAU
    ro = pupil.outline(shape, pupil_mm, th) if shape != "none" else np.full(segs, .15)
    # radii in the picture: from inside the pupil edge to beyond the root
    t = np.concatenate([np.linspace(iris.RP - .08, iris.RP + .1, 6), iris.RP + .1 + (iris.RI - iris.RP - .1) * np.linspace(0, 1, rows - 8)[1:] ** 1.05, [6.18, 6.36, 6.40]])
    rows = len(t)
    g = ro[None] + (t[:, None] - iris.RP) / (iris.RI - iris.RP) * (root_mm - ro[None])
    g[t < iris.RP] = np.repeat(ro[None], (t < iris.RP).sum(), 0) - np.linspace(.0, .045, (t < iris.RP).sum())[::-1][:, None] * np.linspace(1, 0, (t < iris.RP).sum())[:, None]
    g[-2:] = [[root_mm + .5], [root_mm + 1.05]]
    z0, z1 = iris_depth(r)
    k = np.clip((g - ro[None]) / np.maximum(root_mm - ro[None], .1), 0, 1.25)
    z = (z0 + (z1 - z0) * k ** .8) * 1000
    if st is not None:
        Z = st["Z"]
        H, W = Z.shape
        small = cv2.GaussianBlur(np.concatenate([Z[:, -64:], Z, Z[:, :64]], 1), (0, 0), W / segs * .55, sigmaY=H / rows * .6)
        fi, fj = np.broadcast_to(((th / TAU + turn) % 1) * W + 63.5, g.shape), np.broadcast_to(((t - iris.R0) / (iris.R1 - iris.R0) * H - .5)[:, None], g.shape)
        d = cv2.remap(small, fi.astype(np.float32), fj.astype(np.float32), cv2.INTER_LINEAR)
        fade = np.clip((t[:, None] - iris.RP + .02) / .12, 0, 1) * np.clip((6.2 - t[:, None]) / .3, 0, 1)
        z += (d + .06) * fade * relief
    inside = np.clip((iris.RP + .06 - t) / .14, 0, 1)[:, None]  # the edge rolls back
    z -= .11 * inside ** 1.6
    P = np.stack([g * np.cos(th), g * np.sin(th), z], -1).reshape(-1, 3) / 1000
    F = grid_faces(rows, segs)
    u = 1 - np.r_[th / TAU, 1.0] - turn
    v = (t - iris.R0) / (iris.R1 - iris.R0)
    uv = np.stack([np.tile(u, rows), np.repeat(v, segs + 1)], 1)
    uF = grid_faces(rows, segs + 1, wrap=False)
    # wall behind the pupil edge and the front of the lens
    n0 = len(P)
    zl = z0 * 1000 - .30
    q = [(1.04, zl + .04), (.98, zl), (.66, zl + .06), (.33, zl + .12)]
    L = np.concatenate([np.stack([ro * a * np.cos(th), ro * a * np.sin(th), np.full(segs, b)], 1) for a, b in q] + [[[0, 0, zl + .14]]]) / 1000
    j = np.arange(segs)
    kk = (j + 1) % segs
    rings = [np.arange(segs)] + [n0 + i * segs + j for i in range(len(q))]
    LF = [np.stack([b, a, a[kk], b[kk]], 1) for a, b in zip(rings[:-1], rings[1:])]
    LF.append(np.stack([np.full(segs, n0 + len(q) * segs), rings[-1], rings[-1][kk], rings[-1][kk]], 1))
    LF = np.concatenate(LF)
    P = np.concatenate([P, L])
    luv = np.concatenate([P[:segs, :2], L[:, :2]]) * 1000 / 9 + .5  # flat projection, 9 mm wide
    remap = np.full(len(P), -1)
    remap[:segs], remap[n0:] = np.arange(segs), segs + np.arange(len(L))
    uF = np.concatenate([uF, len(uv) + remap[LF]])
    uv = np.concatenate([uv, luv])
    fm = np.r_[np.zeros(len(F), np.int32), np.ones(len(LF), np.int32)]
    V, FF = place(P, np.concatenate([F, LF]), c, side)
    return Mesh(name, role, V, FF, uv.astype(np.float32), flip_uv(uF, side), material, rigid(len(V), side), fmat=fm)
