"""The skin around the nails, painted into the skin pictures that hm/skin made: cuticle, folds, fine creases, redder finger tips, dirt."""
from __future__ import annotations

import numpy as np

from .. import geom, model
from ..noise import fbm
from .plate import basis, smooth


class Patch:
    """A rectangle of the body picture around one nail, with nail space (mm) in every pixel."""

    def __init__(self, faces, uvs, uv, X, size, pad=2):
        q = uv[uvs] * size
        x0, y0 = np.floor(q.reshape(-1, 2).min(0)).astype(int) - pad
        x1, y1 = np.ceil(q.reshape(-1, 2).max(0)).astype(int) + pad
        x0, y0, x1, y1 = max(x0, 0), max(y0, 0), min(x1, size), min(y1, size)
        w, h = x1 - x0, y1 - y0
        n = max(w, h)
        R = geom.UVRaster((uv * size - [x0, y0]) / n, uvs, n)
        self.mask = R.mask[n - h:, :w]
        P = R.interpolate(X.astype(np.float32), faces)[n - h:, :w]
        self.x, self.y, self.h = P[..., 0], P[..., 1], P[..., 2]
        self.at = (slice(size - y1, size - y0), slice(x0, x1))
        self.shape = self.mask.shape

    def noise(self, mm, seed, octaves=3, stretch=(1, 1)):
        i = np.nonzero(self.mask)  # only where there is skin
        P = np.stack([self.x[i] / (mm * stretch[0]), self.y[i] / (mm * stretch[1]), self.h[i] / mm], -1)
        out = np.zeros(self.shape, np.float32)
        out[i] = fbm(P.astype(np.float32), 1.0, octaves, seed=seed % 100003) / .33
        return out


class _Near:
    """The pixels of a patch that lie close to the nail, as plain lists: most of a rectangle is not worth computing."""

    def __init__(self, p, n):
        side = np.abs(p.x - n.center(p.y)) - n.half_width(p.y)
        self.i = np.nonzero(p.mask & (p.h > -5.5) & (n.p[4] - p.y < 9))
        self.x, self.y, self.h, self.side = p.x[self.i], p.y[self.i], p.h[self.i], side[self.i]

    def noise(self, mm, seed, octaves=3, stretch=(1, 1)):
        P = np.stack([self.x / (mm * stretch[0]), self.y / (mm * stretch[1]), self.h / mm], -1)
        return fbm(P.astype(np.float32), 1.0, octaves, seed=seed % 100003) / .33


def _patches(nails, V, size, toes, reach=0.0):
    """One Patch per nail. V: skin points of this body, toes: {side: points of the new front of the foot}."""
    from . import feet

    b = model.base()
    done = {}
    for n in nails:
        key = n.side if n.toe and toes else 0
        if key not in done:
            if key:
                uv, U, F = feet.uvs(key, 2)
                X1 = toes[key].astype(np.float64)
            else:
                L = b.level(1)
                p = L["part"] == b.part_names.index("body")
                F, U, uv, X1 = L["faces"][p], L["uv_faces"][p], L["uv"], L["S"] @ V.astype(np.float64)
            done[key] = F, U, uv, X1, X1[F].mean(1)
        F, U, uv, X1, C = done[key]
        A = n.frame
        c = n.world(np.array(n.center(0.)), np.array(.5 * (n.p[4] + n.p[5])), np.array(0.))
        r = (n.p[5] - n.p[4]) * np.linalg.norm(A[2]) * .5 + max(.0085 if not n.toe else .006, reach)
        f = np.nonzero(np.linalg.norm(C - c, axis=1) < r)[0]
        ids = np.unique(F[f])
        X = np.zeros((len(X1), 3), np.float32)
        X[ids] = (X1[ids] - A[0]) @ np.linalg.inv(A[1:])  # metres -> nail millimetres
        f = f[X[F[f]][..., 2].mean(1) > (-9.5 if reach else -6.5)]
        if len(f):
            yield n, Patch(F[f], U[f], uv, X, size)


def around(ch, scene, nails, V, tier, dirty=0.0, toes=None):
    """Paint every nail's surroundings into the pictures of the body skin."""
    mat = scene.materials.get("skin_body")
    if mat is None or "base_color" not in mat.maps:
        return
    tex = lambda k: scene.textures[mat.maps[k]].data if k in mat.maps else None
    col, rough, disp, nor = tex("base_color"), tex("roughness"), tex("displacement"), tex("normal")
    size = col.shape[0]
    old = float(np.clip(ch.aging, 0, 1))
    for n, rect in _patches(nails, V, size, toes):
        p = _Near(rect, n)
        sd = int(ch.rng("nail skin", n.name).integers(1 << 30))
        s = np.clip((p.x - n.center(p.y)) / n.half_width(p.y), -1, 1)
        side = p.side  # mm beyond the side of the nail
        back = n.cuticle(s) - p.y  # mm behind the cuticle
        end = p.y - n.p[5]
        # the outline curves, so take the larger of the two and measure straight behind the corners
        d = np.where(back > 0, np.where(side > 0, np.hypot(np.maximum(back, 0), np.maximum(side, 0)), back * .92), side)
        front = smooth(1.6, -.6, end)  # nothing of this beyond the finger tip
        up = smooth(-5.0, -2.0, p.h)
        n1, n2 = p.noise(2.2, sd), p.noise(.7, sd + 1)
        ring = smooth(2.6, .2, d + .35 * n1) * front * up
        lip = np.exp(-.5 * ((d - .28) / .30) ** 2) * front * up  # the edge of the fold itself
        tipred = smooth(-9, 3, p.y - n.p[4]) * up
        # colour: blood in the fold, a dry pale line at its edge
        k = np.ones(p.x.shape + (3,), np.float32)
        k *= 1 - (ring * (.10 + .04 * n1))[..., None] * np.array([.30, 1.0, .85], np.float32)
        k *= 1 - (tipred * .055)[..., None] * np.array([.0, 1.0, .75], np.float32)
        k *= 1 + (lip * smooth(-.4, .8, n2) * (.05 + .05 * old))[..., None] * np.array([1.0, 1.0, 1.0], np.float32)
        deep = smooth(.16, -.05, d) * front * up
        k *= 1 - (.30 * deep)[..., None] * np.array([.7, 1, 1], np.float32)
        if dirty > 0 and not n.toe or dirty > 0:
            g = np.maximum(ring * .8, .25) * (.6 + .4 * n2) * dirty
            k *= 1 - np.clip(g * .75, 0, .9)[..., None] * np.array([.82, .92, 1.0], np.float32)
        i = p.i
        c = col[rect.at]
        c[i] = np.clip(c[i] * np.maximum(k, 0) ** (1 / 2.2) + .5, 0, 255).astype(np.uint8)
        if rough is not None:
            q = rough[rect.at]
            q[i] = np.clip(q[i] + 255 * (.05 * lip - .05 * ring * (1 - lip)), 8, 245).astype(np.uint8)
        # relief in micrometres: rounded lip, creases that run along the fold, a few that cross it
        crease = p.noise(.75, sd + 2, 3, (5.5, 1)) * smooth(-.2, 1.2, back) + p.noise(.70, sd + 3, 3, (1, 5.0)) * smooth(-.2, 1.0, side) * (back < 1.5)
        cross = p.noise(.42, sd + 4, 2, (1, 3.2)) * smooth(3.2, .3, back) * (back > 0)
        amp = (.75 + .7 * old + .15 * ch.sex) * front * up
        h = amp * (52 * lip * (1 + .35 * n2) + 30 * np.minimum(crease, .35) * smooth(7.0, .8, d) + 11 * cross) - 70 * deep
        h = (h * smooth(-.35, -.05, d)).astype(np.float32)
        if disp is not None:
            m = mat.params["displacement_scale"] * 1e6
            q = disp[rect.at]
            q[i] = np.clip(q[i] + h / m * 65535, 0, 65535).astype(disp.dtype)
        elif nor is not None:
            full = np.zeros(rect.shape, np.float32)
            full[i] = h
            _bend(nor, rect, full)


def patch(ch, scene, n, V, color):
    """A nail that is only paint on the skin."""
    mat = scene.materials.get("skin_body")
    if mat is None or "base_color" not in mat.maps:
        return
    t = scene.textures[mat.maps["base_color"]]
    for n, p in _patches([n], V, t.data.shape[0], {}):
        s = np.clip((p.x - n.center(p.y)) / n.half_width(p.y), -1, 1)
        d = np.minimum(np.minimum(n.half_width(p.y) - np.abs(p.x - n.center(p.y)), p.y - n.cuticle(s)), n.p[5] - p.y)
        hp = basis(np.clip(p.x, n.p[0] - .4 * n.p[2], n.p[0] + .4 * n.p[2]), np.clip(p.y, n.p[4], n.p[5])) @ n.poly
        a = (smooth(-.5, .5, d) * smooth(-2.8, -1.5, p.h - hp) * p.mask)[..., None]  # not where the skin already bends away under the nail
        c = t.data[p.at].astype(np.float32)
        t.data[p.at] = np.clip(c + a * (np.asarray(color, np.float32) - c) + .5, 0, 255).astype(np.uint8)


def _bend(nor, p, h):
    """Tilt an existing normal map by a height layer (micrometres)."""
    # millimetres per pixel along the two picture axes
    P = np.stack([p.x, p.y, p.h], -1)
    gu, gv = np.gradient(P, axis=1), -np.gradient(P, axis=0)
    su, sv = np.maximum(np.linalg.norm(gu, axis=-1), 1e-3), np.maximum(np.linalg.norm(gv, axis=-1), 1e-3)
    ok = p.mask & (su < 3) & (sv < 3)
    hu, hv = np.gradient(h, axis=1) * 1e-3 / su, -np.gradient(h, axis=0) * 1e-3 / sv
    N = nor[p.at].astype(np.float32) / 127.5 - 1
    N[..., 0] -= np.where(ok, hu, 0) * N[..., 2]
    N[..., 1] -= np.where(ok, hv, 0) * N[..., 2]
    N /= np.linalg.norm(N, axis=-1, keepdims=True) + 1e-9
    nor[p.at] = np.where(ok[..., None], (N * .5 + .5) * 255 + .5, nor[p.at]).astype(np.uint8)
