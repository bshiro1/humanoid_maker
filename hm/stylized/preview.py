"""Pictures of the low-poly figure in milliseconds, shaded like a simple game engine (one sun, one sky, no shadows, no effects)."""
from __future__ import annotations

import numpy as np

from .. import geom, softrender as SR


def shot(scene, turn=20.0, size=(360, 520), region="full", light=1.0, tilt=6.0, ss=2, background=(.62, .68, .72), wire=False, height=None, center=None):
    """One picture (H, W, 3) uint8. turn: degrees the camera walks round to the figure's left. region: full, head, bust. light 0 = colours only."""
    sc = scene.posed()
    W, H = size[0] * ss, size[1] * ss
    ms = [m for m in sc.meshes if len(m.F)]
    allV = np.concatenate([np.asarray(m.V, float) for m in ms])
    lo, hi = allV.min(0), allV.max(0)
    if center is None:
        center = (lo + hi) / 2
        if region != "full":
            e, top = sc.anchors["eyes"], hi[1]
            chin = sc.anchors["chin"]
            hh = np.linalg.norm(sc.anchors["head_top"] - chin)
            center = np.array([e[0], (chin[1] + sc.anchors["head_top"][1]) / 2, e[2] - .3 * hh]) if region == "head" else np.array([e[0] * .5, chin[1] - .1 * hh, e[2] - .3 * hh])
            height = height or hh * (1.75 if region == "head" else 3.1)
    height = height or max((hi[1] - lo[1]) * 1.08, (hi[0] - lo[0]) * 1.08 * size[1] / size[0])
    a, t = np.radians(turn), np.radians(tilt)
    d = np.array([np.sin(a) * np.cos(t), np.sin(t), np.cos(a) * np.cos(t)])
    fov = 16.0
    dist = height / 2 / np.tan(np.radians(fov / 2))
    eye = center + d * dist
    R, o = SR.look_at(eye, center)
    k = H / 2 / np.tan(np.radians(fov) / 2)
    im = np.ones((H, W, 3)) * np.asarray(background) ** 2.2
    zb = np.zeros((H, W))
    key = geom.normalize(np.array([.45, .80, .62]) @ np.array([[np.cos(a), 0, -np.sin(a)], [0, 1, 0], [np.sin(a), 0, np.cos(a)]]))
    for m in ms:
        V = np.asarray(m.V, float)
        T, _ = geom.triangulate(geom.as_quads(m.F))
        U, _ = geom.triangulate(geom.as_quads(m.uvF))
        N = geom.vertex_normals(V, m.F)
        tv = V[T]
        fn = np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0])
        see = ((o - tv[:, 0]) * fn).sum(1) > 0  # engines do not draw the back of a face
        T, U = T[see], U[see]
        Q = (V - o) @ R.T
        z = np.maximum(Q[:, 2], 1e-4)
        P = np.stack([W / 2 + Q[:, 0] / z * k, H / 2 - Q[:, 1] / z * k, z], 1)
        tri, ba = np.full((H, W), -1, np.int32), np.zeros((H, W, 2), np.float32)
        SR._raster(P, T, W, H, zb, tri, ba, 32)
        on = tri >= 0
        i = tri[on]
        b0, b1 = ba[on][:, :1], ba[on][:, 1:]
        b2 = 1 - b0 - b1
        mix = lambda A, X: A[X[i, 0]] * b0 + A[X[i, 1]] * b1 + A[X[i, 2]] * b2
        mat = sc.materials[m.materials[0]]
        tx = mat.maps.get("base_color")
        if tx:
            t8 = sc.textures[tx].data
            uv = mix(np.asarray(m.uv, float), U)
            h, w = t8.shape[:2]
            x, y = np.clip(uv[:, 0] * w - .5, 0, w - 1.001), np.clip((1 - uv[:, 1]) * h - .5, 0, h - 1.001)
            x0, y0 = x.astype(int), y.astype(int)
            fx, fy = (x - x0)[:, None], (y - y0)[:, None]
            c = (t8[y0, x0] * (1 - fx) + t8[y0, x0 + 1] * fx) * (1 - fy) + (t8[y0 + 1, x0] * (1 - fx) + t8[y0 + 1, x0 + 1] * fx) * fy
            c = (c[:, :3] / 255.0) ** 2.2
        else:
            c = np.ones((len(i), 3)) * mat.base_color
        n = geom.normalize(mix(N, T))
        sun = np.clip(n @ key, 0, 1)[:, None]
        sky = (n[:, 1:2] * .5 + .5)
        lit = .62 * sun * np.array([1.0, .97, .92]) + (.40 + .16 * sky) * np.array([.96, .99, 1.04]) + .04
        c = c * ((1 - light) + light * lit)
        if wire:
            e = np.minimum(np.minimum(b0, b1), b2)[:, 0]
            c = np.where((e < .035)[:, None], c * .45, c)
        im[on] = c
    im = np.clip(im, 0, 1) ** (1 / 2.2)
    im = im.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return np.round(im * 255).astype(np.uint8)
