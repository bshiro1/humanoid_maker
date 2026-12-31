"""Small CPU renderer for instant previews and contact sheets. No GPU, no Blender, a few milliseconds per view."""
from __future__ import annotations

import numba as nb
import numpy as np

from . import geom


@nb.njit(cache=True, fastmath=True, parallel=True)
def _raster(P, T, W, H, zbuf, tri, bary, bands):
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        y0b, y1b = b * step, min(H, (b + 1) * step)
        for t in range(T.shape[0]):
            i0, i1, i2 = T[t, 0], T[t, 1], T[t, 2]
            ax, ay, az = P[i0, 0], P[i0, 1], P[i0, 2]
            bx, by, bz = P[i1, 0], P[i1, 1], P[i1, 2]
            cx, cy, cz = P[i2, 0], P[i2, 1], P[i2, 2]
            if az <= 0 or bz <= 0 or cz <= 0:
                continue
            lo_y = max(int(np.ceil(min(ay, by, cy))), y0b)
            hi_y = min(int(np.floor(max(ay, by, cy))), y1b - 1)
            if lo_y > hi_y:
                continue
            area = (bx - ax) * (cy - ay) - (by - ay) * (cx - ax)
            if abs(area) < 1e-9:
                continue
            lo_x = max(int(np.ceil(min(ax, bx, cx))), 0)
            hi_x = min(int(np.floor(max(ax, bx, cx))), W - 1)
            inv = 1.0 / area
            for y in range(lo_y, hi_y + 1):
                for x in range(lo_x, hi_x + 1):
                    w0 = ((bx - x) * (cy - y) - (by - y) * (cx - x)) * inv
                    w1 = ((cx - x) * (ay - y) - (cy - y) * (ax - x)) * inv
                    w2 = 1.0 - w0 - w1
                    if w0 < 0 or w1 < 0 or w2 < 0:
                        continue
                    iz = w0 / az + w1 / bz + w2 / cz
                    if iz > zbuf[y, x]:
                        zbuf[y, x] = iz
                        tri[y, x] = t
                        bary[y, x, 0] = w0 / az / iz
                        bary[y, x, 1] = w1 / bz / iz


def look_at(eye, target, up=(0, 1, 0)):
    eye, target, up = (np.asarray(v, dtype=np.float64) for v in (eye, target, up))
    f = geom.normalize(target - eye)
    r = geom.normalize(np.cross(f, up))
    u = np.cross(r, f)
    return np.stack([r, u, f]), eye


def srgb(x):
    x = np.clip(x, 0, 1)
    return np.where(x <= 0.0031308, x * 12.92, 1.055 * np.power(np.maximum(x, 1e-8), 1 / 2.4) - 0.055)


def film(x):
    """Soft shoulder so highlights roll off instead of clipping."""
    x = np.maximum(x, 0)
    return x * (1 + x / 3.2) / (1 + x)


def render(V, F, eye, target, fov=20.0, size=(400, 500), color=(0.47, 0.30, 0.235), normals=None, background=(0.20, 0.21, 0.23),
           face_color=None, vertex_color=None, texture=None, uv=None, uv_faces=None, gloss=None, ss=2, ortho=None, flat=False, light=None):
    """Returns an (H, W, 3) uint8 image.

    color/face_color/vertex_color are linear RGB. `texture` is an sRGB uint8 or linear float image sampled with uv.
    `ortho` gives the visible height in metres instead of a perspective field of view.
    """
    W, H = size[0] * ss, size[1] * ss
    R, o = look_at(eye, target)
    V = np.asarray(V, dtype=np.float64)
    Q = (V - o) @ R.T
    if ortho:
        k = H / ortho
        P = np.stack([W / 2 + Q[:, 0] * k, H / 2 - Q[:, 1] * k, np.maximum(Q[:, 2], 1e-4)], 1)
    else:
        k = H / 2 / np.tan(np.radians(fov) / 2)
        z = np.maximum(Q[:, 2], 1e-4)
        P = np.stack([W / 2 + Q[:, 0] / z * k, H / 2 - Q[:, 1] / z * k, np.where(Q[:, 2] > 1e-3, Q[:, 2], -1)], 1)
    T, fot = geom.triangulate(geom.as_quads(F))
    zb = np.zeros((H, W))
    tri = np.full((H, W), -1, np.int32)
    ba = np.zeros((H, W, 2), np.float32)
    _raster(P, T, W, H, zb, tri, ba, 32)
    m = tri >= 0
    t = tri[m]
    b0, b1 = ba[m][:, :1], ba[m][:, 1:]
    b2 = 1 - b0 - b1
    if flat:
        tv = V[T]
        N = geom.normalize(np.cross(tv[:, 1] - tv[:, 0], tv[:, 2] - tv[:, 0]))[t]
    else:
        if normals is None:
            normals = geom.vertex_normals(V, F)
        N = geom.normalize(normals[T[t, 0]] * b0 + normals[T[t, 1]] * b1 + normals[T[t, 2]] * b2)
    X = V[T[t, 0]] * b0 + V[T[t, 1]] * b1 + V[T[t, 2]] * b2
    view = geom.normalize(o - X) if not ortho else np.broadcast_to(-R[2], X.shape)
    N = np.where(np.einsum("nd,nd->n", N, view)[:, None] < 0, -N, N)

    if texture is not None:
        uT, _ = geom.triangulate(geom.as_quads(uv_faces))
        st = uv[uT[t, 0]] * b0 + uv[uT[t, 1]] * b1 + uv[uT[t, 2]] * b2
        base = sample(texture, st)
    elif vertex_color is not None:
        vc = np.asarray(vertex_color, dtype=np.float64)
        base = vc[T[t, 0]] * b0 + vc[T[t, 1]] * b1 + vc[T[t, 2]] * b2
    elif face_color is not None:
        base = np.asarray(face_color, dtype=np.float64)[fot[t]]
    else:
        base = np.broadcast_to(np.asarray(color, dtype=np.float64), N.shape)

    def cam(v):
        return geom.normalize(np.asarray(v, dtype=np.float64) @ R * np.array([1, 1, 1]))

    key, fill, rim = cam((-0.55, 0.62, -0.62)), cam((0.8, 0.1, -0.55)), cam((0.55, 0.45, 0.75))
    s = light or 1.0
    up = 0.5 + 0.5 * N[:, 1:2]
    amb = up * np.array([.34, .37, .42]) + (1 - up) * np.array([.17, .14, .13])
    wrap = np.array([.30, .12, .06])
    ndl = lambda L: np.maximum((N @ L)[:, None] + wrap, 0) / (1 + wrap)
    col = base * (amb + s * (ndl(key) * np.array([1.75, 1.66, 1.54]) + ndl(fill) * np.array([.42, .46, .54]) + ndl(rim) * np.array([.55, .58, .62])))
    g = 0.52 if gloss is None else gloss
    pw = 2 / max(g, 0.05) ** 4
    fres = 0.04 + 0.96 * (1 - np.clip(np.einsum("nd,nd->n", N, view), 0, 1)) ** 5
    for L, e in ((key, 1.0), (rim, .5), (fill, .25)):
        h = geom.normalize(L + view)
        sp_ = np.clip(np.einsum("nd,nd->n", N, h), 0, 1) ** pw * (pw + 2) / 8 * e
        col = col + (sp_ * (0.035 + fres * 0.3) * (N @ L > 0))[:, None]
    img = np.empty((H, W, 3))
    grad = np.linspace(1.18, 0.82, H)[:, None, None]
    img[:] = np.asarray(background) * grad
    img[m] = film(col)
    img = img.reshape(size[1], ss, size[0], ss, 3).mean((1, 3))
    return (srgb(img) * 255 + 0.5).astype(np.uint8)


def sample(tex, st):
    h, w = tex.shape[:2]
    x = np.clip(st[:, 0], 0, 1) * w - 0.5
    y = (1 - np.clip(st[:, 1], 0, 1)) * h - 0.5
    x0, y0 = np.floor(x).astype(int), np.floor(y).astype(int)
    fx, fy = (x - x0)[:, None], (y - y0)[:, None]
    g = lambda a, b: tex[np.clip(b, 0, h - 1), np.clip(a, 0, w - 1)].astype(np.float64)
    c = (g(x0, y0) * (1 - fx) + g(x0 + 1, y0) * fx) * (1 - fy) + (g(x0, y0 + 1) * (1 - fx) + g(x0 + 1, y0 + 1) * fx) * fy
    if tex.dtype == np.uint8:
        c = c / 255.0
        c = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return c[:, :3]


VIEWS = {  # direction the camera looks from, in the character's frame
    "front": (0, 0, 1), "three_quarter": (0.62, 0.03, 1), "side": (1, 0, 0), "back": (0, 0, -1), "low": (0.25, -0.55, 1), "top": (0.1, 1, 0.5),
}


def head_view(V, F, view="front", size=(300, 360), center=None, height=0.33, **kw):
    top = V[:, 1].max()
    c = np.array([0, top - 0.125, 0.06]) if center is None else np.asarray(center)
    d = geom.normalize(np.array(VIEWS[view], float))
    return render(V, F, c + d * 1.6, c, size=size, ortho=height, **kw)


def body_view(V, F, view="front", size=(300, 600), **kw):
    h = V[:, 1].max()
    c = np.array([0, h / 2, 0])
    d = geom.normalize(np.array(VIEWS[view], float))
    return render(V, F, c + d * 5, c, size=size, ortho=h * 1.08, **kw)


def label(img, text, pos=(6, 16), scale=0.42, color=(235, 235, 235)):
    import cv2

    img = np.ascontiguousarray(img)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, (20, 20, 20), 3, cv2.LINE_AA)
    cv2.putText(img, text, pos, cv2.FONT_HERSHEY_SIMPLEX, scale, color, 1, cv2.LINE_AA)
    return img


def sheet(images, cols, gap=4, bg=(18, 18, 20)):
    h, w = images[0].shape[:2]
    rows = (len(images) + cols - 1) // cols
    out = np.full((rows * (h + gap) - gap, cols * (w + gap) - gap, 3), bg, np.uint8)
    for i, im in enumerate(images):
        y, x = (i // cols) * (h + gap), (i % cols) * (w + gap)
        out[y:y + h, x:x + w] = im
    return out


def save(path, img):
    import cv2

    ok, buf = cv2.imencode(".png", img[..., ::-1])
    pathlib_write(path, buf.tobytes())


def pathlib_write(path, data):
    import pathlib

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_bytes(data)
