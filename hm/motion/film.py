"""Pictures of clips without Blender: a strip of frames, a sheet of strips, or a film."""
from __future__ import annotations

import pathlib
import subprocess

import numpy as np

from . import core


def _turn(V, angle):
    a = np.radians(angle)
    c, s = np.cos(a), np.sin(a)
    return V @ np.array([[c, 0, -s], [0, 1, 0], [s, 0, c]])


def _floor(n=40, half=2.0, y=-.012):
    """Small tiles: the painter does not like large ones"""
    a = np.linspace(-half, half, n + 1)
    x, z = np.meshgrid(a, a)
    i = np.arange((n + 1) ** 2).reshape(n + 1, -1)
    return np.stack([x.ravel(), np.full(x.size, y), z.ravel()], 1), np.stack([i[1:, :-1], i[1:, 1:], i[:-1, 1:], i[:-1, :-1]], -1).reshape(-1, 4)


def _mesh(ch):
    from .. import model

    if ch is None:
        J, V = core.template()
        return J, V, model.base().F
    return np.asarray(ch.shape.J, float), np.asarray(ch.shape.V, float), model.base().F


def picture(J, V, F, L, root, size=(150, 260), angle=35, middle=(0, 0), tall=2.0, low=-.06, ss=1, color=(0.47, 0.30, 0.235)):
    """One frame, seen from `angle` degrees to the person's left"""
    from .. import model, softrender

    names, _, _ = core.bones()
    D = model.pose_transforms(J, {n: L[i] for i, n in enumerate(names)}, None, root)[1]
    P = model.skin(V, D) - [middle[0], 0, middle[1]]
    g, q = _floor()
    col = np.concatenate([np.tile(color, (len(F), 1)), np.tile((.10, .11, .12), (len(q), 1))])
    P, F = np.concatenate([_turn(P, angle), g]), np.concatenate([F, q + len(P)])
    h = tall
    c = np.array([0, low + h / 2, 0])
    return softrender.render(P, F, c + np.array([0, .9, 6.0]), c, size=size, ortho=h, ss=ss, face_color=col)


def strip(ch, name, frames=8, clip=None, angle=35, size=(150, 260), tall=2.05, label=True):
    """Evenly spaced frames of a clip side by side"""
    if not clip:
        from . import clip as get
    from .. import softrender

    c = clip or get(name, ch)
    J, V, F = _mesh(ch)
    ims = []
    for t in np.linspace(0, len(c["L"]) - 1, frames).round().astype(int):
        r = c["root"][t]
        ims.append(picture(J, V, F, c["L"][t], r, size, angle, (r[0], r[2]), tall))
    im = softrender.sheet(ims, frames, gap=1)
    return softrender.label(im, f"{name}  {(len(c['L']) - 1) / core.FPS:.2f}s", (4, 14)) if label else im


def save(path, im):
    import cv2

    p = pathlib.Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    ok, buf = cv2.imencode(p.suffix or ".jpg", im[..., ::-1], [cv2.IMWRITE_JPEG_QUALITY, 88])
    p.write_bytes(buf.tobytes())
    return str(p)


def film(ch, name, out, seconds=None, angle=35, size=(480, 720), clip=None):
    """An mp4 (ffmpeg must be installed); loops run at least twice"""
    if not clip:
        from . import clip as get

    c = clip or get(name, ch)
    J, V, F = _mesh(ch)
    n = len(c["L"])
    order = list(range(n)) if not c["loop"] else [i % (n - 1) for i in range(int(max(seconds or 0, 2 * (n - 1) / core.FPS) * core.FPS))]
    cmd = ["ffmpeg", "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "rgb24", "-s", f"{size[0]}x{size[1]}", "-r", str(core.FPS), "-i", "-", "-pix_fmt", "yuv420p", "-crf", "20", str(out)]
    p = subprocess.Popen(cmd, stdin=subprocess.PIPE)
    for t in order:
        r = c["root"][t]
        p.stdin.write(picture(J, V, F, c["L"][t], r, size, angle, (r[0], r[2])).tobytes())
    p.stdin.close()
    if p.wait():
        raise RuntimeError("ffmpeg could not write the film")
    return str(out)
