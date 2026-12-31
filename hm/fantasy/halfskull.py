"""One half of the face a bare skull (fantasy.skull_side): the cursed pirate, the burnt king.

The bones are those of hm/fantasy/bones.py, fitted behind the face of this very person. On the chosen side the skin sinks below them and becomes dark dried flesh,
the eye, its lids and the corner of the mouth are gone, and the torn edge of the living skin is painted red. Nose, ear and hair stay. The jaw of bone opens with the mouth.

    outline(P, side)              centimetres inside the bare part, for points of the average head (negative: living skin)
    paint_skin(...)               called by skin._one: flesh and edge in the skin picture
    finish(ch, scene, tier, opts) called by fantasy.finish after clothes and hair
"""
from __future__ import annotations

import numpy as np

from ..registry import linear

BONE = "#b9a686"


def side(v):
    return {"left": 1.0, "right": -1.0}.get(v.get("fantasy.skull_side", "none"), 0.0)


def outline(P, s):
    x, y, z = np.asarray(P[..., 0], float) * s, np.asarray(P[..., 1], float), np.asarray(P[..., 2], float)
    rag = lambda t, q: .24 * np.sin(1.9 * t + q) + .15 * np.sin(4.3 * t + 2.1 * q) + .10 * np.sin(9.7 * t + 3.3 * q) + .05 * np.sin(21 * t + q)
    mid = np.interp(y, [146, 149.5, 151.5, 153.4, 155.2, 157.0, 158.7, 160.4, 162.0, 165, 169], [2.0, 1.1, 1.0, 1.05, 1.65, 2.45, 1.9, 1.25, 1.0, 1.15, 1.9])
    back = np.interp(y, [146, 150, 154, 158, 162, 166, 170], [7.4, 5.7, 4.9, 4.7, 5.2, 6.6, 8.8])
    edge = [x - mid + rag(y, .6), z - back + 1.5 * rag(y, 2.0), 168.6 - y + 1.3 * rag(x * 1.3, 4.0), y - 148.7 - .34 * np.maximum(13 - z, 0) + rag(x * 1.2, 1.0)]
    return np.minimum.reduce(edge)


def _eye(P, s):
    """Distance from the middle of the eye, centimetres"""
    return np.hypot(np.asarray(P[..., 0], float) * s - 3.15, (np.asarray(P[..., 1], float) - 160.4) * 1.1) + 9 * (np.asarray(P[..., 2], float) < 6)


def _mouth(P, s):
    return np.hypot(np.maximum(np.abs(np.asarray(P[..., 0], float) * s - 1.4) - 1.9, 0), np.asarray(P[..., 1], float) - 153.4) + 9 * (np.asarray(P[..., 0], float) * s < .2)


def paint_skin(p, S, s, mask, seed, rgb, rough, h, keep):
    """The skin below the bones: dried dark flesh, and a swollen red edge"""
    from .growth import _grain, _lay
    from .sculpt import step
    from ..skin.canvas import up

    d = np.where(p.head > .5, outline(p.P, s), -9).astype(np.float32) + .09 * p.fbm(3.1, seed + 81) / .3
    D, n = up(d, S), up(p.fbm(1.7, seed + 82) / .3, S)
    g = _grain(S, seed + 83)
    on = (D > -1.1) & mask
    e, q, m = D[on], g[on], n[on]
    sore = step(-1.05, -.15, e) * .50 * (1 + .25 * m)
    raw = step(-.30, -.04, e + .05 * q)
    deep = step(.05, .55, e)
    c = np.array([.125, .024, .016]) * (1 + .30 * m + .25 * q)[:, None]
    _lay(rgb, np.clip(sore, 0, .8) * (1 - raw), np.float32(np.maximum(c * [1.05, 1.5, 1.6], 0)), on)
    _lay(rgb, raw, np.float32(np.maximum(c, .002)), on)
    _lay(rgb, deep, np.float32(np.maximum(np.array([.030, .011, .008]) * (1 + .35 * m + .3 * q)[:, None], .001)), on)
    rough[on] = np.uint8(np.clip(rough[on] * (1 - raw) + (92 + 26 * q + 70 * deep) * raw, 10, 245))
    h[on] += 420 * np.exp(-((e + .42) / .20) ** 2) * (1 + .4 * m) + raw * 130 * q
    keep[on] *= 1 - .8 * raw


def _cut(mesh, gone):
    """Takes faces away whose points are all gone"""
    k = ~gone[mesh.F].all(1)
    if k.all():
        return len(k)
    mesh.F, mesh.uvF = mesh.F[k], mesh.uvF[k]
    if mesh.fmat is not None:
        mesh.fmat = mesh.fmat[k]
    return int(k.sum())


def finish(ch, scene, tier, opts):
    s = side(ch.values)
    if not s or tier > 4:
        return
    from .. import model
    from . import bones, machines, panels
    from .sculpt import step

    b = model.base()
    X = b.V.astype(float) * 100
    head = np.zeros(b.nv, bool)
    head[machines._head_ids()] = True
    d = np.where(head, outline(X, s), -9)
    lining = np.zeros(b.nv, bool)
    lining[np.unique(b.F[b.faces_of("mouth")])] = True
    gone = (d > .1) & ((_eye(X, s) < 2.3) | (_mouth(X, s) < 1.0)) | lining & (X[:, 0] * s > 1.5)
    scene.hidden = gone if scene.hidden is None else np.asarray(scene.hidden, bool) | gone
    N = model.vertex_normals(ch.shape.V, b).astype(float)
    sink = np.float32(-N * (.021 * step(-.12, .75, d))[:, None])
    scene.sink = sink if scene.sink is None else scene.sink + sink
    # the living eye, and half of the teeth, go
    letter = "l" if s > 0 else "r"
    scene.meshes = [m for m in scene.meshes if m.role not in (f"eye_{letter}", f"cornea_{letter}", f"tear_{letter}")]
    k = machines.start(ch, tier)
    here = lambda V: (np.asarray(V, float) - k.headxf[1]) / k.headxf[0]  # metres on this head -> centimetres on the average head
    for m in list(scene.meshes):
        if m.role in ("teeth", "gums", "tongue", "lashes", "cap") and len(m.F):
            Q = here(m.V)
            line = 1.0 if m.role != "lashes" else .3
            if not _cut(m, Q[:, 0] * s > line):
                scene.meshes.remove(m)
    panels.clear_hair(ch, scene, lambda P: outline(P, s) > -.12)
    # the bones, where the skin is gone and a little below its edge
    at = bones._skull(k)
    k.xf = (.01, np.zeros(3))
    k.hinge = bones._hinge_point(k)
    for name in ("skull", "jaw"):
        V, F, G, src, uv = bones._parts(tier)[name]
        P = at(V)
        q = here(P / 100)
        near = np.minimum(outline(q * [1, 0, 1] + np.stack([0 * q[:, 0], np.clip(q[:, 1], 150.5, 166.5), 0 * q[:, 0]], 1), s), 9)
        x = q[:, 0] * s - np.interp(q[:, 1], [149.5, 153.4, 157.0, 158.7, 160.4, 165, 169], [1.1, 1.05, 2.45, 1.9, 1.25, 1.15, 1.9])
        show = (x > -.7) & (near > -2.6) | (_eye(q * [1, 1, 0] + [0, 0, 9.0], s) < 2.4) & (x > -.9)
        t = show[F].any(1)
        N_ = np.asarray(machines.geom.vertex_normals(P, F))
        k.tag = "jaw" if name == "jaw" else ""
        g = G[t]
        use, g = np.unique(g, return_inverse=True)
        g = g.reshape(-1, 3)
        k.put(P[src[use]], N_[src[use]], g, "bone", "head", uv=uv[use])
    k.tag = ""
    lit = float(ch.values.get("eyes.glow") or 0)
    if lit > 0:
        O, T = bones._orb({1: 3, 2: 2, 3: 2, 4: 1}[tier])
        k.put(at(np.array([[3.15 * s, 165.7, 10.9]]))[0] + O * .5, O, T, "mech_light", "head")
    bones.paint(ch, scene, tier, opts, linear(BONE))
    bone, light = [q for q in k.bits if q["mat"] == "bone"], [q for q in k.bits if q["mat"] != "bone"]
    scene.add_mesh(machines._mesh(ch, k, "half_skull", "accessory", bone, ["bone"]))
    if light:
        scene.add_mesh(machines._mesh(ch, k, "half_skull_light", "accessory", light, ["mech_light"]))
