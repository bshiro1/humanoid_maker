"""Beaks: a pair of horny sheaths over the jaws of a bird's head (fantasy.bird_face draws nose and lips in behind them).

    pieces(ch, tier)            upper beak (fixed to the skull) and lower beak (follows the chin when the mouth opens)
    material(ch, scene, tier)   one picture: the upper beak in its left half, the lower one in the right half; nostrils and the soft cere at the root
"""
from __future__ import annotations

import cv2
import numpy as np

from .. import geom, model, noise
from ..registry import linear
from ..scene import Material
from .sculpt import step

# length of the ridge, height and depth at the root, half the width (cm); pitch at the root and how far the ridge turns down (degrees), how late it does; colours: beak, its tip, the cere
STYLES = {
    "raven": dict(L=14.6, H=4.5, D=2.3, W=2.75, pitch=8, turn=44, late=2.3, color="#17171b", tip="#101013", cere=None),
    "eagle": dict(L=12.4, H=5.4, D=2.1, W=2.85, pitch=4, turn=104, late=1.9, color="#5b5a58", tip="#1d1d20", cere="#c29a2e"),
    "owl": dict(L=8.4, H=4.3, D=2.0, W=2.7, pitch=38, turn=66, late=1.5, color="#6e6552", tip="#2a2723", cere="#55503f"),
    "parrot": dict(L=11.6, H=5.3, D=3.0, W=2.9, pitch=2, turn=128, late=1.05, color="#3a3836", tip="#1c1b1b", cere="#b5ada0"),
    "songbird": dict(L=7.0, H=3.5, D=2.1, W=2.5, pitch=8, turn=16, late=2.0, color="#4d443a", tip="#2a2520", cere=None),
    "heron": dict(L=18.5, H=3.5, D=2.2, W=2.4, pitch=8, turn=10, late=2.0, color="#b98a3a", tip="#4a3a25", cere=None),
    "duck": dict(L=11.8, H=3.7, D=1.5, W=3.1, pitch=22, turn=-18, late=1.2, color="#c07a2a", tip="#7d5220", cere=None, spoon=True),
}
AT, UNDER = (1.6, 157.2, 13.6), (0, 151.6, 14.0)


def _frame(ch):
    from .parts import _scale, ground

    V = ch.shape.V.astype(float)
    a = np.asarray(ground([AT, (-AT[0], *AT[1:])]) @ V)
    return a.mean(0), _scale(ch) * 1.35 ** float(ch.values["beak.size"])


def _ridge(d, n):
    """The line of the ridge in (forward, up) centimetres, its direction, and the way along it"""
    s = np.linspace(0, 1, n)
    q = np.linspace(0, 1, 400)
    a = np.radians(d["pitch"] + d["turn"] * q ** d["late"])
    C = np.stack([np.cumsum(np.cos(a)), -np.cumsum(np.sin(a))], 1) * d["L"] / 400
    C[0] = 0
    at = lambda x: np.interp(s, q, x)
    return s, np.stack([at(C[:, 0]), at(C[:, 1])], 1), at(a)


def pieces(ch, tier):
    from .parts import ground, tube

    style = ch.values["beak.style"]
    if style == "none":
        return []
    d = STYLES[style]
    O, k = _frame(ch)
    n, m = {1: (56, 36), 2: (18, 14), 3: (9, 8), 4: (5, 6)}[tier]
    s, C, a = _ridge(d, n)
    down = np.stack([-np.sin(a), -np.cos(a)], 1)  # across the ridge
    if d.get("spoon"):
        thick, wide = d["H"] * (1 - s) ** .85 + .16, d["W"] * (1 + .22 * s ** 1.5) * np.sqrt(np.clip(1 - np.clip((s - .80) / .2, 0, 1) ** 2.4, .02, 1))
    else:
        thick, wide = d["H"] * np.maximum(1 - s ** 1.55, .012), d["W"] * np.maximum(1 - s ** 1.7, .010) ** .85
    u = np.linspace(0, 2 * np.pi, m, endpoint=False)
    out = []

    def put(top, T, W, over, how, B, half):
        """over: the ridge is above (upper beak) or below"""
        c, sn = np.cos(u)[None], np.sin(u)[None]
        lift = np.where(c > 0, np.abs(c) ** (1.15 if over else 1.0), -.10 * np.abs(c))  # round on the side of the ridge, nearly flat where the two meet
        x = W[:, None] * np.sign(sn) * np.abs(sn) ** .85
        h = T[:, None] * (1 - lift) if over else T[:, None] * lift
        P = top[:, None] + down[:, None] * h[..., None]
        X = np.stack([x, P[..., 1], P[..., 0]], -1) * .01 * k + O + np.array([0, d["H"] * .40 - .75, -1.35]) * .01 * k
        N = len(top)
        line = np.stack([0 * s[:N], np.zeros(N), np.linspace(0, .05, N)], 1)
        _, F, uv, G, _ = tube(line, np.full(N, .01), m, "horn")
        V = np.concatenate([X.reshape(-1, 3), [X[-1].mean(0) + geom.normalize(X[-1].mean(0) - X[-2].mean(0)) * .0004]])
        uv = uv * [.5, 1] + [half, 0]
        c0 = V[F].mean(1) - np.repeat(X.mean(1), m, 0)[np.minimum(np.arange(len(F)), N * m - 1)]
        if (np.einsum("nk,nk->n", np.cross(V[F[:, 1]] - V[F[:, 0]], V[F[:, 2]] - V[F[:, 0]]), c0)).sum() < 0:
            F, G = F[:, ::-1], G[:, ::-1]
        out.append((V, F, uv, G, "horn", how, B))

    put(C, thick, wide, True, "head", None, 0.0)
    e = max(int(round(n * .74)), 3)  # the lower beak ends behind the tip
    edge = C + down * (thick * 1.02 + .03)[:, None]
    q = np.linspace(0, 1, e) ** 1.0
    i = np.linspace(0, .74 * (n - 1), e)
    at = lambda M: np.stack([np.interp(i, np.arange(n), M[:, j]) for j in range(M.shape[1])], 1)
    w2 = np.interp(i, np.arange(n), wide) * .93 * (np.maximum(1 - q ** 3.0, .03) ** .6 if not d.get("spoon") else 1)
    down = at(down)
    s = np.interp(i, np.arange(n), s)
    put(at(edge), d["D"] * np.maximum(1 - q ** 1.8, .03), w2, False, "skin", ground([UNDER]), .5)
    return out


def material(ch, scene, tier):
    v = ch.values
    d = STYLES[v["beak.style"]]
    S = {1: 2048, 2: 1024, 3: 512, 4: 128}[tier]
    V, U = np.meshgrid(1 - (np.arange(S) + .5) / S, (np.arange(S) + .5) / S, indexing="ij")
    lower, a = U >= .5, (U % .5) * 2 * 2 * np.pi  # way round: 0 on the ridge
    own = np.array(linear(v["beak.color"] or d["color"]), float)
    dark = np.array(linear(d["tip"]), float) if not v["beak.color"] else own * .22
    cere = np.array(linear(d["cere"]), float) if d["cere"] else own * 1.05
    P = np.stack([np.cos(a) * 2 + 9 * lower, np.sin(a) * 2, V * d["L"]], -1).reshape(-1, 3).astype(np.float32)
    f = lambda k, o, seed: noise.fbm(P * np.array([1, 1, .16], np.float32) * k, 1.0, o, seed=seed).reshape(S, S).astype(np.float32)
    streak, fine, blot = f(3.2, 4, 3), f(11.0, 2, 7), noise.fbm(P, .55, 3, seed=11).reshape(S, S).astype(np.float32)
    k = step(.50, 1.0, V + .10 * blot)[..., None]
    c = own * (1 - k) + dark * k
    soft = step(.21, .15, V + .03 * blot) * (d["cere"] is not None) * (1 - .6 * lower)
    c = c * np.exp(.26 * streak + .10 * fine)[..., None]
    c = c * (1 - soft[..., None]) + cere * np.exp(.14 * blot + .08 * fine)[..., None] * soft[..., None]
    side = np.minimum(np.abs(a - .95), np.abs(a - (2 * np.pi - .95)))
    at = .125 if d["cere"] else .17
    hole = np.exp(-((side / .20) ** 2 + ((V - at) / .034) ** 2) ** 1.6) * ~lower
    c = c * (1 - .93 * hole)[..., None]
    edge = np.exp(-((np.abs(np.abs(a - np.pi) - np.pi / 2)) / .10) ** 2) * (V > .04)
    c = c * (1 - .30 * edge)[..., None]
    h = 60 * streak + 16 * fine - 900 * hole + 120 * soft * blot  # micrometres
    from .fur import _to_srgb

    rgb = np.uint8(np.clip(_to_srgb(np.clip(c, 0, 1)), 0, 1) * 255 + .5)
    rough = np.uint8(np.clip(.50 + .10 * streak + .16 * soft + .3 * hole, .3, .9) * 255)
    H = cv2.GaussianBlur(np.float32(h) * 1e-6, (0, 0), max(S / 1024, .6))
    mu, mv = 2 * np.pi * d["W"] * .01 * 2, d["L"] * .01  # metres a picture is wide and high
    gx, gy = np.gradient(H, axis=1) * S / mu, -np.gradient(H, axis=0) * S / mv
    q = 1 / np.sqrt(gx * gx + gy * gy + 1)
    m = Material("fantasy_beak", "horn", tuple(float(x) for x in own), .4, params={"coat": .08, "coat_roughness": .38})
    m.maps.update(base_color=scene.add_texture("fantasy_beak_color", rgb), orm=scene.add_texture("fantasy_beak_orm", np.stack([np.full((S, S), 255, np.uint8), rough, np.zeros((S, S), np.uint8)], -1), "data"),
                  normal=scene.add_texture("fantasy_beak_normal", np.uint8(np.stack([-gx * q, -gy * q, q], -1) * 127.5 + 127.5), "data"))
    scene.add_material(m)
