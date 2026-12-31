"""Hooves in place of human feet: one hoof as horses have it, or the two claws of goats, deer, cattle, pigs and devils.

    field()                       (nv, 3) metres: the foot of the template drawn together to a pastern that ends inside the hoof
    apply(ch, scene, tier, opts)  adds the mesh fantasy_hooves with its own picture of horn; it hangs on the foot bone
    worn(ch)                      the style, or "none" when somebody asked for shoes

The leg stays that of a person (same bones, same motions, same height); from the ankle down it runs forward into the hoof, which stands where the ball
of the foot stood. Everything is written for the left foot in template centimetres: `along` runs from the ankle to the toes, `across` outwards.
"""
from __future__ import annotations

import functools

import cv2
import numpy as np
import scipy.sparse as sp

from .. import geom, model, noise
from ..registry import linear
from ..scene import Material, Mesh
from .sculpt import step

ANKLE = np.array([16.9, 0.0, -4.4])
AHEAD = np.array([.136, 0.0, .9907])
OUT = np.array([.9907, 0.0, -.136])
# height: middle and half length of the human foot, half its width -> the same of the pastern and what lies inside the hoof
TABLE = np.array([(0, 7.0, 12.4, 4.2, 5.0, 2.4, 2.2), (3, 6.7, 12.6, 4.4, 5.0, 2.7, 2.5), (5, 3.2, 9.0, 3.8, 4.3, 3.05, 2.8), (7, 1.3, 6.5, 3.2, 2.8, 3.25, 2.9), (9, -.2, 4.7, 3.0, 1.0, 3.5, 2.9), (11.5, -.5, 4.15, 2.9, -.35, 4.05, 2.9), (14, -.5, 4.1, 3.2, -.5, 4.1, 3.2)])
STYLES = ("single", "split")


def worn(ch):
    v = ch.values
    s = v.get("hooves.style", "none")
    return "none" if s == "none" or v.get("shoes.item") not in (None, "", "auto", "none") else s


@functools.lru_cache(maxsize=1)
def field():
    b = model.base()
    X = b.V.astype(np.float64) * 100
    s = np.sign(X[:, 0])
    P = X * np.stack([s, np.ones(len(X)), np.ones(len(X))], 1)
    i = np.nonzero((P[:, 1] < 14) & (P[:, 0] > 8) & (P[:, 0] < 32))[0]
    q = P[i] - ANKLE
    a, c, y = q @ AHEAD, q @ OUT, P[i, 1]
    at = lambda k: np.interp(y, TABLE[:, 0], TABLE[:, k])
    a2, c2 = at(4) + (a - at(1)) * at(5) / at(2), c * at(6) / at(3)
    r = np.hypot((a2 - at(4)) / at(5), c2 / at(6))  # round, not the outline of a sole
    k = np.where(r > 1, 1 / np.maximum(r, 1e-6), 1)
    a2, c2 = at(4) + (a2 - at(4)) * k, c2 * k
    D = np.zeros_like(X)
    to = ANKLE + a2[:, None] * AHEAD + c2[:, None] * OUT
    D[i] = np.stack([(to[:, 0] - P[i, 0]) * s[i], np.zeros(len(i)), to[:, 2] - P[i, 2]], 1)
    from .sculpt import _smoother

    for _ in range(3):
        D = _smoother() @ D
    D = .5 * (D + D[b.mirror] * [-1, 1, 1])
    return (D * .01).astype(np.float32)


def _claw(n, m, kind, side=0):
    """Rings from the hairline down to the ground, the edge and the sole: points (along, height, across) in cm, v along the wall"""
    u = np.linspace(0, 2 * np.pi, m, endpoint=False)  # 0 in front, a quarter outside
    q = np.linspace(0, 1, n)
    cu, su = np.cos(u), np.sin(u)
    P = []
    front = .5 + .5 * cu
    for t in q:
        if kind == "single":
            mid, L, W = np.interp(t, [0, 1], [4.6, 7.4]), np.interp(t, [0, .12, 1], [3.95, 4.35, 6.3]), np.interp(t, [0, .12, 1], [3.6, 4.0, 5.7])
            x = np.sign(cu) * np.abs(cu) ** np.where(cu > 0, .95, .72)
            z = np.sign(su) * np.abs(su) ** .92
            a, c = mid + L * x, W * z * (1 - .10 * step(-.2, -1, cu))
            top = 3.6 + 3.3 * front ** 1.2
        else:  # one of two claws: flat inside, pointed in front, turned a little outwards
            mid, L, W = np.interp(t, [0, 1], [4.4, 7.0]), np.interp(t, [0, .12, 1], [3.7, 4.05, 6.4]), np.interp(t, [0, .12, 1], [1.85, 2.1, 2.55])
            x = np.sign(cu) * np.abs(cu) ** np.where(cu > 0, 1.0, .75)
            z = np.sign(su) * np.abs(su) ** .85
            z = np.where(z * side < 0, z * .62, z)  # flat towards its twin
            c = side * (np.interp(t, [0, 1], [1.75, 2.35]) + .55 * np.clip(x, 0, 1) ** 2 * t * -1 + .35 * t * np.clip(-x, 0, 1)) + W * z * (1 - .46 * np.clip(x, 0, 1) ** 2.2)
            a = mid + L * x
            top = 3.4 + 3.4 * front ** 1.1
        y = top * (1 - t) ** (1.0 + .10 * front)
        P.append(np.stack([a, y, c], 1))
    P = np.array(P)
    c0 = P[-1].mean(0)
    under = [c0 + (P[-1] - c0) * k * [1, 0, 1] + [0, h, 0] for k, h in ((.94, 0.0), (.72, .45), (.30, .7))]
    neck = P[0].mean(0) + (P[0] - P[0].mean(0)) * [.86, 1, .86] + [0, .30, 0]  # turns in under the hair
    P = np.concatenate([[neck], P, under])
    v = np.concatenate([[0], np.linspace(.02, .90, n), [.93, .97, 1.0]])
    return P, v


def _dew(side, m):
    """The two small claws behind, above the ground"""
    t = np.linspace(0, 1, 5)
    at = np.array([-1.25, 6.4, side * 1.6])
    line = at + t[:, None] * np.array([-.45, -2.1, side * .25])
    r = np.array([.90, .98, .84, .56, .14])
    u = np.linspace(0, 2 * np.pi, m, endpoint=False)
    return line[:, None] + r[:, None, None] * np.stack([np.cos(u), .35 * np.cos(u), .85 * np.sin(u)], 1)[None], np.linspace(.05, .9, 5)


def pieces(ch, tier):
    """Points in template centimetres of the left foot, quads, uv"""
    n, m = {1: (22, 44), 2: (9, 22), 3: (4, 12), 4: (2, 8)}[tier]
    kind, out = worn(ch), []

    def loft(P, v, x0):
        k, m = P.shape[:2]
        i, j = [q.ravel() for q in np.meshgrid(np.arange(k - 1), np.arange(m), indexing="ij")]
        F = np.stack([i * m + j, i * m + (j + 1) % m, (i + 1) * m + (j + 1) % m, (i + 1) * m + j], 1)
        G = np.stack([i * (m + 1) + j, i * (m + 1) + j + 1, (i + 1) * (m + 1) + j + 1, (i + 1) * (m + 1) + j], 1)
        uv = np.stack(np.broadcast_arrays((x0 + np.linspace(0, .5, m + 1))[None], 1 - v[:, None]), -1).reshape(-1, 2)
        V = P.reshape(-1, 3)
        V = np.concatenate([V, [P[-1].mean(0)]])  # the sole is closed
        uv = np.concatenate([uv, [[x0 + .25, 0.0]]])
        j = np.arange(m)
        e, g = (k - 1) * m, (k - 1) * (m + 1)
        F = np.concatenate([F, np.stack([e + j, e + (j + 1) % m, np.full(m, len(V) - 1), np.full(m, len(V) - 1)], 1)])
        G = np.concatenate([G, np.stack([g + j, g + j + 1, np.full(m, len(uv) - 1), np.full(m, len(uv) - 1)], 1)])
        X = ANKLE + V[:, :1] * AHEAD + V[:, 2:] * OUT + V[:, 1:2] * [0, 1, 0]
        a, b_, c = X[F[:, 0]], X[F[:, 1]], X[F[:, 2]]
        if ((np.cross(b_ - a, c - a)) * (X[F].mean(1) - X.mean(0))).sum() < 0:
            F, G = F[:, ::-1], G[:, ::-1]
        out.append((X, F, uv, G))

    if kind == "single":
        loft(*_claw(n, m, kind), 0.0)
    else:
        for s, x0 in ((1, 0.0), (-1, .5)):
            loft(*_claw(n, m, kind, s), x0)
        if tier < 4 and ch.values.get("fantasy.skin") == "fur":  # on a bare leg they look like something that floats beside it
            for s, x0 in ((1, .1), (-1, .6)):
                loft(*_dew(s, {1: 16, 2: 8, 3: 5}[tier]), x0)
    return out


def _fit(ch):
    """Scale, turn and shift that carry the lower leg of the template (with its pastern) to that of the person, one for each side"""
    b = model.base()
    A, B = (b.V.astype(np.float64) + field()) * 100, ch.shape.V.astype(np.float64) * 100
    out = {}
    for s in (1, -1):
        i = np.nonzero((A[:, 1] < 12) & (A[:, 0] * s > 8) & (A[:, 0] * s < 32))[0]
        P, Q = A[i], B[i]
        p, q = P.mean(0), Q.mean(0)
        U, D, Vt = np.linalg.svd((Q - q).T @ (P - p))
        R = U @ np.diag([1, 1, np.sign(np.linalg.det(U @ Vt))]) @ Vt
        k = np.sqrt(((Q - q) ** 2).sum() / ((P - p) ** 2).sum())
        out[s] = (k, R, q - k * R @ p)
    return out


def picture(ch, S):
    """Horn: fine lines down the wall, rings of growth, a pale soft hairline, scuffed at the ground"""
    v = ch.values
    c = v.get("hooves.color") or v.get("horns.color")
    own = np.array(linear(c), float) if c else np.array([.036, .029, .024])
    V, U = np.meshgrid(1 - (np.arange(S) + .5) / S, (np.arange(S) + .5) / S, indexing="ij")
    d = 1 - V  # 0 at the hair .. .9 at the ground, then the sole
    a = U * 4 * np.pi
    P = np.stack([np.cos(a) * 5 + 30 * (U > .5), np.sin(a) * 5, d * 7], -1).reshape(-1, 3).astype(np.float32)
    f = lambda k, o, seed, m=(1, 1, 1): noise.fbm(P * np.array(m, np.float32) * k, 1.0, o, seed=seed).reshape(S, S).astype(np.float32)
    lines, fine, blot = f(4.2, 3, 3, (1, 1, .05)), f(11.0, 2, 5, (1, 1, .06)), f(.45, 3, 7)
    ring = np.sin((d * 7 + .45 * blot + .10 * lines) * 6.283 / .92)
    wall = step(.92, .90, d)
    k = np.exp(.30 * lines + .16 * fine + .22 * blot + .05 * ring * wall)
    c = own * k[..., None]
    hair = step(.13, .03, d + .02 * lines)[..., None]
    c = c * (1 - hair) + (own * 1.3 + np.array([.022, .016, .012])) * np.exp(.12 * fine)[..., None] * hair
    worn_ = step(.72, .90, d + .06 * blot + .05 * lines)[..., None] * wall[..., None]
    c = c * (1 - .55 * worn_) + (own * .8 + np.array([.052, .042, .032])) * np.exp(.35 * lines)[..., None] * .55 * worn_
    sole = (1 - wall)[..., None]
    c = c * (1 - sole) + np.array([.075, .062, .050]) * np.exp(.5 * blot + .3 * fine)[..., None] * sole
    ro = np.clip(.60 + .10 * lines + .06 * fine + .22 * worn_[..., 0] + .20 * hair[..., 0] + .3 * sole[..., 0], .25, .95)
    H = cv2.GaussianBlur(np.float32(30 * lines + 14 * fine + 90 * ring * wall + 160 * hair[..., 0]) * 1e-6, (0, 0), max(S / 1024, .6))
    mu, mv = .40, .075  # metres
    gx, gy = np.gradient(H, axis=1) * S / mu, -np.gradient(H, axis=0) * S / mv
    q = 1 / np.sqrt(gx * gx + gy * gy + 1)
    from .fur import _to_srgb

    return (np.uint8(np.clip(_to_srgb(np.clip(c, 0, 1)), 0, 1) * 255 + .5), np.uint8(np.stack([np.ones((S, S)), ro, np.zeros((S, S))], -1) * 255),
            np.uint8(np.stack([-gx * q, -gy * q, q], -1) * 127.5 + 127.5), own)


def apply(ch, scene, tier, opts):
    if worn(ch) == "none":
        return
    scene.meshes[:] = [m for m in scene.meshes if m.name not in ("toe_claws", "toenails", "toe_nails")]
    C, O, N, own = picture(ch, {1: 2048, 2: 1024, 3: 512, 4: 128}[tier])
    m = Material("fantasy_hooves", "horn", tuple(float(x) for x in own), .45, params={"coat": 0.0, "specular": .32})
    m.maps.update(base_color=scene.add_texture("fantasy_hooves_color", C), orm=scene.add_texture("fantasy_hooves_orm", O, "data"), normal=scene.add_texture("fantasy_hooves_normal", N, "data"))
    scene.add_material(m)
    b, fit, big = model.base(), _fit(ch), 1 + .30 * float(ch.values.get("hooves.size", 0) or 0)
    V, F, U, G, W, kv, ku = [], [], [], [], [], 0, 0
    for s in (1, -1):
        k, R, t = fit[s]
        bone = b.deform_names.index(("left" if s > 0 else "right") + "_foot")
        for X, f, uv, g in pieces(ch, tier):
            c = ANKLE + 5.5 * AHEAD
            X = (c + (X - c) * [big, 1, big] + (X[:, 1:2] * (big - 1) * [0, 1, 0])) * [s, 1, 1]
            X = k * X @ R.T + t
            V.append(X * .01), F.append((f if s > 0 else f[:, ::-1]) + kv), U.append(uv), G.append((g if s > 0 else g[:, ::-1]) + ku)
            W.append(sp.csr_matrix((np.ones(len(X), np.float32), (np.arange(len(X)), np.full(len(X), bone))), shape=(len(X), len(b.deform_names))))
            kv, ku = kv + len(X), ku + len(uv)
    V = np.concatenate(V)
    low = float(ch.shape.V[:, 1].min())
    V[:, 1] = np.maximum(V[:, 1], low)  # stands on the ground, not in it
    scene.add_mesh(Mesh("fantasy_hooves", "accessory", V.astype(np.float32), np.concatenate(F).astype(np.int32), np.concatenate(U).astype(np.float32), np.concatenate(G).astype(np.int32), "fantasy_hooves", sp.vstack(W).tocsr(), {}, meta={"part": "fantasy"}))
