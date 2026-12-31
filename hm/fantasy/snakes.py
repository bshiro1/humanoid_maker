"""Living snakes in place of hair, for a medusa. Every snake has a body of its own with scales, belly plates and a flat head; some show their tongue.

    wanted(v)                      are there any
    apply(ch, scene, tier, opts)   meshes "fantasy_snakes", "fantasy_snake_eyes", "fantasy_snake_tongues", all fixed to the head

paths() lets them grow out of the scalp, hang, bend and lift their heads, then pushes them apart, off the skin and out of the face.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.interpolate import CubicSpline, PchipInterpolator
from scipy.spatial import cKDTree

from .. import geom, model
from ..registry import linear
from ..scene import Material

MANY = {1: 54, 2: 54, 3: 38, 4: 26}
RINGS = {1: (72, 24, 20), 2: (44, 17, 13), 3: (24, 10, 7), 4: (12, 5, 5)}  # rings, those of the head, sides
SIZE = {1: 4096, 2: 2048, 3: 1024, 4: 512}
LONG = 32.0  # centimetres of a snake that the picture holds, from the nose on
FROM_NOSE = (0, .10, .30, .75, 1.25, 1.75, 2.25, 3.0)
HALF_WIDTH = (.09, .27, .43, .62, .74, .64, .50, .48)
HALF_HEIGHT = (.07, .19, .29, .39, .45, .44, .43, .45)
OLIVE = "#5f6638"


def step(a, c, x):
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def wanted(v):
    return float(v.get("fantasy.snakes", 0) or 0) > .02


def paths(ch, n, K=30):
    """The middle lines of n snakes in centimetres, root first: (n, K, 3)"""
    b, rng = model.base(), ch.rng("snakes")
    X, V = np.asarray(b.V, float) * 100, np.asarray(ch.shape.V, float) * 100
    N = np.asarray(model.vertex_normals(ch.shape.V, b), float)
    on_head = np.asarray(b.weights[:, b.deform_names.index("head")].todense()).ravel()
    x, y, z = X.T
    i = np.nonzero((on_head > .8) & (np.abs(x) < 7.3) & (y > 160.0 + .84 * z) & (y > 155.0))[0]
    pick, far = [int(rng.integers(len(i)))], np.full(len(i), 1e9)
    for _ in range(n - 1):  # as far apart as possible
        far = np.minimum(far, np.linalg.norm(X[i] - X[i[pick[-1]]], axis=1))
        pick.append(int(far.argmax()))
    i = i[pick]
    high, front = step(165, 174, y[i]), step(0, 8, z[i])
    L = 19 + 6 * (1 - high) + 5 * rng.random(n) - 3 * front
    up, mid = np.array([0, 1.0, 0]), V[i].mean(0) - [0, 3, 0]
    d = geom.normalize(N[i] + .25 * up * high[:, None] + (np.sign(x[i]) * front * .6)[:, None] * np.array([1.0, 0, 0]))
    phase, wave, bend, lift = rng.uniform(0, 6.283, n), rng.uniform(6.0, 9.0, n), rng.uniform(.34, .60, n), rng.uniform(.25, 1.0, n)
    Q = np.zeros((n, K, 3))
    Q[:, 0], h = V[i] - N[i] * .7, L / (K - 1)
    for k in range(1, K):
        s = k / (K - 1)
        out = geom.normalize((Q[:, k - 1] - mid) * [1, .35, 1])
        side = geom.normalize(np.cross(out, up) + 1e-6)
        pull = np.interp(s, [0, .06, .2, .55, .70, 1], [.10, .50, .55, .30, 0, 0]) - lift * np.interp(s, [.68, .80, 1], [0, .34, .42])
        d = geom.normalize(d + h[:, None] * (-pull[:, None] * up + (bend * np.cos(6.283 * s * L / wave + phase))[:, None] * side + (.16 if s > .62 else -.10 if s < .3 else 0) * out))
        Q[:, k] = Q[:, k - 1] + d * h[:, None]
    near = V[:, 1] > V[i][:, 1].min() - 32
    S, SN, cloth = V[near], N[near], np.where(on_head[near] > .5, .14, 1.3)
    tree, s = cKDTree(S), np.linspace(0, 1, K)
    r = np.interp(s, [0, .2, .6, 1], [.62, .74, .80, .72])
    loose, brow = step(.02, .16, s)[None, :, None], V[i][:, 1].max() - 7.5
    own, R = np.repeat(np.arange(n), K), np.tile(r, n)
    way = np.repeat(np.where(Q[:, K // 3:, 0].mean(1) >= mid[0], 1.0, -1.0), K)  # a snake leaves the face as a whole, to one side: pulled to both sides it would lie across the eyes like a bar
    for _ in range(70):
        A = Q.reshape(-1, 3)
        pr = cKDTree(A).query_pairs(1.75, output_type="ndarray")
        pr = pr[(own[pr[:, 0]] != own[pr[:, 1]]) | (np.abs(pr[:, 0] - pr[:, 1]) > 6)]
        dd = A[pr[:, 0]] - A[pr[:, 1]]
        l = np.maximum(np.linalg.norm(dd, axis=1), 1e-3)
        push = (np.clip(R[pr[:, 0]] + R[pr[:, 1]] + .06 - l, 0, 1) / l * .42)[:, None] * dd
        M = np.zeros_like(A)
        np.add.at(M, pr[:, 0], push)
        np.add.at(M, pr[:, 1], -push)
        A = A + np.clip(M, -.6, .6) * np.tile(loose[0], (n, 1))
        far, j = tree.query(A)
        gap = ((A - S[j]) * SN[j]).sum(1)
        A = A + SN[j] * (np.where(far < 5, np.clip(R + cloth[j] - gap, 0, 2), 0) * np.tile(loose[0, :, 0], n))[:, None]
        face = step(2, 5, A[:, 2] - mid[2]) * (A[:, 1] < brow)
        A[:, 0] += way * np.clip(8.2 - way * (A[:, 0] - mid[0]), 0, 2) * .4 * face * np.tile(loose[0, :, 0], n)
        Q = A.reshape(n, K, 3)
        Q[:, 1:-1] += .05 * (.5 * (Q[:, :-2] + Q[:, 2:]) - Q[:, 1:-1])
    eyes = np.array([ch.shape.eye[q][0] for q in ("l", "r")], float) * 100
    o, k = eyes.mean(0), np.linalg.norm(eyes[0] - eyes[1]) / 6.3
    P = (Q - o) / k
    over = ((np.abs(P[..., 0]) < 5.4) & (P[..., 1] < 2.0) & (P[..., 1] > -9) & (P[..., 2] > -2.0)).any(1)
    return Q[~over] if over.sum() < .2 * n else Q  # the few that did not find a way out of the face stay away


def _snake(Q, g, rings, head, sides, column):
    """One body: (points in metres, faces, uv, faces of uv) and the lines of its head for the eyes and the tongue"""
    at = np.r_[0, np.cumsum(np.linalg.norm(np.diff(Q, axis=0), axis=1))]
    L, line = at[-1], CubicSpline(at, Q)
    t = np.r_[3.0 * np.linspace(0, 1, head) ** 1.2, np.linspace(3.0, L, rings - head + 1)[1:]][::-1]
    P, T = line(L - t), geom.normalize(line(L - t, 1))
    body = np.interp(t / L, [3.0 / L, .5, .85, 1], [.47, .80, .74, .62])
    a = np.where(t < 3, PchipInterpolator(FROM_NOSE, HALF_WIDTH)(np.minimum(t, 3)), body) * g
    c = np.where(t < 3, PchipInterpolator(FROM_NOSE, HALF_HEIGHT)(np.minimum(t, 3)), body * .94) * g
    up = np.zeros_like(P)  # the back of the snake: up at its head, carried along to the root
    e = np.array([0, 1.0, 0]) if abs(T[-1, 1]) < .85 else geom.normalize((P[-1] - P[0]) * [1, 0, 1] + 1e-6)
    for i in range(len(P) - 1, -1, -1):
        e = geom.normalize(e - T[i] * (e @ T[i]))
        up[i] = e
    side = np.cross(up, T)
    u = np.linspace(0, 1, sides + 1)
    co, si = np.cos(2 * np.pi * u), np.sin(2 * np.pi * u)
    flat = np.where(si < 0, .82, 1.0)  # a snake lies on its belly
    V = P[:, None] + (a[:, None] * co)[..., None] * side[:, None] + (c[:, None] * si * flat)[..., None] * up[:, None]
    n, uv = len(P), np.stack(np.broadcast_arrays(((column + .04 + .92 * u) / 4)[None], (1 - np.minimum(t, LONG) / LONG)[:, None]), -1).reshape(-1, 2)
    V = np.concatenate([V[:, :-1].reshape(-1, 3), [P[-1] + T[-1] * .07 * g]])
    uv = np.concatenate([uv, [[(column + .5) / 4, 1.0]]])
    i, j = (x.ravel() for x in np.meshgrid(np.arange(n - 1), np.arange(sides), indexing="ij"))
    k, w = (j + 1) % sides, sides + 1
    F = np.stack([i * sides + j, i * sides + k, (i + 1) * sides + k, (i + 1) * sides + j], 1)
    G = np.stack([i * w + j, i * w + j + 1, (i + 1) * w + j + 1, (i + 1) * w + j], 1)
    j = np.arange(sides)
    F = np.concatenate([F, np.stack([(n - 1) * sides + j, (n - 1) * sides + (j + 1) % sides, np.full(sides, len(V) - 1), np.full(sides, len(V) - 1)], 1)])
    G = np.concatenate([G, np.stack([(n - 1) * w + j, (n - 1) * w + j + 1, np.full(sides, len(uv) - 1), np.full(sides, len(uv) - 1)], 1)])
    m = int(np.abs(t - .92).argmin())
    eyes = [P[m] + s * .80 * a[m] * side[m] + .60 * c[m] * up[m] for s in (-1, 1)]
    return (V / 100, F, uv, G), eyes, (P[-1], T[-1], side[-1], up[-1])


def pictures(S, colour):
    """Four skins side by side, S x S: colour (sRGB), shade + roughness, normal. Row 0 is the nose; round the body: 0 side, .25 back, .75 belly"""
    if S > 1024:
        return _draw(S, colour)
    return [cv2.resize(x, (S, S), interpolation=cv2.INTER_AREA) for x in _draw(2 * S, colour)]  # single scales are only a few points wide


def _draw(S, colour):
    from .machines import _srgb

    pad, base = .012, np.array(linear(colour), np.float32)
    n8 = lambda x: np.uint8(np.clip(x, 0, 1) * 255 + .5)
    C, O, N = (np.zeros((S, S, 3), np.uint8) for _ in range(3))
    x = ((np.arange(S, dtype=np.float32) + .5) / S - pad) / (1 - 2 * pad)
    col = np.clip(np.floor(x * 4), 0, 3).astype(int)
    down = np.clip(x, 0, 1) * LONG
    for c, tone in enumerate(((1, 1, 1), (.60, .50, .42), (1.55, 1.40, .95), (.62, .95, .70))):
        w = np.nonzero(col == c)[0]
        U, T = np.meshgrid(((x[w] * 4 - c - .04) / .92) % 1, down)
        a, b = U * 20, T / .27
        r = np.floor(b)
        half = lambda q: .56 * np.sqrt(np.clip(1 - ((q - .75) / 1.05) ** 2, 1e-4, 1))
        x0, x1 = a + .5 * (r % 2), a + .5 * ((r - 1) % 2)
        i0, i1 = np.floor(x0), np.floor(x1)
        x0, x1, q = x0 - i0 - .5, x1 - i1 - .5, b - r
        top = np.abs(x1) < half(q + 1)  # the scale before lies on the next one, like tiles
        r, i, xx, q = np.where(top, r - 1, r), np.where(top, i1, i0), np.where(top, x1, x0), np.where(top, q + 1, q)
        rim = np.clip(1 - np.abs(xx) / half(q), 0, 1)
        own = np.mod(np.sin(r * 12.9898 + np.mod(i, 20) * 78.233) * 43758.547, 1)
        H = (.35 + .36 * q) * np.minimum(rim * 3, 1) ** .6 + .16 * np.exp(-(xx / .07) ** 2) * (q > .3)
        d, dc = np.abs((U + .25) % 1 - .5), np.abs(((i + .5 - .5 * (r % 2)) / 20 + .25) % 1 - .5)  # 0 back .. .5 belly; of the point and of its scale
        Tc = (r + .75) * .27
        zig = np.abs((Tc / 2.5) % 1 - .5) * 2
        edge = .045 + .095 * zig
        dark, pale = dc < edge, (dc >= edge) & (dc < edge + .05)
        spot = (np.abs(dc - .27) < .04) & (np.abs((Tc / 2.5 + .5) % 1 - .5) < .15)
        A = base * np.array(tone, np.float32)
        K = np.where(dark[..., None], A * .24, np.where(pale[..., None], A * 1.75 + .025, np.where(spot[..., None], A * .38, A)))
        K = K * (.78 + .44 * own)[..., None] * (.45 + .55 * np.minimum(rim * 2.4, 1))[..., None]
        belly, plate = step(.350, .372, d), (T / .42) % 1
        gap = step(.10, .0, plate) + step(.94, 1.0, plate)
        K = K + (((.30 * A + np.array([.40, .35, .22], np.float32) * .75) * (1 - .55 * np.clip(gap, 0, 1))[..., None]) - K) * belly[..., None]
        H = H + (plate * .8 * (1 - gap) - H) * belly
        eye = np.exp(-((d - .148) / .026) ** 2) * step(.55, .9, T) * step(3.8, 2.6, T)  # a dark line from the eye to the neck
        mouth = np.exp(-((d - .272) / .006) ** 2) * step(1.60, 1.35, T)
        nose = np.exp(-((d - .165) / .012) ** 2 - ((T - .17) / .035) ** 2)
        K = K * (1 - .70 * eye)[..., None] * (1 - .88 * np.maximum(mouth, nose))[..., None]
        H = H * (.45 + .55 * step(1.0, 2.6, T)) - .9 * np.maximum(mouth, nose)
        near = np.minimum(rim * 2.2, 1) * (1 - belly) + (1 - .8 * np.clip(gap, 0, 1)) * belly
        dx, dy = 4.8 / .92 / (S * (1 - 2 * pad) / 4), LONG / (S * (1 - 2 * pad))
        H = H * .020
        gx, gy = np.gradient(H, axis=1) / dx, np.gradient(H, axis=0) / dy
        n = np.stack([-gx, gy, np.ones_like(gx)], -1)
        n /= np.linalg.norm(n, axis=-1, keepdims=True)
        C[:, w], N[:, w] = n8(_srgb(np.clip(K, 0, 1))), np.uint8(np.clip(n * 127.5 + 128, 0, 255))
        O[:, w, 0], O[:, w, 1] = n8(.45 + .55 * near), n8(.47 - .13 * np.minimum(rim * 2, 1) * (1 - belly) - .08 * belly)
    return [C, O, N]


def apply(ch, scene, tier, opts):
    from . import parts
    from .bones import _orb

    v, rng = ch.values, ch.rng("snakes", "looks")
    n = max(6, round(MANY[tier] * (.35 + .65 * float(v["fantasy.snakes"]))))
    rings, head, sides = RINGS[tier]
    thick = 1.0
    if opts.get("few"):  # the smallest figures: thin ones would become shreds
        n, (rings, head, sides), thick = 12, (7, 3, 4), 1.9
    bodies, eyes, tongues = [], [], []
    ball, tri = _orb({1: 2, 2: 2, 3: 1, 4: 1}[tier])
    tri = np.c_[tri, tri[:, 2]]
    for Q in paths(ch, n):
        g, shows = thick * rng.uniform(.92, 1.20), rng.random() < .30
        body, two, (p, t, s, u) = _snake(Q, g, rings, head, sides, int(rng.choice(4, p=(.4, .25, .1, .25))))
        bodies.append((*body, "snake", "head", None))
        if tier <= 3:
            eyes += [((e + ball * .115 * g) / 100, tri, np.zeros((len(ball), 2)), tri, "snake", "head", None) for e in two]
        if shows and tier <= 3:
            for way in (-1, 1):
                q = np.stack([p - t * .3, p + t * .35 - u * .02, p + t * .75 + s * way * .03 + u * .02, p + t * 1.1 + s * way * .17 + u * .08, p + t * 1.4 + s * way * .33 + u * .20])
                tongues.append((*parts.tube(q / 100, np.array([.05, .05, .045, .03, .012]) / 100, 5, "snake"), "head", None))
    S = min(SIZE[tier], int(opts.get("texture_size") or SIZE[tier]))
    C, O, N = pictures(S, v.get("fantasy.snake_color") or OLIVE)
    m = Material("fantasy_snakes", "horn", tuple(float(x) for x in linear(v.get("fantasy.snake_color") or OLIVE)), .4, params={"specular": .5})
    m.maps.update(base_color=scene.add_texture("snake_color", C), orm=scene.add_texture("snake_orm", O, "data"), normal=scene.add_texture("snake_normal", N, "data"))
    scene.add_material(m)
    one = lambda bits, name: scene.add_mesh(parts._mesh(ch, bits, name, name, (1, 1), {"snake": 0}))
    one(bodies, "fantasy_snakes")
    if eyes:
        scene.add_material(Material("fantasy_snake_eyes", "plain", (.014, .010, .004), .07, params={"specular": .6}))
        one(eyes, "fantasy_snake_eyes")
    if tongues:
        scene.add_material(Material("fantasy_snake_tongues", "plain", (.11, .008, .012), .35))
        one(tongues, "fantasy_snake_tongues")
