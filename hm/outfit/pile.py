"""Fur that stands off the cloth at tiers 2 to 4. At tier 1 fuzz.py grows its hairs one by one.

A coat of fur that is only painted looks like wool: what one knows fur by is its ragged, soft outline. `grow` lays tufts on small cards over every region of a garment whose cloth is of the
kind "fur" (fabric.py): evenly spread, combed down the cloth, each in the colour that is painted below it. They go with the cloth they stand on (`Mesh.rides`, see hm/drape.py)."""
from __future__ import annotations

import functools

import numpy as np
import scipy.sparse as sp

from .. import geom, tiers
from ..scene import Material, Mesh

APART = {2: .019, 3: .034, 4: .060}  # metres between two tufts
MOST = {2: 6500, 3: 1600, 4: 420}
TILES = {2: (6, 5), 3: (5, 4), 4: (4, 3)}  # tufts side by side, shades below each other
SIZE = {2: 1024, 3: 512, 4: 256}


def grow(ch, scene, tier, p, m, region, keep, opts):
    """Tufts on mesh m of the placed garment p. region: per face of m; keep: the garment's point of every point of m."""
    from . import paint

    for r in np.unique(region):
        cloth, reg = paint.region_cloth(p.item, int(r), p.options)
        if cloth["kind"] == "fur":
            _region(ch, scene, tier, p, m, region == r, keep, opts, cloth, reg["name"])


def _region(ch, scene, tier, p, m, on, keep, opts, cloth, name):
    from . import fit, fuzz

    it, V = p.item, m.V.astype(np.float64)
    T, of = geom.triangulate(m.F)
    uvT = geom.triangulate(m.uvF)[0]
    c = np.cross(V[T[:, 1]] - V[T[:, 0]], V[T[:, 2]] - V[T[:, 0]])
    area = np.linalg.norm(c, axis=1) / 2
    out = fit.outward(p, fit.felt(ch)[2])[keep]
    k = on[of] & (np.einsum("nd,nd->n", geom.normalize(c), geom.normalize(out[T].sum(1))) > .25)  # not the inside
    if p.hidden is not None:
        k &= ~p.hidden[keep][T].any(1)
    T, uvT, area = T[k], uvT[k], area[k]
    if not len(T) or area.sum() < 4e-4:
        return
    rng, long = ch.rng("pile", m.name, name, tier), cloth["fuzz_length"][1] * (1.15 if cloth["fuzz_length"][1] > .02 else 1.6)
    apart = max(APART[tier] * (1 if long > .02 else .72), (area.sum() / MOST[tier]) ** .5)
    n = min(int(area.sum() / apart ** 2) + 1, MOST[tier])
    t = np.minimum(np.searchsorted(np.cumsum(area), rng.random(8 * n) * area.sum()), len(T) - 1)
    a, b = np.sqrt(rng.random(len(t))), rng.random(len(t))
    B = np.stack([1 - a, a * (1 - b), a * b], 1)
    P = np.einsum("nk,nkd->nd", B, V[T[t]])
    first = np.unique(np.floor(P / (apart * 1.12)).astype(np.int64) @ np.array([1, 4096, 4096 * 4096]), return_index=True)[1]  # one in every little box: evenly spread
    first = rng.permutation(first)[:n]
    t, B, P = t[first], B[first], P[first]
    ok, col = fuzz._look(scene, scene.materials[m.materials[0]], np.einsum("nk,nkd->nd", B, m.uv.astype(np.float64)[uvT[t]]))
    t, B, P, col = t[ok], B[ok], P[ok], col[ok]
    n = len(t)
    if n < 6:
        return
    N = geom.normalize(np.einsum("nk,nkd->nd", B, out[T[t]]))
    if fit._sewn(it):  # down the cloth, so along a sleeve too
        d = fuzz._down(m, uvT, T)[t]
    else:  # a collar, a cuff, a hat: down and away from the middle
        mid = np.median(V[:, [0, 2]], 0)
        d = np.stack([P[:, 0] - mid[0], np.zeros(n), P[:, 2] - mid[1]], 1)
        d = geom.normalize(d) * .55 + [0, -1, 0]
    d = geom.normalize(d) + .30 * rng.normal(size=(n, 3))
    d = geom.normalize(d - np.einsum("nd,nd->n", d, N)[:, None] * N)
    side, rows = np.cross(N, d), 2 if tier == 2 else 1
    L = long * rng.uniform(.82, 1.18, n) * (1 if tier < 4 else 1.15)
    W = np.maximum(1.75 * apart, .60 * L)
    s = np.linspace(0, 1, rows + 1)[None, :, None]
    e = np.radians({2: 27, 3: 24, 4: 19}[tier] + 6 * rng.normal(size=n)).clip(.12, .8)[:, None, None]
    mid = P[:, None] - N[:, None] * .0015 + (d[:, None] * np.cos(e) * s + N[:, None] * np.sin(e) * (s - .25 * s ** 2)) * L[:, None, None]
    mid[..., 1] -= .16 * L[:, None] * s[..., 0] ** 2
    half = side[:, None] * (W[:, None, None] * .5) * np.interp(s, [0, .5, 1], [.85, 1, .85])
    X = np.stack([mid - half, mid + half], 2).reshape(-1, 3)
    q = 2 * (rows + 1)
    F = np.concatenate([np.arange(n)[:, None] * q + [2 * i, 2 * i + 1, 2 * i + 3, 2 * i + 2] for i in range(rows)]).astype(np.int32)
    across, shades = TILES[tier]
    lab, cols = fuzz._groups(col, rng, shades)
    cols = np.concatenate([cols, np.repeat(cols[-1:], shades - len(cols), 0)])
    c, flip, pad = rng.integers(0, across, n), rng.random(n) < .5, .02
    x = np.stack([np.where(flip, 1 - pad, pad), np.where(flip, pad, 1 - pad)], 1)
    u = np.broadcast_to(((c[:, None] + x) / across)[:, None], (n, rows + 1, 2))
    v = np.broadcast_to((lab[:, None, None] + pad + (1 - 2 * pad) * np.linspace(0, 1, rows + 1)[None, :, None]) / shades, (n, rows + 1, 2))
    S = SIZE[tier]
    uv = np.stack([u, v], -1).reshape(-1, 2) * [S // across * across / S, S // shades * shades / S]
    C, A = picture(tuple(map(tuple, np.round(cols, 4).tolist())), S, tier)
    name = f"{m.name}_{name}_pile"
    mat = Material(name, "feather", tuple(float(a) for a in col.mean(0)), .80, params={"alpha_mode": "MASK", "alpha_cutoff": .36, "specular": .2, "sheen": .10, "translucent": .06 if tier < 4 else 0.0})
    mat.maps["base_color"], mat.maps["alpha"] = scene.add_texture(name + "_color", C), scene.add_texture(name + "_alpha", A, "data")
    G = sp.csr_matrix((np.repeat(B, q, 0).ravel(), (np.repeat(np.arange(n * q), 3), np.repeat(T[t], q, 0).ravel())), shape=(n * q, len(V)))
    soft = geom.normalize(N[:, None] * .9 + d[:, None] * (.30 * s))
    o = Mesh(name, "accessory", X.astype(np.float32), F, uv.astype(np.float32), F, scene.add_material(mat), N=np.repeat(soft, 2, 1).reshape(-1, 3).astype(np.float32),
             meta={"part": "pile", "two_sided": True, "layer": p.layer, "item": it.id, "slot": m.meta.get("slot"), "label": m.meta.get("label"), "licence": m.meta.get("licence", ""), "author": m.meta.get("author", "")})
    if it.moves == "rigid":
        o.W = (G @ m.W).tocsr().astype(np.float32)
    else:
        tiers.follow(o, (G @ p.T[keep]).tocsr().astype(np.float32), morphs=bool(m.morphs))
    o.rides = (m.name, G)  # cloth that falls (hm/drape.py) takes its fur along
    scene.add_mesh(o)


@functools.lru_cache(maxsize=16)
def picture(cols, S, tier):
    """Tufts side by side, one row for every shade (linear colours): colour (S, S, 3) and how solid it is (S, S). A tuft is a handful of thin locks of unequal length that end in fine points;
    the roots fade in, so that no edge shows where a card begins."""
    import cv2

    from . import fabric

    rng, z, (many, shades) = np.random.default_rng(5), 3, TILES[tier]
    w, h = S // many, S // shades
    A, K = np.zeros((h * z, w * many * z), np.uint8), np.zeros((h * z, w * many * z), np.uint8)
    locks, hairs, thick = {2: (15, 17, 1.35), 3: (11, 12, 1.45), 4: (7, 8, 1.6)}[tier]
    q = np.linspace(0, 1, 14)
    for c in range(many):
        for x_ in rng.permutation(np.linspace(.13, .87, locks) + rng.uniform(-.035, .035, locks)):
            top = rng.uniform(.52, .99) * (1 - .22 * (2 * abs(x_ - .5)) ** 4)
            to, bow = x_ + .045 * rng.normal() + .06 * (x_ - .5), .040 * rng.normal()
            for _ in range(hairs):
                a = x_ + .036 * rng.normal()
                foot = max(rng.uniform(-.10, .22) + 1.2 * (a - .5) ** 2, 0)
                x = a + (to - a) * q ** 1.5 * (.78 + .15 * rng.normal()) + bow * np.sin(q * 3.0) + .016 * rng.normal() * np.sin(q * 5 + rng.random() * 6) * q
                P = np.stack([(c + np.clip(x, .02, .98)) * w * z, h * z - 1 - (foot + q * max(top * rng.uniform(.62, 1.03) - foot, .2)) * h * z], 1)
                tone = int(np.clip(rng.normal(190, 38), 95, 255))
                for j in range(13):
                    i_, k_ = (tuple(int(v * 8) for v in P[j + d]) for d in (0, 1))
                    th = max(int(round((1 - .72 * q[j] ** 1.5) * thick * z * .72)), 1)
                    cv2.line(A, i_, k_, 255, th, cv2.LINE_AA, 3), cv2.line(K, i_, k_, tone, th, cv2.LINE_AA, 3)
    A, K = (cv2.resize(a, (w * many, h), interpolation=cv2.INTER_AREA) for a in (A, K))
    y = np.linspace(1, 0, h)[:, None]
    tone = np.where(A > 8, K / np.maximum(A.astype(np.float32), 1), .72)
    tone = np.where(A > 40, tone, cv2.GaussianBlur(np.float32(tone), (0, 0), 2.0))
    shade = (.66 + .42 * tone.clip(0, 1)) * np.interp(y, [0, .35, 1], [.76, .98, 1.10])
    one = np.uint8(A * np.interp(y, [0, .05, .20], [0, .45, 1.0]))
    C, al = np.zeros((S, S, 3), np.uint8), np.zeros((S, S), np.uint8)
    for i in range(shades):
        rows = slice(S - (i + 1) * h, S - i * h)
        C[rows, :w * many] = np.uint8(np.clip(fabric.to_srgb(np.clip(np.float32(cols[i])[None, None] * shade[..., None], 0, 1)), 0, 1) * 255 + .5)
        al[rows, :w * many] = one
    return C, al
