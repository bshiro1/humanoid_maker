"""Few draw calls: pieces that an engine shades in the same way become one mesh with one set of pictures.

A dressed person is 20 to 28 pieces with up to 20 materials. An engine draws every one of them once for the picture and again for every
shadow. `merge` = same only joins what shares a material already (both eyes, teeth and gums, beard and hair): nothing changes but the
number of meshes. `merge` = atlas also puts the pictures of related materials side by side into one:

    tier 3   body: skin_body, clothes    head: skin_head, face (mouth, teeth, eyes), eyes_soft, hair_soft    hair
    tier 4   body: person                head: person                                                         hair

Things that need their own way of drawing stay alone: cut-out cloth (clothes_cut), sheer cloth (clothes_sheer), glass. `Look.parts` tells where
in the picture every piece went: {old material: [u from, v from, u to, v to]}.
"""
from __future__ import annotations

import dataclasses

import numpy as np

from . import materials
from .materials import Image, Look

INNER = ("eye", "mouth", "teeth", "gums", "tongue")
FILM = ("flesh", "eye_shadow", "tear")
KIND = {"person": "person", "clothes": "cloth", "clothes_cut": "cloth", "clothes_sheer": "cloth", "face": "mouth", "eyes_soft": "flesh", "hair": "hair_cards", "hair_soft": "hair_cards", "glass": "glass"}
SIDE = {4: 2048}  # the largest picture of a tier, 4096 otherwise
DENSE = {3: 2600.0, 4: 1100.0}  # pixels on a metre of cloth that are enough
SHARP = {"skin_head": 2.6, "eye": 5.0, "mouth": 1.6, "teeth": 2.4, "nail": 2.0}  # by name or kind: what people look at gets more of them


def _family(n, L, tier):
    k, mode = L.kind, L.alpha_mode
    if "transmission" in L.extra or k == "cornea":
        return n
    if k == "glass":
        return "glass"
    if k == "hair_cards":
        return "hair" if mode != "BLEND" or tier >= 4 else "hair_soft"
    if k in FILM and mode == "BLEND":
        return "eyes_soft"
    if mode == "BLEND":
        return "clothes_sheer"
    if mode == "MASK":
        return n if k == "skin" else "clothes_cut"
    if tier >= 4:
        return "person"
    return n if k == "skin" else "face" if k in INNER else "clothes"


def _piece(g, faces):
    """Some faces of a Geo as a Geo of their own."""
    F, uvF = g.F[faces], g.uvF[faces]
    k, u = np.unique(F), np.unique(uvF)
    new, newu = np.full(len(g.V), -1, np.int64), np.full(len(g.uv), -1, np.int64)
    new[k], newu[u] = np.arange(len(k)), np.arange(len(u))
    mor = {}
    for n, (i, d, dn) in g.morphs.items():
        j = new[i]
        ok = j >= 0
        if ok.any():
            mor[n] = (j[ok].astype(np.int32), d[ok], None if dn is None else dn[ok])
    return dataclasses.replace(g, V=g.V[k], F=new[F].astype(np.int32), uv=np.asarray(g.uv, np.float64)[u], uvF=newu[uvF].astype(np.int32), N=g.N[k], joints=g.joints[k], weights=g.weights[k], fmat=np.zeros(len(F), np.int32), morphs=mor)


def _join(name, role, parts, order):
    """parts: [(material, layer, Geo with one material)] -> one Geo. Layers are drawn from low to high."""
    mats = list(dict.fromkeys(m for m, _, _ in parts))
    k = max(p.joints.shape[1] for _, _, p in parts)
    wide = lambda a: np.pad(a, ((0, 0), (0, k - a.shape[1])))
    V, F, U, UF, N, J, W, M, Y, mor, n, u = [], [], [], [], [], [], [], [], [], {}, 0, 0
    for m, y, p in parts:
        V.append(p.V), F.append(p.F + n), U.append(p.uv), UF.append(p.uvF + u), N.append(p.N), J.append(wide(p.joints)), W.append(wide(p.weights))
        M.append(np.full(len(p.F), mats.index(m), np.int32)), Y.append(np.full(len(p.F), y, np.int32))
        for s, (i, d, dn) in p.morphs.items():
            mor.setdefault(s, []).append((i + n, d, dn))
        n, u = n + len(p.V), u + len(p.uv)
    cat = lambda a: np.concatenate(a)
    shapes = {}
    for s in sorted(mor, key=lambda s: order.index(s)):
        x = mor[s]
        dn = None if all(c is None for *_, c in x) else cat([np.zeros_like(d) if c is None else c for _, d, c in x])
        shapes[s] = (cat([i for i, *_ in x]).astype(np.int32), cat([d for _, d, _ in x]), dn)
    first, Y = parts[0][2], cat(Y)
    return dataclasses.replace(first, name=name, role=role, V=cat(V), F=cat(F).astype(np.int32), uv=cat(U).astype(np.float32), uvF=cat(UF).astype(np.int32), N=cat(N), joints=cat(J), weights=cat(W), materials=mats, fmat=cat(M), morphs=shapes,
                               flat=False, two_sided=any(p.two_sided for *_, p in parts), meta={}, layer=Y if Y.max() > Y.min() else None)


# ---------------------------------------------------------------- one picture for many
def _pack(sizes, W, H):
    """Rectangles into a rectangle, every one as low as possible, the tall ones first. Returns corners or None."""
    out, sky = [None] * len(sizes), [(0, 0, W)]
    for i in sorted(range(len(sizes)), key=lambda i: (-sizes[i][1], -sizes[i][0])):
        w, h = sizes[i]
        best = None
        for k, (x, _, _) in enumerate(sky):
            if x + w > W:
                break
            y, left, j = 0, w, k
            while left > 0:
                y, left, j = max(y, sky[j][1]), left - sky[j][2], j + 1
            if y + h <= H and (best is None or y < best[0]):
                best = (y, x)
        if best is None:
            return None
        y, x = best
        out[i], new = (x, y), [(x, y + h, w)]
        for a, b, c in sky:
            if a < x:
                new.append((a, b, min(c, x - a)))
            if a + c > x + w:
                new.append((max(a, x + w), b, a + c - max(a, x + w)))
        sky = []
        for s in sorted(new):
            if sky and sky[-1][1] == s[1] and sky[-1][0] + sky[-1][2] == s[0]:
                sky[-1] = (sky[-1][0], s[1], sky[-1][2] + s[2])
            else:
                sky.append(s)
    return out


def _area(p, uv):
    """Square metres and square uv units of the faces of a piece."""
    a = b = 0.0
    for c in ([0, 1, 2], [0, 2, 3]):
        T, t = p.V[p.F[:, c]], uv[p.uvF[:, c]]
        a += float(np.linalg.norm(np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0]), axis=1).sum()) / 2
        e, f = t[:, 1] - t[:, 0], t[:, 2] - t[:, 0]
        b += float(np.abs(e[:, 0] * f[:, 1] - e[:, 1] * f[:, 0]).sum()) / 2
    return a, b


@dataclasses.dataclass
class _Cell:
    """One old material: which part of its pictures is used, and where it goes."""

    name: str
    look: Look
    pieces: list
    size: tuple  # of its largest picture
    box: tuple = ()  # used pixels of that picture: x from, y from, x to, y to (beyond the picture = repeated)
    full: tuple = ()
    want: float = 1.0  # shrink that is still sharp enough
    share: float = 1.0
    at: tuple = ()
    to: tuple = ()
    grow: tuple = ()  # the box with its margin
    rect: tuple = ()  # its margin included
    soft: list = dataclasses.field(default_factory=list)  # pieces with a soft edge
    names: list = dataclasses.field(default_factory=list)


def _cells(members, images, tier, scale, even):
    out, sets = [], {}
    for n, (L, pieces) in members.items():  # materials that read the same pictures share one place
        for p in pieces:
            if L.uv_scale:
                p.uv = p.uv * np.asarray(L.uv_scale, float)
        sets.setdefault((tuple(sorted(L.images.items())), tuple(np.round(L.base_color, 3))) if L.images else n, []).append((n, L, pieces))
    for some in sets.values():
        n, L, _ = max(some, key=lambda x: sum(len(p.F) for p in x[2]))
        pieces = [p for *_, ps in some for p in ps]
        have = [images[i].data.shape for i in L.images.values() if i in images]
        W, H = (max(s[1] for s in have), max(s[0] for s in have)) if have else (16, 16)
        used = np.concatenate([p.uv[np.unique(p.uvF)] for p in pieces])
        lo, hi = used.min(0), used.max(0)
        box = (int(np.floor(lo[0] * W)), int(np.floor((1 - hi[1]) * H)), int(np.ceil(hi[0] * W)), int(np.ceil((1 - lo[1]) * H)))
        box = (box[0], box[1], max(box[2], box[0] + 1), max(box[3], box[1] + 1))
        c = _Cell(n, L, pieces, (W, H), box, (box[2] - box[0], box[3] - box[1]), soft=[p for _, l, ps in some if l.alpha_mode == "BLEND" for p in ps], names=[m for m, *_ in some])
        w = SHARP.get(n, SHARP.get(L.kind, 1.0))
        if not have:
            c.want, c.full = min(1.0, 12 / max(c.full)), c.full
        elif not even:
            a, b = np.sum([_area(p, p.uv) for p in pieces], 0)
            dense = np.sqrt(max(b, 1e-9) * W * H / max(a / scale ** 2, 1e-7))  # pixels a metre
            c.want = float(np.clip(DENSE.get(tier, 5000.0) * w / dense, min(1.0, (96 if tier <= 3 else 48) / max(c.full)), 1))
        out.append(c)
    return out


def _arrange(cells, side, pad):
    """Finds the size of the common picture and the place of every cell in it."""
    want = [c.want for c in cells]

    def sizes(k):
        return [tuple(max(4, int(np.ceil(f * w * k))) + 2 * pad for f in c.full) for c, w in zip(cells, want)]

    options = sorted({(w, h) for w in 2 ** np.arange(5, 14) for h in (w, w // 2) if w <= side}, key=lambda s: (s[0] * s[1], s[0]))
    for W, H in options:
        W, H = int(W), int(H)
        last = (W, H) == tuple(int(x) for x in options[-1])
        k = 1.0
        place = _pack(sizes(k), W, H)
        if place is None:
            lo, hi = (.02 if last else .82), 1.0
            if _pack(sizes(lo), W, H) is None:
                continue
            for _ in range(9):
                k = (lo + hi) / 2
                lo, hi = (k, hi) if _pack(sizes(k), W, H) is not None else (lo, k)
            k = lo
            place = _pack(sizes(k), W, H)
        for c, w, (x, y), (a, b) in zip(cells, want, place, sizes(k)):
            c.at, c.to, c.share = (x + pad, y + pad), (a - 2 * pad, b - 2 * pad), w * k
            fx, fy = c.full[0] / c.to[0], c.full[1] / c.to[1]
            c.grow = (c.box[0] - pad * fx, c.box[1] - pad * fy, c.box[2] + pad * fx, c.box[3] + pad * fy)
            c.rect = (x, y, a, b)
        return W, H
    raise RuntimeError(f"{len(cells)} pictures do not fit into one of {side} pixels")


def _sample(a, c, w, h):
    """The used part of a picture with its margin, at the size of its cell (w, h)."""
    import cv2

    H, W = a.shape[:2]
    x0, y0, x1, y1 = (v * s for v, s in zip(c.grow, (W / c.size[0], H / c.size[1]) * 2))
    repeat = c.box[0] < -1 or c.box[1] < -1 or c.box[2] > c.size[0] + 1 or c.box[3] > c.size[1] + 1
    k = max((x1 - x0) / w, (y1 - y0) / h)
    if k > 1.02:  # shrink with an area filter first, then read between the pixels
        a = materials._size(a, max(1, int(round(W * w / (x1 - x0)))), max(1, int(round(H * h / (y1 - y0)))))
        h2, w2 = a.shape[:2]
        x0, x1, y0, y1 = x0 * w2 / W, x1 * w2 / W, y0 * h2 / H, y1 * h2 / H
    X = x0 + (np.arange(w) + .5) * (x1 - x0) / w - .5
    Y = y0 + (np.arange(h) + .5) * (y1 - y0) / h - .5
    H, W = a.shape[:2]
    if repeat:
        X, Y = X % W, Y % H
        a = np.concatenate([a, a[:, :1]], 1)
        a = np.concatenate([a, a[:1]], 0)
    mx, my = np.meshgrid(X.astype(np.float32), Y.astype(np.float32))
    if max(a.shape[:2]) >= 32767:
        raise RuntimeError("picture too large")
    r = cv2.remap(np.ascontiguousarray(a), mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    return r[..., None] if r.ndim == 2 else r


def _linear(c):
    c = np.asarray(c, np.float32) / 255
    return np.where(c <= .04045, c / 12.92, ((c + .055) / 1.055) ** 2.4)


def _byte(c):
    return (np.clip(c, 0, 1) * 255 + .5).astype(np.uint8)


def _mask_alpha(a, cut):
    """Soft edges for a material that only knows there or not there: as much stays as the eye saw before."""
    v = np.sort(a[a > 8].astype(np.float32))
    if not len(v):
        return a
    keep = v.mean() / 255
    t = max(float(v[int(np.clip((1 - keep) * len(v), 0, len(v) - 1))]), 12.0)
    return np.minimum(a.astype(np.float32) * (cut * 255 + 1) / t, 255).astype(np.uint8)


def _harden(a, c, p, size, cut, pad):
    """Alpha of the part of a picture that belongs to a piece with soft edges (hairline, brows, lashes)."""
    u = p.uv[np.unique(p.uvF)]
    lo, hi = u.min(0), u.max(0)
    k = (c.to[0] / c.full[0], c.to[1] / c.full[1])
    x = [int((v * size[0] - c.box[0]) * k[0] + c.at[0]) for v in (lo[0], hi[0])]
    y = [int(((1 - v) * size[1] - c.box[1]) * k[1] + c.at[1]) for v in (hi[1], lo[1])]
    s = (slice(max(y[0] - pad // 2, 0), y[1] + pad // 2 + 1), slice(max(x[0] - pad // 2, 0), x[1] + pad // 2 + 1), 3)
    a[s] = _mask_alpha(a[s], cut)


def _atlas(fam, members, images, extra, tier, side, prefix, scale):
    even = fam in ("hair", "hair_soft", "eyes_soft")
    cells = _cells(members, images, tier, scale, even)
    big = max((c for c in cells), key=lambda c: sum(len(p.F) for p in c.pieces)).look
    pad = 4 if side <= 1024 else 6
    modes, two = {l.alpha_mode for l, _ in members.values()}, any(l.two_sided for l, _ in members.values())
    c = cells[0]
    if len(cells) == 1 and max(c.size) <= side and min(c.box[:2]) >= -1 and c.box[2] <= c.size[0] + 1 and c.box[3] <= c.size[1] + 1:  # one set of pictures: they stay as they are
        L = dataclasses.replace(big, name=fam, kind=KIND[fam], two_sided=two, uv_scale=None, parts={n: [0, 0, 1, 1] for n in c.names})
        if len(modes) > 1:
            L.alpha_mode, L.cutoff = "MASK", max([l.cutoff for l, _ in members.values() if l.alpha_mode == "MASK"], default=.38)
            im = images[L.images["base_color"]]
            a = im.data.copy()
            c.at, c.to, c.full, c.box = (0, 0), a.shape[1::-1], a.shape[1::-1], (0, 0)
            for p in c.soft:
                _harden(a, c, p, (a.shape[1], a.shape[0]), L.cutoff, pad)
            n = f"{prefix}{fam}_cut_color"
            images[n], L.images = Image(n, a, "base_color"), L.images | {"base_color": n}
        return L
    W, H = _arrange(cells, side, pad)
    L = Look(fam, KIND[fam], two_sided=two, hints=dict(big.hints), roughness=1.0, metallic=1.0)
    L.alpha_mode = "BLEND" if modes == {"BLEND"} and fam != "hair" else "OPAQUE" if modes == {"OPAQUE"} else "MASK"
    L.cutoff = max([l.cutoff for l, _ in members.values() if l.alpha_mode == "MASK"], default=.38 if fam == "hair" else .5)
    pic = lambda c, slot: images[c.look.images[slot]].data if slot in c.look.images else None
    spot = lambda c: (slice(c.rect[1], c.rect[1] + c.rect[3]), slice(c.rect[0], c.rect[0] + c.rect[2]))

    def add(slot, a, kind=None):
        n = f"{prefix}{fam}_{ {'base_color': 'color'}.get(slot, slot)}"
        images[n] = Image(n, a, kind or slot)
        return n

    # colour, with the tint of every material baked in
    clear = L.alpha_mode != "OPAQUE"
    col = np.zeros((H, W, 4 if clear else 3), np.uint8)
    mean = []
    for c in cells:
        a, (_, _, w, h) = pic(c, "base_color"), c.rect
        tint = np.asarray(c.look.base_color[:3], np.float32)
        if a is None:
            r = np.broadcast_to(_byte(materials._srgb(tint)), (h, w, 3)).copy()
            al = np.full((h, w), 255, np.uint8)
        else:
            r = _sample(a, c, w, h)
            al = r[..., 3] if r.shape[2] == 4 else np.full((h, w), 255, np.uint8)
            r = r[..., :3]
            if np.abs(tint - 1).max() > .002:
                r = _byte(materials._srgb(_linear(r) * tint))
        if c.look.alpha < .999:
            al = (al * c.look.alpha + .5).astype(np.uint8)
        if L.alpha_mode == "MASK" and c.look.alpha_mode == "MASK" and abs(c.look.cutoff - L.cutoff) > .01:
            al = np.minimum(al * (L.cutoff / max(c.look.cutoff, .05)), 255).astype(np.uint8)
        col[spot(c)] = np.concatenate([r, al[..., None]], 2) if clear else r
        for p in c.soft if L.alpha_mode == "MASK" else ():
            _harden(col, c, p, c.size, L.cutoff, pad)
        mean.append(r.reshape(-1, 3).mean(0))
    free = np.ones((H, W), bool)
    for c in cells:
        free[spot(c)] = False
    col[free, :3] = np.mean(mean, 0).astype(np.uint8)
    L.images["base_color"] = add("base_color", col)
    # occlusion, roughness, metal
    orm = np.empty((H, W, 3), np.uint8)
    orm[:] = (255, 200, 0)
    for c in cells:
        a, l, (_, _, w, h) = pic(c, "orm"), c.look, c.rect
        r = np.broadcast_to(np.uint8([255, 255, 255]), (h, w, 3)) if a is None else _sample(a, c, w, h)[..., :3]
        r = r * np.float32([1, l.roughness, l.metallic])
        if l.kind == "eye":  # a lamp nearby would glow on them like a torch
            r[..., 1] = np.maximum(r[..., 1], 51)
        if l.kind == "eye_shadow":
            r[..., 1] = 255
        orm[spot(c)] = np.clip(r + .5, 0, 255).astype(np.uint8)
    L.images["orm"] = add("orm", orm)
    if any("normal" in c.look.images for c in cells):
        nrm = np.empty((H, W, 3), np.uint8)
        nrm[:] = (128, 128, 255)
        for c in cells:
            a, (_, _, w, h) = pic(c, "normal"), c.rect
            if a is None:
                continue
            r = _sample(a, c, w, h)[..., :3]
            if abs(c.look.normal_scale - 1) > .02:
                v = r.astype(np.float32) / 127.5 - 1
                v[..., :2] *= c.look.normal_scale
                r = ((v / np.maximum(np.linalg.norm(v, axis=2, keepdims=True), 1e-6) + 1) * 127.5 + .5).astype(np.uint8)
            nrm[spot(c)] = r
        L.images["normal"] = add("normal", nrm)
    X = [c.look.extra for c in cells]
    if any("emission" in x for x in X):
        top = max(float(x.get("emission_strength", 0)) for x in X if "emission" in x)
        em = np.zeros((H, W, 3), np.uint8)
        for c, x in zip(cells, X):
            if "emission" in x:
                a, (_, _, w, h) = pic(c, "emission"), c.rect
                e = np.float32(x["emission"]) * (float(x.get("emission_strength", 1)) / max(top, 1e-6))
                em[spot(c)] = _byte(materials._srgb((np.ones((h, w, 3), np.float32) if a is None else _linear(_sample(a, c, w, h)[..., :3])) * e))
        L.images["emission"] = add("emission", em)
        L.extra["emission"], L.extra["emission_strength"] = [1.0, 1.0, 1.0], top
    _finish(L, cells, images, W, H, add)
    for k in ("anisotropy", "anisotropy_rotation"):
        if k in big.extra:
            L.extra[k] = big.extra[k]
    slots = {s: im for c in cells for s, im in c.look.side.items() if im in extra}
    for s, one in slots.items():  # pictures for skin and hair shaders
        q = max(1, max(W, H) // max(extra[one].data.shape[:2]))
        a = np.full((H // q, W // q, extra[one].data.shape[2]), 128, np.uint8)
        for c in cells:
            if c.look.side.get(s) in extra:
                x, y, w, h = c.rect
                r = _sample(extra[c.look.side[s]].data, c, w, h)
                r = materials._size(r, max(1, w // q), max(1, h // q))
                b = a[y // q:y // q + r.shape[0], x // q:x // q + r.shape[1]]
                b[:] = r[:b.shape[0], :b.shape[1], :a.shape[2]]
        n = f"{prefix}{fam}_{s}"
        extra[n] = Image(n, a, extra[one].slot)
        L.side[s] = n
    # and the points move to the new places
    for c in cells:
        k = np.array([c.to[0] / c.full[0], c.to[1] / c.full[1]])
        for p in c.pieces:
            x = (p.uv[:, 0] * c.size[0] - c.box[0]) * k[0] + c.at[0]
            y = ((1 - p.uv[:, 1]) * c.size[1] - c.box[1]) * k[1] + c.at[1]
            p.uv = np.stack([x / W, 1 - y / H], 1)
        L.parts |= dict.fromkeys(c.names, [round(v, 4) for v in (c.at[0] / W, 1 - (c.at[1] + c.to[1]) / H, (c.at[0] + c.to[0]) / W, 1 - c.at[1] / H)])
    return L


def _finish(L, cells, images, W, H, add):
    """Shine, lacquer and velvet of the single materials: small pictures when they differ, a number when they do not."""
    X = [c.look.extra for c in cells]
    q = max(1, max(W, H) // 512)
    small = lambda c: (slice(c.rect[1] // q, -(-(c.rect[1] + c.rect[3]) // q)), slice(c.rect[0] // q, -(-(c.rect[0] + c.rect[2]) // q)))
    if any("specular" in x or "specular_map" in x for x in X):
        v = [float(x.get("specular", 1.0)) for x in X]
        if max(v) - min(v) < .03 and not any("specular_map" in x for x in X):
            L.extra["specular"] = v[0]
        else:
            a = np.full((H // q, W // q, 4), 255, np.uint8)
            top = max(1.0, *v)
            for c, x, s in zip(cells, X, v):
                y = small(c)
                h, w = a[y].shape[:2]
                m = images[x["specular_map"]].data if x.get("specular_map") in images else None
                a[y][..., 3] = np.clip((255 if m is None else materials._size(_sample(m, c, c.rect[2], c.rect[3])[..., -1:], w, h)[..., 0]) * (s / top), 0, 255)
            L.extra["specular"], L.extra["specular_map"] = top, add("specular", a)
    if any(x.get("coat", 0) > .01 for x in X):
        a = np.zeros((H // q, W // q, 3), np.uint8)
        for c, x in zip(cells, X):
            a[small(c)] = (round(min(x.get("coat", 0), 1) * 255), round(x.get("coat_roughness", .3) * 255), 0)
        L.extra["coat"], L.extra["coat_roughness"], L.extra["coat_map"], L.extra["coat_rough_map"] = 1.0, 1.0, add("coat", a), True
    if any("sheen" in x for x in X):
        v = [np.float32(x.get("sheen", (0, 0, 0))) for x in X]
        r = [float(x.get("sheen_roughness", .5)) for x in X]
        if max(np.abs(i - v[0]).max() for i in v) < .03:
            L.extra["sheen"], L.extra["sheen_roughness"] = [float(i) for i in v[0]], r[0]
        else:
            top = float(max(i.max() for i in v))
            a = np.zeros((H // q, W // q, 4), np.uint8)
            for c, i, k in zip(cells, v, r):
                a[small(c)] = (*_byte(materials._srgb(i / top)), round(k * 255))
            L.extra["sheen"], L.extra["sheen_roughness"], L.extra["sheen_map"] = [top] * 3, 1.0, add("sheen", a)


def _stain(looks, images, groups, scale):
    """Tier 4: brows, stubble and the soft edge of the hairline are painted on the skin. As cards with a hard edge they look like a marker pen."""
    import cv2

    from .. import bake, geom
    from . import prep

    skin, film = groups.get("person", {}).get("skin_head"), groups.get("hair", {})
    im = images.get(looks["skin_head"].images.get("base_color")) if skin else None
    if im is None or im.data.shape[0] != im.data.shape[1] or not any(looks[n].alpha_mode == "BLEND" for n in film):
        return
    size, UV, X = im.data.shape[0], [], []
    for p in skin:
        T, face = prep.triangulate(p.V, p.F)
        UV.append(p.uv[prep._same_split(p.F, p.uvF, T, face)]), X.append(p.V[T])
    t, b = bake.raster(np.concatenate(UV).astype(np.float32), size)
    P = np.zeros((size, size, 3), np.float32)
    geom._interp(t, b, np.concatenate(X).astype(np.float32), P)
    out = im.data.copy()
    for n in list(film):
        L, keep = looks[n], []
        pic = images.get(L.images.get("base_color"))
        for p in film[n]:
            flat, shell = p.name.startswith(("brows", "beard_base")), p.name.startswith("hair_cap")
            if L.alpha_mode != "BLEND" or pic is None or not (flat or shell):
                keep.append(p)
                continue
            far = .007 * scale
            ys, xs = np.nonzero((t >= 0) & (P > p.V.min(0) - far).all(2) & (P < p.V.max(0) + far).all(2))
            if len(ys):
                S = geom.Surface(p.V, p.F)
                tri, bary, _, _ = S.closest(P[ys, xs], max_dist=far)
                ok = tri >= 0
                ys, xs = ys[ok], xs[ok]
                uv = np.einsum("nk,nkd->nd", bary[ok], p.uv[prep._same_split(p.F, p.uvF, S.T, S.face_of_tri)][tri[ok]])
                H, W = pic.data.shape[:2]
                c = np.empty((0, 4)) if not len(uv) else np.concatenate([cv2.remap(pic.data, x[None, :, 0], x[None, :, 1], cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0] for x in
                                                                          np.array_split(np.stack([uv[:, 0] * W - .5, (1 - uv[:, 1]) * H - .5], 1).astype(np.float32), len(uv) // 30000 + 1)])
                a = c[:, 3:4] / 255.0 * L.alpha if c.shape[1] == 4 else np.ones((len(c), 1))
                if shell:  # single short hairs become dashes on a picture this small: a soft shade along the hairline instead
                    F = np.zeros((size, size, 4), np.float32)
                    F[ys, xs] = np.concatenate([c[:, :3] * a, a], 1)
                    F = cv2.GaussianBlur(F, (0, 0), size / 160)[ys, xs]
                    a = .75 * F[:, 3:]
                    c = F[:, :3] / np.maximum(F[:, 3:], 1e-3)
                out[ys, xs, :3] = (out[ys, xs, :3] * (1 - a) + c[:, :3] * a + .5).astype(np.uint8)
            if shell:
                keep.append(p)
        film[n] = keep
        if not keep:
            film.pop(n)
    images[im.name] = dataclasses.replace(im, data=out)


# ---------------------------------------------------------------- the whole person
def merge(geos, looks, images, extra, tier, how="auto", max_texture=None, prefix="", scale=1.0, one_mesh=False, taken=()):
    """how: none, same, atlas or auto (tiers 1 and 2: same, 3 and 4: atlas). Returns geos, looks, images, side pictures."""
    how = {True: "atlas", False: "none", None: "auto"}.get(how, how)
    if how not in ("auto", "none", "same", "atlas"):
        raise ValueError(f"merge is none, same, atlas or auto, not '{how}'")
    if how == "auto":
        how = "same" if tier <= 2 else "atlas"
    if how == "none" or tier >= 5 or len(geos) < 2:
        return geos, looks, images, extra
    from .. import model

    order = [n for n in model.base().expr_names]
    order += sorted({n for g in geos for n in g.morphs} - set(order))
    far = lambda p: max((float(np.abs(d).max(initial=0)) for _, d, _ in p.morphs.values()), default=0) / scale
    moves = lambda p: bool(p.morphs)
    free = set(taken)

    def name(n):
        while n.lower() in free:
            n += "_mesh"
        free.add(n.lower())
        return n

    if how == "same":  # meshes with the very same materials become one, nothing else changes
        sets, done = {}, []
        for g in geos:
            sets.setdefault((tuple(sorted({g.materials[i] for i in np.unique(g.fmat)})), moves(g)), []).append(g)
        free |= {g.name.lower() for g in geos}
        for some in sets.values():
            if len(some) == 1:
                done += some
                continue
            big = max(some, key=lambda g: len(g.F))
            free -= {g.name.lower() for g in some}
            ps = []
            for g in some:
                for i in np.unique(g.fmat):
                    p = _piece(g, np.nonzero(g.fmat == i)[0])
                    ps.append((g.materials[i], 0, p))
            done.append(_join(name({"eye": "eyes", "tear": "tears"}.get(big.name[:-2], big.name[:-2]) if big.name[-2:] in ("_l", "_r") else big.name), big.role, ps, order))
        return done, looks, images, extra
    groups = {}  # family -> material -> pieces
    for g in geos:
        for i, n in enumerate(g.materials):
            f = np.nonzero(g.fmat == i)[0]
            if len(f):
                p = _piece(g, f)
                p.materials = [n]
                groups.setdefault(_family(n, looks[n], tier), {}).setdefault(n, []).append(p)
    top = min(int(max_texture or 1 << 14), SIDE.get(tier, 4096))
    if tier >= 4:
        _stain(looks, images, groups, scale)
        groups = {k: v for k, v in groups.items() if v}
    out, parts = {}, []
    for fam, members in groups.items():
        if len(members) == 1:
            n = next(iter(members))
            out[n] = looks[n]
            use = {n: n}
        else:
            members = {n: (looks[n], members[n]) for n in sorted(members, key=lambda n: materials.ORDER.get(looks[n].kind, 5))}
            out[fam] = _atlas(fam, members, images, extra, tier, top // 2 if tier >= 4 and fam != "person" else top, prefix, scale)
            use, members = dict.fromkeys(members, fam), {n: p for n, (_, p) in members.items()}
        parts.append((fam, [(use[n], materials.ORDER.get(looks[n].kind, 5) if out[use[n]].alpha_mode == "BLEND" else 0, p) for n, ps in members.items() for p in ps]))
    used = {i for L in out.values() for i in (*L.images.values(), *(v for k, v in L.extra.items() if k.endswith("_map") and isinstance(v, str)))}
    seen = {i for L in out.values() for i in L.side.values()}
    images, extra = {k: v for k, v in images.items() if k in used}, {k: v for k, v in extra.items() if k in seen}
    done, body, head, hair = [], [], [], []
    for fam, ps in parts:
        for m, y, p in ps:
            if p.role not in ("body", "hair_cards", "lashes", "hair") and fam in ("clothes", "clothes_cut", "clothes_sheer", "person", "glass") and p.morphs and far(p) < .002 and looks_like_cloth(p):
                p.morphs = {}
        with_, without = [x for x in ps if moves(x[2])], [x for x in ps if not moves(x[2])]
        if with_ and without and fam != "person" and (sum(len(x[2].V) for x in without) < 1500 or (tier >= 4 and fam == "hair")):
            with_, without = ps, []
        head += with_
        (hair if fam == "hair" else body).extend(without)
    if one_mesh or not head:
        body, head = body + head, []
    for n, role, some in (("body", "body", body), ("head", "head", head), ("hair", "hair_cards", hair)):
        if some:
            done.append(_join(name(n), role, some, order))
    return done, out, images, extra


def looks_like_cloth(p):
    return p.role in ("garment", "shoes", "accessory", "nails", "cloth", "outfit") or bool(p.meta.get("slot"))
