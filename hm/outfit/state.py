"""What life does to clothes: fading, pilling, patches, holes, frayed hems, stains, dirt, mud, dust, blood, fire, water and snow.

Everything is placed on the body (metres on the reference body), so it runs on across seams and from one garment to the next: mud climbs from the
shoes to the trousers to the coat. `apply` changes the pictures in a paint.Work."""
from __future__ import annotations

import cv2
import numpy as np

from .. import noise
from . import paint_kernels as K

STATES = {  # style key -> (label, word at 1, words an AI or a player might type)
    "fade": ("Worn out", "faded, rubbed", ("worn", "faded", "old clothes", "washed out")), "creases": ("Creased", "crumpled", ("wrinkled", "crumpled", "creased")), "pilling": ("Pilling", "full of little balls of lint", ("pilled", "lint", "bobbles")),
    "patches": ("Patched", "patched all over", ("patches", "mended", "repaired")), "torn": ("Torn", "full of holes and rips", ("ripped", "holes", "ripped jeans", "tattered", "rags", "distressed")), "frayed": ("Frayed hems", "threads hang from every edge", ("frayed", "raw hem", "cut-off")),
    "stains": ("Stains", "badly stained", ("stained", "spots", "sweat")), "dirt": ("Dirty clothes", "filthy", ("dirty clothes", "grimy", "filthy clothes")), "mud": ("Mud", "muddy up to the waist", ("muddy", "muddy clothes", "swamp")), "dust": ("Dust", "covered in dust", ("dusty", "sand", "desert dust", "ash")),
    "blood": ("Blood on clothes", "soaked", ("bloody clothes", "blood stains", "wounded")), "burnt": ("Burnt", "charred", ("scorched", "charred", "fire damage")), "wet": ("Wet clothes", "soaked", ("wet clothes", "soaked", "rain")), "snow": ("Snow on clothes", "covered in snow", ("snowy", "frost", "winter storm")),
}
smooth = lambda x: np.clip(x, 0, 1) ** 2 * (3 - 2 * np.clip(x, 0, 1))


class Ground:
    """Noise and body positions at the working size."""

    def __init__(self, S, seed):
        self.S, self.L = S, S.low
        self.q = self.L.size
        self.i = self.L.idx
        self.P = self.L.P.reshape(-1, 3)[self.i] * 100  # centimetres
        self.off = np.random.default_rng([int(seed) & 0x7FFFFFFF, 5]).uniform(-300, 300, 3).astype(np.float32)
        self.seed = int(seed) & 0x7FFFFFFF
        self.made = {}

    def rng(self, k):
        return np.random.default_rng([self.seed, k])

    def n(self, freq, octaves, k, ridged=False, stretch=None):
        """Noise -1..1 for the covered pixels. freq: waves per centimetre."""
        key = (freq, octaves, k, ridged, stretch)
        if key not in self.made:
            P = self.P + self.off if stretch is None else (self.P + self.off) * np.asarray(stretch, np.float32)
            self.made[key] = noise.fbm(P.astype(np.float32), freq, octaves, seed=k, ridged=ridged).astype(np.float32).reshape(-1)
        return self.made[key]

    def cells(self, freq, k):
        a, b, i = noise.worley((self.P + self.off).astype(np.float32), freq, 1.0, k)
        return a.reshape(-1), b.reshape(-1), i.reshape(-1).astype(np.float32)

    def get(self, field):
        return field.reshape(self.q * self.q, -1)[self.i] if field.ndim == 3 else field.ravel()[self.i]

    def out(self, x):
        """Values of the covered pixels as a picture; the empty pixels next to a panel copy their neighbours."""
        a = np.zeros((self.q * self.q, 1), np.float32)
        a[self.i, 0] = x
        d, s = self.L.spill
        K.bleed(a, d, s)
        return a.reshape(self.q, self.q)


def apply(item, S, W, style, ao, cloths):
    k = {n: float(style.get(n, 0) or 0) for n in STATES}
    if not any(k[n] > 0 for n in STATES if n != "creases"):
        return
    G = Ground(S, style.get("seed", 0) or 0)
    main = cloths[0]
    soft = main["shader"] == "cloth"
    for n in ("fade", "pilling", "patches", "torn", "frayed", "stains", "dirt", "dust", "mud", "blood", "burnt", "wet", "snow"):
        if item.slot in ("shoes", "socks") and n in ("patches", "frayed", "torn"):
            continue  # sewn and torn places on shoes look like mistakes
        if k[n] > 0 and (soft or n not in ("pilling", "frayed")) and (item.moves == "cloth" or n not in ("patches", "torn", "frayed")):
            globals()["_" + n](item, S, W, G, min(k[n], 1.0), style, main)


# ---------------------------------------------------------------- wear
def _fade(item, S, W, G, k, style, cloth):
    L = G.L
    edge, seam, cx = G.get(L.edge), G.get(L.seam), G.get(L.convex)
    ny, nz = G.get(L.N)[:, 1], G.get(L.N)[:, 2]
    n, fine = G.n(.10, 4, 3), G.n(.8, 3, 5)
    metal = cloth["shader"] == "metal"
    rub = .42 + .75 * n + .32 * fine + .18 * np.clip(ny, 0, 1)
    rub += .75 * np.clip(cx, 0, 1) * (.7 + fine) + .55 * np.exp(-(edge / .0022) ** 2) * (.8 + fine) + .28 * np.exp(-(seam / .0020) ** 2) * (.7 + fine) - .35 * np.clip(-cx, 0, 1)
    if item.slot in ("bottom", "one_piece"):
        from .paint import joints

        J, P = joints(item), G.P / 100
        z = np.zeros(len(P), np.float32)
        for side in ("left", "right"):
            hip, knee = J[side + "_leg"], J[side + "_knee"]
            t = np.clip((hip[1] - P[:, 1]) / max(hip[1] - knee[1], .1), 0, 1.3)
            x = hip[0] + (knee[0] - hip[0]) * np.minimum(t, 1)
            front = np.clip(nz * 1.6, 0, 1)
            z = np.maximum(z, front * np.exp(-((P[:, 0] - x) / .055) ** 2) * np.exp(-((t - .52) / .30) ** 2))
            z = np.maximum(z, front * .9 * np.exp(-((P - knee) ** 2).sum(1) / .0085))
            if cloth["kind"] == "denim":  # fine pale lines that fan out from the crotch
                w = G.n(1.1, 2, 31, True, (.16, 1.0, .16))
                z = np.maximum(z, 1.5 * np.clip(w - .25, 0, 1) * front * np.exp(-((P - hip - [0, -.05, .06]) ** 2).sum(1) / .012))
        rub += .85 * z
    m = np.clip(rub, 0, 1) * k * (.55 if metal else .85)
    K.bleach(W.col, W.rough, G.out(m), .35 if cloth["kind"] == "denim" else .55)


def _pilling(item, S, W, G, k, style, cloth):
    a, b, i = G.cells(1.25, 41)
    P, N = G.P / 100, G.get(G.L.N)
    where = .35 + .9 * np.clip(-N[:, 1] + .1, 0, 1) + .5 * np.clip(1 - np.abs(np.abs(P[:, 0]) - .17) / .05, 0, 1) + .6 * G.n(.12, 3, 42)
    r = .055 + .085 * ((i * 7.31) % 1)
    on = i < np.clip(where, 0, 1.4) * k * .75
    h = np.where(on, np.sqrt(np.clip(1 - (a / r) ** 2, 0, 1)), 0) * (1 + .35 * G.n(9, 2, 43))
    W.lay(G.out(np.clip(h * 1.6, 0, 1)), (1.16, 1.16, 1.16), rough=.96, tint=True, opacity=.8, height=G.out(h * .0008))


def _sites(item, G, n, key, zones):
    """n face centres on the garment, drawn with more luck where zones(P, N) is high. Returns (P, N, uv metres, panel)."""
    from .. import geom
    from .paint import shifts

    P, N = item.V[item.F].mean(1).astype(np.float64), geom.vertex_normals(item.V.astype(np.float64), item.F)[item.F].mean(1)
    w = geom.face_areas(item.V, item.F) * np.maximum(zones(P, N), 0)
    if w.sum() <= 0:
        return []
    rng, out = G.rng(key), []
    for _ in range(n):
        f = int(rng.choice(len(w), p=w / w.sum()))
        out.append((P[f], N[f], item.uv[item.uvF[f]].mean(0) * item.metres, int(shifts(item)[0][f]), rng))
        w = w * (1 - np.exp(-((P - P[f]) ** 2).sum(1) / (2 * .09 ** 2)))  # the next one goes somewhere else
        if w.sum() <= 1e-9:
            break
    return out


def _zones(item):
    """Where cloth wears through first: knees, elbows, seat, hems."""
    from .paint import joints

    J = joints(item)
    q = lambda P, c, r: np.exp(-((P - c) ** 2).sum(1) / (2 * r * r))

    def f(P, N):
        z = np.full(len(P), .05)
        for s in ("left", "right"):
            z = z + (1.6 * q(P, J[s + "_knee"], .06) + .5 * q(P, .5 * (J[s + "_knee"] + J[s + "_leg"]), .09)) * (N[:, 2] > .2) + 1.2 * q(P, J[s + "_elbow"], .05) * (N[:, 2] < .3) + .3 * q(P, J[s + "_arm"], .06)
        lo = P[:, 1].min()
        z = z + .35 * np.exp(-((P[:, 1] - lo) / .05) ** 2) * (item.slot not in ("shoes", "socks")) + .2 * (P[:, 1] > 1.0) * (N[:, 2] > .3) * (np.abs(P[:, 0]) < .14)
        if item.slot in ("bottom", "one_piece", "legwear"):  # never between the legs or on the seat
            c = .5 * (J["left_leg"] + J["right_leg"])
            z = z * (np.linalg.norm((P - c) * [.8, 1, .3], axis=1) > .20)
        return z

    return f


def _window(S, uv, half):
    """Pixels around a spot: slices, and metres to the right and up of the spot."""
    x, y = uv[0] / S.texel, (S.item.metres - uv[1]) / S.texel
    r = int(np.ceil(half / S.texel))
    x0, x1, y0, y1 = max(int(x) - r, 0), min(int(x) + r + 1, S.size), max(int(y) - r, 0), min(int(y) + r + 1, S.size)
    a, b = np.meshgrid((np.arange(x0, x1, dtype=np.float32) + .5 - x) * S.texel, -(np.arange(y0, y1, dtype=np.float32) + .5 - y) * S.texel)
    return (slice(y0, y1), slice(x0, x1)), a, b


def _wave(rng, x, sizes):
    """Smooth random line, about -1..1. sizes: wave lengths in metres."""
    o = 0
    for l in sizes:
        o = o + np.sin(x / l * 2 * np.pi + rng.uniform(0, 6.28)) * rng.uniform(.6, 1.2)
    return o / len(sizes)


def _lot(j, k):
    """A random number 0..1 for whole numbers j."""
    x = np.sin(j * 127.1 + k * 311.7) * 43758.5453
    return x - np.floor(x)


def _torn(item, S, W, G, k, style, cloth):
    from .paint import lum

    A = W.holes()
    woven = cloth["kind"] in ("denim", "linen", "cotton", "flannel", "nylon") and cloth["id"] not in ("jersey", "melange", "pique")
    pitch, grow = max(.00055, 1.6 * S.texel), .55 + .75 * k
    leather = cloth["shader"] != "cloth"
    pale = np.array([.70, .68, .62], np.float32)
    for P, N, uv, panel, rng in _sites(item, G, 1 + round(k * 9), 51, _zones(item)):
        big = rng.uniform(.5, 1.0) * grow
        rip = woven and rng.random() < .8 or leather
        knee = item.slot in ("bottom", "one_piece") and N[2] > .2 and .25 < P[1] < .95
        ha, hb = (rng.uniform(.036, .062) * big, rng.uniform(.010, .024) * big) if rip and knee else (rng.uniform(.020, .040) * big, rng.uniform(.005, .014) * big) if rip else (rng.uniform(.006, .017) * big, rng.uniform(.007, .020) * big)
        win, a, b = _window(S, uv, max(ha, hb) * 1.5 + .012)
        ok = S.panel[win] == panel
        t = rng.uniform(-.12, .12)
        a, b = a * np.cos(t) + b * np.sin(t), -a * np.sin(t) + b * np.cos(t)
        shape = np.clip(1 - np.abs(a / ha) ** (1.8 if rip else 2.0), 0, 1) ** (.75 if rip else .5)
        rim_up, rim_lo = hb * shape * (1 + .30 * _wave(rng, a, (.011, .006, .0032))), hb * shape * (1 + .30 * _wave(rng, a, (.013, .0052, .0029)))
        col_j = np.floor(a / pitch)
        if woven:  # broken threads hang into the hole
            rim_up = rim_up - _lot(col_j, 3) ** 3 * min(hb * .9, .006) * (shape > .03)
            rim_lo = rim_lo - _lot(col_j, 7) ** 3 * min(hb * .9, .006) * (shape > .03)
        else:
            rim_up, rim_lo = rim_up + .0004 * np.sin(a / .0011 * 6.28), rim_lo + .0004 * np.sin(a / .0013 * 6.28)
        d = np.minimum(rim_up - b, rim_lo + b)  # metres inside the hole
        open_ = np.clip(d / S.texel + .5, 0, 1) * (np.abs(a) < ha)
        col, slope = W.col[win], W.slope[win]
        worn = np.exp(-np.clip(-d, 0, 1) / .0028) * (np.abs(a) < ha * 1.25) * ok
        near = np.clip(1.2 - np.abs(a) / ha, 0, 1)
        if not leather:
            tone = pale if cloth["kind"] == "denim" else np.minimum(lum(col)[..., None] * .5 + col * .75 + .04, .85)
            f = (.55 * worn * np.minimum(near * 3, 1) * (.6 + .8 * _lot(col_j, 11)))[..., None]
            col += (tone - col) * f
        g = .00075 * np.exp(-((d + .0009) / .0008) ** 2) * ok * np.minimum(near * 3, 1)  # the edge curls up a little
        gx, gy = np.gradient(g.astype(np.float32), S.texel, axis=1), -np.gradient(g.astype(np.float32), S.texel, axis=0)
        slope[..., 0] += np.clip(gx, -1, 1)
        slope[..., 1] += np.clip(gy, -1, 1)
        keep = 1 - open_
        if rip and woven and hb > 3 * pitch:  # cross threads that did not break
            sag = .10 * hb * (1 - (a / ha) ** 2) * _wave(rng, b, (.004, .0021))
            v = (b + sag) / pitch
            j = np.floor(v)
            r = np.abs(v - j - .5) * 2
            there = (_lot(j, 23) < .62) * (np.abs(a) < ha * (.75 + .5 * _lot(j, 29)))
            w = np.clip((.62 - r) * pitch / S.texel + .5, 0, 1) * there * open_
            fr = w > .02
            tint = pale if cloth["kind"] == "denim" else np.minimum(col * 1.25 + .03, .85)
            col[fr] = (np.broadcast_to(tint, col.shape) * (.78 + .22 * np.sin(a / .0011 * 6.28 + j * 2)[..., None] * .5 + .1 * _lot(j, 31)[..., None]))[fr]
            slope[..., 1] = np.where(fr, -(v - j - .5) * 2.2, slope[..., 1])
            slope[..., 0] = np.where(fr, 0, slope[..., 0])
            keep = np.maximum(keep, w)
        A[win] = np.where(ok, np.minimum(A[win], keep), A[win])


def _frayed(item, S, W, G, k, style, cloth):
    A = W.holes()
    e = S.edge if S.size <= 2048 else cv2.resize(G.L.edge, (S.size, S.size), interpolation=cv2.INTER_LINEAR)
    deep = .003 + .010 * k
    reg = (e < deep * 1.6) & S.mask & (S.region == 0)
    i = np.flatnonzero(reg)
    if item.slot in ("bottom", "one_piece"):  # the hems, not the fly or the neck
        from .paint import joints

        i = i[S.body(i, S.low.P)[:, 1] < joints(item)["left_leg"][1] - (.10 if item.slot == "bottom" else 0)]
    if not len(i):
        return
    gx, gy = np.abs(cv2.Sobel(e, cv2.CV_32F, 1, 0, ksize=5)).ravel()[i], np.abs(cv2.Sobel(e, cv2.CV_32F, 0, 1, ksize=5)).ravel()[i]
    y, x = np.divmod(i, S.size)
    along = np.where(gy > gx, x, y) * S.texel
    d = e.ravel()[i]
    pitch = max(.0006, 1.7 * S.texel)
    v = along / pitch
    j = np.floor(v)
    body = deep * (.55 + .30 * _lot(np.floor(along / .006), 5) + .15 * _lot(np.floor(along / .0021), 9))
    ln = _lot(j, 13) ** .8 * deep * .95
    r = np.abs(v - j - .5) * 2
    thread = np.clip((.66 - r) * pitch / S.texel + .5, 0, 1) * np.clip((d - (body - ln)) / S.texel + .5, 0, 1) * (_lot(j, 17) < .8)
    solid = np.clip((d - body) / S.texel + .5, 0, 1)
    a = A.ravel()
    a[i] = np.minimum(a[i], np.maximum(solid, thread))
    c = W.col.reshape(-1, 3)
    worn = np.exp(-np.clip(d - body, 0, 1) / .0025) * .55
    tone = np.array([.66, .64, .58], np.float32) if cloth["kind"] == "denim" else np.minimum(c[i] * 1.18 + .02, .85)
    c[i] += (tone - c[i]) * (worn * (.6 + .5 * _lot(j, 19)))[:, None]
    s = W.slope.reshape(-1, 2)
    t = (solid < .5) & (thread > .1)
    s[i[t]] = 0


def _patches(item, S, W, G, k, style, cloth):
    from . import prints

    z = _zones(item)
    prints.patches(item, S, W, [(uv, panel, rng) for P, N, uv, panel, rng in _sites(item, G, 1 + round(k * 6), 61, lambda P, N: z(P, N) * (N[:, 1] < .8))], cloth)


# ---------------------------------------------------------------- dirt
def _stains(item, S, W, G, k, style, cloth):
    rng, P = G.rng(71), G.P
    lo, hi = P.min(0), P.max(0)
    chosen = style.get("stain_color")
    kinds = [((.62, .47, .30), .75, .72), ((.52, .50, .46), .8, .45), ((.70, .60, .36), .6, .8), ((.45, .32, .22), .7, .7)]
    warp, warp2, drops = G.n(.35, 4, 72), G.n(1.6, 3, 73), G.cells(.9, 74)
    a, ring = np.zeros(len(P), np.float32), np.zeros(len(P), np.float32)
    few = P[::23]
    for q in range(2 + round(k * 12)):
        c = np.array([rng.uniform(lo[0], hi[0]) * .8, rng.uniform(lo[1], hi[1]), rng.uniform(0, hi[2]) if rng.random() < .75 else rng.uniform(lo[2], 0)])
        near = few[((few - c) ** 2).sum(1).argmin()]
        r = rng.uniform(1.0, 3.4) * (.7 + .6 * k)
        i = np.flatnonzero((np.abs(P[:, 1] - near[1]) < 4.5 * r + 1) & (np.abs(P[:, 0] - near[0]) < 3.6 * r + 1) & (np.abs(P[:, 2] - near[2]) < 3.6 * r + 1))
        d = np.sqrt((((P[i] - near) * [1, .8, 1]) ** 2).sum(1)) + warp[i] * r * .55 + warp2[i] * .35
        m = smooth((r - d) / .5 + .5) * rng.uniform(.6, 1)
        ring[i] = np.maximum(ring[i], np.exp(-((r - d - .12) / .16) ** 2) * m)
        spray = (drops[2][i] < .30) * np.clip((.05 + .12 * drops[2][i] / .3 - drops[0][i]) * 14, 0, 1) * np.exp(-np.clip(d - r, 0, 99) / (1.4 * r))
        a[i] = np.maximum(a[i], np.maximum(m, spray * .9))
    if chosen:
        from .paint import _hex

        W.lay(G.out(a), _hex(chosen), rough=.5, opacity=.95, hard=4, hide=.75, height=G.out(smooth(a * 3 - 1) * .00012))
    else:
        c, o, r = kinds[int(rng.integers(len(kinds)))]
        W.lay(G.out(np.clip(a * .85 + ring * .6, 0, 1.2)), c, rough=r, tint=True, opacity=min(o + .1, 1))


def _dirt(item, S, W, G, k, style, cloth):
    L, y = G.L, G.P[:, 1] / 100
    low = np.clip(1 - y / .55, 0, 1) * .6
    grime = .35 * np.exp(-G.get(L.edge) / .012) + .22 * np.exp(-G.get(L.seam) / .003) + .30 * np.clip(-G.get(L.convex), 0, 1) + .35 * G.get(L.strain)
    n = G.n(.5, 3, 13)
    d = np.clip((G.n(.12, 5, 11) + .45 * G.n(.9, 4, 12) + low + grime - .78 + k * 1.15) * 1.6, 0, 1) * min(1, k * 1.4)
    W.lay(G.out(d * .8), (.115, .080, .052), rough=.92, hide=.35, var=G.out(.75 + .5 * np.clip(n + .5, 0, 1)))


def _mud(item, S, W, G, k, style, cloth):
    y = G.P[:, 1] / 100
    n, f = G.n(.09, 4, 81), G.n(1.2, 4, 82)
    h = .05 + .75 * k
    body = smooth((h - y) / .22 + .5 + .9 * n + .30 * f)
    a, b, i = G.cells(.55, 83)
    a2, _, i2 = G.cells(1.7, 84)
    up = np.exp(-np.clip(y - h * .8, 0, 9) / (.10 + .28 * k))
    r = .10 + .42 * i ** 2
    drop = np.where(((i * 13.7) % 1) < up * (.35 + .5 * k), np.clip((r + .06 * f - a) * 9, 0, 1), 0)
    small = np.where(((i2 * 17.3) % 1) < up * (.30 + .5 * k), np.clip((.12 + .22 * i2 ** 2 - a2) * 9, 0, 1), 0)
    m = np.maximum(body, np.maximum(drop, small))
    hgt = np.maximum(body * (.0006 + .0007 * np.clip(f + .5, 0, 1.4)), np.maximum(drop * .0009, small * .0005)) * (1 + .3 * G.n(4.5, 2, 85))
    wet = smooth(.5 + 1.6 * G.n(.16, 3, 86) + (h - y) * 1.2 - .4)
    W.lay(G.out(m), (.165, .112, .070), rough=.86, opacity=.97, hard=2.2, hide=1, height=G.out(hgt), var=G.out((.85 + .45 * f) * (1.15 - .5 * wet)))
    W.lay(G.out(m * wet), (1, 1, 1), rough=.34, tint=True, opacity=.8)


def _dust(item, S, W, G, k, style, cloth):
    L = G.L
    up = np.clip(G.get(L.N)[:, 1] + .35, 0, 1.2)
    n, f = G.n(.14, 4, 91), G.n(3.5, 3, 92)
    m = np.clip((.55 * up + .5 * n + .28 * f + .25 * np.clip(-G.get(L.convex), 0, 1) + .25 * np.exp(-G.get(L.seam) / .003) + .30 * np.clip(1 - G.P[:, 1] / 70, 0, 1) - .75 + k * 1.15) * 1.1, 0, 1)
    W.lay(G.out(m), (.47, .385, .29), rough=.96, opacity=.80 * min(1, .35 + k), hide=.40, var=G.out(.95 + .22 * f))


def _blood(item, S, W, G, k, style, cloth):
    rng, P = G.rng(101), G.P
    N = G.get(G.L.N)
    wound = np.array([rng.uniform(-10, 10), rng.uniform(112, 138), 12.0])  # on the front of the body, the same for every garment
    d0 = np.sqrt((((P - wound) * [1, .85, .6]) ** 2).sum(1))
    warp, fine = G.n(.22, 4, 102), G.n(1.8, 3, 103)
    r = 1.5 + 8.5 * k
    core = smooth((r - d0 - 3.2 * warp * (r / 6) - .5 * fine) / .6 + .5)
    run = G.n(.55, 2, 104, False, (1.0, .045, 1.0))  # runs down
    below = np.clip(wound[1] - P[:, 1], 0, 99)
    drip = smooth((run - .28) * 9) * np.exp(-below / (3 + 22 * k)) * (below > 0) * np.exp(-((P[:, 0] - wound[0]) / (r * .8)) ** 2) * (P[:, 2] > 0)
    a, _, i = G.cells(1.1, 105)
    a2, _, i2 = G.cells(2.6, 106)
    near = np.exp(-d0 / (9 + 26 * k)) * (.35 + .65 * (N[:, 2] > -.2))
    drops = np.maximum(np.where(((i * 19.1) % 1) < near * (.35 + .6 * k), np.clip((.08 + .28 * i ** 2 - a) * 12, 0, 1), 0), np.where(((i2 * 23.9) % 1) < near * (.35 + .6 * k), np.clip((.10 + .2 * i2 ** 2 - a2) * 10, 0, 1), 0))
    m = np.maximum(np.maximum(core, drip), drops)
    rim = np.exp(-((r - d0 - 3.2 * warp * (r / 6)) / .5) ** 2) * core
    W.lay(G.out(m), (.105, .0075, .0060), rough=.46, opacity=.93, hard=1.8, hide=.35, var=G.out(1.12 - .45 * rim + .25 * fine - .25 * core * np.clip(warp + .3, 0, 1)))


def _burnt(item, S, W, G, k, style, cloth):
    L = G.L
    n, f = G.n(.085, 5, 111), G.n(1.5, 3, 112)
    b = n * 1.05 + .16 * f + .55 * np.exp(-G.get(L.edge) / .035) + .10 * G.n(.35, 2, 113) - .95 + 1.05 * k
    scorch, char = smooth(b / .55 + .55), smooth(b / .20)
    W.lay(G.out(scorch), (.42, .25, .13), rough=.9, tint=True, opacity=.85)
    W.lay(G.out(char), (.013, .011, .010), rough=.94, opacity=.97, hide=.35, var=G.out(1 + 1.5 * np.clip(f, 0, 1)))
    ash = smooth((G.n(2.4, 3, 114) - .45) * 5) * smooth(b / .15 - .6)
    W.lay(G.out(ash), (.30, .29, .28), rough=1.0, opacity=.7, hide=.5)
    if k > .25 and cloth["shader"] != "metal" and item.moves == "cloth":
        A = W.holes()
        h = cv2.resize(G.out(b), (S.size, S.size), interpolation=cv2.INTER_LINEAR) if G.q != S.size else G.out(b)
        np.minimum(A, np.clip((.40 - h) * 14 + .5, 0, 1), out=A)


def _wet(item, S, W, G, k, style, cloth):
    if cloth.get("beads"):  # water stands on it in drops
        cover = np.clip(.25 + .6 * k + .5 * G.n(.12, 3, 121), 0, 1)
        m = h = 0
        for freq, key, share, hgt in ((1.6, 122, .75, .0011), (3.4, 123, .7, .0006), (7.0, 124, .6, .00028)):
            a, _, i = G.cells(freq, key)
            r = .16 + .26 * i
            q = np.clip(1 - (a / r) ** 2, 0, 1) * (((i * 29.3) % 1) < cover * share)
            m, h = np.maximum(m, np.minimum(q * 6, 1)), np.maximum(h, np.sqrt(q) * hgt * r / .3)
        W.lay(G.out(m), (.86, .86, .86), rough=.04, tint=True, opacity=1, height=G.out(h))
        return
    w = np.clip((G.n(.09, 4, 21) + .1 + (k - .5) * 2.4) * 2.2, 0, 1)
    W.lay(G.out(w), (.44, .44, .46), rough=.36, tint=True, opacity=1)
    if k > .5:
        np.maximum(W.cover, cv2.resize(G.out(w * .35 * (k * 2 - 1)), (S.size, S.size)), out=W.cover)


def _snow(item, S, W, G, k, style, cloth):
    L = G.L
    ny = G.get(L.N)[:, 1]
    n, f = G.n(.16, 4, 131), G.n(1.6, 4, 132)
    b = ny * 1.25 + .75 * n + .28 * f - 1.05 + 1.0 * k + .15 * np.clip(-G.get(L.convex), 0, 1)
    m = smooth(b / .16)
    a, _, i = G.cells(1.9, 133)
    flakes = np.where(((i * 31.7) % 1) < .55 * k * np.clip(.65 + ny, .15, 1), np.clip((.10 + .16 * i - a + .05 * f) * 12, 0, 1), 0)
    h = m * (.0016 + .0030 * np.clip(b, 0, 1)) * (1 + .20 * f + .08 * G.n(7, 2, 134)) + flakes * .0007 * (1 - m)
    W.lay(G.out(np.maximum(m, flakes)), (.84, .875, .92), rough=.62, opacity=.98, hard=1.6, hide=1, height=G.out(h), var=G.out(1 + .05 * f))
