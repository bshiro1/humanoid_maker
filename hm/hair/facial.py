"""Eyebrows, eyelashes, beard, peach fuzz and body hair as strands."""
from __future__ import annotations

import functools

import numpy as np
from scipy.spatial import cKDTree

from .. import geom, model
from ..scene import Material, Strands
from . import build as BL
from . import color as C
from . import engine as E
from . import facekernels as FK
from . import facial_styles as FS
from . import field as FD
from . import kernels as K
from . import options as O
from . import space as S

sstep, nrm = S.sstep, S.nrm


class Skin:
    """The exact skin of the face as tier 1 renders it (one subdivision), for hair that is only millimetres long."""

    def __init__(self, V, level=1):
        b = model.base()
        L = b.level(level)
        X = np.asarray(V, np.float64) if L["S"] is None else L["S"] @ np.asarray(V, np.float64)
        F = L["faces"][np.isin(L["part"], [b.part_names.index("head"), b.part_names.index("mouth")])]
        ids = np.unique(F)
        m = np.full(len(X), -1, np.int64)
        m[ids] = np.arange(len(ids))
        self.V, self.F = X[ids], m[F]
        self.surf = geom.Surface(self.V, self.F)
        self.N = geom.vertex_normals(self.V, self.F)

    def closest(self, P):
        tri, bary, _, q = self.surf.closest(P)
        n = nrm(np.einsum("nk,nkd->nd", bary, self.N[self.surf.T[tri]]))
        return q, n, np.einsum("nd,nd->n", np.asarray(P) - q, n)


def skin(ch, level=1):
    return BL.keep(f"skin{level}" + BL.shape_key(ch), lambda: Skin(ch.shape.V, level))


def place(ch, h):
    """Template points (head cm) -> base triangle, bary, exact position and normal on this character."""
    tri, bary, _ = S.on_template(h)
    p = np.einsum("nk,nkd->nd", bary, ch.shape.V[tri].astype(np.float64))
    q, n, _ = skin(ch).closest(p)
    return tri, bary, q, n


def lay(ch, P, clear, first=1):
    """Lift points that dip into the skin."""
    N, M = P.shape[:2]
    X = P[:, first:].reshape(-1, 3).astype(np.float64)
    _, n, d = skin(ch).closest(X)
    c = np.broadcast_to(clear, (N, M))[:, first:].reshape(-1)
    k = np.maximum(c - d, 0) * (d > -.004)
    P[:, first:] = (X + n * k[:, None]).reshape(N, M - first, 3)
    return P


def sweep(p, n, t, up, ang0, ang1, el0, el1, L, M, bow=.7):
    """Short curved hairs. The heading turns from ang0 to ang1 in the skin plane (from t toward up), the lift goes from el0 to el1."""
    s = np.linspace(0, 1, M)[None]
    a = ang0[:, None] + (ang1 - ang0)[:, None] * s
    e = el1[:, None] + (el0 - el1)[:, None] * np.exp(-s / .28)
    d = np.cos(e)[..., None] * (np.cos(a)[..., None] * t[:, None] + np.sin(a)[..., None] * up[:, None]) + np.sin(e)[..., None] * n[:, None]
    d = .5 * (d[:, 1:] + d[:, :-1])
    P = np.concatenate([np.zeros((len(p), 1, 3)), np.cumsum(d, 1)], 1) * (L / (M - 1))[:, None, None]
    return (p[:, None] + P).astype(np.float32)


def taper(d_um, M, start=.35, tip=.12):
    t = np.linspace(0, 1, M)[None]
    return (d_um[:, None] * .5e-6 * (1 - (1 - tip) * sstep(0, 1, (t - start) / (1 - start)))).astype(np.float32)


def even(n, rng, jitter=.6):
    """n fairly even points in the unit square."""
    i = np.arange(n) + .5
    q = np.stack([i / n, (i * .6180339887) % 1], 1)
    q = np.stack([(q[:, 0] + rng.normal(0, jitter / np.sqrt(max(n, 1)) * .5, n)) % 1, (q[:, 1] + rng.normal(0, jitter / np.sqrt(max(n, 1)), n)) % 1], 1)
    return q


# ---------------------------------------------------------------- eyebrows
BROW = np.array([(.92, 11.50), (1.43, 11.75), (2.24, 12.02), (3.20, 12.18), (4.16, 12.06), (4.98, 11.70), (5.62, 11.20)])  # the tail ends level with the inner end, on the line from the nose wing past the corner of the eye


def brow_params(ch):
    """Style row with the sliders worked in."""
    b = dict(FS.BROWS[O.brow_id(ch)])
    v = ch.group("brows")
    b["w"] = tuple(np.array(b["w"]) * 1.65 ** v["thickness"])
    b["n"] = int(b["n"] * 1.9 ** v["density"] * 1.35 ** v["thickness"] * (1 - .30 * np.clip((ch.age - 55) / 35, 0, 1)))
    b["arch"] += 2.8 * v["arch"]
    b["lift"] = b.get("lift", 0) + 3.0 * v["height"]
    b["tilt"] = 9.0 * v["angle"]
    b["inner"] = b["inner"] + 3.6 * v["gap"]
    b["out"] = b["out"] + 6.0 * v["length"]
    b["hair"] = tuple(np.array(b["hair"]) * 1.6 ** v["hair_length"] * (1 + .25 * np.clip((ch.age - 50) / 35, 0, 1) * (ch.sex > .5)))
    b["comb"] = max(b["comb"] * (.35 if ch["brows.style"] == "auto" else 1), v["brushed"])  # nobody is born with brows glued upright: only who asks for them gets a brush
    b["mess"] = max(b["mess"] * 3.0 ** v["messiness"], 0) + .10 * np.clip((ch.age - 50) / 35, 0, 1)
    b["slits"] = int(v["slits"]) or int(b["slit"])
    b["slit_side"] = v["slit_side"]
    b["asym"] = v["asymmetry"]
    if ch.sex > .5:
        b["w"] = tuple(np.array(b["w"]) * (1 + .09 * (ch.sex - .5) * 2))
        b["n"] = int(b["n"] * (1 + .06 * (ch.sex - .5) * 2))
        b["mess"] += .06 * (ch.sex - .5) * 2
    elif ch["brows.style"] == "auto":  # women's brows are narrower, more arched and stand higher over the rim of the eye socket
        k = (.5 - ch.sex) * 2
        b["w"] = tuple(np.array(b["w"]) * (1 - .31 * k))  # thinner still looks plucked in film quality
        b["n"], b["um"] = int(b["n"] * (1 - .20 * k)), b["um"] * (1 - .08 * k)
        b["arch"] += 1.0 * k
        b["lift"] += 1.5 * k
    return b


@functools.lru_cache(maxsize=1)
def _brow_curve():
    from scipy.interpolate import CubicSpline

    return CubicSpline(np.linspace(0, 1, len(BROW)), BROW)  # joined by straight pieces the points gave high brows a corner


def brow_line(b, t, side, rng_shift=(0, 0)):
    """Centre of the brow on the template (head cm) at t = 0 inner .. 1 tail; t < 0 goes toward the nose."""
    x, y = np.moveaxis(_brow_curve()(np.clip(t, 0, 1)), -1, 0)
    x = x + np.minimum(t, 0) * 3.2 + b["inner"] * .1 * np.clip(1 - t, 0, 1.2) ** 1.5 + b["out"] * .1 * np.clip(t, 0, 1) ** 2
    y = y + b["arch"] * .1 * np.exp(-((t - .62) / .26) ** 2) + b["tail"] * .1 * np.clip(t, 0, 1) ** 3 + b["lift"] * .1 + np.tan(np.radians(b["tilt"])) * (x - 2.6) + rng_shift[1]
    x = x + rng_shift[0]
    z = 14.5 - .055 * x ** 2
    return np.stack([x * side, y, z], -1)


def brows(ch):
    """List of strand groups (one Strands-ready dict) for both brows, or None."""
    b = brow_params(ch)
    if b["n"] <= 0:
        return None
    old = float(np.clip((ch.age - 50) / 35, 0, 1))
    out = []
    F = BL.body(ch)
    for side in (1, -1):
        rng = ch.rng("brow", side)
        g2 = ch.rng("brow", "shape", side)
        sh = g2.normal(size=2) * [.05, .07] * b["asym"] / .3
        wild = float(np.clip(b["mess"] / .16, .25, 2.2))  # 1 = left alone, .4 = plucked
        n = int(1.28 * b["n"])
        nf, ns = int(n * .34), int(n * .085 * wild)  # fine short hairs that blur the outline; single ones outside of it
        q = even(n + nf + ns, rng)
        kind = np.zeros(n + nf + ns, int)
        kind[rng.permutation(len(kind))[: nf + ns]] = np.r_[np.ones(nf, int), np.full(ns, 2)]
        fine = kind > 0
        wk = np.array(b["w"]) * .1
        ts = np.linspace(-.07, 1.03, 240)
        ws = np.interp(ts, [0, .15, .5, .75, 1], wk) * (.30 + .70 * sstep(-.08, .07, ts)) * (1 - .5 * sstep(.97, 1.03, ts))
        cw = np.cumsum(ws) / ws.sum()
        t = np.interp(q[:, 0], cw, ts)
        w = np.interp(t, ts, ws)
        v = (q[:, 1] - .5) * np.where(fine, 1.30, 1.0)
        far = kind == 2
        v = np.where(far, np.sign(q[:, 1] - .42) * (.55 + .75 * rng.random(len(t)) ** 1.6), v)
        # the front begins with single hairs and closes over the first centimetre, at another place in every row
        start = .035 * S.vnoise(np.c_[v * 4, np.full(len(t), side * 7.0), np.zeros(len(t))], 1, 9) + .05 * np.abs(v + .12)
        dens = .10 + .90 * sstep(-.05, .20, t - start) ** .85
        dens *= 1 - (.28 + .30 * old) * sstep(.55, 1.0, t)
        gaps = S.vnoise(np.c_[t * 11, v * 2.2, np.full(len(t), side * 2.0)], 1, 15)  # brows are never evenly dense
        dens *= 1 - (.16 + .22 * b["soft"] + .20 * old) * np.clip(.5 + gaps, 0, 1)
        keep = rng.random(len(t)) > (.12 + .8 * b["soft"]) * sstep(.28, .5, np.abs(v)) * ~fine
        keep &= rng.random(len(t)) < dens
        if b["slits"] and (b["slit_side"] in ("both", {1: "left", -1: "right"}[side])):
            for j in range(b["slits"]):
                keep &= np.abs(t + .055 * v - (.70 - .10 * j)) > .017
        t, v, w, fine, far = t[keep], v[keep], w[keep], fine[keep], far[keep]
        if b["join"] and side == 1:  # hair between the brows
            m = int(150 * b["join"])
            t = np.r_[t, -rng.random(m) * .55]
            v = np.r_[v, rng.random(m) - .5]
            w = np.r_[w, np.full(m, wk[0] * .95)]
            fine = np.r_[fine, rng.random(m) < .4]
            far = np.r_[far, np.zeros(m, bool)]
        k_ = float(ch["scar.brow"])
        if k_ > 0 and side == (-1 if ch["scars.side"] == "right" else 1):  # no hair grows on a scar: what one sees of it is the gap (the line is that of skin/marks.py)
            tri, bary = place(ch, brow_line(b, t, side, sh) + np.stack([np.zeros(len(t)), v * w, np.zeros(len(t))], 1))[:2]
            X_ = np.einsum("nk,nkd->nd", bary, model.base().V[tri])[:, :2] * [1000 * side, 1000]
            line = np.interp(np.linspace(0, 3, 40)[:, None] + [[0, 10]], np.r_[0, 1, 2, 3, 10, 11, 12, 13], [37, 39.5, 41, 41.5, 1634, 1626, 1617, 1611])
            ok = np.sqrt(((X_[:, None] - line[None]) ** 2).sum(-1)).min(1) > .9 + .9 * k_
            t, v, w, fine, far = t[ok], v[ok], w[ok], fine[ok], far[ok]
        N = len(t)
        c = brow_line(b, t, side, sh)
        d = brow_line(b, t + .02, side, sh) - brow_line(b, t - .02, side, sh)
        d = nrm(d * [1, 1, 0])
        up2 = np.stack([-d[:, 1] * side, d[:, 0] * side, np.zeros(N)], 1)  # across the brow, toward the forehead
        wig = .06 * S.vnoise(np.c_[t * 6, np.full(N, side * 3.0), np.zeros(N)], 1, 3)
        h = c + up2 * (v * w + wig)[:, None]
        tri, bary, p, nn = place(ch, h)
        T = d @ np.linalg.inv(F.A[:, :3]).T
        T = nrm(T - (T * nn).sum(1, keepdims=True) * nn)
        U = np.cross(nn, T) * side
        r = rng.random((N, 7))
        # heading: upright at the nose, then the lower hairs sweep up and out, the upper ones down and out, and they meet above the middle
        ks, at = float(np.clip(1 - ch.sex, 0, 1)), [-.6, 0, .10, .22, .40, .65, 1]  # those of women lie down sooner: upright to the middle they were a brush
        lo = np.interp(t, at, np.array([92, 88, 74, 57, 42, 24, 8]) * (1 - ks) + np.array([90, 80, 60, 42, 30, 18, 7]) * ks)
        hi = np.interp(t, at, np.array([92, 84, 58, 28, 2, -15, -14]) * (1 - ks) + np.array([88, 72, 44, 18, -3, -16, -14]) * ks)
        a = lo + (hi - lo) * sstep(-.45, .40, v)
        tuft = S.vnoise(np.c_[t * 14, v * 2.6, np.full(N, side)], 1, 5) + .6 * S.vnoise(np.c_[t * 34, v * 5, np.full(N, side)], 1, 6)
        a = a + (74 - 26 * np.clip(t, 0, 1) - a) * b["comb"] * (1 - .55 * old) + rng.normal(0, 30 * b["mess"] + 4, N) + (5 + 18 * b["mess"]) * tuft + np.where(far, rng.normal(0, 22, N), 0)
        turn = -np.interp(t, [0, .3, 1], [24, 20, 9]) * (1 - .55 * b["comb"]) * (.2 + 1.5 * r[:, 0]) * np.where(v > .1, .45, 1) + rng.normal(0, 5 + 22 * b["mess"], N)
        L = np.interp(t, [-.5, 0, .12, .5, 1], [b["hair"][0] * .75, b["hair"][0] * .72, b["hair"][0], b["hair"][1], b["hair"][2]]) * .001
        big = np.exp(.20 * rng.normal(size=N)).clip(.55, 1.5)
        L = L * big * (.80 + .22 * r[:, 1]) * np.interp(v, [-.5, -.1, .3, .6], [1.05, 1.05, .82, .62]) * np.where(far, .42, np.where(fine, .55, 1)) * np.where(r[:, 6] < .09, .55, 1)
        wiry = (rng.random(N) < .055 * old * (.35 + .65 * (ch.sex > .5)) * (.6 + wild)) & ~fine
        L = np.where(wiry, L * (1.35 + .45 * r[:, 0]), L)
        el0 = np.radians(np.where(fine, 20, 27) + 10 * rng.normal(size=N) + 14 * b["mess"] + 16 * wiry)
        el1 = np.radians(2 + 7 * r[:, 2] + 12 * b["mess"] * r[:, 3] + 14 * wiry * r[:, 2])
        M = 12
        turn = turn + wiry * rng.normal(0, 38, N)
        P = sweep(p - nn * .0003, nn, T, U, np.radians(a), np.radians(a + turn), el0.clip(.1, 1.3), el1, L, M)
        P = lay(ch, P, (.00006 + .00060 * r[:, 4] ** 1.5)[:, None] * np.linspace(0, 1, M)[None] ** .5)
        # a few neighbours lean on each other
        m = max(int(N / 3.8), 3)
        cc = rng.choice(N, m, replace=False)
        g = cKDTree(h[cc]).query(h)[1]
        ds = L / (M - 1)
        k = np.where(np.linalg.norm(h - h[cc][g], axis=1) < .16, .36 * r[:, 5] ** 1.5, 0) * ~(wiry | far)
        k[cc] = 0
        K.clump(P, ds, g, P[cc].copy(), ds[cc], k, 1.1, 0.0, L, np.full(N, .22), 0)
        um = b["um"] * np.exp(.17 * rng.normal(size=N)).clip(.6, 1.5) * big ** .5 * np.where(far, .40, np.where(fine, .50, 1)) * np.interp(t, [-.05, .02, .16, .7, 1], [.52, .66, 1, 1, .62]) * (1 + .25 * ch["hair.thickness"]) * (1 + .18 * wiry)
        out.append(dict(P=P, R=taper(um, M, .60, .15), tri=tri, bary=bary, h=h, L=L, side=np.full(N, side)))
    return _join(out)


def _join(parts):
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


# ---------------------------------------------------------------- eyelashes
@functools.lru_cache(maxsize=1)
def _rim_binding():
    out = {}
    for k, tab in FD.rims().items():
        tri, bary, _ = S.on_template(tab.reshape(-1, 3))
        out[k] = (tri, bary, tab.shape[:2])
    return out


def rim(ch, lid, side):
    """Eyelid rim of this character: (64, 8, 3) from the inner to the outer corner, rows from the eyeball outward."""
    tri, bary, sh = _rim_binding()[f"{lid}_{side}"]
    return np.einsum("nk,nkd->nd", bary, ch.shape.V[tri].astype(np.float64)).reshape(*sh, 3)


def _bilinear(tab, t, r):
    x, y = np.clip(t, 0, 1) * (tab.shape[0] - 1), np.clip(r, 0, tab.shape[1] - 1.001)
    i, j = np.minimum(x.astype(int), tab.shape[0] - 2), y.astype(int)
    f, g = (x - i)[:, None], (y - j)[:, None]
    return (tab[i, j] * (1 - f) + tab[i + 1, j] * f) * (1 - g) + (tab[i, j + 1] * (1 - f) + tab[i + 1, j + 1] * f) * g


def mascara(ch):
    """How much of it is on the lashes: their own control, or the make-up."""
    from ..skin.makeup import chosen

    return max(float(ch["lashes.mascara"]), float(chosen(ch).get("mascara") or 0))


def lash_params(ch):
    l = dict(FS.LASHES[O.lash_id(ch)])
    v = ch.group("lashes")
    m = mascara(ch)
    k = 1.5 ** v["length"]
    old = np.clip((ch.age - 50) / 40, 0, 1)
    l["up"] *= k * (1 - .15 * old) * (.93 + .13 * m)
    l["low"] *= k * 1.35 ** v["lower"]
    l["n_up"] = int(1.10 * l["n_up"] * 1.6 ** v["density"] * (1 - .25 * old) * (1 + .20 * m))  # mascara makes the fine lashes visible too
    l["n_low"] = int(l["n_low"] * 1.6 ** v["density"] * max(1 + v["lower"], 0) ** .8 * (1 - .25 * old))
    l["curl"] = l["curl"] + 42 * v["curl"]
    l["um"] *= 1.10 * (1 + .35 * v["thickness"]) * (1 + .70 * m)  # judged in macro pictures: thinner ones vanish from an arm's length on and the eye loses its edge
    l["group"] = max(l["group"] * 1.7 ** v["clumping"] * (1 + .35 * m), 1)
    l["stick"] = float(np.clip(l["stick"] + .35 * v["clumping"] + .22 * m, 0, .98))
    l["fan"] *= 1 + .7 * v["fan"]
    l["mascara"] = m
    return l


def _lash_curves(p, fwd, lat, a0, a1, bend, fan, L, M=16):
    """Curves of lashes: elevation runs from a0 to a1 (degrees over the horizon), fan turns them to the side."""
    s = np.linspace(0, 1, M)[None]
    el = np.radians(a0[:, None] + (a1 - a0)[:, None] * s ** bend[:, None])
    be = np.radians(fan)[:, None] * (.50 + .50 * s)
    d = np.cos(el)[..., None] * (np.cos(be)[..., None] * fwd[:, None] + np.sin(be)[..., None] * (lat * [1, .25, 1])[:, None]) + np.sin(el)[..., None] * np.array([0, 1.0, 0])
    d = nrm(.5 * (d[:, 1:] + d[:, :-1]))
    return np.concatenate([np.zeros((len(p), 1, 3)), np.cumsum(d, 1)], 1) * (L / (M - 1))[:, None, None] + p[:, None]


def lashes(ch):
    l = lash_params(ch)
    parts = []
    sk = skin(ch)
    for side, sg in (("l", 1.0), ("r", -1.0)):
        eye, _ = ch.shape.eye[side]
        for lid in ("upper", "lower"):
            n = l["n_up"] if lid == "upper" else l["n_low"]
            if n < 3:
                continue
            up = lid == "upper"
            rng = ch.rng("lash", side, lid)
            tab = rim(ch, lid, side)
            t = (np.arange(n) + .5 + rng.normal(0, .60, n)) / n
            t = np.sort(np.clip(t, .004, .996)) * (.945 if up else .90) + (.035 if up else .075)
            row = rng.choice([0, 1, 2], n, p=[.42, .36, .22])
            rho = (2.22 + .36 * row if up else 1.75 + .34 * row) + rng.normal(0, .10, n)
            p0 = _bilinear(tab, t, rho)
            ahead = _bilinear(tab, np.minimum(t + .02, 1), rho) - _bilinear(tab, np.maximum(t - .02, 0), rho)
            lat = nrm(ahead)  # along the lid toward the outer corner
            q, nn, _ = sk.closest(p0)
            rad = p0 - eye
            fwd = nrm(np.stack([rad[:, 0] * .55, np.zeros(n), np.maximum(rad[:, 2], .004)], 1))  # straight out of the lid, level
            fwd = nrm(fwd - lat * (fwd * lat).sum(1, keepdims=True) * .35)
            r = rng.random((n, 6))
            along = np.interp(t, [0, .25, .55, .8, 1], l["along"])
            L = (l["up"] if up else l["low"]) * .001 * along * (.74 + .32 * r[:, 0] ** .7)
            L = np.where(r[:, 1] < .10, L * (.45 + .25 * r[:, 5]), L)  # new lashes
            # neighbours stand together in groups of uneven size, some stand alone
            gsz = l["group"]
            m = max(int(n / gsz), 2)
            centre = np.sort((np.arange(m) + .5 + rng.normal(0, .36, m)) / m * (t[-1] - t[0]) + t[0])
            g = np.abs(t[:, None] - centre[None]).argmin(1)
            gd = rng.normal(size=(m, 4))
            if l["spikes"] and up:
                sp = np.linspace(.08, .97, l["spikes"]) + rng.normal(0, .012, l["spikes"])
                d = np.abs(t[:, None] - sp[None]).min(1) * l["spikes"]
                L = L * (.72 + .50 * np.exp(-(d / .22) ** 2))
            ms = l["mess"] / .12
            L = L * (1 + .05 * ms * gd[g, 3])
            fan = np.interp(t, [0, .2, .5, .8, 1], [-28, -11, 4, 26, 44] if up else [-24, -12, 3, 24, 40]) * l["fan"] + (5 * gd[g, 0] + rng.normal(0, 5.5, n)) * ms
            fan = np.where(t > .5, fan, fan * (1 if l["fan"] <= 1 else .7))
            if up:
                a0 = -22 + (4 * gd[g, 1] + rng.normal(0, 5, n)) * ms - 5 * (row - 1)
                a1 = l["curl"] * (.88 + .24 * r[:, 2]) + (5 * gd[g, 2] + rng.normal(0, 5, n)) * ms
                bend = .80 + .35 * r[:, 4]
            else:
                a0 = -60 + (4 * gd[g, 1] + rng.normal(0, 6, n)) * ms
                a1 = -34 + .30 * l["curl"] + (5 * gd[g, 2] + rng.normal(0, 7, n)) * ms
                bend = .85 + .3 * r[:, 4]
            root = q - nn * .00025
            if up:  # a heavy lid hangs in front of the lashes: they leave it lower and flatter, as far as needed to stay in the open
                give = np.zeros(n)
                left = np.ones(n, bool)
                for j, (da, ka) in enumerate(((0, 1), (-7, .84), (-15, .68), (-24, .52), (-34, .36), (-46, .2))):
                    i = np.nonzero(left)[0]
                    if not len(i):
                        break
                    P = _lash_curves(root[i], fwd[i], lat[i], a0[i] + da, a1[i] * ka, bend[i], fan[i], L[i], 9)
                    _, _, dd = sk.closest(P[:, 3:].reshape(-1, 3))
                    ok = dd.reshape(len(i), -1).min(1) > .00018
                    give[i] = j
                    left[i[ok]] = False
                from scipy.ndimage import gaussian_filter1d, maximum_filter1d

                give = np.minimum(gaussian_filter1d(maximum_filter1d(give, 7), 3.0), 5)
                a0 = a0 + np.interp(give, range(6), [0, -7, -15, -24, -34, -46])
                a1 = a1 * np.interp(give, range(6), [1, .84, .68, .52, .36, .2])
            M = 16
            P = _lash_curves(root, fwd, lat, a0, a1, bend, fan, L, M).astype(np.float32)
            ds = L / (M - 1)
            lead = np.array([np.nonzero(g == j)[0][np.argmax(L[g == j])] if (g == j).any() else 0 for j in range(m)])
            stick = np.clip(l["stick"] * (1 + .45 * rng.normal(size=m) * (1 - l["stick"])), 0, .97)[g]
            k = stick * (.60 + .40 * r[:, 3])
            k[lead] = 0
            K.clump(P, ds, g, P[lead].copy(), ds[lead], k, 1.15, 0.0, L, np.full(n, .12), 0)
            P = lay(ch, P, .00005, 3)
            um = l["um"] * (1 if up else .74) * np.exp(.13 * rng.normal(size=n)).clip(.65, 1.35) * np.clip(L / (.0085 if up else .0058), .6, 1.1)
            tri, bary, _, _ = _base_closest(ch, q)
            R = taper(um, M, .52, .12)  # thick to the middle: tapered from the root on they were brown threads, not black lashes
            if l["mascara"] > .2:  # little beads of mascara
                R = R * (1 + .32 * l["mascara"] * np.clip(S.vnoise(P.reshape(-1, 3) * 1000, .7, 3).reshape(n, M), 0, 1))
            parts.append(dict(P=P, R=R.astype(np.float32), tri=tri, bary=bary, L=L, t=t, upper=np.full(n, up), left=np.full(n, sg > 0)))
    return _join(parts) if parts else None


def _base_closest(ch, p):
    F = BL.body(ch, far=False)
    tri, bary, d, q = F.surf.closest(p)
    return F.surf.T[tri], bary, q, d


# ---------------------------------------------------------------- beard
JAW_Z, JAW_Y = np.array([4.2, 5.3, 5.7, 6.6, 7.9, 9.5, 11.35, 12.6, 13.6]), np.array([7.0, 6.2, 4.35, 2.84, 1.4, .17, -.44, -.70, -.75])


def lip_top(ax):
    return np.interp(ax, [0, .9, 1.7, 2.5, 3.0], [4.10, 4.16, 3.72, 3.25, 3.1])


def beard_space(pl):
    h = pl.h
    n = .16 * S.vnoise(h, 1.1, 301) + .10 * S.vnoise(h, .35, 302)
    return pl, h, np.abs(h[:, 0]), h[:, 1], h[:, 2], n


@functools.lru_cache(maxsize=1)
def _beard_space():
    return beard_space(FD.pool("beard"))


def beard_regions(cheek=0.0, neck=0.0, narrow=0.0, sp=None):
    """Signed distance in cm (positive inside) of every beard region for each possible root (or any other points)."""
    pl, h, ax, y, z, n = sp or _beard_space()
    yj = np.interp(z, JAW_Z, JAW_Y)
    front = z > 10.9
    alar = 1.75 + (5.45 - y) * .74 - .4 * narrow
    mo = np.minimum.reduce([5.62 - .08 * ax - y, alar - ax, y - 2.95, z - 11.4])
    so = np.minimum.reduce([.95 - ax - .25 * np.maximum(1.8 - y, 0), 2.6 - y, y - .9, z - 12])
    chn = np.minimum.reduce([2.75 - .7 * narrow - ax, 1.75 - y, z - 10.0, y + 1.9])
    co = np.minimum.reduce([ax - 2.15, 3.75 - .5 * narrow - ax, 3.75 - y, y - .2, z - 10.8])
    jaw = np.minimum.reduce([ax - 2.0, y - yj + .55, yj + 1.9 - y, 13.2 - z])
    yc = 3.35 + (12.6 - z) * .80 + 1.3 * cheek - .32 * np.exp(-((z - 9.8) / 1.8) ** 2)  # from the sideburn to the corner of the mouth, hanging a little
    che = np.minimum.reduce([ax - 2.9, y - yj - .4, yc - y + .25 * n])
    bu = np.minimum.reduce([ax - 6.1, y - 6.0, 11.6 - y, z - 4.7, 7.9 + .15 * (y - 7) - z])
    ne = np.minimum.reduce([yj + .55 - y, (y + 3.6 + 1.6 * neck + .10 * ax) * .42, z - 3.6])  # fades over two to three centimetres
    return dict(moustache=mo, soul=so, chin=chn, corner=co, jaw=jaw, cheek=che, burn=bu, neck=ne), n


def _only(name, sd, sp=None):
    """Extra masks for shaped beards: returns the regions changed."""
    pl, h, ax, y, z, n = sp or _beard_space()
    sd = dict(sd)
    yj = np.interp(z, JAW_Z, JAW_Y)
    lt = lip_top(ax)
    if name == "pencil":
        sd["moustache"] = np.minimum(.17 - np.abs(y - lt - .32), 2.75 - ax)
    elif name == "handlebar":
        sd["moustache"] = np.minimum(sd["moustache"], y - lt + .05)
    elif name == "horseshoe":
        sd["corner"] = np.minimum(np.minimum(.62 - np.abs(ax - 2.95 - .04 * (3 - y)), y + .3), 4.0 - y)
    elif name == "fu":
        sd["moustache"] = np.minimum(sd["moustache"], .62 - np.abs(ax - 2.0))
    elif name == "strap":
        w = np.minimum(.42 - np.abs(y - yj - .30), 13.4 - z * 0)
        sd["jaw"], sd["chin"] = np.minimum(w, ax - .0), np.minimum(.45 - np.abs(y - yj - .25), 2.8 - ax)
        sd["burn"] = np.minimum(sd["burn"], .75 - np.abs(z - 6.2 - .1 * (y - 8)))
    elif name == "balbo":
        sd["jaw"] = np.minimum(np.minimum(sd["jaw"], 4.4 - ax), yj + 1.1 - y)
        sd["corner"] = np.minimum(sd["corner"], 1.9 - y)
    elif name == "anchor":
        sd["jaw"] = np.minimum(.32 - np.abs(y - yj - .1), 5.0 - ax)
        sd["chin"] = np.maximum(np.minimum(.40 - np.abs(y - yj - .15), 3.0 - ax), np.minimum(.42 - ax, sd["chin"]))
        sd["moustache"] = np.minimum(.28 - np.abs(y - lt - .42), 2.6 - ax)
    elif name in ("chops", "friendly"):
        sd["jaw"] = np.minimum(sd["jaw"], ax - 3.4)
        sd["cheek"] = np.minimum(sd["cheek"], ax - 3.2)
    return sd


def beard_params(ch):
    bid = O.beard_id(ch)
    b = dict(FS.BEARDS[bid])
    v = ch.group("beard")
    b["any"] = any(b[r] > 0 for r in FS._R)
    if not b["any"]:
        return b
    k = 2.6 ** v["length"] if b["chin"] + b["moustache"] + b["jaw"] > 8 else 2.0 ** v["length"]
    for r in FS._R:
        b[r] = b[r] * k
    b["moustache"] *= 2.0 ** v["moustache"]
    g = ch.rng("beard", "person").normal(size=4).clip(-1.6, 1.6)
    an = ch.ancestry
    young = 1 - .45 * np.clip((24 - ch.age) / 6, 0, 1)
    auto = ch["beard.style"] == "auto"
    b["cover"] = b["cover"] * 1.75 ** v["density"] * (float(an @ [1.12, .60, 1.0, .85]) if auto else .97) * young * (1 + .08 * g[0])
    if auto and b["cover"] < .85:  # a man whose beard grows thinly keeps it short. Long and thin it was a handful of wires
        k = float(np.interp(b["cover"], [.45, .85], [.22, 1]))
        for r in FS._R:
            b[r] = min(b[r], max(b[r] * k, 3.0))
    b["patchy"] = float(np.clip(v["patchiness"] + (.25 * (float(an[1]) + (1 - young)) if auto else 0), 0, 1))
    b["cheek_line"] += v["cheek_line"] + .25 * g[1]
    b["neck_line"] += v["neck_line"] + .15 * g[2]
    b["um"] *= 1 + .32 * v["thickness"]
    b["mess"] = v["messiness"]
    b["volume"] = v["volume"]
    c = b["curl"]
    kink = 1 + 1.6 * float(an[3]) ** 1.5
    b["curl"] = (c[0] * 2.4 ** v["curl"] * (.7 + .3 * kink), c[1] / kink * 1.0 / 1.25 ** v["curl"])
    b["kinky"] = float(np.clip(an[3] ** 1.5 + .8 * max(v["curl"], 0), 0, 1))
    if v["pointed"] > 0:
        b["trim"], b["point"] = "point", v["pointed"]
    grown = bid in ("shadow", "stubble", "heavy_stubble", "patchy", "wizard", "viking", "long")
    b["loose"] = 0.0 if b["only"] or b["sharp"] < .2 else float(np.clip((.80 if grown else .50) + .45 * v["messiness"], 0, 1))
    return b


def beard_length(b, sp=None):
    """(length in metres, density 0..1) for each root of the beard pool."""
    sd, n = beard_regions(b["cheek_line"], b["neck_line"], b["narrow"], sp)
    if b["only"]:
        sd = _only(b["only"], sd, sp)
    sh = b["sharp"]
    num = den = rho = 0
    for r in FS._R:
        if b[r] <= 0:
            continue
        s = sd[r] + n * min(sh * 2, .7)
        w = sstep(-.5 * sh - .02, .5 * sh + .02, s)
        soft = sstep(-.35, .7, sd[r]) + 1e-4
        num, den = num + (w + 1e-3) * soft * b[r], den + (w + 1e-3) * soft
        rho = np.maximum(rho, w)
    L = num / np.maximum(den, 1e-9) * .001
    loose = b.get("loose", 0.0)
    if loose > 0:  # grown, not drawn: thins out over one or two centimetres
        g, fringe = growth({r: sd[r] for r in FS._R if b[r] > 0}, sp or _beard_space(), loose)
        rho = rho * (1 - loose) + g * loose
        L = L * (1 - .74 * loose * (1 - sstep(.0, .95, g))) * (1 - .3 * fringe)  # it runs out in short hairs, not in long single ones
    return L, rho


def growth(sd, sp, loose=1.0):
    """Density 0..1 of a beard as it grows by itself, and how far a place lies in its fringe: uneven edges, single hairs beyond them."""
    pl, h, ax, y, z, n = sp
    e = np.maximum.reduce(list(sd.values()))
    rough = .34 * S.vnoise(h, 1.5, 331) + .28 * S.vnoise(h, .55, 332) + .24 * S.vnoise(h, .24, 333)
    core = sstep(-.42, .50, e + rough)
    tail = .24 * np.exp(np.minimum(e + .5 * rough, 0) / .55) * np.clip(.55 + 1.1 * S.vnoise(h, .5, 334), 0, 1.3)
    rho = np.maximum(core, np.where(tail > .012, tail, 0))
    # a bare strip above the red of the upper lip, never of even width
    lt = lip_top(ax)
    lip = np.where((ax < 3.0) & (y > lt - .5) & (z > 11.0), sstep(.02, .42, y - lt + .16 * S.vnoise(h, .5, 335) + .10 * S.vnoise(h, .2, 336)), 1)
    return rho * (.12 + .88 * lip), 1 - sstep(.1, .7, rho)


BEARD_FLOW = [((7.4, 9.8, 6.2), (0, -1, .12)), ((6.8, 6.6, 8.0), (-.05, -1, .28)), ((5.8, 4.6, 10.0), (-.08, -1, .22)), ((6.3, 2.6, 6.8), (-.05, -.9, .35)), ((4.6, .7, 9.6), (-.10, -1, .30)), ((2.5, .2, 12.6), (-.05, -1, .35)), ((0, .5, 13.8), (0, -1, .38)), ((0, -1.4, 12.0), (0, -.7, .8)), ((0, 1.9, 13.9), (0, -1, .15)),
              ((.25, 4.8, 14.6), (.45, -1, .1)), ((1.6, 4.4, 14.1), (.85, -.85, -.15)), ((2.8, 3.5, 13.0), (.45, -1, -.15)), ((3.1, 2.0, 12.8), (.05, -1, .05)), ((2.0, -2.5, 9.5), (.1, -.8, .55)), ((4.6, -1.0, 6.5), (0, -.7, .5)), ((1.5, -5.0, 8.0), (.1, -.6, .5)), ((5.5, 6.0, 9.5), (-.02, -1, .15))]


def beard_grid(style_comb):
    c = np.array([a for a, _ in BEARD_FLOW], float)
    v = S.nrm(np.array([b for _, b in BEARD_FLOW], float))
    if style_comb:  # combed to the sides
        for i in (9, 10, 11):
            v[i] = S.nrm(v[i] * (1 - min(style_comb, 1)) + np.array([1.0, -.22, -.22]) * min(style_comb, 1))
    side = c[:, 0] > .1
    c2, v2 = np.concatenate([c, c[side] * [-1, 1, 1]]), np.concatenate([v, v[side] * [-1, 1, 1]])
    ax = [E.GO[k] + np.arange(E.GN[k]) / E.GI for k in range(3)]
    X = np.stack(np.meshgrid(*ax, indexing="ij"), -1).reshape(-1, 3)
    g = S.nrm(S.blend(c2, v2, X, 1.35))
    return np.concatenate([g, np.ones((len(g), 1))], 1).reshape(*E.GN, 4).astype(np.float32)[None]


def kk_points(longest, b):
    """Points a strand needs so that its curls stay round."""
    return 8 * longest / coil_pitch(longest) if b["kinky"] > .3 and longest >= .0065 else 0


def coil_pitch(L):
    """Length of one turn of a tight curl (metres) for a hair that stands L metres high: long ones are pulled open by their weight."""
    return np.clip(.0024 + .085 * L, .0024, .0085)


def beard(ch):
    b = beard_params(ch)
    if not b["any"]:
        return None
    pl, h, ax, y, z, n = _beard_space()
    rng = ch.rng("beard", "hair")
    L, rho = beard_length(b)
    U = rng.random((pl.n, 6))
    spot = S.vnoise(h, 1.5, 311) * .7 + S.vnoise(h, .5, 312) * .3
    weak = np.clip(sstep(2.4, 4.5, ax) * sstep(1.0, 3.5, y - np.interp(z, JAW_Z, JAW_Y)) + .8 * np.exp(-((ax - 3.2) ** 2 + (y - 2.2) ** 2) / .8) + .35, 0, 1)
    rho = rho * (1 - np.clip(b["patchy"] * 1.7 * weak * (.55 + .9 * spot), 0, .97))
    full = float(sstep(5, 12, max(b[r] for r in FS._R)))  # a grown beard hides the skin: with the hairs of a stubble it was a row of wires
    dens = 58.0 * np.interp(ax, [0, 2, 4, 7], [1.35, 1.25, 1.0, .95]) * (1 + np.interp(ax, [0, 3, 5], [.60, .50, .40]) * full)
    want = rho * dens * b["cover"] / pl.per_cm2
    i = np.nonzero((pl.rank < want) & (L > 1e-5))[0]
    if len(i) < 5:
        return None
    N = len(i)
    p0, _ = pl.on(ch.shape.V, BL.body(ch, False).N, i)
    p, nn, _ = skin(ch).closest(p0)
    hi, U = h[i], U[i]
    spotL = 1 + .25 * S.vnoise(hi, .8, 313)
    L = L[i] * spotL * (1 + b["vary"] * rng.normal(0, 1, N).clip(-2, 1.6)) * (1 - .45 * b["patchy"] * weak[i])
    L = np.where(U[:, 0] < .12, L * (.35 + .5 * U[:, 1]), L).clip(.0002)
    grid = beard_grid(b["comb"])
    F = BL.body(ch)
    side = np.where(hi[:, 0] >= 0, 1.0, -1.0)
    c = E._comb_at(np.concatenate([grid]), np.zeros(N), F, p, np.ones(N))
    low = sstep(.4, -1.4, hi[:, 1] - np.interp(hi[:, 2], JAW_Z, JAW_Y))[:, None]  # on the neck hair grows in whirls
    c = c + (.22 + .95 * low) * S.vnoise(hi, 1.2 + .5 * low[:, 0].mean(), 314, 3) + .20 * S.vnoise(hi, .35, 315, 3) + (.14 + .12 * b["loose"]) * rng.normal(size=(N, 3))
    t = S.nrm(c - (c * nn).sum(1, keepdims=True) * nn)
    longest = float(np.percentile(L, 98))
    if b["kinky"] > .05 and longest >= .0065:  # small tight curls
        kk = b["kinky"]
        L = L * (1 - .25 * kk)
        if kk > .3:
            b["curl"], b["clump"] = (b["curl"][0] * (1 - kk), b["curl"][1]), (b["clump"][0] * (1 - .4 * kk), b["clump"][1])
    M = int(np.clip(max(b["points"], kk_points(longest, b)), 4, 56))
    rise = np.radians(np.clip(34 + 10 * rng.normal(size=N) + 22 * b["volume"] + 10 * b["mess"], 8, 75))
    if longest < .0065:  # stubble: gently curved, straight from the exact skin
        up = np.cross(nn, t)
        kk = b["kinky"]
        coil = kk * L / (.00085 * np.exp(.22 * rng.normal(size=N)) + .006 * (1 - kk)) * np.sign(U[:, 4] - .5)  # tightly curled hair rolls up right above the skin
        a0 = kk * rng.uniform(-3.14, 3.14, N)
        M = int(max(M, 7 + 9 * kk))
        P = sweep(p - nn * .00025, nn, t, up, a0, a0 + .30 * rng.normal(size=N) + coil, rise * 1.15, rise * (.55 - .30 * kk), L + .00025, M)
        P = lay(ch, P, .00005)
    else:
        q = np.zeros((N, len(K.COL)))
        put = lambda a, v: q.__setitem__((slice(None), K.COL[a]), v)
        for a, v in dict(L=L, side=1.0, u=.35 + .65 * U[:, 2], r0=rise, r1=np.radians(6 + 16 * max(b["volume"], -.3)), rl=.007, grav=.95, g0=.012, g1=.050, hold=.030 if b["comb"] < 1 else .055, floor=.05, stiff=.009, layer=.10 * (1 + .8 * b["volume"]), lmax=.007 * (1 + 1.2 * b["volume"]), clear=.0004,
                         amp=.16 + .5 * b["mess"], nsize=.016, seed=U[:, 3] * .6, bow=(U[:, 4] - .5) * .3).items():
            put(a, v)
        MM = max(M + 6, 20) if b["kinky"] <= .3 else max(M, 20)
        P = np.empty((N, MM, 3), np.float32)
        K.march(p - nn * .0003, t * np.cos(rise)[:, None] + nn * np.sin(rise)[:, None], q, MM, grid, E.GO, E.GI, F.A, *F.grids, .002, P)
        K.smooth(P, 1, .5)
        ds = L / (MM - 1)
        first = np.arange(N)
        k0, mm = b["clump"]
        wig = b["curl"]
        for q_, (sp, kk, tight) in enumerate(((mm * 2.6, k0 * .8, .45), (mm, k0 * 1.1, .30))):
            m = max(int(pl.area * .5 / (sp * .1) ** 2), 6)
            cc = first[:min(m, N)]
            g = cKDTree(hi[cc] + 0).query(hi + .3 * sp * .1 * rng.normal(size=(N, 3)), workers=4)[1]
            a = np.clip(kk * (1 + .6 * b["mess"]) * (1 - .5 * rng.random(len(cc)))[g], 0, .95)
            a[cc] = 0
            K.clump(P, ds, g, P[cc].copy(), ds[cc], a, .9, .0, L, np.full(N, tight), 0)
            if q_ == 0 and wig[0] > .3:
                w = dict(r=wig[0], wl=wig[1], flat=.8, start=2, ramp=wig[1] * 1.2, nest=.1, mirror=False, lock=1, shift=.12)
                E._curl(P, ds, cc, g, w, rng, dict(UL=np.zeros((N, 8)) + .5, r=dict(h=hi), side=side, baby=np.zeros(N, bool)), nn, None)
        if b["kinky"] > .3:  # every hair is a small spring of its own
            wl = coil_pitch(L) * np.exp(.20 * rng.normal(size=N))
            FK.coils(P, ds, .36 * b["kinky"] * wl, wl, 6.28 * U[:, 1], np.where(U[:, 5] < .5, 1.0, -1.0), .0012)
        K.frizz(P, ds, (.0004 + .0018 * b["mess"]) * (.4 + 1.2 * U[:, 5]) * np.clip(L / .02, .3, 2.0), np.full(N, .010) * np.clip(L / .02, .6, 3), .006, 21)
        if b["comb"] > 1.3:  # waxed ends turned up
            s = np.linspace(0, 1, MM)[None]
            lift = sstep(.55, 1.0, s) ** 1.2 * L[:, None] * .52
            P[..., 1] += lift
            P[..., 0] -= side[:, None] * sstep(.75, 1.0, s) * L[:, None] * .16
        if b["trim"] == "point":
            H = F.h(P.reshape(-1, 3)).reshape(N, MM, 3)
            k = b.get("point", 1.0)
            drop = np.maximum(-.8 - H[..., 1], 0)
            lim = 3.4 * np.exp(-drop / max(longest * 100 * .55, 1.0)) + 6 * (1 - k)
            P[..., 0] = P[..., 0] - (H[..., 0] - np.clip(H[..., 0], -lim, lim)) * .01 * F.size * .85
        K.push_out(P, np.full(N, .0003), *F.grids, 1, 2)
        P = lay(ch, P, .00006, 1) if N * MM < 900000 else P
        o = np.empty((N, M, 3), np.float32)
        K.resample(P, L.copy(), M, o, 1.0)
        P = o
    P[:, 0] = p - nn * .0003
    um = b["um"] * (1 + .10 * full) * np.clip(rng.normal(1, .16, N), .55, 1.5) * np.interp(rho[i], [0, .7], [.46, 1])
    R = taper(um, M, .55 if longest > .0065 else .8, .30 if longest > .0065 else .75)
    return dict(P=P, R=R, tri=pl.tri[i], bary=pl.bary[i], h=hi, L=L)


# ---------------------------------------------------------------- peach fuzz
FUZZ_FLOW = [((0, 15.5, 12.6), (.15, .8, .2)), ((2.5, 15.0, 12.0), (.7, .35, -.1)), ((5.3, 14, 9.6), (.5, -.45, -.8)), ((0, 11.8, 14), (.2, .9, .2)), ((0, 9, 15.4), (.10, -1, .2)), ((1.4, 6.4, 14.4), (.5, -.8, -.3)), ((3.6, 8.4, 13.0), (.65, -.7, -.35)), ((5.6, 7.6, 10.5), (.35, -.75, -.65)), ((6.9, 7.4, 7.5), (.1, -.9, -.45)),
             ((5.0, 3.5, 10.8), (.25, -.85, -.35)), ((0, 4.8, 14.7), (.25, -1, .1)), ((2.0, 4.3, 14.0), (.9, -.7, -.3)), ((0, 1.0, 13.8), (.25, -.8, .3)), ((3.2, .3, 12.0), (.5, -.7, -.2)), ((5.5, .9, 8.6), (.2, -.8, -.4)), ((7.9, 7.5, 3.5), (.3, .7, -.6)), ((3, -3, 8), (.2, -.9, .3))]


def fuzz(ch):
    a = ch["bodyhair.fuzz"]
    if a <= .01:
        return None
    pl = FD.pool("vellus")
    rng = ch.rng("fuzz")
    U = rng.random((pl.n, 5))
    h = pl.h
    ax, y, z = np.abs(h[:, 0]), h[:, 1], h[:, 2]
    side_ = sstep(4.5, 6.5, ax) * sstep(12, 9, y) * sstep(4, 6, z)
    lip = np.exp(-((y - 4.75) / .55) ** 2 - (ax / 2.4) ** 4) * (z > 12)
    L = (.62 + .50 * U[:, 0] + .55 * side_ + .55 * lip + .25 * sstep(14, 17, y)) * .001 * 1.7 ** ch["bodyhair.fuzz_length"] * (.55 + .9 * a) * (.9 + .35 * U[:, 1] ** 4 * 3)
    um = (11.5 + 4 * U[:, 2] + 5 * side_ + 5 * lip) * (.90 + .30 * a) * (1 + .12 * (ch.sex - .5))
    inside = FD.edge_distance(FD.hairline(), pl)
    keep = pl.rank < (.19 + .66 * a) * np.where(inside > .3, 0, 1)
    tab = FD.rims()
    lid = cKDTree(np.concatenate([v[:, 1:4].reshape(-1, 3) for v in tab.values()])).query(h, workers=4)[0]
    keep &= lid > .22
    keep &= ~((ax < 1.35) & (y < 6.6) & (y > 5.3) & (pl.nt[:, 1] < -.55))  # not inside the nostrils
    i = np.nonzero(keep)[0]
    N = len(i)
    p0, _ = pl.on(ch.shape.V, BL.body(ch, False).N, i)
    p, nn, _ = skin(ch).closest(p0)
    c, v = np.array([q for q, _ in FUZZ_FLOW], float), S.nrm(np.array([q for _, q in FUZZ_FLOW], float))
    s = c[:, 0] > .1
    c2, v2 = np.concatenate([c, c[s] * [-1, 1, 1]]), np.concatenate([v, v[s] * [-1, 1, 1]])
    f = S.blend(c2, v2, h[i], 1.8) + .30 * S.vnoise(h[i], 1.0, 401, 3) + .16 * rng.normal(size=(N, 3))
    t = S.nrm(f - (f * nn).sum(1, keepdims=True) * nn)
    M = 6
    e0 = np.radians(np.clip(38 + 9 * rng.normal(size=N), 14, 70))
    P = sweep(p - nn * .00006, nn, t, np.cross(nn, t), np.zeros(N), .35 * rng.normal(size=N), e0, e0 * .30, L[i], M)
    return dict(P=P, R=taper(um[i], M, .30, .25), tri=pl.tri[i], bary=pl.bary[i], h=h[i], L=L[i])


# ---------------------------------------------------------------- body hair
@functools.lru_cache(maxsize=1)
def _body_space():
    """Region, direction and density of every possible body hair, on the template."""
    b = model.base()
    pl = FD.pool("body")
    W = b.weights.tocsc()
    names = b.deform_names
    ref = np.einsum("nk,nk->n", pl.bary, np.zeros_like(pl.bary))
    share = lambda *k: np.einsum("nk,nk->n", pl.bary, np.asarray(sum(W[:, i] for i, n in enumerate(names) if any(q in n for q in k)).todense()).ravel()[pl.tri])
    S_ = np.stack([share("_arm"), share("_elbow"), share("_hand"), share("_leg"), share("_knee"), share("_foot", "_toe")])
    lab = np.where(S_.max(0) > .5, S_.argmax(0), -1)
    h = pl.h
    ax, y, z = np.abs(h[:, 0]), h[:, 1], h[:, 2]
    sg = np.where(h[:, 0] >= 0, 1.0, -1.0)
    J = S.hcm(b.joints)
    jn = b.joint_names
    d = np.zeros((pl.n, 3))
    dens = np.zeros(pl.n)
    reg = np.array(["none"] * pl.n, dtype=object)
    mm = np.zeros(pl.n)
    nt = pl.nt
    for sd, pre in ((1, "left"), (-1, "right")):
        on = sg == sd
        ax_of = lambda a, c: S.nrm(J[jn.index(f"{pre}_{c}")] - J[jn.index(f"{pre}_{a}")])
        for k, (a, c, r) in enumerate((("arm", "elbow", "arms"), ("elbow", "hand", "forearms"), ("hand", "hand_middle_1", "hands"), ("leg", "knee", "legs"), ("knee", "foot", "legs"), ("foot", "toe_base", "legs"))):
            m = on & (lab == k)
            v = ax_of(a, c)
            twist = np.cross(v, nt[m])
            sw = {0: .35, 1: .55, 2: .15, 3: .45, 4: .30, 5: .1}[k] * (1 if sd > 0 else -1)
            d[m] = v + sw * twist
            reg[m] = r
            back = -nt[m, 2]
            if k == 1:
                dens[m] = np.clip(.55 + .55 * (nt[m] @ S.nrm(np.array([sd * .7, .55, -.25]))), .06, 1)
                mm[m] = 13
            elif k == 0:
                dens[m] = np.clip(.18 + .28 * (nt[m] @ S.nrm(np.array([sd * .8, .5, .1]))), .03, 1)
                mm[m] = 10
            elif k == 2:
                q = J[jn.index(f"{pre}_hand")]
                far = (h[m] - q) @ v
                top = nt[m] @ S.nrm(np.array([sd * .55, .75, .25]))
                kn = np.array([J[jn.index(f"{pre}_hand_{f}_1")] * .5 + J[jn.index(f"{pre}_hand_{f}_2")] * .5 for f in ("index", "middle", "ring", "pinky")])
                near = np.min(np.linalg.norm(h[m][:, None] - kn[None], axis=2), 1)
                dens[m] = np.where(top > .25, .55 * np.exp(-(near / 1.0) ** 2) + .18 * sstep(6, 1, far), 0)
                mm[m] = 6.5
            elif k == 3:
                dens[m] = np.clip(.45 + .30 * sstep(75 - 150, 45 - 150, y[m]), 0, 1) * np.where(nt[m] @ [-sd, 0, 0] > .5, .45, 1)
                mm[m] = 18
            elif k == 4:
                dens[m] = np.clip(.72 + .30 * nt[m, 2], .3, 1)
                mm[m] = 17
            else:
                dens[m] = np.where((nt[m, 1] > .35), .16, 0)
                mm[m] = 6
    t = lab == -1
    fr = t & (nt[:, 2] > -.05)
    yn = y - J[jn.index("spine_3"), 1]  # above or below the breast bone
    chest = fr & (y > J[jn.index("spine_2"), 1] + 2) & (y < J[jn.index("neck"), 1] - 3.5)
    belly = fr & ~chest & (y < J[jn.index("neck"), 1] - 3.5) & (y > J[jn.index("hips"), 1] - 9)
    c0 = J[jn.index("spine_3"), 1] - 2
    dens[chest] = (np.exp(-(ax[chest] / 4.2) ** 2) + .75 * np.exp(-((ax[chest] - 8.5) / 5.0) ** 2 - ((y[chest] - c0) / 6.5) ** 2)).clip(0, 1) * sstep(J[jn.index("neck"), 1] - 3.5, J[jn.index("neck"), 1] - 9, y[chest])
    d[chest] = np.stack([-sg[chest] * (.35 + .5 * np.exp(-(ax[chest] / 9) ** 2)), np.where(y[chest] > c0, -.55, .35), np.zeros(chest.sum())], 1)
    mm[chest] = 26
    reg[chest] = "chest"
    dens[belly] = (np.exp(-(ax[belly] / 1.6) ** 2) + .38 * np.exp(-(ax[belly] / 7.5) ** 2)).clip(0, 1)
    d[belly] = np.stack([-sg[belly] * .75, np.full(belly.sum(), -.75), np.zeros(belly.sum())], 1)
    mm[belly] = 21
    reg[belly] = "belly"
    bk = t & (nt[:, 2] < -.05) & (y < J[jn.index("neck"), 1] - 2) & (y > J[jn.index("hips"), 1] - 4)
    dens[bk] = (.35 * np.exp(-((y[bk] - (J[jn.index("spine_3"), 1] + 5)) / 9) ** 2) + .30 * np.exp(-((y[bk] - J[jn.index("hips"), 1]) / 7) ** 2 - (ax[bk] / 7) ** 2)).clip(0, 1)
    d[bk] = np.stack([sg[bk] * .6, np.full(bk.sum(), -.75), np.zeros(bk.sum())], 1)
    mm[bk] = 14
    reg[bk] = "back"
    top = t & ~chest & ~belly & ~bk & (y > J[jn.index("spine_3"), 1]) & (ax > 9)
    dens[top] = .16
    d[top] = np.stack([sg[top], np.full(top.sum(), -.3), np.full(top.sum(), -.3)], 1)
    mm[top] = 10
    reg[top] = "back"
    d = S.nrm(d + 1e-6) + .35 * S.vnoise(h, 5.0, 501, 3)
    names = np.array(["none", "chest", "belly", "back", "arms", "forearms", "hands", "legs"])
    code = np.zeros(pl.n, np.int64)
    for i, n in enumerate(names):
        code[reg == n] = i
    return pl, code, names, d, dens, mm


def body_amount(ch):
    """How hairy each region is, 0..1, and how thick the hairs are."""
    v = ch.group("bodyhair")
    g = ch.rng("bodyhair", "person").normal(size=8).clip(-1.6, 1.6)
    male = float(sstep(.45, .95, ch.sex))
    an = ch.ancestry
    base = float(an @ [1.05, .28, .72, .38]) * (1 + .30 * g[0]) * np.interp(ch.age, [18, 30, 55, 85], [.75, 1, 1.05, .75])
    men = dict(chest=.62, belly=.55, back=.14, arms=.35, forearms=.85, hands=.40, legs=.95)
    women = dict(chest=0, belly=.0, back=0, arms=.03, forearms=.16, hands=0, legs=.0)
    out = {}
    for j, k in enumerate(men):
        x = max(base * (men[k] * (1 + .25 * g[1 + j % 7])), 0) * male + women[k] * (1 - male) * min(base * 1.3, 1)
        for c in (v["amount"], v[k]):
            x = x + (1 - x) * c if c > 0 else x * (1 + c)
        out[k] = float(np.clip(x, 0, 1.2))
    return out, male


def body_hair(ch, hidden=None):
    pl, code, names, d, dens, mm = _body_space()
    am, male = body_amount(ch)
    amt = np.array([0.0] + [am[n] for n in names[1:]])[code]
    dens = np.clip(dens + .35 * np.clip(amt - .8, 0, 1), 0, 1.3)
    rng = ch.rng("bodyhair", "hair")
    keep = pl.rank < 1.15 * dens * amt ** .8
    if hidden is not None and hidden.any():
        keep &= ~hidden[pl.tri].all(1)
    i = np.nonzero(keep)[0]
    if len(i) < 3:
        return None
    N = len(i)
    U = rng.random((N, 5))
    V = ch.shape.V
    b = model.base()
    Nv = BL.body(ch, False).N
    p, nn = pl.on(V, Nv, i)
    A = amt[i]
    L = mm[i] * .001 * (.50 + .60 * U[:, 0]) * (.50 + .55 * np.minimum(A, 1)) * 1.8 ** ch["bodyhair.length"]
    f = d[i] + .22 * rng.normal(size=(N, 3))
    t = S.nrm(f - (f * nn).sum(1, keepdims=True) * nn)
    chest = np.isin(code[i], [1, 2])
    M = 12
    e0 = np.radians(np.clip(34 + 9 * rng.normal(size=N), 12, 70))
    kink = .6 * rng.normal(size=N) + np.where(chest, 1.7 * np.sign(U[:, 1] - .5) * U[:, 2], 0) + float(ch.ancestry[3]) * 2.2 * np.sign(U[:, 1] - .5)
    P = sweep(p - nn * .0003, nn, t, np.cross(nn, t), np.zeros(N), kink, e0, e0 * np.where(chest, .35, .18), L, M)
    K.frizz(P, L / (M - 1), np.where(chest, .0011, .00045) * (1 + float(ch.ancestry[3])), np.full(N, .008), .004, 31)
    um = (24 + 34 * male * np.minimum(A, 1) ** .5) * (.75 + .5 * U[:, 3]) * (.8 + .4 * float(ch.ancestry[1] + ch.ancestry[0] * .5))
    return dict(P=P, R=taper(um, M, .5, .25), tri=pl.tri[i], bary=pl.bary[i], h=pl.h[i], L=L)


# ---------------------------------------------------------------- into the scene
def body_weights(d):
    b = model.base()
    T = geom.transfer_matrix(np.arange(len(d["tri"])), d["bary"], d["tri"], b.nv)
    return (T @ b.weights).astype(np.float32).tocsr()


def _add(ch, scene, name, role, d, tones, **kw):
    if d is None or not len(d["P"]):
        return
    rng = ch.rng("tint", name)
    tint = BL.grey_tint(rng.random(len(d["P"])), d["h"], tones["grey"], "even") if "h" in d else rng.random(len(d["P"]))
    white = tint < tones["grey"]
    split = role in ("brow", "beard") and white.any() and float(np.percentile(d["L"], 90)) < .016
    if split and role == "beard":  # a stubble of old men still has dark hairs in it, or it is flour
        white = tint < min(tones["grey"], .74)
    if split:  # a white hair is cloudy inside. Lying alone on skin it has to stay white, so it gets an opaque material of its own
        tones = dict(tones, grey=0.0)
    m = BL.strand_material(scene, "hair_" + name, tones, shine=ch["hair.shine"] * .5, **kw)
    W = body_weights(d)
    for part, mat, i in ((name, m, ~white), (name + "_white", None, white)) if split else ((name, m, slice(None)),):
        if split and not i.any():
            continue
        if mat is None:  # some catch the light, most are a dull grey, a part lies in the shade of the others. All in one white they are grains of rice
            w = np.nonzero(i)[0]
            u, g = rng.random(len(w)), np.clip(1 + .30 * rng.normal(size=len(w)), .55, 1.7)
            for n, (a, b, rgb, rough, girth) in enumerate(((0, .34, (.54, .525, .495), .42, 1.0), (.34, .70, (.33, .315, .29), .50, .88), (.70, 1.01, (.18, .165, .145), .58, .78))):
                j = w[(u >= a) & (u < b)]
                if len(j):
                    q = "hair_" + part + ("", "_b", "_c")[n]
                    scene.add_material(Material(q, "plain", rgb, roughness=rough, params={"specular": .4}))
                    R = d["R"][j] * (g[(u >= a) & (u < b)] * girth)[:, None] * np.linspace(1, .62, d["R"].shape[1])[None]
                    scene.add_strands(Strands(part + ("", "_b", "_c")[n], role, d["P"][j], R.astype(np.float32), q, tint[j].astype(np.float32), W[j], (d["tri"][j], d["bary"][j])))
            continue
        scene.add_strands(Strands(part, role, d["P"][i], d["R"][i], mat, tint[i].astype(np.float32), W[i], (d["tri"][i], d["bary"][i])))


def get(ch, what, *more):
    """The strands of one kind for this person, kept until shape or controls change: brows, lashes, beard, fuzz."""
    group, fn = dict(brows=("brows", brows), lashes=("lashes", lashes), beard=("beard", beard), fuzz=("bodyhair", fuzz))[what]
    key = what + BL.digest(BL.shape_key(ch), BL.person_key(ch), BL.geometry_key(ch, group), ch["hair.thickness"], round(mascara(ch), 3) if what == "lashes" else 0)
    return BL.keep(key, lambda: fn(ch))


def _single(t, deeper, ash=.5):
    """A single hair in front of bright skin lets that light through and looks orange, while the same hair on the head looks dark because it
    lies on others. Deeper and less red, it reads as the same colour."""
    s = np.asarray(t["sigma"], float)
    w = np.array([.3, .6, .1])
    return dict(t, sigma=(s * (1 - ash) + C.EU * float(s @ w) / float(C.EU @ w) * ash) * deeper)


def _is_natural(ch, group):
    v = ch[group + ".color"]
    return v == "auto" or v in C.NATURAL or v in C.GREYED


def lash_tones(ch):
    """Lashes are the darkest hairs of a person, also of a blond one; only very pale people have pale ones."""
    t = O.tones(ch, "lashes")
    l = lash_params(ch)
    m = max(l["mascara"], 0)
    n, r = O.natural(ch)
    n = max(n, .50) if ch["hair.color"] in C.GREYED else n  # white hair says nothing about the lashes, they stay dark longest
    if ch["lashes.color"] == "auto":
        t["sigma"] = C.melanin_sigma(float(np.interp(n, [0, .04, .12, .30, .60, 1], [.30, .42, .66, .80, .90, .98])), r * .45)
    if l["melanin"] < .5:
        t["sigma"] = C.melanin_sigma(l["melanin"], 0)
    elif _is_natural(ch, "lashes"):
        t = _single(t, 4.0 if n > .3 else 1.9 + 1.7 * float(sstep(.03, .12, n)))  # they read as black on everybody but blond and red-haired people
    if m > 0:
        t["sigma"] = t["sigma"] * (1 - m) + (C.dye_sigma(O._lin(ch["lashes.dye_color"])) * 1.5) * m
        t["grey"] = t["grey"] * (1 - m)
    return t


def beard_tones(ch):
    t = O.tones(ch, "beard")
    if not _is_natural(ch, "beard"):
        return t
    b = beard_params(ch)
    mass = float(sstep(9, 26, max(b[r] for r in FS._R))) if b["any"] else 0.0  # a grown beard lies on itself like the hair of the head: the same colour, not that of single hairs on skin
    fair = float(sstep(.36, .10, O.natural(ch)[0])) if ch["beard.color"] == "auto" else 0.0
    t["grey"] = t["grey"] ** (1.3 if ch["hair.color"] in C.GREYED or ch["beard.color"] in C.GREYED else 1.6)  # a white hair is seen three times as well as a dark one: a man of 45 has one in ten, not one in three
    return _single(t, (2.2 + 1.5 * fair) - (.9 + 1.0 * fair) * mass, (.55 + .40 * float(t["grey"])) * (1 - .7 * mass) * (1 - ch["beard.redness"]))  # dark hairs between white ones are no longer brown; stubble of a blond man is darker than his hair, or nobody sees it


def add_strands(ch, scene, opts):
    t = brow_tones(ch)
    # white hairs are cloudy inside: they throw light back instead of showing the skin behind them
    milk = lambda t: dict(radial_roughness=float(.36 + .50 * min(t["grey"] * 1.3, 1)), hair_roughness=float(.30 + .16 * min(t["grey"] * 1.3, 1)))
    _add(ch, scene, "brows", "brow", get(ch, "brows"), t, **milk(t), sigma_root=tuple(np.asarray(t["sigma"]) * 1.35), root_mm=2.5)
    t = lash_tones(ch)
    _add(ch, scene, "lashes", "lash", get(ch, "lashes"), t, hair_roughness=.30, sigma_root=tuple(np.asarray(t["sigma"]) * 1.6), root_mm=3.0)
    t = beard_tones(ch)
    d = get(ch, "beard")
    if d is not None and float(np.percentile(d["L"], 90)) > .03:  # a long beard lies on the clothes
        from . import clothes

        d = dict(d, P=clothes.lift(ch, scene, d["P"], .001 + .006 * ch.rng("beard", "clothes").random(len(d["P"])), 2))
    _add(ch, scene, "beard", "beard", d, t, **milk(t))
    if opts.get("fuzz", True):
        from ..skin.paint import darkness, tone

        deep = darkness(tone(ch)[0])  # pale down on dark skin was a sprinkle of orange dashes: there it is dark, finer and hardly seen
        tv = dict(sigma=C.melanin_sigma(min(.10 + .10 * O.natural(ch)[0] + .60 * deep, .8), .35 * (1 - deep)) * (1 + 2.2 * deep), var=.4, grey=0.0, sun=0)
        d = get(ch, "fuzz")
        _add(ch, scene, "fuzz", "vellus", d and dict(d, R=(d["R"] * (1 - .30 * deep)).astype(np.float32)), tv, hair_roughness=.34, radial_roughness=.45)
    hid = scene.hidden if scene.hidden is not None and np.any(scene.hidden) else None
    key = "bodyhair" + BL.digest(BL.shape_key(ch), BL.person_key(ch), BL.geometry_key(ch, "bodyhair"), None if hid is None else np.packbits(hid))
    _add(ch, scene, "body_hair", "body", BL.keep(key, lambda: body_hair(ch, hid)), O.tones(ch, "bodyhair"))


def brow_tones(ch):
    t = O.tones(ch, "brows")
    k = FS.BROWS[O.brow_id(ch)]["melanin"]
    if k < .5 and ch["brows.color"] == "auto":
        t["sigma"], t["grey"] = t["sigma"] * k, 0.0
        return t
    if not _is_natural(ch, "brows"):
        return t
    if ch["brows.style"] == "auto" and ch.sex < .5:  # finer hairs, more light between them
        t["sigma"] = t["sigma"] * (1 - .14 * (1 - 2 * ch.sex))
    n, r = O.natural(ch)
    fair = float(sstep(.42, .16, n) * (1 - sstep(.80, .97, r))) if ch["brows.color"] == "auto" else 0.0
    t = _single(t, 2.1 + .9 * fair, .55)
    s = np.asarray(t["sigma"], float)  # single blond hairs are taupe in photographs. Golden like the hair of the head they were orange bristles
    return dict(t, sigma=s * (1 - .60 * fair) + float(s @ [.3, .6, .1]) * np.array([.84, 1.0, 1.26]) * .60 * fair, var=.50)
