"""One function per kind of hairstyle: loose, tied (tails, buns, braids), cells (box braids, locs, twists, knots) and rows (cornrows)."""
from __future__ import annotations

import copy
import dataclasses

import numpy as np
from scipy.spatial import cKDTree

from . import engine as E
from . import field as FD
from . import kernels as K
from . import space as S

sstep, nrm = S.sstep, S.nrm


def build(ch, F, st, o, rng):
    return {"free": E.free, "tied": tied, "cells": cells, "rows": rows}[st["kind"]](ch, F, st, o, rng)


def merge(parts):
    """Several groups of strands as one. All must have the same number of points."""
    parts = [p for p in parts if p is not None and len(p.P)]
    if len(parts) == 1:
        return parts[0]
    M = max(p.P.shape[1] for p in parts)
    for p in parts:
        if p.P.shape[1] != M:
            q = np.empty((len(p.P), M, 3), np.float32)
            K.upsample(p.P, M, q)
            t = np.linspace(0, p.R.shape[1] - 1, M)
            i = np.minimum(t.astype(int), p.R.shape[1] - 2)
            p.R = p.R[:, i] * (1 - (t - i)) + p.R[:, i + 1] * (t - i)
            p.P = q
    out = {}
    off = 0
    for f in ("P", "R", "L", "unit", "kind", "side", "order"):
        out[f] = np.concatenate([getattr(p, f) for p in parts])
    lock = []
    for p in parts:
        lock.append(p.lock + off)
        off += int(p.lock.max()) + 1
    meta = dict(parts[0].meta)
    meta["edge"] = np.concatenate([p.meta["edge"] for p in parts])
    for p in parts[1:]:
        for k, v in p.meta.items():
            if k in ("ties", "chains"):
                meta[k] = meta.get(k, []) + v
    meta["tubes"], ids = [], []
    for p in parts:
        t = p.meta.get("tube")
        ids.append(np.full(len(p.P), -1) if t is None else np.where(t >= 0, t + len(meta["tubes"]), -1))
        meta["tubes"] += p.meta.get("tubes") or []
    meta["tube"] = np.concatenate(ids)
    meta["tied"] = np.concatenate([np.full(len(p.P), bool(p.meta.get("from"))) for p in parts])
    return E.Hair(lock=np.concatenate(lock), meta=meta, **out)


# ---------------------------------------------------------------- paths in space
def line(F, p, d, length, n=120, bend=.035, clear=.012, grav=1.0, pull=None, thin=None):
    """A thick hanging rope: starts at p along d, bends down under its weight, lies on the body. pull(p, s) -> extra direction."""
    ds = length / (n - 1)
    P = np.empty((n, 3))
    P[0] = p
    d = np.asarray(d, float) / np.linalg.norm(d)
    p = np.asarray(p, float)
    for k in range(1, n):
        s = k * ds
        t = np.array([0, -grav, 0.0])
        if pull is not None:
            t = t + pull(p, s)
        d = d + (t - d) * min(1.0, ds / bend)
        d /= np.linalg.norm(d)
        q = p + d * ds
        dist, g = F.sdf(q[None])
        c = clear(s) if callable(clear) else clear
        e = c * min(1, .3 + s / .03) - dist[0]
        if e > 0:
            g = g[0] / (np.linalg.norm(g[0]) + 1e-9)
            q = q + g * e
        d = q - p
        d /= np.linalg.norm(d) + 1e-12
        p = p + d * ds
        P[k] = p
    for _ in range(6):
        P[1:-1] += .5 * (.5 * (P[:-2] + P[2:]) - P[1:-1])
    return P


class Path:
    """A centre line with a steady cross section frame, sampled at any arc length."""

    def __init__(self, C, up):
        self.C = np.asarray(C, float)
        seg = np.linalg.norm(np.diff(self.C, axis=0), axis=1)
        self.s = np.r_[0, np.cumsum(seg)]
        self.len = self.s[-1]
        T, N, B = (np.empty((1,) + self.C.shape) for _ in range(3))
        n0 = np.asarray(up, float)[None]
        K.frames(self.C[None], n0, T, N, B)
        self.T, self.N, self.B = T[0], N[0], B[0]
        self.up = None

    def upright(self, U):
        """Use given 'outside' directions (one per point) instead of the free frame."""
        U = np.asarray(U, float)
        U = nrm(U - (U * self.T).sum(1, keepdims=True) * self.T)
        self.N, self.B = U, nrm(np.cross(self.T, U))
        return self

    def at(self, s):
        """points, outward N, sideways B, tangent T at arc lengths s (any shape)."""
        x = np.interp(s, self.s, np.arange(len(self.s)))
        i = np.minimum(x.astype(int), len(self.s) - 2)
        f = (x - i)[..., None]
        g = lambda A: A[i] * (1 - f) + A[i + 1] * f
        return g(self.C), g(self.N), g(self.B), g(self.T)


def disc(n, rng, inner=0.0):
    a = rng.uniform(0, 2 * np.pi, n)
    r = np.sqrt(inner ** 2 + (1 - inner ** 2) * rng.random(n))
    return np.stack([r * np.cos(a), r * np.sin(a)], 1)


def tube(path, s, uv, rad, twist=0.0, flat=1.0, dn=0.0, db=0.0):
    """Hair i runs along the path at arc lengths s[i] and at uv[i] in the round cross section of radius rad; dn, db move the section."""
    C, N, B, _ = path.at(s)
    a = 2 * np.pi * twist * s
    ca, sa = np.cos(a), np.sin(a)
    x = (uv[:, :1] * ca - uv[:, 1:] * sa) * rad + dn
    y = (uv[:, :1] * sa + uv[:, 1:] * ca) * flat * rad + db
    return (C + x[..., None] * N + y[..., None] * B).astype(np.float32)


def braid_section(s, k, width, wl, strands=3, depth=.50, phase=0.0):
    """Centre of strand k of a braid: (sideways, outward). strands=2 is a rope twist."""
    a = 2 * np.pi * (s / wl + k / strands) + phase
    if strands == 2:
        return width * np.sin(a), width * np.cos(a)
    return width * np.sin(a), width * depth * np.sin(2 * a)


def bundle_clump(B, ds, key, spacing, k, rng, tight=.45, shape=.6, first=0):
    """Locks inside a tail, grouped by place in the cross section (key in metres)."""
    n = max(int(np.ptp(key[:, 0]) * np.ptp(key[:, 1]) * max(len(np.unique(key[:, 2].round(4))), 1) / spacing ** 2), 3)
    c = rng.choice(len(B), min(n, len(B)), replace=False)
    g = cKDTree(key[c]).query(key, workers=4)[1]
    a = np.clip(k * (1 - .5 * rng.random(len(c)))[g], 0, .97)
    a[c] = 0
    K.clump(B, np.full(len(B), ds), g, B[c].copy(), np.full(len(c), ds), a, shape, 0.0, np.full(len(B), ds * (B.shape[1] - 1)), np.full(len(B), tight), first)
    return g, c


# ---------------------------------------------------------------- tied hair
def region(name, r, part):
    h = r["h"]
    if name == "all":
        return np.ones(len(h), bool)
    if name in ("left", "right"):
        s = h[:, 0] - (E.part_line(part, h[:, 2]) if part else 0) * sstep(-6, 2, h[:, 2])
        return s >= 0 if name == "left" else s < 0
    if name == "top":  # half up: above a line from the temples to the back of the crown
        mix = (r["rank"] * 7919.0) % 1.0 - .5  # neighbours go up or stay down, so that no bare line shows between the two halves
        return h[:, 1] > 14.6 + .10 * h[:, 2] + .30 * S.vnoise(h, 1.6, 81) + 1.6 * mix
    if name == "top_left":
        return region("top", r, part) & region("left", r, part)
    if name == "top_right":
        return region("top", r, part) & region("right", r, part)
    raise KeyError(name)


def tied(ch, F, st, o, rng):
    """Hair gathered to one or more ties, each with a tail, bun or braid. Loose wisps and baby hair around the face stay free."""
    r = E.pick_roots(ch, F, st, o, rng)
    N = len(r["p"])
    h, e = r["h"], r["e"]
    U = rng.random((N, 4))
    front = (np.abs(r["az"]) < 105)
    baby = r["fuzz"] | ((U[:, 0] < .46 * o["baby"] * (1 - sstep(.05, 1.3, e))) & front) | ((U[:, 0] < .25 * (1 - sstep(.05, .8, e))) & ~front)
    loose = np.zeros(N, bool)
    ls = st.get("loose", 0) + .10 * max(o["messy"] - .1, 0)
    for sd in (-1, 1):  # a few whole locks fall out at the temples and in front of the ears
        for i in range(int(round(ls * 9 + .3))):
            can = np.nonzero((h[:, 0] * sd > 4.2) & (h[:, 0] * sd < 7.4) & (e > .15) & (e < 1.0) & (h[:, 1] > 9.5) & front)[0]
            if len(can):
                c = h[can[rng.integers(len(can))]]
                loose |= np.linalg.norm(h - c, axis=1) + .12 * S.vnoise(h, .4, 82) < .22 + .26 * rng.random()
    loose &= ~baby
    parts = []
    taken = np.zeros(N, bool)
    for j, tie in enumerate(st["ties"]):
        m = region(tie.get("region", "all"), r, o["part"]) & ~baby & ~loose & ~taken
        taken |= m
        if m.any():
            parts.append(_tie(ch, F, st, o, rng, {k: v[m] for k, v in r.items()}, tie, j))
    rest = ~taken
    if rest.any():
        s2 = copy.deepcopy(E_STYLE(st.get("rest", "wisps")))
        s2["points"] = st["points"]
        s2["part"] = None
        o2 = dict(o, hem_drop=0, fade=None)
        if st.get("half"):
            o2["wave"] = o["wave"] if o["wave"] else s2["wave"]
        else:
            o2["max_len"] = st.get("loose_len", 170) * .001 * o["length"]
            o2["wave"] = dict(s2["wave"], **(dict(r=2.4, wl=7, start=2, ramp=8) if (o["wave"] or {}).get("wl", 99) < 15 else {}))
        o2["part"] = o["part"]
        s2["flow"] = "fall" if st.get("half") or ls else s2["flow"]
        s2["short_hairs"] = .1
        r2 = {k: v[rest] for k, v in r.items()}
        if st.get("half"):  # hair just below the line starts the way the hair above it goes and then falls: it covers the line
            at = np.stack([S.cast(S.CENTRE + S.direction(*t["at"])[None] * 9)[0] for t in st["ties"]])
            to = F.back(at[((r2["h"][:, None] - at[None]) ** 2).sum(-1).argmin(1)]) - r2["p"]
            to = nrm(to - (to * r2["n"]).sum(1, keepdims=True) * r2["n"])
            r2["dir"] = nrm(to * [1, .75, 1])
            r2["lead"] = .80 * sstep(1.9, .5, 14.6 + .10 * r2["h"][:, 2] - r2["h"][:, 1]) * (.55 + .45 * rng.random(len(to)))
        parts.append(E.free(ch, F, s2, o2, rng, r2, small=baby[rest]))
    H = merge(parts)
    H.meta["tuck"] = any(p.meta.get("tuck") for p in parts)
    H.meta["shine"] = st["look"].get("shine", 0)
    return H


def E_STYLE(name):
    from .styles import STYLES

    return STYLES[name]


def _tie(ch, F, st, o, rng, r, tie, j):
    p, n, h = r["p"], r["n"], r["h"]
    N = len(p)
    k = F.size
    at = S.cast(S.CENTRE + S.direction(*tie["at"])[None] * 9)[0]
    tri, bary, _ = S.on_template(at[None])
    c0 = np.einsum("nk,nkd->nd", bary, F.V[tri])[0]
    nt = nrm(np.einsum("nk,nkd->nd", bary, F.N[tri]))[0]
    area = N / (.36 if o["tier"] > 1 else 1) * np.pi * (o["micron"] * .5e-6) ** 2 / .60  # game tiers grow a third of the hairs (options.scalp), their tails and buns are as thick all the same
    r_t = float(np.clip(np.sqrt(area / np.pi) * tie.get("tie", 1.0), .0035, .017))  # radius of the bundle inside the tie
    if tie.get("tail", {}).get("type") in ("bun", "messy"):
        r_t = max(r_t, .0092 if j == 0 and len(st["ties"]) == 1 else .0070)  # thin hair is wound more loosely, the knot stays a hand's width
    vol = o["volume"]
    stand = r_t * tie.get("stand", 1.05)
    c = c0 + nt * stand
    out = nrm(np.asarray(tie.get("out", nt * 1.0), float) if tie.get("out") is None else nt * tie["out"][0] + np.array([0, tie["out"][1], 0]) + np.array([np.sign(c0[0]) * tie["out"][2], 0, 0]) if len(tie["out"]) > 2 else nt * tie["out"][0] + np.array([0, tie["out"][1], 0]))
    x = nrm(np.cross(out, [0, 1.0, .02]))
    y = nrm(np.cross(x, out))
    # where in the tie each hair arrives: from its own side, hair from far away outside
    v = p - c
    a = np.arctan2(v @ y, v @ x) + rng.normal(0, .22, N)
    far = np.linalg.norm(v, axis=1)
    q = np.clip(.30 + .70 * (.25 * far / far.max() + .75 * np.sqrt(rng.random(N))), 0, 1)
    uv = np.stack([np.cos(a), np.sin(a)], 1) * q[:, None]
    slot = c + r_t * (uv[:, :1] * x + uv[:, 1:] * y)
    puff = st.get("puff", 0) + .6 * max(vol, 0)
    layer, lmax = .035 * (1 + 1.4 * puff), (.0050 + .012 * puff) * (1 + .4 * min(vol, 0))
    u = np.clip(.5 * far / far.max() + .5 * rng.random(N), 0, 1)
    lift = np.clip(.18 + .9 * puff * sstep(.0, 3, r["e"]) + .10 * S.vnoise(h, 1.5, 83), .02, 1.2)
    sag = st.get("sag", .05) * (1 + S.vnoise(h, 2.2, 84))
    M1 = 26
    A = np.empty((N, M1, 3), np.float32)
    la = np.empty(N)
    K.gather(p, nrm(n * .35 + (slot - p) / far[:, None]), slot, r_t * .8, u, layer, lmax, .0007, lift, sag, M1, F.A, *F.grids, A, la)
    w = (np.linspace(0, 1, M1) ** 5)[None, :, None]
    A = (A + w * (slot - A[:, -1])[:, None]).astype(np.float32)
    ds = np.maximum(la, .001) / (M1 - 1)
    first = np.unique(r["unit"], return_index=True)[1]
    first = first[np.argsort(r["rank"][first], kind="stable")]
    edge = .12 + .88 * sstep(.4, 3.2, r["e"] + .5 * rng.normal(size=N))  # at the hairline single hairs, further back strands: bundles from the first hair on look like the teeth of a comb
    for mm, kk, shp, vary, tight in st["clumps"]:
        g, ci = E.locks(h, np.zeros(N), mm * .1 * o["clump_size"], .45, 90 + int(mm), first)
        cu, cj = np.unique(ci, return_inverse=True)
        s = np.clip(kk * o["clump"], 0, .95) * (1 - vary * rng.random(len(cu)))[cj]
        s[cu] = 0
        s = np.where(np.linalg.norm(p - p[ci], axis=1) > mm * .0032, 0, s) * edge
        K.clump(A, ds, cj, A[cu].copy(), ds[cu], s, shp, 0.0, np.maximum(la, .001), np.full(N, max(tight, .45)), 0)
    K.frizz(A, ds, (o["frizz"] * .001 * .8 + .0006 * o["messy"] + .0007 * (1 - edge)) * (.3 + 1.2 * rng.random(N) ** 2), np.full(N, .02), .02, 5 + j)
    A = A.copy()
    f = np.linspace(.2, 1, 5)[None, :, None]
    A[:, -5:] = A[:, -5:] * (1 - f) + slot[:, None] * f
    K.push_out(A, np.full(N, .0004), *F.grids, 2, 1)
    side = np.sign(c0[0]) if abs(c0[0]) > .02 * k else 1.0
    T = dict(TAILS_DEFAULT, **tie.get("tail", {}))
    L = T["len"] * .001 * o["length"]
    B, lb, chain, bands = {"pony": _pony, "braid": _braid, "bun": _bun, "messy": _messy_bun, "puff": _puff}[T["type"]](ch, F, st, o, rng, T, c, out, x, y, uv, r_t, L, side, N, h)
    P = np.concatenate([A, B[:, 1:]], 1)
    K.smooth(P, 2, .5)
    K.push_out(P, np.full(N, .0004), *F.grids, 2, 1)
    total = la + lb
    H = E.finish(P, total, r, np.zeros(N, int) + j, np.zeros(N, int), np.full(N, side), np.clip(q, 0, 1), st, o, rng, F)
    H.lock = E.locks(h, np.zeros(N), 1.4, .4, 7, first)[1]
    H.meta["ties"] = [dict(at=c, axis=out, r=r_t, kind="tie")] + bands
    H.meta["chains"] = [chain] if chain is not None else []
    H.meta["tubes"] = [T["_tube"]] if "_tube" in T else []
    H.meta["tube"] = np.zeros(N, int) if "_tube" in T else np.full(N, -1)
    H.meta["from"] = M1 - 1  # the tail starts at this point of every strand
    return H


TAILS_DEFAULT = dict(type="pony", len=300, spread=1.0, curl=None, drape=None)


def _drape(ch, F, T, side, c):
    """Which way a hanging tail goes at the shoulder."""
    k = F.size
    want = T.get("drape")
    if want is None:
        return None
    cy = c[1]
    neck = F.back(np.array([[0, 2.0, 3.0]]))[0]
    if want == "front":
        tx, tz = side * .072 * k + neck[0], neck[2] + .075 * k
    else:
        tx, tz = side * .03 * k + neck[0], neck[2] - .10 * k

    def pull(p, s):
        a = sstep(.02, .10, s) * .9
        d = np.array([tx - p[0], 0, tz - p[2]])
        return a * np.clip(d / .05, -1.3, 1.3)

    return pull


def _pony(ch, F, st, o, rng, T, c, out, x, y, uv, r_t, L, side, N, h):
    n = 72
    vol = 1 + .45 * o["volume"]
    body = lambda s: r_t * (1 + T["spread"] * vol * sstep(0, .07, s) - .35 * sstep(.4, 1.0, s / L))
    C = line(F, c, out, L * 1.10, 120, T.get("bend", .038) * (1 + .5 * o["volume"]), lambda s: .75 * body(s), o["gravity"], _drape(ch, F, T, side, c))
    path = Path(C, y)
    s = np.linspace(0, path.len, n)[None].repeat(N, 0)
    uv2 = np.stack([uv @ [0, 1.0], uv @ [1.0, 0]], 1)
    B = tube(path, s, uv2, body(s[0])[None] * (1 + .25 * S.vnoise(np.c_[uv2 * 2, np.zeros(N)], .8, 3)[:, None] * sstep(0, .08, s)), twist=T.get("twist", .4), flat=.86)
    ds = path.len / (n - 1)
    key = np.c_[uv2 * r_t * 1.6, np.zeros(N)]
    w = o["wave"]
    g, cu = bundle_clump(B, ds, key, .0085, .72 * o["clump"], rng, .50, .7)
    if w:
        _tail_curl(B, ds, g, cu, w, rng, y)
    bundle_clump(B, ds, key, .0034, .70 * o["clump"], rng, .40, .6)
    _tail_frizz(B, ds, o, rng)
    if T.get("bubbles"):
        B, bands = _bubbles(B, path, s[0], r_t, T["bubbles"], L)
    else:
        bands = []
    lb = L * (1 + .10 * (rng.random(len(cu))[g] - .6)) * (1 - .24 * rng.random(N) ** 2)
    if w:
        lb = lb * np.sqrt(1 + (2 * np.pi * w["r"] / w["wl"]) ** 2 * .4)
    return B, lb, path.C[:: 15], bands


def _tail_curl(B, ds, g, cu, w, rng, y):
    m = len(cu)
    u = rng.random((m, 5))
    C = B[cu].astype(np.float64)
    T, Nn, Bn = (np.empty_like(C) for _ in range(3))
    K.frames(C, np.tile(np.asarray(y, float), (m, 1)), T, Nn, Bn)
    KO = B.shape[1] + 12
    O = np.zeros((m, KO, 3))
    one = np.ones(m)
    near = w.get("nest", .5)
    K.spiral(np.full(m, ds), KO, w["r"] * .001 * (.7 + .6 * u[:, 1]), w["wl"] * .001 * (.8 + .4 * u[:, 2]), 2 * np.pi * (near * .25 * u[:, 0] + (1 - near) * u[:, 0]), one if w.get("mirror", True) else np.where(u[:, 3] < .5, 1.0, -1.0), w.get("flat", 1) * one, .02 * one, .09 * one, 0 * one, Nn, Bn, O)
    K.add_offsets(B, np.full(len(B), ds), g, O, np.full(m, ds), .85 + .3 * rng.random(len(B)), .04 * w["wl"] * .001 * rng.normal(size=len(B)).clip(-2, 2))


def _tail_frizz(B, ds, o, rng, k=1.0):
    N = len(B)
    fly = rng.random(N) < o["fly"] * .8
    amp = o["frizz"] * .001 * (.3 + 1.4 * rng.random(N) ** 2) * k + np.where(fly, .002 + .007 * rng.random(N), 0)
    K.frizz(B, np.full(N, ds), amp, np.where(fly, .05 + .05 * rng.random(N), .018 + .03 * rng.random(N)), .05, 15)


def _bubbles(B, path, s, r_t, gap, L):
    """Elastics down the tail with round bulges between them."""
    gap = gap * .001
    C = path.at(s)[0]
    d = B - C[None]
    ph = np.clip(s / gap, 0, None)
    k = np.where(s < L * .93, .42 + .95 * np.abs(np.sin(np.pi * ph)) ** .7, 1.0)
    B = (C[None] + d * k[None, :, None]).astype(np.float32)
    bands = []
    for j in range(1, int(L * .93 / gap) + 1):
        q, _, _, t = path.at(np.array([j * gap]))
        bands.append(dict(at=q[0], axis=t[0], r=r_t * .8, kind="band"))
    return B, bands


def _braid(ch, F, st, o, rng, T, c, out, x, y, uv, r_t, L, side, N, h):
    """Three strands that cross over each other, closed by a band, with a free brush at the end."""
    n = max(int(L / .0028), 60)
    loose = T.get("loose_braid", 0) + .5 * o["messy"]
    wid = r_t * T.get("width", 1.02) * (1 + .35 * loose)
    wl = wid * T.get("pitch", 4.9)
    C = line(F, c, out, L * 1.02, 140, T.get("bend", .036), lambda s: wid * 1.25, 1.0, _drape(ch, F, T, side, c))
    path = Path(C, y)
    pc, _ = np.zeros(3), 0
    dist, gn = F.sdf(path.C)
    path.upright(nrm(gn + 1e-3 * path.N))  # the flat side faces away from the body
    s = np.linspace(0, path.len, n)
    k3 = np.floor((np.arctan2(uv[:, 1], uv[:, 0]) + np.pi) / (2 * np.pi) * 3).astype(int).clip(0, 2)
    end = path.len - T.get("brush", 45) * .001
    prof = 1 - T.get("taper", .42) * s / path.len
    env = sstep(0, .028, s)
    close = 1 - np.exp(-((s - end) / .008) ** 2) * .55  # pulled together by the band
    fan = np.where(s > end, .45 + .75 * sstep(end, end + .035, s), 1.0)
    B = np.empty((N, n, 3), np.float32)
    after = sstep(end - .004, end + .010, s)
    for k in range(3):
        m = k3 == k
        db, dn = braid_section(s, k, wid, wl, 3, .50)
        uvk = disc(m.sum(), rng)
        rad = wid * .74 * prof * close * fan
        wob = 1 + (.06 + .25 * loose) * S.vnoise(np.c_[s * 60, np.full(n, k * 7.0), np.zeros(n)], 1.0, 9)
        B[m] = tube(path, np.broadcast_to(s, (m.sum(), n)), uvk, rad * wob, twist=.55 / wl, flat=.92, dn=dn * prof * env * (1 - after) * close, db=db * prof * env * (1 - after) * close)
    ds = path.len / (n - 1)
    q = np.c_[uv * r_t * 1.2, k3 * .05]
    bundle_clump(B, ds, q, .0030, .30, rng, .70, .4)
    _tail_frizz(B, ds, o, rng, .8 + loose)
    lb = path.len * np.where(rng.random(N) < .10, .55 + .45 * rng.random(N), 1 - .10 * rng.random(N) ** 2)
    q0, _, _, t = path.at(np.array([end]))
    strands = []  # the three of them for the game tiers
    way = np.interp(path.s, s, prof * env * (1 - after) * close)
    for k in range(3):
        db, dn = braid_section(path.s, k, wid, wl, 3, .50)
        strands.append(dict(C=path.C + (dn * way)[:, None] * path.N + (db * way)[:, None] * path.B, N=path.N, r=wid * .70 * np.interp(path.s, s, prof * close * fan)))
    T["_tube"] = dict(C=path.C, N=path.N, r=wid * 1.22 * np.interp(path.s, s, prof * close * np.where(s > end, .75, 1)), kind="braid", flat=.72, wl=wl, strands=strands)
    return B, lb, path.C[::18], [dict(at=q0[0], axis=t[0], r=wid * .74 * float(prof[-1]) * .8, kind="band")]


def _bun(ch, F, st, o, rng, T, c, out, x, y, uv, r_t, L, side, N, h):
    """The tail wound around itself into a round knot."""
    n = 110
    turns = T.get("turns", 2.2)
    ring = r_t * T.get("ring", 1.45) * (1 + .22 * o["volume"])
    t = np.linspace(0, 1, n)
    a = 2 * np.pi * turns * t + T.get("start", .4)
    R = ring * sstep(0, .10, t) * (1 - .35 * t) * (1 + .06 * np.sin(5 * a))
    rise = r_t * (.20 + T.get("flat", 1.0) * (.85 * sstep(0, .12, t) + .95 * t))
    C = c + out * rise[:, None] + (R * np.cos(a))[:, None] * x + (R * np.sin(a) * T.get("oval", 1.0))[:, None] * y
    path = Path(C, out)
    s = np.linspace(0, path.len, n)
    rad = r_t * (1 + .28 * sstep(0, .1, t) - .52 * sstep(.55, 1, t))
    uv2 = np.stack([uv @ [0, 1.0], uv @ [1.0, 0]], 1)
    B = tube(path, np.broadcast_to(s, (N, n)), uv2, rad * (1 + .10 * S.vnoise(np.c_[uv2 * 2, np.zeros(N)], .9, 4)[:, None]), twist=T.get("twist", 14.0), flat=.95)
    ds = path.len / (n - 1)
    bundle_clump(B, ds, np.c_[uv2 * r_t * 1.5, np.zeros(N)], .0042, .55, rng, .60, .4)
    _tail_frizz(B, ds, o, rng, .9 + 2 * o["messy"])
    ends = path.len * np.where(rng.random(N) < .12 + .3 * o["messy"], .35 + .6 * rng.random(N), 1.0 - .12 * rng.random(N))
    if o["tier"] > 1:
        T["_tube"] = dict(C=path.C, N=path.N, r=rad * 1.04, kind="bun", flat=.95, turns=turns)  # the game tiers build the rope itself
    return B, ends, None, []


def _messy_bun(ch, F, st, o, rng, T, c, out, x, y, uv, r_t, L, side, N, h):
    """Several loops thrown over each other, ends sticking out."""
    n = 110
    m = T.get("loops", 7)
    g = cKDTree(disc(m, rng) * .8).query(uv)[1]
    B = np.empty((N, n, 3), np.float32)
    lens = np.empty(N)
    t = np.linspace(0, 1, n)
    size = r_t * T.get("ring", 1.75) * (1 + .22 * o["volume"])
    for j in range(m):
        w = g == j
        if not w.any():
            continue
        u = rng.random(8)
        a0 = 2 * np.pi * (j / m + .1 * u[0])
        turns = 1.15 + .9 * u[1]
        a = a0 + 2 * np.pi * turns * t * (1 if u[2] < .7 else -1)
        tilt = (u[3] - .5) * 1.3
        R = size * (.62 + .55 * u[4]) * sstep(0, .14, t) * (1 - .25 * t) * (1 + .16 * np.sin(3 * a + 6 * u[5]))
        hgt = size * (.25 + .95 * sstep(0, .2, t) * (.45 + .7 * u[6]) + .42 * np.sin(a - a0 + 6 * u[7]) * tilt)
        C = c + out * hgt[:, None] + (R * np.cos(a))[:, None] * x + (R * np.sin(a))[:, None] * y
        path = Path(C, out)
        s = np.linspace(0, path.len, n)
        rr = r_t * (.58 + .16 * u[1]) * (1 - .35 * sstep(.6, 1, t))
        B[w] = tube(path, np.broadcast_to(s, (w.sum(), n)), disc(w.sum(), rng), rr, twist=9, flat=.55 + .3 * u[2])
        lens[w] = path.len
    ds = float(lens.mean()) / (n - 1)
    bundle_clump(B, ds, np.c_[uv * r_t * 1.5, g * .05], .0040, .55, rng, .5, .4)
    _tail_frizz(B, ds, dict(o, fly=o["fly"] * 1.8, frizz=o["frizz"] + .5), rng, 1.6)
    return B, lens * np.where(rng.random(N) < .30, .45 + .5 * rng.random(N), 1.0), None, []


def _puff(ch, F, st, o, rng, T, c, out, x, y, uv, r_t, L, side, N, h):
    """Coily hair that bursts out of the tie into a round cloud."""
    n = 84
    w = o["wave"] or dict(r=2.2, wl=5.0)
    rr, wl = w["r"] * .001, w["wl"] * .001
    big = T.get("ball", 62) * .001 * (1 + .3 * o["volume"]) * o["length"] ** .6
    d = rng.normal(size=(N, 3))
    d = nrm(d + .55 * out + 1.15 * (uv[:, :1] * x + uv[:, 1:] * y))
    c1 = c + out * big * .50
    # where the ray from the tie leaves the ball
    b = (c - c1) @ out
    oc = c - c1
    q = np.einsum("nd,d->n", d, oc)
    reach = -q + np.sqrt(np.maximum(q ** 2 - (oc @ oc - big ** 2), 0))
    reach = reach * (1 - .10 * rng.random(N) ** 2 + .05 * S.vnoise(d * 3, .8, 8))
    t = np.linspace(0, 1, n)[None, :, None]
    slot = c + r_t * (uv[:, :1] * x + uv[:, 1:] * y)
    bend = nrm(d + .55 * out)
    B = slot[:, None] + reach[:, None, None] * (t * d[:, None] * .80 + (t ** .7) * bend[:, None] * .20)
    B = B.astype(np.float32)
    ds = reach / (n - 1)
    K.frizz(B, ds, np.full(N, .0042), np.full(N, .012), .02, 3)
    key = d * big * .8
    m = int(np.clip(4 * np.pi * (big * .8) ** 2 / .0034 ** 2, 50, 9000))
    cu = rng.choice(N, min(m, N), replace=False)
    g = cKDTree(key[cu]).query(key, workers=4)[1]
    a = np.full(N, .62)
    a[cu] = 0
    K.clump(B, ds, g, B[cu].copy(), ds[cu], a, .7, 0.0, reach, np.full(N, .3), 0)
    M = len(cu)
    C = B[cu].astype(np.float64)
    Tt, Nn, Bn = (np.empty_like(C) for _ in range(3))
    K.frames(C, rng.normal(size=(M, 3)), Tt, Nn, Bn)
    KO = n + 16
    O = np.zeros((M, KO, 3))
    v = rng.random((M, 4))
    K.spiral(ds[cu], KO, rr * (.7 + .6 * v[:, 0]), wl * (.75 + .5 * v[:, 1]), 6.28 * v[:, 2], np.where(v[:, 3] < .5, 1.0, -1.0), np.full(M, .95), np.zeros(M), np.full(M, .010), np.zeros(M), Nn, Bn, O)
    K.add_offsets(B, ds, g, O, ds[cu], .85 + .3 * rng.random(N), .08 * wl * rng.normal(size=N).clip(-2, 2))
    seg = np.linalg.norm(np.diff(B, axis=1), axis=2).sum(1)
    return B, seg * (1 - .10 * rng.random(N)), None, []


# ---------------------------------------------------------------- cells: every little section becomes a braid, twist, loc or knot
def cells(ch, F, st, o, rng):
    r = E.pick_roots(ch, F, st, dict(o, cells=True), rng)
    p, n, h, e = r["p"], r["n"], r["h"], r["e"]
    N = len(p)
    ce = st["cell"]
    k = F.size
    first = np.unique(r["unit"], return_index=True)[1]
    first = first[np.argsort(r["rank"][first], kind="stable")]
    first = first[(e[first] > .35 * ce["mm"] * .1) & ~r["fuzz"][first]]
    part = o["part"]
    side = E.part_side(part, h, rng.random(N)) if part else np.where(h[:, 0] > 0, 1.0, -1.0)
    size = ce["mm"] * .1 * 1.35 ** (-ch["hair.density"] * .5 + ch["hair.lock_size"])
    g, ci = E.locks(h, side, size, .10, 55, first)
    cu, cj = np.unique(ci, return_inverse=True)
    m = len(cu)
    U = rng.random((m, 8))
    L = (E.scalp_map(st["len"], h[cu], 3.0) * .001 * o["length"] * (1 + st["lock_var"] * (U[:, 0] * 2 - 1.1))).clip(.02)
    rad = ce["rad"] * .001 * (.88 + .24 * U[:, 1]) * (size / (ce["mm"] * .1)) ** .8 * (1 + .25 * o["volume"])
    kind = ce["type"]
    P0, N0 = p[cu], n[cu]
    baby = r["fuzz"] | ((rng.random(N) < .30 * o["baby"] * (1 - sstep(.05, .8, e))) & (np.abs(r["az"]) < 105))
    M = int(st["march"])
    if kind == "knot":
        C, ds = _knots(F, P0, N0, rad, U, M)
        L = ds * (M - 1)
    else:
        s2 = dict(st)
        grid = E.comb_grid(st["flow"], st.get("comb"), 0)[None]
        Q = np.zeros((m, len(K.COL)))
        put = lambda a, v: Q.__setitem__((slice(None), K.COL[a]), v)
        sd = side[cu]
        fr = h[cu, 2] + 1.6 * (U[:, 2] - .5) > 4.2 - 7 * (o["front_share"] - .5)
        c = F.back(np.array([[0, 12.8, 4.0]]))[0]
        sg = np.where(np.abs(h[cu, 0]) < .8, sd, np.sign(h[cu, 0]))
        rs = np.radians(E.scalp_map({a: v[0] for a, v in st["rise"].items()}, h[cu])) * (1 + .4 * o["volume"])
        rt = np.radians(E.scalp_map({a: v[1] for a, v in st["rise"].items()}, h[cu])) * (1 + .4 * o["volume"])
        gr = st["grav"]
        for a, v in dict(L=L, side=sd, u=np.clip(.55 * sstep(-6, 9, h[cu, 1] - 12.8) + .45 * U[:, 3], 0, 1), r0=rs, r1=rt, rl=st["rise_len"] * .001, grav=gr[0] * o["gravity"], g0=gr[1] * .001, g1=gr[2] * .001, hold=st["hold"] * .001, floor=st["floor"], stiff=st["stiff"] * .001, layer=st["layer"],
                         lmax=st["lmax"] * .001, clear=rad * 1.05, fb=np.where(fr, 1.0, -1.0), ww=np.where(L > .13, st.get("steer", .5), 0), wx=c[0] + np.where(fr, sg * (.055 + .05 * U[:, 4]), np.clip(h[cu, 0] * .0118, -.085, .085)) * k, wy=c[1] - .225 * k,
                         wz=c[2] + np.where(fr, .062, -.118) * k, amp=st["noise"] * (1 + o["messy"]), nsize=st["nsize"] * .001, seed=U[:, 5] * 30, bow=(U[:, 6] - .5) * st["bow"]).items():
            put(a, v)
        c0 = E._comb_at(grid, np.zeros(m), F, P0, sd)
        t = nrm(c0 - (c0 * N0).sum(1, keepdims=True) * N0)
        C = np.empty((m, M, 3), np.float32)
        K.march(P0, t * np.cos(rs)[:, None] + N0 * np.sin(rs)[:, None], Q, M, grid, E.GO, E.GI, F.A, *F.grids, .004, C)
        K.smooth(C, 3, .5)
        ds = L / (M - 1)
        w = o["wave"]
        if w:
            Tt, Nn, Bn = (np.empty((m, M, 3)) for _ in range(3))
            K.frames(C.astype(np.float64), N0, Tt, Nn, Bn)
            O = np.zeros((m, M, 3))
            one = np.ones(m)
            K.spiral(ds, M, w["r"] * .001 * (.6 + .8 * U[:, 7]), w["wl"] * .001 * (.8 + .4 * U[:, 1]), 6.28 * U[:, 2], np.where(U[:, 3] < .5, 1.0, -1.0), w.get("flat", 1) * one, .02 * one, .05 * one, 0 * one, Nn, Bn, O)
            C = (C + O).astype(np.float32)
    C = C.astype(np.float64)
    Tt, Nn, Bn = (np.empty_like(C) for _ in range(3))
    K.frames(C, nrm(np.cross(N0, [0, 1.0, .1]) + 1e-4), Tt, Nn, Bn)
    main = ~baby
    idx = np.nonzero(main)[0]
    q = cj[idx]
    s = np.linspace(0, 1, M)[None] * L[q][:, None]
    uv = disc(len(idx), rng)
    R0 = rad[q][:, None]
    tip = L[q][:, None]
    round_ = np.sqrt(np.clip(1 - np.clip((s - tip + 1.4 * R0) / (1.4 * R0), 0, 1) ** 2, .02, 1)) if kind in ("loc",) else 1 - .45 * sstep(.55, 1, s / tip)
    if kind in ("braid", "twist"):
        ns = 3 if kind == "braid" else 2
        k3 = rng.integers(0, ns, len(idx))
        wid = R0 * (.98 if ns == 3 else .62)
        db, dn = braid_section(s + 6.28 * U[q, 5][:, None] * .003, k3[:, None], wid * round_, R0 * (4.8 if ns == 3 else 5.4), ns)
        ro = R0 * (.72 if ns == 3 else .66) * round_
        tw = .55 / (R0 * 4.8)
        end = tip - .012
        ro = ro * np.where(s > end, .8, 1.0)
    else:
        db = dn = 0.0
        lump = 1 + .13 * S.vnoise(np.c_[s.ravel() * 90, np.repeat(q * 3.7, M), np.zeros(s.size)], 1.0, 9).reshape(s.shape)
        ro = R0 * round_ * lump
        tw = 70.0 if kind == "loc" else 25.0
    a = 6.283 * tw * s
    ca, sa = np.cos(a), np.sin(a)
    x = (uv[:, :1] * ca - uv[:, 1:] * sa) * ro + dn
    y = (uv[:, :1] * sa + uv[:, 1:] * ca) * ro + db
    B = C[q] + x[..., None] * Nn[q] + y[..., None] * Bn[q]
    if kind == "loc":
        B = B + np.cumsum(rng.normal(0, 1, B.shape), 1) * .00013 * np.sqrt(40 / M)
    w = sstep(0, 1, s / (np.linalg.norm(p[idx] - P0[q], axis=1)[:, None] * 1.5 + .004))[..., None]
    own = p[idx][:, None] + (C[q] - C[q][:, :1])
    B = (own * (1 - w) + B * w).astype(np.float32)
    dsi = ds[q]
    f = rng.random(len(idx)) < st.get("fuzzy", .05) + .10 * ch["hair.frizz"]
    K.frizz(B, dsi, .00030 + np.where(f, .0006 + .0036 * rng.random(len(idx)), 0) * (.5 + 1.5 * ch["hair.frizz"]), .006 + .012 * rng.random(len(idx)), .012, 4)
    K.push_out(B, np.full(len(idx), .0003), *F.grids, 2, 1)
    sub = {a: v[idx] for a, v in r.items()}
    Ls = L[q] * np.where(rng.random(len(idx)) < .12, .3 + .7 * rng.random(len(idx)), 1.0) * 1.35
    H = E.finish(B, Ls, sub, q, np.zeros(len(idx), int), side[idx], np.full(len(idx), .5), st, o, rng)
    H.meta["tubes"] = [dict(C=C[i], N=Nn[i], r=np.full(M, rad[i] * (1.18 if kind != "loc" else 1.02)) * (1 - .35 * sstep(.6, 1, np.linspace(0, 1, M)) if kind != "loc" else 1), kind=kind, flat=.80 if kind == "braid" else 1.0, wl=rad[i] * 4.8) for i in range(m)]
    H.meta["tube"] = q.astype(int)
    long_ = np.argsort(-L)[: min(40, m)]
    H.meta["chains"] = [C[i][:: max(M // 7, 1)] for i in long_[:: max(len(long_) // 14, 1)]] if L.max() > .14 else []
    if st.get("beads"):
        H.meta["ties"] = [dict(at=C[i, int(M * .93) - 1 - b * 3], axis=Tt[i, int(M * .93) - 1], r=float(rad[i]) * 1.15, kind="bead") for i in range(m) if U[i, 6] < .5 for b in range(2)]
    if baby.any():
        parts = [H, _babies(ch, F, st, o, rng, {a: v[baby] for a, v in r.items()})]
        H = merge(parts)
    return H


def _babies(ch, F, st, o, rng, r):
    s2 = copy.deepcopy(E_STYLE("shoulder_layers"))
    s2.update(points=st["points"], part=None, flow=st.get("baby_flow", "back"), clumps=[(3, .5, .7, .6, .3)], wave=None)
    o2 = dict(o, fade=None, hem_drop=0, max_len=.022, part=None, wave=dict(r=1.5, wl=9, flat=.8, start=2, ramp=8, nest=0, mirror=False) if ch.ancestry[3] > .4 else None, fringe={})
    return E.free(ch, F, s2, o2, rng, r, small=np.ones(len(r["p"]), bool))


def _knots(F, P0, N0, rad, U, M):
    """Bantu knots: each section twisted and wound into a small standing coil."""
    m = len(P0)
    t = np.linspace(0, 1, M)[None]
    turns = 3.4
    a = 2 * np.pi * turns * t + 6.28 * U[:, :1]
    x = nrm(np.cross(N0, [.1, 1.0, .2]))
    y = np.cross(N0, x)
    R = rad[:, None] * (1.75 * sstep(0, .10, t) * (1 - .80 * t ** 1.3) + .02)
    z = rad[:, None] * (.55 + 3.7 * t ** 1.15)
    C = P0[:, None] + (R * np.cos(a))[..., None] * x[:, None] + (R * np.sin(a))[..., None] * y[:, None] + z[..., None] * N0[:, None]
    L = np.linalg.norm(np.diff(C, axis=1), axis=2).sum(1)
    out = np.empty(C.shape, np.float32)
    K.resample(C.astype(np.float64), L * .9999, M, out, 1.0)
    return out, L / (M - 1)


# ---------------------------------------------------------------- rows: cornrows and the crown braid
def _curve_on_scalp(F, uv):
    """Chart points (cm) -> points and normals on this head."""
    r = np.linalg.norm(uv, axis=1) / S.CHART_R
    f = np.arctan2(uv[:, 0], uv[:, 1])
    d = np.cos(r)[:, None] * S.POLE + np.sin(r)[:, None] * (np.sin(f)[:, None] * np.array([1.0, 0, 0]) + np.cos(f)[:, None] * S.FRONT)
    tri, bary, _ = S.on_template(S.cast(S.CENTRE + d * 9))
    return np.einsum("nk,nkd->nd", bary, F.V[tri]), nrm(np.einsum("nk,nkd->nd", bary, F.N[tri]))


def row_curves(st, o, line_uv, rng):
    """Chart curves of the rows, each running the way it is braided."""
    ro = st["row"]
    out = []
    if ro["type"] == "back":
        m = int(round(ro["n"] * 1.3 ** ro.get("dens", 0)))
        for j in range(m):
            x = (j - (m - 1) / 2) / ((m - 1) / 2) * ro.get("half", 7.6)
            v = np.linspace(13.5, -15.5 if abs(x) < 5 else -14, 140)
            u = x * (1 - .20 * sstep(4, 13, v)) * (1 - .42 * sstep(-6, -16, v)) + ro.get("curve", 0) * np.sin((v + 14) / 27 * np.pi) * np.sign(x)
            if ro.get("zigzag"):
                u = u + ro["zigzag"] * np.sin(v * 1.6)
            c = np.stack([u, v], 1)
            ins = S.inside_distance(line_uv, c) > ro.get("inset", .25)
            if ins.sum() > 12:
                i0, i1 = np.nonzero(ins)[0][[0, -1]]
                out.append(c[i0:i1 + 1])
    else:  # a ring around the head
        a = np.linspace(-np.pi * .995, np.pi * .995, 260)  # both ends meet at the nape, or the hair parts there and shows a bare strip
        rad = np.interp(np.abs(a), [0, .8, 1.6, 2.4, np.pi], ro["r"])
        out.append(np.stack([rad * np.sin(a), rad * np.cos(a)], 1))
    return out


def rows(ch, F, st, o, rng):
    r = E.pick_roots(ch, F, st, dict(o, cells=True), rng)
    p, n, h, e = r["p"], r["n"], r["h"], r["e"]
    N = len(p)
    ro = st["row"]
    pl = FD.pool("scalp")
    uvp = pl.uv[r["unit"]]
    curves = row_curves(st, o, FD.hairline(rng=ch.rng("hairline"), lopsided=o["lopsided"], **o["line"]), rng)
    pts = np.concatenate(curves)
    cid = np.repeat(np.arange(len(curves)), [len(c) for c in curves])
    pos = np.concatenate([np.arange(len(c)) for c in curves])
    d, j = cKDTree(pts).query(uvp, workers=4)
    row = cid[j]
    ends = np.array([len(c) - 1 for c in curves])
    wid = ro["wid"] * .001 * (1 + .2 * o["volume"])
    U = rng.random((N, 5))
    baby = r["fuzz"] | ((U[:, 0] < .35 * o["baby"] * (1 - sstep(.05, .8, e))) & (np.abs(r["az"]) < 105))
    if ro["type"] == "back":  # clean partings between the rows
        gap = np.concatenate([np.full(len(c), .5) for c in curves])
        two = cKDTree(pts).query(uvp, k=24, workers=4)
        other = np.where(cid[two[1]] != row[:, None], two[0], 1e9).min(1)
        close = (other - d < .10 + .05 * S.vnoise(h, .5, 4)) & (other < 1e8)
        keep = ~close
    else:
        keep = np.ones(N, bool)
    wl = wid * ro.get("pitch", 3.9)
    M1, M2 = 14 if ro["type"] == "back" else 26, int(st["march"])
    B = np.zeros((N, M1 + M2 - 1, 3), np.float32)
    total = np.zeros(N)
    chains = []
    ties = []
    hang = st["len"]["all"] * .001 * o["length"]
    tubes, tid = [], np.full(N, -1)
    for c in range(len(curves)):
        C, Nc = _curve_on_scalp(F, curves[c])
        for _ in range(3):
            C[1:-1] += .5 * (.5 * (C[:-2] + C[2:]) - C[1:-1])
        prof = sstep(0, .03, np.linspace(0, 1, len(C)) * .3 + .01)[:, None]
        C = C + Nc * wid * ro.get("lift", .62)
        on = np.linalg.norm(np.diff(C, axis=0), axis=1).sum()
        if ro["type"] == "back" and hang > .02:
            tail = line(F, C[-1], C[-1] - C[-4], hang, 80, .02, wid * 1.1, 1.0)
            gn = nrm(F.sdf(tail)[1])
            C, Nc = np.concatenate([C, tail[1:]]), np.concatenate([Nc, gn[1:]])
            chains.append(tail[::13])
        path = Path(C, Nc[0]).upright(Nc)
        m = np.nonzero((row == c) & keep & ~baby)[0]
        if not len(m):
            continue
        along = pos[j[m]] / max(ends[c], 1) * on
        gs = np.interp(path.s, [0, .035], [.62, 1.0]) * (1 - .40 * sstep(on, path.len + 1e-6, path.s) if path.len > on + .01 else 1.0) if ro["type"] == "back" else (1 - .3 * sstep(path.len - .05, path.len, path.s)) * np.interp(path.s, [0, .05], [.55, 1])
        tid[m] = len(tubes)
        tubes.append(dict(C=path.C, N=path.N, r=wid * 1.30 * gs, kind="braid", flat=.62, wl=wl, scalp=on))
        if ro["type"] != "back":  # the crown braid is thick enough for real strands at the game tiers
            sec = [braid_section(path.s, k, wid * gs, wl, 3, .42) for k in range(3)]
            tubes[-1]["strands"] = [dict(C=path.C + dn_[:, None] * path.N + db_[:, None] * path.B, N=path.N, r=wid * .70 * gs) for db_, dn_ in sec]
        t0 = np.clip(along + (.006 + .012 * U[m, 1]) * (1 if ro["type"] == "back" else 2.2), 0, path.len * .97)
        k3 = rng.integers(0, 3, len(m))
        long_ = np.minimum(path.len - t0, (ro.get("travel", 400) * .001) * (.5 + .8 * U[m, 2]))
        s = t0[:, None] + np.linspace(0, 1, M2)[None] * long_[:, None]
        grow = np.interp(s, [0, .035], [.62, 1.0]) * (1 - .40 * sstep(on, path.len + 1e-6, s) if path.len > on + .01 else 1.0)
        if ro["type"] != "back":
            grow = grow * (1 - .3 * sstep(path.len - .05, path.len, s)) * np.interp(s, [0, .05], [.55, 1])
        db, dn = braid_section(s, k3[:, None], wid * grow, wl, 3, .42)
        uv = disc(len(m), rng)
        Bt = tube(path, s, uv, wid * .74 * grow, twist=.55 / wl, flat=1.0, dn=dn, db=db)
        A = np.empty((len(m), M1, 3), np.float32)
        la = np.empty(len(m))
        go = nrm(Bt[:, 0] - p[m])
        K.gather(p[m], nrm(n[m] * .5 + go), Bt[:, 0].astype(np.float64), .0012, U[m, 3], .02, .0016 if ro["type"] == "back" else .004, .0005, np.full(len(m), .25), np.zeros(len(m)), M1, F.A, *F.grids, A, la)
        w = (np.linspace(0, 1, M1) ** 3)[None, :, None]
        A = A + w * (Bt[:, 0] - A[:, -1])[:, None]
        B[m, :M1] = A
        B[m, M1:] = Bt[:, 1:]
        total[m] = la + np.linalg.norm(np.diff(Bt, axis=1), axis=2).sum(1)
        if path.len > on + .02:
            q0, _, _, tt = path.at(np.array([path.len - .010]))
            ties.append(dict(at=q0[0], axis=tt[0], r=wid * .62, kind="band"))
    m = np.nonzero(keep & ~baby)[0]
    B = B[m]
    K.smooth(B, 1, .5)
    dsm = np.full(len(m), .15 / M2)
    f = rng.random(len(m)) < .04 + .10 * ch["hair.frizz"]
    K.frizz(B, dsm, .00022 + np.where(f, .0005 + .0025 * rng.random(len(m)), 0) * (.4 + 1.8 * ch["hair.frizz"]), np.full(len(m), .012), .01, 6)
    K.push_out(B, np.full(len(m), .0003), *F.grids, 2, 1)
    H = E.finish(B, np.maximum(total[m], .004), {a: v[m] for a, v in r.items()}, row[m], np.zeros(len(m), int), np.sign(h[m, 0]) + (h[m, 0] == 0), np.full(len(m), .5), st, o, rng, F)
    H.meta["chains"], H.meta["ties"], H.meta["tubes"], H.meta["tube"], H.meta["from"] = chains[::2], ties, tubes, tid[m], M1 - 1
    if baby.any():
        H = merge([H, _babies(ch, F, dict(st, baby_flow="back"), o, rng, {a: v[baby] for a, v in r.items()})])
    return H
