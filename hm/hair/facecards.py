"""Eyebrows, eyelashes and beard as textured cards (tiers 2 to 4), drawn from the very same hairs that tier 1 shows."""
from __future__ import annotations

import types

import numpy as np
from scipy.spatial import cKDTree

from .. import geom, model, tiers
from . import atlas as AT
from . import cards as CA
from . import facial as X
from . import field as FD
from . import masks as MK
from . import options as O
from . import space as S

sstep, nrm = S.sstep, S.nrm




def _umber(sigma):
    """The brown of a few hairs on skin: less green and yellow than the same melanin in a thick lock."""
    v = .8 * np.exp(-4.756 * np.sqrt(np.maximum(sigma, 0)))
    v = np.array([v[0], v[1] - .20 * max(v[1] - v[2], 0), v[2] + .10 * max(v[0] - v[2], 0)])
    return (np.log(np.clip(v / .8, 1e-6, 1)) / 4.756) ** 2


BEARD_MASS = .77  # a card of a long beard against its strands (beard_tones takes them at 1.3 times the colour of the head): the beard matches the hair of the head


def tones(ch):
    """A card has the colour of a mass of hair, tier 1 shows single hairs that let light through: factors measured on pictures of both."""
    t = dict(brows=X.brow_tones(ch), lashes=X.lash_tones(ch), beard=X.beard_tones(ch))
    d = X.get(ch, "beard")
    long_ = 0.0 if d is None else float(sstep(.008, .030, np.percentile(d["L"], 75)))  # hair on hair, no longer hair on skin
    for k, f in (("brows", .62), ("beard", .66)):
        thick = np.asarray(t[k]["sigma"], float)
        if X._is_natural(ch, k) and not (k == "brows" and X.FS.BROWS[O.brow_id(ch)]["melanin"] < .5):
            t[k]["sigma"] = _umber(np.asarray(O.tones(ch, k)["sigma"], float) * f)
            if k == "brows":  # the darkest brows still are single hairs with skin between them: jet black they are glued on felt
                t[k]["sigma"] = np.minimum(t[k]["sigma"], np.array([.62, .88, 1.35]))
            if k == "beard":
                t[k]["sigma"] = t[k]["sigma"] * (1 - long_) + thick * BEARD_MASS * long_
        g = t[k]["grey"]
        if k == "brows":  # a neutral grey beside pink or brown skin looks green: grey brows are a warm grey
            t[k] |= dict(white=np.array([.0185, .0335, .060]))
        if k == "beard" and long_ < .5 and g > .74:  # a stubble of old men still has dark hairs in it, or it is flour
            g = t[k]["grey"] = .74
        if g > .92:  # nearly white: the picture's own white is that of long grey hair, too dull for a white beard
            t[k] |= dict(sigma=np.array([.0090, .0104, .0130] if k == "beard" else [.0135, .0250, .0450]) * (1 + 5 * (1 - g)), grey=0.0, var=.95)
        if k == "beard" and long_ < .9:  # white stubble is glassy and as wide as a pore: on skin it reads as a silver shade, painted white it is a sprinkle of salt
            f_ = 1 + .7 * (1 - long_)  # the hairs differ in brightness (atlas._paint): a few are bright, most a dull silver
            t[k] |= dict(white=np.array([.0190, .0239, .0287]) * f_, own=.95 * (1 - long_))
            if g > .92:
                t[k]["sigma"] = t[k]["sigma"] * f_
    t["lashes"]["sigma"] = np.asarray(t["lashes"]["sigma"], float) * .55
    return t


def build(ch, body, at, tier, out):
    """Adds the meshes to out["meshes"] and returns how many triangles they take."""
    out["slots"] = list(range(16))
    n = brows(ch, body, at, tier, out) + lashes(ch, body, at, tier, out)
    return n + beard(ch, body, at, tier, out)


def _stick(ch, points):
    """Like tiers.stick, on the search tree of this face that is already there."""
    surf = CA.BL.body(ch, False).surf
    tri, bary, _, _ = surf.closest(np.asarray(points, np.float64))
    return geom.transfer_matrix(tri, bary, surf.T, model.base().nv).tocsr().astype(np.float32)


def _finish(out, name, B, bind):
    out["meshes"][name] = B.arrays() + (bind,)
    return B.tris()


def _dice(ch, name, n):
    r = ch.rng("cards", name)
    return r.random(n), r.random(n)


# ---------------------------------------------------------------- small cards with a few hairs each
def tufts(at, rect, tiles, P, R, L, side, group, seg, which, shade, lot, rng, ss, roll=15.0, pad=.00012, like=None):
    """Cards for groups of hairs. P (S, M, 3), side (S, 3): the direction across the card, group (S,): number of the card of every hair.
    A few groups are drawn (or taken from `like`, what an earlier call returned); every card shows the one that resembles it most. Neighbouring
    cards are turned against each other, so no view meets them all edge on. Returns the points (cards, 2, seg + 1, 3), uv, tangents and the drawn groups."""
    M, G = P.shape[1], int(group.max()) + 1
    P = P.astype(np.float64)
    n = np.bincount(group, minlength=G)
    Lc = np.zeros(G)
    np.maximum.at(Lc, group, L)
    Lc *= 1.02
    u = np.linspace(0, 1, 11)
    x = np.clip(u[None] * Lc[group][:, None] / L[:, None] * (M - 1), 0, M - 1)
    i = np.minimum(x.astype(int), M - 2)
    f = (x - i)[..., None]
    Q = np.take_along_axis(P, i[..., None], 1) * (1 - f) + np.take_along_axis(P, i[..., None] + 1, 1) * f
    tip = nrm(P[:, -1] - P[:, -3])
    Q += tip[:, None] * np.maximum(u[None] * Lc[group][:, None] - L[:, None], 0)[..., None]
    w = (L / Lc[group]) ** 2
    ws = np.bincount(group, w, G)
    mean = lambda q: np.stack([np.bincount(group, w * q[..., k].reshape(len(P), -1)[:, j], G) for j in range(q[..., 0].reshape(len(P), -1).shape[1]) for k in range(3)], -1).reshape(G, -1, 3) / ws[:, None, None]
    C = mean(Q)
    T = nrm(np.gradient(C, axis=1))
    A = mean(side[:, None])
    A = nrm(A - (A * T).sum(-1, keepdims=True) * T)
    off = ((Q - C[group]) * A[group]).sum(-1)
    half = np.zeros(G)
    np.maximum.at(half, group, np.abs(off).max(1))
    half = np.maximum(half + pad, .00035)
    if like is None:
        k = min(tiles, G)
        o = np.lexsort((Lc, n))  # few hairs first, short ones first
        rep = o[np.linspace(0, G - 1, 2 * k + 1).astype(int)[1::2]]
        like = dict(n=n[rep], L=Lc[rep], half=half[rep], k=k)
        x0, y0, x1, y1 = rect
        for j, g in enumerate(rep):
            m = np.nonzero(group == g)[0]
            r = (x0 + (x1 - x0) * j / k, y0, x0 + (x1 - x0) * (j + 1) / k, y1)
            s = np.broadcast_to(np.linspace(0, 1, M), (len(m), M)) * (L[m] / Lc[g])[:, None]
            a = .5 + np.stack([np.interp(s[q], u, off[m[q]]) for q in range(len(m))]) / (2 * half[g])
            at.draw(r, a, s, .45 + .5 * np.repeat(shade[m][:, None], M, 1), R[m] / half[g], shade[m], lot[m], s * Lc[g] * 1000, np.broadcast_to(np.linspace(0, 1, M), s.shape), which, blur=8, ss=ss)
    d = np.abs(n[:, None] - like["n"][None]) * .5 + 1.6 * np.abs(np.log(half[:, None] / like["half"][None])) + .8 * np.abs(np.log(Lc[:, None] / like["L"][None])) + .5 * rng.random((G, like["k"]))
    rep = d.argmin(1)
    wide = np.clip(half, .80 * like["half"][rep], 1.25 * like["half"][rep])
    s = np.linspace(0, 1, seg + 1) ** 1.12  # shorter pieces near the root, where a hair bends most
    j = np.minimum((s * 10).astype(int), 9)
    at_ = lambda q: q[:, j] * (1 - (s * 10 - j))[None, :, None] + q[:, j + 1] * (s * 10 - j)[None, :, None]
    c, t, a = at_(C), nrm(at_(T)), nrm(at_(A))
    turn = np.radians(roll) * np.where(np.arange(G) % 2, 1, -1) * (.6 + .8 * rng.random(G))
    turn = np.repeat(turn[:, None], seg + 1, 1)  # the same all along, or the picture would bend with the card
    a = a * np.cos(turn)[..., None] + np.cross(t, a) * np.sin(turn)[..., None]
    V = np.stack([c - a * wide[:, None, None], c + a * wide[:, None, None]], 1)
    x0, y0, x1, y1 = rect
    flip = rng.random(G) < .5
    uv = np.empty(V.shape[:3] + (2,))
    for q in range(like["k"]):
        r = (x0 + (x1 - x0) * q / like["k"], y0, x0 + (x1 - x0) * (q + 1) / like["k"], y1)
        for e in (0, 1):
            m = np.nonzero(rep == q)[0]
            uv[m, e] = at.uv(r, np.where(flip[m], 1 - e, e)[:, None] * np.ones(seg + 1), np.broadcast_to(s, (len(m), seg + 1)))
    return V, uv, t, like


def _runs(n, sizes, rng):
    """Split n neighbours into runs of uneven size: the number of the run for each."""
    k = rng.choice(sizes, n)
    c = np.cumsum(k)
    return np.unique(np.searchsorted(c, np.arange(n), side="right"), return_inverse=True)[1]


# ---------------------------------------------------------------- brows
def brows(ch, body, at, tier, out):
    d = X.get(ch, "brows")
    if d is None:
        return 0
    nx, ny = {2: (18, 4), 3: (12, 3), 4: (8, 2)}[tier]
    F = CA.BL.body(ch)
    b = X.brow_params(ch)
    B, q_all = CA.Parts(), []
    shade, lot = _dice(ch, "brows", len(d["P"]))
    lot = CA.BL.grey_tint(lot, d["h"], X.brow_tones(ch)["grey"], "even")
    # with equal brows one picture serves both sides, and the other place in the texture holds small tufts that stand on top of it
    twin = tier <= 3 and not b["slits"] and not b["join"]
    rng = ch.rng("cards", "brow tufts")
    over = np.zeros(len(lot), bool)
    if twin:
        strong = d["R"][:, 1] * d["L"] ** .5
        t0 = np.abs(d["h"][:, 0])
        over = (rng.random(len(lot)) < np.where(t0 < 1.15, .90, .34)) & (strong > np.quantile(strong, .40)) & (t0 < 4.9)
    from scipy.cluster.vq import kmeans2

    bundle = {}
    for side in (1, -1):
        m = np.nonzero(over & (d["side"] == side))[0]
        if len(m) <= 12:
            over[m] = False
            continue
        t = nrm((d["P"][m, -1] - d["P"][m, 0]).astype(np.float64))
        hh = d["h"][m]
        front = np.abs(hh[:, 0]) < 1.15  # single hairs at the nose, small bundles further out
        key = np.c_[hh[:, :2] * np.where(front, 2.6, 1.0)[:, None], 1.1 * t, .8 * front]
        k = int(front.sum() / {2: 1.7, 3: 3}[tier] + (~front).sum() / {2: 5.0, 3: 9.0}[tier]) + 1
        c, g = kmeans2(key, key[rng.permutation(len(key))[:k]], iter=8, minit="matrix")
        ok = np.linalg.norm(key - c[g], axis=1) < {2: .42, 3: .55}[tier]  # a hair far from its bundle would make a wide card
        over[m[~ok]] = False
        bundle[side] = m[ok], np.unique(g[ok], return_inverse=True)[1], t[ok]
    shift = {}
    for side in (1, -1):
        shift[side] = ch.rng("brow", "shape", side).normal(size=2) * [.05, .07] * b["asym"] / .3
    frame, like = None, None
    for side in (1, -1):
        m = d["side"] == side
        if m.sum() < 5:
            continue
        ln = X.brow_line(b, np.linspace(-.7, 1.25, 80), 1, shift[side])
        mid = lambda v: np.interp(v, ln[:, 0], ln[:, 1])
        if frame is None or not twin:
            m = m & ~over
            P = d["P"][m]
            h = F.h(P.reshape(-1, 3)).reshape(P.shape)
            h = h - h[:, :1] + d["h"][m][:, None]  # `h` knows the head, not this person's brow ridge: the cards of most women lay 4 mm above the painted hairs, a brow twice as thick
            x, y = h[..., 0] * side, h[..., 1]
            x0, x1 = np.percentile(x, .2) - .10, np.percentile(x, 99.8) + .12
            half = float(np.clip(np.percentile(np.abs(y - mid(x)), 99.6) + .08, .35, 2.0))
            gx = np.linspace(x0, x1, 60)
            z = S.on_template(np.stack([np.abs(gx), mid(gx), 14.5 - .055 * gx ** 2], 1))[2][:, 2]
            arc = np.r_[0, np.cumsum(np.hypot(np.diff(gx), np.diff(z)))]
            across = lambda v: np.interp(v, gx, arc / arc[-1])
            n = P.shape[1]
            w = 2 * d["R"][m] / (arc[-1] * .01 * F.size) * {2: 1.05, 3: 1.20, 4: 1.0}[tier]  # hairs thinner than a pixel fade more than they should
            top = np.linspace(.35, .95, n)[None] * (.7 + .3 * shade[m][:, None])
            at.draw(AT.BROW[side], across(x), .5 - (y - mid(x)) / (2 * half), top, w, shade[m], lot[m], np.linspace(0, 1, n)[None] * d["L"][m][:, None] * 1000, np.broadcast_to(np.linspace(0, 1, n), x.shape), 3, blur=10, ss={2: 4, 3: 6, 4: 10}[tier])
            frame = side, x0, x1, half, gx, arc
        drawn, x0, x1, half, gx, arc = frame
        gx = gx + (shift[side] - shift[drawn])[0]
        u = np.linspace(0, 1, nx + 1)
        vx = np.interp(u, arc / arc[-1], gx)
        s = np.linspace(0, 1, ny + 1)
        gridx, grids = np.meshgrid(vx, s, indexing="ij")
        gy = mid(gridx) + (1 - 2 * grids) * half
        _, _, q, _ = X.place(ch, np.stack([gridx.ravel() * side, gy.ravel(), 14.5 - .055 * gridx.ravel() ** 2], 1))
        p, nn, _ = body.closest(q)
        v = p + nn * {2: .00035, 3: .0008, 4: .0012}[tier]
        uv = at.uv(AT.BROW[drawn], np.repeat(u[:, None], ny + 1, 1), grids)
        sh = (nx + 1, ny + 1)
        V = body.seat(v.reshape(sh + (3,)), {2: .0002, 3: .0004, 4: .0006}[tier])
        N = nn.reshape(sh + (3,))
        if side < 0:  # keep the faces looking outward
            V, uv, N = V[::-1], uv[::-1], N[::-1]
            p = p.reshape(sh + (3,))[::-1].reshape(-1, 3)
        B.grid(V[None], uv, N)
        q_all.append(p)
        if side in bundle:
            m, g, t = bundle[side]
            P, L = d["P"][m], d["L"][m].astype(np.float64)
            _, nn, _ = body.closest(P[:, 0])
            seg = {2: 3, 3: 2}[tier]
            V, uv, tt, got = tufts(at, AT.BROW[-1], {2: 11, 3: 7}[tier], P, d["R"][m] * .82, L, np.cross(nn, t), g, seg, 3, shade[m], lot[m], rng, {2: 4, 3: 6}[tier], roll=9, like=like)
            like = like or got
            root = V.mean(1)[:, 0]
            sh = V.shape
            _, vn, _ = body.closest(V.reshape(-1, 3))
            lift = np.broadcast_to(np.linspace({2: .00030, 3: .0007}[tier], {2: .00062, 3: .0011}[tier], seg + 1), sh[:3]).reshape(-1)
            W = body.clear(V.reshape(-1, 3) + vn * .0002, lift)
            B.grid(W.reshape(sh), uv, nrm(vn + .35 * np.repeat(tt[:, None], 2, 1).reshape(-1, 3)))
            q_all.append(np.repeat(root[:, None], 2 * (seg + 1), 1).reshape(-1, 3))
    _outward(B)
    return _finish(out, "brows", B, _stick(ch, np.concatenate(q_all)))


def _outward(B):
    """Turn faces whose winding disagrees with their normals."""
    off = 0
    for V, F, N in zip(B.V, B.F, B.N):
        f = F - off
        fn = np.cross(V[f[:, 1]] - V[f[:, 0]], V[f[:, 2]] - V[f[:, 0]])
        bad = (fn * N[f].mean(1)).sum(1) < 0
        F[bad] = F[bad][:, ::-1]
        off += len(V)


# ---------------------------------------------------------------- lashes
def lashes(ch, body, at, tier, out):
    if tier == 4:
        return lash_strips(ch, body, at, tier, out)
    d = X.get(ch, "lashes")
    if d is None:
        return 0
    import scipy.sparse as sp

    B, bind = CA.Parts(), []
    b = model.base()
    shade, lot = _dice(ch, "lashes", len(d["P"]))
    rng = ch.rng("cards", "lash groups")
    for upper in (True, False):
        lid = "upper" if upper else "lower"
        like = None
        for side in ("l", "r"):
            m = np.nonzero((d["upper"] == upper) & (d["left"] == (side == "l")))[0]
            if len(m) < 5:
                continue
            m = m[np.argsort(d["t"][m])]
            P = d["P"][m]
            tab = X.rim(ch, lid, side)
            t = d["t"][m]
            lat = nrm(X._bilinear(tab, np.minimum(t + .02, 1), np.full(len(t), 2.6)) - X._bilinear(tab, np.maximum(t - .02, 0), np.full(len(t), 2.6)))
            g = _runs(len(m), {2: [2, 3, 3, 4, 4, 5], 3: [5, 6, 7, 8]}[tier], rng)
            seg = {2: 6, 3: 3}[tier] - (0 if upper else 1)
            V, uv, tt, got = tufts(at, AT.LASH[upper], ({2: 9, 3: 7} if upper else {2: 5, 3: 4})[tier], P, d["R"][m], d["L"][m].astype(np.float64), lat, g, seg, 4, shade[m], lot[m], rng, {2: 4, 3: 6}[tier], like=like)
            like = like or got
            V[:, :, 1:] = body.clear(V[:, :, 1:].reshape(-1, 3), .00008, .002).reshape(V[:, :, 1:].shape)
            up = np.tile(np.array([0, .55, .85]), V.shape[:3] + (1,)) + .25 * np.repeat(tt[:, None], 2, 1)
            B.grid(V, uv, nrm(up))
            bind.append(_lid_bind(ch, lid, side, V.reshape(-1, seg + 1, 3), b, True))
    _outward(B)
    return _finish(out, "lashes", B, sp.vstack(bind).tocsr().astype(np.float32))


def lash_strips(ch, body, at, tier, out):
    """One strip of cards per lid, for characters seen from further away."""
    d = X.get(ch, "lashes")
    if d is None:
        return 0
    nc = {2: 18, 3: 10, 4: 7}[tier]
    rows = {2: (0, .28, .62, 1.0), 3: (0, .45, 1.0), 4: (0, 1.0)}[tier]
    B, bind = CA.Parts(), []
    b = model.base()
    shade, lot = _dice(ch, "lashes", len(d["P"]))
    M = d["P"].shape[1]
    f = np.linspace(0, 1, M)
    for upper in (True, False):
        lid = "upper" if upper else "lower"
        for side in ("l", "r"):
            m = (d["upper"] == upper) & (d["left"] == (side == "l"))
            if m.sum() < 5:
                continue
            P, t, L = d["P"][m].astype(np.float64), d["t"][m], d["L"][m]
            Lm = float(np.quantile(L, .985)) * 1.05
            # the average lash around each column, at equal distances from the root, carried on straight past the tip
            sa = np.linspace(0, Lm, 9)
            x = np.clip(sa[None] / L[:, None] * (M - 1), 0, M - 1)
            i = np.minimum(x.astype(int), M - 2)
            Q = np.take_along_axis(P, i[..., None], 1) * (1 - (x - i))[..., None] + np.take_along_axis(P, i[..., None] + 1, 1) * (x - i)[..., None]
            tipd = nrm(P[:, -1] - P[:, -3])
            Q = Q + tipd[:, None] * np.maximum(sa[None] - L[:, None], 0)[..., None]
            tc = np.linspace(t.min() - .012, t.max() + .012, nc)
            w = np.exp(-.5 * ((tc[:, None] - t[None]) / .055) ** 2) + 1e-9
            curve = lambda q: np.einsum("cn,nsd->csd", w / w.sum(1, keepdims=True), q)
            Cc = curve(Q)
            X_, Y_ = t - (w @ t / w.sum(1))[np.abs(tc[None] - t[:, None]).argmin(1)], None  # the average sits a little inside at the corners
            lat = nrm(np.gradient(Cc[:, 0], axis=0))
            slide = tc - w @ t / w.sum(1)
            length = np.linalg.norm(np.diff(Cc[:, 0], axis=0), axis=1).sum() * (tc[-1] - tc[0]) / max((w @ t / w.sum(1))[-1] - (w @ t / w.sum(1))[0], 1e-6)
            Cc = Cc + (lat * (slide / (tc[-1] - tc[0]) * length)[:, None])[:, None]
            if side == "l":
                a0 = (t - tc[0]) / (tc[-1] - tc[0])
                k = a0 * (nc - 1)
                j = np.clip(k.astype(int), 0, nc - 2)
                fr = (k - j)[:, None, None]
                mean = Cc[j] * (1 - fr) + Cc[j + 1] * fr
                latp = nrm(lat[j] * (1 - fr[:, 0]) + lat[j + 1] * fr[:, 0])
                off = ((Q - mean) * latp[:, None]).sum(-1)
                off -= off[:, :1]
                s = f[None] * (L / Lm)[:, None]
                a = a0[:, None] + np.stack([np.interp(s[q] * Lm, sa, off[q]) for q in range(len(s))]) / length
                at.draw(AT.LASH[upper], a, s, .5 + .4 * np.repeat(shade[m][:, None], M, 1), 2 * d["R"][m] / length, shade[m], lot[m], s * Lm * 1000, np.broadcast_to(f, s.shape), 4, ss={2: 4, 3: 6, 4: 10}[tier])
            r = np.array(rows) * (len(sa) - 1)
            i = np.minimum(r.astype(int), len(sa) - 2)
            V = Cc[:, i] * (1 - (r - i))[None, :, None] + Cc[:, i + 1] * (r - i)[None, :, None]
            V[:, 1:] = body.clear(V[:, 1:].reshape(-1, 3), .0001, .003).reshape(V[:, 1:].shape)
            up = np.tile(np.array([0, .55, .85]), (nc, len(rows), 1)) + .25 * nrm(V - V[:, :1] + 1e-9)
            uv = at.uv(AT.LASH[upper], np.repeat(np.linspace(0, 1, nc)[:, None], len(rows), 1), np.repeat(np.array(rows)[None], nc, 0))
            B.grid(V[None], uv, nrm(up))
            bind.append(_lid_bind(ch, lid, side, V, b))
    _outward(B)
    import scipy.sparse as sp

    return _finish(out, "lashes", B, sp.vstack(bind).tocsr().astype(np.float32))


def _lid_poses(ch):
    """What the lids do: movement of every base vertex and the normals afterwards, for a few expressions. Kept until the shape changes."""

    def make():
        from .. import sculpt

        names = model.base().expr_names
        V = ch.shape.V.astype(np.float64)
        out = []
        for w in ({"eyeBlink": 1.0}, {"eyeBlink": .5}, {"eyeWide": 1.0}, {"eyeSquint": 1.0}, {"eyeLookDown": 1.0}):
            e = {k + s: v for k, v in w.items() for s in ("Left", "Right") if k + s in names}
            if e:
                X_, Y = sculpt.face_points(ch, e)
                out += [np.asarray(q, np.float64) for q in ((X_, Y) if w == {"eyeBlink": 1.0} else (Y,))]
        return [(Y - V, model.vertex_normals(Y.astype(np.float32))) for Y in out]

    return CA.BL.keep("lidposes" + CA.BL.shape_key(ch), make)


def _lid_bind(ch, lid, side, V, b, pairs=False):
    """Tie lash cards V (columns, rows, 3) to the lid so that they turn with it as real lashes do. Game meshes only know sums of vertex movements, so
    every point becomes its root plus a mix of nearby lid points, and the mix is solved to give the true turn of the root for blinking, squinting
    and looking. pairs: two columns are the edges of one card and move as one."""
    import scipy.sparse as sp

    from ..character import root_motion

    tri, bary, sh = X._rim_binding()[f"{lid}_{side}"]
    R = X.rim(ch, lid, side)
    nc, nr = V.shape[:2]
    root = V[:, 0]
    if pairs:
        root = np.repeat(.5 * (root[0::2] + root[1::2]), 2, 0)
    j = np.linalg.norm(R[None, :, 2] - root[:, None], axis=2).argmin(1)
    pick = lambda ids: geom.transfer_matrix(np.arange(len(ids)), bary[ids], tri[ids], b.nv)
    T0 = _stick(ch, root)
    near = [pick(np.clip(j + dc, 0, sh[0] - 1) * sh[1] + r) - T0 for dc in (-5, 0, 5) for r in (1, 2, 3, 4, 5, 6)]
    V0 = ch.shape.V
    N0 = model.vertex_normals(V0, b)
    rt, rb, _, _ = X._base_closest(ch, root)
    A, D = [], []
    for move, N1 in _lid_poses(ch):
        M = root_motion(V0, V0 + move, N0, N1, rt, rb).astype(np.float64)
        A.append(np.stack([q @ move for q in near], -1))  # (nc, 3, points)
        D.append(np.einsum("cij,crj->cri", M[:, :, :3], V) + M[:, None, :, 3] - V - (T0 @ move)[:, None])
    A, D = np.concatenate(A, 1), np.concatenate(D, 2)
    G = np.einsum("cxp,cxq->cpq", A, A)
    G += np.eye(len(near))[None] * (np.trace(G, axis1=1, axis2=2) / len(near) * 4e-3 + 1e-12)[:, None, None]
    k = np.linalg.solve(G, np.einsum("cxp,crx->cpr", A, D))  # (nc, points, rows)
    rows = []
    for r in range(nr):
        m = T0
        for p, q in enumerate(near):
            m = m + sp.diags(k[:, p, r]) @ q
        rows.append(m)
    order = (np.arange(nr)[None] * nc + np.arange(nc)[:, None]).ravel()
    return sp.vstack(rows).tocsr()[order]


# ---------------------------------------------------------------- beard
_C0, _POLE = np.array([0, 3.6, 5.2]), nrm(np.array([0, -.42, 1.0]))
_UP = nrm(np.array([0, 1.0, .42]))
CHIN_R = 12.8


SHORT = .034  # metres: up to here a beard is cropped


def chin_chart(h):
    """Flat map of the lower face around the chin, in centimetres."""
    d = nrm(np.asarray(h, float) - _C0)
    r = np.arccos(np.clip(d @ _POLE, -1, 1)) * 7.6
    f = np.arctan2(d[..., 0], d @ _UP)
    return np.stack([r * np.sin(f), r * np.cos(f)], -1)


def beard(ch, body, at, tier, out):
    d = X.get(ch, "beard")
    if d is None:
        return 0
    F = CA.BL.body(ch)
    shade, lot = _dice(ch, "beard", len(d["P"]))
    par = X.beard_params(ch)
    # ---- the skin tight layer
    def inside(ref):
        sp = X.beard_space(MK.Points(ref))
        sd, _ = X.beard_regions(par["cheek_line"], par["neck_line"], par["narrow"], sp)
        sd = X._only(par["only"], sd, sp) if par["only"] else sd
        e = np.maximum.reduce([sd[k] for k in X.FS._R if par[k] > 0]) + .7 * par["loose"]
        return np.where((ref[:, 2] < 5.0) & (np.abs(ref[:, 0]) < 2) & (ref[:, 1] > 1), -9, e)

    B, base = CA.Parts(), CA.Parts()
    bind = []
    got = CA.skin_patch(ch, body, tier, inside, chin_chart, {2: 2000, 3: 900, 4: 380}[tier], {2: .0006, 3: .0009, 4: .0013}[tier], {2: .0003, 3: .0004, 4: .0005}[tier], margin=-.45)  # not over the lips
    if got is None:
        return 0
    V, f, nn, ref = got
    a = np.clip(chin_chart(ref) / CHIN_R * .5 + .5, 0, 1)
    base.add(V, f, at.uv(AT.BEARD, a[:, 0], 1 - a[:, 1]), nn)
    used = _finish(out, "beard_base", base, _stick(ch, V))
    M = 10 if par["kinky"] <= .3 else 26
    reach = np.minimum(d["L"], .016)
    P = CA.even_points(d["P"], reach, M)
    c = chin_chart(F.h(P.reshape(-1, 3))).reshape(len(P), M, 2)
    c += (chin_chart(d["h"]) - c[:, 0])[:, None] * np.linspace(1, 0, M)[None, :, None]
    c = c / CHIN_R * .5 + .5
    s = np.linspace(0, 1, M)[None]
    long_ = float(np.percentile(d["L"], 75))
    w = 2 * d["R"].max(1)[:, None] * (1 - .4 * s) / (2 * CHIN_R * .01) * {2: 1.0, 3: 1.25, 4: 1.7}[tier] * (1 + .45 * (lot < X.beard_tones(ch)["grey"]) * (long_ < .007))[:, None]  # white hairs of a day or three are seen against the skin, dark ones are half in it. The layers of tufts that make a beard dense are few on the lower tiers
    at.draw(AT.BEARD, c[..., 0], 1 - c[..., 1], .42 + .28 * s + .30 * shade[:, None], w, shade, lot, s * reach[:, None] * 1000, s * (reach / d["L"])[:, None], 5, fill=float(np.clip((long_ - .003) / {2: .010, 3: .007, 4: .005}[tier], 0, .92)), blur=6, dark={2: .35, 3: .45, 4: .60}[tier], start={2: .22, 3: .15, 4: .08}[tier], ss={2: 3, 3: 4, 4: 7}[tier])
    # ---- ribbons for everything longer
    tall = np.nonzero(d["L"] > max(.007, {2: .60, 3: .76, 4: .80}[tier] * long_))[0]  # shorter ones, as at the edge, are only drawn on the skin
    budget = {2: 9000, 3: 2600, 4: 800}[tier]
    if .007 < long_ < SHORT and len(tall) > 400:  # a cropped beard: two layers over the skin and many small tufts, wide cards would look like scales
        tip = np.clip(F.sdf(d["P"][tall].reshape(-1, 3).astype(np.float64))[0].reshape(len(tall), -1).max(1), 0, .02)
        root = d["P"][tall, 0].astype(np.float64)
        far, near = cKDTree(root).query(V, k=24, workers=4)
        w_ = np.exp(-(far / .006) ** 2)
        high = (tip[near] * w_).sum(1) / np.maximum(w_.sum(1), 1e-6) * np.clip(w_.mean(1) * 2.5, 0, 1)
        keep = (high[f] > .0012).any(1)
        rng = ch.rng("cards", "beard tufts")
        if keep.any():
            for k in (.34, .68):
                b = a + rng.normal(0, .0025, 2)
                X_ = V + nn * (high * k)[:, None]
                B.add(X_, f[keep], at.uv(AT.BEARD, b[:, 0], 1 - b[:, 1]), nn)
                bind.append(_stick(ch, V))
        G = min({2: 1000, 3: 330, 4: 110}[tier], len(tall) // 3)
        each = {2: 9, 3: 12, 4: 18}[tier]
        far, m = cKDTree(root).query(root[rng.permutation(len(tall))[:G]], k=each, workers=4)
        g = np.repeat(np.arange(G), each)
        ok = (far.ravel() < {2: .0030, 3: .0042, 4: .0060}[tier]) | (np.arange(G * each) % each == 0)
        m, g = tall[m.ravel()[ok]], g[ok]
        P = CA.even_points(d["P"][m], d["L"][m] * .999, 10)
        T = nrm((P[:, -1] - P[:, 0]).astype(np.float64))
        _, N, _ = body.closest(P[:, 0].astype(np.float64))
        slot = AT.TILES[out["slots"].pop()]
        seg = {2: 3, 3: 2, 4: 2}[tier]
        W, uv, _, _ = tufts(at, slot, {2: 9, 3: 7, 4: 5}[tier], P, np.repeat(d["R"][m].max(1)[:, None] * {2: 1.15, 3: 1.6, 4: 2.4}[tier], 10, 1) * (1 - .5 * np.linspace(0, 1, 10)), d["L"][m].astype(np.float64), nrm(np.cross(N, T) + 1e-9), g, seg, 5, shade[m], lot[m], rng, {2: 2, 3: 3, 4: 4}[tier], roll=24.0)
        first = np.searchsorted(g, np.arange(G))
        B.grid(W, uv, np.broadcast_to(N[first][:, None, None], W.shape))
        bind.append(tiers.stick(W.mean(1)[:, 0], V=ch.shape.V, spread=.004)[np.repeat(np.arange(G), 2 * (seg + 1))])
    elif long_ > .007 and len(tall) > 400:
        plan = dict(CA.PLAN[tier], cols=2)  # many narrow ones rather than few wide ones
        H = types.SimpleNamespace(P=d["P"], R=d["R"], L=d["L"], order=np.full(len(d["P"]), .5))
        L = d["L"][tall].astype(np.float64)
        Xs = CA.even_points(d["P"][tall], L * .9999, 16)
        seg0 = float(np.clip(1.5 + 5 * np.sqrt(long_ / .20), 2, 7))
        g = CA.gather(Xs, F, int(budget / (seg0 * 2 * (plan["cols"] - 1))), extra=(1.2 * L)[:, None], flat=1.8)
        order = np.clip(F.sdf(Xs[:, -4].astype(np.float64))[0] / max(long_ * .6, .004), 0, 1)
        R = CA.Ribbons(Xs, L, order, g, F, {2: .0013, 3: .0022, 4: .0040}[tier], {2: .0034, 3: .0050, 4: .0085}[tier], plan["width"], lambda R: np.clip(np.round(1.5 + 5 * np.sqrt(R.L / .20)), 2, 7).astype(int))
        run = np.linspace(0, 1, R.M)[None] * R.L[:, None]
        R.half = np.minimum(R.half, .22 * R.L[:, None] + .0008) * (.25 + .75 * sstep(0, .014, run))  # a blunt start shows as a shingle, a wide short one as a shard
        seg = R.seg
        slots = [out["slots"].pop() for _ in range({2: 3, 3: 3, 4: 2}[tier])]
        o = np.argsort(R.L)
        tile = np.zeros(R.k, int)
        rng = ch.rng("cards", "beard ribbons")
        for z, part in enumerate(np.array_split(o, len(slots))):
            if len(part):
                tile[part] = slots[z]
                CA.ribbon_tile(at, AT.TILES[slots[z]], R, d["P"][tall], L, int(part[np.argmax(R.n[part])]), tall, H, np.zeros(len(d["P"]), int), shade, lot, rng, 1, tier, 5, layer=({2: 1.05, 3: 1.2, 4: 1.35}[tier], {2: .05, 3: .15, 4: .30}[tier], .28, .95, .34), calm=.72)
        n0 = B.n
        who = CA.ribbon_mesh(B, at, R, seg, plan["cols"], tile, rng, body, plan, np.ones(R.k, int))
        roots = tiers.stick(R.C[:, 0], V=ch.shape.V, spread=.004)
        bind.append(roots[who])
        assert B.n - n0 == len(who)
    if not B.n:
        return used
    import scipy.sparse as sp

    return used + _finish(out, "beard", B, sp.vstack(bind).tocsr())
