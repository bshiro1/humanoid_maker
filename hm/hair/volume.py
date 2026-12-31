"""Big curly and coily hair for tiers 2 to 4. A round head of curls is no bundle of ribbons, it is a soft ball: closed layers that follow the outline, painted
with the real curls as they are seen from outside, and many small cards with the ends of single locks, which break the outline into curls and hairs.

Everything is measured on the chart of the scalp (space.chart: directions from the middle of the skull), so a point of a strand and the place where it is
painted on a layer are the same place."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.ndimage import gaussian_filter, gaussian_filter1d
from scipy.spatial import cKDTree

from . import atlas as AT
from . import field as FD
from . import space as S

sstep, nrm = S.sstep, S.nrm
CURLS, GROUND = (.0, .0, .54, .54), (.76, .76, 1.0, 1.0)  # places in the atlas: the curls from outside, the dark hair below them


def end_tiles(slots):
    """Places for the pictures of the cards: what a beard has left of the atlas."""
    T = [(.545 + .045 * i, .0, .59 + .045 * i, .54) for i in range(3)]
    for q in slots:
        if q > 7:
            x0, y0, x1, y1 = AT.TILES[q]
            y1 = .755 if 8 < q < 12 else y1
            T += [(x0, y0, .5 * (x0 + x1), y1), (.5 * (x0 + x1), y0, x1, y1)]
    return T


# triangles of the layers: rings and spokes; heights of the layers as shares of the outline; share of locks painted; hairs' least width in pixels
PLAN = {2: dict(rings=22, spokes=72, at=(.46, .60, .73, .85), paint=.40, thick=1.1, seg=3, wide=.0085, keep=1.0), 3: dict(rings=13, spokes=48, at=(.48, .67, .82), paint=.42, thick=1.15, seg=2, wide=.011, keep=1.0),
        4: dict(rings=8, spokes=30, at=(.52, .80), paint=.50, thick=1.2, seg=1, wide=.016, keep=1.0)}


def fits(H, F):
    """Curls that stand away from the head on all sides (afros, twist outs, curly crops) and do not hang down."""
    w = (H.meta.get("wave") or {}).get("wl", 99)
    if w > 26 or H.meta.get("tubes") or H.meta.get("tied") is not None or H.meta.get("from"):
        return False
    q = H.kind == 0
    d = np.clip(F.sdf(H.P[q, -1][::7].astype(np.float64))[0], 0, None)
    low = np.quantile(F.h(H.P[q, -1][::7])[:, 1], .04)
    return bool(np.median(d) > .020 and low > -4.5)


class Outline:
    """How far the hair reaches in every direction, on a picture of the chart."""

    def __init__(self, P, F, n=112):
        h = F.h(P.reshape(-1, 3).astype(np.float64)).reshape(P.shape)
        self.uv = S.chart(h.reshape(-1, 3)).reshape(P.shape[:2] + (2,))
        self.r = np.linalg.norm(h - S.CENTRE, axis=-1)
        self.R = R = float(np.quantile(np.linalg.norm(self.uv, axis=-1), .9995) + .8)
        self.n, self.F = n, F
        ij = np.clip(((self.uv / R * .5 + .5) * n).astype(int), 0, n - 1).reshape(-1, 2)
        k = ij[:, 1] * n + ij[:, 0]
        r = self.r.ravel()
        o = np.lexsort((r, k))
        ks, rs = k[o], r[o]
        c = np.bincount(ks, minlength=n * n)
        a = np.r_[0, np.cumsum(c)[:-1]]
        pick = lambda q: np.where(c > 0, rs[np.minimum(a + (np.maximum(c - 1, 0) * q).astype(int), len(rs) - 1)], 0).reshape(n, n)
        w = np.minimum(c, 25).reshape(n, n).astype(float)
        soft = lambda A, s: gaussian_filter(A * w, s) / np.maximum(gaussian_filter(w, s), 1e-6)
        cell = 2 * R / n  # cm
        self.top = soft(pick(.93), 1.5 / cell)
        self.low = soft(pick(.03), 1.0 / cell)
        mass = gaussian_filter(c.reshape(n, n).astype(float), .45 / cell)
        self.mass = mass
        inside = mass > .10 * np.median(mass[mass > .02 * mass.max()])
        num, lab, st, _ = cv2.connectedComponentsWithStats(inside.astype(np.uint8))
        if num > 1:
            inside = lab == 1 + st[1:, cv2.CC_STAT_AREA].argmax()
        self.edge = cv2.distanceTransform(inside.astype(np.uint8), cv2.DIST_L2, 5) * cell  # cm to the border of the hair

    def look(self, A, uv):
        q = np.clip((np.asarray(uv) / self.R * .5 + .5) * self.n - .5, 0, self.n - 1.001)
        i = q.astype(int)
        x, y = i[..., 0], i[..., 1]
        fx, fy = q[..., 0] - x, q[..., 1] - y
        return (A[y, x] * (1 - fx) + A[y, x + 1] * fx) * (1 - fy) + (A[y + 1, x] * (1 - fx) + A[y + 1, x + 1] * fx) * fy

    def rim(self, spokes):
        """Distance from the pole to the border of the hair along each spoke of the chart."""
        a = np.linspace(0, 2 * np.pi, spokes, endpoint=False)
        r = np.linspace(0, self.R, 160)
        d = np.stack([np.sin(a), np.cos(a)], 1)
        on = self.look(self.edge, d[:, None] * r[None, :, None]) > .08
        last = np.where(on, r[None], 0).max(1)
        q = np.concatenate([last] * 3)
        return a, d, np.minimum(gaussian_filter1d(q, .8)[spokes:2 * spokes] + .25, self.R * .985)


def from_chart(uv, r, F):
    """The point of the head in the direction of a chart place, r centimetres from the middle of the skull; also that direction."""
    t = np.linalg.norm(uv, axis=-1)
    f = np.arctan2(uv[..., 0], uv[..., 1])
    x = np.array([1.0, 0, 0])
    a = t / S.CHART_R
    d = np.cos(a)[..., None] * S.POLE + np.sin(a)[..., None] * (np.sin(f)[..., None] * x + np.cos(f)[..., None] * S.FRONT)
    h = S.CENTRE + d * np.asarray(r)[..., None]
    return F.back(h.reshape(-1, 3)).reshape(h.shape), d


def layers(o, F, body, at, tier, B):
    """Closed shells from the pole to the border. Near the border they come down to the skin, so the ball of hair is closed from every side."""
    pl = PLAN[tier]
    a, d, rim = o.rim(pl["spokes"])
    n, m = pl["rings"], pl["spokes"]
    t = np.linspace(0, 1, n + 1)
    t = t * (1 + .10 * (1 - t))  # the rings lie closer together at the border, where the shape bends most
    uv = d[None] * (t[:, None] * rim[None])[..., None]
    uv = np.concatenate([uv, uv[:, :1]], 1)
    e = o.look(o.edge, uv)
    top, low = o.look(o.top, uv), o.look(o.low, uv)
    out = []
    for i, k in enumerate(pl["at"]):
        s = sstep(-.1, 1.9 - .5 * k, e)
        r = low + (top - low) * k * ((.10 + .90 * s) if i == 0 else (.50 + .50 * s))  # only the lowest layer comes down to the skin, the others would be a wall there
        q = np.concatenate([uv, np.full(uv.shape[:2] + (1,), 3.0 * i)], -1).reshape(-1, 3)  # curls gather to bunches: the layers are no smooth ball
        r = r * (1 + (.030 + .012 * i) * (S.vnoise(q, 2.6, 71) + .6 * S.vnoise(q, 1.3, 72)).reshape(r.shape) * s)
        V, dirn = from_chart(uv, r, F)
        V = body.clear(V.reshape(-1, 3), .0016 + .0010 * i, .03).reshape(V.shape)
        N = nrm(np.cross(np.gradient(V, axis=1), np.gradient(V, axis=0)) + 1e-12)
        world = nrm(V - F.back(S.CENTRE[None])[0])
        N = nrm(.75 * world + .45 * np.where((N * world).sum(-1, keepdims=True) < 0, -N, N))
        rect = GROUND if i == 0 else CURLS
        c = uv / o.R * .5 + .5
        B.grid(V[None], at.uv(rect, c[..., 0], 1 - c[..., 1]), N)
        out.append(V)
    # faces must look outward
    off = 0
    for V, f, N in zip(B.V, B.F, B.N):
        f_ = f - off
        n_ = np.cross(V[f_[:, 1]] - V[f_[:, 0]], V[f_[:, 2]] - V[f_[:, 0]])
        n_ = np.where(np.abs(n_).sum(1, keepdims=True) < 1e-14, np.cross(V[f_[:, 2]] - V[f_[:, 0]], V[f_[:, 3]] - V[f_[:, 0]]), n_)
        bad = (n_ * N[f_].mean(1)).sum(1) < 0
        f[bad] = f[bad][:, ::-1]
        off += len(V)
    return out


def paint_layers(o, H, at, tier, i, sets, shade, lot, rng):
    """The two pictures of the layers: the strands themselves, each point where it is seen from the middle of the head."""
    pl = PLAN[tier]
    P = H.P[i]
    M = P.shape[1]
    top, low = o.look(o.top, o.uv), o.look(o.low, o.uv)
    up = np.clip((o.r - low) / np.maximum(top - low, .4), 0, 1.15)
    e = o.look(o.edge, o.uv)
    c = o.uv / o.R * .5 + .5
    s = np.linspace(0, 1, M)[None]
    mm = s * H.L[i][:, None] * 1000
    wmm = 2 * H.R[i].max(1)[:, None] * 100 / (2 * o.R)  # share of the picture
    jump = np.abs(np.diff(o.uv, axis=1)).max((1, 2)) < 1.5  # nothing runs across the whole chart
    # ---- below: everything, closed and dark
    w = np.broadcast_to(np.maximum(wmm * 2, 1.0 / (at.n * (GROUND[2] - GROUND[0]))), up.shape) * (up < .85)
    # at the border nothing lies over it: there it shows pieces of curls itself, or the front of the hair looks like a grey band
    rim = sstep(3.0, 1.2, e.min(1))[:, None]
    piece = sstep(.5, .36, np.abs(s - rng.random((len(i), 1))) / (.12 + .16 * rng.random((len(i), 1))))
    w = w * (1 - .92 * rim * (1 - piece) * (rng.random((len(i), 1)) < .95))
    z = .26 + .36 * up - .16 * rim + .46 * rim * piece * rng.random((len(i), 1))
    at.draw(GROUND, c[jump, :, 0], 1 - c[jump, :, 1], np.clip(z, 0, 1)[jump], w[jump], shade[jump], lot[jump], mm[jump], np.broadcast_to(s, up.shape)[jump], sets[jump], fill=1.0, blur=5.0, dark=.25, ss={2: 2, 3: 3, 4: 4}[tier], start=.10)
    # ---- outside: whole locks, so there are curls and gaps between them and not an even felt
    lk, g = np.unique(H.lock[i], return_inverse=True)
    r_ = float((H.meta.get("wave") or {}).get("r", 5.0)) * .1 / (2 * o.R) * at.n * (CURLS[2] - CURLS[0])  # radius of a curl in pixels: tight ones get fewer hairs, or the rings fill up and look like scales
    lot_ = rng.random(len(i))
    k_ = np.lexsort((lot_, g))
    rank = np.empty(len(i), int)
    rank[k_] = np.arange(len(i)) - np.r_[0, np.cumsum(np.bincount(g))[:-1]][g[k_]]
    few = rank < np.clip(.55 * r_ / pl["thick"], 2, 12)
    px = at.n * (CURLS[2] - CURLS[0])
    way = np.linalg.norm(np.diff(c, axis=1), axis=2) * px * (up[:, 1:] > .45)  # pixels each hair would run through
    area = max((o.edge > 0).mean() * px * px, 1.0)
    share = np.clip(pl["paint"] * area / max(float(way[jump & few].sum()) * pl["thick"] * .85 * .36, 1.0), .03, 1)  # so many locks that about half of the picture stays open
    lucky = rng.random(len(lk))[g] < share
    rim = sstep(1.6, .2, e.min(1))
    ok = jump & (few & lucky | (rng.random(len(i)) < share * (.25 + 1.2 * rim)))
    fine = np.where(rng.random(len(i)) < .4, .65, 1.0)[:, None]
    w = np.broadcast_to(np.maximum(wmm * 1.25, pl["thick"] / px), up.shape) * fine * sstep(.34, .52, up + .5 * sstep(1.4, .1, e)) * (1 - .55 * sstep(.75, 1, s))
    # a piece of every hair: whole curls seen from their end would be neat rings
    s0 = .30 + .62 * rng.random((len(i), 1))
    w = w * sstep(.5, .36, np.abs(s - s0) / (.10 + .16 * rng.random((len(i), 1))))
    at.draw(CURLS, c[ok, :, 0], 1 - c[ok, :, 1], np.clip(.20 + .80 * up ** 1.2, 0, 1)[ok], w[ok], shade[ok], lot[ok], mm[ok], np.broadcast_to(s, up.shape)[ok], sets[ok], fill=.0, blur=4.0, ss={2: 2, 3: 3, 4: 4}[tier])


def ends(o, H, F, body, at, tier, budget, B, i, sets, shade, lot, rng, ENDS):
    """Cards that carry the last centimetres of a lock with every curl of it. The card itself is straight or bent once; the curls are in the picture."""
    pl = PLAN[tier]
    seg = pl["seg"]
    each = 2 * seg
    G = int(budget / each)
    P = H.P[i]
    N, M = P.shape[:2]
    lk, g = np.unique(H.lock[i], return_inverse=True)
    n_l = np.bincount(g)
    # ---- cards: piece of a lock, some of them only a few single hairs of it
    top, low = o.look(o.top, o.uv[:, -1]), o.look(o.low, o.uv[:, -1])
    out_ = (o.r[:, -1] - low) / np.maximum(top - low, .4)
    high = np.bincount(g, out_) / n_l
    near = np.bincount(g, o.look(o.edge, o.uv[:, -1])) / n_l
    want = np.maximum(sstep(.40, 1.05, high), .05) * (1 + 1.5 * sstep(2.2, .6, near)) * (n_l >= 3)
    want = want + .9 * sstep(2.6, 1.0, np.bincount(g, np.asarray(H.meta["edge"])[i]) / n_l) * (n_l >= 3)
    who = rng.choice(len(lk), G, p=want / want.sum())
    back = rng.uniform(.0, .30, G)  # how far before the end of the lock the card ends
    back[: int(.72 * G)] = 0
    wall = np.bincount(g, np.asarray(H.meta["edge"])[i]) / n_l  # hair of the first two centimetres stands like a wall over the forehead: there the cards show every part of it
    w_ = sstep(2.4, .8, wall)[who]
    back = np.where(rng.random(G) < .8 * w_, rng.uniform(0, .72, G), back)
    first = np.unique(who, return_index=True)[1]
    back[first] = 0
    order = np.argsort(g, kind="stable")
    start = np.r_[0, np.cumsum(n_l)[:-1]]
    size = {2: 9, 3: 10, 4: 13}[tier]
    pick = order[start[who][:, None] + (rng.random((G, size)) * n_l[who][:, None]).astype(int)]
    lone = rng.random(G) < .24
    pick[lone, 3:] = pick[lone, :1]
    L = H.L[i]
    ln = np.clip({2: .034, 3: .040, 4: .052}[tier] * (.75 + .5 * rng.random(G)), 0, .55 * np.quantile(o.top - 9, .9) * .01 + .02)
    K = 28
    u = np.linspace(0, 1, K)
    # the same piece of every hair of the lock, counted from its own end
    Lp = L[pick]
    s1 = 1 - back[:, None]
    # curls make the way along the hair longer than the way through the air
    air = np.linalg.norm(P[:, -1] - P[:, M // 2], axis=1) / np.maximum(.5 * L, 1e-4)
    s0 = np.clip(s1 - ln[:, None] / np.maximum(Lp * np.clip(air[pick], .25, 1), 1e-4), .06, s1 - .10)
    x = (s0[..., None] + (s1 - s0)[..., None] * u) * (M - 1)
    a = np.minimum(x.astype(int), M - 2)
    f = (x - a)[..., None]
    Q = (P[pick[..., None], a] * (1 - f) + P[pick[..., None], a + 1] * f).astype(np.float64)  # cards, hairs, points, 3
    C = Q.mean(1)
    # ---- a straight or once bent axis
    T = np.stack([np.ones(K), u - .5, (u - .5) ** 2], 1)
    co = np.linalg.pinv(T) @ C
    if seg == 1:
        co[:, 2] = 0
    ax = T @ co
    t = nrm(np.gradient(ax, axis=1))
    mid = ax.mean(1)
    dirn = nrm(mid - F.back(S.CENTRE[None])[0])
    # the width lies along the head for a side view: across the line of sight of somebody who looks at the outline
    r = nrm(rng.normal(size=(G, 3)))
    A = nrm(np.cross(t, r[:, None]) + 1e-9)
    A = nrm(A - (A * t).sum(-1, keepdims=True) * t)
    off = Q - ax[:, None]
    across = (off * A[:, None]).sum(-1)
    half = np.clip(np.quantile(np.abs(across).reshape(G, -1), .97, axis=1) * 1.04, .0016, pl["wide"])
    # ---- pictures: locks of several widths and lengths
    size_ = np.linalg.norm(np.diff(ax, axis=1), axis=-1).sum(1)
    k = len(ENDS)
    n_lone = 4
    tile = np.zeros(G, int)
    model = []
    for group, tiles in ((np.nonzero(~lone)[0], range(k - n_lone)), (np.nonzero(lone)[0], range(k - n_lone, k))):
        tiles = list(tiles)
        if len(group) < len(tiles):
            tiles = tiles[: max(len(group), 1)]
        if not len(group):
            continue
        tail = back[group] == 0
        q = group[np.argsort(half[group] / size_[group] + .0 * tail)]
        rep = q[np.linspace(0, len(q) - 1, 2 * len(tiles) + 1).astype(int)[1::2]]
        key = lambda z: np.stack([np.log(half[z]), .6 * np.log(np.maximum(size_[z], 1e-3)), .35 * (back[z] == 0)], -1)
        tile[group] = np.array(tiles)[np.argmin(((key(group)[:, None] - key(rep)[None]) ** 2).sum(-1) + .05 * rng.random((len(group), len(rep))), 1)]
        model += list(zip(tiles, rep))
    for z, j in model:
        rect = ENDS[z]
        x0, y0, x1, y1 = at.px(rect)
        # all hairs of this lock, not only the few that found the axis; an open picture lets the layers behind show
        mine = order[start[who[j]]:start[who[j]] + n_l[who[j]]] if not lone[j] else np.unique(pick[j])
        more = int(np.clip(.50 * (x1 - x0) / pl["thick"], 12, 90)) if not lone[j] else len(mine)
        q = np.r_[mine, rng.choice(mine, max(more - len(mine), 0))][:max(more, 3)]
        copy = np.arange(len(q)) >= len(mine)
        s0_ = np.clip(1 - back[j] - ln[j] / np.maximum(L[q] * np.clip(air[q], .25, 1), 1e-4), .06, .9 - back[j])
        xx = (s0_[:, None] + (1 - back[j] - s0_)[:, None] * u) * (M - 1)
        a_ = np.minimum(xx.astype(int), M - 2)
        f_ = (xx - a_)[..., None]
        Y = P[q[:, None], a_] * (1 - f_) + P[q[:, None], a_ + 1] * f_
        d = Y - ax[j][None]
        c = (d * A[j][None]).sum(-1) / half[j] + np.where(copy, rng.normal(0, .13, len(q)), 0)[:, None]
        along = u[None] + (d * t[j][None]).sum(-1) / size_[j]
        depth = (d * np.cross(t[j], A[j])[None]).sum(-1) / half[j]
        lo, hi = along.min(), along.max()
        along = (along - min(lo, 0)) / (max(hi, 1) - min(lo, 0))
        c = np.clip(c, -1.25, 1.25)
        gone = np.abs(c) > 1.0
        fade = sstep(.0, .16, along) if True else 1  # single hairs at the root end too: no card starts with a straight cut
        w = np.full(c.shape, pl["thick"] / (x1 - x0)) * np.where(rng.random(len(q)) < .5, .7, 1)[:, None] * (1 - .5 * sstep(.7, 1, u)[None]) * ~gone * (.25 + .75 * fade)
        hue = rng.normal(0, .10, len(q))
        at.draw(rect, c * .5 + .5, along, np.clip(.62 + .30 * depth, .25, 1), w, np.clip(shade[q] + hue, 0, 1), np.where(copy, rng.random(len(q)) * .999, lot[q]), u[None] * L[q][:, None] * 1000, np.broadcast_to(u, c.shape), sets[q], fill=0.0, blur=4.0, ss={2: 2, 3: 3, 4: 4}[tier])
    # ---- the mesh
    row = np.linspace(0, K - 1, seg + 1).astype(int)
    Vc, Va = ax[:, row], A[:, row]
    V = np.stack([Vc - Va * half[:, None, None], Vc + Va * half[:, None, None]], 2)
    X = body.clear(V.reshape(-1, 3), .0022, .02).reshape(V.shape)
    flip = np.where(rng.random(G) < .5, 0, 1)
    e = np.stack([flip, 1 - flip], 1)[:, None] * np.ones((1, seg + 1, 1))
    s = np.broadcast_to(np.linspace(0, 1, seg + 1)[None, :, None], e.shape)
    uv = np.empty(e.shape + (2,))
    for z in np.unique(tile):
        m = tile == z
        uv[m] = at.uv(ENDS[z], e[m], s[m])
    N = nrm(dirn[:, None, None] + .25 * t[:, row][:, :, None] * 0 + 1e-9)
    B.grid(X, uv, np.broadcast_to(N, X.shape))
    return G * each


def add(H, F, body, at, tier, budget, B, sets, shade, lot, rng, slots):
    i = np.nonzero((H.kind != 1) & (H.L > .012))[0]
    o = Outline(H.P[i], F)
    paint_layers(o, H, at, tier, i, sets[i], shade[i], lot[i], rng)
    n0 = B.tris()
    layers(o, F, body, at, tier, B)
    ends(o, H, F, body, at, tier, budget - (B.tris() - n0), B, i, sets[i], shade[i], lot[i], rng, end_tiles(slots))
