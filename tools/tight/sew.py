"""From a settled sheet to a finished garment: thickness, folded hems and raised bands as real geometry, flat panels, stitches and ribs as pictures."""
from __future__ import annotations

import cv2
import numpy as np
from scipy.spatial import cKDTree

from . import cloth, flat
from .surface import boundary_loops, fit, geom, smoothstep
from hm import lod, noise


class Shell:
    """The final mesh. src: sheet point of every vertex, beyond: how far (metres) a vertex lies past the cut edge (hem turns), inner: faces nobody sees from outside."""

    def __init__(self, V, F, zone, src, beyond, inner):
        self.V, self.F, self.zone, self.src, self.beyond, self.inner = V, F, zone, src, beyond, inner


def assemble(st, X, height, turn, lift=None):
    """st: Sheet, X: settled points (inner side of the cloth), height: metres per zone, turn: function(zone ids, sheet points of a loop) -> width of the folded-in part (0: no fold)."""
    F, zone = st.F.astype(np.int64), st.zone
    n = geom.vertex_normals(X, F).astype(np.float64)
    A = fit.smoother(len(X), F)
    for _ in range(3):
        n = geom.normalize(n + A @ n)
    H = np.round(np.asarray(height, float), 6)
    hc, cls = np.unique(H, return_inverse=True)  # zones of equal height share their points
    nz, zc = len(hc), cls.reshape(-1)[zone]
    N = len(X)
    key = F * nz + zc[:, None]
    u, inv = np.unique(key, return_inverse=True)
    f = inv.reshape(F.shape)
    v, z = u // nz, u % nz
    up = hc[z] if lift is None else hc[z] + lift[v]
    P0 = X[v] + n[v] * up[:, None]
    V, src, ups = [P0], [v], [up]
    faces, fz = [f], [zone]
    nxt = np.roll(F, -1, 1)
    a, b, z0 = F.ravel(), nxt.ravel(), np.repeat(zc, 4)
    fid = np.repeat(np.arange(len(F)), 4)
    k = a != b
    a, b, z0, fid = a[k], b[k], z0[k], fid[k]
    fw = a * N + b
    o = np.argsort(fw)
    j = np.minimum(np.searchsorted(fw[o], b * N + a), len(o) - 1)
    has = fw[o][j] == b * N + a
    other = o[j]
    z1 = np.where(has, z0[other], z0)
    low = has & (z0 < z1)  # the step is built from its lower side
    ea, eb, zl, zh, zf = a[low], b[low], z0[low], z1[low], zone[fid[other]][low]
    count = len(u)
    if len(ea):
        cen = X[F].mean(1)  # pull the upper edge back a little so that the step is rounded
        top = np.unique(np.r_[ea, eb] * nz + np.r_[zh, zh])
        d = np.zeros((len(top), 3))
        kr = key.ravel()
        r = np.minimum(np.searchsorted(top, kr), len(top) - 1)
        hit = top[r] == kr
        np.add.at(d, r[hit], (np.repeat(cen, 4, 0) - X[F.ravel()])[hit])
        tv, tz = top // nz, top % nz
        d = geom.normalize(d - n[tv] * np.einsum("nd,nd->n", d, n[tv])[:, None])
        lh = np.full(len(top), np.inf)
        np.minimum.at(lh, np.searchsorted(top, ea * nz + zh), hc[zl])
        np.minimum.at(lh, np.searchsorted(top, eb * nz + zh), hc[zl])
        V[0][np.searchsorted(u, top)] += d * (.40 * np.maximum(hc[tz] - np.where(np.isfinite(lh), lh, hc[tz]), 0))[:, None]
        mk = np.unique(np.r_[ea * nz * nz + zl * nz + zh, eb * nz * nz + zl * nz + zh])
        mv, ml, mh = mk // (nz * nz), mk // nz % nz, mk % nz
        um = hc[ml] + .72 * (hc[mh] - hc[ml]) + (0 if lift is None else lift[mv])
        V.append(X[mv] + n[mv] * um[:, None])
        src.append(mv), ups.append(um)
        ix = lambda w, zz: np.searchsorted(u, w * nz + zz)
        mx = lambda w: count + np.searchsorted(mk, w * nz * nz + zl * nz + zh)
        al, bl, ah, bh, am, bm = ix(ea, zl), ix(eb, zl), ix(ea, zh), ix(eb, zh), mx(ea), mx(eb)
        faces += [np.stack([bl, al, am, bm], 1), np.stack([bm, am, ah, bh], 1)]
        fz += [zf, zf]
        count += len(mk)
    main = np.concatenate(faces)
    mz = np.concatenate(fz)
    kind = [np.repeat(np.arange(len(faces)), [len(q) for q in faces])]  # 0 cloth, 1 and 2 lower and upper half of a step, 3 rounded edge and hem
    inner, axis = [np.zeros(len(main), bool)], [np.zeros((len(main), 3))]
    faces, fz = [main], [mz]
    S0, U0 = np.concatenate(src), np.concatenate(ups)
    beyond = [np.zeros(count)]
    vz = np.zeros(count, np.int64)
    vz[main.ravel()] = np.repeat(mz, 4)
    # open edges: a rounded edge and the part that is folded to the inside
    S = geom.Surface(X, F)
    for loop in boundary_loops(main):
        lv = S0[loop]
        if len(np.unique(lv)) < 5:  # hairline gap where three heights meet
            continue
        m = len(loop)
        p, nn, h, lz = X[lv], n[lv], U0[loop], vz[loop]
        t = np.roll(p, -1, 0) - np.roll(p, 1, 0)
        for _ in range(2):
            t = t + .5 * (np.roll(t, 1, 0) + np.roll(t, -1, 0))
        tt = geom.normalize(t + np.roll(t, -1, 0))
        out = np.cross(geom.normalize(t), nn)
        for _ in range(4):
            out = out + .5 * (np.roll(out, 1, 0) + np.roll(out, -1, 0))
        out = geom.normalize(out - nn * np.einsum("nd,nd->n", out, nn)[:, None])
        w = np.broadcast_to(np.asarray(turn(lz, lv), float), (m,))
        ez = np.where(H[lz] >= H[np.roll(lz, -1)], lz, np.roll(lz, -1))
        prev = loop

        def row(pts, far, hidden):
            nonlocal prev, count
            V.append(pts), src.append(lv), beyond.append(far)
            ids = count + np.arange(m)
            count += m
            faces.append(np.stack([np.roll(prev, -1), prev, ids, np.roll(ids, -1)], 1))
            fz.append(ez), inner.append(np.full(m, hidden)), kind.append(np.full(m, 3)), axis.append(tt if hidden else 0 * tt)
            prev = ids

        for q, (ro, rh) in enumerate([(.30, .86), (.42, .50), (.26, .13)]):
            row(p + out * (ro * h)[:, None] + nn * (rh * h)[:, None], (q + 1) * .45 * h, q == 2)
        if w.max() > 0:
            for s in (.18, .6, 1.0):
                y = S.closest(p - out * (w * s)[:, None])[3]
                row(y - nn * 2e-5, 1.35 * h + w * s, True)
    sh = Shell(np.concatenate(V), np.concatenate(faces).astype(np.int32), np.concatenate(fz), np.concatenate(src), np.concatenate(beyond), np.concatenate(inner))
    sh.base, sh.normal, sh.kind, sh.axis = X, n, np.concatenate(kind), np.concatenate(axis)
    return sh


def layout(sh, st, seams, up, cost, grain=None, over=True):
    """Flat panels of a shell, packed. seams: sheet edges; up: direction per sheet point. grain (per zone): 1 = ribs follow the limb. Returns uv 0..1, uvF, metres, report."""
    from hm.outfit import atlas

    N = len(st.V)
    F = sh.F.astype(np.int64)
    # carry the sheet's seam edges over to the shell. A step along a seam stays with its upper side; one that crosses a seam is cut through
    E, fe = geom.unique_edges(F)
    a, b = sh.src[E[:, 0]].astype(np.int64), sh.src[E[:, 1]].astype(np.int64)
    s = np.sort(np.asarray(seams, np.int64).reshape(-1, 2), 1)
    sk = np.unique(s[:, 0] * N + s[:, 1])
    on = np.zeros(N, bool)
    on[s.ravel()] = True
    along = np.isin(np.minimum(a, b) * N + np.maximum(a, b), sk) & (a != b)
    k = fe.ravel() >= 0
    e, f = fe.ravel()[k], np.repeat(np.arange(len(F)), 4)[k]
    upper = np.bincount(e, sh.kind[f] == 2, len(E)) > 0
    lies = np.zeros(len(F), bool)  # faces of steps and hems that run along a seam
    np.logical_or.at(lies, f, along[e] & (sh.kind[f] > 0))
    beside = np.bincount(e, ~lies[f], len(E)) > 0
    seams2 = E[(along & ~upper) | ((a == b) & on[a] & beside)]
    c = cost[sh.src]
    seams2 = flat.open_up(sh.V, F, seams2, c)
    uvF, of = flat.corners(F, seams2, len(sh.V))
    isl = flat.panels(uvF, len(of))
    uv = np.zeros((len(of), 2))
    rep = []
    w = up[sh.src][of]
    area = geom.face_areas(sh.V, F)
    for p in range(isl.max() + 1):
        k = isl == p
        ids, inv = np.unique(uvF[k], return_inverse=True)
        x, r = flat.flatten(sh.V[of[ids]], inv.reshape(-1, 4), w[ids], grain=grain is not None and np.average(grain[sh.zone[k]], weights=area[k] + 1e-12) > .5, fold=sh.axis[k], over=over)
        uv[ids] = x
        rep.append(dict(area=float(area[k].sum()), **r))
    X, nF, isl2, old, _ = atlas.metric(sh.V, F, uv - uv.min(0), uvF, None, turn=False)  # true size on average
    out, metres = atlas.pack(X, nF, isl2, cells=520, pad=2)
    return out, nF.astype(np.int32), float(metres), rep


# ---------------------------------------------------------------- pictures


class Canvas:
    """Height of the cloth surface in metres per pixel of the uv picture, and tools to draw on it."""

    def __init__(self, sh, st, uv, uvF, metres, size, line_sd):
        self.sh, self.st, self.size, self.metres = sh, st, size, metres
        self.px = metres / size
        R = self.R = geom.UVRaster(uv, uvF, size)
        self.mask = R.mask
        self.H = np.zeros((size, size), np.float32)
        self.dark = np.zeros((size, size), np.float32)  # extra shade in narrow grooves
        self.sd = line_sd
        fz = np.full(R.tri.shape, -1, np.int32)
        fz[R.mask] = sh.zone[R.face_of_tri[R.tri[R.mask]]]
        self.zone = fz
        self._P = self._rest = None

    def at(self, per_vertex):
        return self.R.interpolate(np.asarray(per_vertex, np.float32), self.sh.F)

    @property
    def P(self):
        if self._P is None:
            self._P = self.at(self.sh.V)
        return self._P

    @property
    def rest(self):
        """Where every pixel lay on the skin before the cloth settled: lines are measured there."""
        if self._rest is None:
            self._rest = self.at(self.st.V[self.sh.src])
        return self._rest

    def template(self):
        return self.at(self.st.Q[self.sh.src])

    def uvm(self):
        x = (np.arange(self.size, dtype=np.float32) + .5) * self.px
        return np.meshgrid(x, self.metres - x)

    def near(self, name, reach, lo=-1e9):
        """Pixels close to a line: (rows, cols, signed distance, position along the line)."""
        line, d = self.sd[name]
        D = self.at(d)
        m = self.mask & (np.abs(D) < reach) & (D > lo)
        y, x = np.nonzero(m)
        P = self.rest[y, x].astype(np.float64)
        dd, i = line.tree.query(P, workers=4)
        k = dd < reach * 1.6 + .006
        y, x, P, i = y[k], x[k], P[k], i[k]
        s = line.S[i] + np.einsum("nd,nd->n", P - line.P[i], line.T[i])
        return y, x, D[y, x].astype(np.float64), s, i

    def draw(self, name, strokes, skip=()):
        """strokes: list of dicts with kind and numbers in millimetres. skip: zones the line does not cross."""
        reach = max(s.get("reach", 8) for s in strokes) * 1e-3
        y, x, d, s, i = self.near(name, reach)
        if not len(y):
            return
        if len(skip):
            k = ~np.isin(self.zone[y, x], skip)
            y, x, d, s = y[k], x[k], d[k], s[k]
        d, s = d * 1e3, s * 1e3  # millimetres
        h, dk = np.zeros(len(d)), np.zeros(len(d))
        rng = np.random.default_rng(abs(hash_(name)) % 2**32)
        px = self.px * 1e3
        Q = self.template()[y, x] if any("only" in q for q in strokes) else None
        for q in strokes:
            a, b = STROKES[q["kind"]](d, s, q, px, rng)
            if "only" in q:
                k = q["only"](Q)
                a, b = a * k, b * k
            h += a
            dk += b
        self.H[y, x] += (h * 1e-3).astype(np.float32)
        self.dark[y, x] = np.maximum(self.dark[y, x], np.clip(dk, 0, 1).astype(np.float32))

    def normal(self, strength=1.0):
        import cv2

        H = geom.dilate(self.H[..., None], self.mask, 6)[..., 0]
        gx = cv2.Sobel(H, cv2.CV_32F, 1, 0, ksize=3, scale=1 / 8) / self.px
        gy = -cv2.Sobel(H, cv2.CV_32F, 0, 1, ksize=3, scale=1 / 8) / self.px
        g = np.stack([gx, gy], -1) * strength
        g = np.clip(g, -2.2, 2.2)
        nz = 1 / np.sqrt(1 + (g ** 2).sum(-1))
        n = np.stack([-g[..., 0] * nz, -g[..., 1] * nz, nz], -1)
        n = np.where(self.mask[..., None], n, [0, 0, 1])
        img = np.clip(n * 127.5 + 127.5 + .5, 0, 255).astype(np.uint8)
        return geom.dilate(img, self.mask, max(6, self.size // 256))

    def shade(self, vertex_ao, size=1024):
        import cv2

        a = self.at(vertex_ao)
        s = max(1.0, .0012 / self.px)
        low = cv2.GaussianBlur(self.H, (0, 0), s)
        cav = np.clip((low - self.H) / .0009, 0, 1) * .55
        a = np.clip(a * (1 - cav) * (1 - .75 * self.dark), 0, 1)
        a = np.where(self.mask, a, 1)
        img = (a * 255 + .5).astype(np.uint8)
        img = geom.dilate(img[..., None], self.mask, max(6, self.size // 256)).reshape(self.size, self.size)
        return cv2.resize(img, (size, size), interpolation=cv2.INTER_AREA) if size < self.size else img


def hash_(s):
    import zlib

    return zlib.crc32(str(s).encode())


def _bump(x, w):
    return np.exp(-.5 * (x / w) ** 2)


def _n1(s, scale, seed):
    """Smooth random number along a line, about -1..1."""
    P = np.stack([np.asarray(s) / scale, np.full(np.shape(s), seed * 7.31), np.zeros(np.shape(s))], 1)
    return noise.fbm(P, 1.0, 3, seed=seed % 1000) * 1.6


def st_run(d, s, q, px, rng):
    """A row of stitches at distance d from the line: threads lie in a small dent. d, gap in mm"""
    at, L, gap, w = q.get("d", 0), q.get("length", 2.6), q.get("gap", .55), q.get("w", .28)
    x = d - at + .10 * _n1(s, 40, 11 + int(at * 10))
    ph = (s / (L + gap)) % 1.0 * (L + gap) - gap / 2
    along = smoothstep(0, .35, ph) * smoothstep(0, .35, L - ph)
    wide = max(w, .42 * px)
    thread = .34 * _bump(x, wide) * along
    dent = -.46 * _bump(x, 1.0) * q.get("dent", 1.0)
    hole = .5 * _bump(x, max(.3, .45 * px)) * (1 - along)
    puck = 0
    if q.get("pucker", 1):
        k = q.get("pucker", 1)
        wob = np.sin(2 * np.pi * (s / 7.5 + .8 * _n1(s, 25, 5))) * (.6 + .5 * _n1(s, 60, 9))
        puck = .10 * k * wob * np.exp(-np.abs(x) / 3.2)
    return thread + dent + puck, .5 * _bump(x, .7) * (1 - .55 * along) + .5 * hole


def st_zigzag(d, s, q, px, rng):
    at, W, P = q.get("d", 0), q.get("wide", 4.0), q.get("length", 2.2)
    x = d - at
    tri = np.abs(((s / (2 * P)) % 1.0) * 2 - 1) * W - W / 2
    k = np.hypot(1, W / P)
    dist = np.abs(x - tri) / k
    m = np.abs(x) < W / 2 + .4
    return .24 * _bump(dist, max(.26, .42 * px)) * m - .10 * _bump(x, W / 2.2), .15 * _bump(x, W / 2) * m


def st_flatlock(d, s, q, px, rng):
    """Flat sports seam: a raised ribbon of threads with two needle rows."""
    at, W = q.get("d", 0), q.get("wide", 5.0)
    x = d - at
    body = smoothstep(W / 2 + .5, W / 2 - .3, np.abs(x))
    threads = .10 * np.sin(2 * np.pi * (s / 1.15 + .35 * np.abs(x) / W)) * np.clip(1.15 / (2.5 * px), 0, 1)
    rows = _bump(np.abs(x) - W * .30, max(.28, .4 * px)) * (.12 + .10 * np.sin(2 * np.pi * s / 2.3) * np.clip(2.3 / (2.5 * px), 0, 1))
    edge = -.16 * _bump(np.abs(x) - W / 2 - .35, .45)
    mid = -.12 * _bump(x, .4)
    return body * (.34 + threads) + rows + edge + mid, .32 * _bump(np.abs(x) - W / 2 - .3, .5)


def st_seam(d, s, q, px, rng):
    """Plain seam: a narrow valley between two softly rounded edges, with puckers across it."""
    at, k = q.get("d", 0), q.get("deep", 1.0)
    x = d - at
    w = max(.42, .5 * px)
    v = -.55 * k * _bump(x, w) + .16 * k * (_bump(np.abs(x) - 1.5, 1.0))
    wob = np.sin(2 * np.pi * (s / 6.5 + .9 * _n1(s, 22, 3))) * (.5 + .6 * _n1(s, 50, 4))
    return v + .09 * q.get("pucker", 1) * wob * np.exp(-np.abs(x) / 3.5), .75 * k * _bump(x, w * 1.15)


def st_groove(d, s, q, px, rng):
    """Moulded or taped joint: a clean line."""
    at, k, w = q.get("d", 0), q.get("deep", 1.0), max(q.get("w", .5), .5 * px)
    x = d - at
    return -.6 * k * _bump(x, w), .8 * k * _bump(x, w * 1.1)


def st_zip(d, s, q, px, rng):
    """Closed coil zip: tapes on both sides, a row of teeth in the middle."""
    w = q.get("w", 4.5)
    a = np.abs(d)
    tape = .25 * smoothstep(w + .3, w - .3, a) + .5 * smoothstep(3.2, 2.7, a) * smoothstep(1.4, 1.9, a)
    f = np.clip(1.5 / (2.2 * px) - .2, 0, 1)
    teeth = smoothstep(1.9, 1.3, a) * (.55 + .30 * f * np.sign(np.sin(2 * np.pi * s / 1.5 + np.pi * (d > 0))) * np.abs(np.sin(2 * np.pi * s / 1.5)) ** .4)
    return tape + teeth, .6 * _bump(a - 2.3, .35) + .35 * _bump(a - w, .4)


def st_piping(d, s, q, px, rng):
    at, w = q.get("d", 0), q.get("w", 1.3)
    x = (d - at) / w
    return .9 * w * np.sqrt(np.clip(1 - x * x, 0, 1)), .4 * _bump(np.abs(x) - 1.15, .22)


def st_rib(d, s, q, px, rng):
    """Knitted ribs across a band between d0 and d1 (they run away from the edge)."""
    a, b, p, k = q["d0"], q["d1"], q.get("period", 2.6), q.get("deep", .32)
    m = smoothstep(a - .4, a + .4, d) * smoothstep(b + .4, b - .4, d)
    c = np.cos(2 * np.pi * s / p)
    prof = np.sign(c) * np.abs(c) ** .6
    rows = .04 * np.sin(2 * np.pi * d / 1.1) * np.clip(1.1 / (2.5 * px), 0, 1)
    f = np.clip(p / (2.6 * px) - .1, 0, 1)
    return m * f * (.5 * k * prof + rows), m * f * .42 * np.clip(-prof, 0, 1)


def st_elastic(d, s, q, px, rng):
    """Woven elastic: fine ridges along the band, tiny ribs across, a firm edge."""
    a, b = q["d0"], q["d1"]
    m = smoothstep(a - .3, a + .3, d) * smoothstep(b + .3, b - .3, d)
    f = np.clip(1.0 / (1.6 * px) - .25, 0, 1)
    ridges = .11 * np.sin(2 * np.pi * d / 1.5) * np.clip(1.5 / (2.2 * px) - .2, 0, 1)
    ribs = .07 * np.cos(2 * np.pi * s / 1.25) * f
    edge = .14 * (_bump(d - a - 1.0, .8) + _bump(d - b + 1.0, .8))
    return m * (ridges + ribs + edge), 0 * d


def st_gather(d, s, q, px, rng):
    """Little folds that start at a band and fade out. side +1: towards larger d."""
    at, L, p, k = q.get("d", 0), q.get("long", 14), q.get("period", 8), q.get("deep", .5)
    x = d - at
    m = smoothstep(-.4, .8, x) * np.exp(-np.maximum(x, 0) / (L * (.65 + .5 * np.clip(_n1(s, 9, 21) + .3, -.5, 1))))
    w = np.sin(2 * np.pi * (s / p + 1.1 * _n1(s, 3.2 * p, 13) + .02 * x * _n1(s, 5 * p, 17)))
    w = np.sign(w) * np.abs(w) ** .8
    a = np.clip(.65 + .8 * _n1(s, 6 * p, 19), .1, 1.5)
    return k * m * a * w * .5, .12 * m * a * np.clip(-w, 0, 1)


def finger_creases(cv, g, finger, u, deg, du, ddeg, lam, amp, turn, seed, long):
    bd = g.bd
    o, e0, e1 = (np.asarray(v, float).reshape(3) for v in bd.axis(finger, np.array(float(u) - 1e-3)))
    ax = np.cross(e0, e1)
    y, x = np.nonzero(cv.mask)
    Q = cv.template()[y, x].astype(np.float64)
    for side in (1, -1):
        d = Q * [side, 1, 1] - o
        k = np.nonzero((d ** 2).sum(1) < (.015 + 2 * du) ** 2)[0]
        d = d[k]
        a = d @ ax
        ang = (np.degrees(np.arctan2(d @ e1, d @ e0)) - deg + 180) % 360 - 180
        env = np.exp(-(a / du) ** 2 - (ang / ddeg) ** 2)
        m = (env > .03) & (np.hypot(d @ e0, d @ e1) < .016)
        if not m.any():
            continue
        b = np.radians(ang) * .009
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        S = seed * 13 + (5 if side < 0 else 0)
        P = np.stack([(b * c - a * s)[m] / (lam * long), (a * c + b * s)[m] / lam, np.full(m.sum(), S * 1.7)], 1)
        w = noise.fbm(noise.warp(P, .7, .3, 2, seed=S), .62, 2, seed=S) * 2.0
        h = .62 * w + .38 * (.5 - np.sqrt(w * w + .015))
        cv.H[y[k[m]], x[k[m]]] += (h * env[m] * amp * 1e-3).astype(np.float32)


def creases(cv, g, chart, u, deg, du, ddeg, lam, amp, turn, mirror, seed, long):
    """Irregular small folds on a limb or the trunk, see Garment.crease."""
    bd = g.bd
    y, x = np.nonzero(cv.mask)
    Q = cv.template()[y, x].astype(np.float64)
    for side in ((1, -1) if mirror else (1,)):
        q = Q * [side, 1, 1]
        if chart == "arm":
            from .lines import arm_u

            k = np.nonzero(np.abs(q[:, 0] - .36) < .32)[0]
            k = k[(q[k, 0] > .12)]
            t = arm_u(bd, q[k])
            a = (t - u) * .26
        else:
            k = np.nonzero((np.abs(q[:, 1] - u) < 2.6 * du) & ((q[:, 0] > -.02) | (chart != "leg")))[0]
            t = q[k, 1]
            a = t - u
        k, t, a = (v[np.abs(a) < 2.6 * du] for v in (k, t, a))
        if not len(k):
            continue
        o, e0, e1 = bd.axis(chart, t)
        d = q[k] - o
        ang = np.degrees(np.arctan2(np.einsum("nd,nd->n", d, e1), np.einsum("nd,nd->n", d, e0)))
        ang = (ang - deg + 180) % 360 - 180
        r = np.linalg.norm(d - np.einsum("nd,nd->n", d, np.cross(e0, e1))[:, None] * np.cross(e0, e1), axis=1)
        b = np.radians(ang) * np.median(r)
        env = np.exp(-(a / du) ** 2 - (ang / ddeg) ** 2)
        m = env > .02
        if not m.any():
            continue
        c, s = np.cos(np.radians(turn)), np.sin(np.radians(turn))
        across, along = a * c + b * s, b * c - a * s
        S = seed * 17 + (5 if side < 0 else 0)
        P = np.stack([along[m] / (lam * long), across[m] / lam, np.full(m.sum(), S * 3.7)], 1)
        w = noise.fbm(noise.warp(P, .7, .35, 2, seed=S), .62, 2, seed=S) * 2.0
        big = noise.fbm(P * [1, .33, 1], .5, 2, seed=S + 3)
        h = (.62 * w + .38 * (.5 - np.sqrt(w * w + .015))) * np.clip(.75 + 1.3 * big, .1, 1.6)
        cv.H[y[k[m]], x[k[m]]] += (h * env[m] * amp * 1e-3).astype(np.float32)


STROKES = {"run": st_run, "zigzag": st_zigzag, "flatlock": st_flatlock, "seam": st_seam, "groove": st_groove, "piping": st_piping, "zip": st_zip, "rib": st_rib, "elastic": st_elastic, "gather": st_gather}


# ---------------------------------------------------------------- fewer triangles


def skin_only(sh, uvF, n_main):
    """The garment as one plain sheet for the coarse tiers: no steps, no folded-in hems. The first n_main faces of the shell are the sheet itself."""
    f, uf = sh.F[:n_main].astype(np.int64), uvF[:n_main].astype(np.int64)
    n = sh.src.max() + 1
    isl = flat.panels(uvF, int(uvF.max()) + 1)[:n_main]
    main = np.unique(f)
    # the highest point over every sheet point: the one its neighbours climb to
    h = np.einsum("nd,nd->n", sh.V[main] - sh.base[sh.src[main]], sh.normal[sh.src[main]])
    o = main[np.argsort(h, kind="stable")]
    top = np.full(n, -1, np.int64)
    top[sh.src[o]] = o
    F = top[sh.src[f]]
    allf, alluf = sh.F.astype(np.int64), uvF.astype(np.int64)
    ai = np.repeat(flat.panels(uvF, int(uvF.max()) + 1), 4)
    k = top[sh.src[allf.ravel()]] == allf.ravel()
    key = sh.src[allf.ravel()][k].astype(np.int64) * (ai.max() + 1) + ai[k]
    ku, first = np.unique(key, return_index=True)
    val = alluf.ravel()[k][first]
    want = sh.src[f.ravel()].astype(np.int64) * (ai.max() + 1) + np.repeat(isl, 4)
    j = np.minimum(np.searchsorted(ku, want), len(ku) - 1)
    U = np.where(ku[j] == want, val[j], uf.ravel()).reshape(-1, 4)
    return F.astype(np.int32), U.astype(np.int32)


def lods(sh, uv, uvF, region, n_main, area, importance=None, budget=(20000, 4500, 1300)):
    """F2..F4 with uv faces and regions."""
    V, out = sh.V, {}
    k = np.clip((area / 1.0) ** .72, .035, 1.0)
    F0, U0 = skin_only(sh, uvF, n_main)
    for t, full, least in ((2, budget[0], 1500), (3, budget[1], 420), (4, budget[2], 150)):
        f, uf, rg = (sh.F, uvF, region) if t == 2 else (F0, U0, region[:n_main])
        want = int(max(full * k, least))
        if int((1 + (f[:, 2] != f[:, 3])).sum()) > want:
            ids, inv = np.unique(f, return_inverse=True)
            uids, uinv = np.unique(uf, return_inverse=True)
            L = lod.simplify(V[ids], inv.reshape(-1, 4), uv[uids], uinv.reshape(-1, 4), target=want, fmat=rg, importance=None if importance is None else importance[ids], normal_limit=.2 if t < 4 else 0.0, border_weight=6.0 if t < 4 else 2.0)
            n = len(L.F) if L.F.shape[1] == 3 else int((1 + (L.F[:, 2] != L.F[:, 3])).sum())
            if t > 2 and n > 1.4 * want:  # many small panels hold it back: let their borders go
                L = lod.simplify(V[ids], inv.reshape(-1, 4), uv[uids], uinv.reshape(-1, 4), target=want, fmat=None, normal_limit=0.0, border_weight=.5)
            f, uf, rg = ids[L.vertices[L.F]], uids[L.uvs[L.uvF]], rg[L.face_source]
        if t > 2 and len(f) > len(out[f"F{t - 1}"]):  # never heavier than the tier above
            f, uf, rg = (out[f"{a}{t - 1}"] for a in ("F", "uvF", "region"))
        out |= {f"F{t}": f.astype(np.int32), f"uvF{t}": uf.astype(np.int32), f"region{t}": rg}
    return out
