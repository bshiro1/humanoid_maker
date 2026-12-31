"""Tools that draw cloth from its threads: yarns are laid as tubes, stitches as loops, scales and sequins as overlapping stamps.

Every picture repeats without a seam and has a true size. `Cloth` collects height (metres), brightness or colour, roughness, metal and
alpha at double resolution; `finish` turns that into the maps that hm/outfit/fabric.py reads. Used by fabric_made.py."""
import cv2
import numba as nb
import numpy as np

EMPTY = -1.0  # height where there is no thread


@nb.njit(cache=True, fastmath=True, parallel=True)
def _tubes(P, R, L, K, start, flat, px, W, H, z, across, along, who):
    bands = 16
    step = (H + bands - 1) // bands
    for b in nb.prange(bands):
        lo, hi = b * step, min(H, (b + 1) * step)
        for k in range(len(start) - 1):
            for i in range(start[k], start[k + 1] - 1):
                x0, y0, z0, r0 = P[i, 0], P[i, 1], P[i, 2], R[i]
                dx, dy, dz, dr = P[i + 1, 0] - x0, P[i + 1, 1] - y0, P[i + 1, 2] - z0, R[i + 1] - r0
                r = max(r0, r0 + dr)
                ll = max(dx * dx + dy * dy, 1e-18)
                for yy in range(int(np.floor((min(y0, y0 + dy) - r) / px)), int(np.ceil((max(y0, y0 + dy) + r) / px)) + 1):
                    iy = yy % H
                    if iy < lo or iy >= hi:
                        continue
                    cy = (yy + .5) * px - y0
                    for xx in range(int(np.floor((min(x0, x0 + dx) - r) / px)), int(np.ceil((max(x0, x0 + dx) + r) / px)) + 1):
                        cx = (xx + .5) * px - x0
                        u = min(max((cx * dx + cy * dy) / ll, 0.0), 1.0)
                        ex, ey = cx - u * dx, cy - u * dy
                        rr = r0 + u * dr
                        d2 = ex * ex + ey * ey
                        if d2 >= rr * rr:
                            continue
                        h = z0 + u * dz + np.sqrt(1 - d2 / (rr * rr)) * rr * flat
                        ix = xx % W
                        if h > z[iy, ix]:
                            z[iy, ix] = h
                            across[iy, ix] = np.sqrt(d2) / rr * (1.0 if dx * ey - dy * ex > 0 else -1.0)
                            along[iy, ix] = L[i] + u * (L[i + 1] - L[i])
                            who[iy, ix] = K[k]


@nb.njit(cache=True, fastmath=True)
def _hairs(P, start, half, strength, W, H, out):
    for k in range(len(start) - 1):
        for i in range(start[k], start[k + 1] - 1):
            x0, y0 = P[i, 0], P[i, 1]
            dx, dy = P[i + 1, 0] - x0, P[i + 1, 1] - y0
            ll = max(dx * dx + dy * dy, 1e-9)
            for yy in range(int(np.floor(min(y0, y0 + dy) - half - 1)), int(np.ceil(max(y0, y0 + dy) + half + 1)) + 1):
                for xx in range(int(np.floor(min(x0, x0 + dx) - half - 1)), int(np.ceil(max(x0, x0 + dx) + half + 1)) + 1):
                    cx, cy = xx + .5 - x0, yy + .5 - y0
                    u = min(max((cx * dx + cy * dy) / ll, 0.0), 1.0)
                    d = np.sqrt((cx - u * dx) ** 2 + (cy - u * dy) ** 2)
                    c = min(max(half + .5 - d, 0.0), min(1.0, 2 * half)) * strength[k]
                    if c > out[yy % H, xx % W]:
                        out[yy % H, xx % W] = c


def flat_list(lines):
    """Polylines (list of (n, d) arrays) as one array plus where each one starts."""
    return np.concatenate(lines).astype(np.float64), np.r_[0, np.cumsum([len(x) for x in lines])].astype(np.int64)


def field(shape, long, short=None, seed=0, angle=0.0, power=2.0):
    """Repeating smooth random field, mean 0 and spread 1. long, short: size of its blobs in pixels along and across `angle` (degrees from the x axis)."""
    H, W = shape
    short = long if short is None else short
    fy, fx = np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None]
    a = np.radians(angle)
    u, v = fx * np.cos(a) + fy * np.sin(a), -fx * np.sin(a) + fy * np.cos(a)
    g = np.exp(-((u * u * long * long + v * v * short * short) * 2.2) ** (power / 2))
    w = np.fft.rfft2(np.random.default_rng(seed).standard_normal((H, W)).astype(np.float32))
    x = np.fft.irfft2(w * g, (H, W)).astype(np.float32)
    return (x - x.mean()) / max(x.std(), 1e-9)


def rough_field(shape, coarse, fine, seed=0, beta=1.0):
    """Repeating fractal field between two sizes in pixels."""
    H, W = shape
    f = np.hypot(np.fft.fftfreq(H)[:, None], np.fft.rfftfreq(W)[None])
    g = np.where(f > 0, 1 / np.maximum(f, 1 / coarse) ** beta, 0) * np.exp(-(f * fine) ** 2)
    x = np.fft.irfft2(np.fft.rfft2(np.random.default_rng(seed).standard_normal((H, W)).astype(np.float32)) * g, (H, W)).astype(np.float32)
    return (x - x.mean()) / max(x.std(), 1e-9)


def blur(x, s):
    """Gaussian blur of a repeating picture, s in pixels."""
    if s < .3:
        return x
    k = int(np.ceil(3 * s))
    if s > 12:  # large blurs do not need every pixel
        f = int(max(1, s // 5))
        H, W = x.shape[:2]
        y = cv2.resize(x, (max(W // f, 8), max(H // f, 8)), interpolation=cv2.INTER_AREA)
        return cv2.resize(blur(y, s * y.shape[1] / W), (W, H), interpolation=cv2.INTER_LINEAR)
    p = np.pad(x, [(k, k), (k, k)] + [(0, 0)] * (x.ndim - 2), mode="wrap")
    return cv2.GaussianBlur(p, (0, 0), s)[k:-k, k:-k].astype(np.float32)


class Cloth:
    """n: pixels of the finished picture, size: metres of its width, tall: metres of its height."""

    def __init__(self, n, size, tall=None, ss=2, seed=0):
        self.size, self.tall, self.ss = size, tall or size, ss
        self.W = n * ss
        self.H = int(round(n * self.tall / size / 2) * 2) * ss
        self.px = size / self.W
        self.shape = (self.H, self.W)
        self.seed = seed
        self.rng = np.random.default_rng(seed)
        self.lines, self.meta = [], []
        self.z = np.full(self.shape, EMPTY, np.float32)
        self.across, self.along = np.zeros(self.shape, np.float32), np.zeros(self.shape, np.float32)
        self.who = np.full(self.shape, -1, np.int32)

    def xy(self):
        return np.meshgrid((np.arange(self.W, dtype=np.float32) + .5) * self.px, (np.arange(self.H, dtype=np.float32) + .5) * self.px)

    def lay(self, lines, radius, ids=None, flat=.8, lengths=None):
        """Lay yarns: list of (n, 3) points in metres; radius: number, one per line or list of arrays."""
        P, st = flat_list(lines)
        if np.isscalar(radius):
            R = np.full(len(P), float(radius))
        elif len(np.shape(radius[0])) == 0:
            R = np.repeat(np.asarray(radius, float), np.diff(st))
        else:
            R = np.concatenate(radius).astype(float)
        if lengths is None:
            d = np.r_[0, np.linalg.norm(np.diff(P, axis=0), axis=1)]
            d[st[:-1]] = 0
            L = np.cumsum(d)
            L -= np.repeat(L[st[:-1]], np.diff(st))
        else:
            L = np.concatenate(lengths).astype(float)
        K = np.arange(len(lines), dtype=np.int64) if ids is None else np.asarray(ids, np.int64)
        _tubes(P, R, L, K, st, float(flat), self.px, self.W, self.H, self.z, self.across, self.along, self.who)
        self.radius = float(np.median(R))
        return self

    covered = property(lambda s: s.who >= 0)

    def yarn(self, twist=.004, plies=2, groove=.22, fibre=.10, colour=.14, vary=.05, long=.0016, fine=.00005, counter=.25):
        """Plies and fibres on the laid yarns. Returns brightness (1 = mean)."""
        r, m = self.radius, self.covered
        n = int(self.who.max()) + 1
        ph = self.rng.random(n).astype(np.float32)
        w = np.where(m, self.who, 0)
        th = np.arcsin(np.clip(self.across, -.999, .999))
        turn = self.along / twist + ph[w]
        if plies:
            g = np.abs(np.cos(plies / 2 * (th + 2 * np.pi * turn)))
            self.z += np.where(m, r * groove * (g ** .55 - 1), 0).astype(np.float32)
            shade = .72 + .28 * g ** .5
        else:
            shade = 1.0
        S = field((1024, 1024), 1024 * .12, 1024 * .012, self.seed + 5)  # streaks: x along the yarn, y around it
        u = self.along / (long * 8) + ph[w] * 7.3
        v = (th / np.pi * r * np.pi + counter * (self.along * r * 2 * np.pi / twist)) / (fine * 80) + ph[w] * 3.1
        s = cv2.remap(S, ((u % 1) * 1024).astype(np.float32), ((v % 1) * 1024).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        s = np.where(m, s, 0).astype(np.float32)
        self.z += r * fibre * s * np.cos(th)
        vy = (1 + vary * self.rng.standard_normal(n)).astype(np.float32)
        slow = cv2.remap(S, ((u * .13 % 1) * 1024).astype(np.float32), ((ph[w] * 5 % 1) * 1024).astype(np.float32), cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
        self.streak = s
        return np.where(m, shade * (1 + colour * s) * vy[w] * (1 + vary * .8 * slow), 1).astype(np.float32)

    def hairs(self, count, length=(.001, .004), width=.000018, curl=1.0, direction=None, spread=180.0, strength=(.2, .7), steps=9):
        """Loose fibres lying on the cloth: coverage 0..1."""
        rng = self.rng
        n = steps
        ln = rng.uniform(*length, count) / self.px
        a = np.radians((rng.uniform(-spread, spread, count) if direction is None else direction + rng.normal(0, spread, count)))
        bend = np.cumsum(rng.normal(0, .16 * curl, (count, n - 1)) + rng.normal(0, .22 * curl, (count, 1)), axis=1)
        t = a[:, None] + bend
        d = np.stack([np.cos(t), np.sin(t)], -1) * (ln / (n - 1))[:, None, None]
        P = np.concatenate([np.zeros((count, 1, 2)), np.cumsum(d, 1)], 1) + (rng.random((count, 1, 2)) * [self.W, self.H])
        out = np.zeros(self.shape, np.float32)
        _hairs(P.reshape(-1, 2), np.arange(count + 1, dtype=np.int64) * n, max(width / self.px / 2, .12), rng.uniform(*strength, count) * min(1.0, width / self.px + .35), self.W, self.H, out)
        return out

    def stamp(self, centres, half, f, ids=None):
        """Overlapping pieces. f(u, v, k) -> (inside, height): u, v metres from the centre (v down). Keeps the local coordinates in .across/.along."""
        hw, hh = half
        nx, ny = int(np.ceil(hw / self.px)), int(np.ceil(hh / self.px))
        for k, (cx, cy) in enumerate(centres):
            ix, iy = np.arange(int(cx / self.px) - nx, int(cx / self.px) + nx + 1), np.arange(int(cy / self.px) - ny, int(cy / self.px) + ny + 1)
            u, v = np.meshgrid(((ix + .5) * self.px - cx).astype(np.float32), ((iy + .5) * self.px - cy).astype(np.float32))
            m, z = f(u, v, k)
            I = np.ix_(iy % self.H, ix % self.W)
            old = self.z[I]
            m = m & (z > old)
            self.z[I] = np.where(m, z, old)
            for buf, val in ((self.across, u), (self.along, v), (self.who, k if ids is None else ids[k])):
                buf[I] = np.where(m, val, buf[I])
        return self


def finish(c, h, tone, rough=.8, alpha=None, metal=None, shade=((1.0, .9),), slope_limit=2.5, deep=0.0, dark=None):
    """Maps at the final size. tone: brightness (H, W) or linear colour (H, W, 3). shade: ((size in metres or in yarn radii if > .05, strength), ...)."""
    px, ss = c.px, c.ss
    h = h.astype(np.float32)
    hole = h < EMPTY / 2
    if hole.any() and not hole.all():  # a gap between the threads: look a little way into the dark
        h = np.where(hole, np.percentile(h[~hole], .5) - .5 * getattr(c, "radius", 3 * px), h).astype(np.float32)
    if alpha is not None:  # gaps lie `deep` metres below the threads
        lo = float(h[alpha > .5].min()) if (alpha > .5).any() else 0
        h = np.where(alpha > .02, np.maximum(h, lo - deep), lo - deep).astype(np.float32)
    occ = np.ones(c.shape, np.float32)
    for size, k in shade:
        s = size if size < .05 else size * getattr(c, "radius", 3 * px)
        occ *= 1 / (1 + k * 2.2 * np.maximum(blur(h, s / px) - h, 0) / s)
    tone = np.asarray(tone, np.float32)
    if tone.ndim == 2:
        tone = tone[..., None].repeat(3, 2)
    if dark is None:
        col = tone * occ[..., None]
    else:  # shade tinted by light that bounced between the threads
        col = tone * (occ[..., None] ** np.asarray(dark, np.float32))
    sx = np.clip((np.roll(h, -1, 1) - np.roll(h, 1, 1)) / (2 * px), -slope_limit, slope_limit)
    sy = np.clip(-(np.roll(h, -1, 0) - np.roll(h, 1, 0)) / (2 * px), -slope_limit, slope_limit)
    size = (c.W // ss, c.H // ss)
    fit = lambda x: cv2.resize(np.asarray(x, np.float32), size, interpolation=cv2.INTER_AREA)
    r = np.broadcast_to(np.asarray(rough, np.float32), c.shape)
    if alpha is None:
        S, col = np.stack([fit(sx), fit(sy)], -1), fit(col)
    else:
        a = np.asarray(alpha, np.float32)
        A = fit(a)
        w = np.maximum(A, 1e-3)
        S, col = np.stack([fit(sx * a), fit(sy * a)], -1) / w[..., None], fit(col * a[..., None]) / w[..., None]
        near = blur(np.concatenate([col * A[..., None], A[..., None]], -1), 6)  # the colour runs on under the gaps, so filtered edges stay clean
        col = np.where(A[..., None] > .05, col, near[..., :3] / np.maximum(near[..., 3:], 1e-3))
        alpha = A
    nz = 1 / np.sqrt(1 + (S ** 2).sum(-1))
    out = dict(albedo=np.clip(col, 0, 1), normal=np.stack([-S[..., 0] * nz, -S[..., 1] * nz, nz], -1), rough=np.clip(fit(r), .03, 1), height=fit(h), size=c.size)
    if alpha is not None:
        out["alpha"] = np.clip(alpha, 0, 1)
    if metal is not None:
        out["metal"] = np.clip(fit(np.broadcast_to(np.asarray(metal, np.float32), c.shape)), 0, 1)
    return out


# ---------------------------------------------------------------- weaving and knitting
PLAIN = [[1, 0], [0, 1]]
TWILL = [[1, 1, 0, 0], [0, 1, 1, 0], [0, 0, 1, 1], [1, 0, 0, 1]]  # 2/2
TWILL31 = [[1, 1, 1, 0], [1, 1, 0, 1], [1, 0, 1, 1], [0, 1, 1, 1]]
BASKET = [[1, 1, 0, 0], [1, 1, 0, 0], [0, 0, 1, 1], [0, 0, 1, 1]]


def weave(c, ends, picks, M, rw=.5, rf=.5, amp=.55, flat=.75, jitter=.05, slub=.05, wander=.10, per=4, gaps=None, start_z=0.0):
    """Woven cloth: `ends` upright yarns (ids 0..), `picks` across (ids ends..). M[i][j] = 1 where the upright yarn lies on top. rw, rf: yarn radius in units of the yarn distance."""
    M = np.asarray(M)
    mi, mj = M.shape
    assert ends % mj == 0 and picks % mi == 0, "the weave must repeat"
    rng = c.rng
    pw, pf = c.size / ends, c.tall / picks
    r0 = .5 * (rw * pw + rf * pf)

    def yarns(n, m, length, step, up, r, other):
        k = np.arange(m * per + 1) / per  # in crossings
        i = np.floor(k - .5).astype(int)
        f = k - .5 - i
        f = f * f * (3 - 2 * f)
        z = up[:, i % up.shape[1]] * (1 - f) + up[:, (i + 1) % up.shape[1]] * f
        z = z[np.arange(n) % up.shape[0]]
        s = k * other
        w = np.zeros((n, len(k)))
        rad = np.zeros((n, len(k)))
        for q in (1, 2, 3, 5, 8, 13):
            a, b = rng.random((2, n, 1)) * 2 * np.pi
            w += np.sin(2 * np.pi * q * s / length + a) / np.sqrt(q)
            rad += np.sin(2 * np.pi * q * 2 * s / length + b)
        x = (np.arange(n)[:, None] + .5) * step + rng.normal(0, jitter, (n, 1)) * step + w * wander * step * .5
        return s, x, z * amp * r0 + start_z, r * step * (1 + slub * rad / 1.7)

    up = np.where(M, 1.0, -1.0)
    s, x, z, R = yarns(ends, picks, c.tall, pw, up.T, rw, pf)
    warp = np.stack([x, np.broadcast_to(s, x.shape), z], -1)
    s2, y, z2, R2 = yarns(picks, ends, c.size, pf, -up, rf, pw)
    weft = np.stack([np.broadcast_to(s2, y.shape), y, z2], -1)
    lines, rad = list(warp) + list(weft), list(R) + list(R2)
    ids = np.arange(ends + picks)
    if gaps is not None:
        keep = [i for i in ids if not gaps(i)]
        lines, rad, ids = [lines[i] for i in keep], [rad[i] for i in keep], ids[keep]
    c.lay(lines, rad, ids, flat)
    c.radius = r0
    c.ends = ends
    return c


def knit(c, cols, rows, r=.27, side=None, place=None, alpha=.20, beta=1.0, depth=.55, flat=.85, per=22, jitter=.03, base=None, tuck=None):
    """Knitted cloth. side(row, col) -> +1 knit (V) or -1 purl. place(col, y) -> x of the column's middle and its height. Stitch ids = row * cols + col."""
    s, h = c.size / cols, c.tall / rows
    rng = c.rng
    th = np.linspace(0, 2 * np.pi, per + 1)
    ox = s * (th / (2 * np.pi) - .5) + alpha * s * np.sin(2 * th)
    oy = beta * h * np.cos(th)  # rows run downwards in the picture: the foot of a loop is at the bottom
    oz = -np.cos(2 * th)
    j, i = np.meshgrid(np.arange(cols), np.arange(rows))
    i, j = i.ravel(), j.ravel()
    sd = np.ones(len(i)) if side is None else np.array([side(a, b) for a, b in zip(i, j)], float)
    stretch = np.ones(len(i)) if tuck is None else np.array([tuck(a, b) for a, b in zip(i, j)], float)
    y = (i[:, None] + .5) * h + oy[None] * stretch[:, None] + rng.normal(0, jitter, (len(i), 1)) * h
    if place is None:
        cx, cz = np.broadcast_to((j[:, None] + .5) * s, y.shape), np.zeros(y.shape)
        scale = 1.0
    else:
        cx, cz, scale = place(j[:, None], y, i[:, None])
    x = cx + ox[None] * scale * (1 + rng.normal(0, jitter, (len(i), 1)))
    rad = r * s
    z = cz + sd[:, None] * oz[None] * depth * rad
    P = np.stack([x, y, z], -1)
    ln = np.linalg.norm(np.diff(P, axis=1), axis=2).sum(1).mean()
    off = (i * cols + j)[:, None] * ln + np.linspace(0, ln, per + 1)[None]
    R = [np.full(per + 1, rad * (1 + rng.normal(0, .025))) for _ in range(len(P))]
    c.lay(list(P), R, i * cols + j, flat, list(off))
    c.radius = rad
    c.cols, c.rows = cols, rows
    return c
