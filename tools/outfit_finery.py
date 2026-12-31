"""Round goggles for the eyes and for the forehead, flowers and ribbons for the hair. Build them with outfit_things.py."""
from scipy.ndimage import gaussian_filter1d

from outfit_gear import leather_marks
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, LEFT, UP, band, basis, cap, cut, dataclasses, geom, grid, lathe, loop_over, mirror, np, old_metal, oval, skin, smooth_curve, solid, studs, taut, thing, tube  # noqa: E501

V3 = lambda *a: np.array(a, float)
HD = dict(slot="head", moves="rigid", bone="head", gap=.0015)


# ---------------------------------------------------------------- goggles: two metal rims with thick glass on leather cups, a strap around the head
def goggles(metal=("brass", "#a5813f"), leather="#4b2f1d", lens="#39443d", dark=.42, on="eyes"):
    """on: "eyes", or "brow": pushed up on the forehead, over the hair."""
    brow = on == "brow"
    lean = np.radians(22 if brow else 0)
    R = np.array([[1, 0, 0], [0, np.cos(lean), np.sin(lean)], [0, -np.sin(lean), np.cos(lean)]])  # columns: right, up and out of the frame the goggles are made in
    R = np.stack([V3(1, 0, 0), V3(0, np.cos(lean), -np.sin(lean)), V3(0, np.sin(lean), np.cos(lean))], 1)
    base = V3(0, 1.672, .085) if brow else V3(0, 1.6005, 0)
    S = solid("head")

    def depth(x, y):
        """How far the skin reaches out at (x, y) of that frame"""
        P = np.stack([x, y, np.full(np.shape(x), .30)], -1).reshape(-1, 3) @ R.T + base
        q = skin(P, -R[:, 2]) - base
        z = (q @ R[:, 2]).reshape(np.shape(x))
        return np.where(np.isfinite(z) & (z > -.10), z, -.10) + (.0045 if brow else 0)  # there it lies on hair

    n, x0, fl = 84, .0345, np.radians(13)
    a = np.arange(n) / n * 2 * np.pi
    ca, sa = np.cos(a), np.sin(a)
    out, up_, u = V3(np.sin(fl), 0, np.cos(fl)), V3(0, 1, 0), V3(np.cos(fl), 0, -np.sin(fl))
    ox, oy = np.where(ca > 0, .0325, .0215) * np.sign(ca) * np.abs(ca) ** .86, .0292 * np.sign(sa) * np.abs(sa) ** .90
    X, Y = x0 + ox, oy + .0004
    z = depth(X, Y)
    for _ in range(10):
        z = np.maximum(gaussian_filter1d(z, 2.0, mode="wrap"), depth(X, Y))
    if brow:  # stiff cups: at the temples they stand off
        z = np.maximum(z, z.max() - .017)
    foot = np.stack([X, Y, z + .0012], 1)
    r_, t_ = np.meshgrid(np.linspace(0, .024, 7), a)
    top = float((depth(x0 + r_ * np.cos(t_), r_ * np.sin(t_)) + r_ * np.cos(t_) * np.sin(fl)).max())
    c = V3(x0, 0, top + (.0090 if brow else .0125))  # middle of the lens
    ring = lambda r, h: c + np.outer(ca * r, u) + np.outer(sa * r, up_) + out * h
    le, me = dict(fabric="leather_worn", color=leather, area=2), dict(fabric=metal[0], color=metal[1], area=1)
    parts = []
    # leather cup from the skin to the rim, with a stuffed roll where it touches
    back = ring(.0262, -.0062)
    away_ = geom.normalize(np.stack([ox, oy, 0 * ox], 1))
    v = np.linspace(0, 1, 9)[None, :, None]
    net = foot[:, None] * (1 - v) + back[:, None] * v + away_[:, None] * (.0036 * np.sin(np.pi * v ** .7)) + R[:, 2][None, None] * 0
    parts += [p for p in both(grid(net, loop=True, name="cup", **le), .0014)]
    roll = foot + away_ * .0006 + V3(0, 0, .0030)
    parts.append(tube(roll, oval(.0088, .0076, 10, 2.2), FRONT, closed=True, name="roll", **le))
    # rim: turned metal with a bead and a milled edge
    M = np.stack([geom.normalize(np.cross(out, up_)) * -1, out, up_], 1)
    M = np.stack([u, out, -np.cross(u, out)], 1) if np.linalg.det(np.stack([u, out, -np.cross(u, out)], 1)) > 0 else np.stack([u, out, np.cross(u, out)], 1)
    prof = np.array([(.0226, -.0040), (.0226, .0022), (.0231, .0034), (.0243, .0038), (.0252, .0033), (.0256, .0022), (.0268, .0020), (.0277, .0012), (.0279, -.0004), (.0279, -.0044), (.0272, -.0058), (.0256, -.0064), (.0240, -.0062), (.0226, -.0040)])
    rim = lathe(prof, 96, name="rim", **me)
    k = np.hypot(rim.X[:, 0], rim.X[:, 2])
    ang = np.arctan2(rim.X[:, 0], rim.X[:, 2])
    mill = (k > .0276) * .00030 * np.sign(np.sin(48 * ang + .3))
    rim.X[:, [0, 2]] *= (1 + mill / np.maximum(k, 1e-6))[:, None]
    parts.append(rim.moved(M, c))
    L = c + np.outer(ca * .0230, u) + np.outer(sa * .0230, up_) + out * .0006
    parts.append(cap(L, 6, .0024, out, name="lens", fabric="glass", color=lens, area=3, opacity=dark))
    # four small screws on the rim
    for q in (.7, 2.4, 3.9, 5.5):
        p = c + (np.cos(q) * u + np.sin(q) * up_) * .0247 + out * .0036
        parts.append(studs(np.array([p]), np.array([out]), .0011, .0008, 8, "flat", name="screw", **me))
    # lug on the temple that holds the strap
    i = 0
    e = foot[i] + V3(.0010, 0, .0046)
    half = parts
    parts = half + [mirror(p) for p in half]
    # bridge over the nose: a bent metal bar with a strip of leather below it
    p0 = c - u * .0268 + out * -.0006
    mid = max(p0[2] + .0030, float(depth(np.array([0.0]), np.array([.004]))[0]) + .0042)
    b = smooth_curve([V3(p0[0], .0042, p0[2]), V3(p0[0] * .5, .0062, (p0[2] + mid) / 2 + .0006), V3(0, .0068, mid), V3(-p0[0] * .5, .0062, (p0[2] + mid) / 2 + .0006), V3(-p0[0], .0042, p0[2])], 25)
    parts.append(tube(b, oval(.0068, .0018, 12, 3.2), UP, name="bridge", **me))
    parts.append(studs(np.array([b[12] + V3(0, 0, .0010)]), np.array([[0, 0, 1.0]]), .0021, .0013, 10, "dome", name="screw", **me))
    # out of the frame of the goggles onto the head
    parts = [p.moved(R, base) for p in parts]
    e = R @ e + base
    # strap: tied high at the back of the head, above the ears
    tilt = -.30 if brow else .32
    nn = geom.normalize(V3(0, 1, tilt))
    P, N = taut(S, V3(0, e[1] + tilt * (e[2] - .025), .025), nn, .0200, .0052 if not brow else .0062, 220, 7, blur=2.5)
    d = np.linalg.norm(P[:, 3] - e, axis=1)
    i0 = int(np.argmin(np.where(P[:, 3, 0] > 0, d, 9)))
    rows = np.arange(i0, 220 - i0 + 1)
    Q, NQ = P[rows].copy(), N[rows].copy()
    m = 11
    for s in (0, 1):  # both ends run onto the cups
        w = np.linspace(1, 0, m)[:, None, None] ** 1.6
        g = e * (V3(1, 1, 1) if s == 0 else V3(-1, 1, 1))
        idx = np.arange(m) if s == 0 else np.arange(len(Q) - 1, len(Q) - 1 - m, -1)
        shrink = np.linspace(.72, 1, m)[:, None, None]
        C = Q[idx][:, 3:4]
        Q[idx] = (Q[idx] - C) * shrink + C * (1 - w) + g * w
    parts.append(band(Q, NQ, .0022, name="strap", **le))
    for s in (14, len(Q) - 15):  # slides
        parts.append(loop_over(Q, NQ, s, .0022, .0052, .0008, name="slide", **me))

    def paint(cv):
        leather_marks(cv, ("strap",), .0026, "#8a6a48" if leather == "#4b2f1d" else "#4a4a4e")
        cv.worn(cv.at("cup", "roll"), .16, 40)
        cv.crease(cv.at("cup", "roll") * .30, cv.P[..., 1], cv.P[..., 2], .0002, 420, 3, .07)
        old_metal(cv, cv.at("rim", "bridge", "slide", "screw"), .45, 6)

    return parts, paint


def both(p, t):
    from outfit_model import shell

    a, b = shell(p, t, 2)
    b.keep = 2
    return a, b


GG = dict(slot="eyewear", moves="rigid", bone="head", gap=.0002, see_through=True, push=False, hair="tuck")
GT = "goggles flying aviator aviation pilot steampunk biplane airship mechanic desert wasteland post apocalyptic rider motorcycle explorer inventor welder brass retro"
thing("goggles_flying", "Flying goggles", tags=GT, **GG)(goggles)
thing("goggles_flying_black", "Flying goggles, black", tags=GT, args=dict(metal=("black_metal", "#2b2d31"), leather="#1c1b1d", lens="#23262b", dark=.62), **GG)(goggles)
thing("goggles_forehead", "Goggles pushed up on the forehead", tags=GT + " forehead pushed up head", args=dict(on="brow", dark=.55), layer=69, over_hat=True, **GG)(goggles)


# ---------------------------------------------------------------- flowers
def petal(long, wide, cup=.35, curl=.25, ruffle=0.0, notch=0.0, seed=0, point=0.0, m=9, k=8, name="petal", **o):
    """One petal that grows from the origin along +y, its upper side looks towards +z. cup: how hollow it is across, curl: how far its tip bends back."""
    u, v = np.linspace(-1, 1, m), np.linspace(0, 1, k)
    U, W = np.meshgrid(u, v, indexing="ij")
    half = wide / 2 * (np.sin(np.pi * np.clip(W * .86 + .07, 0, 1) ** 1.25) ** .72) * (1 - .55 * point * W ** 3)
    x = U * half
    y = long * (W - (notch * (1 - np.abs(U)) + .10 * U ** 2) * W ** 5 * .5)
    z = cup * wide * .5 * (U ** 2) * np.sin(np.pi * np.minimum(W + .15, 1)) + long * (.16 * np.sin(np.pi * W * .75) - curl * W ** 2.6)
    if ruffle:
        z = z + ruffle * wide * W ** 2 * np.sin(5.5 * U + seed) * .5 * np.abs(U) ** .4
    p = grid(np.stack([x, y, z, U, W], -1), x, y, name=name, **o)
    return p if geom.vertex_normals(p.V, p.F)[:, 2].mean() > 0 else p.flipped()


def bloom(rows, seed=3, name="petal", **o):
    """Rows of petals around +z. rows: (how many, metres long, wide, opening in degrees from the axis, height of the foot, radius of the foot, more for petal())."""
    rng, out, turn_ = np.random.default_rng(seed), [], 0.0
    for r, (n, L, W, open_, h, foot, more) in enumerate(rows):
        turn_ += np.pi / max(n, 1) + rng.uniform(-.1, .1)
        for i in range(n):
            a = turn_ + 2 * np.pi * i / n + rng.uniform(-.09, .09)
            t = np.radians(open_ + rng.uniform(-5, 5))
            f = rng.uniform(.93, 1.07)
            p = petal(L * f, W * rng.uniform(.95, 1.05), seed=rng.uniform(0, 6), name=name, **(more | o))
            # +y of the petal leans from the axis outwards, its upper side looks to the axis
            d, ax = V3(np.cos(a), np.sin(a), 0), V3(0, 0, 1.0)
            y = d * np.sin(t) + ax * np.cos(t)
            z = -d * np.cos(t) + ax * np.sin(t)
            M = np.stack([np.cross(y, z), y, z], 1)
            out.append(p.moved(M, d * foot + ax * (h + rng.uniform(-.0006, .0006))))
    return out


def leaf(long, wide, a, open_, h=0.0, **o):
    p = petal(long, wide, cup=-.30, curl=.18, point=.9, name="leaf", **o)
    t = np.radians(open_)
    d, ax = V3(np.cos(a), np.sin(a), 0), V3(0, 0, 1.0)
    y, z = d * np.sin(t) + ax * np.cos(t), -d * np.cos(t) + ax * np.sin(t)
    return p.moved(np.stack([np.cross(y, z), y, z], 1), ax * h + d * .004)


def camellia(size=1.0, **o):
    s = size
    rows = [(6, .036, .035, 84, .0030, .0040, dict(cup=.30, curl=.20, ruffle=.05)), (6, .032, .032, 68, .0052, .0036, dict(cup=.42, curl=.12, ruffle=.05)), (5, .027, .028, 50, .0068, .0030, dict(cup=.55, curl=.05)), (5, .021, .023, 33, .0080, .0024, dict(cup=.7, curl=-.04)), (4, .0155, .017, 17, .0088, .0015, dict(cup=.9, curl=-.12)), (3, .011, .012, 6, .0092, .0008, dict(cup=1.1, curl=-.2))]
    return bloom([(n, L * s, W * s, a, h * s, f * s, m) for n, L, W, a, h, f, m in rows], **o)


def daisy(size=1.0, seed=5, **o):
    s = size
    out = bloom([(11, .0135 * s, .0062 * s, 80, .0016 * s, .0022 * s, dict(cup=.25, curl=.12, m=5, k=5)), (9, .0120 * s, .0056 * s, 64, .0024 * s, .0020 * s, dict(cup=.25, curl=.08, m=5, k=5))], seed, **o)
    return out


def five(size=1.0, seed=5, **o):
    """A small open blossom with five round petals (cherry, apple, wild rose)"""
    return bloom([(5, .0135 * size, .0140 * size, 72, .0014 * size, .0010 * size, dict(cup=.45, curl=.10, notch=.30, m=7, k=6))], seed, **o)


def heart_of(size=1.0, n=16, seed=2, dome=True, **o):
    """Yellow middle: a cushion with stamens"""
    rng, out = np.random.default_rng(seed), []
    if dome:
        out.append(lathe([(.0040 * size, 0), (.0038 * size, .0014 * size), (.0026 * size, .0026 * size), (0, .0030 * size)], 12, axis=2, name="heart", **o).moved(shift=(0, 0, .0022 * size)))
    P, D = [], []
    for i in range(n):
        a, r = rng.uniform(0, 2 * np.pi), np.sqrt(rng.uniform(0, 1)) * .0034 * size
        P.append(V3(r * np.cos(a), r * np.sin(a), .0044 * size)), D.append(V3(.3 * np.cos(a), .3 * np.sin(a), 1))
    out.append(studs(np.array(P), np.array(D), .00055 * size, .0011 * size, 5, "dome", name="heart", keep=2, **(dict(fabric="velvet") | o)))
    return out


def on_head(parts, at, out, spin=0.0):
    """Puts something that grows along +z onto the skin at the point nearest to `at`."""
    M = basis(geom.normalize(np.asarray(out, float)))
    c, s = np.cos(spin), np.sin(spin)
    M = M @ np.array([[c, -s, 0], [s, c, 0], [0, 0, 1.0]])
    return [p.moved(M, at) for p in parts]


def petals_paint(cv, dark="#7c1230", heart=None):
    """Darker towards the foot, fine veins that fan out to the edge."""
    m = cv.at("petal")
    u, v = cv.col(0), cv.col(1)
    cv.shade(1 - .42 * m * np.exp(-(v / .30) ** 2))
    vein = np.abs(np.sin(u * 15 + cv.noise(60, 2, 4) * .5))
    cv.shade(1 - m * .10 * np.exp(-(vein / .22) ** 2) * np.clip(v * 1.6, 0, 1))
    cv.H += .00010 * m * vein * np.clip(v * 1.5, 0, 1)
    cv.shade(1 + m * .07 * cv.noise(90, 3, 9) + m * .10 * np.clip(v - .80, 0, 1) / .2 * .5)
    g = cv.at("leaf")
    cv.shade(1 + g * (.24 * np.exp(-(u / .07) ** 2) - .12 * np.exp(-(np.abs(np.sin((v * 9 - np.abs(u) * 3.2) * 1.0)) / .16) ** 2)))


def big_flower(color="#b3203c", green="#3c5a2e", gold="#d9a63a"):
    k = dict(fabric="poplin", color=color, area=1)
    f = camellia(1.06, **k) + heart_of(1.0, 10, dome=False, fabric="velvet", color=gold, area=3)
    g = dict(fabric="poplin", color=green, area=2)
    f += [leaf(.050, .026, 2.5, 82, .0012, **g), leaf(.046, .024, 3.6, 86, .0008, **g), leaf(.036, .020, -.7, 84, .0010, **g)]
    f.append(lathe([(0, -.0002), (.0105, -.0002), (.0105, .0012), (.004, .0040), (0, .0040)], 16, axis=2, name="foot", **g))
    S = solid("head")
    c = S.hit(V3(0, 1.655, .02), geom.normalize(V3(.93, .10, .42)), .2, 0.0)
    n = geom.normalize(S.normal(c) + V3(.10, .06, .30))
    return on_head(f, c + n * .0030, n, .5), petals_paint


def wreath(kind="mixed"):
    """Flowers, buds and leaves on a twisted twig around the head."""
    rng = np.random.default_rng(11)
    P, N = taut(solid("head"), V3(0, 1.652, .028), geom.normalize(V3(0, 1, -.10)), .010, .0085, 240, 3, blur=3.0)
    C, D = P[:, 1], geom.normalize(N[:, 1])
    T = geom.normalize(np.roll(C, -1, 0) - np.roll(C, 1, 0))
    parts, a = [], np.arange(240) / 240 * 2 * np.pi
    up = geom.normalize(np.cross(T, D))
    up = up * np.sign(up[:, 1:2])
    for j, (r, tw) in enumerate(((.0016, 9), (.0013, -7))):
        q = C + D * (.0022 * np.cos(tw * a + j))[:, None] + up * (.0024 * np.sin(tw * a + j))[:, None]
        parts.append(tube(q, oval(2 * r, 2 * r, 6), UP, closed=True, name="twig", fabric="wood", color="#5a4428", area=0))
    sets = {"mixed": (("#efe6d8", "#d98a98", "#c6506a"), ("#e9c04a",), "#4d6a3a")}[kind]
    where = np.arange(0, 240, 9)
    for q, i in enumerate(where):
        front = .5 + .5 * np.cos(a[i])
        big = q % 3 == 0
        n = geom.normalize(D[i] + up[i] * (.30 + rng.uniform(-.25, .35)) + T[i] * rng.uniform(-.2, .2))
        col = sets[0][(q * 2 + q // 3) % 3]
        o = dict(fabric="poplin", color=col, area=1 if col == sets[0][0] else 2 if col == sets[0][1] else 3)
        s = rng.uniform(.92, 1.12)
        if big:
            f = bloom([(6, .0170 * s, .0165 * s, 78, .0014, .0020, dict(cup=.32, curl=.16, m=7, k=6)), (5, .0140 * s, .0140 * s, 55, .0028, .0016, dict(cup=.5, curl=.05, m=7, k=6)), (4, .0100 * s, .0105 * s, 30, .0038, .0010, dict(cup=.8, curl=-.08, m=5, k=5))], int(rng.integers(99)), **o)
        else:
            f = (five if q % 2 else daisy)(rng.uniform(.80, 1.0), int(rng.integers(99)), **o)
        f += heart_of(.75 if big else .62, 7, int(rng.integers(99)), fabric="velvet", color=sets[1][0], area=0)
        parts += on_head(f, C[i] + D[i] * .0030 + up[i] * rng.uniform(-.0045, .0045), n, rng.uniform(0, 6))
    for i in range(3, 240, 5):  # leaves point along the twig, up and down in turn
        s = 1 if (i // 5) % 2 else -1
        y = geom.normalize(T[i] * .75 + up[i] * s * .75 + D[i] * .22)
        z = geom.normalize(D[i] - y * (D[i] @ y))
        p = petal(rng.uniform(.018, .026), rng.uniform(.0085, .0115), cup=-.25, curl=.12, point=.9, m=5, k=6, name="leaf", fabric="poplin", color=sets[2], area=0)
        parts.append(p.moved(np.stack([np.cross(y, z), y, z], 1), C[i] + D[i] * .0012))
    return parts, petals_paint


# ---------------------------------------------------------------- ribbon with a bow
def ribbon_bow(color="#a3202f", width=.034, loop=.062, tail=(.150, .132), satin="satin"):
    """A bow of wide ribbon behind on the head; it moves to the tie of a ponytail when there is one. Made along +z, then put on the back of the head."""
    k = dict(fabric=satin, color=color, area=1)
    parts, X_, Y_, Z_ = [], V3(1, 0, 0), V3(0, 1, 0), V3(0, 0, 1)
    v = np.linspace(-.5, .5, 9)
    for s in (1, -1):
        a = np.linspace(0, 1, 34)
        r = np.sin(np.pi * a) ** .78  # out and back again
        x = s * loop * r * 1.0
        z = .004 + np.where(a < .5, .0, 1.0) * 0 + .0115 * np.sin(2 * np.pi * (a - .0)) * -1 * (1 - .25 * r) + .010 * r + .0060
        y = .010 * r - .004 * r ** 2
        c = np.stack([x, y, z], 1)
        w = width * (.34 + .74 * r ** .8)
        fold = .0030 * np.cos(v * 2 * np.pi * 1.5)[None] * np.exp(-r / .30)[:, None]
        P = c[:, None] + Y_ * (v[None] * w[:, None])[..., None] + Z_ * fold[..., None] + X_ * (-s * .010 * (2 * v[None]) ** 2 * r[:, None])[..., None]
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(c, axis=0), axis=1))]
        U, W = (np.array(q) for q in np.broadcast_arrays(l[:, None], v[None] * width))
        g = grid(np.concatenate([P, np.stack([U, W, 0 * U], -1)], -1), U, W, name="loop", **k)
        parts += [q for q in both(g, .0009)]
    S = solid("head")
    at = S.hit(V3(0, 1.655, .02), geom.normalize(V3(0, .10, -1)), .2, 0.0)
    n = geom.normalize(S.normal(at) + V3(0, .05, 0))
    M = np.stack([V3(-1, 0, 0), geom.normalize(np.cross(n, V3(-1, 0, 0))), n], 1)
    parts = [p.moved(M, at + n * .0020) for p in parts]
    ends = []
    for s, L in ((1, tail[0]), (-1, tail[1])):  # the ends hang: along the head to its widest point, from there straight down
        y = np.linspace(at[1] + .004, at[1] - .25, 170)
        d = at[1] + .004 - y
        x = -s * (.005 + .034 * np.clip(d / .15, 0, 1.4) ** .8 + .004 * np.sin(33 * d))
        z = np.array([S.hit(V3(p, max(q, 1.57), .0), V3(0, 0, -1.0), .3, 0.0)[2] for p, q in zip(x, y)])
        z = np.minimum.accumulate(z) - .0050 - .0045 * np.clip(d / .03, 0, 1) - .0030 * np.sin(38 * d + (s > 0) * 1.3) * np.clip(d / .08, 0, 1)
        path = np.stack([x, y, z], 1)
        l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(path, axis=0), axis=1))]
        a = np.linspace(0, 1, 40)
        c = np.stack([np.interp(a * L, l, path[:, q]) for q in range(3)], 1)
        T = geom.normalize(np.gradient(c, axis=0))
        side = geom.normalize(np.cross(T, V3(0, 0, -1.0)))
        side = side * np.sign(side[:, :1])
        out = geom.normalize(np.cross(side, T))
        out = out * -np.sign(out[:, 2:3])
        w = width * (.42 + .50 * np.clip(a / .22, 0, 1) ** .7)
        turn = np.radians(15 * s * np.sin(4.6 * a + .5))[:, None]
        B, O = side * np.cos(turn) + out * np.sin(turn), out * np.cos(turn) - side * np.sin(turn)
        cut_ = -.55 * width * (1 - np.abs(2 * v))  # swallow tail
        P = c[:, None] + B[:, None] * (v[None] * w[:, None])[..., None] + O[:, None] * (.0022 * np.cos(v * 2 * np.pi * 1.5)[None] * np.exp(-a / .14)[:, None])[..., None] + T[:, None] * (cut_[None] * np.clip((a - .80) / .20, 0, 1)[:, None])[..., None]
        U, W = (np.array(q) for q in np.broadcast_arrays((a * L)[:, None], v[None] * width))
        g = grid(np.concatenate([P, np.stack([U, W, 0 * U], -1)], -1), U, W, name="tail", **k)
        ends += [q for q in both(g if geom.vertex_normals(g.V, g.F)[:, 2].mean() < 0 else g.flipped(), .0009)]
    # the knot: a short band around the middle
    t = np.linspace(0, 2 * np.pi, 28, endpoint=False)
    w = np.linspace(-.5, .5, 7)
    ring = np.stack([0 * t, .0135 * np.sin(t), .0085 + .0088 * np.cos(t)], 1)
    N_ = np.stack([0 * t, np.sin(t), np.cos(t)], 1)
    P = ring[:, None] + X_ * (w[None] * .0175 * (1 + .12 * np.cos(2 * t))[:, None])[..., None] + N_[:, None] * (.0016 * np.cos(w * 2 * np.pi * 1.5)[None] - .0030 * (2 * w[None]) ** 4)[..., None]
    parts.append(band(P, np.repeat(N_[:, None], 7, 1), .0011, loop=True, name="knot", **k).moved(M, at + n * .0020))
    parts += ends

    def paint(cv):
        m = cv.at("loop", "tail")
        e = np.abs(cv.X[..., -2 if cv.X.shape[-1] > 6 else 4])
        cv.shade(1 + .05 * m * cv.noise(30, 3, 3))

    return parts, paint


FL = dict(slot="head", moves="rigid", bone="head", gap=.0015, hair="on", push=False)
thing("hair_flower", "Flower in the hair", tags="hair flower blossom hibiscus camellia rose tropical hawaii tahiti flamenco summer bride festival", opt=dict(lod={2: 9000, 3: 2200, 4: 700}), **FL)(big_flower)
thing("flower_crown", "Flower crown", tags="flower crown wreath floral garland festival bride spring may queen elf fairy boho hippie druid midsommar nymph", opt=dict(lod={2: 14000, 3: 3400, 4: 1200}), **(FL | dict(hair="tuck")))(wreath)
thing("hair_ribbon", "Hair ribbon with a bow", tags="hair ribbon bow satin school girl doll retro fifties ponytail anime princess victorian", tie=True, opt=dict(lod={2: 5000, 3: 1300, 4: 420}), **FL)(ribbon_bow)


# ---------------------------------------------------------------- armband
def armband(color="#23408f", edge="#f1efe8", cross=None):
    """A band of cloth round the left upper arm. edge: two stripes along its rims; cross: colour of a cross on the outside of the arm."""
    from scipy.ndimage import gaussian_filter

    from outfit_armour import JJ, limb

    A0, A1 = JJ["left_arm"], JJ["left_elbow"]
    T, L = geom.normalize(A1 - A0), np.linalg.norm(A1 - A0)
    n, m, lo, hi = 144, 33, .40, .40 + .092 / L
    net = limb("arm", A0, A1, lo, hi, .0032, up=UP, na=n, nt=m)
    c = A0 + T * (np.linspace(lo, hi, m) * L)[:, None]
    d = net[..., :3] - c[None]
    r = np.linalg.norm(d, axis=-1)
    r = np.maximum(gaussian_filter(r, (5, 8), mode=("wrap", "nearest")), r)
    r = gaussian_filter(r, (2, 3), mode=("wrap", "nearest"))
    a, v = np.arange(n) / n * 2 * np.pi, np.linspace(0, 1, m)
    r = r + .0010 * np.sin(2 * a[:, None] + 5 * v[None] + 2.0) * np.sin(np.pi * v)[None] + .0007 * np.sin(5 * a[:, None] - 7 * v[None])  # it is not glued to the arm
    at = lambda i, j, up=0.0: c[None, j] + (d / np.linalg.norm(d, axis=-1, keepdims=True))[np.ix_(i, j)] * (r[np.ix_(i, j)] + up)[..., None]
    everyone, k = np.arange(n + 1) % n, dict(fabric="twill", color=color, area=1)
    out = []
    def strip(j, up, name, **o):
        P = at(everyone, j, up)
        A, W = np.meshgrid(np.arange(n + 1) / n * 2 * np.pi, v[j], indexing="ij")
        g = grid(np.concatenate([P, np.stack([A, W], -1)], -1), A * float(r.mean()), W * .092, loop=True, name=name, **o)
        N = geom.vertex_normals(g.V, g.F)
        g = g if (N * (g.V - c.mean(0) - T * ((g.V - c.mean(0)) @ T)[:, None])).sum() > 0 else g.flipped()
        out.extend(shell(g, .0013, 2, inner="in"))
    w = 5  # columns of an edge stripe
    if edge:
        strip(np.arange(0, w + 1), 0, "edge", **(k | dict(color=edge, area=2)))
        strip(np.arange(w, m - w), 0, "band", **k)
        strip(np.arange(m - w - 1, m), 0, "edge", **(k | dict(color=edge, area=2)))
    else:
        strip(np.arange(m), 0, "band", **k)
    if cross:  # sewn on, on the outside of the hanging arm
        step = 2 * np.pi / n * float(r.mean())
        b, l = int(round(.0085 / step)), int(round(.0265 / step))
        J = lambda x: int(round((.5 + x / .092) * (m - 1)))
        o = dict(fabric="twill", color=cross, area=2)
        for i0, i1, j0, j1 in ((-b, b, J(-.0265), J(.0265)), (-l, -b, J(-.0085), J(.0085)), (b, l, J(-.0085), J(.0085))):
            i, j = np.arange(i0, i1 + 1), np.arange(j0, j1 + 1)
            A, W = np.meshgrid(i * step, v[j] * .092, indexing="ij")
            g = grid(np.concatenate([at(i % n, j, .0016), np.stack([A, W], -1)], -1), A, W, name="cross", **o)
            N = geom.vertex_normals(g.V, g.F)
            out.append(g if (N @ geom.normalize(UP - (UP @ T) * T)).mean() > 0 else g.flipped())

    def paint(cv):
        b, v_ = cv.at("band", "edge"), cv.col(1)
        cv.stitch(np.minimum(v_, 1 - v_) * .092 - .0060, b, "#e9e6dc" if edge else "#cfcabd", .0032, .0012, .0007, .0004)
        cv.crease(b * .5, cv.P[..., 1] + cv.P[..., 2], cv.P[..., 0], .0005, 60, 5, .10)
        cv.shade(1 + .05 * b * cv.noise(30, 3, 3))

    return out, paint


AB = dict(slot="bracelet", moves="cloth", gap=.0018, thickness=.0013, opt=dict(lod={2: 4200, 3: 1100, 4: 340}))
thing("armband", "Armband", tags="armband captain team football soccer steward security guard mourning leader", **AB)(armband)
thing("armband_medic", "Armband with a red cross", tags="armband medic paramedic nurse doctor first aid red cross field hospital war", args=dict(color="#ece9e0", edge=None, cross="#b3161c"), **AB)(armband)
