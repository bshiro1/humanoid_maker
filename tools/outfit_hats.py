"""Hats and masks the ready outfits ask for: cowboy hat, tricorn, beret, turban, eye patch, beak mask of a plague doctor, space and firefighter helmets. Build them with outfit_things.py."""
from outfit_headwear import HD, V3, ease, turn
from outfit_model import band, cut
from outfit_model import shell as both_sides
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, UP, J, basis, box, buckle, disc, frame, gem, geom, grid, head_band, lathe, local, loft, mirror, np, old_metal, oval, plate, skin, smooth_curve, solid, stamp, studs, taut, thing, tube, turned, words
from scipy.ndimage import gaussian_filter


def shell(p, t, rim=3, last=3):
    """(outside, inside) of felt, leather or plastic. The inside ends at tier `last`: with a few hundred points the two sides would come through each other, and things are drawn from both sides anyway."""
    a, b = both_sides(p, t, rim)
    b.keep = last
    return a, b


def from_front(x, y):
    """How far the skin reaches forward at places (x, y), seen from the front: rays from inside the head would end in the mouth."""
    P = np.stack([x, y, np.full(np.shape(x), .40)], -1)
    z = skin(P.reshape(-1, 3), -FRONT)[:, 2].reshape(np.shape(x))
    return np.where(np.isfinite(z) & (z > .02), z, .02)


def angles(n):
    return np.arange(n) / n * 2 * np.pi


def outwards(B):
    """Directions away from a band curve in its own plane, and the direction square to that plane."""
    c = B.mean(0)
    slope = np.polyfit(B[:, 2], B[:, 1], 1)[0]
    up = geom.normalize(np.array([0, 1, -slope]))
    d = geom.normalize(np.cross(up, geom.normalize(np.roll(B, -1, 0) - np.roll(B, 1, 0))))
    return (d if ((B - c) * d).sum() > 0 else -d), up


def bent_brim(B, reach, height, cx, cy, m=20):
    """Brim whose section is one soft curve for every angle: it leaves the band towards (cx, cy) and ends at (reach, height); all in metres outwards and upwards, per angle."""
    d, up = outwards(B)
    v = np.linspace(0, 1, m)[None]
    q = lambda c, e: 2 * (1 - v) * v * np.broadcast_to(c, (len(B),))[:, None] + v ** 2 * np.broadcast_to(e, (len(B),))[:, None]
    return B[:, None] + d[:, None] * q(cx, reach)[..., None] + up * q(cy, height)[..., None]


def hat_ribbon(P, B, h, t=.0014, name="ribbon", lift=.0010, **k):
    """A band of the height h around the foot of a crown."""
    d, _ = outwards(B)
    s = np.concatenate([np.zeros((len(P), 1)), np.cumsum(np.linalg.norm(np.diff(P[:, :14], axis=1), axis=2), 1)], 1)
    Q = np.stack([[[np.interp(v, s[i], P[i, :14, j]) for j in range(3)] for v in np.linspace(.0015, h, 5)] for i in range(len(P))])
    return band(Q + d[:, None] * lift, np.repeat(d[:, None], 5, 1), t, loop=True, name=name, **k), Q, d


# ---------------------------------------------------------------- cowboy hat
def cowboy(color="#8b6442", strap="#3a2519", metal="#c9ccd0"):
    n = 150
    a, B = head_band(1.6415, 1.630, .0062, n=n)
    c = B.mean(0)
    P = loft(B, [(1, 0), (1.0, .026), (.985, .056), (.950, .086), (.880, .1075), (.700, .1190), (.36, .1215), (0, .1215)], 46, tilt=.45)
    h = P[..., 1] - B[:, 1][:, None]
    z = (P[..., 2] - c[2]) / .098
    k = ease(h, .040, .104)
    P[..., 0] *= 1 - k * (.05 + .30 * ease(z, -.25, 1.0))  # pinched towards the front
    x = P[..., 0].copy()
    P[..., 1] += .007 * z * k  # a little taller in front
    P[..., 0] -= np.sign(x) * np.minimum(np.abs(x) * .6, .0165 * np.exp(-((z - .30) / .46) ** 2) * np.exp(-((h - .090) / .020) ** 2))  # a dent for thumb and fingers on each side
    P[..., 1] -= .0265 * np.exp(-(np.abs(x) / .0215) ** 2.4) * ease(h, .092, .117) * (1 - .45 * ease(z, .45, 1.0))  # the long crease on top
    f = dict(fabric="felt", color=color, area=1)
    out = list(shell(disc(P, [(0, 27, "strip"), (27, 45, "flat")], name="crown", **f), .0024, 2))
    s = np.abs(np.sin(a)) ** 2.6  # 1 at the sides: they are rolled up, front and back dip
    fr = np.cos(a)
    reach = .096 + .006 * np.maximum(fr, 0) - .040 * s
    high = -.021 * np.maximum(fr, 0) ** 1.5 - .013 * np.maximum(-fr, 0) ** 1.5 + .064 * s
    R = bent_brim(B, reach, high, .050 + .036 * s, .004 - .008 * s, 22)
    out += list(shell(disc(R, [(0, 21, "flat")], name="brim", **f), .0030, 3))
    d, up = outwards(B)
    out.append(tube(R[:, -1], oval(.0046, .0046, 9), UP, closed=True, name="edge", keep=3, **f))
    st, Q, d = hat_ribbon(P, B, .0195, .0022, fabric="leather_worn", color=strap, area=2)
    out.append(st)
    i = int(np.argmin(np.abs(a - 1.42)))
    M = frame(d[i], np.roll(B, -1, 0)[i] - B[i])
    me = dict(fabric="silver", color=metal, area=3, keep=3)
    out += buckle(Q[i, 2] + d[i] * .0036, M, .0235, .0250, .0028, True, 4, **me)
    out += buckle(Q[i, 2] + d[i] * .0036 + M[:, 0] * -.0215, M, .0075, .0245, .0026, False, 5, name="keeper", **me)

    def paint(cv):
        w = cv.at("crown", "brim", "edge")
        cv.worn(w, .13, 16)
        y = cv.P[..., 1] - np.interp(cv.col(0), a, B[:, 1], period=2 * np.pi)
        cv.shade(1 - .16 * cv.at("crown") * np.exp(-((y - .024) / .012) ** 2) * (.7 + .6 * cv.noise(30, 3, 5)))  # old sweat above the band
        m = cv.at("ribbon")
        cv.stitch(np.abs(cv.X[..., 4]) - .0072, m & (cv.X[..., 5] > .5), "#a98a62", .0030, .0011, .0006, .0003)
        cv.crease(m * .6, cv.X[..., 3], cv.X[..., 4], .0003, 160, 4, .12)
        cv.stitch(cv.col(1) - .945, cv.at("brim"), "#5d4128", .0028, .0010, .0006, .0003)

    return out, paint


thing("hat_cowboy", "Cowboy hat", tags="cowboy cowgirl western sheriff ranch rodeo stetson outlaw country felt", hair="tuck", **HD)(cowboy)
thing("hat_cowboy_black", "Black cowboy hat", tags="cowboy outlaw gunslinger western country sheriff", args=dict(color="#1f1d1d", strap="#101010"), hair="tuck", **HD)(cowboy)


# ---------------------------------------------------------------- tricorn
def tricorn(color="#1d1b1c", trim="#b9954a", rose="#e8e2d2"):
    n = 216
    a, B = head_band(1.6465, 1.6355, .0060, n=n)
    c = B.mean(0)
    f = dict(fabric="felt", color=color, area=1)
    P = loft(B, [(1, 0), (1.012, .026), (.985, .052), (.86, .0745), (.55, .0850), (0, .0870)], 34, tilt=.7)
    out = list(shell(disc(P, [(0, 17, "strip"), (17, 33, "flat")], name="crown", **f), .0022, 2))
    u = np.abs((a / (2 * np.pi / 3) + .5) % 1 - .5) * 2  # 0 at a corner, 1 in the middle of a side that is turned up
    rb = np.hypot(B[:, 0], B[:, 2] - c[2])
    ri = .101 + .018 * ease(np.abs(turn(a)), 1.7, 2.7)
    r = ((np.cos((1 - u) * np.pi / 3) / ri) ** 9 + (1 / .196) ** 9) ** (-1 / 9)  # from above: a triangle with soft corners
    reach = np.maximum(r - rb, .017)
    w = ease(u, .02, .62)
    high = .040 + .048 * w + .006 * (np.abs(turn(a)) > 2.2) * w
    R = bent_brim(B, reach, high, reach * (.62 + .75 * w) + .004 * w, .002 * (1 - w), 24)
    out += list(shell(disc(R, [(0, 23, "flat")], name="brim", **f), .0028, 2))
    e = geom.normalize(R[:, -1] - R[:, -3])
    g = dict(fabric="satin", color=trim, area=2)
    out.append(tube(R[:, -1] - e * .0040, oval(.0052, .0110, 12, 3.2), e, closed=True, name="braid", **g))
    st, Q, d = hat_ribbon(P, B, .013, .0012, fabric="rib_fine", color=color, area=1)
    out.append(st)
    # rosette of pleated ribbon on the left side, with a button
    i = int(np.argmin(np.abs(a - .98)))
    T = geom.normalize(R[i, 16] - R[i, 12])
    z = geom.normalize(np.cross(R[i + 3, 14] - R[i - 3, 14], T))
    z = z if z @ (R[i, 14] - c) > 0 else -z
    p = R[i, 14] + z * .0030
    M = basis(z)
    ro = dict(fabric="satin", color=rose, area=3)
    k = angles(72)
    rr = np.linspace(0, 1, 9)
    X = np.stack([.0235 * rr[None] * np.sin(k)[:, None], .0235 * rr[None] * np.cos(k)[:, None], .0022 + .0022 * np.sin(np.pi * rr)[None] + .0013 * np.cos(18 * k)[:, None] * rr[None]], -1)
    q = disc(X, [(0, 8, "flat")], name="rose", **ro)
    q = q if geom.vertex_normals(q.V, q.F)[:, 2].mean() > 0 else q.flipped()
    out += [s_.moved(M, p) for s_ in shell(q, .0012, 2)]
    out.append(lathe([(0, .0062), (.0045, .0056), (.0072, .0036), (.0076, .0020)], 28, axis=2, name="button", fabric="brass", color=trim, area=2).moved(M, p))

    def paint(cv):
        w = cv.at("crown", "brim")
        cv.worn(w, .16, 14)
        m = cv.at("braid")
        q_ = cv.P @ np.array([1.0, .55, .8])
        cv.H += .00035 * np.sin(q_ * 2 * np.pi / .0034) * m
        cv.shade(1 - .18 * m * (np.sin(q_ * 2 * np.pi / .0034) < -.3))

    return out, paint


thing("hat_tricorn", "Tricorn hat", tags="tricorn tricorne pirate captain colonial 18th century highwayman naval revolution baroque", hair="tuck", **HD)(tricorn)


# ---------------------------------------------------------------- beret
def beret(color="#7a1f2c", binding="#1a1718"):
    n = 150
    a, B = head_band(1.664, 1.640, .0036, n=n)
    c = B.mean(0)
    P = loft(B, [(1, 0), (1.045, .010), (1.20, .021), (1.315, .034), (1.29, .047), (1.10, .0585), (.72, .0665), (.34, .0690), (0, .0690)], 46, tilt=1.0)
    h = P[..., 1] - B[:, 1][:, None] - .0
    x = P[..., 0].copy()
    side = ease(-x, -.045, .105)  # it hangs over the wearer's right ear
    free = ease(h, .008, .045)
    P[..., 0] += -.010 * side * free - .024 * ease(x, .02, .10) * free
    P[..., 1] += -.058 * side ** 1.25 * free + .0040 * ease(x, -.02, .09) * free
    P[..., 2] += .004 * free
    w = np.exp(-((h - .020) / .015) ** 2)[..., None]
    r = np.random.default_rng(4)
    wave = sum(q * np.sin(m * a + s) for m, q, s in ((7, .0022, 1.0), (11, .0017, 2.4), (17, .0011, .6), (23, .0007, 4.0)))
    d, up = outwards(B)
    P = P + d[:, None] * wave[:, None, None] * w - UP * (.0010 * np.sin(6 * a + 2)[:, None, None] * w)
    S = solid("head")
    v = S.val(P)
    if v.min() < .0025:  # never into the head
        P = P + S.normal(P) * np.maximum(.0035 - v, 0)[..., None]
    f = dict(fabric="felt", color=color, area=1)
    out = list(shell(disc(P, [(0, 9, "strip"), (9, 19, "flat"), (19, 45, "flat")], name="crown", **f), .0022, 2))
    st, Q, d = hat_ribbon(P, B, .0085, .0016, lift=.0004, name="binding", fabric="leather", color=binding, area=2)
    out.append(st)
    t = P[:, -1].mean(0)
    out.append(tube(smooth_curve([t - UP * .002, t + UP * .004, t + UP * .0085 + V3(.0015, 0, .001)], 8), oval(.0034, .0034, 9), FRONT, name="stalk", **f))

    def paint(cv):
        m = cv.at("crown", "stalk")
        cv.worn(m, .10, 18)
        cv.stitch(np.abs(cv.X[..., 4]) - .0026, cv.at("binding") & (cv.X[..., 5] > .5), "#4a4343", .0026, .0010, .0005, .0003)

    return out, paint


thing("hat_beret", "Beret", tags="beret french painter artist poet mime revolutionary retro wool", hair="tuck", **HD)(beret)
thing("hat_beret_military", "Military beret", tags="beret soldier army paratrooper special forces officer guerrilla", args=dict(color="#2f3b2a", binding="#141512"), hair="tuck", **HD)(beret)


# ---------------------------------------------------------------- turban
def turban(color="#e6dfcf", jewel=False):
    S = solid("head")
    n = 168
    a = angles(n)
    k = dict(fabric="linen" if not jewel else "satin", color=color, area=1)
    _, B0 = head_band(1.652, 1.628, .0050, n=n)
    base = loft(B0, [(1, 0), (1.05, .018), (1.02, .040), (.86, .067), (.50, .0840), (0, .0885)], 26, tilt=.8)
    out = [disc(base, [(0, 13, "strip"), (13, 25, "flat")], name="cap", **k)]
    rows = 7
    for i in range(rows):
        q = i / (rows - 1)
        s = 1 if i % 2 else -1
        y = 1.6480 + .0500 * q ** 1.1 + (.0100 + .004 * q) * np.cos(a) + s * (.0135 - .005 * q) * np.sin(a) + .0015 * np.sin(3 * a + i)
        off = .0085 + .0125 * np.sin(np.pi * (.22 + .66 * q)) + .0014 * i * (1 - q) + .0022 * np.sin(2 * a + 1.7 * i)
        C = S.around((0, .028), y, a, off)
        for _ in range(3):
            C = .5 * C + .25 * (np.roll(C, 1, 0) + np.roll(C, -1, 0))
        N = geom.normalize((C - V3(0, 1.640 + .02 * q, .028)) * [1, .55 + .9 * q, 1])
        T = geom.normalize(np.roll(C, -1, 0) - np.roll(C, 1, 0))
        U = geom.normalize(np.cross(T, N))
        U = U * np.sign((U @ UP).mean())
        w = np.linspace(-1, 1, 15)
        wide = .0205 + .0030 * np.sin(a + 2.1 * i) - .003 * q
        thick = .0098 + .0020 * np.cos(2 * a + i)
        fold = sum(g * np.sin(m * np.pi * w[None] + 1.3 * np.sin(a + 2 * j + i)[:, None] + j) for j, (m, g) in enumerate(((2.6, .0011), (4.7, .0007), (7.1, .0004))))
        X = C[:, None] + U[:, None] * (wide[:, None] * w[None])[..., None] + N[:, None] * (thick[:, None] * np.sqrt(np.maximum(1 - w[None] ** 2, 0)) - .0055 * np.abs(w[None]) ** 3 + fold * (1 - w[None] ** 6))[..., None]
        ex = np.stack([np.broadcast_to(a[:, None], (n, 15)), np.broadcast_to(w[None], (n, 15)), np.full((n, 15), float(i))], -1)
        out.append(grid(np.concatenate([X, ex], -1), loop=True, name="wrap", **k).outward(V3(0, 1.62, .028)))
    if jewel:
        o = S.around((0, .028), np.array([1.690]), np.array([0.0]), .034)[0]
        z = geom.normalize(V3(0, .22, 1))
        gd = dict(fabric="polished_gold", color="#d9b45c", area=2)
        M = basis(z)
        out.append(lathe([(0, .0015), (.0150, .0012), (.0158, .0026), (.0140, .0036), (.0122, .0030), (0, .0030)], 40, axis=2, name="brooch", **gd).moved(M, o))
        out.append(gem(o + z * .0042, .0088, z, 14, .7, name="stone", color="#1d6b57", area=3, stretch=1.2))
        kk = angles(12)
        out.append(studs(o + z * .0032 + (np.stack([np.sin(kk), np.cos(kk), 0 * kk], 1) * .0132) @ M.T, np.repeat(z[None], 12, 0), .0016, .0014, 10, "dome", name="pearl", fabric="pearl", color="#f2ecdf", area=2))
        # plume
        s = np.linspace(0, 1, 26)
        L = o + z * .001 + np.outer(s, UP * .098) + np.outer(s ** 2.2, V3(0, -.012, .036))
        W = .0130 * np.sin(np.pi * np.clip(s * .92 + .06, 0, 1)) ** .7
        w = np.linspace(-1, 1, 9)
        F = L[:, None] + V3(1, 0, 0) * (W[:, None] * w[None])[..., None] - UP * (.010 * np.abs(w[None]) ** 1.5 * (.3 + s[:, None]))[..., None] + FRONT * (.0030 * (1 - w[None] ** 2))[..., None]
        fe = grid(F, name="plume", fabric="fur" if False else "satin", color="#f4efe2", area=2)
        out += list(shell(fe, .0008, 1))
        out.append(tube(L, oval(.0018, .0014, 7), FRONT, scale=np.linspace(1, .3, 26), name="quill", **gd))

    def paint(cv):
        m = cv.at("wrap")
        an, w, i = cv.col(0), cv.col(1), cv.col(2)
        f = np.sin(w * 9 + 2.2 * np.sin(an * 2 + i * 1.7) + i) * .5 + np.sin(w * 21 + 3 * np.sin(an * 3 + i) + 2 * i) * .28
        cv.H += .0011 * f * m
        cv.shade(1 - .10 * m * np.clip(-f, 0, 1))
        cv.worn(cv.at("wrap", "cap"), .06, 18)
        p_ = cv.at("plume")
        cv.H += .0004 * np.sin((np.abs(cv.P[..., 0]) * 1.2 - cv.P[..., 1]) * 2 * np.pi / .0022) * p_

    return out, paint


thing("hat_turban", "Turban", tags="turban desert nomad merchant arabian persian indian ottoman wrapped cloth traveller", hair="tuck", **HD)(turban)
thing("hat_turban_jewel", "Turban with jewel and plume", tags="turban sultan vizier maharaja prince genie royal arabian persian oriental", args=dict(color="#5b1f4a", jewel=True), hair="tuck", **HD)(turban)


# ---------------------------------------------------------------- eye patch
def eye_patch(color="#17130f", right=False):
    e = J.get("left_eye", V3(.032, 1.602, .118))
    n, m = 60, 12
    a = angles(n)
    # outline: straight above, round below
    wx, up_, dn = .0305, .0185, .0290
    sx, sy = np.sin(a), np.cos(a)
    k = 1 / (np.abs(sx) ** 2.5 + np.abs(sy) ** 2.5) ** (1 / 2.5)
    ox, oy = wx * sx * k, np.where(sy > 0, up_, dn) * sy * k
    c = V3(e[0] + .0025, e[1] + .0035, 0)
    r = np.linspace(0, 1, m)
    x, y = c[0] + ox[:, None] * r, c[1] + oy[:, None] * r - .10 * ox[:, None] * r
    skin_z = from_front
    z = skin_z(x, y)
    edge = z[:, -1] + .0026 + .0024 * np.maximum(sy, 0)
    for _ in range(6):
        edge = np.maximum(.5 * edge + .25 * (np.roll(edge, 1) + np.roll(edge, -1)), z[:, -1] + .0022 + .0022 * np.maximum(sy, 0))
    mid = max(edge.mean() + .0090, e[2] + .0215)
    Z = np.maximum(edge[:, None] * r ** 2.2 + mid * (1 - r ** 2.2), z + .0022)
    Z = np.concatenate([np.maximum(gaussian_filter(Z, (2, 1.0), mode=("wrap", "nearest")), z + .0020)[:, :-1], Z[:, -1:]], 1)
    P = np.stack([x, y, Z], -1)
    le = dict(fabric="leather", color=color, area=1)
    out = list(shell(disc(P[:, ::1], [(0, m - 1, "flat")], name="patch", **le), .0018, 3, last=2))
    top = P[int(np.argmin(np.abs(a - 0))), -1]
    nn = geom.normalize(V3(.36, 1, -.06))
    q, N = taut(solid("head"), V3(0, top[1] - .0115 + .36 * top[0] - .06 * (.028 - top[2]), .028), nn, .0062, .0030, 190, 3, blur=2.5)
    out.append(band(q, N, .0014, True, name="strap", **le))
    out = [mirror(p) for p in out] if right else out

    def paint(cv):
        w = cv.at("patch")
        cv.stitch(cv.col(1) - .90, w, "#4a3b2c", .0024, .0010, .0006, .0004)
        cv.crease(w * .8, cv.P[..., 0], cv.P[..., 1], .0003, 220, 3, .14)
        cv.worn(cv.mask, .22, 40)

    return out, paint


PATCH = dict(slot="eyewear", tags="eyepatch eye patch pirate captain villain mercenary one-eyed veteran", moves="rigid", bone="head", gap=.0010, hair="")
thing("eyepatch", "Eye patch, left eye", **PATCH)(eye_patch)
thing("eyepatch_right", "Eye patch, right eye", args=dict(right=True), **PATCH)(eye_patch)


# ---------------------------------------------------------------- flat hat with a wide brim
def wide_hat(color="#1a1818", strap="#0f0e0e"):
    n = 150
    a, B = head_band(1.6455, 1.634, .0062, n=n)
    P = loft(B, [(1, 0), (1.0, .028), (.99, .056), (.955, .0790), (.80, .0905), (.42, .0930), (0, .0930)], 38, tilt=.6)
    f = dict(fabric="felt", color=color, area=1)
    out = list(shell(disc(P, [(0, 21, "strip"), (21, 37, "flat")], name="crown", **f), .0024, 2))
    R = bent_brim(B, .108 + .004 * np.cos(a), -.010 + .011 * np.sin(a) ** 2 + .0025 * np.sin(2 * a + .8), .055, .002, 20)
    out += list(shell(disc(R, [(0, 19, "flat")], name="brim", **f), .0030, 3))
    st, Q, d = hat_ribbon(P, B, .024, .0016, name="ribbon", fabric="rib_fine", color=strap, area=2)
    out.append(st)

    def paint(cv):
        cv.worn(cv.at("crown", "brim"), .14, 15)
        cv.stitch(cv.col(1) - .95, cv.at("brim"), "#2c2929", .0028, .0010, .0006, .0003)

    return out, paint


thing("hat_wide", "Flat hat with a wide brim", tags="hat wide brim plague doctor puritan pilgrim priest preacher gaucho amish inquisitor witch hunter vampire hunter", hair="tuck", **HD)(wide_hat)


# ---------------------------------------------------------------- beak mask
def beak(color="#3b2a1e", metal="#a98a4c", glass="#14100e"):
    S = solid("head")
    e = J.get("left_eye", V3(.032, 1.602, .118))
    n = 144
    a = angles(n)
    sx, sy = np.sin(a), np.cos(a)
    face_z = from_front
    # places on the face: from the foot of the beak to the edge of the mask
    m1 = 18
    r = np.linspace(0, 1, m1)[None] ** .9
    c0, c1 = V3(0, e[1] - .043, 0), V3(0, e[1] - .024, 0)
    foot = np.stack([.0300 * sx, np.where(sy > 0, .0385, .0310) * sy], 1)
    rim = np.stack([.0700 * sx, np.where(sy > 0, .0640, .0850) * sy], 1)
    x = (c0[0] + foot[:, :1]) * (1 - r) + (c1[0] + rim[:, :1]) * r
    y = (c0[1] + foot[:, 1:]) * (1 - r) + (c1[1] + rim[:, 1:]) * r
    z = face_z(x, y)
    bad = ~np.isfinite(z)
    z[bad] = np.nanmin(z)
    low = np.where(sy < 0, -sy, 0)[:, None]
    room = (.0060 + .0075 * low) * (1 - .45 * r ** 3)  # lips and chin of other people stand further out
    Z = z + room
    for _ in range(10):  # it spans the hollows beside nose and lips
        Z = np.maximum(gaussian_filter(Z, (2.0, 1.2), mode=("wrap", "nearest")), z + room)
    face = np.stack([x, y, Z], -1)
    # the beak: sections along a curve
    m0 = 40
    t = np.linspace(1, 0, m0, endpoint=False)
    root = V3(0, c0[1], float(face[:, 0, 2].mean()))
    A = [root, root + V3(0, .006, .085), root + V3(0, -.030, .150), root + V3(0, -.086, .192)]
    b = lambda s: (1 - s) ** 3 * A[0] + 3 * (1 - s) ** 2 * s * A[1] + 3 * (1 - s) * s ** 2 * A[2] + s ** 3 * A[3]
    db = lambda s: geom.normalize(3 * (1 - s) ** 2 * (A[1] - A[0]) + 6 * (1 - s) * s * (A[2] - A[1]) + 3 * s ** 2 * (A[3] - A[2]))
    rings = []
    for s in t:
        T = db(s)
        V = np.cross(T, V3(1, 0, 0))
        V = V if V[1] > 0 else -V
        g = (1 - s ** 1.25) ** .72 if s < 1 else 0
        w = .0300 * g * (1 - .10 * np.sin(np.pi * s))
        hu, hd = .0385 * g, .0310 * g
        p = b(s) + np.outer(w * sx, V3(1, 0, 0)) + np.outer(np.where(sy > 0, hu, hd) * sy * (1 + .10 * (np.abs(sx) < .16) * (sy > 0)), V)
        q = ease(1 - s, .86, 1.0)  # its foot follows the face
        rings.append(p * (1 - q) + face[:, 0] * q)
    P = np.concatenate([np.stack(rings, 1), face], 1)
    for _ in range(4):  # a soft hollow where beak and face meet
        Q = P.copy()
        Q[:, m0 - 7:m0 + 6] = .5 * P[:, m0 - 7:m0 + 6] + .25 * (P[:, m0 - 8:m0 + 5] + P[:, m0 - 6:m0 + 7])
        P = Q
    le = dict(fabric="leather_worn", color=color, area=1)
    M = P.shape[1]
    out = list(shell(disc(P, [(0, 8, "flat"), (8, m0, "strip"), (m0, M - 1, "flat")], name="mask", **le), .0026, 3))
    br = dict(fabric="brass", color=metal, area=2)
    out.append(tube(P[:, -1], oval(.0052, .0058, 10, 2.6), FRONT, closed=True, name="rim", **le))
    # goggles
    from scipy.spatial import cKDTree

    tr = cKDTree(P[:, m0:].reshape(-1, 3)[:, :2])
    for s in (1, -1):
        i = tr.query([[s * (e[0] + .0015), e[1] + .0015]])[1][0]
        p = P[:, m0:].reshape(-1, 3)[i].copy()
        d = geom.normalize(V3(s * .26, .06, 1))
        G = basis(d)
        p = V3(s * (e[0] + .0015), e[1] + .0015, p[2] - .001)
        out.append(lathe([(.0262, -.016), (.0262, .0045), (.0252, .0082), (.0232, .0092), (.0212, .0082), (.0206, .0050)], 56, axis=2, name="goggle", **br).moved(G, p))
        out.append(lathe([(.0210, .0052), (.0170, .0072), (.0100, .0090), (0, .0098)], 56, axis=2, name="lens", fabric="gloss_plastic", color=glass, area=3).moved(G, p))
        kk = angles(10) + .2
        out.append(studs(p + d * .0088 + (np.stack([np.sin(kk), np.cos(kk), 0 * kk], 1) * .0232) @ G.T, np.repeat(d[None], 10, 0), .0013, .0010, 9, "dome", name="screw", **br))
    # metal tip and two rings on the beak
    for j, (w, h) in ((14, (.0024, .0052)),):
        C = P[:, j]
        o = geom.normalize(C - C.mean(0))
        out.append(tube(C + o * .0010, oval(h, w * 1.6, 9, 3), o, closed=True, name="ring", **br))
    tipn = geom.vertex_normals(out[0].V, out[0].F)
    # straps behind the head
    for y0, sl in ((e[1] + .040, .05), (e[1] - .062, -.10)):
        q, N = taut(S, V3(0, y0, .030), V3(0, 1, sl), .0135, .0012, 170, 4, blur=3)
        out.append(band(q, N, .0020, True, name="strap", **le))

    def paint(cv):
        m = cv.at("mask")
        an, k = cv.col(0), cv.col(1) * (M - 1)
        rad = np.hypot(cv.P[..., 0], cv.P[..., 1] - root[1])
        on = m & (k < m0 + 1) & (k > 3)
        size = .030 * np.clip(k / m0, .15, 1)
        for x0 in (0, np.pi / 2, np.pi, 3 * np.pi / 2):  # four pieces of leather sewn together
            f = turn(an - x0) * size
            cv.groove(f, on, .0009, .0009, .45)
            for s in (-1, 1):
                cv.stitch(f - s * .0032, on & (np.abs(f) < .008), "#c4a679", .0036, .0014, .0009, .0005)
        cv.groove(k - (m0 - .5), m & (np.abs(k - m0) < 3), .28, .0008, .45)
        cv.stitch((k - (m0 + 1.2)) * .0030, m & (np.abs(k - m0) < 5), "#c4a679", .0036, .0014, .0009, .0005)
        cv.stitch((k - (M - 3.0)) * .0030, m & (k > M - 7), "#c4a679", .0036, .0014, .0009, .0005)
        # air holes on both sides of the beak
        z_ = np.zeros(cv.mask.shape, np.uint8)
        for s in (-1, 1):
            for i in range(6):
                for j in (-1, 1):
                    f, g = (turn(an - s * np.pi / 2) - j * .30) * size, (k - (20 + i * 2.6)) * .0047
                    z_[m & (np.hypot(f, g) < .0017)] = 255
        cv.holes(z_, .0014, "#070504")
        w = cv.at("mask", "strap", "rim")
        cv.crease(w * .7, cv.P[..., 0] + cv.P[..., 2] * .3, cv.P[..., 1], .0005, 130, 4, .22)
        cv.worn(w, .30, 26)
        from outfit_things import old_metal

        old_metal(cv, cv.at("goggle", "ring", "screw"), .45, 3)

    return out, paint


thing("mask_plague", "Beak mask of a plague doctor", "mask", "plague doctor beak bird crow medieval leather mask steampunk horror venetian", moves="rigid", bone="head", gap=.0010, hair="")(beak)


# ---------------------------------------------------------------- space helmet: clear visor in a white shell, metal neck ring, soft neck
def space_helmet(color="#e9e8e4", ring="#aeb3b8", glass="#dfe9ee"):
    n, a = 160, angles(160)
    d = np.stack([np.sin(a), 0 * a, np.cos(a)], 1)
    c, tilt = np.array([0, 1.497, .024]), .20  # middle of the ring, how much lower it is in front
    low = c + d * .122 - UP * (.122 * np.cos(a) * tilt)[:, None]
    v = np.linspace(0, 1, 46)
    t = -.70 + (np.pi / 2 + .70) * v  # from the ring to the top of an egg around the head
    egg = np.stack([np.sin(a)[:, None] * .156 * np.cos(t)[None], 1.648 + .170 * np.sin(t)[None].repeat(n, 0), .040 + np.cos(a)[:, None] * .168 * np.cos(t)[None]], -1)
    k = np.clip(1 - v / .16, 0, 1)[None, :, None] ** 1.6
    P = low[:, None] * k + egg * (1 - k)
    p = grid(np.concatenate([P, P[:1]]), name="shell", fabric="gloss_plastic", color=color, area=1)
    side = np.abs(np.arctan2(p.V[:, 0], p.V[:, 2] - .040)) / 1.28
    high = (p.V[:, 1] - 1.640) / np.where(p.V[:, 1] > 1.640, .110, .108)
    f = 1 - (side ** 3.2 + np.abs(high) ** 3.2) ** (1 / 3.2)
    out = list(shell(cut(p, f, "-"), .0042, 2))
    lens = cut(p, f, "+")
    lens.name, lens.fabric, lens.color, lens.area, lens.opacity = "lens", "glass", glass, 3, .10
    out.append(lens)
    q = np.linspace(0, 2 * np.pi, 140, endpoint=False)  # rubber frame around the visor
    sgn = lambda x: np.sign(x) * np.abs(x) ** (2 / 3.2)
    th, y = 1.28 * sgn(np.cos(q)), 1.640 + np.where(np.sin(q) > 0, .110, .108) * sgn(np.sin(q))
    s = np.sqrt(np.clip(1 - ((y - 1.648) / .170) ** 2, 0, 1))
    C = smooth_curve(np.stack([np.sin(th) * .156 * s, y, .040 + np.cos(th) * .168 * s], 1), 200, True)
    N = geom.normalize((C - [0, 1.648, .040]) / np.array([.156, .170, .168]) ** 2)
    out.append(tube(C + N * .0012, oval(.013, .0095, 12, 2.6), up=N, closed=True, name="frame", fabric="rubber", color="#2a2c2f"))
    M = basis(geom.normalize(np.array([0, 1.0, tilt])), FRONT)
    prof = [(.1190, -.0170), (.1335, -.0170), (.1365, -.0140), (.1365, -.0040), (.1345, -.0025), (.1345, .0025), (.1365, .0040), (.1365, .0140), (.1335, .0170), (.1190, .0170), (.1190, -.0170)]
    A = np.arange(n + 1) / n * 2 * np.pi
    R = np.stack([[c + M @ np.array([r * np.sin(x), r * np.cos(x), h]) for r, h in prof] for x in A])
    out.append(grid(R, name="ring", fabric="steel", color=ring, area=2))
    A = np.arange(12) / 12 * 2 * np.pi + .13
    D = np.stack([M @ np.array([np.sin(x), np.cos(x), 0]) for x in A])
    out.append(studs(c + D * .1365, D, .0052, .0040, 12, "dome", fabric="steel", color=ring, area=2, keep=2))
    dn = geom.normalize(-UP - .62 * d)  # soft neck: from the ring inwards and down to the body
    foot = low - UP * .013 + d * .004
    hit = np.linalg.norm(skin(foot, dn) - foot, axis=1)
    L = gaussian_filter(np.clip(np.where(np.isfinite(hit), hit, .05) - .009, .004, .062), 5, mode="wrap")
    w = np.linspace(0, 1, 17)
    X = foot[:, None] + dn[:, None] * (L[:, None] * w)[..., None] + d[:, None] * (.0042 * np.sin(w * np.pi * 5) * np.minimum(L[:, None] / .03, 1))[..., None]
    out += list(shell(grid(np.concatenate([X, X[:1]])[:, ::-1], name="neck", fabric="nylon", color="#6d7379", area=2), .0016, 2))
    for s in (1, -1):  # round caps over the ears, lamp above them
        G = basis(np.array([s, .06, -.05]), UP)
        out.append(turned(lathe([(.0290, -.004), (.0290, .0060), (.0265, .0085), (.0190, .0092), (.0175, .0070), (0, .0070)], 48, axis=2, name="pod", fabric="gloss_plastic", color=ring, area=2, keep=3), G, np.array([s * .1545, 1.640, .0])))
        G = basis(geom.normalize(np.array([s * .30, .10, 1.0])), UP)
        at = np.array([s * .1360, 1.748, .052])
        out.append(turned(box(.034, .024, .046, .007, name="lamp", fabric="gloss_plastic", color=color, area=1, keep=3), G, at))
        out.append(turned(lathe([(.0095, 0), (.0088, .0016), (0, .0030)], 28, axis=2, name="light", fabric="gloss_plastic", color="#f4f6f2", keep=2), G, at + G @ np.array([0, 0, .0232])))

    def paint(cv):
        cv.worn(cv.at("shell", "pod", "lamp"), .10, 21)
        old_metal(cv, cv.at("ring", "studs"), .20, 8)

    return out, paint


thing("helmet_space", "Space helmet with clear visor", tags="space helmet astronaut cosmonaut spaceman spacesuit spacewalk nasa moon mars science fiction", hair="inside", **(HD | {"see_through": True, "push": False}))(space_helmet)


# ---------------------------------------------------------------- firefighter's helmet: ribbed dome, long brim behind, shield in front
def fire_helmet(color="#a81d18", shield="#e9e4d6", tape="#d3e02b"):
    n, a = 192, angles(192)
    a, B = head_band(1.664, 1.652, .0145, n=n)
    prof = [(1, 0), (1.012, .018), (1.0, .040), (.965, .064), (.89, .087), (.76, .107), (.57, .122), (.33, .131), (.12, .134), (0, .1345)]
    P = loft(B, prof, 44, tilt=.8)
    m = P.shape[1]
    N = geom.normalize(np.cross(np.gradient(np.concatenate([P[-2:], P, P[:2]]), axis=0)[2:-2], np.gradient(P, axis=1)))
    N[:, -3:] = UP
    N *= np.sign((N * (P - B.mean(0))).sum(-1, keepdims=True) + 1e-9)
    u = np.linspace(0, 1, m)
    near = (a[:, None] + np.pi / 8) % (np.pi / 4) - np.pi / 8  # eight ribs that meet at the top
    r = np.maximum(np.linalg.norm(P[..., [0, 2]] - P[:, -1:][..., [0, 2]], axis=-1), .004)
    P = P + N * (.0050 * np.exp(-((near * r / .0052) ** 2)) * ease(u, .14, .28) * ease(1 - u, 0, .10))[..., None]
    f = dict(fabric="gloss_plastic", color=color, area=1)
    out = list(shell(disc(P, [(0, 20, "strip"), (20, m - 1, "flat")], name="dome", **f), .0030, 2))
    back = np.clip(-np.cos(a), 0, 1) ** 1.5
    reach = .040 + .012 * np.sin(a) ** 2 + .080 * back + .004 * np.clip(np.cos(a), 0, 1)
    R = bent_brim(B, reach, -.012 - .040 * back - .006 * np.sin(a) ** 2, .030, .002, 18)
    out += list(shell(disc(R, [(0, 17, "flat")], name="brim", **f), .0036, 3))
    st, _, _ = hat_ribbon(P, B, .013, .0018, name="trim", fabric="rubber", color="#1c1b1b")
    out.append(st)
    i0 = np.arange(8) * n // 8 + n // 16  # bright patches between the ribs
    for j in i0:
        if np.cos(a[j]) > .8:
            continue
        cols = np.arange(j - 6, j + 7) % n
        out.append(shell(grid(P[cols][:, 12:19] + N[cols][:, 12:19] * .0009, name="tape", fabric="gloss_plastic", color=tape, area=3), .0006, 1)[0])
    w = np.linspace(0, 2 * np.pi, 72, endpoint=False)  # the shield stands on the front brim and is held at the top
    X, Y = .045 * np.sign(np.cos(w)) * np.abs(np.cos(w)) ** .55, .058 * np.sign(np.sin(w)) * np.abs(np.sin(w)) ** .62
    X = X * (1 + .16 * Y / .058)
    Y = Y - .012 * np.clip(-Y / .058, 0, 1) * (1 - np.abs(X) / .05)
    foot, top = P[0, 3] + FRONT * .013 + UP * .004, P[0, 20] + FRONT * .012
    G = basis(geom.normalize(np.cross([1.0, 0, 0], geom.normalize(top - foot))), UP)
    at = foot + geom.normalize(top - foot) * .062
    pl = local(plate(np.stack([X, Y], 1), .0042, name="shield", fabric="gloss_plastic", color=shield, area=2))
    pl.V[:, 2] -= 5.5 * pl.V[:, 0] ** 2  # it follows the round front
    out.append(turned(pl, G, at))
    out.append(turned(lathe([(.0065, -.004), (.0065, .0030), (.0045, .0052), (0, .0060)], 24, axis=2, name="stud", fabric="brushed_gold", color="#b99648", keep=2), G, at + G @ np.array([0, .046, .0010])))
    out.append(tube(smooth_curve(np.stack([at + G @ np.array([0, .040, -.004]), P[0, 24] + N[0, 24] * .008, P[0, 30] + N[0, 30] * .003]), 20), oval(.012, .005, 10, 3), up=N[0, 26], name="holder", fabric="brushed_gold", color="#b99648", keep=3))

    def paint(cv):
        cv.worn(cv.at("dome", "brim"), .22, 31)
        w = cv.at("shield")
        U, V = cv.col(0), cv.col(1)
        edge = np.maximum(np.abs(U) / (.045 * (1 + .16 * V / .058)), np.abs(V) / .058)
        line = np.exp(-(((edge - .86) / .022) ** 4)) * w
        ink = np.maximum(line, np.maximum(stamp(U, V - .026, words("FIRE", thick=9), .050), stamp(U, V + .016, words("27", thick=11), .040)) * w * (cv.col(2) > 0))
        cv.fill(ink, "#7c1512")

    return out, paint


thing("helmet_firefighter", "Firefighter helmet", tags="firefighter fireman fire helmet rescue emergency job", hair="tuck", **HD)(fire_helmet)
