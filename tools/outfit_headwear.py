"""Caps, helmets, headsets, crowns, ties: things for the head and the neck. Build them with outfit_things.py."""
from outfit_model import band, shell
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, LEFT, UP, ball, basis, box, cap, cut, dataclasses, disc, frame, gem, geom, grid, head_band, join, lathe, local, loft, mirror, np, old_metal, oval, plate, ribbon, rounded, smooth_curve, solid, star, studs, taut, thing, tube  # noqa: E402

V3 = lambda *a: np.array(a, float)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
turn = lambda a: (a + np.pi) % (2 * np.pi) - np.pi  # angle seen from the front, -pi..pi


# ---------------------------------------------------------------- caps

def visor(B, length=.070, half=1.13, drop=.11, bow=3.4, m=12, n=57, th=.0032, **k):
    """Peak over the front part of a band curve."""
    a = np.arange(len(B)) / len(B) * 2 * np.pi
    q = np.linspace(-half, half, n)
    at = lambda j: np.interp(q % (2 * np.pi), np.r_[a, 2 * np.pi], np.r_[B[:, j], B[0, j]])
    S = np.stack([at(0), at(1), at(2)], 1)
    L = length * np.maximum(1 - (q / half) ** 2, 0) ** .62
    v = np.linspace(0, 1, m)
    P = S[:, None] + np.stack([S[:, :1] * .10 * v, -drop * L[:, None] * v - bow * S[:, :1] ** 2 * v ** 1.1, L[:, None] * v], -1)
    P[..., 1] -= .0012
    p = grid(np.concatenate([P, np.stack(np.broadcast_arrays(q[:, None], L[:, None] * (1 - v)), -1)], -1), name="peak", **k)
    return p if geom.vertex_normals(p.V, p.F)[:, 1].mean() > 0 else p.flipped()


def cap_ball(cloth="twill", color="#24314b", peak="#24314b", mesh=False, front=None):
    a, B = head_band(1.651, 1.616, .0042)
    B = B + V3(0, 0, .001)
    k = dict(fabric=cloth, color=color, area=1)
    P = loft(B, [(1, 0), (1.012, .020), (1.0, .043), (.90, .064), (.66, .0790), (.33, .0862), (0, .0880)], 30, lean=.004, tilt=.8)
    crown = disc(P, [(0, 14, "strip"), (14, 29, "flat")], **k)
    c = B.mean(0)
    arch = lambda X: np.hypot(np.arctan2(X[:, 0], -(X[:, 2] - c[2])) * .085 / .040, (X[:, 1] - 1.606) / .036) - 1  # opening at the back
    crown = cut(crown, np.where(crown.V[:, 2] < c[2], arch(crown.V), 1.0), "+")
    o, i = shell(crown, .0012, 2)
    parts = [o, i]
    pk = visor(B, fabric=cloth if not mesh else "twill", color=peak, area=2)
    parts += list(shell(pk, .0034, 3))
    S = solid("head")
    back = [i_ for i_ in range(len(B)) if abs(turn(a[i_])) > np.pi - .62]
    st = B[back] + V3(0, .0085, 0)
    n = geom.normalize((st - c) * [1, 0, 1])
    q = np.stack([st - UP * .0075, st - UP * .0025, st + UP * .0025, st + UP * .0075], 1)
    parts.append(band(q, np.repeat(n[:, None], 4, 1), .0018, name="strap", fabric=cloth if not mesh else "gloss_plastic", color=color, area=1))
    top = P[:, -1].mean(0)
    parts.append(lathe([(0, .0034), (.0035, .0031), (.0062, .0018), (.0070, 0), (.0064, -.0012)], 24, name="button", fabric=cloth, color=peak, area=2).moved(shift=top))
    r = P[:, 17]
    idx = [round((j + .5) / 6 * len(B)) % len(B) for j in range(6)]
    if not mesh:
        nn = geom.vertex_normals(o.V, o.F)
        from scipy.spatial import cKDTree

        t = cKDTree(o.V).query(r[idx])[1]
        for h in t:
            z = nn[h] * np.sign(nn[h] @ (o.V[h] - c))
            parts.append(tube(np.c_[oval(.0052, .0052, 18), np.zeros(18)], oval(.0014, .0010, 7), FRONT, closed=True, name="eyelet", fabric=cloth, color=color, area=1).moved(basis(z), o.V[h] + z * .0002))

    def paint(cv):
        m = cv.at("crown")
        an = cv.col(0)
        rr = np.hypot(cv.P[..., 0], cv.P[..., 2] - c[2])
        seam = np.abs((an / (np.pi / 3) + .5) % 1 - .5) * (np.pi / 3) * np.maximum(rr, .004)
        cv.groove(seam, m, .0007, .0008, .35)
        thread = "#%02x%02x%02x" % tuple(int(255 * min(1, x * 1.35 + .05)) for x in np.median(cv.C[m], 0)) if m.any() else "#888888"
        for d in (.0032,):
            cv.stitch(seam - d, m & (seam < .02), thread, .0024, .0009, .0006, .0003)
        cv.stitch(cv.P[..., 1] - (np.interp(an % (2 * np.pi), a, B[:, 1]) + .0165), m & (cv.col(1) < .5), thread, .0024, .0009, .0006, .0003)
        if mesh:
            f = np.abs(turn(an)) > np.pi / 3
            cv.fill(m & ~f, front or "#e9e4d8", 3)
        w = cv.at("peak")
        e = cv.col(1)
        for d in np.arange(.0045, .040, .0052):
            cv.stitch(e - d, w & (np.abs(cv.col(0)) < 1.04), thread, .0024, .0009, .0006, .00035)
        cv.worn(cv.mask, .05, 40)
        s = cv.at("strap")
        cv.stitch(np.abs(cv.X[..., 4]) - .0052, s & (cv.X[..., 5] > .5), thread, .0022, .0009, .0005, .0003)

    return parts, paint


def straw_hat(color="#cfae6e", ribbon="#3a2a22"):
    """Sewn from one long braid: the rows run round crown and brim."""
    a, B = head_band(1.660, 1.632, .006, n=120)
    pinch = 1 - .10 * np.exp(-((np.abs(np.sin(a)) - .62) / .30) ** 2) * (np.cos(a) > 0)
    P = loft(B, [(1, 0), (1.0, .030), (.975, .062), (.90, .092), (.70, .108), (.35, .110), (0, .106)], 34, lean=.004, tilt=.7)
    c = P[:, -1:].mean(0, keepdims=True)
    k = np.clip((np.linspace(0, 1, 34) - .35) / .4, 0, 1)[None, :, None]
    P = c * [1, 0, 1] + P * [0, 1, 0] + (P - c) * [1, 0, 1] * (1 + (pinch[:, None, None] - 1) * k)
    K = dict(fabric="straw", color=color, area=1)
    crown = disc(P, [(0, 19, "strip"), (19, 33, "flat")], name="crown", **K)
    wide = .098 + .006 * np.cos(a) - .004 * np.cos(2 * a)
    R = brim(B, wide, lambda A, v: -.016 * v ** 1.4 * (.75 + .25 * np.cos(A)) + .012 * v ** 2 * np.abs(np.sin(A)) + .0035 * np.sin(3 * A + .6) * v ** 2, m=16)
    flat = disc(R, [(0, 15, "flat")], name="brim", **K)
    parts = [*shell(crown, .0022, 2), *shell(flat, .0026, 3)]
    n = geom.normalize((B - B.mean(0)) * [1, 0, 1])
    Q = np.stack([P[:, 0] * (1 - t) + (P[:, 0] + (P[:, 12] - P[:, 0]) * .5) * t for t in (.03, .35, .68, 1.0)], 1)
    parts.append(band(Q + n[:, None] * .0012, np.repeat(n[:, None], 4, 1), .0012, loop=True, name="ribbon", fabric="rib_fine", color=ribbon, area=2))

    def paint(cv):
        for name, L in (("crown", .19), ("brim", .10)):
            m = cv.at(name)
            row = cv.col(1) * L / .0075
            f = row - np.floor(row)
            cv.H += m * .0007 * np.sqrt(np.clip(1 - (2 * f - 1) ** 2, 0, 1))
            cv.shade(1 - .38 * m * np.exp(-(np.minimum(f, 1 - f) / .10) ** 2))
            cv.shade(1 + m * .16 * (noise_of(np.floor(row) * 7.3 + np.floor(cv.col(0) * 38 + row)) - .5))

    return parts, paint


def noise_of(x):
    return np.modf(np.abs(np.sin(x * 12.9898) * 43758.5453))[0]


HD = dict(slot="head", moves="rigid", bone="head", gap=.0015)
thing("cap_baseball", "Baseball cap", tags="casual sport summer street", hair="tuck", **HD)(cap_ball)
thing("cap_baseball_washed", "Washed cotton cap", tags="casual summer dad", args=dict(cloth="canvas", color="#a89a7e", peak="#a89a7e"), hair="tuck", **HD)(cap_ball)
thing("cap_trucker", "Trucker cap", tags="casual country driver", args=dict(cloth="athletic_mesh", color="#b1392f", peak="#b1392f", mesh=True), hair="tuck", **HD)(cap_ball)
thing("hat_straw_wide", "Wide straw hat", tags="summer beach farm garden sun", hair="tuck", **HD)(straw_hat)


# ---------------------------------------------------------------- helmets

def hard_hat(color="#e8b21c"):
    a, B = head_band(1.652, 1.634, .015, n=120)
    k = dict(fabric="gloss_plastic", color=color, area=1)
    P = loft(B, [(1, 0), (1.03, .012), (1.02, .036), (.93, .060), (.70, .0795), (.36, .0895), (0, .0920)], 36, lean=.002)
    c = B.mean(0)
    # three ribs from front to back
    x = P[..., 0]
    top = ease(P[..., 1], c[1] + .030, c[1] + .066)
    rib = sum(h * np.exp(-((x - x0) / w) ** 4) for x0, w, h in ((0, .0105, .0062), (.036, .0052, .0036), (-.036, .0052, .0036)))
    P = P + (rib * top)[..., None] * geom.normalize((P - (c - UP * .02)) * [.4, 1, .6])
    f = np.abs(turn(a))
    wide = .010 + .034 * np.maximum(np.cos(np.clip(f / 1.25, 0, np.pi / 2)), 0) ** .8 + .006 * ease(f, 2.2, 3.1)
    d = geom.normalize((B - c) * [1, 0, 1])
    v = np.linspace(1, 0, 8)[None, :, None]
    down = np.stack([0 * wide, -.30 * wide - .10 * np.abs(B[:, 0]) ** 1.2 * (wide > .02), 0 * wide], 1)
    E = B[:, None] + (d * wide[:, None] + down)[:, None] * v - UP * (.003 * np.sin(np.pi * v))
    net = np.concatenate([E, P[:, 1:]], 1)
    sh = disc(net, [(0, 24, "strip"), (24, net.shape[1] - 1, "flat")], name="shell", **k)
    out = list(shell(sh, .0024, 3))
    # gutter edge, inner band and web
    out.append(tube(net[:, 0] - UP * .0006, oval(.0034, .0034, 8), UP, closed=True, name="edge", **k))
    _, B2 = head_band(1.640, 1.622, .0030, n=96)
    n2 = geom.normalize((B2 - B2.mean(0)) * [1, 0, 1])
    q = np.stack([B2 - UP * (.014 - j * .007) for j in range(5)], 1)
    out.append(band(q, np.repeat(n2[:, None], 5, 1), .0022, True, name="inner", fabric="plastic", color="#26282b", area=3))
    H = solid("head")
    for t in (0, np.pi / 3, 2 * np.pi / 3):
        u = V3(np.sin(t), 0, np.cos(t))
        s = np.linspace(-1.25, 1.25, 25)
        o = V3(0, 1.625, .030)
        pts = H.hit(o, np.sin(s)[:, None] * u + np.cos(s)[:, None] * UP, .2, .004)
        w = np.cross(u, UP)
        q = pts[:, None] + w * np.array([-.009, 0, .009])[None, :, None]
        out.append(band(q, np.repeat(geom.normalize(pts - o)[:, None], 3, 1), .0012, name="web", fabric="webbing", color="#2f3236", area=3, keep=2))

    def paint(cv):
        m = cv.at("shell", "edge")
        old_metal(cv, m, .10, 4)
        cv.worn(m, .05, 14)
        cv.shade(1 - .25 * m * ease(cv.noise(26, 4, 9), .25, .6) * .6)

    return out, paint


thing("helmet_hardhat", "Construction helmet", tags="worker building safety", hair="tuck", **HD)(hard_hat)
thing("helmet_hardhat_white", "White site helmet", tags="worker engineer safety", args=dict(color="#e9e9e6"), hair="tuck", **HD)(hard_hat)


def combat(color="#4c4f3c"):
    """Modern cut-away helmet with rails, front mount and chin strap."""
    a, B = head_band(1.648, 1.560, .017, n=132)
    f = np.abs(turn(a))
    # the edge rises over the ears
    y = np.interp(f, [0, .55, .95, 1.35, 1.75, 2.15, 2.6, np.pi], [1.648, 1.646, 1.632, 1.618, 1.606, 1.572, 1.556, 1.553])
    S = solid("head")
    B = S.around((0, .028), y, a % (2 * np.pi), .017)
    H = 1.728
    s = np.linspace(0, 1, 34)
    c = V3(0, 1.60, .028)
    rows = []
    for j, t in enumerate(s):
        th = t * np.pi / 2
        rows.append(np.stack([c[0] + (B[:, 0] - c[0]) * np.cos(th) ** .78, B[:, 1] + (H - B[:, 1]) * np.sin(th) ** .92, c[2] + (B[:, 2] - c[2]) * np.cos(th) ** .78], 1))
    P = np.stack(rows, 1)
    Q = S.snap(P, .017, 2)
    P = np.where((S.val(P) < .016)[..., None], Q, P)
    k = dict(fabric="canvas", color=color, area=1)
    sh = disc(P, [(0, 18, "strip"), (18, 33, "flat")], name="shell", **k)
    o, i = shell(sh, .0065, 4, inner="pad")
    out = [o, dataclasses.replace(i, fabric="neoprene", color="#1d1f1e", area=2)]
    hard = dict(fabric="plastic", color="#23251f", area=2)
    out.append(tube(B - UP * .0004, oval(.0078, .0040, 10, 2.6), UP, closed=True, name="rim", fabric="rubber", color="#1e201c", area=2))
    # rails
    j0 = int(np.argmin(np.abs(turn(a) - 1.45)))
    line = P[j0 - 13:j0 + 15, 5]
    n = geom.normalize((line - c) * [1, .25, 1])
    rail = tube(smooth_curve(line + n * .0030, 40), oval(.0085, .0190, 14, 5), np.repeat([UP], 40, 0), name="rail", **hard)
    out += [rail, mirror(rail)]
    bolts = studs(line[[3, 13, 24]] + n[[3, 13, 24]] * .0068, n[[3, 13, 24]], .0030, .0016, 12, "flat", name="bolt", fabric="black_metal", color="#2b2d2f", area=2)
    out += [bolts, mirror(bolts)]
    # front mount
    p = P[0, 11]
    z = geom.normalize((p - c) * [0, 1, 1])
    M = frame(z, LEFT)
    out.append(box(.040, .046, .0060, .006, 40, 4, name="mount", **hard).moved(M, p + z * .0020))
    out.append(box(.022, .026, .0075, .003, 32, 4, name="mount", fabric="black_metal", color="#33363a", area=2).moved(M, p + z * .0044 - UP * .004))
    # chin strap
    F = solid("face")
    chin = V3(0, 1.4885, .128)
    for side in (1, -1):
        ear = V3(side * .0905, 1.612, .062)
        nape = V3(side * .0800, 1.578, -.018)
        jaw = V3(side * .0720, 1.545, .052)
        ch = V3(side * .020, 1.4860, .1190)
        for A, w in (((ear, V3(side * .083, 1.580, .060), jaw), .013), ((nape, V3(side * .079, 1.560, .018), jaw), .013), ((jaw, V3(side * .055, 1.512, .092), ch), .015)):
            C = smooth_curve(A, 24)
            nn = geom.normalize(C - V3(0, 1.57, .035))
            t = geom.normalize(np.gradient(C, axis=0))
            b = geom.normalize(np.cross(t, nn))
            q = C[:, None] + b[:, None] * np.linspace(-w / 2, w / 2, 4)[None, :, None]
            out.append(band(q, np.repeat(nn[:, None], 4, 1), .0016, name="chin", fabric="webbing", color="#3a3c30", area=3))
    cp = np.stack([V3(x, 1.4862 + 9 * x * x, .1215 - 7 * x * x) for x in np.linspace(-.027, .027, 15)])
    nn = geom.normalize(cp - V3(0, 1.545, .060))
    q = cp[:, None] + geom.normalize(np.cross(np.gradient(cp, axis=0), nn))[:, None] * np.linspace(-.012, .012, 5)[None, :, None]
    out.append(band(q, np.repeat(nn[:, None], 5, 1), .0040, name="cup", fabric="padded_leather", color="#26271f", area=3))

    def paint(cv):
        m = cv.at("shell")
        an, t = cv.col(0), cv.col(1)
        f_ = turn(an)
        for a0, w, lo, hi in ((0, .34, .62, .93), (np.pi, .50, .30, .62), (1.55, .30, .48, .72), (-1.55, .30, .48, .72)):  # hook-and-loop fields
            d = np.maximum(np.abs(turn(an - a0)) - w * (1.1 - .45 * t), np.maximum(lo - t, t - hi) * 1.6) * -.09
            cv.edge(d, m, .0009, .0005, .30)
            cv.shade(1 - .16 * m * (d > 0))
            cv.H += .00022 * cv.noise(1400, 1, 3) * m * (d > 0)
            cv.stitch(d - .0032, m, "#2f3127", .0025, .0010, .0006, .0003)
        cv.worn(m, .10, 26)
        cv.H += .0003 * cv.noise(300, 2, 7) * m

    return out, paint


thing("helmet_combat", "Modern combat helmet", tags="soldier military tactical", hair="tuck", **HD)(combat)
thing("helmet_combat_black", "Black tactical helmet", tags="police tactical guard", args=dict(color="#24262a"), hair="tuck", **HD)(combat)


def great_helm():
    """Knight's helmet with a flat top, eye slits and a brass cross."""
    n, a = 160, np.arange(160) / 160 * 2 * np.pi
    f = np.abs(turn(a))
    lv = np.array([(1.452, 1.02), (1.500, 1.01), (1.560, 1.00), (1.610, .995), (1.660, .975), (1.700, .93), (1.718, .88), (1.727, .80)])
    s = np.linspace(0, 1, 46)
    y = np.interp(s, np.linspace(0, 1, 8), lv[:, 0])
    k_ = np.interp(y, lv[:, 0], lv[:, 1])
    rx, rf, rb = .1060, .1330, .1080
    ridge = 1 + .055 * np.exp(-(f / .22) ** 2)
    sn, cs = np.sin(a), np.cos(a)
    R = 1 / np.sqrt((np.abs(sn) / rx) ** 2.3 + (np.abs(cs) / np.where(cs > 0, rf, rb)) ** 2.3) ** (2 / 2.3) * 1.0
    P = np.stack([R[:, None] * sn[:, None] * k_, np.broadcast_to(y, (n, 46)) - .040 * np.exp(-(f / .5) ** 2)[:, None] * ease(1 - s, .72, 1), .036 + (R * ridge)[:, None] * cs[:, None] * k_], -1)
    c = P[:, -1].mean(0)
    lid = c + (P[:, -1:] - c) * np.linspace(1, 0, 12)[1:][None, :, None]
    lid[..., 1] += .0035 * (1 - np.linspace(1, 0, 12)[1:] ** 2)
    net = np.concatenate([P, lid], 1)
    st = dict(fabric="polished_metal", color="#82868d", area=1)
    p = disc(net, [(0, 45, "strip"), (45, net.shape[1] - 1, "flat")], name="shell", **st)
    ax, ay = np.abs(p.V[:, 0]), p.V[:, 1]
    front = p.V[:, 2] > .06
    slit = np.where(front, np.maximum(np.maximum(.0085 - ax, ax - .080), np.abs(ay - 1.6035) - .0048), 1.0)
    p = cut(p, slit, "+")
    out = list(shell(p, .0018, 3))
    br = dict(fabric="brass", color="#b9964a", area=2)

    def over(w, name="cross", lift=.0016):
        q = disc(net, [(0, 45, "strip")], name=name, **br)
        N = geom.vertex_normals(q.V, q.F)
        q.X[:, :3] += N * lift
        return cut(q, w(q.V), "+")

    q = over(lambda V: -np.where(V[:, 2] > .05, np.minimum(np.abs(V[:, 0]) - .0080, np.maximum(np.abs(np.abs(V[:, 1] - 1.6035) - .0105) - .0052, np.abs(V[:, 0]) - .090)), 1.0))
    out += list(shell(q, .0016, 2))
    B0 = P[:, 0]
    out.append(tube(B0, oval(.0042, .0046, 10), UP, closed=True, name="edge", **st))
    idx = np.arange(0, n, 8)
    N = geom.normalize((P[idx, 42] - V3(0, 0, .036)) * [1, 0, 1])
    out.append(studs(P[idx, 40] + N * .0006, N, .0032, .0022, 10, "dome", name="rivet", fabric="steel", color="#a4a8ac", area=1))
    ys = np.array([1.47, 1.505, 1.54, 1.575, 1.632, 1.662])
    zf = np.array([P[0, int(np.argmin(np.abs(P[0, :46, 1] - q_))), 2] for q_ in ys])
    out.append(studs(np.stack([0 * ys, ys, zf + .0032], 1), np.tile(FRONT, (6, 1)), .0026, .0020, 10, "dome", name="rivet", fabric="brass", color="#c8a65a", area=2))

    def paint(cv):
        m = cv.at("shell")
        X, Y, Z = cv.P[..., 0], cv.P[..., 1], cv.P[..., 2]
        z_ = np.zeros(cv.mask.shape, np.uint8)
        gx, gy = (np.abs(X) - .026) / .0085, (Y - 1.505) / .0085
        i, j = np.round(gx), np.round(gy)
        ok = m & (Z > .06) & (i >= 0) & (i <= 4) & (j >= 0) & (j <= 6) & ((i + j) % 2 == 0)
        z_[ok & (np.hypot((gx - i) * .0085, (gy - j) * .0085) < .0019)] = 255
        cv.holes(z_, .0016, "#050505")
        cv.groove(Y - 1.628, m, .0006, .0008, .45)
        old_metal(cv, cv.mask, .40, 3)
        cv.H += .0006 * cv.noise(42, 3, 8) * m
        cv.worn(cv.mask, .12, 30)

    return out, paint


thing("helmet_great", "Great helm", tags="knight medieval armour crusader", hair="hide", **HD)(great_helm)


# ---------------------------------------------------------------- headsets

def headset(mic=True, color="#1b1d21", accent="#c43b34"):
    hard, soft, met = dict(fabric="plastic", color=color, area=1), dict(fabric="padded_leather", color="#151617", area=1), dict(fabric="steel", color="#a9adb2", area=3)
    e, out = V3(.0905, 1.5745, .0300), []
    tilt = geom.normalize(V3(1, .07, .05))
    M = np.stack([geom.normalize(np.cross(UP, tilt)) * -1, tilt, np.cross(geom.normalize(np.cross(UP, tilt)) * -1, tilt)], 1)
    T = np.stack([M[:, 0], tilt, np.cross(M[:, 0], tilt)], 1)
    sq = lambda p: dataclasses.replace(p, X=np.c_[p.X[:, 0] * .86, p.X[:, 1], p.X[:, 2] * 1.06, p.X[:, 3:]])
    L = oval(.066, .082, 56, 2.3)
    cush = tube(np.c_[L[:, 0], np.zeros(56), L[:, 1]], oval(.021, .020, 16, 2.4), UP, closed=True, name="cushion", **soft)
    cup = lathe([(.0300, .004), (.0425, .005), (.0450, .010), (.0445, .017), (.0405, .0235), (.0330, .0268), (.0300, .0272), (.0290, .0262), (.0150, .0268), (0, .0270)], 64, name="cup", **hard)
    ringp = lathe([(.0296, .0262), (.0312, .0278), (.0296, .0284), (.0282, .0272)], 64, name="ring", fabric="gloss_plastic", color=accent, area=2)
    mesh_ = lathe([(.0310, .0010), (0, .0018)], 48, name="speaker", fabric="athletic_mesh", color="#101112", area=1)
    side = [local(sq(q)).moved(T, e) for q in (cush, cup, ringp, mesh_)]
    top = 1.7205
    w = np.linspace(-np.pi / 2 * .97, np.pi / 2 * .97, 61)
    arc = np.stack([.1065 * np.sin(w), 1.600 + (top + .010 - 1.600) * np.maximum(np.cos(w), 0) ** .80, np.full(61, .0280)], 1)
    nn = geom.normalize(np.cross(np.gradient(arc, axis=0), FRONT))
    nn = np.where((nn @ UP)[:, None] * 1 + (nn * (arc - V3(0, 1.6, .028))).sum(1)[:, None] < 0, -nn, nn)
    wide = np.interp(np.abs(w), [0, 1.1, 1.52], [.030, .026, .016])
    bandp = tube(arc, oval(1, 1, 16, 4), nn, scale=np.c_[wide, np.full(61, .0050)], name="band", **hard)
    s = np.abs(w) < 1.0
    pad = tube(arc[s] - nn[s] * .0062, oval(1, 1, 16, 2.8), nn[s], scale=np.c_[wide[s] * .92, .0095 * np.maximum(1 - (np.abs(w[s]) / 1.02) ** 6, .15)], name="pad", **soft)
    yoke = []
    for sg in (-1, 1):
        q = smooth_curve([V3(.1055, 1.617, .028), V3(.1100, 1.607, .028 + sg * .018), V3(.1120, 1.590, .030 + sg * .038), e + V3(.0145, .000, sg * .0408)], 20)
        yoke.append(tube(q, oval(.0040, .0062, 10, 3), V3(1, 0, 0), name="yoke", **met))
        yoke.append(lathe([(0, -.002), (.0042, -.002), (.0046, .0004), (.0040, .0018), (0, .0022)], 18, name="pivot", **met).moved(np.stack([UP, V3(1, 0, 0), np.cross(UP, V3(1, 0, 0))], 1), e + V3(.0168, 0, sg * .0408)))
    for q in side + yoke:
        out += [q, mirror(q)]
    out += [bandp, pad]
    if mic:
        b = e + V3(.0190, -.020, .024)
        q = smooth_curve([b, b + V3(.001, -.012, .024), V3(.0905, 1.5270, .098), V3(.0700, 1.5190, .1350), V3(.0480, 1.5235, .1570)], 40)
        out.append(tube(q, oval(.0040, .0040, 10), UP, name="boom", **hard))
        out.append(ball(q[-1] + V3(-.004, 0, .003), .0075, 22, 14, name="foam", squash=(1.25, .92, .92), fabric="foam" if False else "neoprene", color="#141516", area=1))
        out.append(lathe([(0, -.004), (.0075, -.004), (.0082, -.002), (.0082, .003), (.0070, .0048), (0, .0052)], 24, name="pivot", **hard).moved(np.stack([UP, V3(1, 0, 0), np.cross(UP, V3(1, 0, 0))], 1), b))

    def paint(cv):
        cv.H += .0003 * np.sin(np.arctan2(cv.col(0), cv.col(2)) * 42) * cv.at("cushion") * (cv.noise(40, 2, 3) > -.1)
        m = cv.at("cushion")
        cv.crease(m * .7, np.arctan2(cv.col(0), cv.col(2)) * .036, cv.col(1), .0004, 200, 4, .10)
        m = cv.at("cup")
        r = np.hypot(cv.col(0) / .86, cv.col(2) / 1.06)
        cv.groove(r - .0352, m & (cv.col(1) > .012), .0004, .0005, .4)
        cv.H += .0002 * cv.noise(900, 1, 2) * cv.at("cup", "band")
        cv.stitch(np.abs(cv.P[..., 2] - .028) - .0098, cv.at("pad") & (cv.P[..., 1] > 1.66), "#5a5c60", .0030, .0012, .0006, .0003)

    return out, paint


thing("headset_gaming", "Gaming headset with microphone", tags="gamer pilot office modern", hair="", **(HD | {"gap": .0005, "push": False, "see_through": True}))(headset)
thing("headphones", "Headphones", tags="music modern casual", args=dict(mic=False, color="#d9d5cc", accent="#b58a52"), **(HD | {"gap": .0005, "push": False, "see_through": True}))(headset)


# ---------------------------------------------------------------- crowns

def crown(kind="gold"):
    n = 240
    a, B = head_band(1.668, 1.652, .0055, n=n)
    c = B.mean(0)
    d = geom.normalize((B - c) * [1, 0, 1])
    g = dict(fabric="polished_gold", color="#d9b45c", area=1) if kind == "gold" else dict(fabric="silver", color="#dfe2e6", area=1)
    out = []
    if kind == "gold":
        t = np.abs(((a / (2 * np.pi) * 8 + .5) % 1) - .5) * 2  # 0 at a tall point, 1 between two of them
        h = .024 + .038 * np.maximum(1 - t / .62, 0) ** 1.35 + .012 * np.exp(-((t - 1) / .16) ** 2)
        v = np.linspace(0, 1, 16)
        P = B[:, None] + UP * (h[:, None] * v)[..., None] + d[:, None] * (.0085 * (h[:, None] * v / .062) ** 1.6 + .0002)[..., None]
        ex = np.stack(np.broadcast_arrays(a[:, None], h[:, None] * v), -1)
        p = grid(np.concatenate([P, ex], -1), loop=True, name="ring", **g).outward(c)
        out += list(shell(p, .0019, 2))
        for y, r in ((0, .0038), (.0205, .0028)):
            C = B + UP * y + d * (.0004 + .0085 * (y / .062) ** 1.6)
            out.append(tube(C, oval(r, r, 10), UP, closed=True, name="wire", **g))
        for j in range(8):
            i = int(round(j / 8 * n)) % n
            tip = P[i, -1]
            out.append(ball(tip + UP * .0032 + d[i] * .0002, .0044, 18, 11, name="ball", **g))
            k = (i + n // 16) % n
            out.append(ball(P[k, -1] + UP * .0016, .0027, 14, 9, name="ball", **g))
            for q, col, r in ((i, ("#9c1426", "#1b4f9c")[j % 2], .0052), (k, "#f1ece2", .0032)):
                o = B[q] + UP * .0102 + d[q] * .0024
                if r > .004:
                    out.append(gem(o + d[q] * .0008, r, d[q], 10, .7, name="stone", color=col, area=2, stretch=1.25))
                    out.append(tube((np.c_[oval(r * 2.05, r * 2.5, 22), np.zeros(22)]) @ basis(d[q]).T + o, oval(.0014, .0018, 7), d[q], closed=True, name="setting", **g))
                else:
                    out.append(ball(o, r, 16, 10, name="pearl", fabric="pearl", color=col, area=3))
        capB = B - d * .0030 + UP * .006
        puff = loft(capB, [(1, 0), (1.02, .014), (.96, .030), (.72, .0405), (.40, .0440), (0, .0440)], 22, tilt=.6)
        fold = 1 + .035 * np.cos(a * 16)[:, None] * np.sin(np.linspace(0, np.pi, 22))[None]
        puff = c + (puff - c) * np.stack([fold, 1 + 0 * fold, fold], -1)
        out.append(disc(puff, [(0, 9, "strip"), (9, 21, "flat")], name="velvet", fabric="velvet", color="#5e1022", area=3))
    else:
        q = np.linspace(-1.75, 1.75, 121)
        at = lambda A: np.stack([np.interp(q % (2 * np.pi), np.r_[a, 2 * np.pi], np.r_[A[:, j], A[0, j]]) for j in range(3)], 1)
        C, D = at(B + UP * .004), geom.normalize(at(d))
        out.append(tube(C, oval(1, 1, 10), UP, scale=np.interp(np.abs(q), [0, 1.2, 1.75], [.0032, .0026, .0016]), name="wire", **g))
        u = np.linspace(-1, 1, 9)
        for j in range(8):
            A0, A1 = u[j] * 1.02, u[j + 1] * 1.02
            mid = (A0 + A1) / 2
            H = .030 * (1 - (abs(mid) / 1.12) ** 1.6) + .006
            f = lambda x: np.array([np.interp(x, q, C[:, i]) for i in range(3)])
            fd = lambda x: np.array([np.interp(x, q, D[:, i]) for i in range(3)])
            top = f(mid) + UP * H - fd(mid) * .002
            out.append(tube(smooth_curve([f(A0), f(A0 * .82 + A1 * .18) + UP * H * .62, top, f(A1 * .82 + A0 * .18) + UP * H * .62, f(A1)], 26), oval(.0016, .0016, 8), fd(mid), name="wire", **g))
            z = geom.normalize(fd(mid) + UP * .15)
            out.append(gem(top + UP * .0035 + z * .0008, .0036, z, 10, .7, name="stone", color="#f3f8fb", area=2, stretch=1.35))
            out.append(gem(f(mid) + UP * H * .46 + z * .001, .0026, z, 10, .7, name="stone", color="#f3f8fb", area=2))
            out.append(tube(np.array([f(mid) + UP * .001, f(mid) + UP * (H - .002)]), oval(.0011, .0011, 7), fd(mid), name="wire", **g))
        for x in np.linspace(-1.25, 1.25, 31):
            z = fd(x)
            out.append(gem(f(x) + z * .0022, .0017, z, 8, .7, name="stone", color="#f3f8fb", area=2, keep=2))

    def paint(cv):
        m = cv.at("ring")
        if m.any():
            an, y = cv.col(0), cv.col(1)
            t = np.abs(((an / (2 * np.pi) * 8 + .5) % 1) - .5) * 2
            cv.H += .0007 * np.exp(-((y - .034) / .010) ** 2) * np.cos(t * 9) * m * (t < .45)
            cv.groove(y - .0170, m, .0004, .0004, .35)
            cv.H += .0004 * (np.sin(an * 120) > 0) * m * (np.abs(y - .0030) < .0012)
        old_metal(cv, cv.at("ring", "wire", "ball", "setting"), .22, 6)
        cv.worn(cv.at("velvet"), .10, 40)

    return out, paint


thing("crown_gold", "Golden crown with stones", tags="king queen royal medieval fantasy", hair="", **(HD | {"gap": .002, "see_through": True}))(crown)
thing("tiara", "Tiara", tags="princess wedding royal evening", args=dict(kind="tiara"), **(HD | {"gap": .002, "see_through": True, "push": False}))(crown)


# ---------------------------------------------------------------- ties

def tie(color="#1f2f55"):
    S = solid("bust")
    k = dict(fabric="satin", color=color, area=1)
    P, N = taut(solid("neck"), (0, 1.4585, .000), (0, 1, .47), .020, .004, 120, 5, blur=3)
    out = [band(P, N, .0022, True, name="loop", **k)]
    top = P[0].mean(0)
    n = 70
    ys = np.linspace(top[1] - .012, 1.030, n)
    s = np.linspace(0, 1, n)
    T = solid("torso")
    C = np.stack([0 * ys, ys, np.maximum(T.hit(np.stack([0 * ys, ys, 0 * ys], 1), FRONT, .3, .004)[:, 2], np.interp(ys, [1.38, 1.405], [0, top[2]]))], 1)
    from scipy.ndimage import gaussian_filter1d, maximum_filter1d

    C[:, 2] = gaussian_filter1d(maximum_filter1d(C[:, 2], 9), 5)
    for nm, wd, back, end in (("under", np.interp(s, [0, .5, .86, 1], [.022, .042, .050, .050]), 0.0, .90), ("blade", np.interp(s, [0, .10, .55, .93, 1], [.026, .034, .066, .084, .084]), .0032, 1.0)):
        q = s <= end
        u = np.linspace(-1, 1, 13)
        W = wd[q][:, None] / 2 * u[None]
        L = np.stack([W, np.repeat(C[q][:, 1:2], 13, 1), np.repeat(C[q][:, 2:3], 13, 1) + back + .0016 * (1 - u[None] ** 2)], -1)
        tipd = .040 if nm == "blade" else .025
        e = ease(s[q], end - .16, end)[:, None]
        L[..., 1] += tipd * (np.abs(u)[None] ** 1.05) * np.maximum(e, 0) * 1.0
        dimple = np.exp(-((s[q] - .055) / .05) ** 2)[:, None] * np.exp(-(u[None] / .30) ** 2) * (.0045 if nm == "blade" else 0)
        L[..., 2] -= dimple
        out.append(band(L, np.broadcast_to(FRONT, L.shape), .0020, name=nm, **k))
    # the knot: a four-sided cone around the blade
    rows = []
    c0 = V3(0, top[1] + .004, top[2] + .0045)
    for t in np.linspace(0, 1, 13):
        w, h = np.interp(t, [0, .15, 1], [.037, .039, .023]), np.interp(t, [0, .3, 1], [.016, .019, .013])
        o = oval(w, h, 28, 3.0)
        lean = t * .030
        rows.append(np.stack([o[:, 0] + .0022 * (t - .5), np.full(28, c0[1] - lean) - .0030 * np.abs(o[:, 0]) / .018 * (1 - t), c0[2] + .0030 * np.sin(np.pi * t) + o[:, 1] - .001 * t], 1))
    K = np.stack(rows, 1)
    kn = grid(K, loop=True, name="knot", **k)
    out += [join([kn.outward(), cap(K[:, 0], 3, .002, UP, name="knot", **k), cap(K[:, -1], 3, .0, -UP, name="knot", **k)], "knot")]

    def paint(cv):
        m = cv.at("blade", "under")
        x, y = cv.P[..., 0], cv.P[..., 1]
        f = np.sin((x + y) * 2 * np.pi / .034)
        w = ease(f, .72, .80) * cv.at("blade", "under", "loop") + ease(np.sin((x * 1.1 - y * .55) * 2 * np.pi / .030), .72, .80) * cv.at("knot")
        cv.C += (np.array([.70, .72, .78]) - cv.C) * (.75 * np.clip(w, 0, 1) * cv.mask)[..., None]
        cv.area = np.where((w > .5) & cv.mask, 2, cv.area).astype(np.uint8)
        cv.H += .0006 * cv.noise(np.array([60, 12, 30]), 3, 4) * cv.mask

    return out, paint


NW = dict(slot="neckwear", moves="cloth", gap=.002, thickness=.002)
thing("tie_silk", "Striped silk tie", tags="business formal office", **NW)(tie)


def bow(color="#16171b"):
    k = dict(fabric="satin", color=color, area=1)
    P, N = taut(solid("neck"), (0, 1.4600, .000), (0, 1, .45), .018, .004, 120, 5, blur=3)
    c = P[0].mean(0) + V3(0, -.002, .0065)
    out = [band(P, N, .0020, True, name="loop", **k)]
    for back, sc, dy in ((-.0036, 1.0, -.0015), (.0012, .94, .0010)):
        for side in (1, -1):
            u = np.linspace(0, 1, 26)
            v = np.linspace(-1, 1, 17)
            half = np.interp(u, [0, .12, .75, 1], [.0060, .0075, .0205, .0195])
            U, V = np.meshgrid(u, v, indexing="ij")
            puff = .0042 * np.sin(np.pi * np.clip(U, 0, 1)) ** .8 * (1 - V ** 2)
            pl = .0016 * np.cos(V * 9) * np.exp(-U * 3.2)
            X = np.stack([side * (.004 + U * .056 * sc - .003 * np.abs(V) * U), c[1] + dy + V * half[:, None] * sc, c[2] + back + puff + pl - .010 * U ** 2], -1)
            q = grid(X, name="wing", **k)
            q = q if geom.vertex_normals(q.V, q.F)[:, 2].mean() > 0 else q.flipped()
            out += list(shell(q, .0022, 2))
    kn = box(.0150, .0185, .0100, .0050, 32, 5, .0010, name="knot", **k)
    out.append(kn.moved(np.eye(3), c + V3(0, 0, .0030)))
    return out, lambda cv: cv.crease(cv.at("knot") * .8, cv.P[..., 1], cv.P[..., 0], .0005, 300, 2, .12)


thing("bow_tie_silk", "Black silk bow tie", tags="formal evening tuxedo wedding", **NW)(bow)
