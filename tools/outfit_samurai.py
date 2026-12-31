"""Armour of old Japan: rows of lacquered plates that are tied together with coloured cords, and the helmet with neck guard and crest. Build it with outfit_things.py."""
from outfit_armour import AR, AX, BIG, JJ, _shoulder, limb, piece, stiff, trunk
from outfit_model import band, lathe, shell
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, UP, geom, grid, mirror, np, old_metal, oval, smooth_curve, solid, studs, taut, thing, tube, wrap  # noqa: E402

V3 = lambda *a: np.array(a, float)
deg = np.radians
LACQUER = dict(fabric="vinyl", color="#1d1517", area=1)
CORD = dict(fabric="twill", color="#8e1f22", area=2)
GOLD = dict(fabric="brass", color="#c49a45", area=3)


def row(net, name, cord=(.20, .985), t=.0022, up=.0026, loop=False, mid=None, lac=LACQUER, tie=CORD, edge=.0030):
    """One row of plates: net (n along, m from the lower to the upper edge, 5). Its cords cover it from share cord[0] to cord[1] of its height."""
    out = piece(net, t, edge, name, loop=loop, mid=mid, **lac)
    m = net.shape[1]
    v = np.linspace(0, 1, m)
    q = np.linspace(cord[0], cord[1], max(4, m - 1))
    P = np.stack([np.stack([np.interp(q, v, net[i, :, k]) for k in range(net.shape[2])], -1) for i in range(net.shape[0])])
    X = P[..., :3]
    c = X.reshape(-1, 3).mean(0) if mid is None else np.asarray(mid, float)
    du = np.roll(X, -1, 0) - np.roll(X, 1, 0) if loop else np.gradient(X, axis=0)
    N = geom.normalize(np.cross(du, np.gradient(X, axis=1)))
    N = N * np.sign((N * (X - c)).sum(-1, keepdims=True).mean())
    puff = up * np.clip(np.minimum((q - cord[0]) / .10, (cord[1] - q) / .10), .25, 1) ** .5
    X = X + N * (t * .5 + puff)[None, :, None]
    if loop:
        X = np.concatenate([X, X[:1]])
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(X.mean(1), axis=0), axis=1))]
    h = np.linalg.norm(np.diff(X.mean(0), axis=0), axis=1)
    h = np.r_[0, np.cumsum(h)]
    U, W = np.meshgrid(l, h, indexing="ij")
    g = grid(np.concatenate([X, np.stack([U, W], -1)], -1), U, W, loop=loop, name="cord", **tie)
    n = geom.vertex_normals(g.V, g.F)
    out.append(g if (n * (g.V - c)).sum() > 0 else g.flipped())
    return out


def _sode(k, count=5):
    """The broad guard that hangs beside the upper arm: nearly flat rows, wider than the arm."""
    c, T, u, s, a, t, R = _shoulder()
    mid = np.abs(a) < .35
    r0 = lambda x: np.interp(x, t, R[mid].max(0))
    out, y = [], np.linspace(-1, 1, 34)
    for i in range(count):
        x0, h = -.030 + .046 * i, .055
        v = np.linspace(1, 0, 9)  # lower edge first
        X = x0 + h * v
        half = .108 + .004 * i
        d = np.maximum(r0(np.clip(X, -.02, .17)), r0(.03) * .96) + .016 + .0045 * v + .0008 * (count - i)
        P = c + T * X[None, :, None] + u * (d[None] - .050 * np.abs(y[:, None]) ** 2.2)[..., None] + s * (y[:, None] * half)[..., None]
        net = np.concatenate([P, np.stack(np.broadcast_arrays(y[:, None], 1 - v[None]), -1)], -1)
        out += row(net, "sode%d" % i, mid=c + T * X.mean() - u * .05, **k)
    return stiff(out, "sode", {"left_shoulder": .35, "left_arm": .65})


def samurai(lacquer="#1d1517", cords="#8e1f22"):
    k = dict(lac=LACQUER | dict(color=lacquer), tie=CORD | dict(color=cords))
    out, mid = [], V3(0, 1.2, .01)
    chest = {"spine_3": .8, "spine_2": .2}
    body = lambda a, y: .0120 + .010 * np.exp(-((y - 1.17) / .10) ** 2) * np.clip(np.cos(a), 0, 1)
    do = []
    for i in range(4):  # rows that go all the way round
        y0 = 1.018 + .0540 * i
        v = lambda y: np.clip((y - y0) / .062, 0, 1)
        do += row(trunk(0, 360, y0, y0 + .062, lambda a, y: body(a, y) + .0062 * (1 - v(y)) + .0012 * (3 - i), 120, 10, loop=True), "do%d" % i, loop=True, mid=mid, **k)
    for i, (a0, a1, y0, y1) in enumerate(((-60, 60, 1.234, 1.296), (-50, 50, 1.288, 1.350), (116, 244, 1.234, 1.296), (124, 236, 1.288, 1.350))):  # breast and back above the armpits
        v = lambda y: np.clip((y - y0) / (y1 - y0), 0, 1)
        do += row(trunk(a0, a1, y0, y1, lambda a, y: body(a, y) + .0050 * (1 - v(y)), 56, 10), "top%d" % i, mid=mid, **k)
    lac = k["lac"]
    do += piece(trunk(-44, 44, lambda a: 1.342 + 0 * a, lambda a: 1.398 - .030 * np.cos(a * 1.9) ** 2 * (np.abs(a) < .8), lambda a, y: body(a, y) + .0022, 50, 10), .0030, .0052, "board", mid=mid, trim=GOLD, **lac)
    do += piece(trunk(132, 228, 1.342, lambda a: 1.408 - .012 * np.cos((a - np.pi) * 1.9) ** 2, lambda a, y: .0135, 50, 10), .0030, .0052, "board", mid=mid, trim=GOLD, **lac)
    out += stiff(do, "do", chest)
    from outfit_armour import shoulder_straps

    st = shoulder_straps(dict(lac), .046, .100, .0052, metal=GOLD, off=.0125)
    out += st + [mirror(q) for q in st]
    # sash
    P, N = taut(solid("torso"), (0, 1.030, .010), UP, .034, .0225, 200, 5, blur=4, tight=.92)
    out.append(band(P, N, .0050, True, name="sash", fabric="linen", color="#d9cfb8", area=0))
    f, n = P[0, 2] + N[0, 2] * .0080, N[0, 2]
    for s, w in ((1, .034), (-1, .030)):  # a flat bow in front
        a = np.linspace(0, 2 * np.pi, 30)
        out.append(tube(np.stack([f[0] + s * (.004 + w * (1 - np.cos(a)) / 2), f[1] + .011 * np.sin(a) - .006 * (1 - np.cos(a)) / 2, f[2] + .004 + .003 * np.sin(2 * a)], 1), oval(.0100, .0046, 9), UP, name="sash", fabric="linen", color="#d9cfb8", area=0))
        b = np.linspace(0, 1, 12)
        out.append(tube(np.stack([f[0] + s * (.006 + .030 * b ** .8), f[1] - .004 - .115 * b, f[2] + .006 + .020 * np.sin(np.pi * b * .5)], 1), oval(.0150, .0030, 9), n, name="sash", fabric="linen", color="#d9cfb8", area=0))
    # skirt: seven leaves of four rows
    H = solid("hips")
    for j in range(7):
        a = np.linspace(-1, 1, 22) * deg(23.6) + 2 * np.pi * j / 7
        for i in range(4):
            y1 = 1.000 - .054 * i
            ys = np.linspace(y1 - .062, y1, 9)
            A, Y = np.meshgrid(a, ys, indexing="ij")
            low = np.clip((.955 - Y) / .20, 0, 1)
            X = H.around(AX, np.maximum(Y, .872), A, .0150 + .0062 * (y1 - Y) / .062)
            X = X + np.stack([np.sin(A), 0 * A, np.cos(A)], -1) * (.058 * low ** 1.1 + .004)[..., None]
            X[..., 1] = Y
            net = np.concatenate([X, np.stack([A, (Y - ys[0]) / .062], -1)], -1)
            out += row(net, "skirt%d" % i, mid=V3(0, float(ys.mean()), .01), **k)
        for s in (-.62, 0, .62):  # cords on which the leaf hangs from the cuirass
            q = 2 * np.pi * j / 7 + s * deg(23.6)
            ys = np.array([1.036, 1.016, .996])
            X = H.around(AX, np.maximum(ys, .99), np.full(3, q), np.array([.0205, .0165, .0190]))
            X[:, 1] = ys
            out.append(tube(smooth_curve(X, 8), oval(.0065, .0032, 7), geom.normalize(V3(np.sin(q), 0, np.cos(q))), name="cordlet", **k["tie"]))
    # shoulder guards, plates on the lower arm and the shin
    left = _sode(k)
    A1, A2, L1, L2 = JJ["left_elbow"], JJ["left_hand"], JJ["left_knee"], JJ["left_foot"]
    left += stiff(piece(limb("arm", A1, A2, .150, .885, lambda t, a: .0085 + .004 * (1 - t) ** 4 + .0012 * np.abs(np.cos(a * 4.5)) ** 6, -84, 84, UP, 64, 36), .0024, .0040, "kote", mid=(A1 + A2) / 2, trim=GOLD, **lac), "kote", {"left_elbow*": 1})
    left += stiff(piece(limb("leg", L1, L2, .120, .820, lambda t, a: .0100 + .006 * (1 - t) ** 5 + .0014 * np.abs(np.cos(a * 4)) ** 6, -96, 96, FRONT, 64, 40), .0024, .0042, "suneate", mid=(L1 + L2) / 2, trim=GOLD, **lac), "suneate", {"left_knee*": 1})
    for S, c0, c1, up, ts in (("arm", A1, A2, UP, (.30, .70)), ("leg", L1, L2, FRONT, (.26, .68))):  # cords that tie them
        for t in ts:
            a = np.linspace(0, 2 * np.pi, 61)[:-1]
            q = np.stack([wrap(solid(S), c0, c1, t + (v - .5) * .040, a, .0050, up) for v in np.linspace(0, 1, 5)], 1)
            left.append(band(q, geom.normalize(q - (c0 + (c1 - c0) * t)), .0030, True, name="strap", **k["tie"]))
    out += left + [mirror(p) for p in left]
    return out, _paint


def _paint(cv):
    c = cv.at("cord")
    u, v = cv.col(0), cv.col(1)
    p = u / .0066  # upright cords, side by side, each of them braided
    x = p - np.floor(p) - .5
    cv.H += .0010 * c * np.sqrt(np.clip(1 - (2 * x) ** 2, 0, 1))
    cv.shade(1 - .58 * c * np.exp(-((np.abs(x) - .5) / .085) ** 2))
    braid = np.sin(2 * np.pi * (v / .0052 + np.abs(x) * 1.6))
    cv.H += .00022 * c * braid
    cv.shade(1 + .13 * c * braid + .07 * c * cv.noise(16, 3, 5))
    g = cv.mask & ~c & ~cv.at("strap", "sash", "cordlet")
    cv.shade(1 + .06 * g * cv.noise(22, 3, 2))
    cv.worn(cv.at("strap", "sash"), .12, 30)
    old_metal(cv, cv.at("roll", "rivet", "crest", "stud"), .30, 4)


SAM = dict(lod={2: 28000, 3: 8000, 4: 4200}, texel=.0005, nets=True)
thing("armour_samurai", "Samurai armour", tags="samurai japanese japan armor armour lamellar yoroi warrior ronin shogun feudal bushi history fantasy", opt=SAM, **AR)(samurai)


# ---------------------------------------------------------------- helmet
def kabuto(lacquer="#1d1517", cords="#8e1f22", crest="horns"):
    lac, tie = LACQUER | dict(color=lacquer), CORD | dict(color=cords)
    from scipy.ndimage import gaussian_filter

    S, out = solid("head"), []
    c0 = V3(0, 1.640, .020)
    n, m = 192, 26
    a, e = np.arange(n) / n * 2 * np.pi, np.linspace(0, 1, m) * deg(89)
    A, E = np.meshgrid(a, e, indexing="ij")
    D = np.stack([np.cos(E) * np.sin(A), np.sin(E), np.cos(E) * np.cos(A)], -1)
    r = np.linalg.norm(S.hit(c0, D, .25, .017) - c0, axis=-1)
    r = gaussian_filter(np.maximum(gaussian_filter(r, (12, 4), mode=("wrap", "nearest")), r), (6, 3), mode=("wrap", "nearest"))
    rib = np.abs(np.cos(16 * A)) ** 14 * np.sin(np.pi * np.clip(E / deg(89) * .93 + .05, 0, 1)) ** .5
    base = lambda dy=0.0: None
    lift = .012 * np.clip(np.cos(A), 0, 1) * np.cos(E) ** 2  # the rim is higher over the brow
    P = c0 + D * (r + .0021 * rib)[..., None] + V3(0, 1, 0) * lift[..., None]
    bowl = grid(np.concatenate([P, np.stack([A, E], -1)], -1), loop=True, name="bowl", **lac)
    N = geom.vertex_normals(bowl.V, bowl.F)
    bowl = bowl if (N * (bowl.V - c0)).sum() > 0 else bowl.flipped()
    out += shell(bowl, .0022, 3, inner="in")
    rim = P[:, 0]
    out.append(tube(rim, oval(.0062, .0050, 9), geom.normalize(rim - rim.mean(0)), closed=True, name="roll", **GOLD))
    top = P[:, -1].mean(0)
    out.append(lathe([(.0175, -.0010), (.0175, .0014), (.0120, .0032), (.0110, .0060), (.0070, .0072), (.0055, .0050), (0, .0046)], 28, axis=1, name="crest", **GOLD).moved(shift=top))
    q = np.arange(6, n, 12)  # rivets above the rim
    out.append(studs(P[q, 2], geom.normalize(P[q, 2] - c0), .0030, .0022, 10, "dome", name="rivet", **GOLD))
    ring = lambda ang, col=1: np.stack([np.interp(ang, a, P[:, col, k], period=2 * np.pi) for k in range(3)], -1)
    # the peak
    x = np.linspace(-66, 66, 48)
    w = np.cos(deg(x) * 90 / 66 * .97) ** .55
    b = ring(deg(x), 0)
    out_ = geom.normalize((b - c0) * [1, 0, 1])
    s = np.linspace(0, 1, 9)
    net = b[:, None] + (out_[:, None] * s[None, :, None] - UP * (.36 * s[None, :, None] + .10 * s[None, :, None] ** 2)) * (.047 * w)[:, None, None] + UP * .0010
    net = np.concatenate([net, np.stack(np.broadcast_arrays(deg(x)[:, None], s[None]), -1)], -1)
    peak = piece(net, .0026, .0040, "peak", mid=c0 + V3(0, -.10, -.05), trim=GOLD, **lac)
    out += peak
    # the neck guard: rows that open like a bell
    for i in range(4):
        half = 122 - 3 * i
        ang = np.linspace(180 - half, 180 + half, 84)
        b = ring(deg(ang), 0)
        o = geom.normalize((b - c0) * [1, 0, 1])
        f = np.clip((half - np.abs(ang - 180)) / 26, 0, 1) ** .6
        v = np.linspace(0, 1, 9)[None]
        down = (.0315 * i + .040 * (1 - v)) * (.86 + .14 * f[:, None])
        go = (.0050 + .0165 * i ** 1.06 + .0215 * (1 - v)) * (.80 + .20 * f[:, None]) - .0030 * v
        X = b[:, None] + o[:, None] * go[..., None] - UP * down[..., None] + UP * .006
        net_ = np.concatenate([X, np.stack(np.broadcast_arrays(deg(ang)[:, None], v), -1)], -1)
        out += row(net_, "guard%d" % i, mid=V3(0, 1.62, .02), lac=lac, tie=tie)
        if i == 0:  # its front ends are turned outwards
            for z in (0, -1):
                p0, p1 = X[z, 0], X[z, -1]
                d = geom.normalize(o[z] * .92 + V3(0, 0, -.45))
                t_ = np.linspace(0, 1, 12)[:, None, None]
                h = np.linspace(0, 1, 9)[None, :, None]
                Y = p0 * (1 - h) + p1 * h + V3(0, 0, .010) * np.sin(np.pi * t_) + d * (.044 * t_) * (.80 + .20 * h) + UP * (.004 * t_)
                g = np.concatenate([Y, np.stack(np.broadcast_arrays(t_[..., 0], h[..., 0]), -1)], -1)
                out += piece(g, .0024, .0036, "wing", mid=V3(0, 1.62, -.06), trim=GOLD, **lac)
                mid = Y[7, 5]
                nn = geom.normalize(np.cross(Y[8, 5] - Y[6, 5], Y[7, 6] - Y[7, 4]))
                nn = nn * np.sign(nn[2] + 1e-9)
                out.append(studs((mid + nn * .0014)[None], nn[None], .0100, .0026, 20, "flat", name="crest", **GOLD))
    # crest: a shield with two horns
    f0 = ring(np.array([0.0]), 2)[0]
    fn = geom.normalize(V3(0, .42, 1))
    out.append(lathe([(.0150, 0), (.0150, .0024), (.0118, .0040), (.0070, .0044), (.0055, .0066), (0, .0072)], 28, axis=2, name="crest", **GOLD).moved(shift=f0 + V3(0, .004, .0030)))
    if crest == "horns":
        for s in (1, -1):
            t = np.linspace(0, 1, 30)
            C = f0 + np.stack([s * (.006 + .078 * np.sin(t * 1.75) ** 1.15 + .010 * t ** 3), .004 + .010 * t + .128 * t ** 1.45, .010 + .016 * np.sin(np.pi * t * .8) - .008 * t], 1)
            w = .0205 * (np.interp(t, [0, .25, .70, .93, 1], [.55, .80, 1.0, .62, .04]))
            T = geom.normalize(np.gradient(C, axis=0))
            side = geom.normalize(np.cross(T, V3(0, 0, 1.0)))
            u = np.linspace(-.5, .5, 5)
            G = C[:, None] + side[:, None] * (u[None] * w[:, None])[..., None]
            g = grid(np.concatenate([G, np.stack(np.broadcast_arrays(t[:, None], u[None]), -1)], -1), name="crest", **GOLD)
            g = g if geom.vertex_normals(g.V, g.F)[:, 2].mean() > 0 else g.flipped()
            out += shell(g, .0018, 2, inner="crest")
    # cord under the chin
    th = np.linspace(-1, 1, 60) * deg(104)
    D = np.stack([np.sin(th), -np.cos(th), .10 + .22 * np.cos(th)], 1)
    X = S.hit(V3(0, 1.605, .036), geom.normalize(D), .25, .0050)
    X = gaussian_filter(X, (2.5, 0), mode="nearest")
    out.append(tube(X, oval(.0070, .0050, 8), geom.normalize(X - V3(0, 1.605, .036)), name="chin", **tie))
    return out, _paint


thing("kabuto", "Samurai helmet (kabuto)", "head", tags="samurai kabuto helmet japanese japan warrior shogun ronin feudal horns crest history fantasy", moves="rigid", bone="head", gap=.0015, hair="hide", opt=dict(lod={2: 14000, 3: 3400, 4: 1200}))(kabuto)


# ---------------------------------------------------------------- the sword in the sash
def katana(lacquer="#17120f", wrap_="#1f2a44", sash="#2b2a33"):
    from outfit_gear import row as at_row, spot, stiffen, waist

    P, N = waist(.056, .962, .0040, .12)
    k = dict(fabric="linen", color=sash, area=1)
    lac, silk, brass = dict(fabric="vinyl", color=lacquer, area=3), dict(fabric="twill", color=wrap_, area=2), dict(fabric="brass", color="#a5833f", area=0)
    out = [band(P + N * (.0016 * np.sin(np.linspace(-.5, .5, P.shape[1]) * 2 * np.pi * 2.5))[None, :, None], N, .0042, True, name="sash", **k)]
    i = at_row(P, .185)
    q0, M = spot(P, N, i, .021)
    d = geom.normalize(V3(.16, -.50, -.85))  # from the mouth of the scabbard backwards and down
    z = geom.normalize(M[:, 2] - (M[:, 2] @ d) * d)
    x = np.cross(d, z)
    x = x * np.sign(x[1])  # the edge looks up
    c = q0 - d * .075 + UP * .012
    s, L = np.linspace(0, 1, 46), .715
    bend = lambda t: x[None] * (.020 * (1 - (2 * np.asarray(t, float) - 1) ** 2))[:, None]
    path = lambda t: c + d * (np.asarray(t, float) * L)[:, None] + bend((np.asarray(t, float) * L + .26) / (L + .26)) - bend(np.array([.26 / (L + .26)]))
    size = lambda t: np.c_[np.interp(t, [0, .5, 1], [.0385, .0365, .0310]), np.interp(t, [0, .5, 1], [.0245, .0235, .0200])]
    prof = oval(1, 1, 24, 2.3)
    T = [tube(path(s), prof, z, scale=size(s), name="scabbard", **lac)]
    for a, b, g in ((-.003, .018, .0030), (.972, 1.004, .0026)):
        t = np.linspace(a, b, 8)
        T.append(tube(path(t), prof, z, scale=size(t) + g, name="fitting", **brass))
    for j in range(4):  # the cord round the scabbard
        t = np.full(20, .150 + .0085 * j)
        q = np.linspace(0, 2 * np.pi, 21)[:-1]
        w = size(t[:1])[0] / 2 + .0016
        T.append(tube(path(t[:1]) + np.outer(np.cos(q) * w[0], x) + np.outer(np.sin(q) * w[1], z), oval(.0050, .0044, 7), d, closed=True, name="cordlet", **silk))
    g0 = path(np.array([-.008]))[0]
    T.append(lathe([(.0, -.0026), (.0330, -.0026), (.0375, -.0032), (.0390, 0), (.0375, .0032), (.0330, .0026), (0, .0026)], 40, axis=2, name="guard", fabric="black_metal", color="#2a2724", area=0).moved(np.stack([x, np.cross(d, x), d], 1), g0))
    t = np.linspace(-.014, -.014 - .245 / L, 40)
    h = path(t)
    T.append(tube(h, oval(1, 1, 24, 2.5), z, scale=np.c_[np.interp(s[:40], [0, .5, 1], [.0355, .0315, .0345]), np.full(40, .0255)], name="grip", **silk))
    for a, b in ((-.012, -.034), (-.014 - .232 / L, -.018 - .250 / L)):
        q = np.linspace(a, b, 7)
        T.append(tube(path(q), oval(1, 1, 24, 2.5), z, scale=np.tile([[.0375, .0275]], (7, 1)), name="fitting", **brass))
    out += stiffen("sword", T)

    def paint(cv):
        cv.worn(cv.at("sash"), .10, 30)
        cv.crease(cv.at("sash") * .6, cv.P[..., 1], cv.P[..., 0] + cv.P[..., 2], .0006, 90, 4, .10)
        m = cv.at("grip")
        al, ang = (cv.P - g0) @ d, np.arctan2((cv.P - g0) @ x, (cv.P - g0) @ z) / (2 * np.pi)
        a, b = (al / .030 + ang) % 1 - .5, (al / .030 - ang) % 1 - .5
        gap = np.clip((np.abs(a) - .30) / .05, 0, 1) * np.clip((np.abs(b) - .30) / .05, 0, 1)  # diamonds between the crossed bands: pale ray skin
        cv.shade(1 + m * gap * 2.6)
        cv.H += .0010 * m * (1 - gap)
        cv.shade(1 - .35 * m * np.exp(-((np.minimum(np.abs(np.abs(a) - .30), np.abs(np.abs(b) - .30))) / .035) ** 2))
        old_metal(cv, cv.at("fitting", "guard"), .30, 5)

    return out, paint


from outfit_gear import SWORD, _stiff  # noqa: E402

thing("belt_katana", "Katana in a sash", tags="katana samurai sword japanese japan ronin swordsman ninja warrior sash obi history", stiff=_stiff(["sword"], ("vinyl", "twill", "brass", "black_metal")), **SWORD)(katana)
