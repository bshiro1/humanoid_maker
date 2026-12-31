"""More things on head, neck and chest: fez, ear muffs, head cloth, gas mask, bonnet, football helmet, cravat, ruff, spiked collar, bandolier, waist bag. Build them with outfit_things.py."""
from outfit_gear import BL, CB, buckle, cross_strap, ease, leather_marks, row, spot, stiffen, waist  # noqa: E402
from outfit_hats import from_front
from outfit_model import band, columns, cut, shell
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, LEFT, UP, away, ball, basis, box, cap, dataclasses, disc, frame, geom, grid, head_band, join, lathe, local, loft, loop_over, mirror, np, old_metal, oval, ribbon, smooth_curve, solid, studs, taut, thing, tube  # noqa: E402
from scipy.ndimage import gaussian_filter, gaussian_filter1d

V3 = lambda *a: np.array(a, float)
HD = dict(slot="head", moves="rigid", bone="head", gap=.0015)
out_ = lambda g, c: g if np.einsum("nd,nd->n", geom.vertex_normals(g.V, g.F), g.V - c).mean() > 0 else g.flipped()


def turned(profile, d, at, n=28, name="turned", **k):
    d = geom.normalize(np.asarray(d, float))
    x = geom.normalize(np.cross(d, UP if abs(d[1]) < .9 else FRONT))
    return lathe(np.asarray(profile, float), n, name=name, **k).moved(np.stack([x, d, np.cross(x, d)], 1), at)


# ---------------------------------------------------------------- fez

def fez(color="#8e1a22", tassel="#17161a"):
    a, B = head_band(1.668, 1.640, .0042, n=112)
    k = dict(fabric="felt", color=color, area=1)
    P = loft(B, [(1.0, 0), (.985, .020), (.93, .062), (.885, .096), (.875, .102), (.845, .1045), (.40, .1050), (0, .1052)], 26, lean=.006, tilt=.8, k=1)
    out = list(shell(disc(P, [(0, 18, "strip"), (18, 25, "flat")], name="crown", **k), .0022, 2))
    top = P[:, -1].mean(0)
    s = dict(fabric="satin", color=tassel, area=2)
    out.append(turned([(.0, 0), (.0070, 0), (.0078, .0014), (.0050, .0030), (0, .0034)], UP, top, 20, name="button", **s))
    C = smooth_curve([top + UP * .002, top + V3(.020, .0040, .010), top + V3(.058, .0030, .026), top + V3(.081, -.012, .034), top + V3(.089, -.036, .036)], 40)
    out.append(tube(C, oval(.0036, .0036, 8), FRONT, name="cord", **s))
    e = C[-1]
    out.append(ball(e, .0068, 16, 10, name="knot", squash=(1, 1.1, 1), **s))
    n = 40
    b = np.arange(n) / n * 2 * np.pi
    y = np.linspace(0, 1, 12)
    r = np.interp(y, [0, .10, .22, 1], [.0050, .0072, .0068, .0098])
    X = np.stack([np.stack([np.sin(b) * q * (1 + .10 * np.cos(b * 10) * h), 0 * b - .004 - .076 * h - .003 * np.sin(b * 7) * h ** 3, np.cos(b) * q * (1 + .10 * np.cos(b * 10) * h)], 1) for h, q in zip(y, r)], 1)
    t = grid(X + e, loop=True, name="tassel", **s)
    out.append(t.outward())
    out.append(cap(X[:, -1] + e, 3, 0, (0, -1, 0), name="tassel", **s))
    out.append(turned([(.0062, -.003), (.0078, -.002), (.0078, .002), (.0062, .003)], UP, e - UP * .014, 18, name="wrap", fabric="polished_gold", color="#c9a558", area=3))

    def paint(cv):
        m = cv.at("tassel", "cord", "knot")
        th = np.arctan2(cv.P[..., 0] - e[0], cv.P[..., 2] - e[2])
        s_ = np.sin(th * 44 + 3 * cv.noise(80, 2, 3))
        t_ = cv.at("tassel")
        cv.H += t_ * .0005 * s_
        cv.shade(1 + t_ * .28 * s_)
        cv.H += (m & ~t_) * .0003 * np.sin(cv.P[..., 0] * 2600 + cv.P[..., 1] * 2000)
        c = cv.at("crown")
        cv.shade(1 + c * .07 * cv.noise(40, 4, 6))
        cv.shade(1 - c * .20 * np.exp(-((cv.P[..., 1] - 1.655) / .010) ** 2))

    return out, paint


thing("fez", "Fez with tassel", tags="fez tarboosh ottoman turkish moroccan egyptian shriner circus monkey ringmaster hat felt tassel", hair="tuck", opt=dict(lod={2: 6000, 3: 1500, 4: 420}), **HD)(fez)


# ---------------------------------------------------------------- ear muffs

def earmuffs(color="#e9e2d8", metal="#a9adb2"):
    e, out = V3(.0835, 1.5745, .0290), []
    d = geom.normalize(V3(1, .07, .05))
    fur = dict(fabric="fur_short", color=color, area=1)
    p = turned([(0, -.012), (.030, -.012), (.043, -.006), (.0485, .006), (.0455, .020), (.0335, .031), (.0170, .0365), (0, .0378)], d, e, 48, name="fur", **fur)
    N = geom.vertex_normals(p.V, p.F)
    from hm import noise
    p.X[:, :3] += N * (.0042 * noise.fbm(p.V.astype(np.float64) * 95, 1.0, 3, seed=3))[:, None]
    out += [p, mirror(p)]
    w = np.linspace(-np.pi / 2 * .98, np.pi / 2 * .98, 61)
    arc = np.stack([.1010 * np.sin(w), 1.592 + (1.7290 - 1.592) * np.maximum(np.cos(w), 0) ** .80, np.full(61, .0275)], 1)
    nn = geom.normalize(np.cross(np.gradient(arc, axis=0), FRONT))
    nn = np.where((nn * (arc - V3(0, 1.6, .028))).sum(1)[:, None] < 0, -nn, nn)
    out.append(tube(arc, oval(.0165, .0030, 14, 4), nn, name="band", fabric="steel", color=metal, area=2))
    s = np.abs(w) < .95
    out.append(tube(arc[s] - nn[s] * .0030, oval(.0200, .0060, 14, 3), nn[s], name="cover", **fur))

    def paint(cv):
        m = cv.at("fur", "cover")
        cv.shade(1 + m * (.12 * cv.noise(120, 4, 4) - .10 * np.clip(-cv.noise(60, 3, 8), 0, 1)))
        old_metal(cv, cv.at("band"), .2, 3)

    return out, paint


thing("earmuffs", "Fluffy ear muffs", tags="earmuffs ear-muffs muffs warmers winter snow cold fluffy plush ski cute", opt=dict(lod={2: 4500, 3: 1200, 4: 360}), **(HD | {"gap": .0005, "push": False, "see_through": True}))(earmuffs)


# ---------------------------------------------------------------- keffiyeh

def keffiyeh(ground="#eeeae1", ink="#a3221f", cord="#141316"):
    H, S = solid("head"), solid("bust")
    n = 116
    a, B = head_band(1.668, 1.628, .0060, n=n)
    k = dict(fabric="linen", color=ground, area=2)  # "a black and white one": the pattern is named first
    P = loft(B, [(1, 0), (1.01, .018), (.95, .040), (.78, .060), (.46, .0735), (0, .0785)], 16, lean=.010, tilt=.8)
    c = B.mean(0)
    o = geom.normalize((P - c) * [1, .6, 1])
    j = np.linspace(0, 1, 16)
    P = P + o * ((.0020 * np.sin(6 * a + 1)[:, None] * np.sin(j * 9)[None] + .0014 * np.sin(17 * a)[:, None] * np.exp(-(j / .16) ** 2)[None] + .0014))[..., None]
    out = list(shell(disc(P, [(0, 9, "strip"), (9, 15, "flat")], name="crown", **k), .0010, 2))
    # the cloth falls from under the cord over ears, nape and shoulders; it is open in front
    open_ = np.radians(52)
    m = 100
    t = np.linspace(-1, 1, m)
    ang = np.pi + t * (np.pi - open_)  # from one cheek round the back to the other
    top = np.stack([np.interp(ang, np.r_[a, 2 * np.pi], np.r_[B[:, q], B[0, q]]) for q in range(3)], 1)
    side = np.clip((np.abs(t) - .55) / .45, 0, 1)
    low = np.interp(np.abs(t), [0, .34, .56, .70, .82, 1], [1.330, 1.350, 1.405, 1.436, 1.375, 1.245])  # it ends on top of the shoulders, clear of the arms
    rows = 30
    v = np.linspace(0, 1, rows)
    d = np.stack([np.sin(ang), 0 * ang, np.cos(ang)], 1)
    d = geom.normalize(d * [1, 0, 1] + V3(0, 0, .55) * side[:, None])  # the two front ends hang on the chest
    r0 = np.einsum("nd,nd->n", (top - c) * [1, 0, 1], d)
    X = np.zeros((m, rows, 3))
    reach = r0.copy()
    Y = top[:, 1:2] + (low[:, None] - top[:, 1:2]) * v[None]
    body = np.zeros((m, rows))
    for i in range(rows):
        q = np.stack([0 * ang + c[0], Y[:, i], 0 * ang + c[2] - .012], 1)
        hit = S.hit(q, d, .34, .0095)
        body[:, i] = np.einsum("nd,nd->n", (hit - q), d) - .012 * d[:, 2]
    hang = r0[:, None] * (1 + .03 * np.sin(v[None] * np.pi)) + .008 * ease(v, .05, .25)[None]
    R = np.maximum(hang, body)
    R = np.maximum(R, np.maximum.accumulate(R - .0018 * np.arange(rows)[None], 1))
    fold = (np.sin(ang * 9 + .7 * np.sin(ang * 3)) * .6 + np.sin(ang * 15 + 2) * .4)[:, None] * (.0065 * ease(v, .04, .5))[None]
    R = np.maximum(gaussian_filter(R, (2.0, 1.2), mode="nearest") + fold + .0045, body + .0010)
    R = np.minimum(R, .176 / np.maximum(np.abs(d[:, :1]), .3))
    X[..., 0], X[..., 1], X[..., 2] = c[0] + d[:, :1] * R, Y, c[2] + d[:, 2:] * R
    X[:, 0] = top + geom.normalize((top - c) * [1, 0, 1]) * .0004
    X = np.concatenate([X[:, :1] + UP * .010 - geom.normalize((X[:, :1] - c) * [1, 0, 1]) * .0010, X], 1)
    g = grid(X, name="fall", **k)
    out += list(shell(out_(g, c * [1, 0, 1] + UP * 1.5), .0010, 2))
    o = geom.normalize((B - c) * [1, 0, 1])
    for h, q in ((.0035, 0.0), (.0135, 1.7)):  # the double cord
        C = B + UP * h + o * .0062
        w = np.arange(n) / n * 2 * np.pi * 37 + q
        for z in (0, np.pi):
            out.append(tube(C + o * (.0022 * np.cos(w + z))[:, None] + UP * (.0022 * np.sin(w + z))[:, None], oval(.0062, .0062, 7), UP, closed=True, name="cord", fabric="satin", color=cord, area=3))

    def paint(cv):
        f, cr = cv.at("fall"), cv.at("crown")
        al = np.arctan2(cv.P[..., 0] - c[0], cv.P[..., 2] - c[2])
        rr = np.hypot(cv.P[..., 0] - c[0], cv.P[..., 2] - c[2])
        u = np.where(cr, cv.P[..., 0], al * .110)
        w = np.where(cr, cv.P[..., 2] * .8 - cv.P[..., 1] * .6, cv.P[..., 1])
        s = .0088
        q, p = u / s, w / s
        chk = (np.sin(np.pi * q) * np.sin(np.pi * p) > .18) | ((np.abs((q + p) % 2 - 1) < .16) & (np.abs((q - p) % 2 - 1) < .75))
        net = f | cr
        e = np.clip(((np.pi - np.abs(al)) * 0 + np.abs(al) - open_) * rr, 0, 1)
        edge = f & ((np.abs(e - .010) < .0022) | (np.abs(e - .018) < .0045) | (np.abs(e - .027) < .0022))
        cv.fill(net & chk & ~(f & (e < .032)), ink, 1)
        cv.fill(edge, ink, 1)
        cv.shade(1 + net * (.06 * cv.noise(26, 4, 3) + .05 * np.sin(w * 2 * np.pi / .0011)))
        cv.shade(1 - f * .22 * np.exp(-((cv.P[..., 1] - 1.640) / .014) ** 2))
        cd = cv.at("cord")
        cv.shade(1 + cd * .25 * np.sin(al * 900 + cv.P[..., 1] * 3000))

    return out, paint


thing("keffiyeh", "Keffiyeh with a black cord", tags="keffiyeh kufiya kefiyeh kaffiyeh ghutra shemagh agal arab arabian arabic bedouin desert nomad sheikh sheik emir middle eastern head-cloth cloth checked", hair="hide", opt=dict(lod={2: 14000, 3: 3600, 4: 1100}),
      slot="head", moves="cloth", gap=.0030, thickness=.0012, layer=68)(keffiyeh)


# ---------------------------------------------------------------- gas mask

def gas_mask(rubber="#33372f", metal="#7b7f82", glass="#1b2624"):
    e = J["left_eye"] if "left_eye" in J else V3(.032, 1.602, .118)
    n = 100
    a = np.arange(n) / n * 2 * np.pi
    sx, sy = np.sin(a), np.cos(a)
    c0, c1 = V3(0, e[1] - .045, 0), V3(0, e[1] - .026, 0)
    foot = np.stack([.0230 * sx, .0230 * sy], 1)
    rim = np.stack([.0735 * np.sign(sx) * np.abs(sx) ** .92, np.where(sy > 0, .0720, .0860) * sy], 1)
    m1 = 24
    r = np.linspace(0, 1, m1)[None] ** .9
    x = (c0[0] + foot[:, :1]) * (1 - r) + (c1[0] + rim[:, :1]) * r
    y = (c0[1] + foot[:, 1:]) * (1 - r) + (c1[1] + rim[:, 1:]) * r
    z = from_front(x, y)
    z[~np.isfinite(z)] = np.nanmin(z)
    low = np.where(sy < 0, -sy, 0)[:, None]
    room = (.0085 + .0060 * low + .016 * np.exp(-(r / .33) ** 2)) * (1 - .62 * r ** 4)
    Z = z + room
    for _ in range(14):
        Z = np.maximum(gaussian_filter(Z, (2.2, 1.4), mode=("wrap", "nearest")), z + room)
    P = np.stack([x, y, Z], -1)
    k = dict(fabric="rubber", color=rubber, area=1)
    out = [q for q in shell(disc(P, [(0, 10, "flat"), (10, m1 - 1, "flat")], name="mask", **k), .0030, 3)]
    out.append(tube(P[:, -1], oval(.0070, .0062, 10, 2.6), FRONT, closed=True, name="seal", **k))
    out.append(cap(P[:, 0], 3, .002, FRONT, name="mask", **k))
    st = dict(fabric="battered_steel", color=metal, area=2)
    from scipy.spatial import cKDTree
    tr = cKDTree(P.reshape(-1, 3)[:, :2])
    for s in (1, -1):
        q = np.array([s * (e[0] + .0035), e[1] + .0010])
        i = tr.query(q[None])[1][0]
        d = geom.normalize(V3(s * .24, .04, 1))
        G = basis(d)
        p = V3(q[0], q[1], P.reshape(-1, 3)[i, 2] - .0035)
        out.append(lathe([(.0350, -.012), (.0345, .001), (.0318, .0062), (.0300, .0072)], 56, axis=2, name="cup", **k).moved(G, p))
        out.append(lathe([(.0302, -.004), (.0304, .0085), (.0292, .0112), (.0270, .0118), (.0252, .0105), (.0248, .0070)], 56, axis=2, name="goggle", **st).moved(G, p))
        out.append(lathe([(.0250, .0074), (.0180, .0092), (.0090, .0102), (0, .0105)], 48, axis=2, name="lens", fabric="glass", color=glass, area=3).moved(G, p))
        h = np.arange(3) / 3 * 2 * np.pi + .5
        out.append(studs(p + d * .0108 + (np.stack([np.sin(h), np.cos(h), 0 * h], 1) * .0280) @ G.T, np.repeat(d[None], 3, 0), .0020, .0014, 9, "dome", name="screw", **st))
    # the filter in front of the mouth, its valve below
    d = geom.normalize(V3(0, -.42, .91))
    q = V3(0, c0[1] - .010, float(P[:, 0, 2].mean()) - .006)
    out.append(turned([(.0265, -.006), (.0270, .006), (.0250, .012), (.0225, .0135)], d, q, 44, name="neck", **k))
    out.append(turned([(.0, .010), (.0300, .010), (.0385, .013), (.0400, .017), (.0385, .020), (.0385, .026), (.0400, .029), (.0385, .032), (.0385, .040), (.0400, .043), (.0385, .046), (.0370, .0500), (.0330, .0510), (.0325, .0490), (0, .0490)], d, q, 52, name="filter", **st))
    out.append(turned([(0, .0495), (.0090, .0495), (.0100, .0520), (.0080, .0535), (0, .0538)], d, q, 24, name="cap", **st))
    d2 = geom.normalize(V3(0, -.95, .30))
    out.append(turned([(.0150, -.010), (.0160, .006), (.0145, .0110), (.0110, .0125), (0, .0128)], d2, V3(0, q[1] - .030, q[2] + .002), 32, name="valve", **k))
    H = solid("head")
    sp_ = dict(fabric="webbing", color="#4a4636", area=1)
    for y0, sl in ((e[1] + .043, .25), (e[1] + .010, .05), (e[1] - .065, .10)):  # over the temples, above and below the ears
        b, N = taut(H, V3(0, y0, .030), V3(0, 1, sl), .0170, .0012, 170, 4, blur=3)
        x, y, z = b[:, 1:3].mean(1).T  # they end at the edge of the mask
        j = np.nonzero((z < 0) | ((x / .0735) ** 2 + ((y - c1[1]) / np.where(y > c1[1], .0720, .0860)) ** 2 > .60))[0]
        out.append(band(b[j], N[j], .0020, name="strap", **sp_))

    def paint(cv):
        m = cv.at("mask", "seal", "cup", "neck", "valve")
        cv.worn(m, .16, 26)
        cv.shade(1 + m * .22 * np.clip(cv.noise(60, 4, 6), 0, 1))
        cv.H += m * .0001 * cv.noise(500, 2, 3)
        mk = cv.at("mask")
        X, Y = cv.P[..., 0], cv.P[..., 1]
        for y_, w in ((e[1] + .050, .028), (e[1] - .088, .030)):
            cv.ridge(Y - y_ - 1.2 * X * X / .05, mk & (np.abs(X) < w), .0016, .0012)
        old_metal(cv, cv.at("filter", "goggle", "screw", "cap"), .5, 3)
        f = cv.at("filter")
        paint_ = f & (cv.noise(40, 5, 7) > -.16)
        cv.fill(paint_ & ((cv.P - q) @ d < .0485), "#4b5340")
        cv.worn(cv.at("strap"), .2, 40)

    return out, paint


thing("mask_gas", "Gas mask with filter", "mask", "gas mask gasmask world war soldier trench apocalypse wasteland chernobyl stalker hazmat toxic filter military riot rubber post apocalyptic", moves="rigid", bone="head", gap=.0010, hair="", opt=dict(lod={2: 9000, 3: 2200, 4: 650}))(gas_mask)


# ---------------------------------------------------------------- bonnet

def bonnet(color="#d9c08a", silk="#3f5f86"):
    H = solid("head")
    n = 75
    th = np.radians(np.linspace(-118, 118, n))  # 0 = over the top of the head
    z = np.array([-.088, -.086, -.078, -.060, -.035, -.005, .025, .050, .066, .084, .104, .122, .134])
    c_ = np.interp(z, [-.09, 0, .13], [1.622, 1.612, 1.612])
    d = np.stack([np.sin(th), np.cos(th), 0 * th], 1)
    R = []
    for zz, cy in zip(z, c_):
        q = np.tile(V3(0, cy, np.clip(zz, -.060, .060)), (n, 1))
        h = H.hit(q, d, .2, 0.0)
        R.append(np.linalg.norm(h - q, axis=1))
    R = np.stack(R, 1)
    full = R[:, 3:8].max(1)
    s = np.abs(th) / np.radians(118)
    prof = {-.088: 0.0, -.086: .42, -.078: .78, -.060: .97}
    Q = np.zeros_like(R)
    for i, zz in enumerate(z):
        if zz in prof:
            Q[:, i] = full * prof[zz] + .012 * (prof[zz] > 0)
        elif zz <= .05:
            Q[:, i] = full + .012
        else:
            f = (zz - .05) / .084
            Q[:, i] = full + .012 + f ** .8 * (.058 - .030 * s ** 2) + .010 * f
    Q = gaussian_filter1d(Q, 2.0, axis=0, mode="nearest")
    P = np.stack([d * Q[:, i:i + 1] + V3(0, c_[i], zz) + V3(0, 0, -.030) * (s[:, None] ** 2) * max(0, (zz - .05) / .084) for i, zz in enumerate(z)], 1)
    fine = np.linspace(0, len(z) - 1, 36)
    from scipy.interpolate import CubicSpline
    P = np.stack([CubicSpline(np.arange(len(z)), P[i])(fine) for i in range(n)])
    k = dict(fabric="straw", color=color, area=1)
    mid = V3(0, 1.612, .02)
    out = list(shell(out_(grid(P, name="straw", **k), mid), .0022, 2))
    e = P[:, -1]
    out.append(tube(e, oval(.0042, .0085, 9, 3), geom.normalize(e - mid * [1, 1, 0] - V3(0, 0, .13)), name="edge", fabric="satin", color=silk, area=2))
    r = dict(fabric="satin", color=silk, area=2)
    j = int(np.argmin(np.abs(np.interp(fine, np.arange(len(z)), z) - .044)))
    N = away(P, mid)
    out.append(band(P[:, j - 2:j + 3] + N[:, j - 2:j + 3] * .0003, N[:, j - 2:j + 3], .0014, name="ribbon", **r))
    b, M = taut(H, (0, 1.60, .040), (0, .30, 1), .026, .0035, 200, 5, fwd=UP, blur=3)  # leans forward: under the jaw it passes in front of the throat
    y = b[:, 2, 1]
    # the ribbon comes out from under the straw and runs below the chin
    lo = np.nonzero(y < P[0, j, 1] + .012)[0]
    out.append(band(b[lo], M[lo], .0012, name="ribbon", **r))
    ch = b[np.argmin(y), 2]
    p0 = ch + V3(.006, -.004, .028)
    for s_ in (1, -1):  # bow
        L = smooth_curve([p0, p0 + V3(s_ * .022, .013, .012), p0 + V3(s_ * .052, .010, .010), p0 + V3(s_ * .058, -.008, .004), p0 + V3(s_ * .030, -.010, .006), p0 + V3(0, -.001, .002)], 40)
        w = np.interp(np.linspace(0, 1, 40), [0, .2, .5, .8, 1], [.006, .012, .0155, .012, .006])
        ax = geom.normalize(V3(s_ * -.2, .85, .45))
        g = grid(L[:, None] + ax * (np.linspace(-1, 1, 7)[None] * w[:, None])[..., None], name="bow", **r)
        out += [g, dataclasses.replace(g, X=g.X - geom.vertex_normals(g.V, g.F) * .0007).flipped()]
        T = smooth_curve([p0 + V3(s_ * .004, -.004, .004), p0 + V3(s_ * .020, -.022, .016), p0 + V3(s_ * .032, -.042, .026), p0 + V3(s_ * .044, -.060, .030)], 30)  # short: the head turns, the chest below does not
        w = np.interp(np.linspace(0, 1, 30), [0, .3, 1], [.006, .012, .014])
        g = grid(T[:, None] + V3(1, .12 * s_, .3 * s_) * (np.linspace(-1, 1, 7)[None] * w[:, None])[..., None] + V3(0, 0, 1) * (.0022 * np.sin(np.linspace(0, 14, 30)))[:, None, None], name="bow", **r)
        out += [g, dataclasses.replace(g, X=g.X - geom.vertex_normals(g.V, g.F) * .0007).flipped()]
    out.append(ball(p0 + V3(0, 0, .004), .0095, 16, 10, name="knot", squash=(.895, 1, .789), **r))

    def paint(cv):
        m = cv.at("straw")
        ring = cv.P[..., 2] / .0052
        w = np.sin(2 * np.pi * ring)
        t = np.arctan2(cv.P[..., 0], cv.P[..., 1] - 1.612)
        pl = np.sin(t * 95 + np.pi * (np.floor(ring) % 2))
        cv.H += m * (.0007 * np.abs(w) + .0004 * pl)
        cv.shade(1 + m * (.10 * pl - .22 * (1 - np.abs(w)) ** 2 + .12 * cv.noise(24, 4, 3)))
        r_ = cv.at("ribbon", "bow", "knot")
        cv.shade(1 + r_ * .08 * cv.noise(30, 3, 5))

    return out, paint


thing("bonnet", "Bonnet tied under the chin", tags="bonnet victorian regency straw poke 19th century prairie pioneer settler austen edwardian easter doll nanny governess amish ribbon", hair="tuck", opt=dict(lod={2: 8000, 3: 2000, 4: 600}), **HD)(bonnet)


# ---------------------------------------------------------------- football helmet

def football(color="#8e1b22", stripe="#f0ede6", mask="#9da1a6"):
    c = V3(0, 1.612, .010)
    rad = V3(.1130, .1420, .1400)
    n, m = 92, 42
    a = np.arange(n) / n * 2 * np.pi
    b = np.linspace(.0, np.pi * .83, m)
    D = np.stack([np.sin(b)[None] * np.sin(a)[:, None], np.broadcast_to(np.cos(b)[None], (n, m)), np.sin(b)[None] * np.cos(a)[:, None]], -1)
    P = c + np.sign(D) * np.abs(D) ** .93 * rad
    P[..., 0] *= 1 - .10 * ease(-(P[..., 1] - 1.60), 0, .09)
    k = dict(fabric="gloss_plastic", color=color, area=1)
    p = disc(P, [(0, 11, "flat"), (11, m - 1, "strip")], name="shell", **k)
    X, Y, Z = p.V.T
    brow = 1.662 - .10 * np.clip(np.abs(X) / .09, 0, 1) ** 4 * .4
    jaw = Z - np.interp(Y, [1.50, 1.545, 1.60, 1.655], [.052, .060, .040, .062])  # > 0: the opening for the face
    face = np.minimum(np.minimum(jaw, brow - Y), Z - .02)
    low = np.interp(Z, [-.13, -.04, .02, .07], [1.528, 1.522, 1.498, 1.506]) - Y
    f = -np.maximum(face, low)
    p = cut(p, f, "+")
    out = [q for q in shell(p, .0052, 3)]
    pad = dict(fabric="neoprene", color="#1a1b1e", area=0)
    q = dataclasses.replace(p, X=np.c_[c + (p.V - c) * .945, p.X[:, 3:]], name="lining", **{k_: v for k_, v in pad.items()})
    out.append(q.flipped())
    for s in (1, -1):  # ear holes
        o = c + V3(s * 1.0, 0, 0) * rad + V3(0, -.038, .008)
        out.append(turned([(.0, -.004), (.0125, -.004), (.0140, .0004), (.0155, .0014), (.0170, .0004), (.0172, -.004)], V3(s, -.12, .02), o - V3(s * .0045, 0, 0), 30, name="ear", **pad))
    # cage: bars in front of the mouth, held at the temples
    g = dict(fabric="steel", color=mask, area=3)
    bar = lambda pts, r=.0050: tube(smooth_curve(np.array(pts), 30), oval(2 * r, 2 * r, 10), UP, name="cage", **g)
    side = lambda s, y, z, x=.1115: V3(s * x, y, z)
    for y, zf, dz, y0 in ((1.572, .188, 0, 1.590), (1.543, .192, 0, 1.560), (1.514, .186, 0, 1.532)):
        out.append(bar([side(-1, y0, .040), side(-1, y + .004, .095, .098), V3(-.052, y, zf - .022), V3(0, y - .002, zf), V3(.052, y, zf - .022), side(1, y + .004, .095, .098), side(1, y0, .040)]))
    for s in (1, -1):
        out.append(bar([V3(s * .040, 1.573, .1715), V3(s * .041, 1.543, .1765), V3(s * .038, 1.514, .1705)], .0044))
        out.append(bar([side(s, 1.590, .040), side(s, 1.560, .041, .1125), side(s, 1.532, .040, .1115)], .0046))
        for y in (1.592, 1.533):
            out.append(turned([(0, 0), (.0075, 0), (.0082, .003), (.0060, .0052), (0, .0056)], V3(s, 0, .1), side(s, y, .036, .1095), 16, name="screw", **g))
    # chin strap
    w = dict(fabric="webbing", color="#e9e6de", area=2)
    b_ = smooth_curve([side(-1, 1.535, .030, .108), V3(-.078, 1.512, .070), V3(-.030, 1.487, .118), V3(0, 1.484, .127), V3(.030, 1.487, .118), V3(.078, 1.512, .070), side(1, 1.535, .030, .108)], 60)
    N = geom.normalize((b_ - V3(0, 1.55, .02)) * [1, .5, 1])
    B = geom.normalize(np.cross(N, np.gradient(b_, axis=0)))
    wd = np.interp(np.abs(np.linspace(-1, 1, 60)), [0, .25, .4, 1], [.016, .015, .0085, .0080])
    out.append(band(b_[:, None] + B[:, None] * (np.linspace(-1, 1, 5)[None] * wd[:, None])[..., None], np.repeat(N[:, None], 5, 1), .0026, name="strap", **w))

    def paint(cv):
        m = cv.at("shell")
        x = np.abs(cv.P[..., 0])
        cv.fill(m & (x < .0165), stripe, 2)
        cv.fill(m & (np.abs(x - .0225) < .0022), stripe, 2)
        cv.shade(1 - .05 * m * np.clip(cv.noise(90, 4, 4), 0, 1))
        scr = np.abs(cv.noise(1.0, 2, 31, cv.P * [60, 14, 30]))
        cv.groove(scr * .02, m & (cv.noise(9, 2, 12) > .20), .0003, .0003, .16)
        z_ = np.zeros(cv.mask.shape, np.uint8)
        for y_, zz in ((1.735, .052), (1.735, -.030), (1.690, -.108)):
            z_[m & (np.hypot(x - .046, np.where(zz > -.1, cv.P[..., 2] - zz, cv.P[..., 1] - y_)) < .0060) & (cv.P[..., 1] > 1.66)] = 255
        cv.holes(z_, .0020, "#0b0b0c")
        cv.H += cv.at("lining") * .0006 * np.sin(cv.P[..., 1] * 400) * np.sin(cv.P[..., 2] * 400)

    return out, paint


thing("helmet_football", "American football helmet", tags="football helmet american gridiron quarterback nfl player sport linebacker cage face mask", hair="tuck", opt=dict(lod={2: 9000, 3: 2300, 4: 700}), **(HD | {"push": False}))(football)


# ---------------------------------------------------------------- neck

NW = dict(slot="neckwear", moves="cloth", gap=.002, thickness=.002)


def fall(S, top, wide, low, folds, off, name, seed=0, m=27, rows=20, **k):
    """A piece of cloth that hangs from the throat over the chest: top (3,), half widths at the top and below, height of its hem."""
    u, v = np.linspace(-1, 1, m), np.linspace(0, 1, rows)
    w = np.interp(v, np.linspace(0, 1, len(wide)), wide)
    x = u[None] * w[:, None]
    y = top[1] + (low - top[1]) * v[:, None] - .008 * np.cos(u * np.pi * folds * .5 + seed)[None] * v[:, None] ** 2
    q = np.stack([x, y, np.full_like(x, .10)], -1)
    s = S.hit(np.stack([x, y, 0 * x], -1), np.broadcast_to(FRONT, q.shape), .3, .0)
    z = np.maximum.accumulate((s[..., 2] - .0004 * np.arange(rows)[:, None])[::-1], 0)[::-1] * .0 + s[..., 2]
    ripple = .5 + .5 * np.cos(u * np.pi * folds + seed + .5 * np.sin(v[:, None] * 3 + seed))
    puff = np.sin(np.clip(v, 0, 1) * np.pi) ** .6
    q[..., 2] = z + off + (.0085 * ripple * (.45 + .55 * v[:, None])) + .010 * puff[:, None] * (1 - .6 * u[None] ** 2)
    q[..., 2] = np.maximum(q[..., 2], top[2] * (1 - ease(v, 0, .22))[:, None])
    g = grid(q, name=name, **k)
    g = g if geom.vertex_normals(g.V, g.F)[:, 2].mean() > 0 else g.flipped()
    return list(shell(g, .0008, 2))


def cravat(color="#ece7db", pin="#c9a558"):
    S = solid("neck")
    k = dict(fabric="satin", color=color, area=1)
    out = []
    for i, (y, w, o_) in enumerate(((1.4800, .030, .0030), (1.4680, .027, .0058))):  # wound twice round the neck
        P, N = taut(S, (0, y, .004), (0, 1, .45), w, o_, 168, 9, blur=2.5, tight=.6)
        b = np.linspace(-1, 1, 9)
        P = P + N * (.0016 * np.cos(b * np.pi * 2.5 + i)[None] + .0016 * (1 - b * b)[None])[..., None]
        out.append(band(P, N, .0011, True, name="wrap", **k))
    f = S.hit(V3(0, 1.437, 0)[None], FRONT[None], .3, .011)[0]
    B = solid("bust")
    out += fall(B, f, (.012, .030, .037, .040), 1.318, 5, .0055, "end", .4, **k)
    out += fall(B, f + V3(0, .002, .004), (.013, .034, .041, .040), 1.352, 6, .0150, "end", 1.7, **k)
    out.append(ball(f + V3(0, .001, .006), .0205, 26, 16, name="knot", squash=(1, .805, .561), **k))
    out.append(turned([(0, 0), (.0072, 0), (.0080, .0012), (.0072, .0030), (.0050, .0036)], V3(0, -.1, 1), f + V3(0, -.034, .0245), 28, name="pin", fabric="polished_gold", color=pin, area=2))
    out.append(ball(f + V3(0, -.034, .0275), .0046, 18, 11, name="stone", fabric="pearl", color="#efe9df", area=3))

    def paint(cv):
        w = cv.at("wrap")
        y = cv.P[..., 1] + .45 * cv.P[..., 2]
        cv.H += w * .0010 * np.sin(y * 2 * np.pi / .0085 + 1.5 * cv.noise(9, 2, 3))
        cv.shade(1 - w * .14 * np.clip(-np.sin(y * 2 * np.pi / .0085 + 1.5 * cv.noise(9, 2, 3)), 0, 1) ** 2)
        kn = cv.at("knot")
        x = np.arctan2(cv.P[..., 0], 1.45 - cv.P[..., 1] + .05)
        cv.H += kn * .0011 * np.sin(x * 60 + 2 * cv.noise(60, 2, 5))
        cv.shade(1 - kn * .20 * np.clip(-np.sin(x * 60 + 2 * cv.noise(60, 2, 5)), 0, 1))
        en = cv.at("end")
        cv.shade(1 + en * .06 * cv.noise(20, 3, 6))

    return out, paint


thing("cravat", "Cravat with a pin", tags="cravat ascot jabot regency georgian victorian gentleman dandy vampire aristocrat baroque pirate captain lace neckcloth", opt=dict(lod={2: 9000, 3: 2300, 4: 650}), **NW)(cravat)


def ruff(color="#f3f0e8"):
    S = solid("neck")
    n, pl = 408, 34
    a = np.arange(n) / n * 2 * np.pi
    P0, _ = taut(S, (0, 1.4590, .002), (0, 1, .26), .004, .0035, n, 3, blur=3.0, tight=.8)
    C = P0[:, 1]
    c = C.mean(0)
    th = np.arctan2(C[:, 0] - c[0], C[:, 2] - c[2])
    o = np.stack([np.sin(th), 0 * th, np.cos(th)], 1)
    up = geom.normalize(V3(0, 1, .26))
    o = geom.normalize(o - up * (o @ up)[:, None])
    v = np.linspace(0, 1, 7)
    ph = pl * np.arange(n) / n * 2 * np.pi
    long = .074 + .010 * np.cos(th + np.pi)  # a little longer at the nape
    k = dict(fabric="linen", color=color, area=1)
    amp = np.interp(v, [0, .15, 1], [.009, .013, .0205])
    lay = []
    for q in v:
        A = np.interp(q, v, amp)
        lay.append(C + o * (long * q)[:, None] + up * (A * np.sin(ph) + .012 * q)[:, None] + np.cross(up, o) * (np.interp(q, [0, 1], [.0012, .0046]) * np.sin(2 * ph))[:, None])
    g = grid(np.stack(lay, 1), loop=True, name="frill", **k)
    out = list(shell(g, .0007, 1))
    b, N = taut(S, (0, 1.4590, .002), (0, 1, .26), .030, .0022, 140, 5, blur=3.0, tight=.8)
    out.append(band(b, N, .0014, True, name="band", **k))
    for y_ in (.0205,):
        e = lay[-1]
        T = geom.normalize(np.roll(e, -1, 0) - np.roll(e, 1, 0))
        out.append(tube(e, oval(.0022, .0022, 5), geom.normalize(np.cross(T, o)), closed=True, name="lace", **k | {"fabric": "satin"}))

    def paint(cv):
        m = cv.at("frill")
        r = np.hypot(cv.P[..., 0] - c[0], cv.P[..., 2] - c[2])
        d = (cv.P - c)
        q = np.clip((r - .062) / .074, 0, 1)
        cv.shade(1 - m * .34 * (1 - q) ** 1.6)
        t = np.arctan2(d[..., 0], d[..., 2])
        hole = (np.abs(q - .90) < .022) & (np.sin(t * 34 * 9) > .1)
        cv.shade(1 - m * .30 * hole)
        cv.H -= m * .0005 * hole

    return out, paint


thing("ruff", "Pleated ruff collar", tags="ruff elizabethan tudor renaissance shakespeare queen king noble spanish 16th century collar baroque clown pierrot", opt=dict(lod={2: 9500, 3: 2600, 4: 760}), **NW | {"moves": "rigid", "bone": "neck", "push": False, "gap": .0015, "layer": 61})(ruff)


def spiked(color="#17171a", metal="#c3c6ca"):
    P, N = taut(solid("neck"), (0, 1.4840, .002), (0, 1, .26), .023, .0075, 240, 7, blur=2.5, tight=.75)  # halfway up the neck, above the neckline of a top
    k, mk = dict(fabric="leather", color=color, area=1), dict(fabric="steel", color=metal, area=2)
    out = [band(P, N, .0030, True, name="strap", **k)]
    L = np.linalg.norm(np.diff(P[:, 3], axis=0, append=P[:1, 3]), axis=1).sum()
    cnt = int(L / .0245)
    i = (np.arange(cnt) * 240 / cnt).astype(int)
    i = i[np.minimum(np.abs(i - 120), 240 - np.abs(i - 120)) > 9]  # the buckle sits in the nape
    out.append(studs(P[i, 3] + N[i, 3] * .0028, N[i, 3], .0052, .0170, 14, "spike", name="spike", **mk))
    out.append(studs(P[i, 3] + N[i, 3] * .0026, N[i, 3], .0074, .0016, 16, "flat", name="base", **mk))
    p, M = spot(P, N, 120, .0040)
    out += buckle(p, M, .030, .034, .0034, shape=4, **mk)
    out.append(loop_over(P, N, 120 + 9, .0032, .009, .0012, name="keeper", **k))

    def paint(cv):
        leather_marks(cv, ("strap", "keeper"), .0030, "#4a4a50")
        old_metal(cv, cv.at("spike", "base", "buckle"), .25, 3)

    return out, paint


thing("collar_spiked", "Spiked leather collar", tags="spiked collar spikes studded dog punk goth metal rock choker leather post apocalyptic raider barbarian", opt=dict(lod={2: 4500, 3: 1200, 4: 380}), **NW | {"moves": "rigid", "bone": "neck", "push": False, "gap": .0015, "layer": 61})(spiked)  # stiff leather: a ring that keeps its shape


# ---------------------------------------------------------------- chest and waist

def bandolier(color="#5a3a20", brass="#b9924a"):
    P, N = cross_strap(True, .056, off=.005)
    k = dict(fabric="leather_worn", color=color, area=1)
    out = [band(P, N, .0036, True, name="strap", **k)]
    n = len(P)
    q = P[:, 2]
    step = np.linalg.norm(np.diff(np.concatenate([q, q[:1]]), axis=0), axis=1)
    s = np.concatenate([[0], np.cumsum(step)])[:-1]
    front = N[:, 2, 2] > .22
    shells, T = [], []
    pitch, last = .0178, -1
    for i in range(n):
        if not front[i] or s[i] < last + pitch:
            continue
        last = s[i]
        z = geom.normalize(N[i, 2])
        up = geom.normalize(P[i, -1] - P[i, 0])
        up = up if up[1] > 0 else -up
        x = np.cross(up, z)
        M = np.stack([x, up, z], 1)
        c = P[i, 2] + z * .0092
        shells.append(lathe([(0, -.0290), (.0056, -.0290), (.0060, -.0282), (.0060, -.0268), (.0051, -.0262), (.0057, -.0250), (.0056, .0100), (.0044, .0150), (.0041, .0180)], 11, name="case", fabric="brass", color=brass, area=2).moved(M, c))
        shells.append(lathe([(.0041, .0170), (.0040, .0200), (.0030, .0270), (.0012, .0312), (0, .0320)], 10, name="bullet", fabric="copper", color="#a5673f", area=2).moved(M, c))
        a = np.linspace(-1.9, 1.9, 9)
        L = c + x * (np.sin(a) * .0074)[:, None] + z * (np.cos(a) * .0074)[:, None]
        T.append(band(L[:, None] + up * np.linspace(-.0105, .0075, 4)[None, :, None], geom.normalize(np.repeat((L - c)[:, None], 4, 1)), .0016, name="loop", **k))
    out += stiffen("rounds", shells) + stiffen("loops", T)
    j = int(np.argmin(P[:, 2, 1] + 9 * (N[:, 2, 2] > -.2)))
    p, M = spot(P, N, j, .0045)
    out += buckle(p, M, .046, .064, .0044, shape=3, fabric="brass", color=brass, area=2)

    def paint(cv):
        leather_marks(cv, ("strap",), .0042, "#b8966a", crease=.6)
        cv.worn(cv.at("loop"), .2, 40)
        old_metal(cv, cv.at("case", "bullet", "buckle"), .45, 3)

    return out, paint


thing("bandolier", "Bandolier with cartridges", tags="bandolier bandoleer ammo ammunition belt cartridge bullets revolutionary bandit guerrilla outlaw mercenary wookiee post apocalyptic western hunter chest", stiff=["rounds_brass", "rounds_copper", "loops_leather_worn"], opt=dict(lod={2: 9000, 3: 2400, 4: 700}),
      **CB | {"layer": 63})(bandolier)


def fanny(color="#2b5f8a", trim="#1a1b1e", pop="#e0632b"):
    P, N = waist(.030, .985, .0050, .06)
    w = dict(fabric="webbing", color=trim, area=2)
    out = [band(P, N, .0020, True, name="strap", **w)]
    p, M = spot(P, N, 0, .004)
    W, H, D = .235, .125, .068
    k = dict(fabric="cordura", color=color, area=1)
    b = box(W, H, D, .030, 84, 7, .008, name="bag", **k)
    X = b.X.copy()
    X[:, 0] *= 1 - .16 * np.clip(-X[:, 1] / (H / 2), 0, 1) ** 2  # narrower below
    X[:, 2] -= 1.25 * X[:, 0] ** 2 * 1.0  # it bends round the belly
    T = [dataclasses.replace(b, X=X)]
    bend = lambda q: np.c_[q[:, 0], q[:, 1], q[:, 2] - 1.25 * q[:, 0] ** 2]
    x = np.linspace(-.098, .098, 40)
    for y, z, nm in ((.036, D / 2 + .0052, "zip"), (-.012, D / 2 + .0088, "zip")):
        l = bend(np.c_[x * (1.0 if nm == "zip" else .8), 0 * x + y + .0016 * np.cos(x * 30), 0 * x + z])
        T.append(tube(l, oval(.0036, .0088, 10, 3), UP * .0 + FRONT, name="zip", fabric="nylon", color=trim, area=2) if False else tube(l, oval(.0088, .0032, 10, 3), FRONT, name="zip", fabric="nylon", color=trim, area=2))
        q = l[-5]
        T.append(box(.0090, .0070, .0044, .0016, 20, 2, name="pull", fabric="black_metal", color="#33363a", area=0).moved(shift=q + V3(0, 0, .0022)))
        T.append(tube(np.array([q + V3(.003, -.001, .004), q + V3(.007, -.010, .005), q + V3(.008, -.024, .004)]), oval(.0055, .0022, 8, 3), FRONT, name="tab", fabric="nylon", color=pop, area=3))
    for s in (1, -1):
        g = np.stack([np.linspace(s * .092, s * .148, 8), 0 * np.linspace(0, 1, 8) + .004, np.linspace(-.004, -.026, 8)], 1)
        wd = np.linspace(.040, .016, 8)
        T.append(band(g[:, None] + UP * (np.linspace(-1, 1, 5)[None] * wd[:, None])[..., None], np.broadcast_to(geom.normalize(V3(s * .5, 0, 1)), (8, 5, 3)), .0030, name="wing", **k))
    out += stiffen("pouch", [q.moved(M, p + M[:, 2] * (D / 2 + .010)) for q in T])
    i = len(P) // 2
    p2, M2 = spot(P, N, i, .0028)
    out += stiffen("clip", [box(.052, .036, .0095, .0040, 36, 3, name="clip", fabric="plastic", color="#17181a", area=2).moved(M2, p2 + M2[:, 2] * .002)])

    def paint(cv):
        z = cv.at("zip")
        t = cv.noise(1.0, 1, 2, cv.P * [900, 900, 900]) * 0 + np.sin(cv.P[..., 0] * 2 * np.pi / .0022)
        cv.H += z * .0006 * t
        cv.shade(1 + z * .35 * t)
        g = cv.at("bag", "wing")
        cv.worn(g, .10, 24)
        cv.crease(g * .5, cv.P[..., 0], cv.P[..., 1], .0006, 60, 5, .10)

    return out, paint


thing("bag_waist", "Waist bag", tags="fanny pack waist-bag bum bag belt hip pouch tourist nineties retro hiking runner festival", stiff=["pouch_cordura", "pouch_nylon", "pouch_black_metal", "clip_plastic"], opt=dict(lod={2: 6000, 3: 1600, 4: 460}), **CB | {"layer": 52})(fanny)
