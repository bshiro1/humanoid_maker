"""What games ask for and nobody had made: the Roman helmet with its crest, the striped head cloth of a pharaoh, boxing gloves, the life-support pack of an astronaut, a palace guard's bearskin, a shako, a skullcap.
Build them with outfit_things.py."""
from outfit_armour import piece
from outfit_gear import BACK, BG, _stiff, soft, stiffen
from outfit_headwear import visor
from outfit_model import band, shell
from outfit_more import HD, V3, out_, turned as lathed
from outfit_things import *  # noqa: F403
from outfit_things import BODY, FRONT, J, LEFT, UP, ball, box, dataclasses, disc, frame, geom, grid, head_band, links, loft, mirror, np, old_metal, oval, ribbon, smooth_curve, solid, studs, thing, tube  # noqa: E501
from scipy.ndimage import gaussian_filter, gaussian_filter1d

from hm import noise

IRON, BRASS = dict(fabric="polished_metal", color="#8b8f95", area=1), dict(fabric="brass", color="#b58f45", area=2)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((np.asarray(x, float) - a) / (b - a), 0, 1))
turn = lambda a: (np.asarray(a) + np.pi) % (2 * np.pi) - np.pi
C0 = (0, .028)  # the upright line inside the head


# ---------------------------------------------------------------- helmet of a legionary
def galea(plume="#9a1b1e"):
    S, n = solid("head"), 144
    a = np.arange(n) / n * 2 * np.pi
    f = np.abs(turn(a))
    edge = lambda g: np.interp(np.abs(turn(g)), [0, .95, 1.22, 1.42, 1.74, 1.98, 2.22, np.pi], [1.643, 1.643, 1.634, 1.638, 1.638, 1.606, 1.568, 1.553])
    B = S.around(C0, gaussian_filter1d(edge(a), 1.6, mode="wrap"), a, .013)
    H, rows = 1.727, []
    for t in np.linspace(0, 1, 34):
        q = t * np.pi / 2
        rows.append(np.stack([B[:, 0] * np.cos(q) ** .80, B[:, 1] + (H - B[:, 1]) * np.sin(q) ** .92, .028 + (B[:, 2] - .028) * np.cos(q) ** .80], 1))
    P = np.stack(rows, 1)
    P = np.where((S.val(P) < .011)[..., None], S.snap(P, .012, 2), P)
    o, i = shell(disc(P, [(0, 18, "strip"), (18, 33, "flat")], name="bowl", **IRON), .0016, 3, inner="pad")
    out = [o, dataclasses.replace(i, fabric="leather", color="#2b2119", area=0), tube(B, oval(.0046, .0046, 9), UP, closed=True, name="rim", **BRASS)]
    # neck guard: a broad sloping flange behind
    g, v = np.radians(np.linspace(111, 249, 60)), np.linspace(0, 1, 12)
    E = S.around(C0, gaussian_filter1d(edge(g), 1.2), g, .0125)
    w = .010 + .050 * np.clip(np.cos((g - np.pi) / np.radians(69) * np.pi / 2), 0, 1) ** .6
    d = np.stack([np.sin(g), 0 * g, np.cos(g)], 1)
    G = E[:, None] + d[:, None] * (w[:, None] * v)[..., None] - UP * (.022 * (w / .06)[:, None] * v ** 1.3 - .0016 * np.sin(v * 3 * np.pi) ** 2)[..., None]
    out += piece(np.concatenate([G, np.stack(np.broadcast_arrays(g[:, None], v[None]), -1)], -1), .0016, .0036, name="guard", trim=BRASS, mid=(0, 1.78, .028), **IRON)
    # reinforcing bar over the brows, small eaves over the ears
    q = np.linspace(-1.30, 1.30, 60)
    out.append(tube(S.around(C0, 1.6535 - .006 * (np.abs(q) / 1.3) ** 4, q, .0175), oval(.0125, .0078, 12, 2.8), UP, scale=(.45 + .55 * ease(1.3 - np.abs(q), 0, .16))[:, None] * np.ones(2), name="brow", **BRASS))
    for s in (1, -1):
        q = s * np.linspace(1.20, 1.98, 26)
        out.append(tube(S.around(C0, np.interp(np.abs(q), [1.20, 1.45, 1.72, 1.98], [1.637, 1.645, 1.645, 1.606]), q, .0175), oval(.0135, .0026, 10, 3), UP, name="ear", **BRASS))
    # cheek pieces: hollows for the eye and the mouth, a point between them
    y = np.linspace(1.641, 1.502, 32)
    at = lambda k: gaussian_filter1d(np.interp(-y, -np.array([1.641, 1.622, 1.604, 1.588, 1.570, 1.552, 1.534, 1.518, 1.502]), k), .9, mode="nearest")
    A0, A1 = at([1.03, 1.07, 1.06, .95, .78, .76, .68, .58, .62]), at([1.33, 1.36, 1.37, 1.37, 1.36, 1.32, 1.20, 1.04, .86])
    u = np.linspace(0, 1, 20)[:, None]
    A = A0[None] * (1 - u) + A1[None] * u
    X = S.around(C0, np.broadcast_to(y, A.shape), A, .0078)
    K = piece(np.concatenate([X, np.stack([np.repeat(u, len(y), 1), np.broadcast_to(np.linspace(0, 1, len(y)), A.shape)], -1)], -1), .0014, .0034, name="cheek", trim=BRASS, mid=(0, 1.57, .02), **IRON)
    N = lambda p: geom.normalize((p - V3(0, p[1], .02))[None])
    p = X[11, 13]
    K.append(studs(p[None], N(p), .0088, .0050, 18, "dome", name="boss", **BRASS))
    for r, c in ((4, 1), (15, 1), (10, 27)):
        p = X[r, c]
        K.append(studs(p[None], N(p), .0034, .0022, 12, "dome", name="rivet", **BRASS))
    out += [z for p in K for z in (p, mirror(p))]
    e = X[8, -1]
    out.append(tube(smooth_curve([e * [1, 1, 1] + UP * .003, V3(.030, 1.4895, .118), V3(0, 1.4865, .1275), V3(-.030, 1.4895, .118), e * [-1, 1, 1] + UP * .003], 40), oval(.0044, .0034, 8), UP, name="tie", fabric="leather", color="#3a2416", area=0))
    # the crest runs from the brow over the top to the nape
    m = smooth_curve(np.concatenate([P[0, 6:33:2], P[n // 2, 32:7:-2]]), 220)
    t = geom.normalize(np.gradient(m, axis=0))
    nr = geom.normalize(np.cross(np.broadcast_to(LEFT, t.shape), t))
    nr = nr if (nr * (m - V3(0, 1.62, .03))).sum() > 0 else -nr
    out.append(tube(m[::3] + nr[::3] * .0034, oval(.0190, .0080, 12, 3.2), nr[::3], name="ridge", **BRASS))
    h, k = .066, np.linspace(0, .94, 9)
    side = np.c_[.0062 + .0074 * k, .004 + h * k]
    pr = np.concatenate([side, [[.0112, h * .99 + .004], [.0055, h * 1.03 + .004], [0, h * 1.045 + .004], [-.0055, h * 1.03 + .004], [-.0112, h * .99 + .004]], side[::-1] * [-1, 1]])
    s = np.linspace(0, 1, len(m))
    r = np.random.default_rng(3)
    high = (.52 + .48 * ease(s, 0, .12)) * (.62 + .38 * ease(1 - s, 0, .14)) * (1 + gaussian_filter1d(r.normal(0, 1, len(m)), .8) * .030)
    c = tube(m + nr * .0036, pr, nr, scale=np.c_[1 + gaussian_filter1d(r.normal(0, 1, len(m)), 1.0) * .10, high], name="crest", fabric="feathers", color=plume, area=3)
    out.append(c)

    def paint(cv):
        iron = cv.at("bowl", "guard", "cheek")
        old_metal(cv, iron, .20)
        old_metal(cv, cv.at("rim", "brow", "ear", "roll", "ridge", "boss", "rivet"), .40, 8)
        b, an = cv.at("bowl"), turn(np.arctan2(cv.P[..., 0], cv.P[..., 2] - .028))
        x, y_ = cv.P[..., 0], cv.P[..., 1]
        for k_ in (1.582, 1.596, 1.610):  # ribs over the nape
            cv.ridge(np.where(np.abs(an) > 2.15, y_ - k_, 1), b, .0048, .0016)
        for s_ in (1, -1):  # the hammered eyebrows on the forehead
            for k_ in (0, .0075):
                cv.ridge(np.where((np.abs(an) < 1.0) & (x * s_ > .004), y_ - (1.669 + k_ + .017 * np.maximum(np.sin(np.clip((x * s_ - .004) / .066, 0, 1) * np.pi), 0) ** .8), 1), b, .0036, .0012)
        c_ = cv.at("crest")  # horse hair: bristles run outwards
        ph, rr = np.arctan2(cv.P[..., 2] - .028, y_ - 1.59), np.hypot(cv.P[..., 2] - .028, y_ - 1.59)
        q_ = np.stack([ph * 100, x * 420, rr * 8], -1)
        n_, big = cv.noise(1, 3, 5, q_), cv.noise(1, 2, 6, q_ * [.16, .2, .4])
        cv.shade(1 + c_ * (.75 * n_ + .45 * big - .34 * (1 - ease(rr, .125, .165))))
        cv.H += c_ * (.0016 * n_ + .0012 * big)

    return out, paint


thing("helmet_galea", "Roman helmet with a red crest", tags="roman galea legionary centurion legion caesar gladiator praetorian ancient antique rome helmet crest history imperial", hair="tuck", opt=dict(lod={2: 9000, 3: 2900, 4: 1000}), **HD)(galea)


# ---------------------------------------------------------------- head cloth of a pharaoh
def nemes(gold="#d0a544", blue="#27477f", metal="#c99a3a"):
    H, S = solid("head"), solid("bust")
    n = 120
    a, B = head_band(1.662, 1.628, .0058, n=n)
    c = B.mean(0)
    k = dict(fabric="linen", color=gold, area=1)
    P = loft(B, [(1, 0), (1.01, .018), (.95, .040), (.78, .060), (.46, .0735), (0, .0785)], 18, lean=.010, tilt=.8)
    out = list(shell(disc(P, [(0, 11, "strip"), (11, 17, "flat")], name="crown", **k), .0012, 2))
    # the wings: straight lines from the temples out to the shoulders, gathered behind
    open_, m, rows = np.radians(66), 110, 30
    t, v = np.linspace(-1, 1, m), np.linspace(0, 1, rows)
    ang = np.pi + t * (np.pi - open_)
    top = np.stack([np.interp(ang, np.r_[a, 2 * np.pi], np.r_[B[:, q], B[0, q]]) for q in range(3)], 1)
    d = geom.normalize(np.stack([np.sin(ang), 0 * ang, np.cos(ang)], 1))
    r0 = np.einsum("nd,nd->n", (top - c) * [1, 0, 1], d)
    deg_ = np.degrees(np.abs(turn(ang)))
    low = np.interp(deg_, [66, 78, 100, 125, 150, 180], [1.468, 1.452, 1.446, 1.444, 1.436, 1.430])
    wide = np.interp(deg_, [66, 76, 90, 108, 130, 155, 180], [.124, .143, .158, .150, .126, .108, .100])
    Y = top[:, 1:2] + (low[:, None] - top[:, 1:2]) * v[None]
    R = r0[:, None] + (wide - r0)[:, None] * v[None] ** 1.05 + .006 * np.sin(v * np.pi)[None]
    q = np.stack([np.broadcast_to(c[0], Y.shape), Y, np.broadcast_to(c[2] - .012, Y.shape)], -1)
    body = np.einsum("nmd,nd->nm", S.hit(q, d[:, None], .30, .0085) - q, d) - .012 * d[:, 2:]
    R = np.maximum(gaussian_filter(np.maximum(R, body), (2.2, 1.0), mode="nearest"), body)
    X = np.stack([c[0] + d[:, :1] * R, Y, c[2] + d[:, 2:] * R], -1)
    X[:, 0] = top + geom.normalize((top - c) * [1, 0, 1]) * .0006
    X = np.concatenate([X[:, :1] + UP * .010 - geom.normalize((X[:, :1] - c) * [1, 0, 1]) * .0010, X], 1)
    out += list(shell(out_(grid(X, name="fall", **k), c * [1, 0, 1] + UP * 1.5), .0016, 2))
    for s in (1, -1):  # the two lappets on the chest
        pts = [(s * .112, 1.492, .030), (s * .104, 1.448, .066), (s * .094, 1.385, .100), (s * .090, 1.32, .115), (s * .088, 1.262, .120)]
        A, NA = ribbon(S, pts, np.interp(np.linspace(0, 1, 60), [0, .25, 1], [.050, .064, .078]), .0090, 60, 9)
        out.append(band(A, NA, .0030, name="lappet", soft=.3, **k))
    # the tail behind, wound with a cord
    z = [S.around((0, 0), np.array([y]), np.array([np.pi]), .016)[0] for y in (1.452, 1.41, 1.35, 1.29, 1.225)]
    out.append(tube(smooth_curve(z, 60), oval(1, 1, 18, 2.6), (0, 0, -1), scale=np.c_[np.interp(np.linspace(0, 1, 60), [0, .2, 1], [.064, .046, .034]), np.interp(np.linspace(0, 1, 60), [0, .2, 1], [.026, .024, .018])], name="tail", **k))
    # band over the brow and the rearing cobra
    j = np.nonzero(np.abs(turn(a)) < 1.30)[0]
    j = j[np.argsort(turn(a)[j])]
    o = geom.normalize((B[j] - c) * [1, 0, 1])
    e = B[j][:, None] + UP * np.linspace(-.008, .012, 5)[None, :, None] + o[:, None] * .0020
    g = dict(fabric="polished_gold", color=metal, area=3)
    out.append(band(e, np.repeat(o[:, None], 5, 1), .0022, name="band", **g))
    b0 = B[0] + V3(0, .002, .0045)
    q = smooth_curve(b0 + np.array([(0, -.004, 0), (0, .004, .008), (0, .018, .0135), (0, .034, .0125), (0, .045, .0135), (0, .049, .0215), (0, .046, .0290)]), 34)
    s = np.linspace(0, 1, 34)
    out.append(tube(q, oval(1, 1, 14, 2.2), LEFT, scale=np.c_[np.interp(s, [0, .2, .45, .7, .85, 1], [.006, .007, .0075, .007, .009, .005]), np.interp(s, [0, .14, .34, .52, .68, .82, .92, 1], [.008, .010, .0215, .0235, .0125, .0105, .010, .006])], name="cobra", **g))

    def paint(cv):
        cr, fa, la, ta = (cv.at(x) for x in ("crown", "fall", "lappet", "tail"))
        x, y, z_ = cv.P[..., 0], cv.P[..., 1], cv.P[..., 2]
        s_ = .0165
        line = np.where(cr, y + .10 * (z_ - c[2]), np.where(fa, y + .34 * np.abs(x), np.where(la, y + .10 * np.abs(np.abs(x) - .09), y)))
        cloth = cr | fa | la | ta
        w = np.abs((line / s_) % 1 - .5) * s_
        cv.fill(cloth & (w < s_ * .235), blue, 2)
        cv.groove(w - s_ * .235, cloth, .0011, .0009, .28)
        cv.H += cloth * .0011 * np.cos(np.clip(w / (s_ * .5), 0, 1) * np.pi)
        cv.shade(1 + cloth * .07 * cv.noise(24, 4, 3))
        cv.shade(1 - fa * .30 * np.exp(-((y - 1.640) / .012) ** 2))
        k_ = cv.at("cobra")
        cv.groove(np.where(np.abs(x) < .011, ((y * 1000) % 4.2 - 2.1) / 1000, 1), k_, .0007, .0005, .35)

    return out, paint


thing("hat_nemes", "Striped head cloth of a pharaoh", tags="nemes pharaoh egyptian egypt ancient nile tutankhamun tomb cobra uraeus headdress head-cloth history", hair="hide",
      opt=dict(lod={2: 9000, 3: 2900, 4: 1000}), slot="head", moves="cloth", gap=.0030, thickness=.0020, layer=68)(nemes)


# ---------------------------------------------------------------- boxing gloves
def boxing(color="#a3181d", white="#e9e6df"):
    w, m = J["left_hand"].astype(float), J["left_hand_middle_1"].astype(float)
    d = geom.normalize(m - w)
    f = geom.normalize(J["left_hand_index_1"].astype(float) - J["left_hand_pinky_1"])
    f = geom.normalize(f - (f @ d) * d)  # towards the thumb
    b = np.cross(d, f)
    b = b if b @ V3(1, 1, 0) > 0 else -b  # the back of the hand
    lea = dict(fabric="leather", color=color, area=1)
    M = np.stack([f, d, b], 1)  # local x thumb, y fingers, z back
    p = ball((0, 0, 0), 1, 56, 34, name="fist", **lea)
    X = p.X[:, :3].copy()
    sq = lambda x, e: np.sign(x) * np.abs(x) ** e
    x, y, z = sq(X[:, 0], .86), sq(X[:, 1], .84), sq(X[:, 2], .86)
    up = ease(y, -.9, .55)
    Q = np.stack([x * (.046 + .025 * up), y * .104, z * (.039 + .028 * up)], 1)
    Q[:, 2] -= .020 * ease(y, -.1, 1) ** 1.5  # the fingers curl towards the palm
    pal = (z < 0) * ease(y, -.7, .1) * (1 - ease(y, .35, .95))
    Q[:, 2] += .009 * pal * (1 - np.abs(x))
    p.X[:, :3] = Q
    p.uv = p.uv * .075
    out = [p.moved(M, w + d * .086 - b * .002)]
    q = ball((0, 0, 0), 1, 34, 24, name="thumb", **lea)
    X = q.X[:, :3].copy()
    Q = np.stack([X[:, 0] * .0255, X[:, 1] * .054, X[:, 2] * .0275], 1)
    Q[:, 0] -= .010 * ease(X[:, 1], .0, 1.0)
    q.X[:, :3] = Q
    q.uv = q.uv * .035
    out.append(q.moved(M, w + d * .066 + f * .063 - b * .024))
    e = geom.normalize(w - J["left_elbow"])
    s = np.linspace(-.088, .014, 34)
    C = w + e * s[:, None]
    r = np.interp(s, [-.088, -.075, -.050, -.020, .014], [.0950, .0965, .0905, .0850, .0820]) / .09
    out.append(tube(C, oval(.090, .082, 44, 2.2), b, scale=r[:, None] * np.ones(2), name="cuff", caps=False, **lea))
    for k_, h, t in ((-.0865, .0070, 1.075), ):  # piping at the opening
        i = int(np.abs(s - k_).argmin())
        L = oval(.090 * r[i], .082 * r[i], 44, 2.2)
        S_ = geom.normalize(np.cross(e, b))
        U_ = np.cross(S_, e)
        out.append(tube(C[i] + S_ * L[:, :1] + U_ * L[:, 1:], oval(h, h, 9), e, closed=True, name="piping", fabric="leather", color=white, area=2))
    st = np.linspace(-.058, -.018, 9)
    out.append(tube(w + e * st[:, None], oval(.090, .082, 44, 2.2), b, scale=np.interp(st, s, r)[:, None] * [1.045, 1.05], name="strap", caps=False, fabric="leather", color=white, area=2))

    def paint(cv):
        t = cv.at("fist", "thumb", "cuff")
        P_ = (cv.P - w) * np.where(cv.P[..., :1] < 0, np.array([-1, 1, 1.0]), 1) if False else cv.P - w
        al, ac, ov = P_ @ d, P_ @ f, P_ @ b
        g = cv.at("fist")
        cv.groove(np.where(ov > -.02, ac - .040, 1), g, .0014, .0014, .40)
        cv.stitch(np.where(ov > -.02, ac - .0435, 1), g, "#d8cfc0", .0040, .0015, .0009, .0005)
        cv.groove(al - .024, g, .0014, .0012, .35)
        n = cv.noise(34, 4, 5)
        cv.H += .0012 * n * t
        cv.shade(1 - t * .16 * np.clip(cv.noise(16, 3, 7), 0, 1))
        cv.worn(t, .10, 30)
        k_ = cv.at("strap")
        cv.edge(np.minimum((P_ @ e) + .058, -.018 - (P_ @ e)), k_, .0012, .0005, .30)

    return out, paint


thing("gloves_boxing", "Boxing gloves", "gloves", "boxing boxer gloves fight fighter ring punch sport champion knockout heavyweight sparring", moves="parts", gap=.001, hides="fingers", opt=dict(mirror=True, lod={2: 6000, 3: 2000, 4: 700}))(boxing)


# ---------------------------------------------------------------- the pack an astronaut breathes from
def space_pack(white="#e4e3de", grey="#a3a7ab", red="#a8312a"):
    k, hard = dict(fabric="nylon", color=white, area=1), dict(fabric="plastic", color=grey, area=2)
    c = V3(0, 1.215, -.205)
    T = [soft(box(.350, .500, .165, .042, 88, 9, .006, name="body", **k), .0036, 3, 7, .02)]
    T.append(soft(box(.262, .092, .135, .030, 72, 7, .003, name="lid", **k), .0020, 5, 9).moved(shift=(0, .286, .006)))
    T.append(box(.300, .070, .140, .020, 72, 6, .002, name="base", **hard).moved(shift=(0, -.278, .004)))
    for s in (1, -1):
        T.append(box(.030, .360, .060, .010, 44, 4, name="rail", **hard).moved(shift=(s * .176, 0, -.010)))
        T.append(box(.052, .022, .012, .004, 32, 3, name="latch", fabric="steel", color="#b9bdc2", area=2).moved(shift=(s * .095, .170, .092)))
    T.append(box(.210, .150, .016, .012, 56, 5, name="panel", **hard).moved(shift=(0, -.085, .086)))
    for i in range(4):
        T.append(box(.150, .010, .008, .003, 24, 3, name="slot", fabric="rubber", color="#1d2024", area=0).moved(shift=(0, -.130 + i * .028, .095)))
    out = stiffen("pack", [p.moved(BACK, c) for p in T])
    S = solid("torso")
    # control box on the chest
    z = S.around((0, 0), np.array([1.262]), np.array([0.0]), .022)[0]
    U = [soft(box(.235, .128, .064, .018, 64, 6, .002, name="unit", **k), .0014, 9, 14), box(.180, .070, .008, .006, 44, 3, name="face", **hard).moved(shift=(0, .012, .034))]
    for x, col, r in ((-.066, red, .0125), (-.030, "#24272b", .0100), (.006, "#24272b", .0100)):
        U.append(lathed([(0, 0), (r, 0), (r, .012), (r * .86, .015), (0, .015)], (0, 0, 1), (x, .016, .037), 20, "knob", fabric="plastic", color=col, area=3 if col == red else 0))
    U.append(box(.046, .034, .005, .003, 28, 3, name="screen", fabric="glass", color="#16262c", area=0).moved(shift=(.056, .016, .040)))
    for x, col in ((-.082, red), (.082, "#2c4f86")):
        U.append(lathed([(0, 0), (.0170, 0), (.0170, .010), (.0140, .012), (.0140, .026), (0, .026)], (0, -.35, 1), (x, -.044, .022), 22, "port", fabric="steel" if col != red else "steel", color="#b9bdc2", area=2))
    out += stiffen("unit", [p.moved(np.eye(3), z + V3(0, 0, .030)) for p in U])
    # ribbed hoses from the pack round the sides to the box, and the harness over the shoulders
    q = S.snap(smooth_curve([(.120, 1.120, -.115), (.158, 1.130, -.040), (.150, 1.155, .045), (.112, 1.195, .108)], 60), .020, 4)
    e = z + V3(.082, -.052, .064)
    C = smooth_curve(np.concatenate([[V3(.135, 1.120, -.150)], q[::9], [e + V3(.014, -.020, .000), e]]), 260)
    rib = 1 + .085 * np.sign(np.sin(np.arange(260) * 2 * np.pi / 5.0))
    h = tube(C, oval(.0235, .0235, 12), UP, scale=rib[:, None] * np.ones(2), name="hose", fabric="rubber", color="#c9c8c3", area=2)
    A, N = ribbon(S, [(.088, 1.395, -.100), (.098, 1.440, -.030), (.100, 1.405, .055), (.092, 1.310, .115)], .044, .0120, 50, 7)
    b = band(A, N, .0052, name="strap", **k)
    out += [h, mirror(h), b, mirror(b)]

    def paint(cv):
        m = cv.at("body", "lid", "unit")
        x, y, v = cv.X[..., 0] if False else cv.P[..., 0], cv.P[..., 1], cv.P[..., 2]
        cv.shade(1 - .09 * np.clip(cv.noise(14, 4, 3), 0, 1) * m)
        for f in (y - 1.330, y - 1.105, np.abs(x) - .118):
            cv.groove(f, cv.at("body"), .0012, .0010, .22)
            cv.stitch(f - .0042, cv.at("body"), "#bdbcb6", .0040, .0014, .0008, .0004)
        cv.fill(cv.at("body") & (np.abs(y - 1.392) < .009), red, 3)
        cv.worn(cv.at("base", "rail", "panel", "latch"), .14, 26)
        for f in (y - 1.262 - .020, ):
            cv.groove(f, cv.at("unit"), .0010, .0008, .22)

    return out, paint


thing("backpack_space", "Life-support pack of an astronaut", tags="astronaut space spacesuit life-support oxygen moon mars eva cosmonaut orbit", stiff=_stiff(["pack", "unit"], ("nylon", "plastic", "steel", "rubber", "glass")),
      opt=dict(lod={2: 9000, 3: 2900, 4: 1400}), **BG)(space_pack)


# ---------------------------------------------------------------- tall hats of soldiers
def bearskin(fur="#141213", metal="#b99344"):
    a, B = head_band(1.640, 1.596, .0070, n=160)
    c = B.mean(0)
    P = loft(B, [(1.02, 0), (1.10, .030), (1.18, .085), (1.22, .150), (1.17, .205), (1.00, .247), (.70, .272), (.36, .283), (0, .286)], 60, lean=-.004, tilt=.35)
    p = disc(P, [(0, 40, "strip"), (40, 59, "flat")], name="fur", fabric="fur_long", color=fur, area=1)
    X, N = p.X.copy(), geom.vertex_normals(p.V, p.F)
    N = N if (N * (p.V - (c + UP * .12))).sum() > 0 else -N
    ang = np.arctan2(X[:, 0] - c[0], X[:, 2] - c[2])
    q = np.stack([np.sin(ang) * 13, X[:, 1] * 24, np.cos(ang) * 13], 1).astype(np.float64)
    tuft = np.abs(noise.fbm(q, 1.0, 3, seed=4)) * 1.6
    small = noise.fbm(q * [3.1, 2.0, 3.1], 1.0, 3, seed=9)
    free = ease(X[:, 1], B[:, 1].min(), B[:, 1].min() + .05)
    X[:, :3] += N * ((.0085 * (tuft - .30) + .0034 * small) * (.3 + .7 * free))[:, None] - UP * (.0060 * np.clip(tuft, 0, 1) * free)[:, None]
    S = solid("head")
    v = S.val(X[:, :3])
    X[:, :3] += S.normal(X[:, :3]) * np.maximum(.0035 - v, 0)[:, None]
    out = list(shell(dataclasses.replace(p, X=X), .0035, 2, inner="pad"))
    out[1] = dataclasses.replace(out[1], fabric="leather", color="#1f1a18", area=0)
    F = solid("face")
    q = F.snap(smooth_curve([(.086, 1.612, .058), (.074, 1.565, .092), (.046, 1.522, .124), (.018, 1.5085, .140), (0, 1.5070, .1425), (-.018, 1.5085, .140), (-.046, 1.522, .124), (-.074, 1.565, .092), (-.086, 1.612, .058)], 240), .0042, 4)
    ln = links(q, geom.normalize(q - V3(0, 1.56, .03)), .0125, .0105, .0024, (0.25, 1.35), closed=False, flat=.8, name="chain", fabric="brass", color=metal, area=2)
    out.append(ln)

    def paint(cv):
        g, h = cv.at("fur"), np.arctan2(cv.P[..., 0] - c[0], cv.P[..., 2] - c[2])
        s = np.stack([np.sin(h) * 60, cv.P[..., 1] * 9 + .6 * cv.noise(30, 2, 3), np.cos(h) * 60], -1)
        lock, hair_ = cv.noise(1, 4, 11, s * .55), cv.noise(1, 4, 12, s * 3.2)
        cv.shade(1 + g * (.55 * lock + .40 * hair_))
        cv.H += g * (.0020 * lock + .0006 * hair_)

    return out, paint


thing("hat_bearskin", "Bearskin of a palace guard", tags="bearskin busby guard palace grenadier ceremonial parade british london sentry", hair="tuck", opt=dict(lod={2: 9000, 3: 2600, 4: 900}), **HD)(bearskin)


def shako(cloth="#15161a", metal="#c39a45", plume="#a3222a"):
    a, B = head_band(1.652, 1.622, .0052, n=128)
    c = B.mean(0)
    P = loft(B, [(1, 0), (1.0, .045), (1.03, .095), (1.10, .142), (1.13, .158), (1.115, .163), (.80, .160), (.40, .158), (0, .158)], 44, lean=.006, tilt=.55, k=1)
    k, lea = dict(fabric="felt", color=cloth, area=1), dict(fabric="leather", color="#121214", area=0)
    out = list(shell(disc(P, [(0, 24, "strip"), (24, 28, "strip"), (28, 43, "flat")], name="body", **k), .0024, 2))
    o = geom.normalize((B - c) * [1, 0, 1])
    ring = lambda j, h, th, name, **q: band(P[:, j][:, None] + UP * np.linspace(-h / 2, h / 2, 4)[None, :, None] + o[:, None] * .0006, np.repeat(o[:, None], 4, 1), th, loop=True, name=name, **q)
    out += [ring(2, .018, .0016, "lace", **lea), ring(23, .013, .0018, "lace", fabric="satin", color=metal, area=2)]
    v = visor(B + UP * .002, .046, 1.05, .28, 3.2, th=.0030, **lea)
    out += list(shell(v, .0028, 3))
    # plate in front, cords, plume
    z = geom.normalize(np.array([0, .05, 1.0]))
    f = P[0, 10] + z * .0030
    t = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = 1 / (np.abs(np.cos(t)) + np.abs(np.sin(t))) ** .82
    L = np.c_[np.sin(t) * r * .034, np.cos(t) * r * .043]
    rows = np.stack([np.c_[L * q, np.full(48, h)] for q, h in ((1, 0), (1, .0018), (.86, .0032), (.55, .0042), (.30, .0066), (.12, .0076))], 1)
    M = frame(z, LEFT)
    out.append(out_(grid(rows, loop=True, name="plate", fabric="brass", color=metal, area=2), V3(0, 0, -.02)).moved(M, f))
    F = lambda q, j: np.stack([np.interp(q % (2 * np.pi), np.r_[a, 2 * np.pi], np.r_[P[:, j, i], P[0, j, i]]) for i in range(3)], -1)
    for s in (1, -1):
        q = s * np.linspace(1.40, .02, 40)
        w = np.sin(np.linspace(0, np.pi, 40))
        C = F(q, 22) - UP * (.052 * w)[:, None]
        C = C + geom.normalize((C - c) * [1, 0, 1]) * (.004 - .0085 * w)[:, None]
        ph = np.arange(40) * 1.25
        out.append(tube(smooth_curve(C, 90), oval(.0058, .0058, 8), UP, scale=(1 + .16 * np.sin(np.arange(90) * 1.5))[:, None] * np.ones(2), name="cord", fabric="satin", color="#e6e1d2", area=2))
    p0 = P[0, 23] + V3(0, .002, .004)
    s = np.linspace(0, 1, 60)
    g = np.random.default_rng(2).normal(0, 1, 60)
    out.append(tube(p0 + np.c_[0 * s, s * .115, .006 * np.sin(s * 2)], oval(1, 1, 18), FRONT, scale=(np.interp(s, [0, .06, .25, .7, .92, 1], [.010, .017, .027, .032, .024, .006]) * (1 + .05 * gaussian_filter1d(g, .8)))[:, None] * np.ones(2), name="plume", fabric="feathers", color=plume, area=3))

    def paint(cv):
        b = cv.at("body")
        cv.worn(b, .12, 26)
        cv.H += .0003 * cv.noise(320, 2, 7) * b
        old_metal(cv, cv.at("plate"), .4)
        g_ = cv.at("plume")
        s_ = np.stack([cv.P[..., 0] * 330, cv.P[..., 1] * 60 + 90 * np.hypot(cv.P[..., 0], cv.P[..., 2] - p0[2]), cv.P[..., 2] * 330], -1)
        n_ = cv.noise(1, 3, 5, s_)
        cv.shade(1 + g_ * .75 * n_)
        cv.H += g_ * .0014 * n_
        q = cv.at("cord")
        cv.shade(1 + q * .25 * np.sin(cv.P[..., 0] * 1800 + cv.P[..., 1] * 1200))

    return out, paint


thing("hat_shako", "Shako with plate and plume", tags="shako napoleonic hussar 1812 waterloo drummer marching nutcracker military parade history plume", hair="tuck", opt=dict(lod={2: 8000, 3: 2600, 4: 850}), **HD)(shako)


# ---------------------------------------------------------------- skullcap
def skullcap(color="#8c1319"):
    S = solid("head")
    n, m = 120, 26
    ax = geom.normalize(V3(0, 1, -.42))
    x, z = LEFT, np.cross(LEFT, ax)
    z = z if z @ FRONT > 0 else -z
    c, a, r = V3(0, 1.610, .022), np.arange(n) / n * 2 * np.pi, np.radians(56) * np.linspace(1, 0, m)
    D = np.sin(r)[None, :, None] * (np.sin(a)[:, None, None] * x + np.cos(a)[:, None, None] * z) + np.cos(r)[None, :, None] * ax
    lift = .0045 + .0030 * np.abs(np.cos(4 * a))[:, None] ** .5 * np.sin(np.linspace(0, 1, m) * np.pi)[None]
    P = S.hit(np.broadcast_to(c, D.shape), D, .2, lift)
    P[:, -1] = P[:, -1].mean(0)
    k = dict(fabric="satin", color=color, area=1)
    out = list(shell(disc(P, [(0, 12, "flat"), (12, 25, "flat")], name="crown", **k), .0016, 3))
    t = P[0, -1]
    out.append(tube(smooth_curve([t - ax * .001, t + ax * .0045, t + ax * .0095 + x * .0015], 9), oval(.0032, .0032, 9), z, name="stalk", **k))

    def paint(cv):
        g = cv.at("crown")
        q = cv.P - c
        an = np.arctan2(q @ x, q @ z)
        h = np.sin(np.arccos(np.clip(geom.normalize(q) @ ax, -1, 1))) * .10
        f = np.abs((an / (np.pi / 4)) % 1 - .5) * np.pi / 4 * h
        cv.groove(np.where(h > .004, np.pi / 8 * h - f, 1), g, .0010, .0009, .30)

    return out, paint


thing("hat_skullcap", "Skullcap", tags="skullcap zucchetto kippah yarmulke kufi pope cardinal bishop priest rabbi jewish catholic clergy", hair="tuck", opt=dict(lod={2: 3000, 3: 900, 4: 300}), **HD)(skullcap)


# ---------------------------------------------------------------- steel helmet of the first world war
def chin_strap(color="#4a3322", w=.015, area=2, top=(.088, 1.648, .046), fabric="leather"):
    F = solid("face")
    pts = [top, (.083, 1.592, .056), (.071, 1.538, .076), (.040, 1.497, .110), (0, 1.4835, .1255)]
    A, N = ribbon(F, pts + [(-x, y, z) for x, y, z in pts[-2::-1]], w, .0022, 90, 5)
    return band(A, N, .0018, name="chin", fabric=fabric, color=color, area=area)


def brodie(color="#5b5a40"):
    n = 128
    a, B = head_band(1.672, 1.646, .0135, n=n)
    c = B.mean(0)
    P = loft(B, [(1, 0), (.995, .020), (.945, .044), (.80, .066), (.54, .080), (.26, .0865), (0, .088)], 30, lean=.004, tilt=.6)
    o = geom.normalize((B - c) * [1, 0, 1])
    v = np.linspace(1, 0, 9)[:-1]
    R = B[:, None] + o[:, None] * ((.043 + .004 * np.abs(np.sin(a)))[:, None] * v)[..., None] - UP * (.0145 * v ** 1.15)[None, :, None]
    Q = gaussian_filter1d(np.concatenate([R, P], 1), 1.1, axis=1, mode="nearest")
    Q[:, -1] = Q[:, -1].mean(0)
    k = dict(fabric="plastic", color=color, area=1)
    s, i = shell(disc(Q, [(0, 8, "flat"), (8, 22, "strip"), (22, 37, "flat")], name="bowl", **k), .0016, 3, inner="pad")
    out = [s, dataclasses.replace(i, fabric="leather", color="#241d17", area=0), tube(Q[:, 0], oval(.0036, .0036, 9), UP, closed=True, name="rim", **k), chin_strap()]

    def paint(cv):
        m = cv.at("bowl", "rim")
        cv.H += .00035 * cv.noise(420, 2, 7) * m  # sand in the paint
        cv.shade(1 + m * (.10 * cv.noise(18, 4, 3) - .06))
        cv.worn(cv.at("rim"), .45, 40)
        cv.worn(m, .14, 24)

    return out, paint


thing("helmet_brodie", "Steel helmet of the First World War", tags="brodie tommy helmet british doughboy trench ww1 war steel history military", hair="tuck", opt=dict(lod={2: 7000, 3: 2300, 4: 800}), **HD)(brodie)


# ---------------------------------------------------------------- helmet of a jet pilot
def pilot(color="#9a9d9b", dark="#14171a"):
    S, n = solid("head"), 144
    a = np.arange(n) / n * 2 * np.pi
    f = np.abs(turn(a))
    y = gaussian_filter1d(np.interp(f, [0, .62, .98, 1.16, 1.34, 1.75, 2.2, np.pi], [1.655, 1.652, 1.632, 1.586, 1.549, 1.534, 1.540, 1.546]), 1.8, mode="wrap")
    B = S.around(C0, y, a, .0185)
    H, rows = 1.738, []
    for t in np.linspace(0, 1, 34):
        q = t * np.pi / 2
        rows.append(np.stack([B[:, 0] * np.cos(q) ** .74, B[:, 1] + (H - B[:, 1]) * np.sin(q) ** .92, .028 + (B[:, 2] - .028) * np.cos(q) ** .74], 1))
    P = np.stack(rows, 1)
    P = np.where((S.val(P) < .017)[..., None], S.snap(P, .0185, 3), P)
    k, blk = dict(fabric="gloss_plastic", color=color, area=1), dict(fabric="plastic", color="#1c1e21", area=0)
    o, i = shell(disc(P, [(0, 18, "strip"), (18, 33, "flat")], name="shell", **k), .0045, 4, inner="pad")
    out = [o, dataclasses.replace(i, fabric="padded_leather", color="#1b1c1e", area=0), tube(B, oval(.0105, .0080, 12, 2.4), UP, closed=True, name="rim", fabric="rubber", color="#1a1b1d", area=0)]
    # the dark visor pushed up on the forehead, with its frame and the catch on top
    q = np.linspace(-1.30, 1.30, 72)
    h = np.linspace(0, 1, 14)
    lo, hi = 1.6625 - .016 * (np.abs(q) / 1.3) ** 2.4, 1.7185 - .030 * (np.abs(q) / 1.3) ** 2
    A = np.repeat(q[:, None], 14, 1)
    Y = lo[:, None] + (hi - lo)[:, None] * h[None]
    X = S.around(C0, Y, A, .0262 + .0040 * np.sin(h * np.pi)[None])
    out += list(shell(out_(grid(np.concatenate([X, np.stack([A, np.repeat(h[None], 72, 0)], -1)], -1), name="visor", fabric="glass", color=dark, area=2), V3(0, 1.62, .02)), .0022, 3))
    out.append(tube(S.around(C0, lo, q, .0275), oval(.0050, .0062, 10, 3), UP, name="edge", **blk))
    z = geom.normalize(P[0, 13] - V3(0, 1.62, .02))
    out.append(box(.030, .040, .012, .005, 36, 4, name="catch", **blk).moved(frame(z, LEFT), P[0, 13] + z * .0135))
    # ear cups, boom with microphone, nape strap, chin strap
    for s in (1, -1):
        e = S.around(C0, np.array([1.587]), np.array([s * 1.60]), .0150)[0]
        d = geom.normalize(np.array([s, .06, 0.0]))
        out.append(lathed([(.0440, -.016), (.0430, .0010), (.0385, .0060), (.0290, .0080), (0, .0086)], d, e, 40, "cup", **k))
        out.append(lathed([(.0105, 0), (.0100, .0034), (0, .0040)], d, e + d * .0082, 22, "screw", fabric="black_metal", color="#2b2d30", area=0))
    m = smooth_curve([(.101, 1.578, .036), (.099, 1.556, .074), (.074, 1.531, .118), (.036, 1.524, .1535), (.014, 1.524, .1590)], 40)
    out.append(tube(m, oval(.0050, .0050, 8), UP, name="boom", **blk))
    out.append(ball(m[-1], .0095, 14, 9, name="mic", squash=(1.16, .90, .74), fabric="rubber", color="#141517", area=0))
    out.append(chin_strap("#2a2b2c", .017, 0, (.092, 1.560, .062), "webbing"))

    def paint(cv):
        g = cv.at("shell", "cup")
        cv.worn(g, .10, 24)
        an, t = cv.col(0), cv.col(1)
        b = cv.at("shell")
        cv.groove(np.where(np.cos(an) < .2, cv.P[..., 0], 1), b, .0012, .0008, .25)
        cv.edge(np.where(np.cos(an) < 0, np.abs(cv.P[..., 0]) - .020, 1) * -1, b & (np.cos(an) < 0) & (np.abs(cv.P[..., 0]) < .021) & (t > .25) & (t < .72), .0004, .0004, .12)

    return out, paint


thing("helmet_pilot", "Helmet of a jet pilot", tags="pilot jet fighter aviator helmet flight visor air force navy aircraft helicopter gunner", hair="tuck", opt=dict(lod={2: 9000, 3: 2900, 4: 1000}), **HD)(pilot)


# ---------------------------------------------------------------- what a diver breathes from and looks through
def scuba(tank="#d2a81f", black="#17191b"):
    blk, st = dict(fabric="cordura", color=black, area=2), dict(fabric="steel", color="#b9bdc2", area=0)
    c = V3(0, 1.165, -.150)
    zc = -.092
    pr = [(0, -.300), (.060, -.300), (.084, -.292), (.0875, -.270), (.0875, .190), (.0800, .236), (.0600, .266), (.0350, .280), (.0230, .286), (.0230, .305), (0, .305)]
    T = [lathe_(pr, 48, "tank", fabric="gloss_plastic", color=tank, area=1).moved(shift=(0, 0, -zc))]
    T.append(lathe_([(.0900, -.303), (.0905, -.240), (.0895, -.236), (.0870, -.236)], 48, "boot", fabric="rubber", color="#141517", area=0).moved(shift=(0, 0, -zc)))
    T.append(tube(np.array([[-.040, .318, -zc], [0, .318, -zc], [.052, .318, -zc]]), oval(.026, .026, 18), UP, name="valve", **st))
    T.append(tube(np.array([[.050, .318, -zc], [.066, .318, -zc], [.082, .318, -zc]]), oval(.036, .036, 18, 3), UP, name="wheel", fabric="rubber", color="#141517", area=0))
    T.append(tube(np.array([[0, .318, -zc - .012], [0, .318, -zc - .032], [0, .318, -zc - .050]]), oval(.044, .044, 24), UP, name="first", **st))
    T.append(soft(box(.270, .400, .028, .012, 64, 5, .004, name="plate", **blk), .0020, 4, 8).moved(shift=(0, -.020, .008)))
    for y in (-.130, .110):
        T.append(tube(np.c_[oval(.182, .182, 44), np.zeros(44)][:, [0, 2, 1]] + [0, y, -zc], oval(.0035, .046, 10, 4), UP, closed=True, name="band", fabric="webbing", color=black, area=2))
    out = stiffen("pack", [p.moved(BACK, c) for p in T])
    S = solid("torso")
    A, N = ribbon(S, [(.072, 1.395, -.095), (.090, 1.440, -.030), (.098, 1.405, .052), (.108, 1.320, .106), (.128, 1.215, .112), (.150, 1.120, .070), (.156, 1.070, -.005), (.135, 1.040, -.090)], np.interp(np.linspace(0, 1, 110), [0, .1, .5, .62, 1], [.050, .058, .054, .038, .038]), .0050, 110, 7)
    st_ = band(A, N, np.interp(np.linspace(0, 1, 110), [0, .5, .62, 1], [.0085, .0080, .0030, .0030]), name="strap", soft=.5, **blk)
    W, NW = taut_(S, 1.045, .046, .0060)
    out += [st_, mirror(st_), band(W, NW, .0026, loop=True, name="belt", fabric="webbing", color=black, area=2)]
    i = 0
    M = frame(NW[i, 2], LEFT)
    out.append(box(.052, .056, .010, .006, 36, 4, name="buckle", **st).moved(M, W[i, 2] + NW[i, 2] * .0060))
    # hose over the right shoulder and the mouthpiece hanging on the chest, gauge on the left
    v = c + V3(0, .318, -(-zc - .046) * 1.0)
    q = S.snap(smooth_curve([(-.060, 1.452, -.060), (-.098, 1.448, -.012), (-.080, 1.400, .070), (-.036, 1.330, .125)], 40), .0220, 4)
    C = smooth_curve(np.concatenate([[v + V3(-.012, 0, 0), v + V3(-.045, .004, .010)], q[::8]]), 150)
    out.append(tube(C, oval(.0110, .0110, 10), UP, name="hose", fabric="rubber", color="#17181a", area=0))
    d = S.normal(C[-1:])[0]
    out.append(lathed([(.012, -.012), (.0300, -.008), (.0340, 0), (.0340, .012), (.0290, .020), (.0180, .0225), (0, .0228)], d, C[-1] - UP * .012, 36, "mouth", **(st | dict(fabric="plastic", color="#1c1e21"))))
    out.append(lathed([(.0195, 0), (.0190, .0024), (0, .0030)], d, C[-1] - UP * .012 + d * .0222, 28, "purge", fabric="gloss_plastic", color=tank, area=1))
    q = S.snap(smooth_curve([(.150, 1.135, -.090), (.176, 1.120, -.010), (.150, 1.130, .070), (.115, 1.160, .110)], 40), .0200, 4)
    C = smooth_curve(np.concatenate([[V3(.110, 1.170, -.150)], q[::8]]), 110)
    out.append(tube(C, oval(.0095, .0095, 10), UP, name="hose", fabric="rubber", color="#17181a", area=0))
    d = S.normal(C[-1:])[0]
    out.append(lathed([(.010, -.008), (.0280, -.006), (.0300, .004), (.0280, .012), (.0240, .013), (0, .0125)], d, C[-1], 32, "gauge", fabric="rubber", color="#17181a", area=0))
    out.append(lathed([(.0225, 0), (0, .0004)], d, C[-1] + d * .0132, 28, "dial", fabric="plastic", color="#dfe3d8", area=0))

    def paint(cv):
        cv.worn(cv.at("tank"), .12, 18)
        y, b = cv.P[..., 1], cv.at("strap", "plate", "belt", "band")
        cv.shade(1 - .10 * np.clip(cv.noise(18, 4, 3), 0, 1) * b)
        p = cv.at("strap")
        ac = np.abs(cv.X[..., -2])
        if p.any():
            w_ = float(np.percentile(ac[p], 99.0))
            cv.stitch(ac - (w_ - .0045), p, "#6b7076", .0036, .0014, .0008, .0004)

    return out, paint


lathe_ = lambda pr, n, name, **k: lathe(np.asarray(pr, float), n, name=name, **k)


def taut_(S, y, width, off):
    from outfit_things import taut

    return taut(S, (0, y, .01), (0, 1, .06), width, off, 220, 5, blur=2.5)


thing("tank_scuba", "Diving bottle with harness", tags="scuba diver diving oxygen underwater sea ocean regulator harness frogman", stiff=_stiff(["pack"], ("gloss_plastic", "rubber", "steel", "cordura", "webbing")),
      opt=dict(lod={2: 9000, 3: 2900, 4: 1000}), **BG)(scuba)


def dive_mask(skirt="#17181b", frame_="#d2a81f"):
    from outfit_hats import from_front

    S = solid("face")
    t = np.linspace(0, 2 * np.pi, 90, endpoint=False)
    # the outline: straight over the brows, round at the sides, a nose pocket below
    x = np.sign(np.sin(t)) * np.abs(np.sin(t)) ** .72 * .0745
    y = 1.6010 + np.where(np.cos(t) > 0, .0270 * np.abs(np.cos(t)) ** .55, -.0300 * np.abs(np.cos(t)) ** .60)
    nose = np.exp(-(x / .021) ** 2) * (np.cos(t) < 0)
    y = y - .0150 * nose
    skin_ = np.stack([x, y, from_front(x, y)], 1)
    front = .1520 - 7.5 * np.maximum(np.abs(x) - .012, 0) ** 2.0 * 1.0
    glass = np.stack([x * .955, 1.6010 + (y - 1.6010) * .93 + .001, np.maximum(front, skin_[:, 2] + .0125)], 1)
    glass[:, 2] += .0095 * nose
    rows = np.linspace(0, 1, 9)
    lip = skin_ + V3(0, 0, .0016)
    bulge = .0045 * np.sin(rows * np.pi)
    o = geom.normalize(np.c_[x, y - 1.6010, 0 * x])
    N = lip[:, None] * (1 - rows)[None, :, None] + glass[:, None] * rows[None, :, None] + o[:, None] * bulge[None, :, None]
    c = V3(0, 1.601, .10)
    out = list(shell(out_(grid(N, loop=True, name="skirt", fabric="rubber", color=skirt, area=2), c), .0022, 2))
    out.append(tube(glass + V3(0, 0, .0012), oval(.0095, .0075, 12, 2.8), FRONT, closed=True, name="frame", fabric="gloss_plastic", color=frame_, area=1))
    out.append(cap(glass, 8, .0010, (0, 0, 1), name="glass", fabric="glass", color="#cfe3e8", area=0, opacity=.16))
    H = solid("head")
    A, NA = taut_(H, 1.602, .022, .0030)
    k = np.abs(np.arctan2(A[:, 2, 0], A[:, 2, 2] - .028)) > .86
    i = np.nonzero(k)[0]
    out.append(band(A[i], NA[i], .0026, name="strap", fabric="rubber", color=skirt, area=2))
    for s in (1, -1):
        j = i[0] if s > 0 else i[-1]
        p = A[j, 2]
        z = geom.normalize(NA[j, 2])
        out.append(box(.026, .026, .010, .004, 32, 4, name="clip", fabric="plastic", color="#2a2c2f", area=0).moved(frame(z, FRONT), p + z * .0030 + FRONT * .006))

    def paint(cv):
        cv.shade(1 - .10 * cv.at("skirt") * np.clip(cv.noise(40, 3, 3), 0, 1))

    return out, paint


thing("mask_diving", "Diving mask", "eyewear", "diving scuba snorkel diver underwater sea frogman", moves="rigid", bone="head", gap=.0010, opt=dict(lod={2: 6000, 3: 2000, 4: 700}))(dive_mask)


# ---------------------------------------------------------------- fins of a diver
def fins(color="#d8a81f", black="#1b1d20"):
    a, b = J["left_foot"].astype(float), J["left_toe_base"].astype(float)
    f = geom.normalize(V3(b[0] - a[0], 0, b[2] - a[2]))
    r = np.cross(UP, f)  # towards the outer side
    B = np.asarray(FOOT, float)
    B = B[(B[:, 0] > .05) & (B[:, 1] < .12) & (np.abs(B[:, 2] - .03) < .20)]
    o = V3(a[0], 0, a[2])
    s, x, y = (B - o) @ f, (B - o) @ r, B[:, 1]
    toe, heel, floor = s.max(), s.min(), y.min()
    st = np.linspace(.045, toe + .006, 26)  # the foot pocket: from the instep over the toes
    lo, hi, top = (np.array([fn(v[np.abs(s - k) < .011]) for k in np.minimum(st, toe - .012)]) for fn, v in ((np.min, x), (np.max, x), (np.max, y)))
    lo, hi, top = (gaussian_filter1d(v, 1.6, mode="nearest") for v in (lo, hi, top))
    end = np.sqrt(np.clip(1 - ease(st, toe - .030, toe + .012) * .55, .1, 1))
    wide, high = (hi - lo) / 2 * end + .0062, (top - floor) / 2 * end + .0050
    C = o + f * st[:, None] + r * ((lo + hi) / 2)[:, None] + UP * (floor + high - .0045)[:, None]
    rub = dict(fabric="rubber", color=black, area=2)
    out = [tube(C, oval(2, 2, 52, 3.2), UP, scale=np.stack([wide, high], 1), name="pocket", **rub)]
    q = np.linspace(-.055, .360, 46)  # the blade, from under the toes to its broad end
    m = o + f * toe + r * float((lo + hi)[-6:].mean() / 2)
    w = np.interp(q, [-.055, 0, .06, .20, .33, .360], [.046, .052, .066, .096, .108, .100])
    h = np.interp(q, [-.055, 0, .10, .360], [.0060, .0060, .0036, .0020])
    rise = floor + .0045 + .010 * ease(q, .02, .36) ** 1.3
    L = m + f * q[:, None] + UP * rise[:, None]
    out.append(tube(L, oval(2, 2, 56, 7), UP, scale=np.stack([w, h], 1), name="blade", fabric="plastic", color=color, area=1))
    for k in (-1, 1):  # rails at the edges, ribs on the blade
        E = L + r * (k * w)[:, None] + UP * .0035
        out.append(tube(E[2:-1], oval(.0100, .0160, 18, 2.4), UP, scale=np.interp(q[2:-1], [-.05, .0, .33, .36], [.5, 1, .55, .35])[:, None] * np.ones(2), name="rail", **rub))
        E = L[6:-9] + r * (k * w * .36)[6:-9, None] + UP * h[6:-9, None]
        out.append(tube(E, oval(.0070, .0080, 14), UP, scale=np.interp(q[6:-9], [0, .24], [1, .4])[:, None] * np.ones(2), name="rib", fabric="plastic", color=color, area=1))
    t = np.linspace(0, np.pi, 34)  # the strap round the heel
    half, y0 = float((hi - lo)[:3].mean() / 2) + .004, floor + .052
    side = float((lo + hi)[:3].mean() / 2)
    back = -heel + .004
    P = o + f * (.058 - (back + .058) * np.sin(t) ** .8)[:, None] + r * (side + np.cos(t) * np.interp(np.sin(t), [0, .5, 1], [half, half * .96, half * .80]))[:, None] + UP * (y0 + .006 * np.sin(t))[:, None]
    out.append(tube(P, oval(.0042, .0200, 14, 4), UP, name="strap", **rub))
    for k in (0, -1):
        out.append(ball(P[k], .0135, 18, 12, name="buckle", squash=(.5, 1, 1), fabric="plastic", color=black, area=2))

    def paint(cv):
        b_, p_ = cv.at("blade"), cv.at("pocket", "strap", "rail")
        s_, x_ = (cv.P - m) @ f, np.abs(cv.P - m @ np.eye(3)) @ np.abs(r)
        cv.groove(np.abs(np.abs((cv.P - m) @ r) - .020) - .004, b_ * (s_ > .05) * (s_ < .33), .0010, .0012, .30)
        cv.H += .0007 * (np.sin(s_ * 520) > .2) * cv.at("pocket") * (s_ > -.030)
        cv.shade(1 - .10 * np.clip(cv.noise(18, 3, 5), 0, 1) * (b_ + p_))
        cv.worn(b_, .10, 26)

    return out, paint


FOOT = next(np.asarray(getattr(BODY, n)) for n in ("V", "verts", "vertices", "v") if hasattr(BODY, n))
thing("fins_diving", "Diving fins", "shoes", "diving fins flippers scuba snorkel diver underwater sea frogman swim", moves="parts", gap=.0015, sole=.008, heel=0.0, opt=dict(mirror=True, lod={2: 6000, 3: 2000, 4: 700}))(fins)
