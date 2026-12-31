"""Things people typed and did not get: fur hat with ear flaps, sack mask, monocle, braces. Build them with outfit_things.py."""
from scipy.ndimage import gaussian_filter1d

from outfit_jewellery import YC, _shape, _z, bend, rim
from outfit_things import *  # noqa: F403
from hm import noise

from outfit_things import FRONT, LEFT, UP, ball, band, basis, cap, cut, dataclasses, disc, geom, grid, head_band, links, loft, np, old_metal, oval, plate, ribbon, shell, smooth_curve, solid, taut, thing, tube  # noqa: E501

V3 = lambda *a: np.array(a, float)
turn = lambda a: (a + np.pi) % (2 * np.pi) - np.pi
HD = dict(slot="head", moves="rigid", bone="head", gap=.0015)


# ---------------------------------------------------------------- fur hat with tied-up ear flaps
def ushanka(cloth="#3d4036", fur="#5d4a3b"):
    a, B = head_band(1.654, 1.602, .0065)
    c = B.mean(0)
    out = geom.normalize((B - c) * [1, 0, 1])
    P = loft(B, [(1, 0), (1.03, .030), (1.045, .064), (1.01, .092), (.82, .109), (.45, .117), (0, .119)], 28, lean=.004, tilt=.7)
    crown = disc(P, [(0, 15, "strip"), (15, 27, "flat")], name="crown", fabric="coat_wool", color=cloth, area=1)
    parts = list(shell(crown, .0030, 2))
    # the roll of fur: a flap in front, one at each side, one behind, with a crease between them
    t = np.abs(turn(a))
    gap = np.maximum(np.exp(-((t - .86) / .055) ** 2), np.exp(-((t - 2.30) / .055) ** 2))
    thick = gaussian_filter1d(.031 * (1 - .50 * gap) * (1 + .06 * np.sin(5 * a + 1)), .6, mode="wrap")
    high = (.090 - .012 * (1 - np.cos(t)) / 2) * (1 - .10 * gap)
    C = B + UP * (high * .5 - .006)[:, None] + out * (.0035 + thick * .46)[:, None]
    n = 420
    e = np.linspace(0, len(a), n, endpoint=False)
    fine = lambda A: np.stack([np.interp(e, np.arange(len(a) + 1), np.r_[A[:, j], A[0, j]]) for j in range(A.shape[1])], 1)
    p = tube(fine(C), oval(1, 1, 60, 2.7), UP, closed=True, scale=fine(np.c_[thick, high]), name="fur", fabric="fur_short", color=fur, area=2)
    # tufts: the hair lies in bundles that point down and outwards, so the outline is never smooth
    V, N = p.V, geom.vertex_normals(p.V, p.F)
    ang = np.arctan2(V[:, 0] - c[0], V[:, 2] - c[2])
    q = np.stack([np.sin(ang) * 21, V[:, 1] * 38, np.cos(ang) * 21], 1)
    tuft = np.abs(noise.fbm(q.astype(np.float64), 1.0, 3, seed=4)) * 1.6
    small = noise.fbm((q * [3.1, 2.0, 3.1]).astype(np.float64), 1.0, 3, seed=9)
    X = p.X.copy()
    X[:, :3] += N * (.0052 * (tuft - .35) + .0030 * small)[:, None] - UP * (.0045 * np.clip(tuft, 0, 1))[:, None] * (np.abs(N[:, 1:2]) < .8)
    parts.append(dataclasses.replace(p, X=X))
    top = P[:, -1].mean(0) + UP * .0012
    for s in (-1, 1):  # the cord that holds the flaps, tied on top
        q = smooth_curve([top, top + V3(s * .015, .0035, .011), top + V3(s * .034, .0010, .005), top + V3(s * .030, .0008, -.009), top + V3(s * .011, .0030, -.007), top], 44)
        parts.append(tube(q, oval(.0046, .0018, 8, 2.6), UP, name="cord", fabric="webbing", color="#1d1b19", area=0))
        q = smooth_curve([top, top + V3(s * .020, .0010, .020), P[int(len(a) * (.25 if s > 0 else .75)), 18] + UP * .0015, P[int(len(a) * (.25 if s > 0 else .75)), 13] + out[int(len(a) * (.25 if s > 0 else .75))] * .002], 50)
        parts.append(tube(q, oval(.0040, .0016, 8, 2.6), UP, name="cord", fabric="webbing", color="#1d1b19", area=0))
    parts.append(ball(top + UP * .0016, 1, 14, 8, name="cord", squash=(.0058, .0032, .0058), fabric="webbing", color="#1d1b19", area=0))

    def paint(cv):
        m = cv.at("crown")
        x, z = cv.P[..., 0], cv.P[..., 2] - c[2]
        for v in (np.arctan2(x, z), ):  # four seams over the crown
            for k in (0, .5 * np.pi, np.pi, -.5 * np.pi):
                f = np.sin(v - k) * np.hypot(x, z)
                cv.groove(np.where(np.cos(v - k) > 0, f, 1), m, .0009, .0009, .30)
        cv.shade(1 - .10 * np.clip(cv.noise(40, 3, 2), 0, 1) * m)
        g, v = cv.at("fur"), np.arctan2(x, z)
        s = np.stack([np.sin(v) * 60, cv.P[..., 1] * 11 + .6 * cv.noise(30, 2, 3), np.cos(v) * 60], -1)  # strands and locks run downwards
        lock, hair_ = cv.noise(1, 4, 11, s * .55), cv.noise(1, 4, 12, s * 3.2)
        cv.shade(1 + g * (.42 * lock + .30 * hair_))
        cv.H += g * (.0030 * lock + .0011 * hair_)

    return parts, paint


thing("hat_ushanka", "Fur hat with ear flaps", tags="ushanka fur hat trapper russian winter snow arctic soviet cossack siberia ear flaps warm", hair="tuck", **HD)(ushanka)


# ---------------------------------------------------------------- sack over the head
def sack(color="#a58c62", rope="#8b7448"):
    H, S = solid("head"), solid("bust")
    n, top = 132, float(H.hit(V3(0, 1.62, .02), UP, .25)[1])
    ring = lambda v, off, z=.020: taut(H, (0, v, z), UP, .0010, off, n, 3, blur=2.2)[0][:, 1]
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    y1, rows = top - .052, []
    for v in np.linspace(1.474, y1, 40):
        rows.append(ring(v, .0150 + .0065 * np.exp(-((v - 1.530) / .034) ** 2)))
    # below the cord it opens again like a frill
    neck, low = rows[0], []
    for i, d in enumerate((.040, .032, .024, .016, .008)):
        c = neck.mean(0) * [1, 0, 1]
        q = neck * [1, 0, 1]
        q = c + (q - c) * (1 + 4.2 * d) + UP * (1.474 - d)
        for _ in range(3):
            q = np.where((S.val(q) < .007)[:, None], S.snap(q, .007, 4), q)
        low.append(q)
    base, zc = rows[-1], rows[-1][:, 2].mean()
    x = np.abs(base[:, 0]) / np.abs(base[:, 0]).max()
    up = []
    for s in np.linspace(0, 1, 15)[1:]:  # front and back come together in the seam, its two ends stand up a little
        q = base.copy()
        q[:, 2] = zc + (base[:, 2] - zc) * (1 - .985 * s ** 2.3)
        q[:, 0] *= 1 + .03 * s ** 2 * x
        q[:, 1] = y1 + .078 * s - .016 * s ** 2 * x ** 5 + .0030 * s ** 3 * np.cos(base[:, 0] * 70 + 1)
        up.append(q)
    P = np.stack(low + rows + up, 1)
    m = P.shape[1]
    # the cloth is gathered at the cord and hangs in soft folds
    k = np.exp(-((np.arange(m) - 5) / 5.0) ** 2)
    c = P.mean(0, keepdims=True)
    d = geom.normalize((P - c) * [1, 0, 1])
    fold = np.sin(15 * a + .8 * np.sin(3 * a))[:, None] * k * .0042 + (np.sin(4 * a + 1.3)[:, None] * np.sin(np.arange(m) / 6.0 + a[:, None] * 2) * .0022) * (1 - k)
    P = P + d * np.maximum(fold, -.0045)[..., None]
    P[..., 2] += .0085 * np.exp(-((P[..., 1] - 1.528) / .030) ** 2) * np.clip((P[..., 2] - .06) / .05, 0, 1)  # room for the lips of every face
    p = grid(P, loop=True, name="sack", fabric="burlap", color=color, area=1).outward()
    rnd = lambda V: .10 * np.sin(V[:, 0] * 900 + V[:, 1] * 400) + .07 * np.sin(V[:, 1] * 1500 + 2)
    eye = lambda X, Y: np.hypot((np.abs(X) - .0325) / .0215, (Y - YC) / .0150 + .22 * (np.abs(X) - .0325) / .0215)
    V = p.V
    p = cut(p, np.where(V[:, 2] > .06, (eye(V[:, 0], V[:, 1]) - 1 + rnd(V)) * .018, 1.0), "+")
    parts = list(shell(p, .0017, 2))
    C = gaussian_filter1d(ring(1.474, .0170), 2, axis=0, mode="wrap")
    L = np.linalg.norm(np.roll(C, -1, 0) - C, axis=1).sum()
    C = smooth_curve(C, 300, True)
    N = geom.normalize((C - C.mean(0)) * [1, 0, 1])
    w = 2 * np.pi * round(L / .026) * np.arange(300) / 300
    j = 3
    for i in range(j):  # rope of three strands, twice around
        for dy in (0, .0135):
            f = w + 2 * np.pi * i / j
            parts.append(tube(C + UP * (dy - .006) + .0033 * (np.cos(f)[:, None] * N + np.sin(f)[:, None] * UP), oval(.0066, .0066, 7), UP, closed=True, name="rope", fabric="burlap", color=rope, area=2))
    z = C[np.argmax(C[:, 2])]
    for s, l in ((-1, .080), (1, .062)):
        q = smooth_curve([z + V3(0, .002, .006), z + V3(s * .010, -.010, .013), z + V3(s * .016, -.035, .016), z + V3(s * .019, -l, .020)], 90)
        T = geom.normalize(np.gradient(q, axis=0))
        A = geom.normalize(np.cross(T, FRONT))
        E = np.cross(T, A)
        for i in range(j):
            f = np.linspace(0, 2 * np.pi * l / .026, 90) + 2 * np.pi * i / j
            parts.append(tube(q + .0030 * (np.cos(f)[:, None] * A + np.sin(f)[:, None] * E), oval(.0060, .0060, 7), FRONT, name="rope", fabric="burlap", color=rope, area=2))
    parts.append(ball(z + V3(0, .001, .007), 1, 16, 10, name="rope", squash=(.0125, .0110, .0085), fabric="burlap", color=rope, area=2))

    def paint(cv):
        s = cv.at("sack") & (cv.P[..., 2] > .03)
        X, Y = cv.P[..., 0], cv.P[..., 1]
        e = (eye(X, Y) - 1) * .018
        cv.shade(1 - .42 * np.exp(-(np.clip(e, 0, None) / .0045) ** 2) * s)
        ym = 1.5265 + .010 * (X / .034) ** 2 + .0016 * np.sin(X * 260)
        lip = s & (np.abs(X) < .036)
        cv.groove(np.where(lip, Y - ym, 1), lip, .0011, .0012, .55)
        for i, q in enumerate(np.linspace(-.032, .032, 8)):  # coarse stitches that hold the mouth shut
            f = np.abs(X - q - .10 * (Y - ym) * (1 if i % 2 else -1)) - .0011
            on = s & (f < 0) & (np.abs(Y - ym) < .0088 + .0014 * np.sin(i * 2.1))
            cv.fill(on, "#231c17")
            cv.H += .0010 * on
        n1 = cv.noise(14, 4, 7)
        cv.shade(1 - .22 * np.clip(n1, 0, 1) * cv.at("sack"))
        cv.shade(1 - .28 * np.clip((1.505 - Y) / .05, 0, 1) * cv.at("sack"))

    return parts, paint


thing("mask_sack", "Sack mask with a rope", "mask", "sack mask burlap hessian scarecrow horror slasher killer executioner cult hood halloween creepy", moves="rigid", bone="head", gap=.002, hair="hide")(sack)


# ---------------------------------------------------------------- monocle
def monocle(metal="#c9a24a", lens="#eef3f5", cord="#17161a"):
    L = _shape("round") * .98
    L = L + [.0325, 0]
    mk = dict(fabric="polished_gold", color=metal, area=1)
    parts = [bend(rim(L, .0019, .0034, 2.4, name="rim", **mk)), bend(rim(L * [1, 1] + 0, .0009, .0050, 2.2, name="rim", **mk))]
    parts.append(bend(cap(np.c_[L, 0 * L[:, 0]], 9, .0016, (0, 0, 1), name="lens", fabric="glass", color=lens, area=2, opacity=.10)))
    g = L[(L[:, 1] < -.012) & (np.abs(L[:, 0] - .0325) < .013)]
    g = g[np.argsort(g[:, 0])]  # the gallery that rests on the cheek
    parts.append(bend(tube(np.c_[g * [1, 1] - [0, .0004], np.full(len(g), -.0030)], oval(.0016, .0034, 8, 2.4), FRONT, name="rim", **mk)))
    i = int(np.argmin(np.hypot(L[:, 0] - .0325 - .0170, L[:, 1] + .0150)))
    p = V3(L[i, 0] + .0016, YC + L[i, 1] - .0016, _z(L[i, 0], YC + L[i, 1]))
    r = np.linspace(0, 2 * np.pi, 20, endpoint=False)
    parts.append(tube(p + np.stack([.0022 * np.cos(r), .0022 * np.sin(r), 0 * r], 1), oval(.0008, .0008, 6), FRONT, closed=True, name="ring", **mk))
    B = solid("bust")
    q = smooth_curve([p + V3(.0010, -.0018, 0), p + V3(.0075, -.020, -.004), p + V3(.0125, -.045, -.016), V3(.066, 1.497, .078), V3(.066, 1.462, .040)], 90)
    for _ in range(4):
        q = np.where((B.val(q) < .0022)[:, None], B.snap(q, .0022, 3), q)
        q[1:-1] = .25 * q[:-2] + .5 * q[1:-1] + .25 * q[2:]
    parts.append(links(q, B.normal(q), .0042, .0028, .00062, closed=False, name="chain", **mk))

    def paint(cv):
        old_metal(cv, cv.at("rim", "ring", "chain"), .15, 4)

    return parts, paint


thing("glasses_monocle", "Monocle on a chain", "eyewear", "monocle gentleman victorian aristocrat steampunk villain banker detective professor old fashioned", moves="rigid", bone="head", gap=.0002, see_through=True, push=False)(monocle)


# ---------------------------------------------------------------- braces
def braces(color="#7c2226", tab="#2a1a12", metal="#c3c6ca"):
    S = solid("torso")
    k = dict(fabric="webbing", color=color, area=1)
    parts, front = [], S.hit(V3(0, 1.0, .02), FRONT, .3)[2]
    for s in (1, -1):
        zf = lambda x, y: float(S.hit(V3(x, y, .02), FRONT, .3)[2])
        zb = lambda x, y: float(S.hit(V3(x, y, .0), -FRONT, .3)[2])
        pts = [V3(s * x, y, zf(s * x, y)) for x, y in ((.076, .978), (.079, 1.08), (.084, 1.20), (.090, 1.32), (.094, 1.395))]
        pts += [V3(s * .096, 1.450, .004)] + [V3(s * x, y, zb(s * x, y)) for x, y in ((.088, 1.39), (.068, 1.31), (.040, 1.21), (.014, 1.125))]
        P, N = ribbon(S, pts, .032, .0045, 170, 7, rounds=6)
        for A in range(3):
            P = gaussian_filter1d(P, 2.0, axis=0, mode="nearest")
            P = np.where((S.val(P) < .0035)[..., None], S.snap(P, .0035, 3), P)
        parts.append(band(P, N, .0017, name="strap", **k))
        i = 26  # the slide that sets the length
        c, n = P[i, 3], N[i, 3]
        T = geom.normalize(P[i + 4, 3] - P[i - 4, 3])
        M = np.stack([geom.normalize(np.cross(T, n)), T, n], 1)
        o = np.c_[oval(.038, .024, 40, 5), np.zeros(40)]
        parts.append(tube(o, oval(.0032, .0022, 8, 2.6), FRONT, closed=True, name="slide", fabric="steel", color=metal, area=2).moved(M, c + n * .0022))
        parts += clip(P[3, 3], N[3, 3], geom.normalize(P[8, 3] - P[2, 3]), tab, metal)
    c = V3(0, 1.112, zb(0, 1.112) - .0060)
    y = [1.128, 1.09, 1.04, .978]
    P, N = ribbon(S, [V3(0, v, zb(0, v)) for v in y], .034, .0045, 60, 7, rounds=6)
    parts.append(band(P, N, .0017, name="strap", **k))
    parts += clip(P[-4, 3], N[-4, 3], geom.normalize(P[-9, 3] - P[-3, 3]), tab, metal)
    n = geom.normalize(N[0, 3])
    X = geom.normalize(np.cross(UP, n))
    out = np.array([[-.030, .026], [.030, .026], [.022, -.006], [.017, -.030], [-.017, -.030], [-.022, -.006]])
    parts.append(plate(np.concatenate([np.linspace(out[i], out[(i + 1) % 6], 6)[:-1] for i in range(6)]), .0030, name="patch", fabric="leather_grain", color=tab, area=3).moved(np.stack([X, np.cross(n, X), n], 1), c + n * .0008))

    def paint(cv):
        old_metal(cv, cv.at("slide", "clip"), .18, 4)

    return parts, paint


def clip(p, n, t, tab, metal):
    """Leather tab and metal clip at the end of a brace. t: direction up the strap."""
    x = geom.normalize(np.cross(t, n))
    M = np.stack([x, np.cross(n, x), n], 1)
    o = lambda w, h, q: oval(w, h, 40, q)
    return [plate(o(.028, .034, 5), .0032, name="patch", fabric="leather_grain", color=tab, area=3).moved(M, p + n * .0020 - t * .004), plate(o(.024, .022, 6), .0036, name="clip", fabric="steel", color=metal, area=2).moved(M, p + n * .0030 - t * .024)]


thing("braces", "Braces with metal clips", "belt", "braces suspenders retro twenties thirties worker farmer mobster barber hipster office gangster", moves="cloth", gap=.002, thickness=.002, see_through=True, layer=36)(braces)


# ---------------------------------------------------------------- square cap of graduates
def mortarboard(color="#17171b", gold="#c39a3c"):
    a, B = head_band(1.652, 1.606, .0040)
    P = loft(B, [(1, 0), (1.012, .018), (1.0, .040), (.90, .060), (.60, .071), (0, .074)], 24, lean=.002, tilt=.55)
    parts = list(shell(disc(P, [(0, 14, "strip"), (14, 23, "flat")], name="crown", fabric="twill", color=color, area=1), .0022, 2))
    c = P[:, -1].mean(0) + UP * .0010
    u, w = geom.normalize(V3(1, 0, 1)), geom.normalize(V3(1, 0, -1))
    s = np.linspace(-1, 1, 25)
    X = c + s[:, None, None] * .118 * u + s[None, :, None] * .118 * w - UP * (.0045 * np.abs(s[:, None] * s[None]) ** 1.5)[..., None]
    X += geom.normalize(V3(0, -.10, 1)) * 0 + UP * (-.10 * (X[..., 2] - c[2]))[..., None]  # a little lower in front
    b = grid(X, name="board", fabric="twill", color=color, area=1)
    b = b if geom.vertex_normals(b.V, b.F)[:, 1].mean() > 0 else b.flipped()
    parts += list(shell(b, .0036, 3))
    top = c + UP * .0008
    parts.append(ball(top, 1, 18, 9, name="button", squash=(.0085, .0050, .0085), fabric="twill", color=color, area=1))
    e = c + u * .118 - UP * .10 * (c + u * .118 - c)[2]
    q = smooth_curve([top + UP * .0040, c + u * .05 + UP * .0010 - UP * .0035, e + UP * .0020, e + u * .0045 - UP * .0045, e + u * .0050 - UP * .034], 60)
    k = dict(fabric="satin", color=gold, area=2)
    parts.append(tube(q, oval(.0034, .0034, 10), UP, name="cord", **k))
    parts.append(ball(q[-1], 1, 16, 9, name="knot", squash=(.0062, .0070, .0062), **k))
    y = np.linspace(0, 1, 16)
    C = q[-1] - UP * (.004 + .088 * y)[:, None]
    parts.append(tube(C, oval(1, 1, 36), FRONT, scale=np.interp(y, [0, .08, .16, .5, 1], [.010, .0125, .0110, .0165, .0205]), name="tassel", **k))

    def paint(cv):
        g = cv.at("tassel")
        v = np.arctan2(cv.P[..., 0] - q[-1][0], cv.P[..., 2] - q[-1][2])
        cv.groove(np.abs((v / (2 * np.pi) * 30) % 1 - .5) * .0032, g, .0007, .0006, .45)
        cv.shade(1 - .30 * g * (cv.P[..., 1] > q[-1][1] - .012) * (cv.P[..., 1] < q[-1][1] - .007))
        d = np.abs(cv.P - c)
        m = cv.at("board")
        cv.groove(np.minimum(.118 - np.abs((cv.P - c) @ u), .118 - np.abs((cv.P - c) @ w)) - .006, m, .0008, .0006, .30)

    return parts, paint


thing("hat_mortarboard", "Graduation cap with tassel", tags="mortarboard graduation cap graduate square academic student university college scholar professor tassel ceremony", hair="tuck", **HD)(mortarboard)


# ---------------------------------------------------------------- cap of a jester
def jester(red="#8c1f2a", gold="#c79a2f"):
    a, B = head_band(1.650, 1.590, .0055)
    c = B.mean(0)
    P = loft(B, [(1, 0), (1.03, .030), (1.02, .060), (.86, .086), (.5, .100), (0, .104)], 24, lean=.003, tilt=.6)
    parts = list(shell(disc(P, [(0, 14, "strip"), (14, 23, "flat")], name="crown", fabric="felt", color=red, area=1), .0026, 2))
    y = c[1]
    ways = [("horn_l", gold, 2, [(.012, .050, .0), (.060, .098, .0), (.118, .128, .004), (.172, .108, .010), (.206, .048, .014)]),
            ("horn_r", red, 1, [(-.012, .050, .0), (-.060, .098, .0), (-.118, .128, .004), (-.172, .108, .010), (-.206, .048, .014)]),
            ("horn_b", gold, 2, [(.0, .050, -.010), (.0, .100, -.060), (.004, .122, -.116), (.008, .096, -.166), (.010, .034, -.192)])]
    for name, col, area, w in ways:
        C = smooth_curve([V3(x, y + h, c[2] + z) for x, h, z in w], 64)
        s = np.linspace(0, 1, 64)
        wide = np.interp(s, [0, .25, .6, .92, 1], [.118, .106, .066, .024, .012]) * (1 + .035 * np.sin(s * 34) * np.clip(s * 3, 0, 1) * (1 - s))
        parts.append(tube(C, oval(1, 1, 40), FRONT if name != "horn_b" else LEFT, scale=np.stack([wide, wide * .92], 1), name=name, fabric="felt", color=col, area=area))
        parts.append(ball(C[-1] - UP * .009, .0125, 20, 12, name="bell", fabric="brass", color="#c9a24a", area=3))
    parts.append(band(np.stack([B - UP * .009, B, B + UP * .009], 1), np.repeat(geom.normalize((B - c) * [1, 0, 1])[:, None], 3, 1), .0045, loop=True, name="rim", fabric="felt", color=gold, area=2))

    def paint(cv):
        m = cv.at("crown")
        cv.fill(m & (cv.P[..., 0] > 0), gold, 2)
        cv.groove(np.abs(cv.P[..., 0]), m, .0009, .0009, .35)
        b = cv.at("bell")
        cv.shade(1 - .5 * b * np.exp(-((cv.P[..., 1] - np.floor(cv.P[..., 1] / .5) * .5) * 0 + 0) ** 2) * 0)
        old_metal(cv, b, .15, 4)

    return parts, paint


thing("hat_jester", "Jester cap with bells", tags="jester cap fool harlequin joker clown court carnival bells medieval", hair="tuck", **HD)(jester)


# ---------------------------------------------------------------- tutu
def tutu(color="#f1ecee", band_color="#f1ecee"):
    """A stiff short skirt of six ruffled layers that grow out of the leotard (a band of its own came through it in shreds). Every layer is one stiff piece that hangs on the hips, so arms and thighs do not bend it."""
    S, n = solid("torso"), 360
    ring = lambda y, off, m: np.stack([np.interp(np.arange(m) * n / m, np.arange(n + 1), np.r_[q, q[0]]) for q in taut(S, (0, y, .0), UP, .0010, off, n, 3, blur=3.0)[0][:, 1].T], 1)
    parts = []

    def layer(i, m, waves, rows, deep, **k):
        R0 = ring(.974 - .0035 * i, .0015, m)
        c = R0.mean(0)
        R0 = c + (R0 - c) * .80  # begins inside the body: on slim hips the stiff ring would stand off
        o = geom.normalize((R0 - c) * [1, 0, 1])
        o = gaussian_filter1d(o, m * .012, axis=0, mode="wrap")
        o = geom.normalize(o)
        t, down = np.arange(m) / m * 2 * np.pi, np.radians(9 + 10.5 * i)
        long, v = .284 - .014 * i, np.linspace(0, 1, rows)
        out = o * np.cos(down) - UP * np.sin(down)
        nrm = o * np.sin(down) + UP * np.cos(down)
        side = np.cross(UP, o)
        ph = waves * t + 1.7 * i + 1.6 * np.sin(3 * t + i) + 1.1 * np.sin(5 * t + 2 * i) + .6 * np.sin(13 * t + i)
        big = deep * (.70 + .22 * np.sin(4 * t + 1.3 * i) + .16 * np.sin(11 * t + 2.1 * i))
        A = big[:, None] * v[None] ** 1.35
        X = R0[:, None] + out[:, None] * (long * v)[None, :, None] - UP * (.045 * v ** 2)[None, :, None]
        X = X + nrm[:, None] * (A * np.sin(ph)[:, None])[..., None] + side[:, None] * (A * .45 * np.sin(2 * ph)[:, None])[..., None]
        g = grid(X, loop=True, name=f"layer{i}", region="tulle", fabric="poplin", color=color, area=1, **k)
        return g if (geom.vertex_normals(g.V, g.F) @ UP).mean() > 0 else g.flipped()

    for i in range(6):
        parts.append(layer(i, 480, (66, 63, 60, 57, 54, 51)[i], 8, .0085, keep=2))
    for j, i in enumerate((0, 1.4, 2.9, 4.4)):  # simple ones for the lower tiers
        parts.append(layer(i, 120, (27, 26, 25, 24)[j], 4, .0095, first=3, keep=3))
    for j, i in enumerate((0, 2.0, 4.2)):
        parts.append(layer(i, 60, (14, 13, 12)[j], 3, .010, first=4, keep=4))

    def paint(cv):
        q = cv.mask
        r = np.hypot(cv.P[..., 0], cv.P[..., 2])
        cv.shade(1 - .22 * q * np.clip((.24 - r) / .10, 0, 1))  # deeper between the layers
        for i in range(7):
            cv.H += .0004 * q * np.sin(r * 2 * np.pi / .0021 + i) * .15

    return parts, paint


thing("tutu", "Tutu", "bottom", "tutu ballerina ballet dancer dance skirt tulle performance stage swan princess fairy", moves="cloth", gap=.002, thickness=.0010, layer=34, stiff=["tulle"], see_through=True, cut="female", over_suit=True, with_={"one_piece": "leotard"})(tutu)


# ---------------------------------------------------------------- flat cap: low, wide, pulled forward over a short stiff peak
def flat_cap(cloth="tweed", color="#5b5348"):
    from outfit_headwear import visor

    a, B = head_band(1.654, 1.603, .0048)
    m = 28
    P = loft(B, [(1, 0), (1.030, .008), (1.075, .024), (1.085, .042), (1.00, .062), (.72, .080), (.36, .0875), (0, .0885)], m, lean=-.004, tilt=.8)
    f, j = np.clip(np.cos(a), 0, 1) ** 1.3, np.linspace(0, 1, m)
    w = np.exp(-((j - .30) / .20) ** 2)[None]
    P[..., 2] += .036 * f[:, None] * w
    P[..., 1] -= .012 * f[:, None] * w + .010 * f[:, None] * np.exp(-((j - .62) / .16) ** 2)[None]
    P[..., :3] += geom.normalize((P - B.mean(0)) * [1, 0, 1]) * (.0022 * np.sin(a * 7 + 1.1)[:, None] * w + .0016 * np.sin(a * 11)[:, None] * w)[..., None]
    k = dict(fabric=cloth, color=color, area=1)
    parts = list(shell(disc(P, [(0, 14, "strip"), (14, m - 1, "flat")], name="crown", **k), .0026, 2))
    parts += list(shell(visor(B + UP * .001, length=.052, half=1.02, drop=.20, bow=3.2, **k), .0042, 3))
    top = P[:, -1].mean(0)
    parts.append(lathe([(0, .0040), (.0045, .0036), (.0080, .0020), (.0090, 0), (.0080, -.0014)], 24, name="button", **k).moved(shift=top))

    def paint(cv):
        c, x = cv.at("crown"), cv.P
        for s in (-1, 1):  # seams from the front to the back
            cv.groove(np.abs(np.abs(x[..., 0]) - .034 - .10 * np.clip(x[..., 2] - .05, 0, 1)), c & (x[..., 1] > 1.690), .0010, .0011, .35)
        e = cv.at("peak")
        cv.stitch(np.abs(cv.col[..., 7] - .006) if cv.col.shape[-1] > 7 else np.ones(e.shape), e, "#3a352d", .0036, .0016, .0008, .0005) if False else None

    return parts, paint


thing("cap_flat", "Flat cap", tags="flat cap ivy worker 1930s twenties peaky newsboy shepherd country golf driver tweed", hair="tuck", **HD)(flat_cap)


# ---------------------------------------------------------------- mob cap: gathered crown, ribbon, frill
def mob_cap(color="#f1ede2", ribbon="#f1ede2"):
    n = 288
    a, B = head_band(1.672, 1.592, .0065, n=n)
    m = 30
    P = loft(B, [(1, 0), (1.12, .005), (1.27, .018), (1.33, .040), (1.23, .066), (.92, .087), (.46, .0975), (0, .099)], m, lean=.016, tilt=.8)
    c, j = B.mean(0), np.linspace(0, 1, m)
    o = geom.normalize((B - c) * [1, 0, 1])
    plain = P.copy()
    q = 38 * a + 2.2 * np.sin(5 * a) + 1.4 * np.sin(9 * a + 1)
    amp = np.interp(j, [0, .05, .14, .26, .42, .6, 1], [0, .0014, .0026, .0022, .0009, .0003, 0])[None] * (.75 + .35 * np.sin(6 * a + 2))[:, None]
    P[..., :3] += o[:, None] * (amp * np.sin(q)[:, None] + np.interp(j, [0, .35, .8, 1], [0, .0075, .003, 0])[None] * (np.sin(4 * a + .7) * .6 + np.sin(7 * a + 2) * .5)[:, None])[..., None]
    P[..., 1] += (np.interp(j, [0, .45, .8, 1], [0, .004, .005, 0])[None] * np.sin(3 * a + 1)[:, None] - np.interp(j, [0, .3, 1], [0, .012, .004])[None] * np.clip(-np.cos(a), 0, 1)[:, None])
    k = dict(fabric="linen", color=color, area=1)
    parts = list(shell(disc(P, [(0, 18, "strip"), (18, m - 1, "flat")], name="crown", keep=2, **k), .0008, 2))
    v = np.linspace(0, 1, 8)
    down = -.10 * UP + o  # the frill stands off the head and falls a little
    q2 = 40 * a + .9 * np.sin(4 * a + 2)
    long = .044 + .012 * np.clip(-np.cos(a), 0, 1)
    X = B[:, None] + (o * .72 - UP * .70)[:, None] * (long[:, None] * v[None])[..., None] + UP * .004
    flat = X.copy()
    X = X + (o * .70 + UP * .72)[:, None] * ((.0062 * v[None] ** .9) * np.sin(q2)[:, None])[..., None]
    f = np.clip(np.cos(a), 0, 1) ** 1.5  # over the brow it is turned up, off the eyes
    X, flat = (Y + UP * (.034 * f[:, None] * v[None])[..., None] + V3(0, 0, 1) * (.010 * f[:, None] * v[None])[..., None] for Y in (X, flat))
    out = lambda g: g if (geom.vertex_normals(g.V, g.F) * (g.V - c)).sum(1).mean() > 0 else g.flipped()
    parts += list(shell(out(grid(X, loop=True, name="frill", keep=2, **k)), .0007, 2))
    s, low = np.arange(0, n, 6), dict(first=3, keep=4)  # tiers 3 and 4: the shape without its gathers
    parts.append(out(disc(plain[s][:, [0, 3, 7, 12, 18, 24, m - 1]], [(0, 4, "strip"), (4, 6, "flat")], name="crown", **low, **k)))
    parts += list(shell(out(grid((flat + (o * .70 + UP * .72)[:, None] * ((.0062 * v[None]) * np.sin(12 * a)[:, None])[..., None])[s][:, [0, 4, 7]], loop=True, name="frill", **low, **k)), .0012, 0))
    w = np.stack([B + UP * h + o * .0012 for h in (-.0075, -.0025, .0025, .0075)], 1)
    parts.append(band(w + UP * .003, np.repeat(o[:, None], 4, 1), .0012, loop=True, name="ribbon", fabric="satin", color=ribbon, area=2, keep=2))

    def paint(cv):
        g = cv.at("frill") | cv.at("crown")
        cv.shade(1 - .10 * g * np.clip((1.640 - cv.P[..., 1]) / .04, 0, 1))

    return parts, paint


thing("mob_cap", "Mob cap with frill", tags="mob cap maid housemaid servant bonnet georgian colonial victorian cook dairy milkmaid grandmother nightcap history", hair="tuck", **HD)(mob_cap)


# ---------------------------------------------------------------- narrow band in the hair
def hairband(color="#1f2027"):
    P, N = taut(solid("head"), (0, 1.685, .040), (0, -.36, .93), .017, .0075, 240, 7, fwd=UP, blur=3.0)
    k = 82
    i = np.arange(-k, k + 1)
    parts = [band(P[i], N[i], np.interp(np.abs(i) / k, [0, .7, 1], [.0042, .0038, .0018]), name="hoop", fabric="satin", color=color, area=1)]
    return parts, lambda cv: None


thing("hairband", "Hair band (Alice band)", tags="hairband hair band alice band hoop headband fifties sixties retro maid preppy elegant", hair="tuck", **HD)(hairband)
