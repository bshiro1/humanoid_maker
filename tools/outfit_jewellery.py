"""Glasses, watches, rings, chains and earrings, modelled on the reference body. Build them with outfit_things.py."""
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, J, LEFT, UP, ball, basis, box, cap, dataclasses, evenly, gem, geom, grid, join, lathe, links, mirror, np, oval, plate, rounded, solid, skin, smooth_curve, stamp, taut, thing, tube, words  # noqa: E402

V3 = lambda *a: np.array(a, float)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))

# ---------------------------------------------------------------- glasses

YC, ZF = 1.5985, .1448  # middle of the lenses, front plane at the nose


def _z(x, y):
    return ZF - x * x / .56 + (y - YC) * .10


def bend(p):
    """Flat front (x, y, small z) onto the curved front plane."""
    X = p.X.copy()
    X[:, 1] += YC
    X[:, 2] += _z(X[:, 0], X[:, 1])
    return dataclasses.replace(p, X=X)


def _sup(w, h, p, n=112):
    return evenly(np.concatenate([oval(w, h, 400, p)] * 2)[:401], n, True)


def _pts(P, n=112):
    return smooth_curve(np.array(P, float) * 1e-3, n, True)


def _shape(kind):
    """Lens outline, u towards the temple, v up, counter-clockwise from the temple."""
    if kind == "round":
        return _sup(.0452, .0442, 2.05)
    if kind == "panto":
        L = _sup(.0470, .0425, 2.35)
        L[:, 0] *= 1 + 2.6 * L[:, 1]
        return L
    if kind == "rect":
        L = _sup(.0520, .0325, 4.2)
        L[:, 0] *= 1 + 1.6 * L[:, 1]
        return L
    if kind == "square":
        L = _sup(.0505, .0400, 3.9)
        L[:, 0] *= 1 + 3.1 * L[:, 1]
        L[:, 1] += .0016 * (L[:, 0] / .025) * (L[:, 1] > 0)
        return L
    if kind == "cat":
        L = _sup(.0520, .0375, 2.9)
        L[:, 0] *= 1 + 4.2 * L[:, 1]
        L[:, 1] += .0062 * np.clip(L[:, 0] / .026, 0, 1.3) ** 2 * (.35 + .65 * np.clip(L[:, 1] / .018, 0, 1))
        return L
    if kind == "brow":
        L = _sup(.0495, .0385, 3.3)
        L[:, 0] *= 1 + 3.2 * L[:, 1]
        return L
    return _pts([(27.2, 6), (23.5, 17.2), (10, 20.6), (-7, 20.4), (-18.6, 16.4), (-23.4, 6.5), (-20.6, -7.5), (-11, -20), (2.5, -26.2), (15.5, -22.5), (24, -10)][::1] and [(27.6, 4), (24.2, 16.4), (10, 20.6), (-7, 20.4), (-18.8, 15.8), (-22.8, 5), (-19.6, -8.5), (-9.5, -20.5), (3.5, -25.6), (16.4, -21.2), (24.6, -9.5)])


def rim(L, w, th, p=2.0, m=12, **k):
    """Rim around an outline: w wide (number or per point), th deep."""
    d = np.roll(L, -1, 0) - np.roll(L, 1, 0)
    n = geom.normalize(np.c_[d[:, 1], -d[:, 0], 0 * d[:, 0]])[:, :2]
    w = np.broadcast_to(np.asarray(w, float), (len(L),))
    return tube(np.c_[L + n * (w / 2 - .0005)[:, None], 0 * w], oval(1, 1, m, p), FRONT, closed=True, scale=np.c_[w, np.broadcast_to(th, w.shape)], **k)


def temple(x0, y0, xo, thick, high, name="arm", n=64, tip=True, **k):
    """Left arm: from the front corner back over the ear and down behind it."""
    P = [V3(x0, y0, _z(x0, y0)), V3(xo - .0022, y0, _z(xo, y0) - .0004), V3(xo + .0004, y0, _z(xo, y0) - .0065), V3(xo + .0014, y0 + (1.6065 - y0) * .2, .118), V3(.0757, 1.6062, .080), V3(.0800, 1.6066, .036)]
    if tip:
        P += [V3(.0797, 1.6036, .0225), V3(.0778, 1.5945, .0133), V3(.0750, 1.5815, .0086), V3(.0725, 1.5710, .0062)]
    C = smooth_curve(P, n)
    T = geom.normalize(np.gradient(C, axis=0))
    s = np.linspace(0, 1, n)
    f = lambda v: np.interp(s, np.linspace(0, 1, len(v)), v)
    return tube(C, oval(1, 1, 14, k.pop("p", 3.0)), geom.normalize(np.cross(np.broadcast_to(LEFT, T.shape), T)), scale=np.c_[f(thick), f(high)], name=name, **k), C


def pads(metal, wire_from=None, color="#a39b8a"):
    """Nose pads on their wires."""
    S = solid("face")
    c = S.hit(V3(0, 1.5868, .1342), LEFT, .04, 0.0)
    n = geom.normalize(S.normal(c) * [1, .6, 1])
    M = basis(n)
    p = ball(V3(0, 0, 0), 1, 14, 9, name="pad", squash=(.0030, .0058, .0010), fabric="gloss_plastic", color=color, area=3, opacity=.30).moved(M, c + n * .0019)
    out = [p]
    if wire_from is not None:
        a = np.asarray(wire_from, float)
        w = smooth_curve([a, a + [-.0008, -.0012, -.0036], c + n * .0065 + [.0012, .0004, -.0022], c + n * .0028], 18)
        out.append(tube(w, oval(.0009, .0009, 7), (.3, 1, .2), name="padwire", **metal))
    return out


def glasses(kind, frame="acetate", color="#17181b", lens="#eef3f5", dim=.10, metal=("gold", "#c8a45a"), dbl=.0185, tortoise=False, grad=0.0, bold=1.0):
    L = _shape(kind)
    W = np.ptp(L[:, 0])
    cx = dbl / 2 - L[:, 0].min()
    L = L + [cx, 0]
    mk = dict(fabric=metal[0], color=metal[1], area=3 if frame != "metal" else 1)
    ac = dict(fabric="gloss_plastic", color=color, area=1)
    v, u = L[:, 1], L[:, 0] - cx
    half = []
    xo = max(L[:, 0].max() + .0052, .0695)
    if frame == "metal":
        half.append(rim(L, .0014 * bold, .0021, 2.6, name="front", **mk))
        i = int(np.argmin(np.hypot(u - .024, v - .0105)))
        y0 = YC + v[i] * .72
        arm, C = temple(L[i, 0] - .0006, y0, xo, [.0012, .0014, .0011, .0011, .0012, .0013, .0013], [.0034, .0036, .0026, .0022, .0021, .0019, .0019], p=3.2, **mk)
        half.append(arm)
        q = C[-30:]
        T = geom.normalize(np.gradient(q, axis=0))
        half.append(tube(q, oval(1, 1, 14, 2.6), geom.normalize(np.cross(np.broadcast_to(LEFT, T.shape), T)), scale=np.c_[np.interp(np.linspace(0, 1, 30), [0, .06, .5, .9, 1], [.0020, .0028, .0031, .0036, .0026]), np.interp(np.linspace(0, 1, 30), [0, .06, .5, .9, 1], [.0028, .0038, .0044, .0062, .0042])], name="tip", fabric="gloss_plastic", color="#2b1a10", area=3))
        j = int(np.argmin(np.hypot(u + W * .5, v + .003)))
        half += pads(mk, (L[j, 0] - .0006, YC + L[j, 1], _z(L[j, 0], YC + L[j, 1]) - .0004))
        bars = [(.0052, .0024, 1.0)] if kind != "aviator" else [(.0020, .0010, 1.0), (.0148, .0004, 1.15)]
        for h, r, t in bars:
            a = int(np.argmin(np.where(u < 0, np.abs(v - h), 9)))
            q = smooth_curve([(-L[a, 0] - 0 * .001, h, 0), (-L[a, 0] * .5, h + r * .8, .0007), (0, h + r, .0010), (L[a, 0] * .5, h + r * .8, .0007), (L[a, 0], h, 0)], 21)
            half.append(("both", tube(q, oval(.0019 * t, .0017 * t, 10, 2.4), UP, name="front", **mk)))
    else:
        top, side = ease(v, -.004, .014), np.clip(u / (W / 2), -1, 1)
        w = (.0030 + .0017 * top + .0014 * top * ease(side, .2, 1)) * bold
        if frame == "brow":
            half.append(rim(L, .0013, .0019, 2.4, name="rim", **mk))
            i0 = np.nonzero(v > .0015)[0]
            i0 = i0[np.argsort((np.arctan2(v[i0], u[i0])))]
            q = L[i0]
            d = geom.normalize(np.c_[np.gradient(q, axis=0), np.zeros(len(q))])
            n = np.c_[d[:, 1], -d[:, 0]]
            s = np.linspace(0, 1, len(q))
            ww = np.interp(s, [0, .05, .3, .8, .96, 1], [.0050, .0062, .0064, .0052, .0044, .0026])
            half.append(tube(np.c_[q + n * (ww / 2 - .0004)[:, None], np.full(len(q), .0004)], oval(1, 1, 14, 3.0), FRONT, scale=np.c_[ww, np.full(len(q), .0040)], name="front", **ac))
        else:
            half.append(rim(L, w, .0040, 3.4, 16, name="front", **ac))
        i = int(np.argmin(np.hypot(u - W * .5, v - (.013 if kind == "cat" else .0098))))
        y0 = YC + min(v[i], .0125 if kind != "cat" else .0150)
        arm, C = temple(L[i, 0] - .0008, y0, xo, [.0040, .0043, .0036, .0031, .0032, .0038, .0036], np.array([.0088, .0088, .0076, .0056, .0054, .0066, .0070]) * bold, **ac)
        half.append(arm)
        if frame == "brow":
            j = int(np.argmin(np.hypot(u + W * .5, v + .003)))
            half += pads(mk, (L[j, 0] - .0005, YC + L[j, 1], _z(L[j, 0], YC + L[j, 1]) - .0004))
            a = int(np.argmin(np.where(u < 0, np.abs(v - .0075), 9)))
            half.append(("both", tube(smooth_curve([(-L[a, 0], .0075, 0), (0, .0100, .0010), (L[a, 0], .0075, 0)], 19), oval(.0020, .0024, 10, 2.4), UP, name="rim", **mk)))
        else:
            S = solid("face")
            c = S.hit(V3(0, 1.5880, .1352), LEFT, .04, 0.0)
            n = geom.normalize(S.normal(c))
            half.append(ball(V3(0, 0, 0), 1, 14, 9, name="front", squash=(.0034, .0066, .0021), **ac).moved(basis(n), c + n * .0021))
            a = int(np.argmin(np.where(u < 0, np.abs(v - .0066), 9)))
            x = L[a, 0] + .0008
            q = smooth_curve([(-x - .0022, .0052, -.0002), (-x * .62, .0068, .0004), (0, .0078, .0009), (x * .62, .0068, .0004), (x + .0022, .0052, -.0002)], 25)
            half.append(("both", tube(q, oval(1, 1, 16, 2.8), UP, scale=np.c_[np.full(25, .0040), np.interp(np.linspace(-1, 1, 25), [-1, -.6, 0, .6, 1], [.0105, .0068, .0056, .0068, .0105])], name="front", **ac)))
        for dy in (.0014, -.0014):  # rivets
            p = V3(xo + .0032, y0 + dy, .1265)
            half.append(lathe([(.0008, -.001), (.0008, .0004), (.0005, .0007), (0, .0008)], 10, name="rivet", **mk).moved(np.array([[0, 1, 0], [1, 0, 0], [0, 0, -1.0]]).T, p + [-.0009, 0, 0]))
    for dy in (-.0016, 0, .0016):  # hinge
        half.append(lathe([(0, -.0007), (.0011, -.0007), (.0011, .0007), (0, .0007)], 10, name="hinge", **mk).moved(shift=(xo - .0020, y0 + dy, _z(xo, y0) - .0082)))
    g = cap(np.c_[L, 0 * v], 9, .0017, (0, 0, 1), name="lens", fabric="glass", color=lens, area=2, opacity=dim)
    half.append(g)
    flat = {"front", "rim", "lens"}
    out = []
    for p in half:
        both = isinstance(p, tuple)
        p = p[1] if both else p
        if p.name in flat and not (p.name == "front" and p.X[:, 1].min() > 1):
            p = bend(p)
        out += [p] if both else [p, mirror(p)]

    def paint(c):
        a, m = c.at("front", "arm", "tip"), c.at("front", "arm", "rim")
        if tortoise:
            t = ease(c.noise(120, 4, 3) + .3 * c.noise(420, 2, 4), -.10, .16)[..., None]
            ac_ = c.at("front", "arm") if frame != "metal" else c.at("tip")
            C = np.array([.40, .165, .045]) * (1 - t) + np.array([.055, .022, .012]) * t
            c.C = np.where(ac_[..., None], C ** (1 / 1.9), c.C)
        jx = np.abs(c.P[..., 2] - (_z(xo, y0) - .0066))
        c.groove(jx, c.at("arm"), .00022, .0005, .75)
        if grad:
            y = np.clip((c.P[..., 1] - (YC - .018)) / .036, 0, 1)
            l_ = c.at("lens")
            light = 1 - (1 - grad) * 0 - grad * (1 - y)
            c.C = np.where(l_[..., None], 1 - (1 - c.C) * light[..., None], c.C)
            c.O = np.where(l_, c.O * (1 - .55 * grad * (1 - y)), c.O)
        c.worn(a, .03, 60)

    return out, paint


GL = dict(slot="eyewear", moves="rigid", bone="head", gap=.0002, see_through=True, push=False)
_t = lambda id, label, tags, **a: thing(id, label, tags=tags, args=a, **GL)(glasses)
_t("glasses_round", "Round wire glasses", "retro student writer intellectual", kind="round", frame="metal", dbl=.0205)
_t("glasses_rectangle", "Rectangular metal glasses", "office business", kind="rect", frame="metal", metal=("black_metal", "#2c2e33"), bold=1.25)
_t("glasses_square", "Square black glasses", "office nerd hipster", kind="square")
_t("glasses_cateye", "Cat-eye glasses", "retro fifties librarian", kind="cat", color="#5a1524", bold=.95)
_t("glasses_aviator", "Aviator glasses", "retro pilot seventies", kind="aviator", frame="metal", metal=("steel", "#c4c7cb"), dbl=.0165)
_t("glasses_browline", "Browline glasses", "retro fifties professor", kind="brow", frame="brow", color="#2a1710", tortoise=True)
_t("glasses_tortoise", "Tortoiseshell glasses", "office student", kind="panto", tortoise=True, dbl=.0195)
_t("sunglasses_square", "Square sunglasses", "summer cool agent", kind="square", lens="#3b3e42", dim=.90, bold=1.12)
_t("sunglasses_aviator", "Aviator sunglasses", "summer pilot police cool", kind="aviator", frame="metal", lens="#3a3a2c", dim=.88, dbl=.0165, grad=.35)
_t("sunglasses_round", "Round sunglasses", "summer retro sixties", kind="round", frame="metal", metal=("black_metal", "#24262a"), lens="#33363d", dim=.90, dbl=.0205)
_t("sunglasses_cateye", "Cat-eye sunglasses", "summer retro glamour", kind="cat", lens="#3a3034", dim=.88, bold=1.25, grad=.45)
_t("sunglasses_tortoise", "Tortoiseshell sunglasses", "summer holiday", kind="panto", tortoise=True, lens="#43392b", dim=.86, dbl=.0195, bold=1.15, grad=.3)


# ---------------------------------------------------------------- watches

def _wrist():
    d = geom.normalize(J["left_hand"] - J["left_elbow"]).astype(float)
    ac = (J["left_hand_index_1"] - J["left_hand_pinky_1"]).astype(float)
    z = geom.normalize(-np.cross(d, ac))
    return d, z, J["left_hand"].astype(float) - d * .026


def watch(style="steel", strap="#2c1a12", metal=("steel", "#c9ccd0"), dial="#10141c", face="round"):
    d, z, c = _wrist()
    y = np.cross(z, d)  # twelve o'clock
    wide = .0200 if face == "round" else .0215
    P, N = taut(solid("wrist"), c, d, wide, .0008, 220, 5, fwd=z, blur=5.0, tight=.9)
    mid = P[:, 2]
    z = geom.normalize(N[np.r_[-6:7]].mean((0, 1)))
    y = geom.normalize(np.cross(z, d))
    d = np.cross(y, z)
    R = .0192 if face == "round" else .0180
    M = np.stack([d, y, z], 1)  # x three o'clock, y twelve, z out
    T3 = np.stack([d, z, -y], 1)  # for lathes: x, axis, six o'clock
    top = mid[0] + z * .0052
    mk = dict(fabric=metal[0], color=metal[1], area=3)
    out = []
    ln = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(np.concatenate([mid, mid[:1]]), axis=0), axis=1))])
    tot, s = ln[-1], ln[:-1]
    near = np.minimum(s, tot - s)
    lift = .0036 * (1 - ease(near, R * .9, R * 1.9))
    if face == "round":
        out.append(lathe([(0, -.0046), (.0168, -.0046), (.0188, -.0034), (.0196, -.0010), (.0196, .0014), (.0190, .0026), (.0186, .0029), (.0182, .0039), (.0174, .0044), (.0166, .0042), (.0163, .0036), (.0160, .0026)], 72, name="case", **mk).moved(T3, top))
        out.append(dataclasses.replace(cap(np.c_[oval(.0321, .0321, 64), np.full(64, .0026)], 3, 0, (0, 0, 1), name="dial", fabric="plastic", color=dial, area=2)))
        out[-1] = _loc(out[-1]).moved(M, top)
        for w, l, h, a, nm in ((.0015, .0088, .0029, 305, "hand"), (.0011, .0129, .0032, 60, "hand"), (.00035, .0140, .0035, 200, "second")):
            a = np.radians(a)
            r = np.array([[np.cos(a), np.sin(a), 0], [-np.sin(a), np.cos(a), 0], [0, 0, 1]]).T
            q = plate(np.array([(-w / 2, -.0022), (w / 2, -.0022), (w / 2 * .8, l * .8), (0, l), (-w / 2 * .8, l * .8)]), .00022, name=nm, **(mk if nm == "hand" else dict(fabric="gloss_plastic", color="#c4402f", area=3)))
            out.append(q.moved(r.T @ np.eye(3) if False else r).moved(M, top + z * h))
        out.append(lathe([(0, .0030), (.0008, .0030), (.0008, .0038), (0, .0039)], 12, name="hand", **mk).moved(T3, top))
        out.append(cap(np.c_[oval(.0334, .0334, 64), np.full(64, .0042)], 5, .0005, (0, 0, 1), name="crystal", fabric="glass", color="#f3f7f9", area=2, opacity=.07).moved(M, top))
        out.append(lathe([(0, 0), (.0027, 0), (.0030, .0005), (.0030, .0030), (.0026, .0034), (0, .0034)], 24, name="crown", **mk).moved(np.stack([y, d, np.cross(y, d)], 1), top + d * .0194 - z * .0003))
        for sx in (-1, 1):
            for sy in (-1, 1):
                q = smooth_curve([(sx * .0102, sy * .0150, .0004), (sx * .0108, sy * .0196, -.0004), (sx * .0109, sy * .0232, -.0030)], 9)
                out.append(tube(q, oval(1, 1, 12, 3.4), (0, 0, 1), scale=np.c_[np.linspace(.0040, .0026, 9), np.linspace(.0054, .0032, 9)], name="lug", **mk).moved(M, top))
    else:
        out.append(box(.0360, .0420, .0098, .0098, 56, 6, .0004, name="case", **mk).moved(M, top + z * .0006))
        o = rounded(.0326, .0386, .0082, 56)
        out.append(_loc(cap(np.c_[o, np.full(len(o), .0000)], 4, .0007, (0, 0, 1), name="screen", fabric="gloss_plastic", color="#07080a", area=2)).moved(M, top + z * .0056))
        out.append(lathe([(0, 0), (.0030, 0), (.0033, .0006), (.0033, .0022), (.0028, .0027), (0, .0027)], 24, name="crown", **mk).moved(np.stack([y, d, np.cross(y, d)], 1), top + d * .0179 + y * .0085 + z * .001))
    arc = R * 1.10
    if style == "steel":
        L = .0056
        k = int((tot - 2 * arc) / L)
        at = arc + (np.arange(k) + .5) * (tot - 2 * arc) / k
        at3 = lambda A, x: np.stack([np.interp(x, np.r_[s, tot], np.r_[A[:, j], A[0, j]]) for j in range(3)], 1)
        C, B = at3(mid + N[:, 2] * lift[:, None], at), geom.normalize(at3(N[:, 2], at))
        T = geom.normalize(at3(mid + N[:, 2] * lift[:, None], at + .001) - at3(mid + N[:, 2] * lift[:, None], at - .001))
        X = geom.normalize(np.cross(T, B))
        Bz = np.cross(X, T)
        for x0, w_, h_, mat in ((-.0068, .0060, .0026, mk), (0, .0068, .0030, mk), (.0068, .0060, .0026, mk)):
            b = box(w_, L * .90, h_, .0009, 20, 2, 0, name="link_mid" if x0 == 0 else "link", **mat)
            Xs, Fs = [], []
            for i in range(k):
                Q = np.stack([X[i], T[i], Bz[i]], 1)
                Xs.append(np.c_[(b.V + [x0, 0, 0]) @ Q.T + C[i] + Bz[i] * .0014, b.X[:, 3:]]), Fs.append(b.F + i * len(b.X))
            out.append(dataclasses.replace(b, X=np.concatenate(Xs), F=np.concatenate(Fs), uvF=np.concatenate([b.uvF] * k)))
    else:
        keep = np.nonzero(near > arc - .001)[0]
        keep = keep[np.argsort(s[keep])]
        th = np.interp(near[keep], [arc, arc + .02, tot / 2], [.0036, .0024, .0020])
        taper = 1 - .16 * ease(near[keep], arc, tot * .42)
        Q = P[keep] + N[keep] * lift[keep][:, None, None]
        Q = Q[:, 2:3] + (Q - Q[:, 2:3]) * taper[:, None, None]
        out.append(band(Q, N[keep], th, name="strap", soft=.5, fabric="leather" if style == "leather" else "rubber", color=strap, area=1))
        i = int(np.argmin(np.abs(s[keep] - tot * .5)))  # buckle on the inside of the wrist
        n_, t_ = N[keep][i, 2], geom.normalize(Q[i + 1, 2] - Q[i - 1, 2])
        F_ = np.stack([t_, np.cross(n_, t_), n_], 1)
        if style == "leather":
            out += [tube(np.c_[rounded(.0118, .0215, .003, 36), np.zeros(36)], oval(.0019, .0016, 8), FRONT, closed=True, name="buckle", **mk).moved(F_, Q[i, 2] + n_ * .0032), tube(smooth_curve([(-.005, 0, .0004), (0, 0, .0012), (.0062, 0, .0008)], 8), oval(.0015, .0010, 8), FRONT, name="prong", **mk).moved(F_, Q[i, 2] + n_ * .0032)]
        for o_ in (.013, .021) if style == "leather" else (.016,):
            j = int(np.argmin(np.abs(s[keep] - tot * .5 - o_)))
            a = np.linspace(0, 1, 11)
            loop_ = []
            for r in range(j - 2, j + 3):
                r = min(max(r, 0), len(Q) - 1)
                bx = geom.normalize(Q[r, -1] - Q[r, 0])
                hw = np.linalg.norm(Q[r, -1] - Q[r, 0]) / 2 + .0012
                h = th[r] + .0012
                loop_.append(Q[r, 2] + bx * (np.sign(a - .5) * np.minimum(np.abs(a - .5) * 2.4, 1) * hw)[:, None] + N[r, 2] * (h * (1 - ease(np.abs(a - .5), .40, .5)))[:, None])
            q = grid(np.array(loop_), name="keeper", fabric="leather" if style == "leather" else "rubber", color=strap, area=1).outward(mid.mean(0))
            from outfit_model import shell

            out.append(shell(q, .0011, 2)[0])

    def paint(cv):
        m = cv.at("dial")
        if m.any():
            u, v = cv.col(0), cv.col(1)
            r, a = np.hypot(u, v), np.degrees(np.arctan2(u, v)) % 360
            near5 = np.abs((a + 15) % 30 - 15)
            near1 = np.abs((a + 3) % 6 - 3)
            big = m & (r > .0112) & (r < .0143) & (near5 / 57.3 * r < .00055)
            twelve = m & (r > .0112) & (r < .0143) & (np.abs((a + 180) % 360 - 180) / 57.3 * r < .0013) & (np.abs((a + 180) % 360 - 180) / 57.3 * r > .00035)
            cv.fill(m & (r > .0149) & (r < .0157) & (near1 / 57.3 * r < .00009), "#e8e8e4")
            cv.fill((big & ~(m & (np.abs((a + 180) % 360 - 180) < 14))) | twelve, "#f0eee6")
            cv.H += .0002 * (big | twelve)
            t = stamp(u, v - .0062, words("AUTOMATIC", 60, 4), .0068) * m
            cv.C += (np.array([.88, .88, .85]) - cv.C) * t[..., None]
            cv.shade(1 - .18 * m * ease(r, .006, .016))
        m = cv.at("screen")
        if m.any():
            u, v = cv.col(0), cv.col(1)
            t = stamp(u, v - .0045, words("10:42", 110, 9), .0235) * m
            cv.C += (np.array([.93, .97, 1.0]) - cv.C) * t[..., None]
            t = stamp(u, v + .0055, words("72 bpm", 70, 5), .0125) * m
            cv.C += (np.array([1.0, .33, .30]) - cv.C) * t[..., None]
            r = np.hypot(u + .0095, v + .0125)
            for i, col in enumerate(((.98, .22, .35), (.55, .95, .2), (.2, .85, .95))):
                a = (np.degrees(np.arctan2(u + .0095, v + .0125)) % 360) < (300, 235, 180)[i]
                cv.C = np.where((m & a & (np.abs(r - (.0040 - i * .0012)) < .00042))[..., None], np.array(col, np.float32), cv.C)
        m = cv.at("strap")
        if m.any():
            al, ac_, sd = cv.X[..., 3], cv.X[..., 4], cv.X[..., 5]
            hw = np.abs(ac_)
            if style == "leather":
                cv.stitch(hw - (wide / 2 * (1 - .16 * ease(np.minimum(al, al[m].max() - al), 0, tot * .3)) - .0022), m & (sd > .9), "#cdbb9c", .0022, .0009, .0005, .00025)
                cv.crease(m * .55, al, ac_, .00022, 260, 3, .10)
                cv.worn(m, .08, 60)
            else:
                cv.H += .0004 * np.clip(np.cos(al * 2 * np.pi / .0052), 0, 1) * m * (hw < .006)
            half_ = al[m].max() / 2
            z_ = np.zeros(cv.mask.shape, np.uint8)
            z_[(m & (sd > .5) & (np.hypot((al - half_ - .004) % .0062 - .0031, ac_) < .0007) & (al > half_) & (al < half_ + .034))] = 255
            cv.holes(z_, .0008)
        m = cv.at("link_mid")
        cv.shade(1 + .10 * m)
        cv.shade(1 + .05 * cv.at("link", "case") * cv.noise(np.array([30, 30, 30]) * 40, 2, 5))
        cv.H += .00025 * np.clip(np.cos(np.arctan2(cv.P[..., 1] - top[1], cv.P[..., 2] - top[2]) * 24), -1, 1) * cv.at("crown")

    return out, paint


def _loc(p):
    return dataclasses.replace(p, X=np.c_[p.X[:, :3], p.X[:, :3]])


from outfit_model import band  # noqa: E402

WT = dict(slot="watch", moves="rigid", bone="left_elbow", gap=.0004, see_through=True)
thing("watch_steel", "Steel wrist watch", tags="office business diver", **WT)(watch)
thing("watch_leather", "Watch with leather strap", tags="classic dress", args=dict(style="leather", strap="#4a2b1b", metal=("polished_gold", "#d3b06a"), dial="#efece2"), **WT)(watch)
thing("watch_smart", "Smart watch", tags="sport modern fitness", args=dict(style="rubber", strap="#1d1f23", metal=("black_metal", "#2a2c30"), face="square"), **WT)(watch)


# ---------------------------------------------------------------- rings

def _finger(name, t=.52):
    """Centre, axis, back-of-the-finger direction and radius for a ring."""
    S = solid(name)
    a, b = J[name + "_1"].astype(float), J[name + "_2"].astype(float)
    T = geom.normalize(b - a)
    side = name.split("_")[0]
    d = geom.normalize(J[side + "_hand"] - J[side + "_elbow"]).astype(float)
    ac = (J[side + "_hand_index_1"] - J[side + "_hand_pinky_1"]).astype(float) * (1 if side == "left" else -1)
    z = -np.cross(d, ac)
    z = geom.normalize(z - (z @ T) * T)
    c = a + (b - a) * t
    an = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    D = np.cos(an)[:, None] * z + np.sin(an)[:, None] * np.cross(T, z)
    P = S.hit(c, D, .02, 0.0)
    c = c + (P - c).mean(0)
    r = np.linalg.norm(P - c, axis=1)
    return c, T, z, float(.5 * r.mean() + .5 * np.percentile(r, 85))


def ring_band(name, w, th, t=.52, prof=2.6, n=72, wmul=None, thmul=None, part="ring", **k):
    c, T, z, r = _finger(name, t)
    a = np.arange(n) / n * 2 * np.pi
    s = np.cross(T, z)
    R = r + th / 2
    C = c + R * (np.cos(a)[:, None] * z + np.sin(a)[:, None] * s)
    f = lambda q: np.ones(n) if q is None else np.asarray(q(a))
    # the inside stays flat: thicker tops grow outwards
    grow = (f(thmul) - 1) * th / 2
    C += grow[:, None] * geom.normalize(C - c)
    p = tube(np.c_[C, a], oval(1, 1, 14, prof), T, closed=True, scale=np.c_[th * f(thmul), w * f(wmul)], name=part, **k)
    return p, c, T, z, r


def rings(kind):
    g = dict(fabric="polished_gold", color="#d8b265", area=1)
    s = dict(fabric="silver", color="#c9ccd1", area=1)
    out = []
    if kind == "band":
        out.append(ring_band("left_hand_ring", .0042, .0016, prof=3.2, **g)[0])
    elif kind == "solitaire":
        p, c, T, z, r = ring_band("left_hand_ring", .0019, .0016, **g)
        top = c + z * (r + .0040)
        out += [p, gem(top, .0032, z, 16, .75, name="stone", color="#f6fafc", area=2, up=T)]
        x, y = T, np.cross(z, T)
        for a in np.radians((45, 135, 225, 315)):
            e = np.cos(a) * x + np.sin(a) * y
            out.append(tube(smooth_curve([c + z * (r + .0008) + e * .0008, top - z * .0014 + e * .0024, top + z * .0002 + e * .0033, top + z * .0010 + e * .0028], 9), oval(.0007, .0007, 7), x, name="prong", **g))
    elif kind == "signet":
        flat = lambda a: 1 + 1.55 * np.exp(-((np.abs((a + np.pi) % (2 * np.pi) - np.pi)) / .62) ** 4)
        p, c, T, z, r = ring_band("left_hand_pinky", .0042, .0016, .50, 3.0, wmul=flat, thmul=lambda a: 1 + .55 * np.exp(-((np.abs((a + np.pi) % (2 * np.pi) - np.pi)) / .6) ** 4), **g)
        out.append(p)
        e = plate(oval(.0098, .0108, 40, 2.4), .0011, name="seal", **g)
        out.append(_loc(e).moved(np.stack([np.cross(T, z), T, z], 1) if np.linalg.det(np.stack([np.cross(T, z), T, z], 1)) > 0 else np.stack([-np.cross(T, z), T, z], 1), c + z * (r + .0024)))
    else:
        for i, (f, w, th, t, wv) in enumerate((("left_hand_index", .0026, .0014, .50, 0), ("left_hand_middle", .0062, .0018, .52, 1), ("left_hand_ring", .0020, .0013, .46, 0), ("left_hand_ring", .0018, .0013, .62, 0), ("right_hand_index", .0058, .0018, .5, 1), ("right_hand_ring", .0024, .0014, .5, 0), ("right_hand_pinky", .0024, .0013, .5, 0))):
            out.append(ring_band(f, w, th, t, prof=3.4 if wv else 2.2, part="wide" if wv else "ring", **s)[0])

    def paint(c):
        c.worn(c.mask, .04, 200)
        m = c.at("seal")
        if m.any():
            u, v = c.col(0), c.col(1)
            q = np.hypot(u / .0049, v / .0054)
            c.groove((q - .80) * .005, m, .00022, .0003, .35)
            from outfit_things import star

            c.groove(star(u, v, .0029, 8, .5), m, .00020, .0003, .4)
        m = c.at("wide")
        if m.any():
            a = c.col(0)
            c.groove(np.sin(a * 14) * .0004, m, .00014, .00035, .55)
            c.groove(np.sin(a * 14 + 1.57) * .0004, m, .00010, .0002, .3)

    return out, paint


RG = dict(slot="ring", gap=.00005, see_through=True, moves="rigid")
thing("ring_band", "Gold wedding band", tags="wedding simple", args=dict(kind="band"), bone="left_hand_ring_1", **RG)(rings)
thing("ring_solitaire", "Ring with a cut stone", tags="wedding engagement gem", args=dict(kind="solitaire"), bone="left_hand_ring_1", **RG)(rings)
thing("ring_signet", "Signet ring", tags="noble classic", args=dict(kind="signet"), bone="left_hand_pinky_1", **RG)(rings)
thing("rings_silver", "Silver rings on both hands", tags="rock boho punk", args=dict(kind="set"), **(RG | {"moves": "parts"}))(rings)


# ---------------------------------------------------------------- earrings

def _lobe():
    h = 1.5512
    z = .0452
    p = skin([[.2, h, z]], (-1, 0, 0))[0]
    q = np.array([skin([[.2, h + a, z + b]], (-1, 0, 0))[0] for a, b in ((0, 0), (.003, 0), (0, .003))])
    n = geom.normalize(np.cross(q[1] - q[0], q[2] - q[0]))
    return p, n * np.sign(n[0])


def earrings(kind):
    p, n = _lobe()
    g = dict(fabric="polished_gold", color="#d8b265", area=1)
    M = basis(n)
    post = [tube(np.array([p + n * .0006, p - n * .0068]), oval(.0008, .0008, 8), UP, name="post", **g), lathe([(0, -.0004), (.0021, -.0004), (.0024, 0), (.0016, .0009), (.0009, .0016), (0, .0016)], 14, name="clutch", **g).moved(np.stack([M[:, 0], -n, np.cross(M[:, 0], -n)], 1), p - n * .0052)]
    out = []
    if kind == "ball":
        out = post + [ball(p + n * .0030, .0030, 28, 17, name="ball", **g)]
    elif kind == "gem":
        out = post + [gem(p + n * .0024, .0029, n, 12, .75, name="stone", color="#f4f9fc", area=2)]
        out.append(lathe([(.0014, -.0024), (.0027, -.0004), (.0031, .0004), (.0029, .0006), (.0024, -.0002), (.0010, -.0022)], 28, name="cup", **g).moved(np.stack([M[:, 0], n, np.cross(M[:, 0], n)], 1), p + n * .0024))
    elif kind in ("hoop", "hoop_large"):
        R, w = (.0110, .0026) if kind == "hoop" else (.0240, .0024)
        d = geom.normalize(n * (.85 if kind == "hoop" else .42) + FRONT * (.45 if kind == "hoop" else .9))
        a = np.linspace(-.02, 2 * np.pi - .06, 96)
        mid = p - n * .0016 - UP * (R - .0005)
        C = mid + R * (np.cos(a)[:, None] * UP + np.sin(a)[:, None] * d)
        out.append(tube(C, oval(1, 1, 16), np.cross(d, UP), scale=np.interp(a, [0, .25, .5, np.pi, 5.8, 6.23], [.0010, .0012, w * .75, w, w * .80, w * .72]), name="hoop", **g))
    else:
        out = post[:2]
        q = p + n * .0016
        out.append(ball(q, .0019, 18, 11, name="ball", **g))
        out.append(tube(np.array([q - UP * .0012, q - UP * .0165 + n * .0004]), oval(.0007, .0007, 8), n, name="wire", **g))
        out.append(lathe([(0, .0036), (.0010, .0034), (.0021, .0018), (.0022, .0010)], 20, name="cap", **g).moved(shift=q - UP * .0205 + n * .0005))
        out.append(lathe(smooth_curve([(0, -.0085, 0), (.0022, -.0079, 0), (.0040, -.0055, 0), (.0046, -.0028, 0), (.0036, .0006, 0), (.0016, .0028, 0), (0, .0034, 0)], 17)[:, :2] * [1, 1], 28, name="drop", fabric="glass" if kind == "drop" else "pearl", color="#9fd0c2" if kind == "drop" else "#f1e9e0", area=2, **({"opacity": .72} if kind == "drop" else {})).moved(shift=q - UP * .0205 + n * .0005))
    return [q for r in out for q in (r, mirror(r))], (lambda c: c.worn(c.mask, .03, 200))


ER = dict(slot="earrings", moves="parts", gap=0.0, push=False, see_through=True)
thing("earrings_ball", "Gold ball studs", tags="simple stud", args=dict(kind="ball"), **ER)(earrings)
thing("earrings_gem", "Cut stone studs", tags="simple stud diamond", args=dict(kind="gem"), **ER)(earrings)
thing("earrings_hoops", "Gold hoops", tags="hoop creole", args=dict(kind="hoop"), **ER)(earrings)
thing("earrings_hoops_large", "Large hoops", tags="hoop party", args=dict(kind="hoop_large"), **ER)(earrings)
thing("earrings_drop", "Glass drop earrings", tags="evening elegant", args=dict(kind="drop"), **ER)(earrings)


# ---------------------------------------------------------------- necklaces

NECK = {
    "short": [(0, 1.447, -.060), (.044, 1.438, -.040), (.063, 1.421, .000), (.054, 1.400, .040), (.028, 1.384, .066), (0, 1.379, .074)],
    "medium": [(0, 1.445, -.062), (.046, 1.436, -.044), (.068, 1.418, .000), (.064, 1.390, .045), (.045, 1.354, .080), (.022, 1.336, .098), (0, 1.331, .102)],
    "long": [(0, 1.443, -.064), (.048, 1.434, -.046), (.074, 1.418, .000), (.079, 1.388, .050), (.070, 1.335, .098), (.050, 1.278, .126), (.026, 1.250, .138), (0, 1.243, .141)],
}


def neckline(length="medium", off=.001, n=600):
    S = solid("bust")
    q = np.array(NECK[length], float)
    C = smooth_curve(np.concatenate([q, (q[1:-1] * [-1, 1, 1])[::-1]]), n, True)
    for _ in range(5):
        C = S.snap(C, off, 3)
        C = .5 * C + .25 * (np.roll(C, 1, 0) + np.roll(C, -1, 0))
    C = evenly(np.concatenate([C, C[:1]]), n, True)
    C = S.snap(C, off, 3)
    return C, S.normal(C)


def necklace(kind):
    g = dict(fabric="polished_gold", color="#d6b062", area=1)
    s = dict(fabric="silver", color="#cfd2d6", area=1)
    out, extra = [], None
    front = lambda C: int(np.argmax(C[:, 2] - 9 * np.abs(C[:, 0]) - .5 * C[:, 1]))
    if kind == "curb":
        C, N = neckline("medium", .0026)
        out.append(links(C, N, .0112, .0088, .0023, (.55, .55), .0062, n=16, m=8, flat=.9, name="chain", **s))
    elif kind == "gold":
        C, N = neckline("short", .0020)
        out.append(links(C, N, .0078, .0060, .0017, (.55, .55), .0044, n=14, m=7, flat=.9, name="chain", **g))
    elif kind in ("pendant", "locket"):
        C, N = neckline("medium", .0009)
        out.append(links(C, N, .0033, .0024, .0006, n=10, m=5, name="chain", **g))
        i = front(C)
        p, z = C[i], geom.normalize(N[i])
        dn = geom.normalize(-UP - (-UP @ z) * z)
        M = np.stack([np.cross(-dn, z), -dn, z], 1)
        out.append(tube(np.c_[oval(.0040, .0052, 24), np.zeros(24)], oval(.0008, .0008, 8), FRONT, closed=True, name="bail", **g).moved(np.stack([z, -dn, np.cross(z, -dn)], 1), p + dn * .0018 + z * .0006))
        if kind == "pendant":
            out.append(gem(p + dn * .0098 + z * .0024, .0052, z, 14, .6, name="stone", color="#1f5f8a", area=2, stretch=1.0))
            out.append(lathe([(.0040, -.0024), (.0054, -.0006), (.0058, .0003), (.0055, .0007), (.0047, 0), (.0036, -.0022)], 32, name="cup", **g).moved(np.stack([M[:, 0], z, np.cross(M[:, 0], z)], 1), p + dn * .0098 + z * .0024))
        else:
            out.append(_loc(lathe([(0, -.0014), (.0088, -.0014), (.0094, -.0008), (.0094, .0008), (.0088, .0014), (0, .0017)], 48, name="coin", **g).moved(np.array([[1, 0, 0], [0, 0, 1], [0, -1, 0.0]]))).moved(M, p + dn * .0134 + z * .0016))
    elif kind == "tags":
        C, N = neckline("long", .0012)
        i = np.linspace(0, len(C), 210, endpoint=False).astype(int)
        b = ball(V3(0, 0, 0), .0014, 10, 7, name="chain", **s)
        out.append(dataclasses.replace(b, X=np.concatenate([b.V + C[j] + N[j] * .0004 for j in i]), F=np.concatenate([b.F + j * len(b.X) for j in range(len(i))]), uvF=np.concatenate([b.uvF] * len(i))))
        j = front(C)
        p, z = C[j], geom.normalize(N[j])
        dn = geom.normalize(-UP - (-UP @ z) * z)
        for a, o, h in ((.10, .0030, 0), (-.16, .0016, .004)):
            y = -(np.cos(a) * dn + np.sin(a) * np.cross(dn, z))
            M = np.stack([np.cross(y, z), y, z], 1)
            out.append(_loc(plate(rounded(.0270, .0480, .0130, 56), .0010, .4, 2, name="tag", **s)).moved(M, p - y * (.0255 + h) + z * o))
    else:
        C, N = neckline("long", .0045)
        k = 92
        C = evenly(np.concatenate([C, C[:1]]), k, True)
        b = _loc(ball(V3(0, 0, 0), .0046, 16, 11, name="bead", fabric="wood", color="#6d4526", area=1))
        T = geom.normalize(np.roll(C, -1, 0) - np.roll(C, 1, 0))
        X = []
        for j in range(k):
            Q = basis(T[j], (.1, .3, 1))[:, [0, 2, 1]] * [1, 1, -1]
            X.append(np.c_[b.V @ Q.T + C[j], b.X[:, 3:]])
        out.append(dataclasses.replace(b, X=np.concatenate(X), F=np.concatenate([b.F + j * len(b.X) for j in range(k)]), uvF=np.concatenate([b.uvF] * k)))

    def paint(c):
        c.worn(c.mask, .05, 150)
        m = c.at("tag")
        if m.any():
            u, v = c.col(0), c.col(1)
            t = stamp(u, v + .002, words("MAKER\nHUMANOID\nA POS\n0042 1187", 70, 6), .0205) * m * (c.col(2) > 0)
            c.H += .00028 * t
            c.shade(1 - .10 * t)
            c.groove((np.maximum(np.abs(u) / .0135, 0) - .90) * .0135, m, .0004, .00015, .1)
        m = c.at("coin")
        if m.any():
            u, v = c.col(0), c.col(1)
            r = np.hypot(u, v)
            c.H += .00025 * (np.cos(np.arctan2(u, v) * 48) > 0) * m * (r > .0080) * (c.col(2) > 0)
            c.groove(r - .0076, m, .0002, .0003, .3)
            c.H += .0003 * np.clip(np.cos(np.arctan2(u, v) * 12) * .5 + .5 - r / .009, 0, 1) * m * 2

    return out, paint


NK = dict(slot="necklace", moves="cloth", gap=.0003, see_through=True)
thing("necklace_curb", "Silver curb chain", tags="chain street hip-hop", args=dict(kind="curb"), **NK)(necklace)
thing("necklace_gold", "Gold chain", tags="chain street", args=dict(kind="gold"), **NK)(necklace)
thing("necklace_pendant", "Fine chain with a blue stone", tags="elegant evening", args=dict(kind="pendant"), **NK)(necklace)
thing("necklace_coin", "Fine chain with a coin", tags="everyday boho", args=dict(kind="locket"), **NK)(necklace)
thing("necklace_tags", "Identity tags", tags="military soldier", args=dict(kind="tags"), **NK)(necklace)
thing("necklace_beads", "Long wooden beads", tags="boho hippie summer", args=dict(kind="beads"), **NK)(necklace)
