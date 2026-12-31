"""Belts, bags, weapons that hang on a belt, quiver and cape. Build them with outfit_things.py."""
from outfit_model import band, shell
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, LEFT, UP, ball, basis, box, buckle, cap, cut, dataclasses, frame, geom, grid, join, lathe, local, loop_over, mirror, np, old_metal, oval, plate, ribbon, rounded, smooth_curve, solid, star, studs, taut, thing, tube  # noqa: E402

V3 = lambda *a: np.array(a, float)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
HIP = 1.0  # a belt is drawn on the bare hips; over trousers it is pushed out by itself


def stiffen(name, *parts):
    """These pieces never bend (item.json "stiff")."""
    return [dataclasses.replace(p, region=name + "_" + p.fabric) for q in parts for p in (q if isinstance(q, (list, tuple)) else [q])]


def waist(width, y=.958, off=.0035, tilt=.10, count=260, m=7, S="hips"):
    return taut(solid(S), (0, y, .01), (0, 1, tilt), width, off, count, m, blur=3.0, tight=.95)


def spot(P, N, i, lift=0.0):
    """Middle and frame (along the strap to the left, up, outwards) at row i of a strap."""
    n = len(P)
    z = geom.normalize(N[i % n, P.shape[1] // 2])
    M = frame(z, P[(i + 3) % n, P.shape[1] // 2] - P[(i - 3) % n, P.shape[1] // 2])
    return P[i % n, P.shape[1] // 2] + z * lift, M


def row(P, metres):
    """Row number at a distance along the strap from the front (positive to the wearer's left)."""
    q = P[:, P.shape[1] // 2]
    d = np.linalg.norm(np.diff(np.concatenate([q, q[:1]]), axis=0), axis=1).mean()
    return int(round(metres / d))


def leather_marks(cv, names, edge=.0035, thread="#c8b48e", hw=None, crease=.35):
    """Stitched, slightly burnished straps."""
    m = cv.at(*names)
    if not m.any():
        return
    ac, sd = np.abs(cv.X[..., -2]), cv.X[..., -1]
    w = hw or float(np.percentile(ac[m], 99))
    cv.shade(1 - .28 * m * ease(ac, w - .0022, w))
    if thread:
        cv.stitch(ac - (w - edge), m & (sd > .5), thread, .0034, .0012, .0008, .0004)
    cv.crease(m * crease, cv.X[..., -3], cv.X[..., -2], .0003, 220, 4, .10)
    cv.worn(m, .08, 40)


# ---------------------------------------------------------------- belts

def belt(kind="dress", color="#2a1a12", metal=("steel", "#c3c6ca")):
    wide, th = {"dress": (.032, .0034), "western": (.038, .0042), "web": (.036, .0026), "studded": (.040, .0040), "waist": (.062, .0036)}[kind]
    P, N = waist(wide, *((1.055, .0025, .02) if kind == "waist" else ()), S="torso" if kind == "waist" else "hips")
    fab = "webbing" if kind == "web" else "leather"
    k = dict(fabric=fab, color=color, area=1)
    mk = dict(fabric=metal[0], color=metal[1], area=3)
    out = [band(P, N, th, True, name="strap", **k)]
    n0 = 3 if kind != "waist" else 2
    n1 = row(P, .150 if kind != "waist" else .10)
    rows = np.arange(n0 - row(P, .030), n1)
    s = np.linspace(0, 1, len(rows))
    tip = np.clip((1 - s) * (n1 * 1.0) * .0036 / (wide * .55), 0, 1) ** (.6 if kind != "web" else .12)
    lift = th + .0012 + .0012 * np.exp(-((s - .12) / .06) ** 2)
    Q = P[rows] + N[rows] * lift[:, None, None]
    Q = Q[:, 3:4] + (Q - Q[:, 3:4]) * np.maximum(tip, .06)[:, None, None]
    out.append(band(Q, N[rows], th * .95, name="tail", **k))
    p, M = spot(P, N, 0, th * 1.4)
    if kind in ("dress", "studded"):
        out += buckle(p, M, .047 if kind == "dress" else .054, wide + .013, .0042 if kind == "dress" else .0050, shape=4.5, **mk)
    elif kind == "waist":
        out += buckle(p, M, .066, wide + .016, .0060, shape=2.2, **mk)
    elif kind == "western":
        L = oval(.088, .064, 72, 2.3)
        top = cap(np.c_[L, np.zeros(72)], 12, .0042, (0, 0, 1), name="plate", **mk)
        o, i_ = shell(top, .0022, 3)
        out += [local(o).moved(M, p + M[:, 2] * .0075), i_.moved(M, p + M[:, 2] * .0075)]
        a = np.linspace(0, 2 * np.pi, 120, endpoint=False)
        out.append(tube(np.c_[oval(.0868, .0628, 120, 2.3), .0009 * np.cos(a * 30)], oval(.0036, .0034, 8), FRONT, closed=True, name="rope", **mk).moved(M, p + M[:, 2] * .0076))
    else:
        out.append(box(.040, wide + .008, .0090, .0035, 36, 4, 0, name="box", **mk).moved(M, p + M[:, 2] * .0010))
        out.append(tube(np.array([[-.004, -.019, .0052], [-.004, .019, .0052]]), oval(.0055, .0030, 10), FRONT, name="bar", **mk).moved(M, p + M[:, 2] * .0010))
    if kind != "web":
        for d in ((.052, .118) if kind != "waist" else (.075,)):
            out.append(loop_over(P, N, row(P, d), 2 * th + .0010, .012, .0014, name="keeper", **k))
    if kind == "studded":
        j = np.arange(row(P, .165), len(P) - row(P, .035), 3)
        pts, nn = [], []
        for v in (1, 3, 5):
            pts.append(P[j, v] + N[j, v] * th * .92), nn.append(N[j, v])
        out.append(studs(np.concatenate(pts), np.concatenate(nn), .0058, .0052, 4, "pyramid", name="stud", **mk))
    hole = [row(P, .064 + .0255 * i) for i in range(3)]

    def paint(cv):
        leather_marks(cv, ("strap", "tail", "keeper"), .0032 if kind != "waist" else .0045, None if kind == "web" else "#%02x%02x%02x" % tuple(int(min(255, int(color[i:i + 2], 16) * 1.5 + 42)) for i in (1, 3, 5)), crease=0 if kind == "web" else .35)
        m = cv.at("tail")
        z = np.zeros(cv.mask.shape, np.uint8)
        al, ac = cv.X[..., -3], cv.X[..., -2]
        if kind != "web":
            for i in range(4):
                z[m & (np.hypot((al - (.046 + .0255 * i)) / 1.25, ac) < .0021)] = 255
            cv.holes(z, .0012)
        else:
            cv.fill(m & (al > al[m].max() - .012), metal[1], 3)
        if kind == "western":  # carved leaves
            m = cv.at("strap", "tail", "keeper") & (np.abs(ac) < .0125)
            t = al / .034
            wv = ac - .0055 * np.sin(t * 2 * np.pi)
            cv.groove(wv, m, .0008, .0008, .40)
            f = np.hypot(((t * 2) % 1 - .5) * .017, ac + .0058 * np.sign(np.sin(t * 2 * np.pi))) - .0042
            cv.groove(f, m, .0006, .0007, .40)
            cv.H += .0007 * ease(-f, 0, .003) * m
            cv.H -= .0003 * (cv.noise(900, 1, 2) > .05) * m * (np.abs(wv) > .002) * (f > .001)
            q = cv.at("plate")
            u, v = cv.col(0), cv.col(1)
            st = star(u, v, .0165)
            cv.edge(st, q, .0012, .0004, .45)
            r = np.hypot(u / .0365, v / .0250)
            cv.groove((r - 1) * .028, q, .0006, .0006, .40)
            cv.H += .0006 * np.clip(np.sin(np.arctan2(u, v) * 18 + r * 9), 0, 1) * q * (r < .92) * (st < -.002)
        old_metal(cv, cv.at("buckle", "plate", "rope", "box", "stud", "bar"), .22, 3)

    return out, paint


BL = dict(slot="belt", moves="cloth", gap=.002, thickness=.003, see_through=True)
thing("belt_leather", "Brown leather belt", tags="casual office everyday", **BL)(belt)
thing("belt_leather_black", "Black leather belt", tags="formal office business", args=dict(color="#17171a"), **BL)(belt)
thing("belt_western", "Western belt with plate buckle", tags="cowboy western country", args=dict(kind="western", color="#6b3a1c", metal=("silver", "#c9c6bf")), **BL)(belt)
thing("belt_canvas", "Canvas belt with box buckle", tags="casual military summer", args=dict(kind="web", color="#6d6a4c", metal=("brass", "#b7a067")), **BL)(belt)
thing("belt_studded", "Studded belt", tags="punk rock goth", args=dict(kind="studded", color="#151517"), **BL)(belt)
thing("belt_waist", "Wide waist belt", tags="dress retro", args=dict(kind="waist", color="#3a1f16", metal=("polished_gold", "#cfae66")), cut="female", **BL | {"layer": 46})(belt)


# ---------------------------------------------------------------- belts that carry something

def pouch(w, h, d, flap=.45, name="pouch", snap=True, fabric="cordura", color="#22252a", **k):
    k = dict(fabric=fabric, color=color, area=1) | k
    a = box(w, h, d, .010, 40, 5, .0022, name=name, **k)
    v = np.linspace(-1, 1, 15)
    prof = smooth_curve([(0, h * .47, -d * .5), (0, h * .53, -d * .1), (0, h * .525, d * .35), (0, h * .44, d * .60), (0, h * (.5 - flap), d * .585)], 22)
    X = prof[:, None] + np.stack([(w * .515) * v[None] * np.ones((22, 1)), np.zeros((22, 15)), np.repeat(-.0012 * np.abs(v[None]) ** 8, 22, 0)], -1)
    f = grid(X, name=name + "_flap", **k)
    f = f if geom.vertex_normals(f.V, f.F)[-20:, 2].mean() > 0 else f.flipped()
    out = [a] + [local(q) for q in shell(f, .0024, 2)]
    if snap:
        out.append(studs(np.array([[0, h * (.5 - flap) + .010, d * .60 + .0004]]), np.array([[0, 0, 1.0]]), .0062, .0028, 20, "flat", name="snap", fabric="black_metal", color="#3a3c40", area=3))
    return out


def grip(kind="pistol"):
    """The part of a side arm that looks out of a holster (local: x forward, y up, z outwards)."""
    k = dict(fabric="plastic", color="#1a1b1d", area=2) if kind == "pistol" else dict(fabric="wood", color="#5b321a", area=2)
    m = dict(fabric="black_metal", color="#26282b", area=2)
    s = np.linspace(0, 1, 16)
    C = np.stack([-.012 - .046 * s - (.012 * s ** 2 if kind != "pistol" else 0), .012 + .052 * s - (.022 * s ** 2 if kind != "pistol" else 0), 0 * s], 1)
    out = [tube(C, oval(1, 1, 24, 3.2 if kind == "pistol" else 2.3), (0, 0, 1), scale=np.c_[np.interp(s, [0, .4, 1], [.040, .044, .048]), np.interp(s, [0, .5, 1], [.024, .027, .029])], name="grip", **k)]
    out.append(box(.070, .030, .026, .006, 32, 4, 0, name="slide", **m).moved(shift=(-.004, .010, 0)))
    if kind != "pistol":
        out.append(tube(smooth_curve([(-.034, .022, 0), (-.046, .034, 0), (-.058, .038, 0)], 9), oval(.0060, .0060, 10), (0, 0, 1), name="hammer", **m))
    return out


def holster(leather=True, color="#23262a"):
    s = np.linspace(0, 1, 26)
    k = dict(fabric="leather" if leather else "cordura", color=color, area=1)
    C = np.stack([.002 - .010 * s, .012 - .185 * s, 0 * s], 1)
    t = tube(C, oval(1, 1, 40, 3.0), (0, 0, 1), scale=np.c_[np.interp(s, [0, .25, .6, 1], [.078, .070, .050, .042]), np.interp(s, [0, .3, 1], [.034, .034, .024])], name="holster", **k)
    r = tube(np.c_[oval(.080, .036, 40, 3.0)[:, 0] + .002, np.full(40, .012), oval(.080, .036, 40, 3.0)[:, 1]], oval(.0042, .0042, 8), UP, closed=True, name="lip", **k)
    return [local(t), r]


def carrier(kind):
    leather = kind != "duty"
    col = {"duty": "#1c1e22", "gun": "#5c321a", "tools": "#8a5a2f"}[kind]
    wide, th = {"duty": (.050, .0052), "gun": (.052, .0048), "tools": (.046, .0044)}[kind]
    P, N = waist(wide, .950 if kind != "gun" else .930, .0045, .10 if kind != "gun" else .14)
    k = dict(fabric="leather" if leather else "webbing", color=col, area=1)
    mk = dict(fabric="black_metal", color="#303338", area=3) if kind == "duty" else dict(fabric="silver" if kind == "gun" else "steel", color="#c4c4c0", area=3)
    out = [band(P, N, th, True, name="strap", **k)]
    p, M = spot(P, N, 0, th * 1.3)
    if kind == "duty":
        out.append(box(.058, wide + .010, .0110, .008, 40, 5, .0006, name="clasp", fabric="plastic", color="#141517", area=2).moved(M, p))
    else:
        out += buckle(p, M, .056, wide + .014, .0054, shape=4.0, **mk)
        rows = np.arange(-row(P, .03), row(P, .135))
        out.append(band(P[rows] + N[rows] * (th + .0012), N[rows], th * .9, name="tail", **k))
        out.append(loop_over(P, N, row(P, .070), 2 * th + .001, .014, .0014, name="keeper", **k))
    if kind == "duty":
        items = [(-.215, "holster"), (.100, "mag"), (.165, "mag"), (.255, "radio"), (-.110, "cuffs"), (.420, "torch")]
    elif kind == "gun":
        items = [(-.235, "colt")]
    else:
        items = [(-.215, "bag"), (.215, "hammer"), (.110, "tape")]
    for d, what in items:
        i = row(P, d)
        p, M = spot(P, N, i, th + .001)
        z = M[:, 2]
        M = frame(geom.normalize(z * [1, .15, 1]), M[:, 0])
        q = []
        if what in ("holster", "colt"):
            low = .060 if what == "holster" else .135
            g = holster(what == "colt", col) + grip("pistol" if what == "holster" else "colt")
            rot = np.radians(-6)
            Rz = np.array([[np.cos(rot), -np.sin(rot), 0], [np.sin(rot), np.cos(rot), 0], [0, 0, 1]])
            flipx = M @ np.diag([-1.0, 1, 1])  # muzzle side and grip: the grip looks backwards on the right hip
            q = [r.moved(Rz).moved(flipx, p + z * .0215 - UP * (low - .045)) for r in g]
            u, v = np.meshgrid(np.linspace(-1, 1, 9), np.linspace(0, 1, 14), indexing="ij")
            X = np.stack([u * (.030 + .010 * v), .034 - (low + .018) * v, .0006 + .0016 * v + 0 * u], -1)
            b = grid(X, name="hang", **k)
            b = b if geom.vertex_normals(b.V, b.F)[:, 2].mean() > 0 else b.flipped()
            q += [r.moved(M, p) for r in shell(b, .0040, 2)]
        elif what == "mag":
            q = [r.moved(M, p + z * .0150 - UP * .012) for r in pouch(.042, .098, .028, color=col)]
        elif what == "cuffs":
            q = [r.moved(M, p + z * .0160 - UP * .010) for r in pouch(.082, .078, .030, .55, color=col)]
        elif what == "radio":
            r_ = [box(.058, .118, .034, .008, 40, 5, 0, name="radio", fabric="plastic", color="#141517", area=2).moved(shift=(0, .018, 0)), tube(np.array([[-.018, .070, 0], [-.018, .150, 0], [-.018, .225, 0]]), oval(.0090, .0090, 12), FRONT, scale=np.array([1, .9, .6]), name="antenna", fabric="rubber", color="#111214", area=2), lathe([(0, 0), (.0070, 0), (.0075, .002), (.0075, .012), (.0062, .014), (0, .014)], 24, name="knob", fabric="plastic", color="#1d1e20", area=2).moved(shift=(.012, .076, 0))]
            r_ += [box(.064, .080, .040, .008, 40, 5, .001, name="pouch", fabric="cordura", color=col, area=1).moved(shift=(0, -.024, 0))]
            q = [r.moved(M, p + z * .0215 - UP * .004) for r in r_]
        elif what == "torch":
            q = [lathe([(0, -.075), (.0125, -.074), (.0135, -.070), (.0135, .030), (.0170, .044), (.0172, .062), (.0160, .064), (.0150, .0625), (0, .0605)], 32, name="torch", fabric="black_metal", color="#1e2023", area=2).moved(M, p + z * .0190 - UP * .010), loop_over(P, N, i, th + .036, .030, .001, name="keeper", **k)]
        elif what == "bag":
            q = [r.moved(M, p + z * .0300 - UP * .078) for r in pouch(.165, .195, .056, .02, name="pouch", snap=False, fabric="leather", color=col)[:1]]
            q += [r.moved(M, p + z * .0660 - UP * .115) for r in pouch(.120, .110, .026, .02, name="pouch", snap=False, fabric="leather", color=col)[:1]]
            for j, (x, h, c_) in enumerate(((-.040, .055, "#b9402e"), (-.012, .040, "#d8a32a"), (.030, .062, "#2c4f86"))):  # handles of tools
                q.append(lathe([(0, 0), (.0075, 0), (.0092, .010), (.0082, .040), (.0098, h + .02), (.0060, h + .028), (0, h + .029)], 18, name="handle", fabric="gloss_plastic", color=c_, area=2).moved(M, p + z * .0660 + M[:, 0] * x - UP * .070))
        elif what == "hammer":
            c = p + z * .0195
            q = [tube(np.array([c + UP * .050, c - UP * .10, c - UP * .26]), oval(.026, .019, 20, 2.4), z, scale=np.array([.85, .8, 1.05]), name="shaft", fabric="wood", color="#b98a54", area=2), box(.112, .030, .030, .009, 32, 4, 0, name="head", fabric="steel", color="#8d9196", area=3).moved(M, c + UP * .058), loop_over(P, N, i, th + .040, .022, .001, name="keeper", **k)]
        elif what == "tape":
            q = [box(.066, .064, .036, .014, 40, 5, 0, name="tape", fabric="gloss_plastic", color="#e0b020", area=2).moved(M, p + z * .0190 - UP * .008)]
        out += stiffen(what if what != "colt" else "gun", q) if what != "tape" else stiffen("tape", q)
    if kind == "gun":  # cartridges
        j = np.array([row(P, d) for d in np.r_[np.arange(.18, .42, .0145), np.arange(-.42, -.30, .0145)]])
        prof = [(0, -.0205), (.0058, -.0205), (.0060, -.0190), (.0052, -.0182), (.0052, .0080), (.0045, .0140), (.0022, .0185), (0, .0190)]
        base = lathe(prof, 12, name="round", fabric="brass", color="#c39a4e", area=3)
        X = []
        for i in j:
            p, M = spot(P, N, int(i), th + .0050)
            X.append(np.c_[base.V @ M.T + p, base.X[:, 3:]])
        out.append(dataclasses.replace(base, X=np.concatenate(X), F=np.concatenate([base.F + i * len(base.X) for i in range(len(j))]), uvF=np.concatenate([base.uvF] * len(j))))
        for i in j:
            out.append(loop_over(P, N, int(i), th + .0098, .0115, .0002, name="loop", keep=2, **k))

    def paint(cv):
        leather_marks(cv, ("strap", "tail", "keeper"), .0045, "#cdb48a" if leather else None, crease=.4 if leather else 0)
        m = cv.at("pouch", "holster", "hang", "lip")
        cv.worn(m, .08, 30)
        q = cv.at("pouch_flap")
        if q.any():
            u, v, w = cv.col(0), cv.col(1), cv.col(2)
            cv.shade(1 + .10 * q)
        q = cv.at("holster")
        if q.any():
            u, v = cv.col(0), cv.col(1)
            if leather:
                e = np.interp(-v, [-.012, .034, .10, .173], [.036, .032, .022, .018])
                cv.stitch(np.abs(u + .004) - e, q & (cv.col(2) > 0), "#cdb48a", .0034, .0012, .0008, .0004)
            cv.crease(q * .4, v, u, .0004, 160, 6, .10)
        cv.shade(1 - .30 * cv.at("handle") * ease(np.sin(cv.P[..., 1] * 900), .2, .8) * .5)
        cv.H += .0005 * np.clip(np.sin(cv.P[..., 1] * 2 * np.pi / .0030), 0, 1) * cv.at("grip") * (kind == "duty")
        g = cv.at("radio")
        cv.H -= .0009 * (np.sin((cv.P[..., 1]) * 2 * np.pi / .005) > .3) * g * (cv.noise(1, 1, 1) > -9) * .4
        old_metal(cv, cv.at("buckle", "clasp", "head", "slide", "round"), .25, 3)
        cv.worn(cv.at("shaft", "grip"), .12, 60)

    names = {"duty": ["holster", "mag", "radio", "cuffs", "torch"], "gun": ["gun"], "tools": ["bag", "hammer", "tape"]}[kind]
    return out, paint


def _stiff(names, fabrics=("cordura", "plastic", "black_metal", "rubber", "leather", "wood", "webbing", "steel", "gloss_plastic", "brass", "silver", "canvas", "suede", "nylon", "feathers", "polished_gold", "leather_worn", "athletic_mesh")):
    return [n + "_" + f for n in names for f in fabrics]


CB = BL | {"gap": .003, "layer": 46}  # over shirts and pullovers, under a jacket
SWORD = CB | {"layer": 63}  # over armour and over a tabard (61)
thing("belt_duty", "Duty belt with holster and pouches", tags="police guard uniform tactical", args=dict(kind="duty"), stiff=_stiff(["holster", "mag", "radio", "cuffs", "torch"]), **CB)(carrier)
thing("belt_gun", "Gun belt", tags="cowboy western sheriff outlaw", args=dict(kind="gun"), stiff=_stiff(["gun"]), **CB)(carrier)
thing("belt_tools", "Tool belt", tags="worker carpenter building", args=dict(kind="tools"), stiff=_stiff(["bag", "hammer", "tape"]), **CB)(carrier)


def sword(fancy=False):
    P, N = waist(.034, .952, .0040, .12)
    k = dict(fabric="leather_worn", color="#3d2415", area=1)
    st = dict(fabric="steel", color="#a5a9ae", area=3) if not fancy else dict(fabric="polished_gold", color="#cba75a", area=3)
    out = [band(P, N, .0040, True, name="strap", **k)]
    p, M = spot(P, N, 0, .0052)
    out += buckle(p, M, .050, .046, .0050, shape=2.3, **st)
    rows = np.arange(-row(P, .028), row(P, .19))
    out.append(band(P[rows] + N[rows] * .0052, N[rows], .0036, name="tail", **k))
    out.append(loop_over(P, N, row(P, .060), .0085, .013, .0014, name="keeper", **k))
    i = row(P, .215)
    q0, M = spot(P, N, i, .020)
    d = geom.normalize(V3(.10, -.78, -.56))
    z = geom.normalize(M[:, 2] - (M[:, 2] @ d) * d)  # flat side looks away from the leg
    x = np.cross(d, z)  # along the width of the blade
    c = q0 - UP * .030 + z * .010
    s = np.linspace(0, 1, 40)
    L = .80
    sc = lambda t: np.c_[np.interp(t, [0, .1, .9, 1], [.050, .049, .037, .016]), np.interp(t, [0, .9, 1], [.0165, .0125, .0070])]
    prof = oval(1, 1, 28, 2.2)
    T = []
    T.append(tube(c + d * (s * L)[:, None], prof, z, scale=sc(s), name="scabbard", **k))
    for t0, t1, g in ((-.004, .055, .0026), (.215, .235, .0026), (.86, 1.004, .0022)):
        t = np.linspace(t0, t1, 14)
        T.append(tube(c + d * (t * L)[:, None], prof, z, scale=sc(t) + g, name="fitting", **st))
    # hilt
    h = c - d * .008
    T.append(tube(smooth_curve([h + x * .098 - d * -.010, h + x * .050, h, h - x * .050, h - x * .098 + d * .010], 31), oval(1, 1, 14, 3), z, scale=np.c_[np.interp(np.abs(np.linspace(-1, 1, 31)), [0, .15, .85, 1], [.018, .012, .010, .0145]), np.interp(np.abs(np.linspace(-1, 1, 31)), [0, .15, 1], [.016, .010, .010])], name="guard", **st))
    t = np.linspace(0, 1, 30)
    T.append(tube(h - d * (.006 + t * .108)[:, None], oval(1, 1, 22, 2.2), z, scale=np.c_[np.interp(t, [0, .35, 1], [.029, .031, .024]), np.interp(t, [0, .35, 1], [.022, .024, .019])], name="handle", fabric="leather", color="#23150d", area=2))
    pm = h - d * .137
    T.append(lathe([(0, -.0115), (.0120, -.0115), (.0190, -.0085), (.0235, -.0045), (.0240, 0), (.0235, .0045), (.0190, .0085), (.0120, .0115), (0, .0115)], 36, name="pommel", **st).moved(np.stack([x, z, np.cross(x, z)], 1), pm))
    T.append(lathe([(0, 0), (.006, 0), (.007, .004), (.004, .008), (0, .009)], 16, name="pommel", **st).moved(np.stack([x, -d, np.cross(x, -d)], 1), pm - d * .0225))
    out += stiffen("sword", T)
    for a, t in ((row(P, .150), .030), (row(P, .290), .225)):  # hangers
        A, _ = spot(P, N, a, .004)
        B = c + d * (t * L)
        C = smooth_curve([A, (A + B) / 2 + z * .004, B + z * .010], 16)
        w = geom.normalize(np.cross(np.gradient(C, axis=0), np.broadcast_to(z, C.shape)))
        out.append(band(C[:, None] + w[:, None] * np.linspace(-.008, .008, 4)[None, :, None], np.broadcast_to(z, (16, 4, 3)), .0028, name="hanger", **k))

    def paint(cv):
        leather_marks(cv, ("strap", "tail", "keeper"), .0036, "#a98a5e", crease=.6)
        m = cv.at("scabbard", "hanger")
        cv.worn(m, .16, 24)
        along = (cv.P - c) @ d
        cv.crease(m * .5, (cv.P - c) @ x, along, .0004, 110, 9, .14)
        h_ = cv.at("handle")
        ang = np.arctan2((cv.P - c) @ x, (cv.P - c) @ z)
        f = np.abs(((along / .0072 + ang / (2 * np.pi)) % 1) - .5) * .0072
        cv.groove(.0036 - f, h_, .0010, .0011, .50)
        old_metal(cv, cv.at("fitting", "guard", "pommel", "buckle"), .30, 3)
        cv.groove(((along / .004) % 1 - .5) * .004, cv.at("fitting"), .0004, .0004, .25)

    return out, paint


thing("belt_sword", "Belt with sword", tags="knight medieval fantasy warrior", stiff=_stiff(["sword"], ("leather_worn", "steel", "leather", "polished_gold")), **SWORD)(sword)
thing("belt_sword_noble", "Belt with gilded sword", tags="king noble medieval fantasy", args=dict(fancy=True), stiff=_stiff(["sword"], ("leather_worn", "steel", "leather", "polished_gold")), **SWORD)(sword)


# ---------------------------------------------------------------- bags

BACK = np.diag([-1.0, 1, -1])  # local z (outwards) becomes backwards


def zipper(C, up, width=.011, name="zip", pull=None, **k):
    """Zip along a curve: tape with teeth, and a slider with a cord."""
    k = dict(fabric="webbing", color="#17181a", area=2) | k
    m = dict(fabric="steel", color="#a7abb0", area=3)
    out = [tube(C, oval(width, .0030, 12, 3.0), up, name=name + "tape", **k), tube(C + geom.normalize(np.broadcast_to(np.asarray(up, float), C.shape)) * .0012, oval(.0052, .0022, 8, 3), up, name=name + "teeth", **m)]
    if pull is not None:
        i = int(pull * (len(C) - 1))
        z = geom.normalize(np.broadcast_to(np.asarray(up, float), C.shape)[i])
        M = frame(z, C[min(i + 1, len(C) - 1)] - C[max(i - 1, 0)])
        out.append(box(.011, .0105, .0062, .0025, 24, 3, 0, name=name + "slider", **m).moved(M, C[i] + z * .0026))
        dn = geom.normalize(-UP - (-UP @ z) * z)
        out.append(tube(smooth_curve([C[i] + z * .0060, C[i] + z * .0078 + dn * .008, C[i] + z * .0062 + dn * .034], 10), oval(.0070, .0034, 10, 3), z, name=name + "cord", fabric="webbing", color="#b0402c", area=3))
    return out


def soft(p, amount=.004, seed=3, freq=9.0, sag=.0):
    """Cloth that is filled: gentle dents, wider towards the bottom."""
    from hm import noise

    X = p.X.copy()
    N = geom.vertex_normals(p.V, p.F)
    n = noise.fbm(X[:, :3].astype(np.float64) * freq, 1.0, 4, seed=seed)
    X[:, :3] += N * (amount * n)[:, None]
    y = X[:, 1]
    t = (y - y.min()) / np.ptp(y)
    X[:, 0] *= 1 + sag * (1 - t) ** 2
    X[:, 2] *= 1 + sag * 1.4 * (1 - t) ** 2
    return dataclasses.replace(p, X=X)


def backpack(color="#3b4a5a", base="#5a4030", big=False):
    k, lea = dict(fabric="cordura", color=color, area=1), dict(fabric="suede", color=base, area=2)
    dark = dict(fabric="webbing", color="#1c1e21", area=2)
    w, h, d = (.290, .430, .150) if not big else (.320, .560, .200)
    y0, z0 = 1.185 if not big else 1.190, -.105
    c = V3(0, y0, z0 - d / 2)
    body = soft(box(w, h, d, .058, 88, 9, .010, name="body", **k), .0050, 3, 8, .05)
    lo, hi = cut(body, body.V[:, 1] + h * .30, "-"), cut(body, body.V[:, 1] + h * .30, "+")
    T = [hi, dataclasses.replace(lo, name="base", fabric=lea["fabric"], color=base, area=2)]
    o = rounded(w + .0010, h + .0010, .058, 160)
    o = o[np.argsort(np.arctan2(o[:, 0], o[:, 1]) * 1.0)]
    q = o[np.abs(np.arctan2(o[:, 0], o[:, 1])) < 2.15]
    L = np.c_[q * [1.012, 1.004], np.full(len(q), .016)]
    T += zipper(smooth_curve(L[::4], 90), geom.normalize(np.c_[smooth_curve(L[::4], 90)[:, :2], np.zeros(90)] + [0, 1e-6, 0]), pull=.30)
    pw, ph = w * .80, h * .46
    pk = soft(box(pw, ph, .052, .034, 72, 7, .006, name="pocket", **k), .0032, 9, 12, .03).moved(shift=(0, -h * .185, d / 2 + .016))
    T.append(pk)
    a = np.linspace(-1, 1, 50)
    top = smooth_curve([(-pw * .455, -h * .185 + ph * .20, d / 2 + .040), (-pw * .40, -h * .185 + ph * .36, d / 2 + .0425), (0, -h * .185 + ph * .395, d / 2 + .0450), (pw * .40, -h * .185 + ph * .36, d / 2 + .0425), (pw * .455, -h * .185 + ph * .20, d / 2 + .040)], 50)
    T += zipper(top, (0, 0, 1), pull=.22, name="zipb")
    # side pockets of mesh, handle, strap ends
    for s in (1, -1):
        T.append(soft(box(.115, h * .34, .046, .020, 56, 5, .004, name="mesh", fabric="athletic_mesh", color="#22252a", area=2), .003, 5 + s, 14).moved(np.array([[0, 0, s], [0, 1, 0], [-s, 0, 0]], float), (s * (w / 2 + .012), -h * .30, 0)))
        T.append(tube(smooth_curve([(s * (w / 2 + .002), h * .12, .060), (s * (w / 2 + .010), h * .12, .010), (s * (w / 2 + .004), h * .12, -.050)], 14), oval(.0045, .022, 12, 4), UP, name="webbing", **dark))
        T.append(box(.026, .030, .010, .003, 28, 3, 0, name="lock", fabric="plastic", color="#101113", area=2).moved(np.array([[0, 0, s], [0, 1, 0], [-s, 0, 0]], float), (s * (w / 2 + .013), h * .12, .020)))
    if big:
        T.append(soft(lathe([(0, -.155), (.045, -.155), (.056, -.150), (.060, -.140), (.060, .140), (.056, .150), (.045, .155), (0, .155)], 44, axis=0, name="roll", fabric="nylon", color="#8a5a2c", area=3) if False else tube(np.array([[-.150, 0, 0], [-.05, 0, 0], [.05, 0, 0], [.150, 0, 0]]), oval(.116, .116, 36), UP, name="roll", fabric="nylon", color="#a8612c", area=3), .004, 8, 16).moved(shift=(0, -h / 2 - .052, .010)))
        for x in (-.085, .085):
            T.append(tube(np.c_[np.full(40, x), oval(.124, .128, 40)], oval(.022, .0035, 10, 4), (1, 0, 0), closed=True, name="webbing", **dark).moved(shift=(0, -h / 2 - .050, .010)))
    e = smooth_curve([(-.045, h / 2 - .012, -.050), (-.038, h / 2 + .030, -.056), (0, h / 2 + .042, -.058), (.038, h / 2 + .030, -.056), (.045, h / 2 - .012, -.050)], 30)
    T.append(tube(e, oval(.0060, .024, 12, 4), (0, 0, 1), name="webbing", **dark))
    body_ = stiffen("pack", [p.moved(BACK, c) for p in T])
    S = solid("torso")
    pads = []
    pts = [(.060, 1.408, -.088), (.082, 1.440, -.030), (.096, 1.412, .045), (.106, 1.340, .098), (.120, 1.250, .118), (.134, 1.185, .102)]
    A, NA = ribbon(S, pts, np.interp(np.linspace(0, 1, 70), [0, .15, .75, 1], [.052, .066, .064, .046]), .0030, 70, 9)
    th = np.interp(np.linspace(0, 1, 70), [0, .08, .85, 1], [.006, .015, .013, .006])
    pad = band(A, NA, th, name="pad", soft=.55, **k)
    e0 = A[-1].mean(0)
    B, NB = ribbon(S, [e0 + UP * .030 + FRONT * -.004, e0, (.152, 1.115, .055), (.158, 1.060, -.020), (.140, 1.020 if not big else .985, -.098)], .025, .0040, 40, 5)
    web = band(B, NB, .0024, name="web", **dark)
    M = frame(NB[3, 2], B[6, 2] - B[2, 2])
    lock = box(.024, .040, .0095, .0030, 28, 3, 0, name="lock", fabric="plastic", color="#101113", area=2).moved(M, A[-1].mean(0) + NB[3, 2] * .0060)
    tail, NT = ribbon(S, [e0, e0 + V3(.012, -.060, .004), e0 + V3(.010, -.135, .000)], .022, .0105, 20, 4)
    pads = [pad, web, lock, band(tail, NT, .0018, name="web", **dark)]
    out = body_ + [q for p in pads for q in (p, mirror(p))]

    def paint(cv):
        m = cv.at("body", "pocket", "pad")
        cv.worn(cv.mask, .06, 24)
        t = cv.at("ziptape", "zipbtape")
        cv.H += .0004 * np.sin(cv.X[..., 0] * 0 + cv.noise(30, 1, 2)) * 0
        q = cv.at("zipteeth", "zipbteeth")
        s_ = cv.P[..., 0] * 1.0 + cv.P[..., 1] * 1.0
        cv.H += .0009 * (np.sin(s_ * 2 * np.pi / .0030) > 0) * q
        cv.shade(1 - .55 * q * (np.sin(s_ * 2 * np.pi / .0030) < -.2))
        p = cv.at("pad")
        ac = np.abs(cv.X[..., -2])
        w_ = float(np.percentile(ac[p], 99.5))
        cv.stitch(ac - (w_ - .0050), p & (cv.X[..., -1] > .5), "#8792a0", .0036, .0014, .0008, .0005)
        cv.shade(1 - .35 * p * ease(ac, w_ - .0035, w_ - .0010))
        v = cv.P[..., 1] - (y0 - h * .30)
        cv.stitch(v - .0040, cv.at("body"), "#8792a0", .0036, .0014, .0008, .0005)
        cv.stitch(-v - .0040, cv.at("base"), "#a58a6c", .0036, .0014, .0008, .0005)

    return out, paint


BG = dict(slot="back", moves="cloth", gap=.002, thickness=.002, see_through=True)
PK = _stiff(["pack"], ("cordura", "suede", "webbing", "plastic", "athletic_mesh", "steel", "nylon"))
thing("backpack", "Everyday backpack", tags="school student casual travel", stiff=PK, **BG)(backpack)
thing("backpack_hiking", "Hiking pack with a rolled mat", tags="hiking travel outdoor adventure", args=dict(color="#4d5a3a", base="#2c2f26", big=True), stiff=PK, **BG)(backpack)


def cross_strap(left=True, width=.036, off=.005, lo=(.195, .960), hi=(.092, 1.432), count=280):
    """Strap over one shoulder to the other hip."""
    s = 1 if left else -1
    A, B = V3(-s * lo[0], lo[1], 0), V3(s * hi[0], hi[1], 0)
    d = geom.normalize(B - A)
    n = V3(d[1], -d[0], 0) * s
    return taut(solid("torso"), (A + B) / 2 + FRONT * .01, n, width, off, count, 5, blur=3.0, tight=.96)


def bag(kind="messenger", color="#6a4427"):
    k = dict(fabric="leather_grain" if kind == "messenger" else "canvas", color=color, area=1)
    st = dict(fabric="brass", color="#b99c5e", area=3)
    P, N = cross_strap(True, .036)
    out = [band(P, N, .0034, True, name="strap", **k)]
    w, h, d = .330, .250, .085
    c = V3(-.196 - d / 2 - .008, .900, -.006)
    M = frame(V3(-1, .04, .02), FRONT)
    T = [soft(box(w, h, d, .026, 80, 7, .006, name="body", **k), .0035, 4, 9, .03)]
    v = np.linspace(-1, 1, 25)
    prof = smooth_curve([(0, h * .40, -d * .52), (0, h * .505, -d * .34), (0, h * .545, d * .05), (0, h * .50, d * .46), (0, h * .33, d * .605), (0, 0, d * .635), (0, -h * .23, d * .625)], 46)
    t = np.linspace(0, 1, 46)
    half = (w * .512) * np.where(t < .82, 1, 1 - .10 * ((t - .82) / .18) ** 2)
    X = prof[:, None] + np.stack([half[:, None] * v[None], -.018 * np.abs(v[None]) ** 5 * ease(t, .80, 1)[:, None] * -1.0, -.004 * np.abs(v[None]) ** 8 + .0018 * np.sin(v[None] * 5) * ease(t, .5, 1)[:, None]], -1)
    f = grid(X, name="flap", **k)
    f = f if geom.vertex_normals(f.V, f.F)[-60:, 2].mean() > 0 else f.flipped()
    T += [local(q) for q in shell(f, .0034, 3)]
    for x in (-.090, .090):
        y = np.linspace(.055, -.105, 26)
        z_ = np.interp(y, [-.105, -.060, 0, .055], [d * .60, d * .668, d * .672, d * .655]) + .0010
        Q = np.stack([np.broadcast_to(x + np.linspace(-.0115, .0115, 5), (26, 5)), np.repeat(y[:, None], 5, 1), np.repeat(z_[:, None], 5, 1)], -1)
        T.append(band(Q, np.broadcast_to(FRONT, Q.shape), .0030, name="tongue", **k))
        T += buckle(V3(x, -.070, d * .668 + .0042), np.array([[0, 1, 0], [-1, 0, 0], [0, 0, 1.0]]), .026, .032, .0032, shape=4, **st)
    for x in (-1, 1):
        T.append(tube(np.c_[np.zeros(28), oval(.034, .040, 28, 2.6)] * [1, 1, 1] + [x * (w / 2 + .006), h * .44, 0], oval(.0042, .0042, 9), (1, 0, 0), closed=True, name="ring", **st))
    out += stiffen("bag", [p.moved(M, c) for p in T])
    p, M2 = spot(P, N, row(P, .24), .0045)
    out += buckle(p, M2, .040, .046, .0040, shape=4, **st)

    def paint(cv):
        leather_marks(cv, ("strap", "tongue"), .0036, "#d3bd93", crease=.5)
        m = cv.at("flap")
        u, y = cv.col(0), cv.col(1)
        e = np.minimum(w * .512 - np.abs(u) - .006, np.where(cv.col(2) > 0, y + h * .23 - .006, 1))
        cv.stitch(e, m, "#d3bd93", .0036, .0014, .0009, .0005)
        cv.crease(cv.at("flap", "body") * .45, u, y, .0004, 60, 4, .10)
        cv.worn(cv.at("flap", "body"), .12, 14)
        old_metal(cv, cv.at("buckle", "ring"), .3, 4)

    return out, paint


BS = _stiff(["bag"], ("leather_grain", "canvas", "brass"))
thing("bag_messenger", "Leather messenger bag", tags="office student travel vintage", stiff=BS, **BG)(bag)
thing("bag_canvas", "Canvas shoulder bag", tags="student casual military", args=dict(kind="canvas", color="#6f6b50"), stiff=BS, **BG)(bag)


def quiver():
    k = dict(fabric="leather_worn", color="#5a3820", area=1)
    P, N = cross_strap(False, .034, lo=(.190, 1.010))
    out = [band(P, N, .0036, True, name="strap", **k)]
    a, b = V3(-.120, 1.475, -.150), V3(.085, 1.030, -.138)
    d = geom.normalize(b - a)
    s = np.linspace(0, 1, 34)
    C = a + (b - a) * s[:, None]
    r = np.interp(s, [0, .05, .9, 1], [.100, .094, .076, .066])
    z = geom.normalize(np.cross(d, LEFT))
    tb = tube(C, oval(1, .82, 40), z, scale=np.c_[r, r], caps=False, name="tube", **k)
    T = list(shell(tb if (geom.vertex_normals(tb.V, tb.F) * (tb.V - C.mean(0))).sum() > 0 else tb.flipped(), .0036, 2))
    x = geom.normalize(np.cross(z, d))
    fr = np.stack([np.cross(d, z), d, z], 1)
    for t, h in ((0.006, .012), (.985, .010)):
        q = C[0] + (b - a) * t
        rr = np.interp(t, s, r)
        o = oval(rr + .004, (rr + .004) * .82, 44)
        T.append(tube(q + o[:, :1] * np.cross(d, z) + o[:, 1:] * z, oval(.0060, .0100, 10, 3), d, closed=True, name="rim", **k))
    o = oval(r[-1], r[-1] * .82, 40)
    T.append(cap(b + o[:, :1] * np.cross(d, z) + o[:, 1:] * z, 3, .004, d, name="bottom", **k))
    rng = np.random.default_rng(4)
    shaft, fl = dict(fabric="wood", color="#b08a58", area=2), dict(fabric="feathers", color="#d9d4c8", area=3)
    for i in range(9):
        g = i * 2.399
        o_ = np.sqrt((i + .5) / 9) * .031
        e = np.cross(d, z) * np.cos(g) * o_ + z * np.sin(g) * o_ * .8
        up = geom.normalize(-d + e * 1.8)
        base = a + (b - a) * .55 + e
        tip = a + e * 1.25 + up * (.175 + .035 * rng.random())
        T.append(tube(np.array([base, (base + tip) / 2, tip]), oval(.0072, .0072, 9), z, name="shaft", **shaft))
        T.append(tube(np.array([tip - up * .003, tip + up * .009]), oval(.0084, .0084, 9), z, name="nock", fabric="gloss_plastic", color="#7c2a20", area=3))
        s0 = rng.random() * 2
        for j in range(3):
            w_ = np.cos(s0 + j * 2.094) * geom.normalize(np.cross(up, z)) + np.sin(s0 + j * 2.094) * np.cross(up, geom.normalize(np.cross(up, z)))
            u, v = np.meshgrid(np.linspace(0, 1, 12), np.linspace(0, 1, 5), indexing="ij")
            hh = .0125 * np.interp(np.linspace(0, 1, 12), [0, .12, .8, 1], [.55, 1, .75, .02])[:, None]
            X = tip - up * .018 + (-up)[None, None] * (u * .072)[..., None] + w_[None, None] * (.0034 + hh * v)[..., None] + np.cross(up, w_)[None, None] * (.0016 * v * np.sin(u * 5))[..., None]
            T += list(shell(grid(X, name="feather", **(fl if j else fl | {"color": "#b8452f"})), .0007, 1))
    out += stiffen("quiver", T)
    p, M = spot(P, N, row(P, .05), .0045)
    out += buckle(p, M, .038, .044, .0040, shape=2.4, fabric="brass", color="#a88c52", area=3)

    def paint(cv):
        leather_marks(cv, ("strap",), .0036, "#c3a474", crease=.6)
        m = cv.at("tube", "bottom", "rim")
        cv.worn(m, .16, 18)
        al = (cv.P - a) @ d
        L_ = np.linalg.norm(b - a)
        ang = np.arctan2((cv.P - a) @ np.cross(d, z), (cv.P - a) @ z)
        t = cv.at("tube")
        for q in (.055, .075, L_ - .070, L_ - .050):
            cv.groove(al - q, t, .0009, .0008, .40)
        f = np.abs(((ang / (2 * np.pi) * 10 + (al / .060)) % 1) - .5) * .024
        g = np.abs(((ang / (2 * np.pi) * 10 - (al / .060)) % 1) - .5) * .024
        w = t & (al > .085) & (al < L_ - .080)
        cv.groove(np.minimum(f, g), w, .0007, .0006, .35)
        q = cv.at("feather")
        cv.shade(1 - .22 * q * (np.sin(cv.noise(12, 1, 3) * 3 + al * 2 * np.pi / .0026) > .3))

    return out, paint


thing("quiver", "Quiver with arrows", tags="archer medieval fantasy hunter elf", stiff=_stiff(["quiver"], ("leather_worn", "wood", "feathers", "gloss_plastic")), **BG)(quiver)


# ---------------------------------------------------------------- cape

def cape(color="#5a1720", length=1.05, fur=False, clasp=("polished_gold", "#cfa85a")):
    S = solid("torso")
    nu, nv = 121, 92
    u = np.linspace(-1, 1, nu)
    au = np.abs(u)
    k = dict(fabric="coat_wool", color=color, area=1)
    # each column: from the neck over the shoulder, then straight down behind the arms
    nk = np.stack([np.sin(u * 2.45) * .076, np.interp(au, [0, .35, .7, 1], [1.478, 1.470, 1.440, 1.408]), -.004 + np.interp(au, [0, .4, .7, 1], [-.052, -.040, .012, .064])], 1)
    sh = np.stack([np.sin(u * 1.62) * .150, np.interp(au, [0, .35, .7, 1], [1.405, 1.418, 1.430, 1.404]), np.interp(au, [0, .4, .75, 1], [-.098, -.088, -.030, .020])], 1)
    ed = np.stack([u * .215, np.interp(au, [0, .5, .8, 1], [1.300, 1.310, 1.345, 1.350]), np.interp(au, [0, .5, .8, 1], [-.128, -.125, -.098, -.070])], 1)
    fall = 1.478 - length
    v = np.linspace(0, 1, nv)
    cols = []
    for i in range(nu):
        hem = V3(u[i] * .300, fall + .030 * au[i] ** 2.5, -.175 + .055 * au[i] ** 2)
        mid = ed[i] * .45 + hem * .55
        C = smooth_curve([nk[i], sh[i], ed[i], mid + V3(0, 0, -.004), hem], 200)
        c = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(C, axis=0), axis=1))])
        cols.append(np.stack([np.interp(v * c[-1], c, C[:, j]) for j in range(3)], 1))
    X = np.stack(cols)
    from scipy.ndimage import gaussian_filter1d

    B_ = solid("bust")  # with the round of the shoulders

    def inside(A, off):
        for s, m in ((S, A[..., 1] < 1.215), (B_, (A[..., 1] >= 1.215) & (np.abs(A[..., 0]) < .226) & (A[..., 2] > -.166))):
            A = np.where((m & (s.val(A) < off))[..., None], s.snap(A, off, 5), A)
        return A

    X = inside(X, .008)
    X = gaussian_filter1d(gaussian_filter1d(X, 2.0, axis=1, mode="nearest"), 1.5, axis=0, mode="nearest")
    X = inside(X, .006)
    # folds start at the shoulders and open towards the hem
    g = ease(v, .10, .80)[None]  # few and round, of uneven width: narrow even pleats end in a hem like a saw
    phase = 2 * np.pi * (3.7 * u + .34 * np.sin(u * 4.3 + .7) + .13 * np.sin(u * 9.0 + 2))[:, None] + (1.1 * np.sin(u * 3.1 + 1.3))[:, None] * (v - .75)[None]
    amp = (.041 * g ** 1.25) * (.74 + .26 * np.sin(u * 5.3 + 1))[:, None]
    X[..., 2] += -amp * (.55 + .45 * np.sin(phase)) + amp * .35
    X[..., 0] += amp * .20 * np.cos(phase)
    X = np.concatenate([X, np.stack(np.broadcast_arrays(u[:, None], v[None] * length), -1)], -1)
    c = grid(X, name="cloth", **k)
    c = c if geom.vertex_normals(c.V, c.F)[:, 2].mean() < 0 else c.flipped()
    o, i_ = shell(c, .0032, 3, inner="lining")
    out = [o, dataclasses.replace(i_, fabric="satin", color="#1d1416" if not fur else "#3a2a20", area=2)]
    # collar edge and clasp
    e = X[:, 0, :3]
    N = geom.normalize(geom.vertex_normals(c.V, c.F).reshape(nu, nv, 3)[:, 0])
    if fur:
        z = X[:, :16, :3].reshape(-1, 3)
        C = X[:, 5, :3] + geom.normalize(geom.vertex_normals(c.V, c.F).reshape(nu, nv, 3)[:, 5]) * .012
        out.append(tube(gaussian_filter1d(C, 2, axis=0, mode="nearest"), oval(.082, .034, 22, 2.2), geom.normalize(geom.vertex_normals(c.V, c.F).reshape(nu, nv, 3)[:, 5]), scale=np.interp(u, [-1, -.9, .9, 1], [.55, 1, 1, .55]), name="fur", fabric="fur_long", color="#6f5a45", area=3))
    m = dict(fabric=clasp[0], color=clasp[1], area=3)
    for s in (0, -1):
        p, n = X[s, 2, :3] + V3(0, -.004, 0), geom.normalize(V3(np.sign(X[s, 2, 0]) * .25, .25, 1))
        out.append(lathe([(0, .0052), (.0060, .0050), (.0100, .0034), (.0150, .0030), (.0170, .0018), (.0172, 0), (.0150, -.0015)], 40, name="clasp", **m).moved(np.stack([geom.normalize(np.cross(n, UP)), n, np.cross(geom.normalize(np.cross(n, UP)), n)], 1), p + n * .008))
    from outfit_things import links

    A, B = X[0, 2, :3] + V3(0, -.006, .016), X[-1, 2, :3] + V3(0, -.006, .016)
    t = np.linspace(0, 1, 60)[:, None]
    L = A + (B - A) * t - UP * (.030 * np.sin(np.pi * t)) + FRONT * (.010 * np.sin(np.pi * t))
    out.append(links(L, np.tile(FRONT, (60, 1)), .0105, .0078, .0018, closed=False, name="chain", **m))

    def paint(cv):
        m = cv.at("cloth")
        a, b_ = cv.col(0), cv.col(1)
        e = np.minimum((1 - np.abs(a)) * .27, np.minimum(b_, length - b_)) - .016
        cv.stitch(e, m, "#%02x%02x%02x" % tuple(int(min(255, int(color[i:i + 2], 16) * 1.25 + 14)) for i in (1, 3, 5)), .0040, .0016, .0009, .0006)
        cv.shade(1 - .10 * m * ease(b_, length * .82, length))
        q = cv.at("clasp")
        r = np.hypot(cv.P[..., 0] - np.sign(cv.P[..., 0]) * abs(X[0, 2, 0]), cv.P[..., 1] - X[0, 2, 1])
        cv.H += .0006 * np.sin(r * 2 * np.pi / .0042) * q
        old_metal(cv, cv.at("clasp", "chain"), .3, 4)

    return out, paint


CP = dict(slot="back", moves="cloth", gap=.004, thickness=.003)
thing("cape_red", "Dark red cape", tags="knight royal medieval fantasy", **CP)(cape)
thing("cape_travel", "Travelling cape", tags="fantasy ranger medieval adventurer", args=dict(color="#39402f", length=.95, clasp=("brass", "#8f7a4a")), **CP)(cape)
thing("cape_fur", "Cape with fur collar", tags="king viking winter northern fantasy", args=dict(color="#2b2f3a", length=1.12, fur=True), **CP)(cape)
