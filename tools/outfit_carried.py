"""Things in the hand: lamps, books, bags, tools, firearms of invented make and small things. Frame and helpers: outfit_handheld.py."""
from outfit_handheld import *  # noqa: F403
from outfit_handheld import BRASS, DARK, GOLD, HIDE, IRON, OAK, STEEL, V3, X_, Y_, Z_, at_, ball, box, bumps, cap, crossguard, cv2, dataclasses, ease, edge_light, geom, grid, held, join, lathe, np, outline, oval, plate, rod, rounded, seen, shaft, shell, slab, smooth_curve, studs, tube, turn_to, turned, used, wedge, wood, wrap  # noqa: E402

# an arm that hangs: what hangs from the fist is drawn upright with u to the front, v up (0 = the fist), w to the leg
HANG = np.stack([Y_, -X_, Z_], 1)
up_ = lambda parts, M=HANG: [q.moved(M) for p in parts for q in (p if isinstance(p, (list, tuple)) else [p])]
UVW = lambda cv, M=HANG: at_(cv) @ M


def handle(half, drop, r=.0095, name="handle", **k):
    """Carrying handle: its middle goes through the fist, its ends come down to v = -drop."""
    C = smooth_curve([(-half, -drop, 0), (-half * .97, -drop * .45, 0), (-half * .66, -.002, 0), (0, 0, 0), (half * .66, -.002, 0), (half * .97, -drop * .45, 0), (half, -drop, 0)], 44)
    s = np.linspace(-1, 1, 44)
    q = r * np.interp(np.abs(s), [0, .5, .8, 1], [1.12, 1.05, .78, .62])
    return tube(C, oval(2, 2, 16, 2.4), Z_, scale=np.c_[q, q], name=name, **(HIDE | k))


# ---------------------------------------------------------------- lamps

LAMP = seen((-1, .0, .22), (.2, -.22, 1))
_e = geom.normalize(V3(1, 0, -.22))
LAMP = LAMP @ np.stack([_e, Y_, np.cross(_e, Y_)], 1)  # drawn upright, u along the grip


@held("lantern", "Oil lantern", "lantern lamp light oil-lamp watchman night miner camping storm hurricane lighthouse keeper explorer", carry="lantern", tip=.40, glows={"flame": 5.0}, lod=(7500, 1700, 460), texel=.0002)
def lantern():
    b = -.115  # top of the lamp
    k = dict(fabric="battered_steel", color="#3c4a46", area=1)
    out = [turned([(0, -.292), (.060, -.292), (.066, -.287), (.066, -.262), (.060, -.252), (.040, -.246), (.038, -.232), (.030, -.228), (.020, -.226), (0, -.226)], Y_, (0, b + .018, 0), 40, name="base", **k)]
    out.append(turned([(.036, 0), (.047, .004), (.050, .012), (.045, .024), (.028, .038), (.026, .060), (.031, .063), (.031, .070), (.015, .078), (0, .079)], Y_, (0, b - .062, 0), 36, name="hood", **k))
    out.append(turned([(.038, -.212), (.045, -.195), (.0525, -.165), (.0545, -.145), (.050, -.115), (.040, -.088), (.036, -.074)], Y_, (0, b + .012, 0), 40, name="glass", fabric="glass", color="#e9efe6", area=0, opacity=.16, region="glass"))
    for s in (1, -1):  # two tubes carry the air to the burner
        C = smooth_curve([(s * .058, b - .262, 0), (s * .078, b - .235, 0), (s * .0815, b - .15, 0), (s * .078, b - .045, 0), (s * .050, b - .020, 0), (s * .022, b - .022, 0)], 40)
        out.append(tube(C, oval(.0125, .0105, 12), Z_, name="tube", **k))
        out.append(turned([(.0, 0), (.0085, 0), (.009, .003), (.0085, .006), (0, .006)], V3(s, 0, 0), (s * .083, b - .062, 0), 16, name="tube", **IRON))
    a = np.linspace(-np.pi * .5 - .02, np.pi * .5 + .02, 60)
    bail = np.c_[np.sin(a) * .084, (b - .062) + .177 * np.clip(np.cos(a), 0, 1) ** .55, 0 * a]
    out.append(tube(smooth_curve(bail[::4], 60), oval(.0036, .0036, 8), Z_, name="bail", **IRON))
    out.append(turned([(.0085, -.050), (.0108, -.046), (.0118, 0), (.0108, .046), (.0085, .050)], X_, (0, .0, 0), 20, name="grip", **OAK | {"area": 2}))
    for y in (-.112, -.150, -.188):  # wire cage
        r = float(np.interp(y, [-.212, -.165, -.145, -.088], [.041, .0555, .0575, .043])) + .001
        c = np.linspace(0, 2 * np.pi, 48, endpoint=False)
        out.append(tube(np.c_[np.sin(c) * r, 0 * c + y + b + .012, np.cos(c) * r], oval(.0022, .0022, 6), Y_, closed=True, name="wire", **IRON))
    out.append(turned([(0, -.218), (.0125, -.216), (.0135, -.206), (.010, -.200), (.0035, -.199), (.0035, -.193), (0, -.192)], Y_, (0, b + .012, 0), 20, name="burner", **BRASS))
    f = lathe([(0, -.196), (.0062, -.188), (.0095, -.176), (.0082, -.160), (.0040, -.141), (0, -.122)], 16, name="flame", fabric="plastic", color="#ffd27a", area=0, region="flame")
    f.X[:, 1] += b + .012
    f.X[:, 2] *= .55
    out.append(f)
    out.append(turned([(.004, 0), (.0062, .001), (.0062, .010), (.004, .011)], V3(0, 0, 1), (0, b - .248, .060), 14, name="cap", **BRASS))

    def paint(cv):
        m = cv.at("base", "hood", "tube")
        used(cv, m, .45, 4, .55)
        used(cv, cv.at("bail", "wire", "burner", "cap"), .4, 5, .3)
        wood(cv, cv.at("grip"), LAMP @ X_, 3)
        L = UVW(cv, LAMP)
        g = cv.at("glass")
        soot = ease(L[..., 1], b - .12, b - .062) * g
        cv.shade(1 - .6 * soot)
        cv.O = np.where(g, np.clip(.13 + .5 * soot + .05 * cv.noise(30, 3, 2), 0, 1), cv.O).astype(np.float32)
        f_ = cv.at("flame")
        w = ease(L[..., 1], b - .19, b - .14)[..., None]
        cv.C = np.where(f_[..., None], np.array([1.0, .52, .16]) * (1 - w) + np.array([1.0, .86, .55]) * w, cv.C).astype(np.float32)
        for y in (-.262, -.274):
            cv.groove(L[..., 1] - (b + .018 + y + .0), cv.at("base"), .0011, .0006, .35)

    return up_(out, LAMP), paint


@held("torch", "Torch with glowing head", "torch flambeau fire dungeon explorer adventurer mob villager medieval light brand", carry="raise", tip=.30, glows={"ember": 4.0}, lod=(6000, 1400, 400))
def torch():
    out = [bumps(shaft(-.265, .20, (.0125, .0140, .0165), 1.0, bend=.004, n=20, **DARK), .0022, (40, 12, 40), 3)]
    t = np.linspace(0, 1, 40)
    r = np.interp(t, [0, .06, .30, .70, .92, 1], [.0165, .0250, .0335, .0360, .0270, .0])
    p = lathe(np.c_[r, .150 + .165 * t], 40, name="head", fabric="burlap", color="#3b2c20", area=2, region="ember")
    L = p.V
    a = np.arctan2(L[:, 0], L[:, 2]) / (2 * np.pi)
    lay = np.abs(((L[:, 1] - .15) / .026 + a) % 1 - .5) * 2
    k = geom.normalize(L * [1, 0, 1])
    p.X[:, :3] -= k * (.0040 * np.clip((lay - .5) / .5, 0, 1) ** 2)[:, None]
    out.append(bumps(p, .0050, 55, 5))
    for i in range(3):
        b = i * 2.1
        c = np.linspace(0, 2 * np.pi, 40, endpoint=False)
        y = .168 + i * .040
        rr = float(np.interp((y - .15) / .165, t, r)) + .0020
        out.append(tube(np.c_[np.sin(c) * rr, y + .008 * np.sin(c + b), np.cos(c) * rr], oval(.0030, .0030, 6), Y_, closed=True, name="wire", **IRON))

    def paint(cv):
        wood(cv, cv.at("shaft"), Y_, 4, .5, .0005)
        L = at_(cv)
        cv.shade(1 - .75 * cv.at("shaft") * ease(L[..., 1], .02, .17))
        h = cv.at("head")
        n = cv.noise(42, 5, 3)
        cv.C = np.where(h[..., None], np.array([.050, .040, .036]) * (1 + .5 * n[..., None]), cv.C)
        crack = np.exp(-(np.abs(cv.noise(58, 4, 8)) / .035) ** 2) + .8 * np.exp(-(np.abs(cv.noise(24, 3, 12)) / .05) ** 2)
        w = np.clip(crack, 0, 1) * ease(L[..., 1], .165, .27) * h
        glow = np.stack([.15 + .85 * w, .02 + .38 * w ** 1.6, .002 + .09 * w ** 3], -1)
        cv.C = (cv.C + (glow - cv.C) * np.clip(w * 1.3, 0, 1)[..., None]).astype(np.float32)
        cv.H += h * (.0009 * n - .0008 * w)
        used(cv, cv.at("wire"), .5, 3, .6)

    return out, paint


# ---------------------------------------------------------------- paper

@held("book", "Leather-bound book", "book tome spellbook notebook bible scholar student teacher librarian wizard monk priest reader novel diary journal", carry="hang", hand="phone", as_="book", lod=(3000, 900, 300), texel=.00018)
def book():
    W, H, T = .150, .215, .036  # width, height, thickness
    z0 = .004
    u = np.linspace(-1, 1, 17)
    k = dict(fabric="leather_worn", color="#5a1f1a", area=1)
    # the cover in cross-section (x: from the front edge of the pages to the spine): two boards and a round back
    e = .0032
    a = np.linspace(-np.pi / 2, np.pi / 2, 11)
    prof = [(-W / 2, -T / 2 - e), (W / 2 - .010, -T / 2 - e)] + [(W / 2 - .008 + .014 * np.cos(q), (T / 2 + e) * np.sin(q)) for q in a] + [(W / 2 - .010, T / 2 + e), (-W / 2, T / 2 + e)]
    inn = [(-W / 2, T / 2), (W / 2 - .010, T / 2)] + [(W / 2 - .010 + .011 * np.cos(q), (T / 2) * np.sin(q)) for q in a[::-1]] + [(W / 2 - .010, -T / 2), (-W / 2, -T / 2)]
    L = np.array(prof + inn)
    y = np.array([-H / 2, -H / 2 + .0010, 0, H / 2 - .0010, H / 2])
    g = np.array([.985, 1, 1, 1, .985])
    P = np.stack([np.c_[L[:, 0] * q, 0 * L[:, 0] + h, L[:, 1]] for h, q in zip(y, g)], 1)
    cover = grid(P, loop=True, name="cover", **k).outward()
    n, m = len(prof), len(L)
    lids = []
    for j, s in ((0, -1), (-1, 1)):
        q = P[:, j]
        lids.append(grid(np.stack([q[:n], q[n:][::-1]]), name="cover", **k))
        lids[-1] = lids[-1] if geom.vertex_normals(lids[-1].V, lids[-1].F)[:, 1].mean() * s > 0 else lids[-1].flipped()
    paper = slab(W - .008, H - .012, T, (-.002, 0, 0), .003, name="pages", fabric="poplin", color="#d9cdb0", area=3, rings=2)
    out = [join([cover] + lids), paper]
    for h in (-.36, -.18, .18, .36):  # bands on the back
        c = np.array([(W / 2 - .008 + .0155 * np.cos(q), h * H, (T / 2 + e) * 1.02 * np.sin(q)) for q in a])
        out.append(tube(c, oval(.0050, .0030, 8), Y_, name="band", **k))
    out = [p.moved(np.stack([X_, Y_, Z_], 1), (-.026, .004, z0)) for p in out]  # the back lies in the bend of the fingers

    def paint(cv):
        L = at_(cv) - [-.026, .004, z0]
        c = cv.at("cover", "band")
        cv.worn(c, .22, 18)
        cv.crease(c * .6, L[..., 1], L[..., 0], .0003, 160, 5, .12)
        side = c & (np.abs(L[..., 2]) > T / 2 + .0010) & (L[..., 0] < W / 2 - .012)
        d = np.minimum(np.minimum(L[..., 0] + W / 2, W / 2 - .014 - L[..., 0]), H / 2 - np.abs(L[..., 1]))
        for x, w in ((.010, .0007), (.0135, .0004)):
            f = np.exp(-((d - x) / w) ** 2) * side
            cv.C += (np.array([.70, .53, .24], np.float32) - cv.C) * f[..., None] * .9
            cv.H -= .0003 * f
        r = np.hypot(L[..., 0] + .006, L[..., 1])
        s = np.abs(np.abs(((np.arctan2(L[..., 0] + .006, L[..., 1]) / (np.pi / 4)) % 1) - .5) * 2 * .012 + .010 - r)
        f = (np.exp(-((r - .030) / .0007) ** 2) + np.exp(-(s / .0008) ** 2) * (r < .028)) * side
        cv.C += (np.array([.70, .53, .24], np.float32) - cv.C) * np.clip(f, 0, 1)[..., None] * .9
        back = c & (L[..., 0] > W / 2 - .006) & (np.abs(L[..., 1]) < H * .15) & (np.abs(L[..., 2]) < T * .36)
        cv.fill(back, "#2a1210")
        cv.shade(1 + (d < .004) * side * .35 * np.clip(cv.noise(60, 3, 6) + .3, 0, 1))
        p = cv.at("pages")
        lines = cv.noise(1.0, 2, 4, L * [6, 6, 2600])
        cv.shade(1 + p * (.12 * lines + .06 * cv.noise(14, 3, 3)) - p * .10)
        cv.H += p * .00012 * lines

    return out, paint


@held("clipboard", "Clipboard with a form", "clipboard form inspector nurse doctor manager coach surveyor delivery warehouse office checklist list", carry="cradle", side="left", hand="phone", slot="held_left", as_="book", lod=(2600, 800, 300), texel=.00022)
def clipboard():
    W, H = .228, .318
    k = dict(fabric="wood", color="#8a5d36", area=1)
    L = rounded(W, H, .012, 40)
    out = [plate(L, .0032, .3, 2, name="board", **k)]
    s = plate(rounded(W - .018, H - .030, .001, 24), .0014, .2, 1, name="paper", fabric="poplin", color="#f1efe8", area=2)
    s.X[:, 1] -= .008
    s.X[:, 2] += .0024
    s.X[:, 2] += .0040 * np.clip((-s.X[:, 1] - .10) / .06, 0, 1) ** 2 * np.clip(s.X[:, 0] / .1, 0, 1)  # one corner curls up
    out.append(s)
    c = [slab(.104, .026, .0030, (0, H / 2 - .016, .0040), .0040, name="clip", **STEEL)]
    c.append(rod((-.046, H / 2 - .006, .0072), (.046, H / 2 - .006, .0072), .0045, 14, 2, name="clip", **STEEL))
    v = np.linspace(-1, 1, 21)
    lip = np.stack([np.stack([v * .046 * q, H / 2 + y + .003 * np.abs(v) ** 3, np.full(21, z)], 1) for q, y, z in ((1, -.028, .0044), (1.0, -.018, .0080), (.92, -.006, .0135), (.78, .008, .0165), (.62, .018, .0155))], 1)
    q = grid(lip, name="clip", **STEEL)
    q = q if geom.vertex_normals(q.V, q.F)[:, 2].mean() > 0 else q.flipped()
    out += c + list(shell(q, .0011, 2))
    pen = rod((.060, -.060, .0068), (.088, .072, .0068), (.0010, .0036, .0040, .0040, .0036), 12, 8, name="pen", fabric="gloss_plastic", color="#1f3560", area=3)
    out.append(pen)
    M = np.stack([X_, Y_, Z_], 1)
    c0 = V3(-.062, .035, -.007)
    out = [p.moved(M, c0) for p in out]

    def paint(cv):
        L = at_(cv) - c0
        b = cv.at("board")
        cv.C = np.where(b[..., None], cv.C * (1 + .20 * cv.noise(420, 3, 3) + .12 * cv.noise(60, 3, 4))[..., None], cv.C).astype(np.float32)  # pressed board
        p = cv.at("paper") & (L[..., 2] > .0024)
        x, y = L[..., 0], L[..., 1]
        ink = np.zeros(cv.mask.shape, np.float32)
        ink = np.maximum(ink, np.exp(-((y - .108) / .0032) ** 6) * (np.abs(x + .030) < .055))
        for i, h in enumerate(np.arange(.086, -.150, -.0145)):
            ink = np.maximum(ink, .55 * np.exp(-((y - h) / .0005) ** 2) * (np.abs(x + .004) < .092))
            word = (cv.noise(1.0, 2, 40 + i, np.stack([x * 150, 0 * x + i, 0 * x], -1)) > -.12) & (np.abs(y - h - .0045) < .0017) & (x > -.066) & (x < -.066 + .045 + .08 * ((i * 37) % 10) / 10)
            ink = np.maximum(ink, .75 * word)
            bx = np.maximum(np.abs(x + .082), np.abs(y - h - .0050))
            ink = np.maximum(ink, .8 * (np.abs(bx - .0036) < .0006))
            if i % 3 != 1:
                tick = np.abs((y - h - .0040) - np.where(x + .083 < 0, -(x + .083) * 1.0, (x + .083) * 1.6)) < .0009
                ink = np.maximum(ink, .95 * (tick & (np.abs(x + .081) < .0052) & (y - h < .0125) & (y > h)))
        cv.C += (np.array([.10, .12, .20], np.float32) - cv.C) * (ink * p)[..., None]
        used(cv, cv.at("clip"), .25, 3)

    return out, paint


@held("phone", "Mobile phone", "phone smartphone cellphone mobile cell telephone texting selfie screen", carry="phone", hand="phone", as_="phone", glows={"screen": 1.2}, lod=(2400, 700, 260), texel=.00012)
def phone():
    w, h, d = .0725, .150, .0082
    k = dict(fabric="gloss_plastic", color="#1b1c20", area=1)
    body = box(w, h, d, .0040, 48, 4, 0, name="body", **k)
    L = rounded(w, h, .0115, 48)
    e = d / 2
    rows = [np.c_[L * [1 - 2 * q / w, 1 - 2 * q / h], np.full(48, z)] for q, z in ((.0022, -e), (.0005, -e + .0016), (0, 0), (.0005, e - .0016), (.0022, e))]
    side = grid(np.stack(rows, 1), loop=True, name="frame", fabric="black_metal", color="#3b3d42", area=3).outward()
    back, glass = cap(rows[0], 3, 0, (0, 0, -1), name="body", **k), cap(rows[-1], 4, 0, (0, 0, 1), name="screen", region="screen", fabric="glass", color="#101820", area=0)
    out = [side, back, glass]
    out.append(slab(.030, .034, .0022, (w / 2 - .0215, h / 2 - .0235, -e - .0008), .0009, name="camera", rings=2, **k))
    for i, (x, y) in enumerate(((-.0065, .0070), (-.0065, -.0070), (.0070, 0))):
        out.append(turned([(0, 0), (.0046, 0), (.0056, .0004), (.0058, .0014), (.0050, .0018)], Z_, (w / 2 - .0215 + x, h / 2 - .0235 + y, -e - .0034), 22, name="lens", fabric="glass", color="#0a0b10", area=0))
    out.append(slab(.0014, .012, .0026, (-w / 2 - .0003, .030, 0), .0006, name="frame", rings=2, fabric="black_metal", color="#3b3d42", area=3))
    c0 = V3(.024, 0, -.0055)
    M = np.stack([-Y_, X_, Z_], 1)  # its top looks to the fingertips, the glass out of the palm
    out = [p.moved(M, c0) for p in out]
    del body

    def paint(cv):
        L = (at_(cv) - c0) @ M
        s = cv.at("screen")
        x, y = L[..., 0], L[..., 1]
        inner = s & (np.abs(x) < w / 2 - .0035) & (np.abs(y) < h / 2 - .0035)
        sky = np.clip((y + h / 2) / h, 0, 1)[..., None]
        img = np.array([.05, .10, .22]) * (1 - sky) + np.array([.16, .38, .62]) * sky
        for i in range(5):  # messages
            yy, own = .040 - i * .0215, i % 2
            wd = (.030, .024, .033, .020, .028)[i]
            cx = (w / 2 - .007 - wd / 2) if own else (-w / 2 + .007 + wd / 2)
            q = np.maximum(np.abs(x - cx) - wd / 2, np.abs(y - yy) - .0070) < 0
            img = np.where(q[..., None], np.array([.25, .62, .95]) if own else np.array([.86, .88, .92]), img)
            for j in (.0026, -.0026):
                t = (np.abs(y - yy - j) < .0009) & (np.abs(x - cx) < wd / 2 - .004 - (.006 if j < 0 else 0))
                img = np.where(t[..., None], img * .45, img)
        img = np.where((np.abs(y - .0650) < .0045)[..., None], np.array([.10, .16, .30]), img)
        cv.C = np.where(s[..., None], np.where(inner[..., None], img, .012), cv.C).astype(np.float32)
        cv.worn(cv.at("body"), .05, 40)

    return out, paint


# ---------------------------------------------------------------- bags

def _case(cv, m, L, w, h, seam, thread):
    cv.worn(m, .16, 16)
    cv.crease(m * .55, L[..., 0], L[..., 1], .0004, 90, 5, .12)
    d = np.minimum(w / 2 - np.abs(L[..., 0]), h / 2 - np.abs(L[..., 1]))
    cv.stitch(d - seam, m, thread, .0040, .0014, .0009, .0004)
    cv.shade(1 + m * .22 * np.exp(-(d / .006) ** 2))


@held("briefcase", "Leather briefcase", "briefcase attache case office lawyer detective businessman businesswoman salaryman banker agent spy work-bag doctor", carry="hang", hand="grip", tip=.335, lod=(5500, 1300, 380))
def briefcase():
    W, H, D, y0 = .405, .285, .098, -.038
    k = dict(fabric="leather_grain", color="#4a2817", area=1)
    c = V3(0, y0 - H / 2, 0)
    body = box(W, H, D, .020, 72, 5, .0025, name="body", **k)
    out = [body.moved(shift=c)]
    # the flap comes from the back over the top and down the front (the side away from the leg)
    u = np.linspace(-1, 1, 33)
    P = smooth_curve([(H / 2 - .050, D / 2 + .0030), (H / 2 - .008, D / 2 + .0030), (H / 2 + .0035, D / 2 - .012), (H / 2 + .0040, 0), (H / 2 + .0035, -D / 2 + .012), (H / 2 - .010, -D / 2 - .0045), (H * .22, -D / 2 - .0062), (-H * .10, -D / 2 - .0062)], 60)
    low = 1 - .05 * np.abs(u) ** 8
    X = np.stack([np.stack([u * (W / 2 + .001) * (1 - .035 * ease(j / 59, .88, 1.0) * 0), P[j, 0] + .012 * np.abs(u) ** 10 * ease(j / 59, .85, 1), np.full(33, P[j, 1])], 1) for j in range(60)], 0)
    f = grid(X, name="flap", **k)
    o = geom.vertex_normals(f.V, f.F)
    f = f if (o[:, 2] * np.sign(f.V[:, 2])).mean() > 0 else f.flipped()
    out += [p.moved(shift=c) for p in shell(f, .0030, 3)]
    for s in (1, -1):  # straps with buckles
        a = np.stack([np.stack([s * .112 + np.linspace(-.0135, .0135, 5), np.full(5, y), np.full(5, z)], 1) for y, z in smooth_curve([(H / 2 + .0060, -D / 2 + .012), (H / 2 - .010, -D / 2 - .0070), (H * .22, -D / 2 - .0088), (-H * .10, -D / 2 - .0092), (-H * .27, -D / 2 - .0075)], 34)])
        q = grid(a, name="strap", **k | {"color": "#3a1e11"})
        q = q if geom.vertex_normals(q.V, q.F)[:, 2].mean() < 0 else q.flipped()
        out += [p.moved(shift=c) for p in shell(q, .0026, 2)]
        out.append(tube(np.c_[oval(.040, .034, 28, 5), np.zeros(28)], oval(.0036, .0030, 8), Z_, closed=True, name="buckle", **BRASS).moved(shift=c + V3(s * .112, -H * .13, -D / 2 - .0125)))
        out.append(rod((s * .112, -H * .13 - .016, -D / 2 - .0130), (s * .112, -H * .13 + .017, -D / 2 - .0130), .0014, 8, name="buckle", **BRASS).moved(shift=c))
        out.append(turned([(.0095, -.006), (.0112, -.004), (.0112, .004), (.0095, .006)], X_, (s * .066, y0 + .0065, 0), 20, name="ring", **BRASS))
        out.append(slab(.026, .012, .030, (s * .066, y0 + .0015, 0), .004, name="strap", **k | {"color": "#3a1e11"}))
        out.append(studs(np.array([[s * (W / 2 - .02), y0 - H - .0005, z] for z in (.030, -.030)]), np.tile(-Y_, (2, 1)), .0060, .0040, 12, "dome", name="foot", **BRASS))
    out.append(handle(.066, .030, .0098, **{"color": "#3a1e11", "area": 1}))

    def paint(cv):
        L = UVW(cv) - c
        m = cv.at("body", "flap")
        _case(cv, m, L, W, H, .0075, "#c9a877")
        f_ = cv.at("flap")
        cv.stitch(L[..., 1] + H * .10 - .0085, f_ & (L[..., 2] < 0), "#c9a877", .0040, .0014, .0009, .0004)
        s = cv.at("strap", "handle")
        cv.worn(s, .15, 40)
        ac = np.abs(np.abs(L[..., 0]) - .112)
        cv.stitch(ac - .0100, cv.at("strap") & (ac < .014), "#c9a877", .0036, .0013, .0008, .0003)
        used(cv, cv.at("buckle", "ring", "foot"), .32, 4)

    return up_(out), paint


@held("suitcase", "Old travelling suitcase", "suitcase luggage trunk travel traveller tourist vintage refugee emigrant salesman holiday valise", carry="hang", hand="grip", tip=.425, lod=(6000, 1400, 400), texel=.00032)
def suitcase():
    W, H, D, y0 = .56, .375, .165, -.040
    c = V3(0, y0 - H / 2, 0)
    k = dict(fabric="leather_worn", color="#7a4e2c", area=1)
    trim = dict(fabric="leather_worn", color="#3f2415", area=2)
    out = [box(W, H, D, .016, 88, 5, .0035, name="body", **k).moved(shift=c)]
    L = rounded(W + .0025, H + .0025, .017, 88)
    out.append(tube(np.c_[L, np.zeros(88)], oval(.0045, .0170, 10, 4), Z_, closed=True, name="rail", **trim).moved(shift=c))
    a = np.linspace(0, 1, 6)
    for sx in (1, -1):
        for sy in (1, -1):
            for sz in (1, -1):  # corner caps
                q = np.linspace(0, np.pi / 2, 9)
                r = np.array([.0, .025, .048, .060])
                e = .016
                ring = []
                for z_, rr in ((D / 2 + .0012, .060), (D / 2 + .0016, .040), (D / 2 + .0010, .020), (D / 2 - .003, .004)):
                    ring.append(np.stack([W / 2 + .0016 - np.cos(q) * rr * 1.0, H / 2 + .0016 - np.sin(q) * rr * 1.0, np.full(9, z_)], 1))
                ring.append(np.stack([W / 2 + .0018 - np.cos(q) * .0035, H / 2 + .0018 - np.sin(q) * .0035, np.full(9, D / 2 - .014)], 1))
                X = np.stack(ring, 1) * [sx, sy, sz]
                g = grid(X, name="corner", **trim)
                g = g if (geom.vertex_normals(g.V, g.F) * [sx, sy, sz]).sum(1).mean() > 0 else g.flipped()
                out.append(g.moved(shift=c))
    for s in (1, -1):
        P = np.c_[np.full(88, s * .165), np.zeros((88, 2))]
        R = rounded(D + .010, H + .010, .018, 88)
        P[:, 1], P[:, 2] = R[:, 1], R[:, 0]
        out.append(tube(P, oval(.028, .0040, 10, 4), np.c_[0 * P[:, 0], geom.normalize(P * [0, 1, 1])[:, 1:]], closed=True, name="strap", **trim).moved(shift=c))
        out.append(tube(np.c_[oval(.040, .034, 28, 5), np.zeros(28)], oval(.0038, .0032, 8), Z_, closed=True, name="buckle", **BRASS).moved(shift=c + V3(s * .165, .070, -D / 2 - .0085)))
        out.append(rod((s * .165, .054, -D / 2 - .0090), (s * .165, .087, -D / 2 - .0090), .0015, 8, name="buckle", **BRASS).moved(shift=c))
        out.append(slab(.034, .030, .0060, c + V3(s * .110, H / 2 - .004, -D / 2 - .0030), .0040, name="lock", **BRASS))
        out.append(turned([(.0100, -.007), (.0118, -.005), (.0118, .005), (.0100, .007)], X_, (s * .068, y0 + .0085, 0), 20, name="buckle", **BRASS))
        out.append(slab(.030, .012, .034, (s * .068, y0 + .003, 0), .004, name="strap2", **trim))
    out.append(handle(.068, .031, .0108, **trim | {"area": 2}))

    def paint(cv):
        L = UVW(cv) - c
        b = cv.at("body")
        _case(cv, b, L, W, H, .011, "#d6bd93")
        scuff = np.clip((cv.noise(9, 5, 7) - .08) * 3, 0, 1) * np.clip(cv.noise(90, 3, 8) + .4, 0, 1)
        cv.C += (np.array([.62, .45, .30], np.float32) - cv.C) * (b * scuff * .35)[..., None]
        cv.worn(cv.at("corner", "strap", "rail", "handle"), .2, 30)
        used(cv, cv.at("buckle", "lock"), .42, 4, .12)
        lk = cv.at("lock")
        cv.fill(lk & (np.hypot(np.abs(L[..., 0]) - .110, L[..., 1] - H / 2 + .008) < .0024), "#1a1510")

    return up_(out), paint


@held("basket", "Wicker basket", "basket wicker picnic market farmer peasant shopping harvest gathering berries village flower-girl", carry="hang", hand="grip", tip=.345, lod=(7000, 1600, 440), texel=.00034)
def basket():
    n = 72
    a = np.arange(n) / n * 2 * np.pi
    y = np.array([-.335, -.335, -.325, -.27, -.20, -.15])
    s = np.array([.0, .84, .90, .97, 1.03, 1.08])
    base = np.stack([np.sin(a) * .185, 0 * a, np.cos(a) * .115], 1)
    k = dict(fabric="straw", color="#a5763f", area=1)
    t = np.linspace(0, 1, 20)
    yy, ss = np.interp(t, np.linspace(0, 1, 6), y), np.interp(t, np.linspace(0, 1, 6), s)
    P = np.stack([base * [q, 1, q] + [0, h, 0] for h, q in zip(yy, ss)], 1)
    out = [grid(P[:, 4:], loop=True, name="wall", **k).outward()]
    bot = cap(P[:, 4], 4, 0, (0, -1, 0), name="floor", **k)
    out.append(bot)
    I = P[:, 4:] * [.955, 1, .93] + [0, .004, 0]
    out.append(grid(I, loop=True, name="wall_in", **k).outward().flipped())
    out.append(cap(I[:, 0], 4, 0, (0, 1, 0), name="floor_in", **k))
    c = P[:, -1] * [.985, 1, .975]
    tw = [tube(c + np.stack([0 * a, .0042 * np.sin(a * 18 + q), 0 * a], 1) + geom.normalize(c * [1, 0, 1]) * (.0042 * np.cos(a * 18 + q))[:, None], oval(.0085, .0085, 8), Y_, closed=True, name="rim", **k) for q in (0, np.pi)]
    out += tw
    v = np.linspace(-1, 1, 90)
    arch = np.c_[v * .196 * (1 - .0 * v), -.150 + .150 * (1 - np.abs(v) ** 2.6) ** .62, 0 * v]
    arch[0, 1] = arch[-1, 1] = -.175
    arch = smooth_curve(arch[::6].tolist() + [arch[-1].tolist()], 120)
    N = geom.normalize(np.gradient(arch, axis=0))
    side = np.cross(N, Z_)
    w = np.linspace(0, 26 * np.pi, 120)
    for q in (0, np.pi):
        out.append(tube(arch + (np.cos(w + q)[:, None] * side + np.sin(w + q)[:, None] * Z_) * .0046, oval(.0088, .0088, 8), Z_, name="bow", **k))
    # a checked cloth over the edge
    A = np.linspace(-1.15, 1.15, 40)
    v = np.linspace(0, 1, 12)
    ps = []
    for q in A:
        o = np.array([np.sin(q) * .185 * 1.05, 0, np.cos(q) * .115 * 1.05])
        o_ = geom.normalize(o)
        line = smooth_curve([o * .55 + Y_ * -.235, o * .80 + Y_ * -.175, o * .955 + Y_ * -.1400, o * 1.04 + Y_ * -.1395, o * 1.075 + Y_ * -.160, o * 1.05 + o_ * .006 + Y_ * (-.215 - .022 * np.cos(q * 5))], 12)
        ps.append(line + o_ * (.004 * np.sin(q * 11) * v[:, None] ** 2))
    g = grid(np.array(ps) * [1, 1, -1], name="cloth", fabric="linen", color="#e9e4da", area=2)
    g = g if (geom.vertex_normals(g.V, g.F)[-200:] * [0, 1, 0]).sum(1).mean() > -9 else g
    c_ = shell(g if geom.vertex_normals(g.V, g.F)[np.argmax(g.V[:, 1])][1] > 0 else g.flipped(), .0012, 2)
    out += list(c_)

    def paint(cv):
        L = UVW(cv)
        w = cv.at("wall", "floor")
        ang = np.arctan2(L[..., 0] / .185, L[..., 2] / .115)
        u = ang / (2 * np.pi) * 44
        v_ = L[..., 1] / .0098
        row = np.floor(v_)
        over = np.sin(np.pi * u + np.pi * (row % 2))  # over one stake, under the next
        bow_ = np.sqrt(np.clip(1 - ((v_ % 1) * 2 - 1) ** 2, 0, 1))
        h = .0026 * bow_ * (.55 + .45 * over)
        cv.H += h * w
        cv.shade(1 - w * (.55 * (1 - bow_) ** 1.2 + .22 * (1 - over) * .5) + w * .20 * cv.noise(1.0, 3, 3, np.stack([u * 1.4, row * 3.3, 0 * u], -1)))
        r = cv.at("rim", "bow")
        cv.shade(1 + r * .22 * cv.noise(1.0, 3, 5, L * [60, 60, 60]))
        c = cv.at("cloth")
        q = .021
        s1, s2 = (np.floor((ang * .15) / q) % 2), (np.floor((L[..., 1] + np.abs(L[..., 2]) * .7) / q) % 2)
        t = (s1 + s2) * .5 * c
        cv.C += (np.array([.62, .13, .12], np.float32) - cv.C) * (t * .85)[..., None]

    return up_(out), paint


# ---------------------------------------------------------------- tools

@held("hammer", "Claw hammer", "hammer claw carpenter builder worker craftsman repair handyman tool blacksmith", tip=.225, as_="hammer", lod=(4500, 1100, 330), texel=.0002)
def hammer():
    out = [shaft(-.120, .195, (.0165, .0150, .0125, .0110), .74, bend=.0, **OAK | {"color": "#a9793f"})]
    k = STEEL | {"color": "#7d8186"}
    out.append(turned([(.0, .038), (.0150, .038), (.0172, .034), (.0172, .020), (.0120, .012), (.0115, 0), (.0135, -.012), (.0, -.014)], X_, (.018, .205, 0), 26, name="head", **k))
    t = np.linspace(0, 1, 24)
    for s in (1, -1):
        C = np.c_[-.004 - .070 * t, .205 + .004 * np.sin(t * 2) - .036 * t ** 2.2, s * (.0050 + .0070 * t)]
        out.append(tube(C, oval(2, 2, 12, 3), Z_, scale=np.c_[np.interp(t, [0, .5, 1], [.0068, .0056, .0032]), np.interp(t, [0, .5, 1], [.0115, .0070, .0016])], name="head", **k))
    out.append(slab(.034, .034, .026, (-.002, .204, 0), .006, name="head", **k))
    out.append(turned([(.0, 0), (.0085, 0), (.0100, .001), (.0, .0012)], Y_, (0, .2205, 0), 16, name="wedge", **OAK))

    def paint(cv):
        wood(cv, cv.at("shaft", "wedge"), Y_, 3, .30)
        L = at_(cv)
        cv.shade(1 - cv.at("shaft") * .25 * np.exp(-(L[..., 1] / .07) ** 2) * np.clip(.7 + cv.noise(30, 3, 5), 0, 1))
        used(cv, cv.at("head"), .40, 4, .18)
        edge_light(cv, np.abs(L[..., 0] - .054), cv.at("head"), .004, .25)

    return out, paint


@held("wrench", "Spanner", "wrench spanner mechanic plumber engineer tool repair garage worker", tip=.165, as_="hammer", lod=(3200, 900, 300), texel=.00018)
def wrench():
    k = dict(fabric="steel", color="#a4a8ad", area=1)
    y = np.linspace(-.100, .120, 30)
    C = np.c_[0 * y, y, 0 * y]
    r = np.interp(y, [-.10, -.05, .06, .12], [.0125, .0092, .0095, .0135])
    out = [tube(C, oval(2, .0074 / .010 * 1.0, 16, 4), Z_, scale=np.c_[r, 0 * r + .0100], name="bar", **k)]
    a = np.linspace(0, 2 * np.pi, 60, endpoint=False) + np.pi / 2 + .26
    R = .0285
    L = []
    for q in a:  # an open jaw at the usual fifteen degrees
        d = (q - (np.pi / 2 + .26) + np.pi) % (2 * np.pi) - np.pi
        L.append((np.cos(q) * R, np.sin(q) * R * 1.02))
    L = np.array(L)
    dirn, sd = V3(np.cos(np.pi / 2 + .26), np.sin(np.pi / 2 + .26), 0)[:2], V3(-np.sin(np.pi / 2 + .26), np.cos(np.pi / 2 + .26), 0)[:2]
    al, ac = L @ dirn, L @ sd
    gap = .0105
    keep = ~((np.abs(ac) < gap) & (al > 0))
    pts = L[keep]
    j = np.argsort((np.arctan2(pts @ sd, pts @ dirn)) % (2 * np.pi))
    pts = pts[j]
    edge = np.sqrt(R * R - gap * gap)
    jaw = np.concatenate([[dirn * edge + sd * gap], pts, [dirn * edge - sd * gap], [dirn * .004 - sd * gap], [dirn * -.0065 - sd * gap * .55], [dirn * -.0065 + sd * gap * .55], [dirn * .004 + sd * gap]])
    half = len(jaw) // 2
    P = np.array([[*p, 0] for p in jaw])
    # flat ring of faces between the outer edge and the mouth: made from a fine plate that is cut out
    n = 46
    g = np.linspace(-R * 1.05, R * 1.05, n)
    U, V = np.meshgrid(g, g, indexing="ij")
    A, B = U * dirn[0] + V * dirn[1], U * sd[0] + V * sd[1]
    f = np.minimum(R - np.hypot(U, V), np.maximum(np.maximum(np.abs(B) - gap, -(A + .0065)), 0 * A - 1) * 1.0)
    from outfit_model import cut
    for s in (1, -1):
        p = grid(np.stack([U, V, np.full_like(U, s * .0062)], -1), U, V, name="jaw", **k)
        p = p if (geom.vertex_normals(p.V, p.F)[:, 2].mean() > 0) == (s > 0) else p.flipped()
        X = p.X
        A_, B_ = X[:, 0] * dirn[0] + X[:, 1] * dirn[1], X[:, 0] * sd[0] + X[:, 1] * sd[1]
        w = np.minimum(R - np.hypot(X[:, 0], X[:, 1]), np.maximum(np.abs(B_) - gap, -(A_ + .0065)))
        q = cut(p, w, "+")
        out.append(q.moved(shift=(0, .140, 0)))
    J = np.concatenate([P[:1], P[1:]])
    J = np.concatenate([np.linspace(J[i], J[(i + 1) % len(J)], 4)[:-1] for i in range(len(J))])
    side = grid(np.stack([J + [0, 0, .0062], J - [0, 0, .0062]], 1), loop=True, name="jaw", **k).outward()
    out.append(side.moved(shift=(0, .140, 0)))
    c = np.linspace(0, 2 * np.pi, 40, endpoint=False)
    out.append(tube(np.c_[np.sin(c) * .0150, -.112 + np.cos(c) * .0150, 0 * c], oval(.0125, .0085, 10, 4), Z_, closed=True, name="ring", **k))
    del half, f

    def paint(cv):
        m = cv.at("bar", "jaw", "ring")
        used(cv, m, .34, 4, .10)
        L = at_(cv)
        flat = cv.at("bar") & (np.abs(L[..., 2]) > .0030)
        e = np.maximum(np.abs(L[..., 0]) - .0058, np.abs(L[..., 1] - .010) - .062)
        cv.edge(-e, flat, -.0007, .0005, .25)

    return out, paint


BESOM = dict(fabric="straw", color="#b08c4a", area=2)


@held("broom", "Broom", "broom besom sweeper cleaner janitor maid witch household cleaning stick street mop", carry="staff", tip=1.04, lod=(7000, 1600, 440), texel=.0003)
def broom():
    ash = OAK | {"color": "#9a7042"}
    out = [dataclasses.replace(q, keep=3) for q in (shaft(-.74, .46, (.0118, .0125, .0130, .0125), 1.0, rows=60, **ash), ball((0, .46, 0), .0126, 16, 9, name="shaft", **ash))]
    out.append(dataclasses.replace(rod(V3(0, -.72, 0), V3(0, .47, 0), (.0125, .0135, .0130), 8, 5, name="shaft", **ash), first=4))  # from afar: a stick and a bundle, whole
    n = 88
    a = np.arange(n) / n * 2 * np.pi
    t = np.linspace(0, 1, 26)
    y = -.66 - .38 * t
    wx, wz = np.interp(t, [0, .10, .22, .60, 1], [.016, .022, .046, .098, .138]), np.interp(t, [0, .10, .22, .60, 1], [.016, .021, .026, .030, .034])
    rng = np.random.default_rng(3)
    jag = rng.uniform(-.018, .010, n)
    P = np.stack([np.stack([np.sin(a) * wx[i], y[i] + jag * t[i] ** 3, np.sign(np.cos(a)) * np.abs(np.cos(a)) ** .7 * wz[i]], 1) for i in range(26)], 1)
    P[..., [0, 2]] *= (1 + .05 * np.sin(a * 22)[:, None] * t[None])[..., None]
    out += [dataclasses.replace(q, keep=3) for q in (grid(P, loop=True, name="straw", **BESOM).outward(), cap(P[:, -1], 5, -.030, (0, -1, 0), name="ends", **BESOM))]
    Q = P[::8][:, [0, 2, 5, 13, 19, 25]]
    out += [dataclasses.replace(q, first=4) for q in (grid(Q, loop=True, name="straw", **BESOM).outward(), cap(Q[:, -1], 1, -.020, (0, -1, 0), name="ends", **BESOM))]
    for i in range(46):  # single straws stick out below
        q = rng.uniform(0, 2 * np.pi)
        o = V3(np.sin(q) * wx[-1] * .96, -1.0, np.cos(q) * wz[-1] * .9)
        b = V3(np.sin(q) * wx[14] * .98, y[14], np.cos(q) * wz[14] * .98)
        d = geom.normalize(o - b + rng.normal(0, .012, 3))
        out.append(rod(b, b + d * rng.uniform(.17, .215), (.0013, .0011, .0008), 5, 3, name="straw_s", keep=2, **BESOM))
    for y_, h in ((-.695, .016), (-.775, .005), (-.830, .005), (-.885, .005)):
        i = int(np.argmin(np.abs(y - y_)))
        c = P[:, i] * [1.012, 0, 1.05] + [0, y_, 0]
        out.append(tube(c, oval(.0042, h, 8, 3), np.tile(geom.normalize(np.stack([np.sin(a), 0 * a, np.cos(a)], 1)), 1) if False else Y_, closed=True, name="band", fabric="twill", color="#8c2b22", area=3, keep=3))

    def paint(cv):
        wood(cv, cv.at("shaft"), Y_, 3, .30)
        L = at_(cv)
        s = cv.at("straw", "ends")
        q = cv.noise(1.0, 3, 5, np.stack([L[..., 0] / np.interp(-L[..., 1], [.66, 1.04], [.18, 1.0]).clip(.1) * 260, L[..., 1] * 5, L[..., 2] * 260], -1))
        cv.H += s * .0016 * q
        cv.shade(1 + s * (.55 * q - .12) - s * .30 * ease(-L[..., 1], .92, 1.04) * np.clip(.5 + q, 0, 1))
        cv.shade(1 + cv.at("straw_s") * .3 * cv.noise(60, 2, 6))

    return out, paint


@held("fishing_rod", "Fishing rod with reel", "fishing rod angler fisherman fisher fish pole reel lake river", carry="rod", tip=.33, lod=(6500, 1700, 460), texel=.0002)
def fishing_rod():
    k = dict(fabric="carbon", color="#20262b", area=1)
    t = np.linspace(0, 1, 70)
    y = .16 + 1.42 * t
    bend = -.050 * t ** 3
    r = .0062 * (1 - t) + .0011 * t
    C = np.c_[-bend * 1.0, y, 0 * t]
    out = [tube(C, oval(2, 2, 12), Z_, scale=np.c_[r, r], name="rod", **k)]
    cork = dict(fabric="suede", color="#c09a68", area=2)
    out.append(turned([(.0085, -.300), (.0128, -.296), (.0135, -.24), (.0122, -.17), (.0115, -.145)], Y_, (0, 0, 0), 24, name="cork", **cork))
    out.append(turned([(.0105, .060), (.0122, .064), (.0128, .10), (.0105, .150), (.0068, .172)], Y_, (0, 0, 0), 24, name="cork", **cork))
    out.append(turned([(.0100, -.150), (.0105, -.145), (.0115, 0), (.0105, .055), (.0100, .064)], Y_, (0, 0, 0), 24, name="seat", **k))
    out.append(turned([(0, -.012), (.0110, -.012), (.0142, -.006), (.0142, .008), (.0125, .012)], Y_, (0, -.302, 0), 24, name="butt", fabric="rubber", color="#17181a", area=1))
    # reel below the rod, in front of the hand
    m = dict(fabric="polished_metal", color="#8d949b", area=3)
    out.append(slab(.012, .062, .0060, (.0150, .034, 0), .0028, name="foot", **m))
    out.append(tube(smooth_curve([(.016, .034, 0), (.030, .040, 0), (.044, .052, 0)], 12), oval(.012, .0085, 12), Z_, name="foot", **m))
    out.append(turned([(0, -.024), (.014, -.024), (.019, -.018), (.019, .006), (.024, .010), (.0245, .020), (.0215, .024), (0, .024)], Y_, (.058, .046, 0), 32, name="reel", **m))
    out.append(turned([(.0170, .024), (.0205, .026), (.0165, .030), (.0165, .046), (.0205, .050), (.0190, .053), (0, .055)], Y_, (.058, .046, 0), 32, name="spool", **k | {"area": 3, "color": "#2a2e33"}))
    out.append(turned([(.0168, .031), (.0190, .034), (.0190, .043), (.0168, .046)], Y_, (.058, .046, 0), 32, name="line", fabric="nylon", color="#a9c4a0", area=0))
    b = np.linspace(-1.1, 1.1, 30)
    out.append(tube(np.c_[.058 + np.sin(b) * .0275, .046 + .018 + .020 * np.cos(b * 1.0) * 0 + .024 * np.cos(b), np.cos(b) * .0275 * 0 + .0265 * np.cos(b)], oval(.0026, .0026, 7), X_, name="bail", **m))
    out.append(tube(smooth_curve([(.058, .038, .016), (.058, .038, .036), (.074, .030, .040), (.088, .024, .041)], 20), oval(.0055, .0040, 10), X_, name="crank", **m))
    out.append(ball((.092, .023, .046), .0095, 16, 10, name="knob", squash=(.8, .8, 1.3), fabric="rubber", color="#17181a", area=1))
    for i, s in enumerate((.10, .28, .46, .63, .78, .90, .995)):  # rings for the line
        p = np.array([np.interp(s, t, C[:, j]) for j in range(3)])
        R = .0125 * (1 - s) + .0024
        c = np.linspace(0, 2 * np.pi, 20, endpoint=False)
        off = float(np.interp(s, t, r)) + R + .0030 * (1 - s)
        out.append(tube(np.c_[np.sin(c) * R, 0 * c, np.cos(c) * R] + p + X_ * off, oval(.0016, .0016, 6), Y_, closed=True, name="guide", **m))
        out.append(rod(p + V3(.001, -.010 * (1 - s) - .003, 0), p + X_ * (off - R * .8), .0011, 6, name="guide", **m))
    Q = [V3(.076, .083, 0)] + [np.array([np.interp(s, t, C[:, j]) for j in range(3)]) + X_ * (float(np.interp(s, t, r)) + .0125 * (1 - s) + .0024 + .0030 * (1 - s)) for s in (.10, .28, .46, .63, .78, .90, .995)]
    out.append(tube(np.array(Q), oval(.0007, .0007, 4), Z_, name="string", fabric="nylon", color="#cfd9cc", area=0))

    def paint(cv):
        L = at_(cv)
        c = cv.at("cork")
        n = cv.noise(1.0, 3, 4, L * [180, 420, 180])
        cv.shade(1 + c * .30 * n)
        cv.fill(c & (n > .34), "#5b3b20")
        cv.H -= c * .0004 * np.clip(n, 0, 1)
        rd = cv.at("rod")
        for h in (.18, .30, .56, .82, 1.06, 1.27, 1.44, 1.565):
            cv.fill(rd & (np.abs(L[..., 1] - h) < .011), "#7c1f1c", 0)
            cv.fill(rd & (np.abs(np.abs(L[..., 1] - h) - .012) < .0012), "#c9a558", 0)
        used(cv, cv.at("reel", "foot", "bail", "crank", "guide"), .22, 4)
        ln = cv.at("line")
        cv.shade(1 + ln * .3 * np.sin(L[..., 1] * 5200))

    return out, paint


PROP = seen((-.05, 0, 1), (.10, -.99, .06))


@held("crutch", "Forearm crutch", "crutch crutches injured patient hospital disabled broken-leg hurt walking-aid elbow", carry="crutch", tip=.84, lod=(4500, 1200, 360), texel=.00026)
def crutch():
    d = PROP @ V3(0, -1, 0)
    f = Y_ - d * (Y_ @ d)
    f = geom.normalize(f)
    k = dict(fabric="brushed_gold", color="#b9bdc2", area=1) | {"fabric": "steel"}
    bk = dict(fabric="plastic", color="#2a2c30", area=2)
    s0 = -f * .062
    out = [rod(s0 + d * .40, s0 - d * .012, .0112, 20, 14, name="tube", **k), rod(s0 + d * .815, s0 + d * .36, .0092, 20, 14, name="tube_low", **k)]
    out.append(tube(smooth_curve([s0 - d * .010, s0 - d * .045 - f * .004, s0 - d * .110 - f * .022, s0 - d * .215 - f * .058], 24), oval(.0205, .0205, 18), np.cross(f, d), name="tube", **k))
    out.append(turned([(.0118, -.012), (.0140, -.010), (.0140, .010), (.0118, .012)], d, s0 + d * .392, 22, name="collar", **bk))
    out.append(turned([(.0098, -.030), (.0140, -.028), (.0165, -.004), (.0205, .012), (.0205, .022), (0, .025)], d, s0 + d * .815, 24, name="foot", fabric="rubber", color="#1b1b1c", area=2))
    t = np.linspace(0, 1, 26)
    q = np.interp(t, [0, .1, .5, .9, 1], [.0135, .0145, .0165, .0150, .0095])
    out.append(tube(s0 * (1 - t[:, None]) + (f * .062) * t[:, None], oval(2, 2, 20, 2.3), d, scale=np.c_[q * .92, q], name="grip", **bk))
    side = np.cross(d, f)
    a = np.linspace(-2.15, 2.15, 26)
    c = s0 - d * .218 - f * .058 + f * .052
    v = np.linspace(-1, 1, 7)
    P = np.stack([c + (-np.cos(a)[:, None] * f + np.sin(a)[:, None] * side) * (.050 + .003 * np.abs(q_) ** 2) - d * (q_ * .021 * (1 - .35 * (np.abs(a) / 2.15) ** 4))[:, None] for q_ in v], 1)
    g = grid(P, name="cuff", **bk)
    g = g if np.einsum("nd,nd->n", geom.vertex_normals(g.V, g.F), g.V - c).mean() > 0 else g.flipped()
    out += list(shell(g, .0042, 3))
    out.append(studs(np.array([s0 - d * .218 - f * .0615 + f * .0]), np.array([-f]), .0060, .0030, 14, "dome", name="tube", **k))

    def paint(cv):
        used(cv, cv.at("tube", "tube_low"), .20, 4)
        L = at_(cv)
        al = (L - s0) @ d
        m = cv.at("tube_low")
        for h in np.arange(.44, .72, .025):
            r = np.hypot(al - h, (L - s0) @ side)
            cv.groove(r, m & ((L - s0) @ f > 0), .0032, .0012, .75)
        g_ = cv.at("grip")
        cv.H += g_ * .0005 * np.sin(L @ f * 2 * np.pi / .0048)
        cv.worn(cv.at("grip", "cuff", "foot"), .14, 40)

    return out, paint


# ---------------------------------------------------------------- firearms (invented shapes)

GUN = dict(fabric="black_metal", color="#2b2d31", area=1)


@held("pistol", "Pistol", "pistol gun handgun sidearm police detective agent soldier gangster spy weapon firearm blaster", carry="gun", hand="trigger", tip=.16, as_="pistol", lod=(4500, 1100, 340), texel=.00014)
def pistol():
    G = GUN | {"fabric": "plastic", "color": "#26272a", "area": 2}
    out = []
    L = outline([(-.021, .026), (.020, .026), (.020, .026), (.0215, .010), (.0185, -.030), (.0145, -.066), (.0135, -.074), (.0135, -.074), (-.032, -.078), (-.032, -.078), (-.0285, -.060), (-.0215, -.020), (-.0235, .004), (-.034, .018), (-.034, .018), (-.030, .026), (-.030, .026)], 70)
    out.append(wedge(L, lambda x, y: .0275 + 0 * x, 6, .74, name="grip", **G))
    out.append(slab(.172, .0175, .0235, (.050, .0355, 0), .0045, name="frame", rings=3, **GUN))
    out.append(slab(.190, .0225, .0255, (.055, .0560, 0), .0055, name="slide", rings=4, **GUN | {"color": "#383b40"}))
    out.append(turned([(0, -.004), (.0042, -.004), (.0046, 0), (.0072, .0002), (.0075, -.004), (.0075, -.010)], X_, (.1545, .0565, 0), 22, name="barrel", **STEEL))
    out.append(tube(smooth_curve([(.019, .027, 0), (.020, .008, 0), (.030, -.0035, 0), (.047, -.004, 0), (.060, .006, 0), (.063, .027, 0)], 30), oval(.0052, .0105, 10, 3), Z_ * 0 + Y_ * .2 + X_, name="guard", **G))
    out.append(tube(smooth_curve([(.036, .027, 0), (.0345, .017, 0), (.037, .008, 0), (.0415, .003, 0)], 14), oval(.0052, .0062, 10, 3), Y_ + X_, name="trigger", **STEEL))
    out.append(slab(.0070, .0055, .0036, (.143, .0695, 0), .0012, name="sight", rings=2, **GUN))
    for s in (1, -1):
        out.append(slab(.0075, .0062, .0052, (-.030, .0697, s * .0052), .0012, name="sight", rings=2, **GUN))
        out.append(slab(.020, .0050, .0028, (.005, .0405, s * .0125), .0012, name="lever", rings=2, **STEEL | {"color": "#6d7177"}))
    out.append(slab(.012, .010, .012, (-.044, .0475, 0), .0030, name="hammer", rings=2, **STEEL | {"color": "#6d7177"}))
    out.append(slab(.048, .0055, .0290, (-.0085, -.0790, 0), .0022, name="base", rings=2, **G))

    def paint(cv):
        L_ = at_(cv)
        m = cv.at("slide", "frame", "barrel", "lever", "hammer", "trigger", "sight")
        used(cv, m, .18, 4)
        s = cv.at("slide")
        x, y, z = L_[..., 0], L_[..., 1], np.abs(L_[..., 2])
        ser = s & (z > .010) & (((x > -.036) & (x < -.008)) | ((x > .108) & (x < .128)))
        f = np.abs(((x + (y - .056) * .25) / .0040) % 1 - .5)
        cv.H -= ser * .0010 * (f < .22)
        cv.shade(1 - ser * .45 * (f < .22))
        port = np.maximum(np.abs(x - .050) - .017, np.abs(y - .0615) - .0055)
        cv.edge(-port, s & (L_[..., 2] < 0), -.0012, .0005, .35)
        cv.fill(s & (L_[..., 2] < 0) & (port < -.0004), "#6f7378")
        cv.groove(y - .0452, s, .0009, .0008, .5)
        g = cv.at("grip")
        a, b = (x + y) / .0030 % 1 - .5, (x - y) / .0030 % 1 - .5
        chk = g & (y < .014) & (y > -.066) & (z > .010)
        cv.H += chk * .0005 * (np.abs(a) + np.abs(b))
        cv.shade(1 - chk * .28 * (np.minimum(np.abs(a), np.abs(b)) < .10))
        d = np.minimum(np.abs(y - .0675), np.minimum(np.abs(x + .038), np.abs(x - .149)))
        cv.C += (np.array([.52, .54, .57], np.float32) - cv.C) * (s * .45 * np.exp(-(d / .0011) ** 2) * np.clip(cv.noise(90, 3, 6) + .5, 0, 1))[..., None]

    return out, paint


@held("rifle", "Rifle", "rifle gun assault carbine musket shotgun soldier guard military army sniper hunter weapon firearm", carry="gun", hand="trigger", tip=.62, as_="rifle", stance="rifle_ready", points=[.994, -.061, -.087], lod=(7000, 1600, 440), texel=.00024)
def rifle():
    G, M_ = GUN | {"fabric": "plastic", "color": "#33362f", "area": 2}, GUN
    out = []
    g = outline([(-.024, .032), (.022, .032), (.022, .032), (.020, .0), (.013, -.055), (.010, -.080), (.010, -.080), (-.036, -.082), (-.036, -.082), (-.029, -.045), (-.020, -.006), (-.028, .016), (-.040, .032), (-.040, .032)], 60)
    out.append(wedge(g, lambda x, y: .0300 + 0 * x, 6, .74, name="grip", **G))
    out.append(slab(.262, .036, .034, (.052, .046, 0), .0060, name="lower", rings=3, **M_))
    out.append(slab(.270, .034, .036, (.056, .074, 0), .0085, name="upper", rings=4, **M_ | {"color": "#34373b"}))
    out.append(tube(smooth_curve([(.020, .030, 0), (.022, .006, 0), (.034, -.006, 0), (.052, -.006, 0), (.064, .006, 0), (.066, .030, 0)], 30), oval(.0050, .0120, 10, 3), Y_ * .2 + X_, name="guard", **M_))
    out.append(tube(smooth_curve([(.038, .030, 0), (.0365, .018, 0), (.040, .007, 0), (.045, .002, 0)], 14), oval(.0055, .0066, 10, 3), Y_ + X_, name="trigger", **STEEL))
    t = np.linspace(0, 1, 22)
    mag = np.c_[.106 + .030 * t ** 1.7, .034 - .155 * t, 0 * t]
    out.append(tube(mag, oval(.054, .0235, 28, 5), Z_, name="magazine", **M_ | {"color": "#3a3d41"}))
    # fore-end with rails, barrel, muzzle
    out.append(slab(.260, .046, .046, (.322, .070, 0), .0110, name="fore", rings=4, **G))
    out.append(turned([(.0095, 0), (.0095, .180), (.0125, .181), (.0135, .186), (.0135, .236), (.0110, .240), (.0060, .240), (.0060, .225)], X_, (.440, .074, 0), 22, name="barrel", **M_))
    out.append(slab(.018, .030, .012, (.462, .096, 0), .0030, name="sight", rings=2, **M_))
    out.append(slab(.360, .0075, .021, (.166, .0958, 0), .0014, name="rail", n=28, rings=2, **M_))
    # stock
    out.append(rod((-.075, .070, 0), (-.215, .070, 0), .0145, 22, 4, name="buffer", **M_))
    s = outline([(-.115, .088), (-.290, .090), (-.290, .090), (-.298, .030), (-.300, -.038), (-.300, -.038), (-.272, -.040), (-.252, .000), (-.215, .032), (-.150, .044), (-.115, .050), (-.115, .050)], 70)
    out.append(wedge(s, lambda x, y: np.interp(x, [-.30, -.2, -.11], [.034, .032, .034]), 7, .72, name="stock", **G))
    out.append(slab(.010, .128, .0350, (-.303, .026, 0), .0040, name="pad", rings=3, fabric="rubber", color="#1a1b1c", area=2))
    # small sight tube on the rail
    out.append(turned([(.0125, -.050), (.0165, -.049), (.0172, -.030), (.0150, -.022), (.0150, .020), (.0172, .030), (.0172, .048), (.0130, .050)], X_, (.075, .1235, 0), 28, name="optic", **M_))
    for x in (-.048, .048):
        out.append(turned([(0, 0), (.0130, 0)], X_ * np.sign(x), (.075 + x * .96, .1235, 0), 24, name="lens", fabric="glass", color="#27404a", area=0))
    out.append(slab(.040, .016, .020, (.075, .1050, 0), .0030, name="optic", rings=2, **M_))
    out.append(turned([(.0055, 0), (.0080, .001), (.0080, .009), (0, .010)], Y_, (.075, .1385, 0), 18, name="optic", **M_))
    out.append(slab(.024, .0085, .0100, (-.028, .086, .020), .0030, name="bolt", rings=2, **STEEL | {"color": "#6d7177"}))
    out = [p.moved(RIFLE) for p in out]

    def paint(cv):
        L = at_(cv) @ RIFLE
        x, y, z = L[..., 0], L[..., 1], np.abs(L[..., 2])
        m = cv.at("lower", "upper", "barrel", "guard", "magazine", "rail", "sight", "optic", "buffer", "bolt", "trigger")
        used(cv, m, .22, 4)
        r = cv.at("rail")
        f = np.abs((x / .0100) % 1 - .5)
        cv.H -= r * .0016 * (f < .24)
        cv.shade(1 - r * .5 * (f < .24))
        fo = cv.at("fore")
        for i in range(6):
            s_ = np.maximum(np.abs(x - (.222 + i * .040)) - .013, np.abs(y - .070) - .0052)
            cv.edge(-s_, fo & (z > .015), -.0016, .0007, .45)
            cv.fill(fo & (z > .015) & (s_ < -.0010), "#101112")
        u = cv.at("upper")
        port = np.maximum(np.abs(x - .070) - .034, np.abs(y - .074) - .0090)
        cv.edge(-port, u & (L[..., 2] < 0), -.0010, .0006, .4)
        cv.groove(np.hypot(x - .000, y - .046) - .0035, cv.at("lower"), .0007, .0006, .5)
        cv.groove(np.hypot(x - .090, y - .050) - .0035, cv.at("lower"), .0007, .0006, .5)
        mg = cv.at("magazine")
        cv.groove(np.abs(((y - .4 * x) / .030) % 1 - .5) * .030, mg, .0018, .0009, .28)
        g_ = cv.at("grip", "fore", "stock")
        cv.H += g_ * .00022 * cv.noise(620, 2, 5)
        cv.worn(g_, .10, 26)
        a, b = (x + y) / .0042 % 1 - .5, (x - y) / .0042 % 1 - .5
        chk = cv.at("grip") & (y < .010) & (y > -.070) & (z > .011)
        cv.shade(1 - chk * .28 * (np.minimum(np.abs(a), np.abs(b)) < .11))
        cv.H += chk * .0005 * (np.abs(a) + np.abs(b))
        e = cv.noise(80, 3, 6)
        cv.shade(1 + m * .35 * np.clip(e - .28, 0, 1))

    return out, paint


_d, _u = geom.normalize(V3(.947, -.058, -.083)), V3(-.001, .93, .26)  # how the barrel lies in the fist: the mean of the two poses that need a rifle
RIFLE = np.stack([_d, geom.normalize(_u - _d * (_u @ _d)), np.cross(_d, geom.normalize(_u - _d * (_u @ _d)))], 1)


# ---------------------------------------------------------------- flowers and coffee

def rose(c, d, r, seed=0, **k):
    """A half open rose of curled petals."""
    rng = np.random.default_rng(seed)
    M = turn_to(d)
    out = []
    u, v = np.linspace(-1, 1, 6), np.linspace(0, 1, 6)
    for lay, (cnt, rad, high, lean, curl, wide) in enumerate(((1, .10, 1.02, .02, -.10, 2.8), (3, .26, 1.0, .10, .0, 1.25), (4, .44, .95, .28, .14, .98), (5, .60, .80, .55, .34, .86), (6, .70, .62, .88, .52, .74))):
        for i in range(cnt):
            a = 2 * np.pi * (i + .5 * (lay % 2)) / cnt + rng.uniform(-.15, .15)
            P = []
            for q in v:
                rr = r * (rad * .45 + rad * .75 * q ** .7 + lean * .55 * q ** 2 + .14 * curl * q ** 4)
                h = r * (-.55 + (high + .55) * np.sin(q * np.pi / 2) - .55 * curl * q ** 5)
                w = wide * np.sin(np.clip(q * .86 + .14, 0, 1) * np.pi / 2) ** .8 * (1 - .22 * q ** 6)
                b = a + u * w * .62
                tip = -.18 * r * np.abs(u) ** 2.2 * q ** 2
                P.append(np.stack([np.sin(b) * rr, h + tip, np.cos(b) * rr], 1))
            g = grid(np.array(P), name="petal", **k)
            out.append(g if np.einsum("nd,nd->n", geom.vertex_normals(g.V, g.F), g.V * [1, 0, 1]).mean() > 0 else g.flipped())
    p = join(out, "petal", 0)
    return p.moved(M, c)


@held("bouquet", "Bunch of roses in paper", "bouquet flowers roses bride wedding valentine date gift florist romantic bunch flower", carry="front", tip=.17, lod=(9000, 2200, 600), texel=.0002)
def bouquet():
    rng = np.random.default_rng(6)
    out = []
    F = dict(fabric="satin", color="#a3182b", area=1)
    leaf = dict(fabric="leather", color="#3f6a34", area=2)
    pts = [(0, 0)] + [(np.sin(a) * .052, np.cos(a) * .052) for a in np.arange(6) * np.pi / 3 + .3]
    pts += [(np.sin(a) * .094, np.cos(a) * .094) for a in np.arange(8) * np.pi / 4]
    for i, (x, z) in enumerate(pts):
        h = .262 - 3.6 * (x * x + z * z) + rng.uniform(-.006, .006)
        d = geom.normalize(V3(x * 3.2, 1, z * 3.2) + rng.normal(0, .05, 3))
        out.append(rose(V3(x, h, z), d, rng.uniform(.0290, .0335), i, **F))
        out.append(ball(V3(x, h, z) - d * .017, .0115, 10, 6, name="cup", squash=(1, 1.1, 1), **leaf))
        if i % 2 == 0 or i > 6:
            e = V3(x, h, z) - d * .024
            o = geom.normalize(V3(x + rng.normal(0, .02), .012, z + rng.normal(0, .02)))
            t = np.linspace(0, 1, 7)
            s = np.cross(o, Y_)
            L = np.stack([np.stack([e + o * (.070 * q) + Y_ * (.018 * np.sin(q * 3) - .020 * q ** 2) + s * (w * .018 * np.sin(np.pi * q ** .8) + 0) + Y_ * (abs(w) * .006) for w in (-1, -.5, 0, .5, 1)]) for q in t])
            g = grid(L, name="leaf", **leaf)
            out += [g, dataclasses.replace(g, X=g.X - np.array([0, .0006, 0])).flipped()]
    for i in range(11):
        a, q = rng.uniform(0, 2 * np.pi), rng.uniform(.003, .013)
        b = V3(np.sin(a) * q, 0, np.cos(a) * q)
        out.append(tube(smooth_curve([b * 1.7 + Y_ * -.165 + rng.normal(0, .004, 3), b, b * 2.2 + Y_ * .10], 14), oval(.0052, .0052, 7), Z_, name="stem", **leaf))
    n = 84
    a = np.arange(n) / n * 2 * np.pi
    fold = np.cos(a * 9 + .5)
    rows = []
    for q in np.linspace(0, 1, 16):
        r = np.interp(q, [0, .28, .42, 1], [.036, .0205, .024, .132])
        y = -.118 + .335 * q
        jag = (.018 * np.cos(a * 4) + .010 * np.cos(a * 9)) * q ** 4
        rows.append(np.stack([np.sin(a) * r * (1 + .10 * fold * (.3 + q)), y + jag, np.cos(a) * r * (1 + .10 * fold * (.3 + q))], 1))
    paper = grid(np.stack(rows, 1), loop=True, name="paper", fabric="poplin", color="#e8dfcf", area=3).outward()
    out += list(shell(paper, .0009, 2))
    out.append(turned([(.0205, -.016), (.0228, -.014), (.0228, .014), (.0205, .016)], Y_, (0, -.012, 0), 30, name="ribbon", **F))
    for s in (1, -1):
        c = smooth_curve([(.022, -.012, 0), (.030, .004, s * .022), (.034, -.006, s * .040), (.031, -.018, s * .022), (.022, -.012, 0)], 24)
        w = np.linspace(-.007, .007, 4)
        g = grid(c[:, None] + Y_ * w[:, None] + X_ * 0, name="ribbon", **F)
        out += [g, dataclasses.replace(g, X=g.X + np.array([.0005, 0, 0])).flipped()]
        c = smooth_curve([(.023, -.012, 0), (.028, -.050, s * .010), (.026, -.095, s * .020), (.030, -.130, s * .016)], 18)
        g = grid(c[:, None] + Z_ * w[:, None], name="ribbon", **F)
        out += [g, dataclasses.replace(g, X=g.X + np.array([.0005, 0, 0])).flipped()]

    def paint(cv):
        L = at_(cv)
        p = cv.at("petal")
        cv.shade(1 + p * (.30 * cv.noise(34, 3, 3) + .10 * cv.noise(220, 3, 4)))
        cv.shade(1 - p * .35 * np.clip((.235 - 3.6 * (L[..., 0] ** 2 + L[..., 2] ** 2) - L[..., 1]) / .03, 0, 1))
        cv.shade(1 + cv.at("leaf", "cup", "stem") * (.25 * cv.noise(60, 4, 5) - .05))
        q = cv.at("paper")
        n = np.abs(cv.noise(26, 4, 7))
        cv.H += q * .0011 * np.minimum(n, .3)
        cv.shade(1 - q * .12 * np.exp(-(n / .05) ** 2))

    return out, paint


@held("cup_coffee", "Paper cup of coffee", "coffee cup mug tea takeaway to-go drink latte paper hot cocoa beverage", carry="cup", hand="grip_thick", as_="cup", lod=(3000, 900, 300), texel=.00016)
def cup_coffee():
    out = [turned([(0, -.060), (.0265, -.060), (.0285, -.0605), (.0292, -.058), (.0400, .053), (.0420, .0545), (.0425, .0565), (.0412, .058)], Y_, (0, 0, 0), 44, name="cup", fabric="poplin", color="#efe9de", area=1)]
    out.append(turned([(.0318, -.036), (.0330, -.0365), (.0384, .022), (.0372, .0225)], Y_, (0, 0, 0), 44, name="sleeve", fabric="burlap", color="#8d6136", area=2))
    out.append(turned([(.0428, .050), (.0440, .0515), (.0440, .0570), (.0420, .060), (.0400, .0610), (.0392, .0710), (.0375, .0730), (.0352, .0728), (.0342, .0680), (0, .0675)], Y_, (0, 0, 0), 44, name="lid", fabric="plastic", color="#23211f", area=3))
    out.append(slab(.012, .0060, .0030, (0, .0733, .0362), .0014, name="hole", rings=2, fabric="plastic", color="#0a0908", area=0, M=np.stack([X_, Z_, -Y_], 1)))

    def paint(cv):
        L = at_(cv)
        s = cv.at("sleeve")
        a = np.arctan2(L[..., 0], L[..., 2])
        w = np.sin(a * 110)
        cv.H += s * .0004 * w
        cv.shade(1 + s * (.10 * w + .16 * cv.noise(120, 3, 3)))
        r = np.hypot(np.sin(a / 2) * .068, L[..., 1] + .006)
        cv.fill(s & (r < .0135) & (r > .0118), "#3c2616", 0)
        bean = np.hypot(np.sin(a / 2) * .068 * 1.35 + (L[..., 1] + .006) * .5, (L[..., 1] + .006))
        cv.fill(s & (bean < .0078) & (np.abs(np.sin(a / 2) * .068 - .0016 * np.sin((L[..., 1] + .006) * 400)) > .0009), "#3c2616", 0)
        cv.worn(cv.at("cup"), .04, 30)

    return out, paint
