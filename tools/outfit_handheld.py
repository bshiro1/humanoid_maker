"""Things in the hand: sticks, weapons and shields. Build them with outfit_things.py; outfit_carried.py has bags, tools and small things.

Everything is drawn in the frame of a closed fist: x to the knuckles, y to the thumb, z out of the palm, the middle of the fist at 0 (hm/outfit/hold.py puts it
into the hand of a person and says how the arm carries it). The same drawing serves the right and the left hand."""
import cv2  # noqa: F401
from outfit_model import facets
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, UP, ball, box, cap, dataclasses, geom, grid, join, lathe, local, np, old_metal, oval, plate, rgb, rounded, shell, smooth_curve, star, studs, thing  # noqa: E402
from outfit_things import tube as _tube  # noqa: E402

from hm import noise  # noqa: E402
from hm.outfit import hold  # noqa: E402

V3 = lambda *a: np.array(a, float)
X_, Y_, Z_ = np.eye(3)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
STEEL, IRON, BRASS, GOLD = dict(fabric="steel", color="#a9adb2", area=3), dict(fabric="battered_steel", color="#6d6f72", area=3), dict(fabric="brass", color="#b08a45", area=3), dict(fabric="polished_gold", color="#c9a558", area=3)


def tube(C, profile, up=Y_, closed=False, scale=None, **k):
    """tube() of outfit_model with a pattern in true metres also when the profile is only given its size by `scale`."""
    if scale is not None:
        s = np.asarray(scale, float).reshape(len(C), -1) * np.ones((1, 2))
        profile, scale = np.asarray(profile, float) * s.mean(0), s / s.mean(0)
    return _tube(C, profile, up, closed, scale, **k)


OAK, DARK, HIDE = dict(fabric="wood", color="#7a5233", area=1), dict(fabric="wood", color="#4a2f1d", area=1), dict(fabric="leather_worn", color="#3a2416", area=2)


def held(id, label, tags, carry="down", side="right", hand="grip", tip=None, lod=(7000, 1500, 420), texel=.00028, args=None, slot=None, max_size=2048, **info):
    """thing() for something in the hand: the maker returns (parts in the frame of the fist, paint)."""
    c, M = hold.fist(side)

    def deco(f):
        def made(**a):
            parts, paint = f(**a)
            flat = [q for p in parts for q in (p if isinstance(p, (list, tuple)) else [p])]
            return [local(q).moved(M, c) for q in flat], paint

        return thing(id, label, slot or ("held" if side == "right" else "held_left"), tags=tags, args=args, opt=dict(lod=dict(zip((2, 3, 4), lod)), texel=texel, max_size=max_size), moves="rigid", bone=side + "_hand", push=False,
                     hand=hand, carry=carry, **({"tip": tip} if tip else {}), **info)(made)

    return deco


def seen(axis, knuckles):
    """Matrix from the world (x outward) into the frame of a fist that is held like this, see CARRY in hold.py."""
    a = geom.normalize(V3(*axis))
    k = V3(*knuckles)
    k = geom.normalize(k - a * (k @ a))
    return np.stack([k, a, np.cross(k, a)])


def turn_to(d, up=Z_):
    """Matrix that brings y to d (for lathes and anything drawn along y)."""
    d = geom.normalize(np.asarray(d, float))
    x = np.cross(d, up if abs(d @ up) < .9 else X_)
    x = geom.normalize(x)
    return np.stack([x, d, np.cross(x, d)], 1)


def rod(a, b, r, n=16, rows=2, name="rod", **k):
    """Straight round bar from a to b; r: one radius or several along the way."""
    a, b = V3(*a), V3(*b)
    r = np.atleast_1d(np.asarray(r, float))
    t = np.linspace(0, 1, max(rows, len(r)))
    q = np.interp(t, np.linspace(0, 1, len(r)), r)
    d = geom.normalize(b - a)
    up = Z_ if abs(d @ Z_) < .9 else X_
    return tube(a + (b - a) * t[:, None], oval(2, 2, n), up, scale=np.c_[q, q], name=name, **k)


def turned(profile, d=Y_, at=(0, 0, 0), n=28, name="turned", **k):
    """A lathe piece whose axis looks along d."""
    return lathe(np.asarray(profile, float), n, name=name, **k).moved(turn_to(d), at)


def slab(w, h, d, at=(0, 0, 0), r=.004, name="slab", n=40, rings=3, puff=0.0, M=None, **k):
    return box(w, h, d, r, n, rings, puff, name=name, **k).moved(M, at)


def wedge(outline, thick, rings=6, rim=.6, name="head", **k):
    """Forged plate: thick(x, y) metres in the middle, thinner towards the outline."""
    L = np.c_[np.asarray(outline, float), np.zeros(len(outline))]
    out = []
    for s in (1, -1):
        p = cap(L, rings, 0, (0, 0, s), name=name, **k)
        t = np.asarray(thick(p.X[:, 0], p.X[:, 1]), float) * .5
        t[:len(L)] *= rim
        p.X[:, 2] = s * t
        out.append(p)
    side = grid(np.stack([out[0].X[:len(L)], out[1].X[:len(L)]], 1), loop=True, name=name, **k).outward()
    return join([side, *out], name)


def outline(pts, n=60):
    """Closed smooth outline through points; a point given twice stays a corner."""
    P = np.asarray(pts, float)
    runs, run = [], [P[0]]
    for a, b in zip(P[:-1], P[1:]):
        if np.allclose(a, b):
            runs.append(run), run.clear() if False else None
            run = [b]
        else:
            run.append(b)
    run.append(P[0])
    runs.append(run)
    L = [max(np.linalg.norm(np.diff(np.array(q), axis=0), axis=1).sum(), 1e-6) for q in runs]
    out = []
    for q, l in zip(runs, L):
        m = max(3, round(n * l / sum(L)))
        out.append((smooth_curve(np.array(q), m + 1) if len(q) > 2 else np.linspace(q[0], q[1], m + 1))[:-1])
    return np.concatenate(out)


def bumps(p, size, freq, seed=1, octaves=3):
    """Uneven surface of grown wood or hammered iron."""
    N = geom.vertex_normals(p.V, p.F)
    f = np.broadcast_to(np.asarray(freq, float), (3,))
    p.X[:, :3] += N * (size * noise.fbm(p.V.astype(np.float64) * f, 1.0, octaves, seed=seed))[:, None]
    return p


# ---------------------------------------------------------------- paint

at_ = lambda cv: cv.X[..., 3:6]  # the place in the frame of the fist


def wood(cv, m, axis=Y_, seed=1, dark=.34, relief=.00022, pores=1.0, coarse=1.0):
    """Fibres along an axis, darker pores, a touch of uneven stain."""
    if not m.any():
        return
    M = turn_to(axis)
    q = (at_(cv) @ M) * np.array([150, 6.5, 150]) * coarse
    n, fine = cv.noise(1.0, 4, seed, q), cv.noise(1.0, 3, seed + 1, q * [3.3, 2.2, 3.3])
    cv.shade(1 + m * (dark * n - dark * .6 * pores * np.clip(fine, 0, 1) + .10 * cv.noise(9, 2, seed + 2)))
    cv.H += m * relief * (n * .6 - np.clip(fine, 0, 1) * .6)


def wrap(cv, m, pitch=.006, depth=.0009, axis=Y_, dark=.42, seed=3, cross=False):
    """Strap or cord wound round a handle."""
    if not m.any():
        return
    q = at_(cv) @ turn_to(axis)
    a = np.arctan2(q[..., 0], q[..., 2]) / (2 * np.pi)
    for s in ((1, -1) if cross else (1,)):
        t = np.abs((q[..., 1] / pitch + s * a) % 1 - .5) * 2  # 1 in the gap between two turns
        cv.H -= m * depth * np.clip((t - .72) / .28, 0, 1) ** 2
        cv.H += m * depth * .25 * (1 - t * t)
        cv.shade(1 - m * dark * np.clip((t - .74) / .26, 0, 1) ** 1.5)
    cv.worn(m, .16, 30, seed)


def used(cv, m, dark=.30, seed=5, rust=0.0):
    """Used metal: dirt, scratches, uneven polish, rust in the hollows."""
    if not m.any():
        return
    old_metal(cv, m, dark, seed)
    cv.shade(1 + m * .10 * cv.noise(26, 4, seed + 7))
    if rust:
        w = np.clip((cv.noise(34, 5, seed + 9) - .16) * 3.2, 0, 1) * m * rust
        cv.C += (np.array([.27, .125, .055], np.float32) * (.75 + .5 * np.clip(cv.noise(200, 3, seed + 3), 0, 1))[..., None] - cv.C) * w[..., None]
        cv.H += .0002 * w * cv.noise(420, 3, seed + 4)


def edge_light(cv, d, m, width=.004, gain=.30):
    """A ground edge: brighter where d (metres to the edge) is small."""
    w = np.exp(-np.clip(d, 0, None) / width) * m
    cv.C += (np.array([.80, .81, .83], np.float32) - cv.C) * (w * gain * 2)[..., None].clip(0, .85)


# ---------------------------------------------------------------- sticks

CANE = seen((-.10, 0, 1), (.45, -.83, .10))


@held("cane", "Walking stick with a crook", "stick walking-stick cane crutch old elderly grandfather gentleman hiking limp wood", carry="cane", tip=.872)
def cane():
    d = CANE @ V3(0, -1, 0)  # down, seen from the fist
    r = .046
    c = d * r
    th = np.linspace(-.30, np.pi, 40)
    arc = c + Y_ * (np.cos(th) * r)[:, None] - d * (np.sin(th) * r)[:, None]
    foot = c + Y_ * r + d * np.linspace(.79, .05, 46)[:, None]
    C = smooth_curve(np.concatenate([foot[::6], arc[4::6], [arc[-1] + d * .012 + Y_ * .001]]), 150)
    s = np.linspace(0, 1, 150)
    q = np.interp(s, [0, .5, .84, .97, 1], [.0088, .0104, .0122, .0126, .0112])
    out = [bumps(tube(C, oval(2, 2, 18), np.cross(Y_, d), scale=np.c_[q, q], name="cane", **OAK), .0007, 24, 3, 2)]
    out.append(ball(C[-1], .0113, 18, 9, name="cane", **OAK))
    out.append(turned([(.0124, -.011), (.0133, -.010), (.0136, 0), (.0133, .010), (.0124, .011)], d, c + Y_ * r + d * .030, 28, name="ring", fabric="silver", color="#c3c4c6", area=3))
    out.append(turned([(.0096, -.030), (.0114, -.029), (.0128, 0), (.0136, .008), (.0132, .014), (0, .015)], d, c + Y_ * r + d * .812, 24, name="foot", fabric="rubber", color="#1b1b1c", area=2))

    def paint(cv):
        m = cv.at("cane")
        wood(cv, m, d, 2, .40)
        t = (at_(cv) @ d)
        for y in (.16, .31, .47, .60, .71):  # knots of a hazel stick
            f = np.hypot(t - y, (np.arctan2(at_(cv) @ np.cross(Y_, d), (at_(cv) - c - Y_ * r) @ Y_) - y * 40 + np.pi) % (2 * np.pi) - np.pi) if False else np.abs(t - y)
            cv.H += m * .0007 * np.exp(-(f / .006) ** 2)
            cv.shade(1 - m * .22 * np.exp(-(f / .004) ** 2))
        used(cv, cv.at("ring"), .25)

    return out, paint


@held("staff_wood", "Gnarled wooden staff", "staff wizard mage druid hermit pilgrim stick rod wand magic old wood quarterstaff shepherd monk", carry="staff", tip=1.18, lod=(7600, 1700, 460))
def staff_wood():
    rng = np.random.default_rng(4)
    y = np.linspace(-1.18, .50, 120)
    free = ease(np.abs(y), .07, .35)
    x, z = .012 * np.sin(y * 4.1 + .6) * free + .006 * np.sin(y * 11) * free, .011 * np.sin(y * 3.3 + 2) * free + .005 * np.sin(y * 9 + 1) * free
    top = np.c_[x, y, z]
    a = np.linspace(0, 2 * np.pi * 1.32, 70)
    R = .092 * (1 - .60 * a / a[-1])
    mid = top[-1] + V3(-.088, .070, 0)
    curl = np.c_[mid[0] + R * np.cos(a - .42), mid[1] + R * np.sin(a - .42) * 1.12, .018 * np.sin(a * .8) + top[-1, 2]]
    C = smooth_curve(np.concatenate([top[::6], curl[4::4]]), 250)
    s = np.linspace(0, 1, 250)
    knots = np.zeros(250)
    for k in rng.uniform(.05, .72, 9):
        if abs(np.interp(k, s, C[:, 1])) > .10:
            knots += rng.uniform(.0025, .0052) * np.exp(-((s - k) / .008) ** 2)
    r = np.interp(s, [0, .3, .48, .60, .74, .90, 1], [.0118, .0136, .0142, .0165, .0205, .0130, .0055]) + knots
    k = dict(fabric="wood", color="#5b4331", area=1)
    out = [bumps(tube(C, oval(2, 2, 22, 2.3), Z_, scale=np.c_[r, r * 1.04], name="staff", **k), .0030, (38, 11, 38), 6, 4)]
    t = np.linspace(0, 1, 90)
    for i, (turns, at, h0, h1, w) in enumerate(((1.7, .4, .20, .60, .0072), (-1.4, 2.4, .27, .64, .0062), (2.1, 4.2, .33, .56, .0050))):  # roots that wind round the head
        yy = h0 + (h1 - h0) * t
        px, pz = np.interp(yy, C[:170, 1], C[:170, 0]), np.interp(yy, C[:170, 1], C[:170, 2])
        g = np.interp(yy, C[:170, 1], r[:170]) * .92 + .045 * ease(t, .74, 1.0) * (1 if i != 1 else .7)
        b = at + turns * 2 * np.pi * t
        P = np.c_[px + g * np.cos(b), yy, pz + g * np.sin(b)]
        q = w * np.interp(t, [0, .1, .7, 1], [.25, 1, .85, .28])
        out.append(bumps(tube(P, oval(2, 2, 10), Z_, scale=np.c_[q, q], name="root", **k), .0018, 40, 8 + i, 3))
    out.append(turned([(.0165, -.052), (.0176, -.050), (.0178, 0), (.0176, .050), (.0165, .052)], Y_, (0, 0, 0), 26, name="strap", **HIDE))

    def paint(cv):
        m = cv.at("staff", "root")
        wood(cv, m, Y_, 5, .55, .0006, 1.3, .6)
        L = at_(cv)
        crack = np.abs(cv.noise(1.0, 4, 21, L * [55, 5, 55]))
        g = np.exp(-(crack / .045) ** 2) * m
        cv.H -= .0011 * g
        cv.shade(1 - .55 * g)
        cv.shade(1 + m * .22 * ease(L[..., 1], -.9, .4) - m * .25 * ease(-L[..., 1], .95, 1.18))
        wrap(cv, cv.at("strap"), .0105, .0010)

    return out, paint


def crystal(c, r, up, down, n=6, name="crystal", **k):
    """Six-sided crystal with two points and hard edges."""
    p = facets(lathe([(0, -down), (r * .93, -down * .45), (r, up * .42), (0, up)], n, name=name, **k))
    p.X[:, 1] += p.X[:, 0] * .28 * np.clip(p.X[:, 1] / up, 0, 1)  # the points are not in the middle
    return p.moved(shift=c)


@held("staff_magic", "Magic staff with a crystal", "staff wizard mage sorcerer sorceress witch magic crystal arcane sceptre scepter rod wand elf priest", carry="staff", tip=1.17, glows={"crystal": .7}, lod=(7600, 1700, 460))
def staff_magic():
    g, k = GOLD, dict(fabric="polished_metal", color="#2c2f3a", area=1)
    pr = [(0, -1.17), (.008, -1.165), (.0125, -1.10), (.0118, -1.05), (.0112, -.60), (.0118, -.10), (.0122, .10), (.0115, .40), (.0125, .455)]
    out = [lathe(np.array(pr), 28, name="shaft", **k)]
    for y, r, h in ((-1.075, .0165, .014), (-.985, .0142, .006), (-.13, .0155, .007), (-.112, .0145, .004), (.112, .0145, .004), (.13, .0155, .007), (.36, .0150, .006), (.448, .0205, .012), (.468, .0165, .010)):
        out.append(turned([(r * .75, -h), (r * .95, -h * .8), (r, 0), (r * .95, h * .8), (r * .75, h)], Y_, (0, y, 0), 28, name="ring", **g))
    t = np.linspace(0, 1, 34)
    for i in range(4):  # four horns hold the stone
        a = np.pi / 4 + i * np.pi / 2
        d = V3(np.cos(a), 0, np.sin(a))
        P = smooth_curve(np.stack([d * .012 + Y_ * .462, d * .044 + Y_ * .492, d * .054 + Y_ * .548, d * .034 + Y_ * .612, d * .018 + Y_ * .640, d * .024 + Y_ * .668]), 40)
        s = np.linspace(0, 1, 40)
        q = np.interp(s, [0, .3, .8, 1], [.0078, .0062, .0042, .0012])
        out.append(tube(P, oval(2, 2.6, 12), np.cross(d, Y_), scale=np.c_[q, q], name="horn", **g))
        out.append(tube(smooth_curve(np.stack([d * .0125 + Y_ * .16, np.cross(d, Y_) * .0136 + Y_ * .24, -d * .0136 + Y_ * .32]), 24), oval(.0034, .0034, 8), Y_ + d * .2, name="vine", **g))
    out.append(crystal(V3(0, .560, 0), .0235, .078, .072, name="crystal", region="crystal", fabric="glass", color="#58b9f2", area=2))
    for i, a in enumerate((.4, 2.6, 4.5)):
        out.append(crystal(V3(np.cos(a) * .015, .512, np.sin(a) * .015), .0085, .040, .012, name="crystal_s", region="crystal", fabric="glass", color="#58b9f2", area=2))
    out.append(turned([(.0135, -.098), (.0150, -.096), (.0152, 0), (.0150, .096), (.0135, .098)], Y_, (0, 0, 0), 26, name="strap", fabric="leather", color="#231a22", area=1))

    def paint(cv):
        used(cv, cv.at("ring", "horn", "vine", "shaft"), .22, 4)
        L = at_(cv)
        m = cv.at("shaft")
        a = np.arctan2(L[..., 0], L[..., 2])
        rune = np.abs(np.sin(L[..., 1] * 60 + np.sin(a * 2) * 1.5)) + np.abs(np.sin(a * 3))
        cv.groove(rune - .12, m & (np.abs(L[..., 1]) < 1.02) & (np.abs(L[..., 1] - .2) > .1), .05, .0004, .5)
        wrap(cv, cv.at("strap"), .0075, .0008)
        c = cv.at("crystal")
        cv.shade(1 + c * (.55 * cv.noise(38, 4, 3) + .35 * ease(L[..., 1], .50, .62) - .1))

    return out, paint


# ---------------------------------------------------------------- blades

def blade(ys, w, t, fuller=0.0, curve=None, name="blade", single=False, **k):
    """Blade along y: half widths w and half thickness t at heights ys. fuller: share of the length with a hollow; single: one edge (towards x), the back is flat."""
    k = STEEL | {"color": "#b4b8bd"} | k
    P = []
    ys, w, t = (np.asarray(q, float) for q in (ys, w, t))
    y = np.unique(np.concatenate([np.linspace(ys[0], ys[-1], 44), ys]))
    W, T = np.interp(y, ys, w), np.interp(y, ys, t)
    e = .00025
    for i, h in enumerate(y):
        a, b = W[i], T[i]
        f = fuller and float(ease(ys[0] + (ys[-1] - ys[0]) * fuller - h, 0, .06))
        if single:
            q = [(a, e), (a * .35, b), (-a * .80, b), (-a, b * .75), (-a, -b * .75), (-a * .80, -b), (a * .35, -b), (a, -e)]
        else:
            u = (1 - .62 * f)
            q = [(a, e), (a * .74, b * .62), (a * .36, b), (a * .20, b * u), (0, b * (1 - .70 * f) if f else b), (-a * .20, b * u), (-a * .36, b), (-a * .74, b * .62), (-a, e)]
            q += [(-x, -z) for x, z in q]
        P.append([(x + (curve(h) if curve else 0), h, z) for x, z in q])
    P = np.array(P).transpose(1, 0, 2)
    p = grid(P, loop=True, name=name, **k)
    end = cap(P[:, -1], 1, 0, Y_, name=name, **k)
    return join([p.outward(), end], name)


def etch_blade(cv, y1, half, curve=None, seed=3, single=False):
    m = cv.at("blade")
    L = at_(cv)
    used(cv, m, .16, seed)
    x = L[..., 0] - (curve(L[..., 1]) if curve else 0)
    w = np.interp(L[..., 1], *half)
    d = (w - x) if single else (w - np.abs(x))
    edge_light(cv, d, m, .0030, .26)
    s = cv.noise(1.0, 3, seed + 11, L * [700, 14, 700])
    cv.shade(1 + m * .10 * s)
    cv.H += m * .00003 * s


def hilt(y0, y1, r0, r1, name="grip", flat=.80, **k):
    """Handle along y, swollen in the middle."""
    t = np.linspace(0, 1, 26)
    q = np.interp(t, [0, .06, .45, .94, 1], [r0 * .9, r0, max(r0, r1) * 1.07, r1, r1 * .9])
    return tube(Y_ * (y0 + (y1 - y0) * t)[:, None], oval(2, 2 * flat, 24, 2.2), Z_, scale=np.c_[q, q], name=name, **(HIDE | k))


def crossguard(y, half, bend=.0, w=.0085, d=.0095, **k):
    u = np.linspace(-1, 1, 41)
    C = np.c_[u * half, y + bend * np.abs(u) ** 2, 0 * u]
    q = np.interp(np.abs(u), [0, .12, .22, .86, .93, 1], [1.45, 1.35, 1.0, .82, 1.15, 1.05])
    return [tube(C, oval(2 * w, 2 * d, 16, 3), Y_, scale=np.c_[q, q], name="guard", **(STEEL | k))]


@held("sword_long", "Long sword", "sword longsword knight medieval warrior paladin crusader king hero blade broadsword bastard greatsword weapon claymore", tip=.915, as_="sword")
def sword_long():
    ys, w = [.062, .10, .55, .80, .88, .915], [.0245, .0238, .0205, .0165, .0098, .0006]
    out = [blade(ys, w, [.0034, .0033, .0027, .0022, .0016, .0003], .72)]
    out += crossguard(.055, .100, .012)
    out.append(hilt(-.165, .047, .0118, .0140))
    out.append(turned([(.0138, -.004), (.0152, -.002), (.0152, .003), (.0138, .005)], Y_, (0, -.052, 0), 24, name="ring", **STEEL))
    out.append(turned([(0, -.0125), (.0130, -.0125), (.0205, -.0088), (.0250, -.004), (.0255, 0), (.0250, .004), (.0205, .0088), (.0130, .0125), (0, .0125)], Z_, (0, -.189, 0), 40, name="pommel", **STEEL))
    out.append(turned([(0, -.0142), (.0095, -.0140), (.0110, -.0115), (.0110, .0115), (.0095, .0140), (0, .0142)], Z_, (0, -.189, 0), 28, name="boss", **BRASS | {"area": 1}))
    out.append(turned([(.0125, -.006), (.0140, -.003), (.0128, .007)], Y_, (0, -.169, 0), 24, name="pommel", **STEEL))

    def paint(cv):
        etch_blade(cv, .915, (ys, w))
        used(cv, cv.at("guard", "pommel", "ring", "boss"), .32, 7)
        wrap(cv, cv.at("grip"), .0075, .0010)
        L = at_(cv)
        b = cv.at("boss")
        cv.groove(np.hypot(L[..., 0], L[..., 1] + .189) - .0078, b, .0006, .0005, .5)
        cr = np.minimum(np.abs(L[..., 0]), np.abs(L[..., 1] + .189))
        cv.groove(cr, b & (np.hypot(L[..., 0], L[..., 1] + .189) < .0074), .0011, .0006, .5)

    return out, paint


@held("sword_short", "Short sword", "sword shortsword gladius roman gladiator legionary legionnaire centurion soldier viking warrior blade weapon", tip=.60, as_="sword")
def sword_short():
    ys, w = [.052, .09, .24, .42, .53, .60], [.0275, .0262, .0232, .0262, .0170, .0006]
    out = [blade(ys, w, [.0036, .0035, .0031, .0028, .0020, .0003])]
    k = dict(fabric="wood", color="#6b4424", area=1)
    out.append(turned([(0, .036), (.026, .036), (.0325, .039), (.034, .046), (.031, .053), (.004, .056), (0, .056)], Y_, (0, 0, 0), 36, name="guard", **k))
    out[-1].X[:, 2] *= .72
    y = np.linspace(-.050, .036, 50)
    r = .0128 + .0022 * np.sin((y + .050) / .086 * 4 * 2 * np.pi - np.pi / 2) ** 1
    out.append(lathe(np.c_[r, y], 26, name="grip", fabric="bone", color="#d9cbb0", area=2))
    out.append(ball((0, -.074, 0), .0265, 28, 15, name="pommel", squash=(1.04, .94, .90), **k))
    out.append(turned([(.005, 0), (.007, .002), (.0065, .006), (0, .008)], -Y_, (0, -.099, 0), 18, name="rivet", **BRASS))
    out.append(turned([(.0325, -.002), (.0345, 0), (.0325, .002)], Y_, (0, .054, 0), 36, name="plate", **BRASS))
    out[-1].X[:, 2] *= .72

    def paint(cv):
        etch_blade(cv, .60, (ys, w), seed=9)
        wood(cv, cv.at("guard", "pommel"), X_, 3)
        used(cv, cv.at("rivet", "plate"), .3)
        g = cv.at("grip")
        cv.worn(g, .18, 60)
        L = at_(cv)
        cv.shade(1 - g * .35 * np.clip(-np.sin((L[..., 1] + .050) / .086 * 8 * np.pi - np.pi / 2), 0, 1) ** 2)

    return out, paint


@held("sword_katana", "Katana", "sword katana samurai japanese ninja ronin blade weapon", tip=.80, as_="sword")
def sword_katana():
    bend = lambda h: -.022 * np.clip((h - .05) / .75, 0, 1.1) ** 2 * 1.0 + .0 * h
    ys, w = [.050, .10, .50, .74, .775, .80], [.0158, .0152, .0132, .0118, .0085, .0008]
    out = [blade(ys, w, [.0036, .0036, .0032, .0028, .0020, .0004], curve=bend, single=True, color="#c2c6cb")]
    a = np.linspace(0, 2 * np.pi, 48, endpoint=False)
    r = .0365 + .0016 * np.cos(4 * a)
    L = np.c_[np.sin(a) * r * .95, np.cos(a) * r]
    out.append(plate(L, .0052, .35, 2, name="tsuba", **IRON).moved(turn_to(Z_, X_)[:, [0, 2, 1]] if False else np.stack([X_, Z_, Y_], 1), (0, .045, 0)))
    out.append(turned([(.0142, 0), (.0158, .002), (.0155, .018), (.0142, .020)], Y_, (0, .050, 0), 28, name="habaki", **GOLD))
    out[-1].X[:, 2] *= .52
    out.append(hilt(-.205, .042, .0132, .0142, flat=.84, name="grip", fabric="satin", color="#1d2430", area=1))
    for y, h in ((-.2075, .008), (.040, .005)):
        out.append(turned([(.0118, -h), (.0146, -h * .8), (.0152, 0), (.0146, h * .8), (.0118, h)], Y_, (0, y, 0), 28, name="cap", **IRON))
        out[-1].X[:, 2] *= .86
    out.append(turned([(0, 0), (.0105, 0), (.0118, .003), (0, .004)], -Y_, (0, -.2145, 0), 24, name="cap", **IRON))

    def paint(cv):
        q = at_(cv)
        m = cv.at("blade")
        used(cv, m, .10, 3)
        x = q[..., 0] - bend(q[..., 1])
        wv = np.interp(q[..., 1], ys, w)
        line = wv * .30 + .0016 * np.sin(q[..., 1] * 210 + 2 * cv.noise(20, 2, 5)) + .0008 * cv.noise(240, 3, 2)
        hard = np.clip(.5 + (x - line) / .0016, 0, 1) * m
        cv.C += (np.array([.86, .87, .88], np.float32) - cv.C) * (hard * .75)[..., None]
        cv.shade(1 - .16 * m * (1 - hard))
        used(cv, cv.at("tsuba", "cap", "habaki"), .4, 8, .15)
        g = cv.at("grip")
        ang = np.arctan2(q[..., 2] * 1.2, q[..., 0]) / (2 * np.pi)
        v = q[..., 1] / .034
        d = np.minimum(np.abs((v + 2 * ang) % 1 - .5), np.abs((v - 2 * ang) % 1 - .5))  # diamonds between two crossing ribbons
        gap = np.clip((d - .30) / .05, 0, 1) * g
        cv.H -= .0014 * gap
        cv.fill(gap > .5, "#d8d2c0", 2)
        cv.shade(1 - .30 * g * np.exp(-((d - .30) / .03) ** 2))
        cv.worn(g, .10, 60)

    return out, paint


@held("dagger", "Dagger", "dagger knife rogue thief assassin dirk stiletto blade weapon short", tip=.285, as_="sword", lod=(5000, 1200, 340), texel=.00018)
def dagger():
    ys, w = [.050, .08, .20, .27, .285], [.0150, .0145, .0100, .0035, .0005]
    out = [blade(ys, w, [.0032, .0031, .0024, .0012, .0003])]
    out += crossguard(.044, .046, -.010, .0062, .0072, **IRON)
    out.append(hilt(-.054, .038, .0112, .0125))
    out.append(ball((0, -.066, 0), .0150, 22, 13, name="pommel", squash=(1, .95, .9), **IRON))

    def paint(cv):
        etch_blade(cv, .285, (ys, w), seed=5)
        used(cv, cv.at("guard", "pommel"), .4, 7, .12)
        wrap(cv, cv.at("grip"), .0048, .0007, cross=False)

    return out, paint


# ---------------------------------------------------------------- axe, mace, spear

def shaft(y0, y1, r=(.0145, .0125), flat=.82, name="shaft", bend=0.0, n=18, rows=50, **k):
    t = np.linspace(0, 1, rows)
    q = np.interp(t, np.linspace(0, 1, len(r)), r)
    C = np.c_[bend * np.sin(t * np.pi), y0 + (y1 - y0) * t, 0 * t]
    return tube(C, oval(2, 2 * flat, n, 2.2), Z_, scale=np.c_[q, q], name=name, **(OAK | k))


@held("axe_battle", "Battle axe", "axe battleaxe viking barbarian dwarf warrior orc hatchet weapon executioner lumberjack", tip=.56, as_="sword", lod=(7000, 1500, 420))
def axe_battle():
    out = [shaft(-.27, .575, (.0165, .0140, .0142, .0145), .80, **DARK)]
    L = outline([(.010, .555), (.055, .552), (.118, .610), (.118, .610), (.146, .520), (.142, .420), (.108, .325), (.108, .325), (.066, .405), (.050, .468), (.010, .474), (-.018, .474), (-.018, .474), (-.018, .555), (-.018, .555)], 90)
    thick = lambda x, y: np.interp(x, [-.02, .015, .05, .10, .150], [.036, .034, .013, .0075, .0012])
    out.append(wedge(L, thick, 8, .7, name="head", **IRON | {"color": "#777a7e"}))
    B = outline([(-.016, .550), (-.048, .536), (-.098, .520), (-.098, .520), (-.048, .498), (-.016, .480), (-.016, .480)], 44)
    out.append(wedge(B, lambda x, y: np.interp(x, [-.10, -.05, -.015], [.002, .016, .032]), 5, .7, name="head", **IRON | {"color": "#777a7e"}))
    out.append(turned([(.0168, -.046), (.0205, -.044), (.0212, 0), (.0205, .044), (.0168, .046)], Y_, (0, .515, 0), 28, name="socket", **IRON | {"color": "#777a7e"}))
    for y in (.40, .435):
        out.append(studs(np.array([[0, y, .0122], [0, y, -.0122]]), np.array([[0, 0, 1.0], [0, 0, -1.0]]), .0050, .0035, 14, "dome", name="rivet", **IRON))
    for s in (1, -1):
        out.append(slab(.017, .115, .0030, (0, .428, s * .0112), .0060, name="tongue", **IRON))
    out.append(turned([(.0160, -.085), (.0178, -.083), (.0178, .083), (.0160, .085)], Y_, (0, 0, 0), 26, name="strap", **HIDE))
    out[-1].X[:, 2] *= .84
    out.append(turned([(.0165, -.030), (.0190, -.028), (.0196, 0), (.0190, .018), (.004, .023), (0, .023)], -Y_, (0, -.255, 0), 26, name="end", **IRON))
    out[-1].X[:, 2] *= .84

    def paint(cv):
        L_ = at_(cv)
        wood(cv, cv.at("shaft"), Y_, 4, .42)
        m = cv.at("head", "socket", "tongue", "rivet", "end")
        used(cv, m, .42, 6, .30)
        h = cv.at("head")
        d = .144 - np.hypot(L_[..., 0] * 1.0, (L_[..., 1] - .47) * .50) - .012 * 0
        edge_light(cv, np.clip(d - .004, 0, 1), h & (L_[..., 0] > .06), .010, .28)
        dent = np.clip(cv.noise(70, 3, 8) - .1, 0, 1) * h
        cv.H -= .0009 * dent
        band_ = np.abs(L_[..., 0] - .052 - .010 * np.sin((L_[..., 1] - .47) * 120))
        cv.groove(band_, h & (L_[..., 0] > .02), .0012, .0007, .35)
        wrap(cv, cv.at("strap"), .0095, .0010)

    return out, paint


@held("mace", "Flanged mace", "mace flanged club morningstar knight cleric priest medieval weapon warhammer hammer cudgel", tip=.47, as_="sword", lod=(6500, 1500, 420))
def mace():
    out = [shaft(-.21, .40, (.0128, .0122, .0125), 1.0, name="shaft", **IRON)]
    L = outline([(.008, .345), (.030, .352), (.047, .400), (.047, .400), (.040, .440), (.018, .470), (.008, .474), (.008, .474)], 34)
    f = wedge(L, lambda x, y: np.interp(x, [.008, .03, .05], [.010, .0065, .0030]), 3, .7, name="flange", **STEEL)
    for i in range(7):
        a = 2 * np.pi * i / 7
        out.append(f.moved(np.stack([V3(np.cos(a), 0, np.sin(a)), Y_, V3(-np.sin(a), 0, np.cos(a))], 1)))
    out.append(turned([(.0130, .325), (.0185, .330), (.0175, .345), (.0165, .40), (.0170, .468), (.0190, .476), (.0120, .490), (.0070, .510), (0, .530)], Y_, (0, 0, 0), 28, name="core", **STEEL))
    for y in (.085, -.085):
        out.append(turned([(.013, -.006), (.0205, -.004), (.0225, 0), (.0205, .004), (.013, .006)], Y_, (0, y, 0), 28, name="ring", **BRASS))
    out.append(turned([(.0135, -.078), (.0155, -.076), (.0160, 0), (.0155, .076), (.0135, .078)], Y_, (0, 0, 0), 26, name="strap", **HIDE))
    out.append(ball((0, -.222, 0), .0200, 24, 13, name="pommel", squash=(1, .85, 1), **STEEL))

    def paint(cv):
        used(cv, cv.at("shaft", "flange", "core", "pommel", "ring"), .38, 5, .14)
        L_ = at_(cv)
        r = np.hypot(L_[..., 0], L_[..., 2])
        edge_light(cv, np.clip(.047 - r, 0, 1), cv.at("flange"), .004, .22)
        wrap(cv, cv.at("strap"), .0085, .0010)

    return out, paint


@held("spear", "Spear", "spear lance pike javelin hoplite spartan viking guard tribal hunter halberd polearm weapon trident", carry="staff", tip=1.14, lod=(6000, 1400, 400))
def spear():
    out = [shaft(-1.10, .80, (.0125, .0135, .0135, .0120), 1.0, rows=70)]
    ys, w = [.845, .87, .925, 1.02, 1.085, 1.11], [.0085, .0215, .0285, .0185, .0070, .0005]
    b = blade(ys, w, [.0062, .0058, .0050, .0038, .0022, .0003])
    out.append(b)
    out.append(turned([(.0125, .715), (.0152, .718), (.0150, .76), (.0112, .82), (.0092, .855), (.004, .875), (0, .88)], Y_, (0, 0, 0), 24, name="socket", **IRON))
    out.append(turned([(.0128, -1.085), (.0145, -1.09), (.0120, -1.115), (.006, -1.135), (0, -1.14)], Y_, (0, 0, 0), 24, name="shoe", **IRON))
    out.append(turned([(.0135, -.10), (.0156, -.098), (.0158, 0), (.0156, .098), (.0135, .10)], Y_, (0, 0, 0), 26, name="strap", **HIDE))
    out.append(turned([(.0130, -.030), (.0165, -.028), (.0170, 0), (.0165, .028), (.0130, .030)], Y_, (0, .690, 0), 24, name="cord", fabric="twill", color="#7a2a20", area=2))

    def paint(cv):
        wood(cv, cv.at("shaft"), Y_, 7, .42)
        etch_blade(cv, 1.11, (ys, w), seed=6)
        used(cv, cv.at("socket", "shoe", "blade"), .30, 6, .12)
        wrap(cv, cv.at("strap"), .0090, .0009)
        wrap(cv, cv.at("cord"), .0032, .0010)

    return out, paint


# ---------------------------------------------------------------- shields: the palm looks at the owner, the front away from it (-z)

def straps(z, **k):
    """Grip behind a shield: a leather-covered bar the fist closes around."""
    a = [rod((0, -.062, 0), (0, .062, 0), (.0115, .0128, .0128, .0115), 18, 8, name="bar", **HIDE)]
    for s in (1, -1):
        a.append(tube(smooth_curve([(0, s * .058, .002), (0, s * .074, -.006), (0, s * .082, z * .75), (0, s * .100, z)], 14), oval(.018, .0050, 12, 3), X_, name="iron", **IRON))
        a.append(studs(np.array([[0, s * .094, z + .0015]]), np.array([[0, 0, 1.0]]), .0055, .0030, 12, "dome", name="iron", **IRON))
    return a


@held("shield_round", "Round wooden shield", "shield round viking norse barbarian warrior targe buckler gladiator greek hoplite spartan wood", carry="shield", side="left", lod=(7000, 1500, 420), max_size=2048, texel=.0004, as_="shield")
def shield_round():
    R, z0 = .335, -.052
    a = np.linspace(0, 2 * np.pi, 96, endpoint=False)
    rings = np.linspace(.080, R, 12)
    f = lambda r: z0 - .012 - .020 * (1 - (r / R) ** 2)  # slightly domed away from the owner
    P = np.stack([np.stack([np.sin(a) * r, np.cos(a) * r, 0 * a + f(r)], -1) for r in rings], 1)
    U = np.stack([np.stack([np.sin(a) * r, np.cos(a) * r], -1) for r in rings], 1)
    w = dict(fabric="wood", color="#8a6a45", area=1)
    front = grid(P, U[..., 0], U[..., 1], loop=True, name="front", **w)
    front = front if geom.vertex_normals(front.V, front.F)[:, 2].mean() < 0 else front.flipped()
    back = grid(P + [0, 0, .0095], U[..., 0], U[..., 1], loop=True, name="back", **w | {"color": "#6f5232"})
    back = back if geom.vertex_normals(back.V, back.F)[:, 2].mean() > 0 else back.flipped()
    c = np.c_[np.sin(a) * R, np.cos(a) * R, 0 * a + f(R) + .0045]
    out = [front, back, tube(c, oval(.020, .0205, 12, 2.6), -Z_, closed=True, name="rim", **HIDE | {"color": "#4b2f1b"})]
    r = np.linspace(0, 1, 16)
    boss = np.c_[np.r_[.112, .108, .088, .084 * np.cos(r[1:] * np.pi / 2)], np.r_[.000, .0030, .0040, .0040 + .058 * np.sin(r[1:] * np.pi / 2)]]
    zb = f(.10) + .001
    out.append(turned(boss, -Z_, (0, 0, zb), 48, name="boss", **IRON))
    out.append(turned(np.c_[boss[2:, 0] * .965, boss[2:, 1] - .003], -Z_, (0, 0, zb), 36, name="hollow", **IRON).flipped())
    b = 2 * np.pi * np.arange(8) / 8 + .2
    out.append(studs(np.c_[np.sin(b) * .1005, np.cos(b) * .1005, 0 * b + zb - .0032], np.tile(-Z_, (8, 1)), .0052, .0032, 12, "dome", name="rivet", **STEEL))
    b = 2 * np.pi * np.arange(24) / 24
    out.append(studs(np.c_[np.sin(b) * (R - .001), np.cos(b) * (R - .001), 0 * b + f(R) - .0052], np.tile(-Z_, (24, 1)), .0042, .0024, 10, "dome", name="rivet", **STEEL))
    out.append(slab(.034, 2 * R - .05, .012, (0, 0, z0 + .0095), .005, name="batten", **w | {"color": "#6f5232"}))
    out += straps(z0 + .006)

    def paint(cv):
        L = at_(cv)
        m = cv.at("front", "back")
        bw = .083
        q = (L[..., 0] / bw) % 1
        k = np.floor(L[..., 0] / bw)
        L2 = L.copy()
        L2[..., 2] = k * .37
        M = np.array([95, 5.5, 95])
        n, fine = cv.noise(1.0, 4, 3, L2 * M), cv.noise(1.0, 3, 4, L2 * M * 3)
        cv.shade(1 + m * (.34 * n - .20 * np.clip(fine, 0, 1) + .12 * np.sin(k * 7.7)))
        cv.H += m * .0003 * (n * .6 - np.clip(fine, 0, 1))
        r_ = np.hypot(L[..., 0], L[..., 1])
        fr = cv.at("front")
        ang = np.arctan2(L[..., 0], L[..., 1]) + 1.15 * (r_ - .1) / R  # painted swirl
        wing = (np.floor(ang / (np.pi / 4)) % 2 == 0) & fr & (r_ < R - .006)
        chip = np.clip((cv.noise(30, 5, 9) + .30 + .25 * fine) * 6, 0, 1)
        cv.fill(wing & (chip > .5), "#8c2a20", 2)
        cv.shade(1 + (wing & (chip > .5)) * (.16 * n - .05))
        gap = np.minimum(q, 1 - q) * bw
        cv.groove(gap, m, .0011, .0014, .65)
        cut = np.abs(cv.noise(1.0, 2, 31, L * [9, 34, 9] + 3))
        cv.groove(cut * .02, fr & (cv.noise(6, 2, 12) > .18), .0004, .0008, .35)
        used(cv, cv.at("boss", "rivet", "iron", "hollow"), .42, 5, .22)
        cv.worn(cv.at("rim"), .22, 30)
        rm = cv.at("rim")
        cv.groove(np.abs((np.arctan2(L[..., 0], L[..., 1]) * 24 / (2 * np.pi)) % 1 - .5) * .06, rm, .0012, .0006, .3)
        wood(cv, cv.at("batten"), Y_, 6)
        wrap(cv, cv.at("bar"), .0085, .0009)

    return out, paint


@held("shield_knight", "Knight's shield with a cross", "shield kite heater knight crusader paladin templar medieval heraldry coat-of-arms king guard", carry="shield", side="left", lod=(7000, 1500, 420), max_size=2048, texel=.0004, as_="shield")
def shield_knight():
    half, top, low, z0 = .245, .285, -.420, -.050
    n, m = 45, 41
    v = np.linspace(0, 1, n)  # from the top edge to the point
    y = top + (low - top) * v
    wide = half * np.where(v < .34, 1 - .010 * (v / .34) ** 2, .99 * np.sqrt(np.clip(1 - np.clip((v - .34) / .66, 0, 1) ** 2.15, 0, 1)))
    wide[-1] = .0012
    u = np.linspace(-1, 1, m)
    S = u[None] * wide[:, None]
    H = np.repeat(y[:, None], m, 1) + (.022 * (1 - (u[None] * 1) ** 2) - .010) * (1 - ease(v, 0, .30))[:, None]  # the upper edge is slightly arched
    Z = z0 - .058 * (1 - (S / half) ** 2) + .012
    P = np.stack([S, H, Z], -1)
    s_ = half * np.arcsin(np.clip(S / half, -1, 1)) * .0 + S * 1.03
    k = dict(fabric="leather_worn", color="#d8d3c6", area=1)
    front = grid(P, s_, H, name="front", **k)
    front = front if geom.vertex_normals(front.V, front.F)[:, 2].mean() < 0 else front.flipped()
    back = grid(P + [0, 0, .0105], s_, H, name="back", fabric="wood", color="#6d4f31", area=0)
    back = back if geom.vertex_normals(back.V, back.F)[:, 2].mean() > 0 else back.flipped()
    E = np.concatenate([P[0], P[1:, -1], P[::-1][1:-1, 0]]) + [0, 0, .0052]
    rim = smooth_curve(E, 220, True)
    corners = [int(np.argmin(np.linalg.norm(rim - q, axis=1))) for q in (P[0, 0] + [0, 0, .0052], P[0, -1] + [0, 0, .0052], P[-1, m // 2] + [0, 0, .0052])]
    N = geom.normalize(np.stack([S[0, 0] * 0 + rim[:, 0] / half * -.45, 0 * rim[:, 0], 0 * rim[:, 0] - 1], 1))
    out = [front, back, tube(rim, oval(.016, .0185, 12, 3), N, closed=True, name="rim", **STEEL | {"color": "#9a9da1"})]
    j = np.linspace(0, 220, 31)[:-1].astype(int)
    out.append(studs(rim[j] + N[j] * .0090, N[j], .0046, .0028, 10, "dome", name="rivet", **STEEL))
    out += straps(z0 - .018)
    # strap over the forearm (it runs from the fist back along -x)
    t = np.linspace(-1, 1, 24)
    arm = np.c_[0 * t - .185, t * .062, np.interp(np.abs(t), [0, .55, 1], [.052, .040, z0 - .020])]
    out.append(tube(smooth_curve(arm, 30), oval(.040, .0042, 14, 4), X_ * 0 + Z_ * .2 + Y_ * .0 + X_, name="belt", **HIDE))

    def paint(cv):
        L = at_(cv)
        f = cv.at("front")
        cv.worn(f, .10, 14)
        cw, cy = .036, .075
        cross = np.maximum(cw - np.abs(L[..., 0]), cw - np.abs(L[..., 1] - cy))
        edge = np.minimum(np.abs(L[..., 0]), np.abs(L[..., 1] - cy))
        chip = cv.noise(26, 5, 9) + .30
        cv.fill(f & (cross > 0) & (chip > 0), "#9c1f1f", 2)
        cv.groove(np.abs(cross), f, .0010, .0004, .35)
        fine = cv.noise(300, 3, 5)
        cv.H += f * .0002 * fine
        scr = np.abs(cv.noise(1.0, 2, 31, L * [30, 8, 9] + 3))
        cv.groove(scr * .02, f & (cv.noise(7, 2, 12) > .12), .0004, .0007, .40)
        cv.shade(1 - f * .28 * ease(-L[..., 1], .10, .42) * np.clip(.6 + cv.noise(12, 4, 14), 0, 1))
        b = cv.at("back")
        wood(cv, b, Y_, 6)
        cv.groove(np.abs((L[..., 0] / .07) % 1 - .5) * .07 - .0, b, .0012, .0008, .5)
        used(cv, cv.at("rim", "rivet", "iron"), .40, 5, .10)
        wrap(cv, cv.at("bar"), .0085, .0009)
        cv.worn(cv.at("belt"), .2, 40)

    return out, paint


# ---------------------------------------------------------------- bow

@held("bow_long", "Longbow", "bow longbow archer archery ranger elf hunter hunting medieval weapon recurve", carry="bow", side="left", tip=.80, as_="bow", lod=(5500, 1400, 400))
def bow_long():
    t = np.linspace(-1, 1, 121)
    y = .80 * np.sin(t * 1.18) / np.sin(1.18)
    x = -.215 * np.abs(t) ** 2.15 + .010  # the ends come back to the archer; the back of the bow looks to the knuckles
    x += .030 * ease(np.abs(t), .86, 1.0) * 1.0
    C = np.c_[x, y, 0 * t]
    r = np.interp(np.abs(t), [0, .07, .12, .9, 1], [.0150, .0145, .0140, .0068, .0050])
    out = [tube(C, oval(2, 2, 18, 2.4), Z_, scale=np.c_[r * .92, r * np.interp(np.abs(t), [0, .12, 1], [1, 1.18, .95])], name="limb", **OAK | {"color": "#7d4d27"})]
    out.append(tube(C[52:69], oval(2, 2, 22), Z_, scale=np.c_[r[52:69] * 1.10, r[52:69] * 1.13], name="strap", **HIDE))
    for s in (3, -4):
        e = C[s]
        out.append(ball(e, .0088, 14, 9, name="tip", squash=(1, 1.9, 1), fabric="bone", color="#cfc2a4", area=0))
    st = np.linspace(C[3], C[-4], 60)
    out.append(tube(st, oval(.0034, .0034, 7), Z_, name="string", region="string", fabric="linen", color="#d9cfb8", area=3))
    out.append(tube(st[27:33] * [1, 1, 1], oval(.0052, .0052, 8), Z_, name="serving", region="string", fabric="linen", color="#7a2a20", area=3))

    def paint(cv):
        wood(cv, cv.at("limb"), Y_, 8, .42)
        L = at_(cv)
        wrap(cv, cv.at("strap"), .0080, .0009)
        m = cv.at("limb")
        for h in (.62, .655, .69):
            cv.fill(m & (np.abs(np.abs(L[..., 1]) - h) < .008), "#5a1d17", 2)
        wrap(cv, m & (np.abs(np.abs(L[..., 1]) - .655) < .043), .0032, .0005)

    return out, paint
