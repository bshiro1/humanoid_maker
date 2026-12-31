"""Armour: plate, leather, mail and a modern plate carrier, modelled on the reference body. Build them with outfit_things.py.

Plates follow the shape of any body, but in a pose every plate stays stiff (item.json "plates")."""
import functools

from outfit_gear import _stiff, pouch, stiffen
from outfit_model import band, shell
from outfit_things import *  # noqa: F403
from outfit_things import FRONT, J, LEFT, UP, box, buckle, dataclasses, evenly, frame, geom, grid, join, local, mirror, np, old_metal, oval, ribbon, smooth_curve, solid, studs, taut, thing, tube, words, stamp, wrap  # noqa: E402

V3 = lambda *a: np.array(a, float)
ease = lambda x, a, b: (lambda t: t * t * (3 - 2 * t))(np.clip((x - a) / (b - a), 0, 1))
deg = np.radians
AX = (0.0, .012)  # x, z of the upright line inside the trunk
STEEL = dict(fabric="polished_metal", color="#868a91", area=1)  # "steel" is rougher and clouded: whole plates of it looked like marble
TRIM = dict(fabric="brass", color="#b7985a", area=2)
STRAP = dict(fabric="leather", color="#3a2416", area=3)


def trunk(a0, a1, y0, y1, off, na=72, ny=46, S="torso", loop=False):
    """Net around the trunk: angles from the front (degrees, + = left), heights y0(a) .. y1(a), distance off(a, y). Extra columns: angle, share of the height."""
    a = deg(np.linspace(a0, a1, na + 1)[:-1] if loop else np.linspace(a0, a1, na))
    f = lambda q: np.broadcast_to(np.asarray(q(a) if callable(q) else q, float), a.shape)
    v = np.linspace(0, 1, ny)
    y = f(y0)[:, None] + (f(y1) - f(y0))[:, None] * v
    A = np.repeat(a[:, None], ny, 1)
    P = solid(S).around(AX, y, A, off(A, y) if callable(off) else off)
    return np.concatenate([P, np.stack([A, np.repeat(v[None], na, 0)], -1)], -1)


def piece(net, t=.0016, roll=.0036, name="plate", loop=False, sides=True, trim=None, mid=None, boss=False, lean=0.0, **k):
    """A plate from a net: thickness and rolled edges. boss: the net is a cup that closes in its last column, a rivet sits there. lean: see outfit_model.Part."""
    k = k or STEEL
    p = grid(net, loop=loop, name=name, **k)
    c = net[..., :3].reshape(-1, 3).mean(0) if mid is None else np.asarray(mid, float)
    N = geom.vertex_normals(p.V, p.F)
    if (N * (p.V - c)).sum() < 0:
        p = p.flipped()
    out = list(shell(p, t, 3, inner="in"))
    out[0].rolled, out[0].lean = bool(roll), lean
    if roll:
        q = trim or k
        X = net[..., :3]
        prof = oval(roll, roll, 9)
        if loop:
            for e in (X[:, 0],) if boss else (X[:, 0], X[:, -1]):
                out.append(tube(e, prof, geom.normalize(e - e.mean(0)), closed=True, name="roll", edge=len(out), **q))
            if boss:
                z = geom.normalize(X[:, -1].mean(0) - c)
                out.append(studs((X[:, -1].mean(0) - z * .0006)[None], z[None], .0058, .0034, 16, "dome", name="rivet", **q))
        else:
            e = np.concatenate([X[:, 0], X[-1, 1:], X[-2::-1, -1], X[0, -2:0:-1]]) if sides else None
            if sides:
                e = evenly(np.concatenate([e, e[:1]]), min(len(e), 170), True)
                d = geom.normalize(np.cross(np.roll(e, -1, 0) - np.roll(e, 1, 0), geom.normalize(e - c)))
                out.append(tube(e, prof, geom.normalize(e - c), closed=True, name="roll", edge=len(out), **q))
            else:
                for e in (X[:, 0], X[:, -1]):
                    out.append(tube(e, prof, geom.normalize(e - c), name="roll", edge=len(out), **q))
    return out


def limb(S, c0, c1, t0, t1, off, a0=None, a1=None, up=UP, na=56, nt=34):
    """Net around a limb between two joints. off: number or f(t 0..1, angle)."""
    t, a = np.linspace(t0, t1, nt), np.linspace(0, 2 * np.pi, na + 1)[:-1] if a0 is None else deg(np.linspace(a0, a1, na))
    A, T = np.meshgrid(a, t, indexing="ij")
    u = (T - t0) / (t1 - t0)
    P = wrap(solid(S), c0, c1, T, A, off(u, A) if callable(off) else off, up)
    return np.concatenate([P, np.stack([A, u], -1)], -1)


def dome(S, c, ax, top, low, high, wide, off, n=48, m=14):
    """Net of a cup over a joint c between the joints top and low. ax: where the cup points, high: half height (metres), wide: half angle (degrees)."""
    c = np.asarray(c, float)
    u, w = geom.normalize(top - c), geom.normalize(c - low)
    ax = geom.normalize(np.asarray(ax, float) - geom.normalize(u + w) * (np.asarray(ax, float) @ geom.normalize(u + w)))
    s = np.cross(geom.normalize(u + w), ax)
    R, A = np.meshgrid(np.linspace(1, .03, m), np.arange(n) / n * 2 * np.pi)
    q = (np.abs(np.cos(A)) ** 2.6 + np.abs(np.sin(A)) ** 2.6) ** (-1 / 2.6)  # a rounded square
    h, f = R * q * np.cos(A) * high, R * q * np.sin(A) * deg(wide)
    O = c + np.where((h > 0)[..., None], u, w) * h[..., None]
    P = solid(S).hit(O, np.cos(f)[..., None] * ax + np.sin(f)[..., None] * s, .2, off(R, A))
    return np.concatenate([P, np.stack([A, R], -1)], -1)


TAS = (-76, 20)  # outer and inner edge of the plate on the thigh
JJ = {k: J[k].astype(float) for k in ("left_arm", "left_elbow", "left_hand", "left_leg", "left_knee", "left_foot")}


def stiff(parts, plate, ride=(), **more):
    """These parts are one plate of metal (item.json "ride": the bones that carry it)."""
    return [dataclasses.replace(p, plate=plate, ride=tuple((ride if isinstance(ride, dict) else dict(ride)).items())) for p in parts]


@functools.lru_cache(maxsize=1)
def _shoulder():
    """A calm shape around the shoulder and the upper arm: distance from the line of the arm for angles (0 = up, + = front) and metres along it (0 = joint, - = towards the neck)."""
    from scipy.ndimage import gaussian_filter

    c, T = JJ["left_arm"], geom.normalize(JJ["left_elbow"] - JJ["left_arm"])
    u = geom.normalize(UP - (UP @ T) * T)
    s = np.cross(T, u)
    a, t = np.radians(np.linspace(-130, 130, 131)), np.linspace(-.085, .175, 105)
    A, Q = np.meshgrid(a, t, indexing="ij")
    O = c + T * Q[..., None]
    r = np.linalg.norm(solid("arm").hit(O, np.cos(A)[..., None] * u + np.sin(A)[..., None] * s, .25) - O, axis=-1)
    r = np.maximum(gaussian_filter(r, (7, 6), mode="nearest"), r)
    return c, T, u, s, a, t, gaussian_filter(r, (3, 3), mode="nearest")


def round_plate(t0, t1, wide, off, na=64, nt=14):
    """Net of a plate around the shoulder. t0, t1: upper and lower edge along the arm as functions of x (-1 back .. 1 front), wide: half angle in degrees, off(q, x, a, t): height over the calm shape."""
    from scipy.ndimage import map_coordinates

    c, T, u, s, a0, tt, R = _shoulder()
    X, Q = np.meshgrid(np.linspace(-1, 1, na), np.linspace(0, 1, nt), indexing="ij")
    end = np.clip(1 - np.abs(X) ** 9, .50, 1)  # rounded ends
    lo, hi = t0(X), t1(X)
    m, h = (lo + hi) / 2, (hi - lo) / 2
    t, A = m + h * end * (2 * Q - 1), deg(wide) * X
    r = map_coordinates(R, [(A - a0[0]) / (a0[1] - a0[0]), (t - tt[0]) / (tt[1] - tt[0])], order=1, mode="nearest") + off(Q, X, A, t)
    P = c + T * t[..., None] + r[..., None] * (np.cos(A)[..., None] * u + np.sin(A)[..., None] * s)
    return np.concatenate([P, np.stack([A, Q], -1)], -1)


CARRY = ((.62, .38), (.40, .60), (.18, .82), (0, 1), (0, 1))  # how much the collar bone and the arm say about cap and plates


def lames(count, k, t=.0016, roll=.0034, base=.0095, trim=None, edge=None, step=.0034, length=.043, pitch=.030, keel=.0032, guard=.010, name="lame"):
    """Shoulder guard: a cap over the joint and plates below it that lie under each other like tiles down the arm. edge: colour of the rolled border of the cap."""
    out, c = [], JJ["left_arm"]
    axis = geom.normalize(JJ["left_elbow"] - c)
    bulge = lambda a, x: .0085 * np.exp(-((x + .004) / .050) ** 2) * np.clip(np.cos(a * .8), 0, 1)
    ridge = lambda a: keel * np.exp(-np.abs(a / .10) ** 1.5)
    for i in range(count):
        if i == 0:
            net = round_plate(lambda x: -.076 + .052 * x ** 2, lambda x: .053 - .010 * x ** 4, 92,
                              lambda q, x, a, m: base + .0075 + bulge(a, m) + ridge(a) * (1 - q ** 6) + .0030 * q ** 6 + guard * np.clip(1 - q / .30, 0, 1) ** 2 * np.exp(-(x / .55) ** 4), 72, 26)
        else:
            b, lift = .039 + pitch * (i - 1), base + step * .30 * (count - 1 - i)
            net = round_plate(lambda x: b + .002 * x ** 2, lambda x: b + length - .011 * x ** 4, 98 - 2 * i,
                              lambda q, x, a, m: lift + (step + .0006) * q ** 1.5 + .30 * bulge(a, m - .03) + ridge(a) * .7 * q ** .5, 66, 12)
        mid = c + axis * float(((net[..., :3] - c) @ axis).mean())
        one = piece(net, t, roll, name + str(i), mid=mid, trim=(edge or trim) if i == 0 else trim, lean=.0018, **k)
        if i:
            q = net[[4, -5], 6, :3]
            z = geom.normalize(q - mid)
            one.append(studs(q + z * .0004, z, .0036, .0026, 12, "dome", name="rivet", **(TRIM if trim is None else trim)))
        out += stiff(one, name + str(i), {n: w for n, w in zip(("left_shoulder", "left_arm"), CARRY[i]) if w})
    return out


def gorget(k, off=.0100, high=.030, down=(.080, .064, .066), t=.0018, roll=.0042, trim=None):
    """Neck guard: a standing collar that runs out into a yoke over collar bones, shoulders and back (down: its length in front, at the side, behind)."""
    from scipy.ndimage import gaussian_filter, gaussian_filter1d

    n, S = geom.normalize(V3(0, 1, .30)), solid("neck")
    P, N = taut(S, (0, 1.470, .020), n, .002, off, 128, 3, blur=6)
    ring, N = P[:, 1], gaussian_filter1d(N[:, 1], 6, axis=0, mode="wrap")
    a = np.linspace(0, 2 * np.pi, 129)[:-1]
    N = geom.normalize(N - (N @ n)[:, None] * n)
    long = down[1] + (down[0] - down[1]) * np.clip(np.cos(a), 0, 1) ** 2 + (down[2] - down[1]) * np.clip(-np.cos(a), 0, 1) ** 2 + .010 * np.exp(-((a + np.pi) % (2 * np.pi) - np.pi) ** 2 / .05)
    up = [ring + n * h * (1 - .16 * np.clip(np.cos(a), 0, 1)[:, None]) + N * (.0050 * (h / high) ** 2 + .0012) for h in np.linspace(high, 0, 9)]
    p, rows, m = ring.copy(), [], 14
    for i in range(m):
        g = S.normal(p)
        d = geom.normalize(N - UP * .55)
        d = geom.normalize(d - np.einsum("nd,nd->n", d, g)[:, None] * g)
        p = S.snap(p + d * (long / m)[:, None], off + .0075 * ((i + 1) / m) ** 1.2)
        p = gaussian_filter1d(p, 2.5, axis=0, mode="wrap")
        rows.append(p)
    X = np.stack(up + rows, 1)
    X = np.stack([gaussian_filter(X[..., j], (2.0, 1.3), mode=("wrap", "nearest")) for j in range(3)], -1)
    q = np.r_[np.linspace(0, .30, 9), np.linspace(.30, 1, m + 1)[1:]]
    net = np.concatenate([X, np.stack(np.broadcast_arrays(a[:, None], q[None]), -1)], -1)
    out = piece(net, t, roll, "collar", loop=True, trim=trim or TRIM, mid=(0, 1.44, .01), **k)
    i = [6, 26, 102, 122, 46, 82]
    z = geom.normalize(np.cross(X[(np.array(i) + 1) % 128, -4] - X[np.array(i) - 1, -4], X[i, -3] - X[i, -5]))
    z *= np.sign(np.einsum("nd,nd->n", z, X[i, -4] - V3(0, 1.36, 0)))[:, None]
    out.append(studs(X[i, -4] + z * .0004, z, .0040, .0028, 12, "dome", name="rivet", **(trim or TRIM)))
    return stiff(out, "gorget", {"neck": .3, "spine_3": .7})


def armholes(top=1.398, side=1.245):
    return lambda a: np.interp(np.degrees(np.abs((a + np.pi) % (2 * np.pi) - np.pi)), [0, 20, 40, 52, 66, 82, 100, 116, 130, 142, 160, 180], [top - .024, top - .012, top, top - .014, top - .085, side, side, top - .100, top - .020, top - .002, top + .002, top + .004])


def shoulder_straps(k, width=.036, x=.092, th=.0034, metal=TRIM, off=.013):
    A, N = ribbon(solid("torso"), [(x, 1.372, .078), (x + .003, 1.408, .045), (x + .001, 1.428, -.012), (x - .004, 1.405, -.066), (x - .008, 1.365, -.090)], width, off, 46, 5)
    M = frame(N[6, 2], A[10, 2] - A[4, 2])
    return [band(A, N, th, name="strap", **k)] + buckle(A[6, 2] + N[6, 2] * th * 1.3, M, .034, width + .010, .0040, shape=2.6, **metal)


def plate(full=True):
    k, out = STEEL, []
    top = armholes()
    bulge = lambda a, y: .012 + .026 * np.exp(-((y - 1.165) / .115) ** 2) * np.clip(np.cos(a), 0, 1) ** 1.6 + .0075 * np.exp(-(np.abs(a) / .085) ** 1.3) * ease(y, 1.02, 1.10) + .004 * np.exp(-((y - 1.035) / .012) ** 2)
    chest = {"spine_3": .8, "spine_2": .2}
    out += stiff(piece(trunk(-97, 97, lambda a: 1.045 - .014 * np.exp(-(a / .5) ** 2), top, bulge, 84, 50), .0020, .0052, "breast", mid=(0, 1.2, 0), trim=TRIM, **k), "breast", chest)
    out += stiff(piece(trunk(94, 266, 1.045, top, lambda a, y: .0105 + .004 * np.exp(-((y - 1.035) / .012) ** 2), 76, 46), .0020, .0046, "back", mid=(0, 1.2, 0), trim=TRIM, **k), "breast", chest)
    st = shoulder_straps(STRAP)
    out += st + [mirror(q) for q in st]
    out += gorget(k)
    # hoops around the hips
    for i, (y, w, fl) in enumerate(((1.022, .052, .006), (.985, .050, .012), (.948, .050, .019), (.910, .052, .027))):
        P, N = taut(solid("hips") if y < 1.0 else solid("torso"), (0, y, .010), UP, w, .0135 + .0010 * i, 150, 7, blur=4, tight=.9)
        s = np.linspace(1, 0, 7)[None, :, None]
        P = P + N * (fl * .5 * s ** 1.5 + .0045 * i * .6 + (.0035 if i else 0) * (1 - s))
        net = np.concatenate([P, np.stack(np.broadcast_arrays(np.linspace(0, 2 * np.pi, 150)[:, None], np.linspace(0, 1, 7)[None]), -1)], -1)
        q = [2, 48, 102, 148]
        out += stiff(piece(net, .0016, .0038, "hoop%d" % i, loop=True, mid=(0, y, .01), lean=.0020, **k) + [studs(P[q, 5] + N[q, 5] * .0002, N[q, 5], .0036, .0026, 12, "dome", name="rivet", **TRIM)],
                     "hoop%d" % i, ({"spine_1": .7, "hips": .3}, {"spine_1": .2, "hips": .8}, {"hips": 1}, {"hips": 1})[i])
    left = []
    L0, L1, L2 = JJ["left_leg"], JJ["left_knee"], JJ["left_foot"]
    net = limb("leg", L0, L1, .035, .345, lambda t, a: .034 - .012 * t + .006 * t ** 6, *TAS, FRONT, 46, 30)
    left += piece(net, .0018, .0042, "tasset", mid=L0 * .6 + L1 * .4, trim=TRIM, **k)
    for i in (10, -11):  # leather straps carry it
        e, n = net[i, 0, :3], geom.normalize((net[i, 0, :3] - L0) * [1, 0, 1])
        s = geom.normalize(np.cross(UP, n))
        c = np.stack([e + UP * h + n * o for h, o in ((.052, -.004), (.030, .0025), (.006, .0050), (-.022, .0032))])
        left.append(band(smooth_curve(c, 14)[:, None] + s * np.linspace(-.011, .011, 5)[None, :, None], np.broadcast_to(n, (14, 5, 3)), .0032, name="strap", **STRAP))
        left.append(studs((e - UP * .014 + n * .0072)[None], n[None], .0050, .0030, 14, "dome", name="rivet", **TRIM))
    left = stiff(left, "tasset", {"left_leg*": 1})
    left += lames(4, k, edge=TRIM)
    A0, A1, A2 = JJ["left_arm"], JJ["left_elbow"], JJ["left_hand"]
    if full:
        left += stiff(piece(limb("arm", A0, A1, .505, .845, lambda t, a: .0078 + .0055 * t ** 8, up=UP), .0016, .0036, "rerebrace", loop=True, **k), "rerebrace", {"left_arm*": 1})
        left += stiff(piece(limb("arm", A1, A2, .150, .885, lambda t, a: .0080 + .0075 * (1 - t) ** 5 + .0085 * t ** 7, up=UP, nt=40), .0016, .0040, "vambrace", loop=True, trim=TRIM, **k), "vambrace", {"left_elbow*": 1})
        e = geom.normalize(geom.normalize(A1 - A0) - geom.normalize(A2 - A1) + V3(.10, .10, -.75))
        cup = lambda r, a: .0125 + .015 * (1 - np.clip(r, 0, 1) ** 2) + .010 * np.exp(-(r / .20) ** 2)
        left += stiff(piece(dome("arm", A1, e, A0, A2, .058, 92, cup), .0018, .0038, "couter", loop=True, mid=A1, boss=True, **k), "couter", {"left_arm*": .5, "left_elbow*": .5})
        kn = geom.normalize(V3(.08, .05, 1))
        left += stiff(piece(limb("leg", L0, L1, .385, .855, lambda t, a: .0095 + .003 * (1 - t) ** 6 + .004 * t ** 8, -128, 92, FRONT, 60, 36), .0018, .0040, "cuisse", mid=(L0 + L1) / 2, **k), "cuisse", {"left_leg*": 1})
        left += stiff(piece(dome("leg", L1 + [0, .004, 0], kn, L0, L2, .074, 88, lambda r, a: .0150 + .014 * (1 - np.clip(r, 0, 1) ** 2) + .008 * np.exp(-(np.sin(a) * r / .16) ** 2) * (1 - r ** 4)), .0018, .0038, "poleyn", loop=True, mid=L1, trim=TRIM, boss=True, **k), "poleyn", {"left_leg*": .5, "left_knee*": .5})
        left += stiff(piece(limb("leg", L1, L2, .185, .885, lambda t, a: .0085 + .0085 * (1 - t) ** 6 + .008 * t ** 8 + .0055 * np.exp(-(np.minimum(a, 2 * np.pi - a) / .16) ** 2), up=FRONT, na=64, nt=44), .0016, .0040, "greave", loop=True, trim=TRIM, **k), "greave", {"left_knee*": 1})
        for c0, c1, t, S, w in ((L0, L1, .56, "leg", .024), (L0, L1, .74, "leg", .024)):  # straps behind the thigh
            a = np.linspace(deg(118), deg(242), 30)
            q = np.stack([wrap(solid(S), c0, c1, t + (v - .5) * w / np.linalg.norm(c1 - c0), a, .0085, FRONT) for v in np.linspace(0, 1, 5)], 1)
            n = geom.normalize(q - (c0 + (c1 - c0) * t))
            left.append(band(q, n, .0030, name="strap", **STRAP))
    out += left + [mirror(p) for p in left]

    def paint(cv):
        m = cv.mask & ~cv.at("strap")
        a, v = cv.col(0), cv.col(1)
        b = cv.at("breast")
        for d in (-.52, -.26, .26, .52):  # flutes that open like a fan
            cv.ridge((a - d * (1.35 - .75 * v)) * .14, b & (v > .10) & (v < .80), .0020, .0011)
            cv.shade(1 - .16 * b * np.exp(-(((a - d * (1.35 - .75 * v)) * .14 - .0030) / .0016) ** 2) * (v > .10) * (v < .80))
        for q, w in (("breast", .40), ("back", .40), ("tasset", .16), ("cuisse", .20), ("greave", .27), ("vambrace", .19), ("rerebrace", .11)):
            for t in (.0065,):
                cv.groove(np.minimum(v, 1 - v) * w - t, cv.at(q), .0008, .0008, .40)
        g = cv.at("greave", "vambrace")
        for s in (np.pi / 2, 3 * np.pi / 2):  # two halves with a hinge line
            cv.groove((a - s) * .05, g, .0005, .0009, .6)
        cv.groove((v - .90) * .113, cv.at("lame0"), .0007, .0008, .40)
        for i in range(1, 4):
            cv.groove((v - .80) * .043, cv.at("lame%d" % i), .0006, .0006, .35)
        cv.groove((v - .93) * .110, cv.at("collar"), .0007, .0008, .40)
        old_metal(cv, m, .16, 3)
        cv.H += .0004 * cv.noise(34, 3, 8) * m
        cv.shade(1 + .05 * cv.noise(9, 3, 2) * m)
        cv.worn(cv.at("strap"), .14, 30)

    return out, paint


AR = dict(slot="armor", moves="cloth", gap=.004, thickness=.0016, plates=True)  # no see_through: leggings came through the greaves, because nothing under a plate was left out
BIG = dict(lod={2: 28000, 3: 8000, 4: 4200}, texel=.0005, nets=True)
thing("armor_plate", "Full plate armour", tags="knight medieval fantasy warrior", opt=BIG, **AR)(plate)
thing("armor_cuirass", "Breastplate with shoulders", tags="knight medieval fantasy guard soldier", args=dict(full=False), opt=BIG, **AR)(plate)


# ---------------------------------------------------------------- leather

def leather():
    k = dict(fabric="leather_worn", color="#5b3a22", area=1)
    dk = dict(fabric="leather", color="#2e1c11", area=2)
    m = dict(fabric="steel", color="#9b9d9c", area=3)
    out = []
    top = armholes(1.402, 1.235)
    chest = lambda a, y: .0085 + .007 * np.exp(-((y - 1.235) / .06) ** 2) * np.clip(np.cos(a), 0, 1) + .003 * np.exp(-((y - 1.03) / .02) ** 2)
    out += piece(trunk(-93, 93, 1.015, top, chest, 80, 48), .0046, .0062, "breast", mid=(0, 1.2, 0), trim=dk, **k)
    out += piece(trunk(98, 262, 1.015, top, lambda a, y: .0085, 72, 44), .0046, .0062, "back", mid=(0, 1.2, 0), trim=dk, **k)
    # second layer over the chest and riveted ribs
    out += piece(trunk(-60, 60, lambda a: 1.225 - .030 * np.cos(a * 1.5), lambda a: top(a) - .022, lambda a, y: chest(a, y) + .0052, 54, 22), .0040, .0046, "yoke", mid=(0, 1.2, 0), trim=dk, **k)
    for y in (1.075, 1.125, 1.175):
        n = trunk(-86, 86, y - .015, y + .015, lambda a, h: chest(a, h) + .0050, 60, 6)
        out += piece(n, .0036, .0036, "rib", mid=(0, 1.2, 0), **dk)
        q = n[4:-4:9, 3, :3]
        z = geom.normalize((q - V3(0, 0, AX[1])) * [1, 0, 1])
        out.append(studs(q + z * .0002, z, .0044, .0034, 14, "dome", name="rivet", **m))
    st = shoulder_straps(dk, .044, off=.0125, metal=m)
    out += st + [mirror(q) for q in st]
    # belt and two rows of hanging strips
    P, N = taut(solid("torso"), (0, 1.022, .010), UP, .046, .0160, 200, 5, blur=4, tight=.92)
    out.append(band(P, N, .0046, True, name="belt", **dk))
    out += buckle(P[0, 2] + N[0, 2] * .0066, frame(N[0, 2], P[3, 2] - P[-3, 2]), .062, .062, .0062, shape=2.2, **m)
    H = solid("hips")
    for r, (count, y1, w, off) in enumerate(((22, .800, .062, .0125), (22, .870, .058, .0185))):
        a = (np.arange(count) + (.5 if r else 0)) / count * 2 * np.pi
        hs = np.linspace(1.012, y1, 26)
        for i in range(count):
            q = []
            for h in hs:
                hh = max(h, .872)
                flare = .055 * ease(.93 - h, 0, .16)
                p = H.around(AX, np.array([hh]), np.array([a[i]]), off + .002 * (i % 2))[0]
                q.append(V3(p[0], h, p[2]) + V3(np.sin(a[i]), 0, np.cos(a[i])) * flare)
            q = np.array(q)
            n = geom.normalize(V3(np.sin(a[i]), .15, np.cos(a[i])))
            s = geom.normalize(np.cross(UP, n))
            wd = w * np.interp(np.linspace(0, 1, 26), [0, .9, 1], [.88, 1, .55])
            L = q[:, None] + s[None, None] * (np.linspace(-.5, .5, 5)[None, :] * wd[:, None])[..., None]
            out.append(band(L, np.broadcast_to(n, L.shape), .0034, name="strip%d" % r, keep=3 if r == 0 else 4, **(k if r else dk)))
            out.append(studs(q[[17, 22]] + n * .0036, np.stack([n, n]), .0050, .0032, 12, "dome", name="rivet", keep=2, **m))
    left = lames(3, k, .0042, .0050, .0095, trim=dk, step=.0062, keel=.0010, guard=.004)
    A1, A2 = JJ["left_elbow"], JJ["left_hand"]
    left += piece(limb("arm", A1, A2, .20, .86, lambda t, a: .0062 + .0035 * (1 - t) ** 4, 24, 336, UP, 60, 36), .0036, .0044, "bracer", mid=(A1 + A2) / 2, trim=dk, **k)
    for t in (.30, .53, .76):
        a = np.linspace(0, 2 * np.pi, 61)[:-1]
        q = np.stack([wrap(solid("arm"), A1, A2, t + (v - .5) * .062, a, .0105, UP) for v in np.linspace(0, 1, 5)], 1)
        n = geom.normalize(q - (A1 + (A2 - A1) * t))
        left.append(band(q, n, .0030, True, name="strap", **dk))
        left += buckle(q[8, 2] + n[8, 2] * .0042, frame(n[8, 2], q[10, 2] - q[6, 2]), .022, .025, .0030, shape=3, **m)
    out += left + [mirror(p) for p in left]

    def paint(cv):
        lt = cv.at("breast", "back", "yoke", "lame", "bracer", "strip", "rib", "belt", "strap")
        v, a = cv.col(1), cv.col(0)
        for q, w in (("breast", .39), ("back", .39), ("yoke", .15), ("bracer", .17), ("lame", .045)):
            cv.stitch(np.minimum(v, 1 - v) * w - .0085, cv.at(q), "#b79a6b", .0044, .0018, .0011, .0006)
        cv.worn(lt, .20, 16)
        cv.crease(lt * .5, cv.P[..., 0] + cv.P[..., 2], cv.P[..., 1], .0006, 55, 7, .14)
        s = np.abs(cv.noise(70, 3, 12, cv.P * [1, .25, 1]))
        cv.shade(1 + .22 * lt * np.exp(-(s / .02) ** 2))  # scuffs
        old_metal(cv, cv.at("rivet", "buckle"), .4, 3)

    return out, paint


thing("armor_leather", "Leather armour", tags="ranger thief fantasy medieval warrior adventurer", opt=BIG, **(AR | {"plates": False, "thickness": .003}))(leather)


# ---------------------------------------------------------------- mail

def mail():
    """The cut of the T-shirt, made longer and heavier: a real garment has no trouble at the armpits."""
    from outfit_model import Part
    from hm.outfit import library

    it = library.item("tshirt")
    V, F, uvF = it.V.astype(float), it.F, it.uvF
    uv = it.uv.astype(float) * it.metres
    for _ in range(8):  # iron out the small folds of thin cloth
        V = _iron(V, F)
    N = geom.vertex_normals(V, F)
    V = V + N * .0045
    top, low = 1.03, V[:, 1].min()
    s = np.clip((top - V[:, 1]) / (top - low), 0, 1)
    more = (top - .700) / (top - low) - 1
    down = (top - low) * more * s ** 1.6  # the lower part grows down to the middle of the thigh
    a = np.arctan2(V[:, 0], V[:, 2] - .01)
    wide = 1 + .13 * s ** 1.2
    fold = .011 * s ** 1.6 * np.cos(9 * a + .8 * np.sin(2 * a))
    r = np.hypot(V[:, 0], V[:, 2] - .01) * wide + fold
    k = (s > 0)
    V[k] = np.stack([np.sin(a) * r, V[:, 1] - down, .01 + np.cos(a) * r], 1)[k]
    at = np.zeros(len(uv), int)
    at[uvF] = F
    uv[:, 1] -= down[at]  # up in the pattern is up on the body
    ring = dict(fabric="chainmail", color="#8d9095", area=1)
    shirt = Part("shirt", np.c_[V, s, a], F, uv, uvF, **ring)
    out = [shirt]
    e = np.asarray(geom.boundary_edges(F))[:, :2]
    nxt = dict(e.tolist())
    N = geom.vertex_normals(V, F)
    while nxt:
        i = next(iter(nxt))
        loop = [i]
        while loop[-1] in nxt:
            j = nxt.pop(loop[-1])
            if j == i:
                break
            loop.append(j)
        if len(loop) > 20:
            c = evenly(np.concatenate([V[loop], V[loop[:1]]]), 150, True)
            out.append(tube(c, oval(.0042, .0042, 9), geom.normalize(c - c.mean(0)), closed=True, name="roll", **TRIM))

    def paint(cv):
        cv.shade(1 + .16 * cv.noise(12, 4, 3) * cv.mask)
        cv.H += .0010 * cv.noise(26, 3, 5) * cv.mask

    return out, paint


def _iron(V, F):
    import scipy.sparse as sp

    E = np.concatenate([F[:, [0, 1]], F[:, [1, 2]], F[:, [2, 3]], F[:, [3, 0]]])
    E = E[E[:, 0] != E[:, 1]]
    A = sp.coo_matrix((np.ones(2 * len(E)), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(len(V),) * 2).tocsr()
    A.data[:] = 1
    b = np.zeros(len(V), bool)
    b[np.asarray(geom.boundary_edges(F))[:, :2].astype(int)] = True
    Q = A @ V / np.maximum(np.asarray(A.sum(1)), 1)
    return np.where(b[:, None], V, V + .5 * (Q - V))


def _male():
    from hm.outfit import library

    return library.bodies()["male"]


thing("armor_mail", "Mail shirt", tags="knight medieval fantasy viking warrior", ref="male", opt=dict(lod={2: 20000, 3: 5000, 4: 1500}, texel=.0005, body=_male()), **(AR | {"plates": False, "thickness": .003}))(mail)


# ---------------------------------------------------------------- modern

def carrier_vest(color="#4a4c3a", label=""):
    k = dict(fabric="cordura", color=color, area=1)
    w = dict(fabric="webbing", color=color, area=1)
    pl = dict(fabric="plastic", color="#17181a", area=2)
    out = []
    tp = lambda a: np.interp(np.degrees(np.abs((a + np.pi) % (2 * np.pi) - np.pi)), [0, 28, 44, 60, 72], [1.372, 1.384, 1.380, 1.300, 1.262])
    off = lambda a, y: .017 + .006 * np.clip(np.cos(a * 1.2), 0, 1)
    F = trunk(-68, 68, 1.040, tp, off, 72, 44)
    B = trunk(114, 246, 1.030, lambda a: np.interp(np.degrees(np.abs(np.abs((a + np.pi) % (2 * np.pi) - np.pi) - np.pi)), [0, 30, 46, 58, 70], [1.392, 1.392, 1.388, 1.310, 1.262]), lambda a, y: .016, 70, 44)
    for net, nm in ((F, "front"), (B, "rear")):
        out += piece(net, .0120, .0060, nm, mid=(0, 1.2, 0), trim=w, **k)
    # rows of webbing
    for net, rows in ((F, np.linspace(1.066, 1.295, 7)), (B, np.linspace(1.066, 1.325, 8))):
        s = net[12:-12]
        for y in rows:
            Q = []
            for h in (y - .0115, y - .004, y + .004, y + .0115):
                j = np.array([np.interp(h, c[:, 1], np.arange(len(c))) for c in s[..., :3]])
                i0 = np.floor(j).astype(int).clip(0, net.shape[1] - 2)
                fr = (j - i0)[:, None]
                r = np.arange(len(s))
                Q.append(s[r, i0, :3] * (1 - fr) + s[r, i0 + 1, :3] * fr)
            Q = np.stack(Q, 1)
            n = geom.normalize((Q - V3(0, 0, AX[1])) * [1, 0, 1])
            out.append(band(Q, n, .0024, name="molle", keep=3, **w))
    st, N = ribbon(solid("torso"), [(.088, 1.352, .100), (.094, 1.404, .052), (.094, 1.430, -.010), (.088, 1.404, -.070), (.080, 1.355, -.098)], .056, .0125, 46, 7)
    pad = [band(st, N, .0085, name="pad", soft=.5, **k), box(.044, .040, .0100, .005, 32, 4, 0, name="lock", **pl).moved(frame(N[9, 3], st[12, 3] - st[6, 3]), st[9, 3] + N[9, 3] * .0110)]
    out += pad + [mirror(q) for q in pad]
    for y0, y1 in ((1.052, 1.118),):  # side band
        for a0, a1 in ((58, 122), (238, 302)):
            out += piece(trunk(a0, a1, y0, y1, .0135, 30, 8), .0065, 0, "side", mid=(0, 1.1, 0), **k)
    T = []
    for x in (-.074, 0, .074):
        q = solid("torso").hit(V3(0, 1.108, 0) + LEFT * x, FRONT, .3, .034)
        z = geom.normalize(V3(x * 3.2, 0, 1))
        T += [r.moved(frame(z, np.cross(UP, z)), q + z * .0160) for r in pouch(.066, .118, .034, .42, color=color)]
    q = solid("torso").hit(V3(-.082, 1.262, 0), FRONT, .3, .030)
    z = geom.normalize(V3(-.25, .1, 1))
    M = frame(z, np.cross(UP, z))
    T += [r.moved(M, q + z * .0140) for r in pouch(.088, .080, .024, .45, color=color)]
    q = solid("torso").hit(V3(.090, 1.262, 0), FRONT, .3, .030)
    z = geom.normalize(V3(.28, .1, 1))
    M = frame(z, np.cross(UP, z))
    T += [box(.052, .100, .030, .006, 40, 5, 0, name="radio", **pl).moved(M, q + z * .0180 + UP * .004), tube(np.stack([q + z * .018 + M[:, 0] * .016 + UP * h for h in (.05, .11, .19)]), oval(.0085, .0085, 12), z, scale=np.array([1, .9, .6]), name="antenna", fabric="rubber", color="#111214", area=2)]
    out += T
    # name strip and patch field
    P = trunk(-19, 19, 1.312, 1.342, lambda a, y: off(a, y) + .0016, 30, 6)
    out += piece(P, .0016, 0, "tag", mid=(0, 1.2, 0), fabric="fleece" if False else "canvas", color="#23241e" if not label else "#101113", area=3)

    def paint(cv):
        m = cv.at("front", "rear")
        v = cv.col(1)
        cv.stitch(np.minimum(v, 1 - v) * .33 - .0080, m, "#2c2e24", .0036, .0014, .0009, .0005)
        t = cv.at("molle")
        al, ac = cv.X[..., -3], cv.X[..., -2]
        cv.groove(((al / .038 + .5) % 1 - .5) * .038, t, .0016, .0016, .30)
        cv.stitch(np.abs(ac) - .0092, t, "#2c2e24", .0030, .0014, .0007, .0004)
        cv.worn(cv.mask, .10, 20)
        if label:
            u = cv.col(0) * .165
            y = (cv.col(1) - .5) * .030
            q = stamp(u, y, words(label, 80, 8), .078) * cv.at("tag")
            cv.C += (np.array([.92, .92, .90]) - cv.C) * q[..., None]
        cv.H += .0006 * cv.noise(40, 3, 5) * cv.at("front", "rear", "pad", "side")

    return out, paint


thing("armor_vest", "Plate carrier vest", tags="soldier military tactical post-apocalyptic", opt=BIG, **(AR | {"thickness": .004}))(carrier_vest)
thing("armor_vest_black", "Black tactical vest", tags="police guard swat security", args=dict(color="#1d1f23", label="SECURITY"), opt=BIG, **(AR | {"thickness": .004}))(carrier_vest)
