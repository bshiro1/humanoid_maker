"""Plain objects for poses that need one (a pose says needs="cup"): phone, cup, book, box, tools and arms. Only for pictures, never exported.

Everything is built from three shapes (extrude, lathe, tube) in metres and hung on the hand that holds it. A held item from the wardrobe replaces them."""
import math

import numpy as np

n_ = lambda v: np.asarray(v, float) / max(np.linalg.norm(v), 1e-9)
STEEL, DARK, WOOD, LEATHER = ("metal", (.52, .53, .55), .28, 1.0), ("metal", (.045, .047, .052), .42, .7), ("plain", (.16, .085, .042), .55, 0.0), ("plain", (.055, .032, .02), .6, 0.0)
BRASS, PAPER, CARD, CLAY, GLASS = ("metal", (.55, .38, .14), .3, 1.0), ("plain", (.78, .75, .68), .8, 0.0), ("plain", (.36, .23, .125), .85, 0.0), ("plain", (.055, .09, .12), .22, 0.0), ("plain", (.008, .009, .011), .08, 0.0)


def _rings(R, closed=(True, True)):
    """Rings of points (m, n, 3) -> quads, with fans over the ends"""
    m, n = R.shape[:2]
    V, F = [R.reshape(-1, 3)], []
    i, j = np.arange(n), (np.arange(n) + 1) % n
    for k in range(m - 1):
        F.append(np.stack([k * n + i, k * n + j, (k + 1) * n + j, (k + 1) * n + i], 1))
    at = m * n
    for end, k in ((0, 0), (1, m - 1)):
        if closed[end]:
            V.append(R[k].mean(0)[None])
            a, b = (j, i) if end == 0 else (i, j)
            F.append(np.stack([k * n + a, k * n + b, np.full(n, at), np.full(n, at)], 1))
            at += 1
    return np.concatenate(V), np.concatenate(F)


def extrude(outline, depth, bevel=.002):
    """A flat shape in x, y made `depth` thick along z, with rounded edges"""
    P = np.asarray(outline, float)
    d = np.roll(P, -1, 0) - np.roll(P, 1, 0)
    N = np.stack([d[:, 1], -d[:, 0]], 1) / np.maximum(np.linalg.norm(d, axis=1), 1e-9)[:, None]
    R = []
    for z, e in ((-depth / 2, bevel), (-depth / 2 + bevel * .3, bevel * .3), (-depth / 2 + bevel, 0), (depth / 2 - bevel, 0), (depth / 2 - bevel * .3, bevel * .3), (depth / 2, bevel)):
        R.append(np.column_stack([P - N * e, np.full(len(P), z)]))
    return _rings(np.array(R))


def slab(w, h, depth, corner=.004, bevel=.002, at=(0, 0, 0)):
    c, P = min(corner, w / 2.01, h / 2.01), []
    for k, (x, y) in enumerate(((w / 2 - c, -h / 2 + c), (w / 2 - c, h / 2 - c), (-w / 2 + c, h / 2 - c), (-w / 2 + c, -h / 2 + c))):
        for t in np.linspace(-90, 0, 6) + 90 * k:
            P.append((x + c * math.cos(math.radians(t)), y + c * math.sin(math.radians(t))))
    V, F = extrude(P, depth, bevel)
    return V + np.asarray(at, float), F


def lathe(profile, n=32, at=(0, 0, 0)):
    """(radius, height) from bottom to top, turned around y"""
    t = np.linspace(0, 2 * math.pi, n, endpoint=False)
    R = np.array([np.column_stack([max(r, 1e-4) * np.sin(t), np.full(n, y), max(r, 1e-4) * np.cos(t)]) for r, y in profile])
    V, F = _rings(R)
    return V + np.asarray(at, float), F


def tube(path, radius, n=10, loop=False):
    P = np.asarray(path, float)
    r = np.broadcast_to(np.asarray(radius, float), (len(P),))
    T = np.roll(P, -1, 0) - np.roll(P, 1, 0) if loop else np.gradient(P, axis=0)
    ref = n_(np.cross(T[0], [.3, .2, .9])) if abs(n_(T[0]) @ n_([.3, .2, .9])) < .95 else n_(np.cross(T[0], [1, 0, 0]))
    t, R = np.linspace(0, 2 * math.pi, n, endpoint=False), []
    for p, d, q in zip(P, T, r):
        d = n_(d)
        ref = n_(ref - d * (ref @ d))
        s = np.cross(d, ref)
        R.append(p + q * (np.cos(t)[:, None] * ref + np.sin(t)[:, None] * s))
    if loop:
        R.append(R[0])
    return _rings(np.array(R), (not loop, not loop))


def _turned(part, M, at=(0, 0, 0)):
    """`M`: the new x, y, z axes as rows"""
    V, F = part
    return V @ np.asarray(M, float) + np.asarray(at, float), F


# every object: frame of the fist (x to the knuckles, y to the thumb, z out of the palm) -> [(mesh, material)]
def _cup():
    return [(lathe([(.001, -.052), (.029, -.052), (.0305, -.050), (.0325, .0), (.0345, .056), (.0338, .058), (.0325, .056), (.031, .02), (.030, .012), (.001, .012)]), CLAY)]


def _hammer():
    head = slab(.118, .030, .030, .006, .003, (.0, .225, 0))
    return [(lathe([(.001, -.105), (.0135, -.104), (.015, -.09), (.0125, 0), (.0115, .12), (.0105, .238), (.001, .239)], 18), WOOD), (head, STEEL)]


def _sword(two=False):
    lo = -.215 if two else -.085
    blade, y0, y1 = [], .062, .93 if two else .80
    for y, w in ((y0, .023), (y0 + (y1 - y0) * .6, .020), (y1 - .06, .016), (y1 - .02, .009), (y1, .0008)):
        blade.append([(w, y, 0), (0, y, .0028 if w > .001 else .0002), (-w, y, 0), (0, y, -.0028 if w > .001 else -.0002)])
    V, F = _rings(np.array(blade)[:, ::-1])
    return [((V, F), STEEL), (lathe([(.001, lo), (.0135, lo + .002), (.015, lo + .02), (.0145, -.0), (.013, .048), (.001, .049)], 16), LEATHER), (slab(.20, .014, .018, .006, .003, (0, .055, 0)), BRASS), (lathe([(.001, lo - .036), (.012, lo - .033), (.019, lo - .018), (.012, lo - .003), (.001, lo)], 18), BRASS)]


def _microphone():
    return [(lathe([(.001, -.105), (.011, -.104), (.012, -.09), (.0165, .045), (.018, .056), (.001, .057)], 20), DARK), (lathe([(.001, .054), (.019, .056), (.026, .072), (.0265, .084), (.022, .1), (.012, .11), (.001, .112)], 24), STEEL)]


def _pistol():
    grip = extrude([(.016, -.074), (.021, .030), (-.024, .030), (-.012, .008), (-.030, -.074)], .028, .004)
    guard = tube([(.020, .026, 0), (.024, .002, 0), (.040, -.003, 0), (.056, .004, 0), (.060, .028, 0)], .0028, 8)
    return [(grip, DARK), (slab(.176, .032, .026, .004, .003, (.055, .046, 0)), DARK), (guard, DARK), (lathe([(.001, 0), (.0065, 0), (.0065, .006), (.001, .0061)], 14), DARK) if False else (slab(.010, .006, .003, .001, .0005, (.135, .064, 0)), DARK)]


def _shield():
    disc = lathe([(.001, -.012), (.30, -.004), (.335, .006), (.342, .011), (.335, .016), (.30, .010), (.09, .021), (.001, .022)], 48)
    boss, rim = lathe([(.095, .014), (.088, .030), (.055, .055), (.001, .066)], 32), tube([(.338 * math.sin(t), .011, .338 * math.cos(t)) for t in np.linspace(0, 2 * math.pi, 48, endpoint=False)], .008, 8, True)
    M = ((1, 0, 0), (0, 0, -1), (0, 1, 0))  # the disc looks away from the palm
    return [(_turned(disc, M, (0, 0, -.045)), WOOD), (_turned(boss, M, (0, 0, -.045)), STEEL), (_turned(rim, M, (0, 0, -.045)), STEEL)]


def _phone():
    return [(slab(.146, .071, .0085, .011, .002, (.030, 0, -.004)), GLASS)]


FIST = {"cup": _cup, "hammer": _hammer, "microphone": _microphone, "pistol": _pistol, "phone": _phone}


def _hands(ch, sc):
    """{side: (bone, posed -> 4x4 matrix, centre of the fist, axes as rows)} in the posed scene"""
    from .poses import Rig

    r = Rig(ch.shape.J, ch.shape.V)
    out = {}
    for s in ("left", "right"):
        K, N, _ = r.hand_axes(s)
        k, n = n_(K), n_(N)
        n = n_(n - k * (n @ k))
        a = np.cross(n, k) * r.k(s)
        i = ch.skeleton().names.index(s + "_hand")
        D = np.asarray(sc.pose[i], float)
        J = r.j(s + "_hand") + (k * .078 + n * .030) * r.ua + [0, sc.meta.get("lift", 0), 0]  # shoes lift the person and the bones with it
        A = np.array([k, a, n]) @ D[:3, :3].T
        out[s] = (i, D, D[:3, :3] @ J + D[:3, 3], np.array([n_(x) for x in A]))
    return out


def build(kind, hands, main="right", two=False):
    """[(side, points in the posed scene, faces, material)]"""
    other = "left" if main == "right" else "right"
    (_, _, c, A), (_, _, c2, A2) = hands[main], hands[other]
    put = lambda parts, M, at, s=main: [(s, V @ M + at, F, m) for (V, F), m in parts]
    up = np.array([0, 1.0, 0])
    if kind in FIST:
        return put(FIST[kind](), A, c)
    if kind == "sword":
        return put(_sword(two), A, c) + ([] if two else [(other, V @ A2 + c2, F, m) for (V, F), m in _shield()])
    mid, across = (c + c2) / 2, n_(c2 - c)
    if kind == "box":
        fw = n_(np.cross(across, up))
        fw = fw if fw @ (A[0] + A2[0]) > 0 else -fw
        w = np.linalg.norm(c2 - c) - .036
        M = np.array([across, n_(np.cross(fw, across)), fw])
        M[1] = M[1] if M[1][1] > 0 else -M[1]
        M[2] = np.cross(M[0], M[1])
        return put([(slab(w, .25, .30, .004, .003), CARD), (slab(w + .001, .001, .05, .0005, .0003, (0, .1255, 0)), PAPER)], M, mid + M[1] * .055)
    if kind == "book":
        n = n_(A[2] + A2[2])
        n = n_(n - across * (n @ across))
        y = np.cross(n, across)
        o, w = [], np.linalg.norm(c2 - c) / 2 + .045
        for k in (-1, 1):
            x = n_(across * k + n * .22)
            z = n_(n - x * (n @ x))
            M = np.array([x, np.cross(z, x), z])
            o += [(slab(w, .225, .004, .003, .0012, (w / 2, 0, .0)), LEATHER), (slab(w - .008, .213, .014, .002, .001, (w / 2 - .002, 0, .009)), PAPER)]
            o[-2:] = [((V @ M, F), m) for (V, F), m in o[-2:]]
        return put(o, np.eye(3), mid + n * -.006 + y * 0)
    if kind == "wheel":
        z = n_(np.cross(across, up))
        z = n_(z * (1 if z @ (A[0] + A2[0]) < 0 else -1) + up * .35)
        y = n_(np.cross(z, across))
        r = np.linalg.norm(c2 - c) / 2 + .004
        ring = [(r * math.cos(t), r * math.sin(t), 0) for t in np.linspace(0, 2 * math.pi, 56, endpoint=False)]
        spokes = [(slab(r * .9, .034, .014, .006, .003, (k * r * .5, 0, -.02)), DARK) for k in (-1, 1)] + [(slab(.034, r * .9, .014, .006, .003, (0, -r * .5, -.02)), DARK), (_turned(lathe([(.001, 0), (.06, 0), (.066, .012), (.05, .024), (.001, .026)]), ((1, 0, 0), (0, 0, 1), (0, -1, 0)), (0, 0, -.03)), DARK)]
        return put([(tube(ring, .0145, 12, True), LEATHER)] + spokes, np.array([across, y, z]), mid)
    if kind == "bow":  # the other hand holds the bow, the main hand the string
        x, y = A2[0], A2[1]
        t = np.linspace(-1, 1, 41)
        P = c2 + np.outer(.62 * np.sin(t * 1.35) / math.sin(1.35), y) - np.outer(.30 * t ** 2 - .03 * np.exp(-(t / .12) ** 2) * 0, x)
        pull = c + A[0] * .035
        return [(other, *tube(P, .0125 - .0065 * np.abs(t), 12), WOOD), (other, *tube(c2 + np.outer(np.linspace(-.045, .045, 7), y), .0165, 14), LEATHER), (other, *tube(np.array([P[0], pull, P[-1]]), .0014, 6), PAPER), (other, *tube(np.linspace(pull, c2 + n_(c2 - pull) * .11 + y * .03, 5), .0036, 8), WOOD)]
    if kind == "rifle":
        q = c2 + A2[2] * -.0 + up * .012
        d = n_(q - (c + up * .052))
        u = n_(up - d * (up @ d))
        s = np.cross(d, u)
        M = np.array([d, u, s])
        far = float((q - c) @ d)
        o = [(extrude([(.018, -.080), (.024, .030), (-.026, .030), (-.014, .006), (-.036, -.080)], .032, .005), DARK), (slab(.25, .062, .040, .006, .004, (.035, .055, 0)), DARK), (extrude([(.115, .032), (.082, .032), (.100, -.105), (.136, -.098)], .026, .003), DARK),
             (slab(far - .16 + .12, .046, .044, .010, .006, (.16 + (far - .16 + .12) / 2, .062, 0)), DARK), (_turned(lathe([(.001, 0), (.0085, .001), (.0085, .30), (.0125, .301), (.0125, .345), (.001, .346)], 18), ((0, 1, 0), (1, 0, 0), (0, 0, -1)), (far + .06, .064, 0)), DARK),
             (extrude([(-.085, .076), (-.085, .036), (-.20, .020), (-.285, -.035), (-.300, -.035), (-.300, .076)], .034, .006), DARK), (slab(.075, .020, .022, .005, .003, (.03, .098, 0)), DARK)]
        return put(o, M, c)
    return []


def _held_bow(ch, sc):
    """(its mesh, the two ends of its string in the rest pose) when the person holds a bow of the wardrobe in the hand that needs it, or None"""
    from .outfit import hold

    side = "right" if ch.values.get("pose.mirror") else "left"
    for it in hold.held(ch) if hasattr(ch, "cached") else ():
        m = next((m for m in sc.meshes if m.meta.get("item") == it.id), None)
        r = [i for i, q in enumerate(it.regions) if q.get("name") == "string"]
        if it.info.get("as") == "bow" and r and m is not None and hold.side_of(it) == side:
            F, _, reg = it.lod(1)
            S = it.V[np.unique(F[np.isin(reg, r)])]
            a = S[np.linalg.norm(S - S.mean(0), axis=1).argmax()]
            return m, hold.put(it, ch.shape.V, np.array([a, S[np.linalg.norm(S - a, axis=1).argmax()]])) + [0, sc.meta.get("lift", 0), 0]
    return None


def _draw(sc, bow, hands, main, parts):
    """The straight string of the held bow goes; a new one runs from tip to tip through the fingers and the arrow of the pose lies on it."""
    import dataclasses

    m, ends = bow
    d = n_(ends[1] - ends[0])
    X = m.V - ends[0]
    gone = (np.linalg.norm(X - np.outer(X @ d, d), axis=1) < .005)[m.F].all(1)
    sc.meshes[next(i for i, q in enumerate(sc.meshes) if q is m)] = dataclasses.replace(m, F=m.F[~gone], uvF=m.uvF[~gone], fmat=None if m.fmat is None else m.fmat[~gone])
    other = "left" if main == "right" else "right"
    D = hands[other][1]
    Q = ends @ D[:3, :3].T + D[:3, 3]
    return [(other, *tube(np.array([Q[0], hands[main][2] + hands[main][3][0] * .035, Q[1]]), .0014, 6), PAPER), parts[-1]]


def add(ch, sc):
    """Puts what the pose needs into the hands of a posed scene"""
    from scipy import sparse as sp

    from . import poses
    from .scene import Material, Mesh

    v = ch.values
    p = poses.POSES.get(v.get("pose.name"), {})
    kind = p.get("needs")
    bow = _held_bow(ch, sc) if kind == "bow" else None
    if not kind or sc.pose is None or not v.get("pose.props", True) or bow is None and (v.get("held.item", "none") not in ("none", "auto", "shoulder_bag") or any(m.meta.get("slot") in ("held", "held_left") and m.meta.get("item") != "shoulder_bag" for m in sc.meshes)):
        return
    hands = _hands(ch, sc)
    main = "left" if v.get("pose.mirror") else "right"
    done = {}
    parts = build(kind, hands, main, two=v["pose.name"] in ("sword_guard", "sword_strike"))
    for side, P, F, (shader, color, rough, metal) in parts if bow is None else _draw(sc, bow, hands, main, parts):
        i, D, _, _ = hands[side]
        B = np.linalg.inv(D)
        P = np.asarray(P, float) @ B[:3, :3].T + B[:3, 3]
        m = f"prop_{sum(1 for _ in done)}" if (shader, color) not in done else done[shader, color]
        if (shader, color) not in done:
            done[shader, color] = m
            sc.add_material(Material(m, shader, color, rough, metal))
        F = np.asarray(F, np.int32)
        a, b, c = P[F[:, 0]], P[F[:, 1]], P[F[:, 2]]
        if np.einsum("ij,ij->i", np.cross(b - a, c - a), (a + b + c) / 3 - P.mean(0)).sum() < 0:
            F = F[:, ::-1].copy()
        W = sp.csr_matrix((np.ones(len(P)), (np.arange(len(P)), np.full(len(P), i))), shape=(len(P), len(sc.skeleton.names)))
        uv = (P[:, :2] - P[:, :2].min(0)).astype(np.float32)
        sc.add_mesh(Mesh(f"prop_{len(sc.meshes)}", "prop", P.astype(np.float32), F, uv, F.copy(), m, W, meta={"two_sided": True, "prop": True}))
