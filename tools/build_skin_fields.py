"""Build data/skin/fields.npz: where everything is on the face and body, for painting skin and makeup.

Runs once. All fields live on the shared mesh (head at subdivision level 2, body at level 1), so they fit every character:
  eye coordinates   angle around the eye opening, distance from the lash line (+ outward on the skin, - toward the eyeball)
  lip coordinates   position along the lips, distance from the lip border (+ inside)
  region weights    forehead, nose tip, under-eye, ear, palm ...
  flow              direction in which fine lines run (relaxed skin tension lines)
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
import numpy as np  # noqa: E402
import scipy.sparse as sp  # noqa: E402
from scipy.interpolate import CubicSpline  # noqa: E402
from scipy.spatial import cKDTree  # noqa: E402

from hm import geom, model  # noqa: E402

b = model.base()
MM = 1000.0


def level_vertices(level):
    S = b.level(level)["S"]
    return (S @ b.V.astype(np.float64)) if S is not None else b.V.astype(np.float64)


def ring_curve(P, f, F, centre, axis, limit, n=360, outside=None):
    """Curve where f crosses `limit`, ordered by angle around `axis` through `centre`; the crossing closest to the axis
    (or closest to but outside the ring `outside`) when there are several."""
    x = np.cross([0, 1, 0], axis)
    x /= np.linalg.norm(x)
    y = np.cross(axis, x)
    E = geom.unique_edges(F)
    E = E[0] if isinstance(E, tuple) else E
    a, c = f[E[:, 0]] - limit, f[E[:, 1]] - limit
    k = (a * c) < 0
    E, a, c = E[k], a[k], c[k]
    t = (a / (a - c))[:, None]
    Q = P[E[:, 0]] * (1 - t) + P[E[:, 1]] * t
    q = Q - centre
    ang = np.arctan2(q @ y, q @ x)
    rad = np.hypot(q @ x, q @ y)
    out = []
    grid = np.linspace(-np.pi, np.pi, n, endpoint=False)
    if outside is not None:
        o = outside - centre
        ro = np.hypot(o @ x, o @ y)
        k = rad > np.interp(ang, np.r_[grid, np.pi], np.r_[ro, ro[0]]) + .0002
        Q, ang, rad = Q[k], ang[k], rad[k]
    for g in grid:
        d = np.abs((ang - g + np.pi) % (2 * np.pi) - np.pi)
        near = np.nonzero(d < .06)[0]
        if len(near) == 0:
            near = np.argsort(d)[:3]
        r0 = rad[near].min()
        near = near[rad[near] < r0 + .0012]
        w = np.exp(-(d[near] / .03) ** 2) + 1e-9
        out.append((Q[near] * w[:, None]).sum(0) / w.sum())
    C = np.array(out)
    # a crossing that jumped to the next fold is replaced from its neighbours
    q = C - centre
    r = np.hypot(q @ x, q @ y)
    med = np.median(np.stack([np.roll(r, i) for i in range(-5, 6)]), 0)
    bad = np.abs(r - med) > .0009
    bad = bad | np.roll(bad, 1) | np.roll(bad, -1)
    if bad.any():
        g3 = np.r_[grid[~bad] - 2 * np.pi, grid[~bad], grid[~bad] + 2 * np.pi]
        for i in range(3):
            C[bad, i] = np.interp(grid[bad], g3, np.tile(C[~bad, i], 3))
    for _ in range(3):  # light smoothing along the ring
        C = .25 * np.roll(C, 1, 0) + .5 * C + .25 * np.roll(C, -1, 0)
    return grid, C, x, y


def polyline_distance(P, C, closed=True):
    """Distance to a curve and the (fractional) index of the closest point."""
    A = C
    B = np.roll(C, -1, 0) if closed else C[1:]
    A = A if closed else C[:-1]
    t = cKDTree(np.concatenate([A * (1 - s) + B * s for s in (0, .25, .5, .75)]))
    _, j = t.query(P, k=6)
    j = j % len(A)
    best, pos = np.full(len(P), np.inf), np.zeros(len(P))
    for k in range(j.shape[1]):
        a, c = A[j[:, k]], B[j[:, k]]
        u = np.clip(np.einsum("ij,ij->i", P - a, c - a) / np.maximum(np.einsum("ij,ij->i", c - a, c - a), 1e-18), 0, 1)
        d = np.linalg.norm(P - (a + u[:, None] * (c - a)), axis=1)
        m = d < best
        best[m], pos[m] = d[m], (j[:, k] + u)[m]
    return best, pos


# lash line of the left eye at its corners, from the inner corner over the upper lid and back along the lower lid
INNER_UP = [20610, 20605, 20603, 20601, 19941, 19940, 20622]
OUTER = [24348, 24369, 24370, 19924, 19923, 24614, 19929]
INNER_LOW = [24352, 24327, 24326, 24339, 24338, 20612]


def eye_fields(P, N, F, used):
    """Left eye. Returns angle (radians, 0 = outer corner side of +x, pi/2 = up), s (mm) and curves."""
    c0, r0 = model.fit_sphere(b.V[b.group("left_eye") & b.group("scleras")])
    c0 = np.asarray(c0, float)
    axis = np.array([0, 0, 1.0])
    rho = geom.normalize(P - c0)
    f = np.einsum("ij,ij->i", N, rho)
    d = np.linalg.norm(P - c0, axis=1)
    side = np.clip((-(P - c0)[:, 0] - .008) / .004, 0, 1)  # the inner corner stands off from the eyeball
    near = used & (d < r0 + .0060 + .0065 * side) & (d > r0 - .0002) & ((P - c0)[:, 2] > 0)
    sel = near[F].all(1)
    _, back, x, y = ring_curve(P, f, F[sel], c0, axis, -.45)
    _, front, _, _ = ring_curve(P, f, F[sel], c0, axis, .60, outside=back)
    # the corners are sharp: there the lash line is pinned to these vertices of the mesh
    V0 = b.V.astype(float)
    fr = front - c0
    fx, fy = fr @ x, fr @ y
    mid = (fx > -.0085) & (fx < .0085)
    up, lo = np.nonzero(mid & (fy > 0))[0], np.nonzero(mid & (fy < 0))[0]
    up, lo = up[np.argsort(fx[up])], lo[np.argsort(-fx[lo])]
    path = np.concatenate([V0[INNER_UP], front[up[::4]], V0[OUTER], front[lo[::4]], V0[INNER_LOW]])
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[path, path[:1]], axis=0), axis=1))]
    t = np.linspace(0, L[-1], 361)[:-1]
    front = np.stack([np.interp(t, L, np.r_[path[:, i], path[:1, i]]) for i in range(3)], 1)
    for _ in range(5):
        front = .25 * np.roll(front, 1, 0) + .5 * front + .25 * np.roll(front, -1, 0)
    dist, pos = polyline_distance(P, front)
    # inside = between the front edge and the eyeball side: closer to the rear edge than the skin outside is
    q = P - c0
    ang = np.arctan2(q @ y, q @ x)
    rad = np.hypot(q @ x, q @ y)
    fr = front - c0
    af, rf = np.arctan2(fr @ y, fr @ x), np.hypot(fr @ x, fr @ y)
    o = np.argsort(af)
    rfi = np.interp(ang, np.r_[af[o] - 2 * np.pi, af[o], af[o] + 2 * np.pi], np.tile(rf[o], 3))
    inside = (rad < rfi) | (d < r0 + .0012) & (rad < rfi + .012) | (f < .1) & (rad < rfi + .004)
    s = np.where(inside & (q[:, 2] > -.005) | (d < r0), -dist, dist) * MM
    return dict(angle=ang, s=s, front=front, back=back, centre=c0, radius=r0, pos=pos)


def lip_border():
    """Closed curve of base vertices around the lips, and the set of base faces inside it (lips and everything behind them)."""
    lips = b.group("upper_lip") | b.group("lower_lip")
    f0 = b.F[b.faces_of("head", "mouth")]
    ids = b.faces_of("head", "mouth")
    inl = lips[f0].all(1)
    E = np.concatenate([f0[:, [i, (i + 1) % 4]] for i in range(4)])
    fid = np.tile(np.arange(len(f0)), 4)
    key = np.sort(E, 1)
    o = np.lexsort((key[:, 1], key[:, 0]))
    key, fid = key[o], fid[o]
    same = np.all(key[1:] == key[:-1], 1)
    e, fa, fb = key[:-1][same], fid[:-1][same], fid[1:][same]
    V = b.V.astype(float)
    N0 = geom.vertex_normals(V, b.F)
    mouth = b.landmarks(V)[48:60].mean(0)
    edge = (inl[fa] != inl[fb]) & (V[e].mean(1)[:, 2] > mouth[2] - .02) & (N0[e].mean(1)[:, 2] > -.2)
    nb = {}
    for a, c in e[edge]:
        nb.setdefault(int(a), []).append(int(c))
        nb.setdefault(int(c), []).append(int(a))
    start = min(nb, key=lambda k: V[k, 0])
    path, prev, cur = [start], None, start
    while True:
        nx = [n for n in nb[cur] if n != prev and n not in path]
        if not nx:
            break
        prev, cur = cur, nx[0]
        path.append(cur)
    # flood from the lips without crossing the border
    A = sp.csr_matrix((np.ones((~edge).sum() * 2), (np.r_[fa[~edge], fb[~edge]], np.r_[fb[~edge], fa[~edge]])), shape=(len(f0),) * 2)
    comp = sp.csgraph.connected_components(A, directed=False)[1]
    ins = np.isin(comp, np.unique(comp[inl]))
    return np.array(path), ids[ins]


def lip_fields(P, faces, parent):
    path, inside_faces = lip_border()
    C = b.V[path].astype(float)
    print("lip border:", len(path), "vertices, faces inside:", len(inside_faces))
    # a smooth closed curve through the vertices
    L = np.r_[0, np.cumsum(np.linalg.norm(np.diff(np.r_[C, C[:1]], axis=0), axis=1))]
    cs = CubicSpline(L, np.r_[C, C[:1]], bc_type="periodic")
    dist, _ = polyline_distance(P, cs(np.linspace(0, L[-1], 401)[:-1]))
    inn = np.isin(parent, inside_faces)
    a, c = np.zeros(len(P), bool), np.zeros(len(P), bool)
    a[faces[inn]] = True
    c[faces[~inn]] = True
    s = np.where(a & ~c, dist, np.where(c & ~a, -dist, 0)) * MM
    half = .5 * (C[:, 0].max() - C[:, 0].min())
    y = C[[np.argmin(C[:, 0]), np.argmax(C[:, 0])], 1].mean()
    return s, P[:, 0] / half, (P[:, 1] - y) * MM


def smooth_on(faces, n, X, steps):
    E = geom.unique_edges(faces)
    E = E[0] if isinstance(E, tuple) else E
    A = sp.csr_matrix((np.ones(len(E) * 2, np.float32), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(n, n))
    d = np.maximum(np.asarray(A.sum(1)).ravel(), 1)
    A = sp.diags(1 / d) @ A
    X = np.asarray(X, np.float32)
    for _ in range(steps):
        X = .5 * X + .5 * (A @ X)
    return X


def bump(P, c, r, scale=(1, 1, 1)):
    d = (P - c) / np.asarray(scale)
    return np.exp(-.5 * (d ** 2).sum(1) / r ** 2)


def both(P, c, r, scale=(1, 1, 1)):
    c = np.asarray(c, float)
    return np.maximum(bump(P, c, r, scale), bump(P, c * [-1, 1, 1], r, scale))


def step(a, c, x):
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * (3 - 2 * t)


def regions(P, N, faces, S):
    """Soft weights 0..1. Names are used by hm/skin."""
    L = b.landmarks(b.V).astype(float)
    J = b.joints.astype(float)
    j = lambda n: J[b.joint_names.index(n)]
    up = lambda x: x if S is None else S @ x.astype(np.float32)
    g = lambda n: up(b.group_weight(n))
    surf = geom.Surface(b.V, b.F[b.faces_of("head", "body", "mouth")])
    ao = surf.ambient_occlusion(P.astype(np.float32), N.astype(np.float32), rays=64, max_dist=.12, bias=.0004)
    eye_y, nose, sub = L[36:48, 1].mean(), L[30], L[33]
    R = {}
    R["cavity"] = np.clip(1 - ao, 0, 1)
    R["ear"] = smooth_on(faces, len(P), g("ears"), 6)
    R["nose_tip"] = bump(P, nose + [0, .001, -.004], .0085)
    R["nose_side"] = both(P, L[35] + [.002, .005, .002], .0065)
    R["nose_ridge"] = np.maximum.reduce([bump(P, L[27] * (1 - t) + L[30] * t - [0, 0, .002], .0055) for t in (.15, .4, .65)])
    R["nostril"] = both(P, .5 * (L[32] + L[33]) + [.0055, .002, -.006], .0055) * step(.35, .75, R["cavity"])
    R["alar_crease"] = both(P, L[35] + [.0045, .004, -.004], .0045, (1, 1.8, 1))
    ck = np.array([.036, eye_y - .034, L[41, 2] - .004])
    R["cheek"] = both(P, ck, .0145, (1.15, 1, 1.4))
    R["cheekbone"] = both(P, [.052, eye_y - .023, L[41, 2] - .017], .0135, (1.3, .8, 1.5))
    R["temple"] = both(P, [.066, eye_y + .022, L[41, 2] - .035], .016)
    R["forehead"] = step(eye_y + .024, eye_y + .040, P[:, 1]) * step(-.005, .035, P[:, 2] - L[27, 2] + .075) * (1 - step(eye_y + .085, eye_y + .115, P[:, 1]))
    R["glabella"] = bump(P, L[27] + [0, .012, .001], .009)
    R["undereye"] = both(P, [.0315, eye_y - .0135, L[41, 2] - .001], .0075, (1.7, .75, 1.6))
    R["upperlid"] = both(P, [.0335, eye_y + .0085, L[43, 2] - .001], .0065, (1.9, .8, 1.6))
    R["upperlip"] = np.maximum(bump(P, sub + [0, -.008, 0], .0085, (1.3, .9, 1.4)), both(P, [.016, sub[1] - .009, sub[2] - .006], .0085))
    R["chin"] = bump(P, .5 * (L[8] + L[57]) + [0, -.002, 0], .0135, (1.25, 1, 1.3))
    R["mouthcorner"] = both(P, L[54] + [.004, -.001, -.001], .0065)
    R["jaw"] = np.maximum.reduce([both(P, L[k], .016) for k in (10, 11, 12, 13)])
    R["beard"] = step(.12, .5, np.maximum.reduce([R["jaw"], bump(P, L[8] + [0, .004, 0], .020), R["upperlip"], both(P, [.045, sub[1] - .022, L[12, 2] + .035], .019), both(P, [.058, sub[1] - .004, L[13, 2] + .022], .013),
                                              bump(P, L[8] + [0, -.022, -.030], .024, (1.7, 1, 1))])) * step(-.02, .02, P[:, 2] - L[14, 2] + .012)
    R["neck"] = step(1.36, 1.41, P[:, 1]) * (1 - step(L[8, 1] - .010, L[8, 1] + .012, P[:, 1] + .35 * np.maximum(-(P[:, 2] - .0), 0)))
    R["scalp"] = step(eye_y + .060, eye_y + .085, P[:, 1] + .75 * np.maximum(-(P[:, 2] - .045), 0)) * (1 - R["ear"])
    # body
    hand = np.maximum(g("left_hand"), g("right_hand"))
    R["hand"] = smooth_on(faces, len(P), hand, 8)
    ps = np.zeros(len(P))
    kn = np.zeros(len(P))
    for sd, sg in (("left", 1), ("right", -1)):
        mid, idx, pin, wr = j(f"{sd}_hand_middle_1"), j(f"{sd}_hand_index_1"), j(f"{sd}_hand_pinky_1"), j(f"{sd}_hand")
        pn = geom.normalize(np.cross(idx - pin, mid - wr))
        on = np.linalg.norm(P - mid, axis=1) < .14
        # the palm side is where the thumb bends to
        th = j(f"{sd}_hand_thumb_3") - .5 * (idx + wr)
        pn = pn * np.sign(pn @ th)
        ps = np.where(on, np.maximum(ps, step(-.15, .45, N @ pn)), ps)
        for f in ("thumb", "index", "middle", "ring", "pinky"):
            for k in (1, 2, 3):
                kn = np.maximum(kn, bump(P, j(f"{sd}_hand_{f}_{k}") - pn * .008, .0075 if k > 1 else .010))
    R["palm"] = ps * R["hand"]
    R["knuckle"] = kn * (1 - R["palm"])
    ft = np.maximum(bump(P, j("left_foot") + [0, -.02, .05], .09), bump(P, j("right_foot") + [0, -.02, .05], .09))
    R["foot"] = step(.25, .6, ft) * (1 - step(.06, .11, P[:, 1]))
    R["sole"] = R["foot"] * step(.35, .8, -N[:, 1])
    R["elbow"] = np.maximum(bump(P, j("left_elbow") + [0, 0, -.035], .030), bump(P, j("right_elbow") + [0, 0, -.035], .030))
    R["knee"] = np.maximum(bump(P, j("left_knee") + [0, .005, .050], .040), bump(P, j("right_knee") + [0, .005, .050], .040))
    R["armpit"] = np.maximum(bump(P, j("left_arm") + [-.005, -.075, 0], .035), bump(P, j("right_arm") + [.005, -.075, 0], .035))
    R["chest"] = step(1.12, 1.22, P[:, 1]) * (1 - step(1.36, 1.41, P[:, 1])) * step(-.1, .5, N[:, 2]) * (np.abs(P[:, 0]) < .19)
    R["back"] = step(.95, 1.05, P[:, 1]) * (1 - step(1.40, 1.45, P[:, 1])) * step(-.1, .5, -N[:, 2]) * (np.abs(P[:, 0]) < .20)
    R["belly"] = step(.92, 1.00, P[:, 1]) * (1 - step(1.12, 1.20, P[:, 1])) * step(-.1, .5, N[:, 2]) * (np.abs(P[:, 0]) < .19)
    return {k: np.clip(v, 0, 1).astype(np.float32) for k, v in R.items()}


def flow(P, N, S, eye):
    """Unit vector along the fine lines of the skin."""
    L = b.landmarks(b.V).astype(float)
    c = eye["centre"]
    ey, mo = c[1], L[48:60].mean(0)
    A = []  # position, direction, radius (left side, mirrored below)
    add = lambda p, d, r=.012: A.append((np.array(p, float), geom.normalize(np.array(d, float)), r))
    for x in (0, .02, .04, .06):
        for y in (.035, .055, .075):
            add([x, ey + y, L[27, 2] - .3 * x], [1, -.25 * x / .06, -.3 * x / .06], .014)
    add(L[27] + [0, .012, 0], [0, 1, 0], .006)
    add(L[27], [1, 0, 0], .005)
    add(L[29], [0, 1, .4], .008)
    add(L[30], [1, 0, 0], .007)
    add(L[35], [.2, 1, 0], .007)
    out = c + [.014, 0, 0]
    for a in (-55, -30, -10, 10, 30, 55):
        t = np.radians(a)
        for r in (.012, .022):
            add(out + r * np.array([np.cos(t), np.sin(t), -.35]), [np.cos(t), np.sin(t), -.45], .007)
    for x in (-.012, 0, .012):
        add([c[0] + x, ey - .012 - .1 * abs(x), c[2] + .012], [1, .35 * x / .012, -.3 * x / .012], .007)
        add([c[0] + x, ey + .010, c[2] + .012], [1, -.35 * x / .012, -.3 * x / .012], .006)
    add([.030, mo[1] + .028, mo[2] - .008], [.55, -.84, -.1], .009)
    add([.040, mo[1] + .010, mo[2] - .015], [.45, -.88, -.15], .011)
    add([.052, mo[1] + .030, mo[2] - .025], [.45, -.8, -.4], .014)
    add([.066, mo[1] + .010, mo[2] - .055], [.25, -.9, -.35], .016)
    add([0, mo[1] + .012, mo[2] + .002], [0, 1, 0], .006)
    add([.014, mo[1] + .012, mo[2] - .002], [.25, 1, 0], .007)
    add([0, mo[1] - .016, mo[2] - .004], [1, 0, 0], .008)
    add([.024, mo[1] - .014, mo[2] - .008], [.5, -.86, 0], .008)
    add(L[8] + [0, .006, .002], [1, 0, 0], .010)
    add(L[11], geom.normalize(L[12] - L[10]), .016)
    for x in (0, .035, .055):
        for y in (-.045, -.075, -.105):
            add([x, L[8, 1] + y, L[8, 2] - .045 - x * .8], [1, .15 * x / .05, -1.2 * x / .05], .022)
    q = np.array([a[0] for a in A])
    d = np.array([a[1] for a in A])
    r = np.array([a[2] for a in A])
    m = np.array([-1, 1, 1])
    q, d, r = np.concatenate([q, q * m]), np.concatenate([d, d * m]), np.concatenate([r, r])
    # average as line directions: sum of outer products, take the main axis
    face = P[:, 1] > 1.36
    M = np.zeros((len(P), 3, 3), np.float32)
    D = np.einsum("ni,nj->nij", d, d)
    for i in range(0, len(P), 20000):
        X = P[i:i + 20000]
        w = np.exp(-.5 * ((X[:, None] - q[None]) ** 2).sum(2) / r[None] ** 2) + 1e-7 / (1e-4 + ((X[:, None] - q[None]) ** 2).sum(2))
        M[i:i + 20000] = np.einsum("pn,nij->pij", w, D) / w.sum(1)[:, None, None]
    # body: lines run around the limbs and across the trunk
    J = b.joints.astype(np.float64)
    ctl = b.deform_control
    W = b.weights if S is None else (S @ b.weights).tocsr()
    axis = np.array([model.bone_axis(b, J, int(k)) for k in ctl])
    BM = np.asarray(W @ np.einsum("ni,nj->nij", axis, axis).reshape(len(axis), 9)).reshape(-1, 3, 3)
    ev, vec = np.linalg.eigh(BM)
    ax = vec[:, :, 2]
    body = geom.normalize(np.cross(N, ax))
    ev, vec = np.linalg.eigh(M)
    f = vec[:, :, 2]
    f = f - N * np.einsum("ij,ij->i", f, N)[:, None]
    f = geom.normalize(f)
    k = step(1.36, 1.42, P[:, 1])[:, None]
    s = np.sign(np.einsum("ij,ij->i", f, body))[:, None]
    s[s == 0] = 1
    out = geom.normalize(f * k + body * s * (1 - k))
    return out.astype(np.float32)


def part_fields(part, level):
    L = b.level(level)
    S = L["S"]
    P = level_vertices(level)
    allF = np.isin(L["part"], [b.part_names.index(p) for p in ("head", "body", "mouth")])
    N = geom.vertex_normals(P, L["faces"][allF]).astype(np.float64)
    sel = L["part"] == b.part_names.index(part)
    parent = np.repeat(np.arange(len(b.F)), 4 ** level)[sel]
    F, UF = L["faces"][sel], L["uv_faces"][sel]
    ids, f = np.unique(F, return_inverse=True)
    uid, uf = np.unique(UF, return_inverse=True)
    f, uf = f.reshape(F.shape).astype(np.int32), uf.reshape(UF.shape).astype(np.int32)
    p, n = P[ids], N[ids]
    Ss = None if S is None else S.tocsr()[ids]
    used = np.ones(len(p), bool)
    e = eye_fields(p, n, f, used) if part == "head" else dict(centre=np.array([.0315, b.landmarks(b.V)[36:48, 1].mean(), 0]))
    out = {"P": p, "N": n, "flow": flow(p, n, Ss, e), "F": f, "uv": L["uv"][uid], "uvF": uf}
    for k, v in regions(p, n, f, Ss).items():
        out["r_" + k] = v
    if part == "head":
        r = eye_fields(p * [-1, 1, 1], n * [-1, 1, 1], f[:, ::-1], used)
        left = p[:, 0] >= 0
        out["eye_s"] = np.where(left, e["s"], r["s"])
        a = np.where(left, e["angle"], r["angle"])  # 0 = outer corner, pi/2 = up, pi = inner corner, on both sides
        out["eye_c"], out["eye_n"] = np.cos(a), np.sin(a)
        out["lid_front"], out["lid_back"] = e["front"], e["back"]
        out["lip_s"], out["lip_u"], out["lip_y"] = lip_fields(p, f, parent)
        # lines on the lips run up and down and fan out toward the corners
        d = np.stack([.45 * out["lip_u"], np.ones(len(p)), np.zeros(len(p))], 1)
        d = geom.normalize(d - n * np.einsum("ij,ij->i", d, n)[:, None])
        k = step(-1.2, .3, out["lip_s"])[:, None]
        fl = out["flow"].astype(np.float64)
        fl = fl * np.where(np.einsum("ij,ij->i", fl, d) < 0, -1, 1)[:, None]
        out["flow"] = geom.normalize(fl * (1 - k) + d * k)
    return out


if __name__ == "__main__":
    import time

    t = time.time()
    data = {}
    for part, level in (("head", 2), ("body", 1)):
        for k, v in part_fields(part, level).items():
            v = np.asarray(v)
            if k in ("F", "uvF"):
                v = v.astype(np.int32)
            elif k in ("P", "uv", "lid_front", "lid_back"):
                v = v.astype(np.float32)
            else:
                v = v.astype(np.float16)
            data[f"{part}_{k}"] = v
        print(part, "done", round(time.time() - t, 1), "s")
    o = b.dir.parent / "skin" / "fields.npz"
    np.savez_compressed(o, **data)
    print(o, round(o.stat().st_size / 1e6, 1), "MB", len(data), "fields")
