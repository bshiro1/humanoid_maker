"""Turns hm/shape_defs.py into vertex deltas: data/base/shapes.npz.

Each slider becomes one sparse column for +1 and, when the opposite direction is not simply the negative, a second
column for -1. Joint movements are stored next to them. Run with --sheet to also write contact sheets.
"""
import os
import pathlib
import sys
import time

import numpy as np
import scipy.sparse as sp

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import geom, model  # noqa: E402
from hm.shape_defs import SLIDERS, move  # noqa: E402

b = model.base()
V = b.V.astype(np.float64) * 100  # centimetres
N = geom.vertex_normals(b.V, b.F).astype(np.float64)
FLIP = np.array([-1.0, 1, 1])
JN = {n: i for i, n in enumerate(b.joint_names)}
J = b.joints.astype(np.float64) * 100
EYES = {s: b.group(n) for s, n in (("l", "left_eye"), ("r", "right_eye"))}
EYE_ALL = EYES["l"] | EYES["r"]
SOCK = b.group("eye_sockets")
UP_T, LO_T, TONGUE = b.group("upper_teeth_and_gums"), b.group("lower_teeth_and_gums"), b.group("tongue")
MOUTH_IN = b.group("mouth_sock")
SKIN = ~(EYE_ALL | UP_T | LO_T | TONGUE)
ADJ = geom.adjacency(b.nv, b.F)
DEG = np.maximum(np.asarray(ADJ.sum(1)).ravel(), 1)
AVG = sp.diags(1 / DEG) @ ADJ


def diffuse(w, it=4):
    w = np.asarray(w, dtype=np.float64)
    for _ in range(it):
        w = 0.5 * w + 0.5 * (AVG @ w)
    return w


def smoother(a, c, x):
    t = np.clip((x - a) / (c - a), 0, 1)
    return t * t * t * (t * (6 * t - 15) + 10)


def region(name):
    if name == "nose":
        w = np.maximum(b.group_weight("nose_region"), 0)
        return np.clip(diffuse(w, 14) * 1.7, 0, 1)
    if name == "ears":
        return np.clip(diffuse(b.group("ears"), 5) * 1.35, 0, 1)
    if name == "lips":
        return np.clip(diffuse(b.group("upper_lip") | b.group("lower_lip"), 5) * 1.5, 0, 1)
    raise KeyError(name)


REG = {n: region(n) for n in ("nose", "ears", "lips")}


def limb_weight(side, names):
    idx = [i for i, n in enumerate(b.deform_names) if any(n.startswith(f"{side}_{k}") for k in names)]
    return np.asarray(b.weights[:, idx].sum(1)).ravel()


ARM = {s: limb_weight(s, ("arm", "elbow", "hand")) for s in ("left", "right")}
LEG = {s: limb_weight(s, ("leg", "knee", "foot", "toe")) for s in ("left", "right")}
HAND = {s: limb_weight(s, ("hand",)) for s in ("left", "right")}


def tooth_components():
    f = b.F[b.part == b.part_names.index("teeth")]
    n, lab = geom.connected_components(b.nv, f)
    out = []
    for k in np.unique(lab[np.unique(f)]):
        v = np.nonzero(lab == k)[0]
        if len(v) > 12:
            out.append(v)
    return out


TEETH = tooth_components()


def mask(op, at, P=V):
    r = np.asarray(op["r"], dtype=float)
    q = (P - np.asarray(at, dtype=float)) / r
    if "under" in op:  # tighter curve below the centre than above it
        q[..., 1] = np.where(q[..., 1] < 0, q[..., 1] / op["under"], q[..., 1])
    d = np.sqrt((q ** 2).sum(-1))
    w = 1 - smoother(op.get("plateau", .52 if op.get("eye") else .30 if op.get("eyeball") else 0.0), 1.0, d)
    if op.get("dome"):  # rounded like a ball under the skin instead of a bell curve
        w = np.clip(1 - np.clip(d, 0, 1) ** 2, 0, 1) ** op["dome"]
    if "above" in op:
        w = w * smoother(op["above"] - 2, op["above"] + 3, P[..., 1])
    if "below" in op:
        w = w * (1 - smoother(op["below"] - 3, op["below"] + 1, P[..., 1]))
    if "front" in op:
        w = w * smoother(op["front"] - 2.5, op["front"] + 4, P[..., 2])
    if "behind" in op:
        w = w * (1 - smoother(op["behind"] - 6, op["behind"] + 5, P[..., 2]))
    return w


def field(op, side, P, NP=None):
    """Displacement (cm) of points P for one side (+1 left, -1 right)."""
    m = np.array([side, 1, 1.0])
    at = np.asarray(op["at"], dtype=float) * m
    w = mask(op, at, P)
    k = op["op"]
    if k == "move":
        return w[..., None] * np.asarray(op["d"], dtype=float) * m * 0.1
    if k == "scale":
        pv = np.asarray(op.get("pivot", op["at"]), dtype=float) * m
        return w[..., None] * (P - pv) * np.asarray(op["s"], dtype=float)
    if k == "rot":
        pv = np.asarray(op.get("pivot", op["at"]), dtype=float) * m
        ax = np.asarray(op["axis"], dtype=float) * (np.array([1, side, side]))
        a = np.radians(op["deg"]) * w
        R = model.axis_angle(ax[None] * a[..., None])
        return np.einsum("...ij,...j->...i", R, P - pv) - (P - pv)
    if k == "puff":
        return (w * op["mm"] * 0.1)[..., None] * NP
    raise KeyError(k)


SKIN_IDX = np.nonzero(SKIN & ~MOUTH_IN & ~SOCK)[0]


def snap(at, central):
    """Anchors are written by hand and rarely sit exactly on the skin; put them there so millimetres mean millimetres."""
    at = np.asarray(at, dtype=float)
    idx = SKIN_IDX[np.abs(V[SKIN_IDX, 0]) < 1.2] if central else SKIN_IDX
    p = V[idx[np.argmin(((V[idx] - at) ** 2).sum(1))]].copy()
    if central:
        p[0] = 0
    return p


def local_op(op):
    D = np.zeros_like(V)
    if op["op"] in ("move", "puff") and not op.get("eye") and not op.get("eyeball") and not op.get("only"):
        op = dict(op, at=snap(op["at"], not op.get("mirror", True)))
    sides = (1, -1) if op.get("mirror", True) else (1,)
    big = min(op["r"]) >= 7.5 and op.get("space") != "body"
    for s in sides:
        F_ = field(op, s, V, N)
        apply = SKIN.copy()
        if op.get("only"):
            F_ = F_ * REG[op["only"]][:, None]
        D[apply] += F_[apply]
        if op.get("whole_head"):
            D[~SKIN] += F_[~SKIN]
            continue
        for k, m in EYES.items():
            c = V[m].mean(0)
            if op.get("eyeball"):
                D[m] += F_[m]
            elif op.get("eye"):
                if op["op"] == "scale":
                    D[m] += F_[m]
                else:
                    D[m] += field(op, s, c[None], np.zeros((1, 3)))
            elif big and op["op"] != "puff":
                D[m] += field(op, s, c[None], np.zeros((1, 3)))
        if op["op"] != "puff" and (big or op.get("teeth") or op.get("jaw")):
            for m, p in ((UP_T, (0, 153.6, 13.0)), (LO_T | TONGUE, (0, 152.4, 13.0))):
                if op.get("jaw") and m is UP_T and not big:
                    continue
                D[m] += field(op, s, np.array([p]), np.zeros((1, 3)))
    if op.get("jaw") and not big:  # upper lip and everything above stays
        keep = smoother(152.6, 153.6, V[:, 1])[:, None]
        D = np.where(SKIN[:, None], D * (1 - keep * smoother(8, 12, V[:, 2])[:, None]), D)
    return D


SEAM = b.landmarks(b.V) * 100


def lip_seam(x):
    """Height of the line where the lips meet."""
    p = np.concatenate([SEAM[60:61], 0.5 * (SEAM[61:64] + SEAM[[67, 66, 65]]), SEAM[64:65]])
    o = np.argsort(p[:, 0])
    return np.interp(x, p[o, 0], p[o, 1])


UL, LL = b.group("upper_lip"), b.group("lower_lip")


def lips(upper, lower):
    D = np.zeros_like(V)
    x = V[:, 0]
    taper = np.cos(np.clip(np.abs(x) / 2.75, 0, 1) * np.pi / 2) ** 0.8
    near = (V[:, 2] > 11.5) & SKIN & ~MOUTH_IN
    h = V[:, 1] - lip_seam(x)
    for amt, sgn, grp, H in ((upper, 1, UL, .62), (lower, -1, LL, .72)):
        if not amt:
            continue
        s = h * sgn
        side_ = near & (s > -0.05)
        t = np.clip(s / H, 0, None)
        dy = np.where(t < 1, t, np.exp(-((t - 1) / 1.05) ** 2)) * 0.235
        bulge = np.clip(np.sin(np.clip(t / 1.45, 0, 1) * np.pi), 0, 1) * 0.17
        w = taper * side_
        D[:, 1] += amt * sgn * dy * w
        D[:, 2] += amt * bulge * w
    return D


def lip_edge(mm):
    border = np.zeros(b.nv, bool)
    e, _ = geom.unique_edges(b.F)
    g = UL | LL
    cross = g[e[:, 0]] != g[e[:, 1]]
    border[e[cross].ravel()] = True
    border &= ~MOUTH_IN & (V[:, 2] > 12.5)
    h = np.abs(V[:, 1] - lip_seam(V[:, 0]))
    border &= h > .25
    w = np.clip(diffuse(border, 1) * 1.6, 0, 1)
    return w[:, None] * N * mm * 0.1 * SKIN[:, None]


def band(t, t0, t1, soft):
    return smoother(t0 - soft, t0 + soft * .4, t) * (1 - smoother(t1 - soft * .4, t1 + soft, t))


def girth(op):
    D = np.zeros_like(V)
    p, q = op["bone"]
    names = {"arm": ("arm", "elbow", "hand"), "elbow": ("arm", "elbow", "hand"), "leg": ("leg", "knee", "foot"), "knee": ("leg", "knee", "foot", "toe")}[p]
    for s in ("left", "right"):
        a, c = J[JN[f"{s}_{p}"]], J[JN[f"{s}_{q}"]]
        ax = (c - a) / np.linalg.norm(c - a)
        t = ((V - a) @ ax) / np.linalg.norm(c - a)
        w = band(t, op["t0"], op["t1"], .22) * limb_weight(s, names) * SKIN
        # centre the scaling on the flesh, not on the bone
        cen = a + np.outer(t, c - a)
        core = (w > .3)
        ts = np.linspace(op["t0"] - .2, op["t1"] + .2, 16)
        off = np.zeros((16, 3))
        for i, tt in enumerate(ts):
            m = core & (np.abs(t - tt) < .06)
            off[i] = (V[m] - cen[m]).mean(0) if m.sum() > 6 else off[max(i - 1, 0)]
        O = np.stack([np.interp(t, ts, off[:, k]) for k in range(3)], 1)
        rad = V - cen - O
        rad -= np.outer(rad @ ax, ax)
        D += (w * op["amount"])[:, None] * rad
    return D


def ring(op):
    y1, y0 = op["y"]
    y = V[:, 1]
    w = band(y, y0, y1, op["soft"]) * SKIN
    arms = ARM["left"] + ARM["right"]
    if op.get("torso") or op.get("legs"):
        w = w * (1 - smoother(.15, .75, arms))
    if "maxx" in op:
        w = w * (1 - smoother(op["maxx"] * .8, op["maxx"] * 1.6, np.abs(V[:, 0])))
    ys = np.linspace(y0 - op["soft"], y1 + op["soft"], 20)
    zc = []
    for yy in ys:
        m = (np.abs(y - yy) < 1.2) & (arms < .3) & SKIN & (np.abs(V[:, 0]) < 16)
        zc.append(0.5 * (V[m, 2].max() + V[m, 2].min()) if m.any() else 0)
    z = np.interp(y, ys, zc)
    D = np.zeros_like(V)
    D[:, 0] = w * V[:, 0] * op["s"][0]
    D[:, 2] = w * (V[:, 2] - z) * op["s"][1]
    if op.get("torso"):  # arms ride along with a wider ribcage
        k = op["s"][0] * 14.5 * band(np.array([130.0]), y0, y1, op["soft"])[0]
        for s, g in (("left", 1), ("right", -1)):
            D[:, 0] += g * k * smoother(.15, .75, ARM[s])
    return D


def abs_op(mm):
    x, y = np.abs(V[:, 0]), V[:, 1]
    front = smoother(6, 9, V[:, 2]) * (1 - smoother(6.0, 9.5, x)) * band(y, 93, 119, 3) * SKIN
    rows = np.array([119.5, 113.2, 107.6, 102.2, 94.0])
    cell = np.zeros_like(y)
    for hi, lo in zip(rows[:-1], rows[1:]):
        t = np.clip((y - lo) / (hi - lo), 0, 1)
        cell = np.maximum(cell, np.sin(t * np.pi) ** .55)
    col = np.clip(np.sin(np.clip(x / 7.2, 0, 1) * np.pi), 0, 1) ** .6
    return (front * (cell * col - .45) * mm * 0.1)[:, None] * N


def bust(size):
    D = np.zeros_like(V)
    for s in (1, -1):
        c = np.array([8.4 * s, 121.6, 9.6])
        r = np.array([7.6, 8.4, 8.5])
        q = (V - c) / r
        d = np.sqrt((q ** 2).sum(1))
        w = (1 - smoother(0, 1, d)) * SKIN * smoother(2.5, 7, V[:, 2])
        low = 1 + 0.35 * np.clip(-q[:, 1], -1, 1)
        D += (w * low)[:, None] * (np.array([1.2 * s, -4.0, 23.0]) * .1)
        D += (w * 0.85)[:, None] * N
    return D * size


def hand(s_):
    D, dJ = np.zeros_like(V), np.zeros_like(J)
    for s in ("left", "right"):
        p = J[JN[f"{s}_hand"]]
        D += (HAND[s] * s_)[:, None] * (V - p)
        for n, i in JN.items():
            if n.startswith(f"{s}_hand_"):
                dJ[i] += (J[i] - p) * s_
    return D, dJ


def fingers(s_, taper=0):
    D = np.zeros_like(V)
    for n, i in JN.items():
        if "_hand_" not in n or n.endswith("_1"):
            continue
        kid = [k for k in range(len(J)) if b.joint_parents[k] == i]
        a = J[i]
        ax = (J[kid[0]] - a) if kid else (a - J[b.joint_parents[i]])
        ax = ax / np.linalg.norm(ax)
        w = np.asarray(b.weights[:, b.deform_names.index(n)].todense()).ravel()
        r = V - a
        r = r - np.outer(r @ ax, ax)
        D += (w * (s_ + taper * {"2": .12, "3": -.4, "4": -1.0}.get(n[-1], 0)))[:, None] * r
    return D


def foot(s_):
    D, dJ = np.zeros_like(V), np.zeros_like(J)
    for s in ("left", "right"):
        w = limb_weight(s, ("foot", "toe"))
        p = J[JN[f"{s}_foot"]] * np.array([1, 0, 1])
        t = J[JN[f"{s}_toe_base"]]
        ax = (t - p) * np.array([1, 0, 1])
        ax /= np.linalg.norm(ax)
        sd = np.array([ax[2], 0, -ax[0]])
        r = V - p
        D += w[:, None] * (np.outer(r @ sd, sd) * s_[0] + np.outer(r @ ax, ax) * s_[2] + r * np.array([0, s_[1], 0]))
        dJ[JN[f"{s}_toe_base"]] += (t - p) * np.array([1, 0, 1]) * s_[2]
    return D, dJ


def teeth(kind, a):
    D = np.zeros_like(V)
    info = [(t, V[t].mean(0), UP_T[t].mean() > .5) for t in TEETH]
    for t, c, up in info:
        if kind == "size":
            D[t] += (V[t] - c) * a
        elif kind == "forward" and up:
            D[t] += np.array([0, .12, 1]) * a * .1 * np.exp(-(c[0] / 1.6) ** 2)
        elif kind == "gap" and up:
            D[t, 0] += np.sign(c[0]) * a * .05 * np.exp(-((abs(c[0]) - .45) / 1.5) ** 2)
    if kind in ("fangs", "tusks"):
        want = kind == "fangs"
        for sgn in (1, -1):
            row = sorted([(abs(c[0]), k) for k, (t, c, up) in enumerate(info) if up == want and np.sign(c[0]) == sgn and c[2] > 9.0])
            t, c, up = info[row[2][1]]  # third from the middle: the canine
            y = V[t, 1]
            f = (y.max() - y) / np.ptp(y) if up else (y - y.min()) / np.ptp(y)
            f = f ** 1.4
            D[t, 1] += (-1 if up else 1) * a * .1 * f
            D[t, 0] += -(V[t, 0] - c[0]) * .75 * f ** 1.5 + (0 if up else sgn * .18) * f
            D[t, 2] += -(V[t, 2] - c[2]) * .75 * f ** 1.5 + (.10 if up else .75) * f
    if kind == "forward":
        g = UP_T & ~np.isin(np.arange(b.nv), np.concatenate(TEETH))
        D[g] += np.array([0, 0, 1]) * a * .06 * np.exp(-(V[g, 0:1] / 1.6) ** 2)
    return D


def ear_depth():
    """Vertices of the ears and how far each lies from the place where the ear grows out of the head (cm along the skin)."""
    from scipy.sparse.csgraph import dijkstra

    on = b.group("ears")
    e, _ = geom.unique_edges(b.F[b.faces_of("head", "body")])
    ln = np.linalg.norm(V[e[:, 0]] - V[e[:, 1]], axis=1)
    A = sp.coo_matrix((np.r_[ln, ln], (np.r_[e[:, 0], e[:, 1]], np.r_[e[:, 1], e[:, 0]])), shape=(b.nv, b.nv)).tocsr()
    rim = np.unique(e[on[e[:, 0]] != on[e[:, 1]]])
    d = dijkstra(A, indices=rim[on[rim]], min_only=True, limit=6.0)
    return on, np.where(on, np.where(np.isfinite(d), d, 6), 0)


def elf(mm):
    """The upper half of the ear drawn out to a point. Front and back of the ear move together, because the move depends only on the place in the plane of the ear."""
    on, far = ear_depth()
    D = np.zeros_like(V)
    long_ = mm > 40
    for s in (1, -1):
        i = np.nonzero(on & (V[:, 0] * s > 0))[0]
        P = V[i]
        back, up = np.array([.447 * s, 0, -.894]), np.array([0, 1.0, 0])
        n = np.cross(back, up) * s
        c = np.array([8.15 * s, 157.7, 3.1])
        t = .80 * up + .60 * back if long_ else .95 * up + .31 * back
        q = np.cross(n, t)
        q /= np.linalg.norm(q)
        u, v, w = (P - c) @ t, (P - c) @ q, (P - c) @ n
        top, low = np.sort(u)[-6:].mean(), -.6 if long_ else .2
        g = np.clip((u - low) / (top - low), 0, 1.04) ** (1.75 if long_ else 2.0)
        near = np.exp(-((u - top) / .35) ** 2)
        v0, w0 = np.average(v, weights=near), np.average(w, weights=near)
        taper = (.86 if long_ else .74) * np.clip(g, 0, 1) ** .9
        L = mm * .1
        m = g[:, None] * L * t + (g ** 2)[:, None] * L * (.10 if long_ else 0) * up - (taper * (v - v0))[:, None] * q - (.6 * taper * (w - w0))[:, None] * n
        D[i] = m * smoother(.0, 1.15, far[i])[:, None]
    for _ in range(3):
        D = np.where(on[:, None], .5 * D + .5 * (AVG @ D), D)
    return D


def frame_of_hand(s):
    """Wrist, and unit vectors along the hand, across it (little finger to index) and out of its back."""
    g = lambda n: J[JN[f"{s}_hand{n}"]]
    al = .5 * (g("_index_1") + g("_pinky_1")) - g("")
    al = al / np.linalg.norm(al)
    ac = g("_index_1") - g("_pinky_1")
    ac = ac - al * (ac @ al)
    ac /= np.linalg.norm(ac)
    n = np.cross(al, ac)
    n *= np.sign(n[0]) * (1 if s == "left" else -1)
    return g(""), al, ac, n


def line(op):
    """Ridge or groove along a line of points. Its ends fade out."""
    D = np.zeros(b.nv)
    P = np.array([snap(q, not op.get("mirror", True)) for q in op["pts"]])
    r = op["r"][0]
    seg = [P[0] + (P[1] - P[0]) * np.linspace(0, 1, 12)[:, None]] if len(P) == 2 else []
    if len(P) > 2:  # a smooth curve through the points
        from hm.skin.draw import smooth

        seg = [smooth(P, max(r * .25, .05))]
    C_ = np.concatenate(seg)
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(C_, axis=0), axis=1))]
    t = np.linspace(0, l[-1], int(np.clip(l[-1] / (.2 * r), 12, 400)))
    C_, l = np.stack([np.interp(t, l, C_[:, k]) for k in range(3)], 1), t
    fade = np.sin(np.minimum(1, np.minimum(l, l[-1] - l) / max(min(op.get("fade", r * 1.6), l[-1] * .49), 1e-6)) * np.pi / 2)
    from scipy.spatial import cKDTree

    tree = cKDTree(C_)
    for s in ((1, -1) if op.get("mirror", True) else (1,)):
        Q = V * np.array([s, 1, 1.0])
        near = np.nonzero(tree.query(Q, distance_upper_bound=2.2 * r)[0] < 2.2 * r)[0]
        w = np.zeros(b.nv)
        for part in np.array_split(near, len(near) // 4000 + 1):  # the strongest pull of the whole line: with the nearest point alone the groove breaks off where that point jumps
            w[part] = (np.exp(-((Q[part][:, None] - C_[None]) ** 2).sum(2) / (.62 * r) ** 2) * fade).max(1)
        w = w * SKIN * ~MOUTH_IN
        D = np.where(np.abs(w * op["mm"]) > np.abs(D), w * op["mm"], D)
    if op.get("only"):
        D = D * REG[op["only"]]
    return D[:, None] * N * 0.1


def handform(s_):
    D, dJ = np.zeros_like(V), np.zeros_like(J)
    for s in ("left", "right"):
        p, al, ac, n = frame_of_hand(s)
        w = HAND[s][:, None]
        D += w * (np.outer((V - p) @ ac, ac) * s_[0] + np.outer((V - p) @ n, n) * s_[1])
        for nm, i in JN.items():
            if nm.startswith(f"{s}_hand_"):
                dJ[i] += ac * ((J[i] - p) @ ac) * s_[0] + n * ((J[i] - p) @ n) * s_[1]
    return D, dJ


def on_hand(mm, tendons=False):
    D = np.zeros(b.nv)
    for s in ("left", "right"):
        p, al, ac, n = frame_of_hand(s)
        hs = np.nonzero((HAND[s] > .4) & (N @ n > .15))[0]
        for f in ("index", "middle", "ring", "pinky"):
            k1, k2, k3 = (J[JN[f"{s}_hand_{f}_{i}"]] for i in (1, 2, 3))
            if tendons:
                a, c = p + (k1 - p) * .22 + (k1 - p) @ ac * ac * -.35, k1
                t = np.clip((V[hs] - a) @ (c - a) / ((c - a) @ (c - a)), 0, 1)
                q = V[hs] - (a + t[:, None] * (c - a))
                q = q - np.outer(q @ n, n)
                w = np.exp(-(np.linalg.norm(q, axis=1) / .30) ** 2) * np.sin(np.clip(np.minimum(t, 1.02 - t) * 6, 0, 1) * np.pi / 2)
                D[hs] = np.maximum(D[hs], w * mm)
            else:
                for c, r, k in ((k1, .95, 1.0), (k2, .72, .75), (k3, .58, .4)):
                    q = V[hs] - c
                    q = q - np.outer(q @ n, n)
                    D[hs] = np.maximum(D[hs], np.exp(-(np.linalg.norm(q, axis=1) / r) ** 2) * mm * k)
    return diffuse(D, 1)[:, None] * N * 0.1


CUTS = [  # the edges of the big muscles: (points on the left side or the middle, half width in cm, depth in mm)
    ([(0, 133, 12.6), (0, 125, 15.4), (0, 118, 16.2)], 1.6, -3.5), ([(1.5, 117.2, 16.3), (5, 115.6, 15.6), (9.5, 116.2, 13.6), (13.2, 119.8, 9.5)], 1.8, -4.5), ([(8.2, 137.6, 6.8), (12.2, 134.2, 6.9), (15.2, 129.5, 6.0)], 1.5, -4.5),
    ([(22.4, 127.0, 3.4), (23.8, 126.0, -.6), (22.2, 126.6, -5.4)], 1.6, -4.0), ([(28.8, 131.8, -1.9), (32.4, 128.0, -2.2), (35.6, 124.2, -2.5)], 1.3, -3.2), ([(21.7, 126.7, -1.9), (26.2, 122.5, -2.2), (30.2, 118.8, -2.5)], 1.3, -3.2),
    ([(13.8, 76, 10.2), (14.9, 62, 8.6), (14.6, 53, 6.6)], 1.5, -3.6), ([(10.8, 60, 7.8), (10.2, 53, 6.2)], 1.3, -3.0), ([(12.8, 88, 10.8), (8.6, 73, 9.5), (7.6, 60, 5.2)], 1.6, -3.4), ([(18.6, 79, 0), (18.6, 68, -.6), (18.2, 56, -1.2)], 1.6, -4.0),
    ([(14.8, 38, -9.6), (15.4, 29, -9.2)], 1.2, -3.0), ([(12.2, 28.5, -6.5), (15.6, 26.2, -8.8), (18.6, 29, -5.8)], 1.4, -3.6), ([(16.5, 128, -3.5), (14.6, 114, -3.5), (9.5, 104, -6)], 1.9, -4.0),
    ([(9.4, 133, -10), (4.2, 121, -9.2), (0.8, 112, -6.2)], 1.7, -3.2), ([(0, 131, -8.7), (0, 118, -8), (0, 102, -7.4)], 1.5, -4.0), ([(15.5, 88, -5.5), (12.0, 94, -8.6)], 2.0, -3.6), ([(3.6, 77.6, -7.4), (8.4, 76.2, -10.2), (13.4, 77.4, -8.0)], 1.4, -4.0),
    ([(12.4, 70, -8), (12.8, 56, -6.8)], 1.3, -3.2), ([(14.6, 97.8, 7.6), (11.6, 92.5, 11.0), (7.2, 86.0, 12.4), (3.8, 81.8, 11.8)], 1.5, -4.0),
]


def lid_rows():
    """Vertex ids of the upper lid of the left eye, row by row from the inner edge outward, column by column from the nose to beyond the
    outer corner, and the place of each column along the lash line (0 inner corner, 1 outer corner). Used by hm/sculpt.py."""
    v = b.V.astype(float) * 1000
    E, _ = geom.unique_edges(b.F[b.faces_of("head")])
    A = sp.coo_matrix((np.ones(len(E) * 2), (np.r_[E[:, 0], E[:, 1]], np.r_[E[:, 1], E[:, 0]])), shape=(b.nv, b.nv)).tocsr()
    near = lambda i: A.indices[A.indptr[i]:A.indptr[i + 1]]
    sock = b.group("eye_sockets") & (v[:, 0] > 0)
    rim = {int(i) for i in np.nonzero(sock)[0] if not sock[near(i)].all()}
    loop = [min(rim, key=lambda i: v[i, 0])]
    loop.append(int(max((i for i in near(loop[0]) if int(i) in rim), key=lambda i: v[i, 1])))
    while len(loop) < len(rim):
        loop.append(next(int(i) for i in near(loop[-1]) if int(i) in rim and int(i) not in loop))
    G = [np.array(loop), np.array([next(int(q) for q in near(i) if int(q) not in rim and not sock[q]) for i in loop])]
    while len(G) < 17:
        seen, out = set(np.concatenate(G).tolist()), []
        for p, c in zip(G[-2], G[-1]):
            n = [int(q) for q in near(c) if int(q) not in seen]
            d = v[c] - v[p]
            out.append(int(c) if not n or c == p else max(n, key=lambda q: ((v[q] - v[c]) @ d) / (np.linalg.norm(v[q] - v[c]) * np.linalg.norm(d) + 1e-9)))
        G.append(np.array(out))
    G = np.array(G)
    outer = int(np.argmax(v[G[3], 0]))
    low = np.concatenate([G[:9, :1], G[:9, :outer - 1:-1]], 1)  # the lower lid, also from the nose outward
    G = G[:, :outer + 4]
    l = np.r_[0, np.cumsum(np.linalg.norm(np.diff(v[G[3]], axis=0), axis=1))]
    return G.astype(np.int32), (l / l[outer]).astype(np.float32), low.astype(np.int32)


def repair(male):
    """What the scans get wrong for everybody, against measured averages (NIOSH and ANSUR II head surveys, Farkas): the subjects wore caps
    and were heavier, so cheeks, jaw and skull come out 4 to 9 mm too wide, the skull too long and low, the eye slits too small."""
    x, y, z = V[:, 0], V[:, 1], V[:, 2]
    k = lambda f, m: f + (m - f) * male
    D = np.zeros_like(V)
    side = smoother(3.3, 7.0, np.abs(x)) * np.sign(x)
    ys = np.array([143.0, 146.5, 149.0, 151.5, 154.0, 157.0, 160.0, 163.0, 167.0, 171.0, 175.0])
    wide = np.array([0, k(-.6, -.5), k(-2.8, -3.6), k(-4.6, -6.0), k(-5.0, -6.6), k(-4.9, -6.3), k(-4.4, -5.8), k(-3.2, -4.9), k(-2.2, -4.0), k(-1.6, -3.0), k(-1.0, -2.0)])
    D[:, 0] += np.interp(y, ys, wide) * side
    chin = smoother(4.5, 9.5, z)  # the front of the lower jaw follows its sides
    D[:, 0] += np.interp(y, [146.5, 149, 151.5, 153.5], [0, -.10, -.045, 0]) * x * chin * 3
    up = smoother(150, 156, y)
    D[:, 2] += k(5.5, 8.5) * up * (1 - smoother(-9.5, 3.0, z))
    D[:, 1] += k(5.0, 4.0) * smoother(163.0, 174.0, y)
    D[:, 1] -= k(2.8, 3.2) * (1 - smoother(149.5, 156.5, y)) * smoother(141.0, 149.0, y) * smoother(2.0, 9.0, z)
    D *= (smoother(141.0, 149.0, y) * (np.abs(x) < 11))[:, None]
    D *= .1
    inside = ~SKIN
    D[inside] = 0
    lower = LO_T | TONGUE
    D[lower, 1] -= k(.8, .9) * .1
    for op in ([move((1.86, 160.0, 12.5), (.95, .8, 1.2), (-1.7, -.15, .1)), move((4.45, 160.1, 11.9), (1.0, .9, 1.4), (.7, .1, -.2)), move((3.2, 160.75, 12.8), (1.8, .95, 1.5), (0, k(1.95, 1.75), 0)), move((3.1, 159.8, 12.8), (1.6, .8, 1.3), (0, k(-.75, -.6), 0)),
               move((0, 153.3, 14.6), (4.2, 2.4, 4.0), (0, k(1.0, .6), 0), mirror=False)]):
        D += local_op(op)
    D += lips(.24, .20)
    return D / 100


def slim_nose():
    """One millimetre less nose on each side at the wings; how much a face needs depends on where its people come from (hm/traits.py)."""
    w = mask(dict(r=(3.6, 2.3, 4.2), plateau=.38), (0, 156.3, 14.2)) * SKIN
    D = np.zeros_like(V)
    D[:, 0] = -.1 * w * np.clip(V[:, 0] / 1.9, -1.15, 1.15)
    return D / 100


HB = b.id_head[:170].reshape(170, -1, 3).astype(np.float64) * 100
BB = np.concatenate([(b.skeletal_pca @ b.id_body[:61]), b.id_body[61:161]]).reshape(161, -1, 3).astype(np.float64)[61:] * 100
HB = 0.5 * (HB + HB[:, b.mirror] * FLIP)
BB = 0.5 * (BB + BB[:, b.mirror] * FLIP)


def naturalise(D, amount, space, symmetric):
    """Blend an idealised edit with its nearest neighbour in the space of scanned people."""
    mag = np.linalg.norm(D, axis=1)
    if amount <= 0 or mag.max() < 1e-6 or not symmetric:
        return D, 0.0
    sup = np.nonzero((mag > mag.max() * .01) & SKIN)[0]
    if len(sup) > 5000:
        sup = np.random.default_rng(0).choice(sup, 5000, replace=False)
    B = (HB if space == "head" else BB)[:, sup].reshape(len(HB if space == "head" else BB), -1)
    t = D[sup].ravel()
    s2 = (0.25 * np.sqrt((t ** 2).mean())) ** 2
    A = B @ B.T / (s2 * len(t)) + 0.02 * np.eye(len(B))
    c = np.linalg.solve(A, B @ t / (s2 * len(t)))
    n = np.tensordot(c, HB if space == "head" else BB, 1)
    soft = np.clip(diffuse(np.clip(mag / mag.max() * 4, 0, 1), 10), 0, 1)
    n = n * (soft * SKIN)[:, None]
    dot = (n * D).sum()
    if dot <= 0:
        return D, 0.0
    g = np.clip((D * D).sum() / dot, .5, 1.8)
    fit = dot / np.sqrt((n * n).sum() * (D * D).sum())
    a = amount * np.clip((fit - .35) / .4, 0, 1)
    out = (1 - a) * D + a * g * n
    out[~SKIN] = D[~SKIN]
    return out, fit


def one_sided(D):
    """Turns a symmetrical edit into a difference: half of it on the left, the opposite half on the right."""
    return D * (.5 * np.sin(np.clip(V[:, 0] / 1.1, -1, 1) * np.pi / 2))[:, None]


def build(ops, natural, space, uneven=False):
    D, dJ, direct = np.zeros_like(V), np.zeros_like(J), np.zeros_like(V)
    sym = True
    for op in ops:
        k = op["op"]
        if k in ("move", "scale", "rot", "puff"):
            if space == "body":
                op = dict(op, space="body")
            if not op.get("mirror", True) and abs(op.get("d", (0,))[0]) > 0:
                sym = False
            D += local_op(op)
        elif k == "expr":
            w = np.zeros(len(b.expr_names), np.float32)
            for n, v in op["w"].items():
                w[b.expr_names.index(n)] = v
            direct += (b.expr @ w).reshape(-1, 3) * 100
        elif k == "bones":
            for n, v in op["w"].items():
                for nn in ([n.format(s="left"), n.format(s="right")] if "{s}" in n else [n]):
                    i = b.body_mode_names.index(nn)
                    direct += b.id_body[i].reshape(-1, 3) * 100.0 * v
                    dJ += b.joint_identity[i] * 100.0 * v
        elif k == "joints":  # the bones follow (millimetres, left side)
            for n, v in op["w"].items():
                for nn, m in ((n.format(s="left"), 1), (n.format(s="right"), -1)):
                    dJ[JN[nn]] += np.array(v) * np.array([m, 1, 1]) * .1
        elif k == "girth":
            D += girth(op)
        elif k == "ring":
            D += ring(op)
            if op.get("torso"):
                kx = op["s"][0] * 14.5 * band(np.array([130.0]), op["y"][1], op["y"][0], op["soft"])[0]
                for s, g in (("left", 1), ("right", -1)):
                    for n, i in JN.items():
                        if n.startswith(s) and any(q in n for q in ("arm", "elbow", "hand")):
                            dJ[i, 0] += g * kx
        elif k == "lips":
            direct += lips(op["upper"], op["lower"])
        elif k == "lip_edge":
            direct += lip_edge(op["mm"])
        elif k == "bust":
            D += bust(op["size"])
        elif k == "abs":
            direct += abs_op(op["mm"])
        elif k == "hand":
            d, j = hand(op["s"])
            direct += d
            dJ += j
        elif k == "fingers":
            direct += fingers(op["s"], op.get("taper", 0))
        elif k == "foot":
            d, j = foot(op["s"])
            direct += d
            dJ += j
        elif k == "teeth":
            direct += teeth(op["kind"], op["amount"])
        elif k == "elf":
            direct += elf(op["length"])
        elif k == "line":
            direct += line(op)
        elif k == "handform":
            d, j = handform(op["s"])
            direct += d
            dJ += j
        elif k in ("knuckles", "tendons"):
            direct += on_hand(op["mm"], k == "tendons")
        elif k == "cuts":
            for q, r, mm in CUTS:
                direct += line(dict(pts=q, r=(r, r, r), mm=mm * op["mm"], mirror=abs(q[0][0]) > .5))
            direct += abs_op(3.0 * op["mm"])
        else:
            raise KeyError(k)
    if uneven:
        return one_sided(D + direct) / 100, dJ / 100, 0.0
    D, fit = naturalise(D, natural, space, sym)
    D = D + direct
    M = D[b.mirror] * np.array([-1, 1, 1.0])
    if sym and np.abs(D - M).max() < .9 * np.abs(D).max():  # narrow grooves meet the vertices of the two sides differently. Tilting the mouth is meant to be one-sided (2.0)
        D = .5 * (D + M)
    return D / 100, dJ / 100, fit


def main():
    t0 = time.time()
    cols, jd, plus, minus, fits = [], [], [], [], {}
    for s in SLIDERS:
        if not s["ops"]:  # sculpted at run time (hm/sculpt.py)
            plus.append(-1)
            minus.append(-1)
            continue
        d, j, fit = build(s["ops"], s["natural"], s["space"], s["uneven"])
        fits[s["id"]] = fit
        plus.append(len(cols))
        cols.append(d)
        jd.append(j)
        if s["neg"]:
            d, j, _ = build(s["neg"], s["natural"], s["space"], s["uneven"])
            minus.append(len(cols))
            cols.append(d)
            jd.append(j)
        else:
            minus.append(-1)
    A = np.stack(cols).reshape(len(cols), -1).T.astype(np.float32)
    A[np.abs(A) < 3e-6] = 0
    M = sp.csc_matrix(A)
    rows, along, low = lid_rows()
    np.savez_compressed(b.dir / "shapes_new.npz", ids=np.array([s["id"] for s in SLIDERS]), plus=np.array(plus), minus=np.array(minus), lid_rows=rows, lid_u=along, lid_low=low, repair=np.stack([repair(0), repair(1), slim_nose()]).astype(np.float32), data=M.data.astype(np.float32), indices=M.indices.astype(np.int32), indptr=M.indptr.astype(np.int64), joints=np.stack(jd).astype(np.float32))
    os.replace(b.dir / "shapes_new.npz", b.dir / "shapes.npz")  # others may be reading it
    peak = 1000 * np.linalg.norm(A.reshape(-1, 3, A.shape[1]), axis=1).max(0)
    print(f"{len(SLIDERS)} sliders, {len(cols)} columns, {M.nnz/1e6:.1f}M values, {time.time()-t0:.1f}s, teeth found: {len(TEETH)}")
    print("weak (<0.8 mm):", [(s["id"], round(float(peak[p]), 2)) for s, p in zip(SLIDERS, plus) if p >= 0 and peak[p] < .8])
    print("strong (>25 mm):", [(s["id"], round(float(peak[p]), 1)) for s, p in zip(SLIDERS, plus) if p >= 0 and peak[p] > 25])
    print("poor natural fit:", [(k, round(v, 2)) for k, v in fits.items() if 0 < v < .45])


if __name__ == "__main__":
    main()
