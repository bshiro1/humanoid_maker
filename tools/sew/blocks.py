"""Pattern blocks: trunk, sleeve and bands, drafted flat from tape measurements and set up around the body.

Table coordinates of the trunk: x = 0 at the middle, growing to the wearer's left; y = 0 at the point where shoulder seam and
neckline meet (HPS), negative downwards. All sizes are finished sizes in metres, circumferences are full circles."""
from __future__ import annotations

import numpy as np

from hm import geom

from . import body as body_
from .body import along, arc, ease_curve, girth_to, grow, hull, length, resample
from .garment import Garment, Seg

MIR = np.array([-1.0, 1, 1])


# ---------------------------------------------------------------- grids
def coons(B, T, L, R, k=1.0):
    """Grid between four border lines (bottom, top left to right; left, right bottom to top), any number of coordinates.
    k > 1 keeps the influence of the two side lines close to them."""
    n, m = len(B) - 1, len(L) - 1
    u, v = np.linspace(0, 1, n + 1)[None, :, None], np.linspace(0, 1, m + 1)[:, None, None]
    base = (1 - v) * B[None] + v * T[None]
    return base + (1 - u) ** k * (L[:, None] - ((1 - v) * B[0] + v * T[0])) + u ** k * (R[:, None] - ((1 - v) * B[-1] + v * T[-1]))


def relax_grid(A, rounds=30, lam=.5):
    """Even out the inside of a grid; the rim stays."""
    A = np.array(A, float)
    for _ in range(rounds):
        A[1:-1, 1:-1] += lam * (.25 * (A[:-2, 1:-1] + A[2:, 1:-1] + A[1:-1, :-2] + A[1:-1, 2:]) - A[1:-1, 1:-1])
    return A


def untangle(Q, least=.22, rounds=400):
    """Move the inside points of a table grid until no cell is folded over or squashed (least: share of the average cell area)."""
    Q = np.array(Q, float)
    a0 = None
    for _ in range(rounds):
        P = [Q[:-1, :-1], Q[:-1, 1:], Q[1:, 1:], Q[1:, :-1]]
        d1, d2 = P[2] - P[0], P[3] - P[1]
        area = .5 * (d1[..., 0] * d2[..., 1] - d1[..., 1] * d2[..., 0])
        a0 = a0 or least * np.median(area)
        need = np.maximum(a0 - area, 0)
        if need.max() < 1e-9:
            break
        g = np.zeros_like(Q)
        perp = lambda v: np.stack([v[..., 1], -v[..., 0]], -1) * .5
        k = (need / np.maximum((d1 ** 2).sum(-1) + (d2 ** 2).sum(-1), 1e-9))[..., None] * 1.2
        g[1:, 1:] += k * perp(d2)
        g[:-1, :-1] -= k * perp(d2)
        g[1:, :-1] -= k * perp(d1)
        g[:-1, 1:] += k * perp(d1)
        Q[1:-1, 1:-1] += g[1:-1, 1:-1]
    return Q


def superellipse(w, h, n, k=90):
    """Quarter curve from (w, 0) to (0, -h). n = 2 round, about 1.1 a V, 5 a square."""
    t = np.linspace(0, np.pi / 2, k)
    return np.stack([w * np.cos(t) ** (2 / n), -h * np.sin(t) ** (2 / n)], 1)


def bezier(a, b, c, d, k=80):
    t = np.linspace(0, 1, k)[:, None]
    return (1 - t) ** 3 * a + 3 * t * (1 - t) ** 2 * b + 3 * t * t * (1 - t) * c + t ** 3 * d


def cells(l, s, least=1, multiple=1):
    return max(least, int(round(l / s / multiple)) * multiple)


# ---------------------------------------------------------------- helpers on the body
def half_outline(who, y, circ, least):
    """Outline of the trunk at a height, grown to a circumference: left half from the front middle to the back middle, (x, z)."""
    y = float(y)
    H = who.torso(y) if y > who.hip_y else hull(np.vstack([who.torso(who.hip_y), who.torso(max(y, who.crotch + .01))]))
    P = girth_to(H, circ, least)
    c = .5 * (P[:, 1].max() + P[:, 1].min())
    a = np.arctan2(P[:, 0], P[:, 1] - c)  # 0 front, +pi/2 left side, pi back
    o = np.argsort(a)
    a, P = a[o], P[o]
    q = np.linspace(0, np.pi, 361)
    a3, P3 = np.r_[a - 2 * np.pi, a, a + 2 * np.pi], np.vstack([P, P, P])
    out = np.stack([np.interp(q, a3, P3[:, k]) for k in (0, 1)], 1)
    out[0, 0] = out[-1, 0] = 0
    return out


def split_at_side(half, z, share=None):
    """Front part (middle to side) and back part (middle to side) of a half outline."""
    j = int(np.argmin(np.abs(half[:, 1] - z) + 10 * (half[:, 0] < .5 * half[:, 0].max())))
    return half[:j + 1], half[j:][::-1]


def push_out(who, X, gap, rounds=2, shoes=False):
    """Move points out of the body."""
    D, o = who.field(shoes)
    X = np.array(X, float)
    P = X.reshape(-1, 3)
    d, g = np.empty(len(P)), np.empty((len(P), 3))
    for _ in range(rounds):
        body_.sample_all(D, o, body_.STEP, P, d, g)
        P += np.maximum(gap - d, 0)[:, None] * g
    return X


# ---------------------------------------------------------------- the trunk
def neck_curve(nw, drop, shape="crew"):
    n = {"crew": 2.0, "round": 2.0, "v": 1.12, "scoop": 2.5, "square": 7.0, "boat": 2.3, "sweetheart": 1.6}.get(shape, 2.0) if isinstance(shape, str) else float(shape)
    return superellipse(nw, drop, n)


def neck_length(nw, front, back, shape="crew", back_shape=2.6):
    """Whole neckline on the table."""
    return 2 * (length(neck_curve(nw, front, shape)) + length(neck_curve(nw, back, back_shape)))


def armhole_curve(U, S, scoop, lean=.0):
    """From the underarm point U up to the shoulder point S. scoop 0..1: how far it cuts into the chest."""
    dx, dy = U[0] - S[0], S[1] - U[1]
    b = np.array([U[0] - (.45 + .45 * scoop) * max(dx, .035) - .012 * scoop, U[1] + .012])
    c = np.array([S[0] - .010 - .022 * scoop - lean, S[1] - .60 * dy])
    return bezier(np.asarray(U, float), b, c, np.asarray(S, float))


def trunk(G: Garment, p, s):
    """Front and back from the shoulders to the hem. Panels: front (or front_l and front_r when it opens) and back.

    p: chest hem length armhole shoulder drop neck neck_front neck_back neck_shape, shape [(metres below HPS, circumference), ...],
    open (None or metres each front reaches past the middle), tail (shirt-tail depth), front_point ((metres from the edge, height): pointed hem of a waistcoat), forward (side seam towards the front),
    least (smallest distance to the skin when it is built), cloth, region, keep, scoop."""
    who, least = G.who, p.get("least", .006)
    nw, sw, L, ah, drop = p["neck"], p["shoulder"] / 2, p["length"], p["armhole"], p["drop"]
    ridge = who.ridge(np.linspace(nw, max(sw, nw + .02), 25))
    ridge[:, 1] += least
    H0 = ridge[0, 1]
    y_ua = -ah
    # circumference at every height
    pts = sorted([(-ah, p["chest"]), (-L, p["hem"])] + [(-d, c) for d, c in p.get("shape", [])])
    ys, cs = np.array([a for a, _ in pts]), np.array([b for _, b in pts])
    from scipy.interpolate import PchipInterpolator

    circ = PchipInterpolator(ys, cs) if len(ys) > 2 else lambda y: np.interp(y, ys, cs)
    fwd = p.get("forward", 0.0)
    C = cells(p["chest"] / 4, p.get("across", s), 8)
    deep = p["neck_front"] - p.get("open_rise", 0.0)
    dip = deep + (L - deep) * ah / L - ah if deep > ah - .06 else 0.0  # a neckline deeper than the armhole: the line between lower and upper part sinks in the middle
    R1 = cells(L - ah, s, 4)
    zz = np.linspace(H0 - L, H0 + y_ua, 12)
    side = np.array([.5 * np.ptp(who.torso(max(z, who.crotch + .01))[:, 1]) + who.torso(max(z, who.crotch + .01))[:, 1].min() for z in zz])
    side = np.polyfit(zz, side, 2)

    def rows(front, extend=0):
        """Lower part: table grid and place, rows hem -> underarm, columns middle -> side."""
        ne = cells(extend, s, 1) if extend else 0
        u = np.r_[-np.arange(ne, 0, -1) / max(ne, 1), np.linspace(0, 1, C + 1)]
        Q, X = np.zeros((R1 + 1, len(u), 2)), np.zeros((R1 + 1, len(u), 3))
        tail = p.get("tail", 0.0) * (1.0 if front else p.get("tail_back", 1.0))
        rise = tail * np.clip(u, 0, 1) ** 3  # the hem climbs towards the side seam
        if front and p.get("front_curve"):  # rounded lower corner of a jacket: height, width
            rise = rise + p["front_curve"][0] * np.clip(1 - np.where(u < 0, (u + 1) * extend, extend + u * p["hem"] / 4) / p["front_curve"][1], 0, 1) ** 2.2
        if front and p.get("front_point"):  # waistcoats: two points. metres from the front edge, metres the edge itself ends higher; from the points the hem climbs in a straight line to the side seam
            d = np.where(u < 0, (u + 1) * extend, extend + u * p["hem"] / 4)
            a, h = p["front_point"]
            x = (d - a) / (extend + p["hem"] / 4 - a)
            k = np.where(d < a, h * (a - d) / a, tail * np.clip(x, 0, 1) ** 1.12)
            rise = np.sqrt(k ** 2 + .006 ** 2) - .006  # the point itself is a little round
        low = -L - (0 if front else p.get("back_longer", 0.0)) + rise
        upto = y_ua - (dip if front else 0) * (1 - np.clip(u, 0, 1)) ** 1.6
        seen = {}
        for r in range(R1 + 1):
            t = r / R1
            y = low + (upto - low) * t
            yy = float(np.interp(.6, np.linspace(0, 1, 3), [y[ne], y[ne + C // 2], y[-1]]))
            w = float(circ(yy)) / 4 + (fwd if not front else -fwd)
            Q[r, :, 0] = np.where(u < 0, u * extend, u * w)
            Q[r, :, 1] = y
            if front and dip:  # every column at its own height
                q = np.zeros((len(u), 2))
                for j, v in enumerate(np.clip(u, 0, 1)):
                    k = round(float(y[j]), 3)
                    if k not in seen:
                        seen[k] = split_at_side(half_outline(who, H0 + k, float(circ(k)), least), np.polyval(side, H0 + k))[0]
                    q[j] = along(seen[k], np.array([v]))[0]
                    Q[r, j, 0] = u[j] * (extend if u[j] < 0 else float(circ(k)) / 4 - fwd)
            else:
                h = half_outline(who, H0 + yy, float(circ(yy)), least)
                f, b = split_at_side(h, np.polyval(side, H0 + yy))
                half = f if front else b
                q = along(half, np.clip(u, 0, 1) * (min(1.0, w / length(half)) if p.get("open_sides") else 1.0))
            X[r, :, 0], X[r, :, 2], X[r, :, 1] = q[:, 0] + np.minimum(u, 0) * extend, q[:, 1], H0 + y
        return Q, X, ne

    SP, NP = ridge[-1].copy(), ridge[0].copy()
    S2 = np.array([sw, -drop])
    # shoulder seam and armhole in space
    U3 = {}
    lowQ, lowX, nex = {}, {}, {}
    ext = p.get("open")
    if ext:  # the button strip is three layers thick
        kw_st = lambda Q: 1 + (p.get("placket_stiff", 5) - 1) * ease_curve((ext + .006 - np.abs(Q[..., 0])) / .008)
    else:
        kw_st = lambda Q: 1.0
    for f in (True, False):
        lowQ[f], lowX[f], nex[f] = rows(f, ext if (f and ext) else 0)
    m = .5 * (lowX[True][:, -1] + lowX[False][:, -1])
    if not p.get("open_sides"):  # a tabard: front and back only meet on the shoulders
        lowX[True][:, -1] = lowX[False][:, -1] = m
    U = m[-1]
    e2 = SP - U
    La = np.linalg.norm(e2)
    e2 = e2 / La
    e1 = np.array([0, 0, 1.0])
    e1 = geom.normalize(e1 - e2 * (e1 @ e2))
    n3 = np.cross(e1, e2)
    P = who.cut(who.F, U, n3)
    P = P[np.linalg.norm(P - (U + SP) / 2, axis=1) < .16]
    q = np.stack([(P - U) @ e1, (P - U) @ e2], 1)
    q = q[(q[:, 1] > 0) & (q[:, 1] < La + .01)]
    h = grow(hull(np.vstack([q, [[0, 0], [0, La]], ])), p.get("armhole_ease", .010))
    ang = np.arctan2(h[:, 0], h[:, 1] - La / 2)
    o = np.argsort(ang)
    hq = np.linspace(0, np.pi, 200)
    arm3 = {}
    for f, sg in ((True, 1), (False, -1)):
        a = np.interp(hq * sg, np.r_[ang[o] - 2 * np.pi, ang[o], ang[o] + 2 * np.pi], np.tile(h[o, 0], 3))
        b = np.interp(hq * sg, np.r_[ang[o] - 2 * np.pi, ang[o], ang[o] + 2 * np.pi], np.tile(h[o, 1], 3))
        c = np.stack([a, b], 1)[::-1]  # underarm -> shoulder
        k = np.linspace(0, 1, len(c))[:, None]
        c = c - (1 - k) * c[0] - k * (c[-1] - [0, La])
        arm3[f] = U + c[:, :1] * e1 + c[:, 1:] * e2
    G.notes["armhole_plane"] = (U, e1, e2, n3)
    out = {}
    necks = {f: neck_curve(nw, p["neck_front"] if f else p["neck_back"], p.get("neck_shape", "crew") if f else p.get("neck_back_shape", 2.6)) for f in (True, False)}
    ln = {f: length(necks[f]) for f in necks}
    ls = np.hypot(sw - nw, drop)
    ns = int(np.clip(round(C * ls / (ls + .5 * (ln[True] + ln[False]))), 2, C - 3))
    nn = C - ns
    a2 = {f: armhole_curve(np.array([lowQ[f][-1, -1, 0], y_ua]), S2, p.get("scoop", .55) * (1.0 if f else .45)) for f in (True, False)}
    R2 = cells(.5 * (length(a2[True]) + length(a2[False])), s, 6)
    for f in (True, False):
        ne = nex[f]
        # neckline: middle -> HPS, on the table and in space
        c2 = resample(necks[f][::-1], nn)
        t = np.clip(np.linalg.norm(c2 - c2[-1], axis=1) / .05, 0, 1)

        def lay(share):
            """Neckline on the body when it sinks by this share of its depth on the table: it also runs forwards over the chest."""
            y = H0 + share * c2[:, 1]
            z = who.skin_z(c2[:, 0], np.minimum(y, H0 - .004), f)
            k = np.isnan(z)
            if k.all():
                z[:] = NP[2]
            elif k.any():
                z[k] = np.interp(np.nonzero(k)[0], np.nonzero(~k)[0], z[~k])
            z = z + (least if f else -least)
            return np.stack([c2[:, 0], y, NP[2] + (z - NP[2]) * np.sin(t * np.pi / 2)], 1)

        c3 = min((lay(q) for q in np.linspace(.3, 1, 15)), key=lambda c: abs(length(c) - length(c2)))
        sh2 = np.stack([np.linspace(nw, sw, ns + 1), np.linspace(0, -drop, ns + 1)], 1)
        sh3 = resample(ridge, ns)
        T2, T3 = np.vstack([c2, sh2[1:]]), np.vstack([c3, sh3[1:]])
        if ne:  # the part that reaches past the middle follows the neckline's direction there
            x = -np.arange(ne, 0, -1)[:, None] * ext / ne
            up = p.get("open_rise", 0.0)
            T2 = np.vstack([np.c_[x, np.full(ne, c2[0, 1]) + up * -x[:, 0] / ext], T2])
            T3 = np.vstack([np.c_[x, np.full(ne, c3[0, 1]) + up * -x[:, 0] / ext, np.full(ne, c3[0, 2])], T3])
        B2, B3 = lowQ[f][-1], lowX[f][-1]
        M2 = np.stack([np.full(R2 + 1, B2[0, 0]), np.linspace(B2[0, 1], T2[0, 1], R2 + 1)], 1)
        yy = np.linspace(B3[0, 1], T3[0, 1], R2 + 1)
        zf = who.skin_z(np.full(R2 + 1, 0.0), yy, f)
        zf = np.where(np.isnan(zf), np.interp(yy, [yy[0], yy[-1]], [B3[0, 2], T3[0, 2]]), zf + (least if f else -least))
        zf = np.maximum(zf, np.linspace(B3[0, 2], T3[0, 2], R2 + 1)) if f else np.minimum(zf, np.linspace(B3[0, 2], T3[0, 2], R2 + 1))
        M3 = np.stack([np.full(R2 + 1, B3[0, 0]), yy, zf], 1)
        M3[0], M3[-1] = B3[0], T3[0]
        A2, A3 = resample(a2[f], R2), resample(arm3[f], R2)
        if p.get("open_sides"):
            A3 = A3 + (B3[-1] - A3[0]) * np.linspace(1, 0, R2 + 1)[:, None] ** 1.5
        A3[0] = B3[-1]
        A = coons(np.c_[B2, B3], np.c_[T2, T3], np.c_[M2, M3], np.c_[A2, A3], 2.0)
        A = relax_grid(A, 40)
        # the chest and the back are seen straight from the front or the back: that puts every point on the right side of neck and shoulder
        z = who.skin_z(A[..., 2].ravel(), np.minimum(A[..., 3], H0 - .004).ravel(), f).reshape(A.shape[:2])
        d = np.nan_to_num((z - A[..., 4]) * (1 if f else -1), nan=-1) + least
        d[-1] = 0
        far = np.linalg.norm(A[..., :2] - A[-1:, :, :2], axis=2)  # near the seams of neck and shoulder nothing can be further away than the cloth is long
        d = np.clip(d, 0, .8 * far)
        for _ in range(6):  # softly, so that no step appears where the body begins to push
            d[1:-1, 1:-1] = np.maximum(d[1:-1, 1:-1], .25 * (d[:-2, 1:-1] + d[2:, 1:-1] + d[1:-1, :-2] + d[1:-1, 2:]))
        A[..., 4] += d * (1 if f else -1)
        Q, X = np.concatenate([lowQ[f], A[1:, :, :2]]), np.concatenate([lowX[f], A[1:, :, 2:]])
        X[:-1] = push_out(who, X[:-1], .5 * least, 1)
        out[f] = Q, X
    kw = dict(region=p.get("region", "main"), keep=p.get("keep", 0.0), gap=p.get("gap", .0025), mu=p.get("mu", .35), crumple=p.get("crumple", 1.0), thick=p.get("thick", .002))
    # over chest and shoulder blades the cloth needs more length than the height it covers: everything below the armhole hangs that much higher
    mid = slice(max(1, C // 4), max(2, 3 * C // 4))
    over = [np.linalg.norm(np.diff(out[f][1][R1:, nex[f]:][:, mid], axis=0), axis=2).sum(0).mean() - np.linalg.norm(np.diff(out[f][0][R1:, nex[f]:][:, mid], axis=0), axis=2).sum(0).mean() for f in (True, False)]
    up = float(np.clip(np.mean(over), 0, max(H0 + y_ua - who.armpit + .055, 0)))
    for f in (True, False):
        X = out[f][1]
        t = np.linspace(1, 0, R2 + 1)[:, None]
        X[:R1, :, 1] += up
        X[R1:, :, 1] += up * t
    mirror = lambda Q, X: (Q[:, ::-1] * [-1, 1], X[:, ::-1] * MIR)
    Rr, info = R1 + R2, dict(C=C, R1=R1, R2=R2, ns=ns, nn=nn, ne=nex[True], H0=H0, L=L, ah=ah, y_ua=y_ua)
    Qf, Xf = out[True]
    Qb, Xb = out[False]
    Qm, Xm = mirror(Qf, Xf)
    ne = nex[True]
    if ext:
        G.panel("front_r", Xm, Qm, p["cloth"], stiff=kw_st(Qm), **kw)
        G.panel("front_l", Xf, Qf, p["cloth"], stiff=kw_st(Qf), **kw)
        fl, fr = "front_l", "front_r"
        F_side_l, F_side_r = lambda a, b: Seg("front_l", "right", a, b), lambda a, b: Seg("front_r", "left", a, b)
        cl, W = ne, C + ne
        F_sh_l, F_sh_r = Seg("front_l", "top", ne + nn, W), Seg("front_r", "top", 0, ns)  # HPS -> SP ; SP -> HPS
        F_neck = [Seg("front_r", "top", ns, W), Seg("front_l", "top", 0, ne + nn)]
        F_hem = [Seg("front_r", "bottom", 0, W), Seg("front_l", "bottom", 0, W)]
    else:
        G.panel("front", np.concatenate([Xm[:, :-1], Xf], 1), np.concatenate([Qm[:, :-1], Qf], 1), p["cloth"], **kw)
        F_side_l, F_side_r = lambda a, b: Seg("front", "right", a, b), lambda a, b: Seg("front", "left", a, b)
        F_sh_l, F_sh_r = Seg("front", "top", C + nn, 2 * C), Seg("front", "top", 0, ns)
        F_neck = [Seg("front", "top", ns, C + nn)]
        F_hem = [Seg("front", "bottom", 0, 2 * C)]
    # the back as seen from behind: columns from the wearer's left to the right
    Ql, Xl = Qb[:, ::-1] * [-1, 1], Xb[:, ::-1]
    Qr, Xr = Qb, Xb * MIR
    G.panel("back", np.concatenate([Xl[:, :-1], Xr], 1), np.concatenate([Ql[:, :-1], Qr], 1), p["cloth"], **kw)
    seam = p.get("side_seam", "plain")
    if not p.get("open_sides"):
        G.sew(F_side_l(0, R1), Seg("back", "left", 0, R1), seam)
        G.sew(F_side_r(0, R1), Seg("back", "right", 0, R1), seam)
    G.sew(F_sh_l, Seg("back", "top", ns, 0), p.get("shoulder_seam", "plain"))
    G.sew(F_sh_r, Seg("back", "top", 2 * C, 2 * C - ns), p.get("shoulder_seam", "plain"))
    B_neck = Seg("back", "top", ns, 2 * C - ns)
    G.notes["raised"] = up
    G.lines["neck"] = (F_neck + [B_neck], True) if not ext else ([F_neck[1], B_neck, F_neck[0]], False)
    G.lines["hem"] = (F_hem + [Seg("back", "bottom", 0, 2 * C)], True) if not ext else ([F_hem[1], Seg("back", "bottom", 0, 2 * C), F_hem[0]], False)
    G.lines["arm_l"] = [F_side_l(R1, Rr), Seg("back", "left", Rr, R1)], True
    G.lines["arm_r"] = [Seg("back", "right", R1, Rr), F_side_r(Rr, R1)], True
    if p.get("open_sides"):  # the whole rim of each half: down one side, along the hem, up the other side
        for k in ("arm_l", "arm_r", "hem"):
            G.lines.pop(k)
        G.lines["rim_front"] = [Seg("front", "left", Rr, 0), Seg("front", "bottom", 0, 2 * C), Seg("front", "right", 0, Rr)], False
        G.lines["rim_back"] = [Seg("back", "left", Rr, 0), Seg("back", "bottom", 0, 2 * C), Seg("back", "right", 0, Rr)], False
    if ext:
        G.lines["edge_l"] = [Seg("front_l", "left", 0, Rr)], False
        G.lines["edge_r"] = [Seg("front_r", "right", 0, Rr)], False
    G.notes["trunk"] = info
    return info


# ---------------------------------------------------------------- sleeves
def cap_curve(W, h, k=241):
    """Top edge of a flat sleeve, from the underarm seam over the front to the back underarm."""
    x = np.linspace(-W / 2, W / 2, k)
    return np.stack([x, h * (.5 + .5 * np.cos(2 * np.pi * x / W)) ** .92], 1)


def sleeve(G: Garment, p, s, side="l"):
    """A set-in sleeve sewn into the armhole. p: sleeve (length from the shoulder point), bicep, cuff (circumferences), cap_ease, bend, cloth ...

    side 'r' mirrors the left one."""
    who, least = G.who, p.get("least", .006)
    if side == "r":
        src = G.panels["sleeve_l"]
        X, Q = G.notes["sleeve_X"][:, ::-1] * MIR, src.Q[:, ::-1] * [-1, 1]
        G.panel("sleeve_r", X, Q, p["cloth"], **G.notes["sleeve_kw"])
        N = Q.shape[1] - 1
        G.sew(Seg("sleeve_r", "top", 0, N), G.lines["arm_r"][0], "armhole")
        G.sew(Seg("sleeve_r", "left", 0, -1), Seg("sleeve_r", "right", 0, -1), p.get("sleeve_seam", "plain"))
        G.lines["cuff_r"] = [Seg("sleeve_r", "bottom", 0, N)], True
        return
    ring = G.ids("arm_l")
    A = G.X[ring]
    N, Ry = len(ring) - 1, (len(ring) - 1) // 2
    La = [length(A[:Ry + 1]), length(A[Ry:])]
    info = G.notes["trunk"]
    f = G.panels.get("front") or G.panels["front_l"]
    qf, qb = f.Q[info["R1"]:, -1], G.panels["back"].Q[info["R1"]:, 0]
    lf, lb = length(qf), length(qb)
    W, L = p["bicep"], p["sleeve"]
    want = (lf + lb) * (1 + p.get("cap_ease", .01))
    lo, hi = 0.0, .30
    for _ in range(40):
        m = .5 * (lo + hi)
        lo, hi = (m, hi) if length(cap_curve(W, m)) < want else (lo, m)
    hc = min(lo, .75 * L)
    cap = cap_curve(W, hc)
    mid = len(cap) // 2
    tf, tb = arc(qf) / lf, 1 - arc(qb)[::-1] / lb
    top = np.vstack([along(cap[:mid + 1], tf), along(cap[mid:], tb)[1:]])  # points of the armhole on the cap
    Lu = L - hc
    even = np.linspace(-.5, .5, N + 1)  # columns are as wide as the armhole's at the cap and even at the hem
    x0 = even * p["cuff"]
    slant = p.get("cuff_slant", 0.0)
    base = np.stack([x0, -Lu + slant * np.abs(x0 / (p["cuff"] / 2) - 0)], 1)
    Rs = cells(.35 * L + .65 * Lu + .3 * hc, s, 4)
    v = np.linspace(0, 1, Rs + 1)[:, None, None]
    knee = p.get("sleeve_shape")  # circumference at other places: [(metres from the shoulder point, circumference)]
    Q = base[None] * (1 - v) + top[None] * v
    if knee:
        d = np.array([0] + [Lu - (L - a) if False else (L - a) for a, _ in knee] + [Lu])
        c = np.array([p["cuff"]] + [b for _, b in knee] + [W])
        o = np.argsort(d)
        h = Q[..., 1] + Lu
        want_w = np.interp(np.clip(h, 0, Lu), d[o], c[o])
        have = p["cuff"] + (W - p["cuff"]) * np.clip(h / max(Lu, 1e-6), 0, 1)
        Q[..., 0] *= want_w / have
    # in space: rings around the arm
    t1 = min(L - .004, p.get("arm_reach", who.l_arm + .012))
    c0, d0 = who.arm_axis(.08)
    tj = np.clip((A - c0) @ d0 + .08, 0, None)
    tj = np.minimum(tj, t1 - .02)
    ts = np.linspace(.085, max(t1, .13), 30)
    circ = lambda t: np.interp(t, [0, .1, t1], [W, W, p["cuff"]]) if not knee else np.interp(t, [0, .1] + [a * t1 / L for a, _ in sorted(knee)] + [t1], [W, W] + [b for _, b in sorted(knee)] + [p["cuff"]])
    tab = []
    for t in ts:
        c, d, fr, up = who.arm_frame(t)
        arm = who.arm(t)
        o = girth_to(arm, float(circ(t)), least)
        o = o - [0, max(o[:, 1].max() - arm[:, 1].max() - least, 0) * p.get("hang", .85)]  # it rests on the top of the arm, the spare width hangs below
        a = np.arctan2(o[:, 0], -o[:, 1])  # 0 underarm, +90 degrees front, 180 top
        k = np.argsort(a)
        q = np.linspace(-np.pi, np.pi, 721)
        a3 = np.r_[a[k] - 2 * np.pi, a[k], a[k] + 2 * np.pi]
        full = np.stack([np.interp(q + np.pi, a3, np.tile(o[k, i], 3)) for i in (0, 1)], 1)  # from the underarm once around over the front
        k = np.clip((t - .10) / max(t1 - .10, .02), 0, 1)
        w = along(full, (1 - k) * (top[:, 0] / W) + k * even + .5)
        tab.append(w[:, :1] * fr + w[:, 1:] * up)
    tab = np.array(tab)

    def at(t, j):
        x = np.clip((t - ts[0]) / (ts[1] - ts[0]), 0, len(ts) - 1.0001)
        i = int(x)
        return who.arm_axis(t)[0] + tab[i, j] * (1 - x + i) + tab[i + 1, j] * (x - i)

    X = np.empty((Rs + 1, N + 1, 3))
    fade = p.get("sleeve_blend", .09)
    for r in range(Rs + 1):
        q = 1 - r / Rs  # 0 at the cap
        for j in range(N + 1):
            t = tj[j] + (t1 - tj[j]) * q
            b = ease_curve((t - tj[j]) / fade)
            X[r, j] = at(t, j) + (A[j] - at(tj[j], j)) * (1 - b)
    X[-1] = A
    X[:, -1] = X[:, 0]
    X[:-1] = push_out(who, X[:-1], least)
    kw = dict(region=p.get("sleeve_region", p.get("region", "main")), keep=p.get("sleeve_keep", p.get("keep", 0.0)), gap=p.get("gap", .0025), mu=p.get("sleeve_mu", .25), crumple=p.get("crumple", 1.0) * 1.3, thick=p.get("thick", .002))
    G.notes["sleeve_kw"], G.notes["sleeve_X"] = kw, X.copy()
    G.notes["sleeve"] = dict(cap=hc, under=Lu, rows=Rs, columns=N)
    G.panel("sleeve_l", X, Q, p["cloth"], **kw)
    G.sew(Seg("sleeve_l", "top", 0, N), G.lines["arm_l"][0], "armhole")
    G.sew(Seg("sleeve_l", "left", 0, -1), Seg("sleeve_l", "right", 0, -1), p.get("sleeve_seam", "plain"))
    G.lines["cuff_l"] = [Seg("sleeve_l", "bottom", 0, N)], True


# ---------------------------------------------------------------- trousers
def _leg_ring(who, y, circ, least, lead, z_in):
    """Closed outline (x, z) of a trouser leg at a height, from the inseam over the front to the outseam and back. lead 0..1: how far the inseam has moved to the middle."""
    H = who.leg(y)
    i = H[:, 0].argmin()
    x, z = float(H[i, 0]), float(H[i, 1])
    H = hull(np.vstack([H, [[x * (1 - lead), z * (1 - lead) + z_in * lead]]]))
    P = girth_to(H, circ, least)
    P[:, 0] = np.maximum(P[:, 0], .0025 * (1 - lead))
    c = np.array([.5 * np.ptp(P[:, 0]) + P[:, 0].min(), .5 * np.ptp(P[:, 1]) + P[:, 1].min()])
    j = np.lexsort((np.abs(P[:, 1] - (z * (1 - lead) + z_in * lead)), np.round(P[:, 0], 4)))[0]
    P = np.roll(P, -j, 0)
    if P[len(P) // 4, 1] < c[1]:  # must run over the front first
        P = np.roll(P[::-1], 1, 0)
    return P


def trousers(G: Garment, p, s):
    """Two legs from the hem to the seam of the waistband. Panels front_l front_r back_l back_r; the table has y = 0 at the crotch and x = 0 at the middle of the body.

    p: waist hip thigh knee hem (finished circumferences), rise (crotch to top edge at the side), rise_front rise_back (extra height of the top edge at the middle), inseam,
    knee_at (metres below the crotch), low (how far the crotch hangs below the body's), dart (metres taken out of each back half at the waist), dart_front, hip_at (metres above the crotch), cloth ..."""
    from scipy.interpolate import PchipInterpolator

    who, least = G.who, p.get("least", .005)
    Yc = who.crotch - p.get("low", .012)
    L, rise = p["inseam"], p["rise"]
    ext = max(p["thigh"] - p["hip"] / 2, p.get("crotch_width", .150) * p["hip"])  # the seam has to pass between the legs, however slim they are below
    full0, th = p["hip"] / 2 - .016 + ext, .055  # width at the crotch line; the thigh is measured 5.5 cm below it
    kn = p.get("knee_at", min(.46 * L + .02, .36))
    hip_at = p.get("hip_at", min(.075, .4 * rise))
    P0 = who.cut(who.F_torso, (0, Yc + .03, 0), (0, 1, 0))
    mid = P0[np.abs(P0[:, 0]) < .03]
    z_c = float(np.median(mid[:, 2])) - .006 if len(mid) else -.01
    # the crotch point lies where the front and the back seam are equally long compared with the way over the body
    yo = np.linspace(.02, rise + max(p.get("rise_back", .030), 0), 24)
    cy = lambda y: float(np.interp(y, [0, hip_at, rise], [p["hip"], p["hip"], p["waist"]]))
    outl = [half_outline(who, Yc + y, cy(y), least) for y in yo]
    tilt = np.polyfit(yo, [.5 * (o[:, 1].max() + o[:, 1].min()) for o in outl], 2)

    def middle(f, z_c, part=True):
        """Seam at the middle of front or back: on the table and in space."""
        e, slant = ext * (.32 if f else .68), p.get("slant_front", .006) if f else p.get("slant", .034)
        up = p.get("rise_front", -.012) if f else p.get("rise_back", .030)
        bend = .36 * rise if f else .42 * rise
        crv = bezier(np.array([-e, 0.0]), np.array([-.42 * e, .004]), np.array([slant * .3 - (0 if f else .004), .30 * bend]), np.array([slant * bend / rise, bend]))
        crv = np.vstack([crv, np.linspace(crv[-1], [slant, rise + up], 30)[1:]])
        zmid = np.array([o[0 if f else -1, 1] for o in outl])
        z1 = float(np.interp(bend * .8, yo, zmid))
        c3 = bezier(np.array([0, Yc, z_c]), np.array([0, Yc - .004, z_c + .45 * (z1 - z_c)]), np.array([0, Yc + .22 * bend, z1]), np.array([0, Yc + bend * .8, z1]))
        yu = np.linspace(bend * .8, rise + up, 30)[1:]
        return crv, np.vstack([c3, np.stack([np.zeros(29), Yc + yu, np.interp(yu, yo, zmid)], 1)])

    zs = z_c + np.linspace(-.02, .07, 19)
    gap_ = [abs(np.log((length(a[1]) / length(a[0])) / (length(b[1]) / length(b[0])))) for a, b in ((middle(True, z), middle(False, z)) for z in zs)]
    z_c = float(zs[int(np.argmin(gap_))])
    # legs that reach the shoes start with a hem that is pushed up on the instep and hangs down behind the heel
    lowest = Yc - L
    lift = {}  # how far every column of the hem has to stay up, front and back

    def height(y, f):
        """Where the points of a row of the leg start: y on the table."""
        return Yc + y + lift[f] * np.clip((-y / L - .55) / .45, 0, 1) ** 1.5
    R1, R2 = cells(L, s, 3), cells(rise + .25 * ext, s, 4)
    yl = -L * (1 - np.linspace(0, 1, R1 + 1))
    knots = ([(-L, p["hem"]), (-kn, p["knee"])] if L > kn + .03 else [(-L, p["hem"])]) + ([(-th, min(p["thigh"], full0 - .01))] if L > th + .03 else []) + [(0, full0)]
    circ = PchipInterpolator([a for a, _ in knots], [b for _, b in knots])
    parts = {}
    for f in (True, False):
        sg = -1 if f else 1
        e = ext * (.32 if f else .68)
        hq, wq = p["hip"] / 4 + sg * .008, p["waist"] / 4 - sg * .004
        dart = p.get("dart_front", 0.0) if f else p.get("dart", .022)
        slant = p.get("slant_front", .006) if f else p.get("slant", .034)
        up = p.get("rise_front", -.012) if f else p.get("rise_back", .030)
        xs0 = hq - (.006 if f else .010)
        d = .010 * sg
        x_c = .5 * (xs0 - e)
        half = lambda c: c / 4 + d
        share = (xs0 + e) / full0
        yy, xo, xi = [], [], []
        for a, c in knots:
            yy.append(a)
            if a == 0:
                xo.append(xs0), xi.append(-e)
            elif a == -th:
                xo.append(xs0 - .001), xi.append(xs0 - .001 - c * share)
            else:
                xo.append(x_c + half(c)), xi.append(x_c - half(c))
        out_, in_ = PchipInterpolator(yy, xo), PchipInterpolator(yy, xi)
        # the inseam leaves the crotch point at a slant
        C = cells(.5 * (xs0 + e + p["hip"] / 4), s, 6)
        u = np.linspace(0, 1, C + 1)
        lowQ = np.stack([in_(yl)[:, None] * (1 - u) + out_(yl)[:, None] * u, np.repeat(yl[:, None], C + 1, 1)], -1)
        lowX = np.zeros((R1 + 1, C + 1, 3))
        for r in range(R1 + 1):
            y = yl[r]
            lead = float(ease_curve((y + .11) / .11))
            ring = _leg_ring(who, max(Yc + y, .085), float(circ(y)), least, lead, z_c)
            full = np.vstack([ring, ring[:1]])
            wf = float(lowQ[r, -1, 0] - lowQ[r, 0, 0])
            t = u * wf / float(circ(y)) if f else 1 - u * wf / float(circ(y))
            q = along(full, t)
            if f not in lift:  # the first row is the hem
                h = np.maximum(who.rest_height(q[:, 0], q[:, 1], max(lowest, .01), p.get("gap", .0025) + .001, p.get("shoes", True)) - lowest, 0) if lowest < .14 else np.zeros(C + 1)
                for _ in range(6):
                    h[1:-1] = np.maximum(h[1:-1], .5 * h[1:-1] + .25 * (h[2:] + h[:-2]))
                lift[f] = h
            lowX[r] = np.stack([q[:, 0], height(y, f), q[:, 1]], 1)
        lowX[-1, 0] = [0, Yc, z_c]
        # upper part
        top_mid, top_side = np.array([slant, rise + up]), np.array([slant + wq + dart, rise])
        k = np.linspace(0, 1, C + 1)[:, None]
        T2 = top_mid * (1 - k) + top_side * k
        T2[:, 1] = rise + up * (1 - ease_curve(np.linspace(0, 1, C + 1) * 1.15))
        crv, c3 = middle(f, z_c)
        side = PchipInterpolator([0, hip_at, rise], [xs0, hq, top_side[0]])
        ys = np.linspace(0, rise, 60)
        sd = np.stack([side(ys), ys], 1)
        dz = lowX[-1, -1, 2] - np.polyval(tilt, 0)
        zs_ = lambda y: np.polyval(tilt, y) + dz * (1 - ease_curve(y / rise))
        spl = [split_at_side(o, zs_(y)) for o, y in zip(outl, yo)]
        sx = np.array([a[-1] if f else b[-1] for a, b in spl])
        s3 = np.stack([np.interp(ys, yo, sx[:, 0]), Yc + ys, np.interp(ys, yo, sx[:, 1])], 1)
        w = 1 - ease_curve(ys / (.7 * rise))[:, None]
        s3 = s3 + w * (lowX[-1, -1] - s3[0])
        topo = half_outline(who, Yc + rise, p["waist"], least)
        a, b = split_at_side(topo, np.polyval(tilt, rise))
        q = along(a if f else b, np.linspace(0, 1, C + 1))
        T3 = np.stack([q[:, 0], Yc + T2[:, 1], q[:, 1]], 1)
        M2, M3, A2, A3 = resample(crv, R2), resample(c3, R2), resample(sd, R2), resample(s3, R2)
        M3[-1], A3[-1], T3[0], T3[-1] = T3[0], T3[-1], T3[0], T3[-1]
        A = coons(np.c_[lowQ[-1], lowX[-1]], np.c_[T2, T3], np.c_[M2, M3], np.c_[A2, A3], 1.6)
        A = relax_grid(A, 40)
        A[..., :2] = untangle(A[..., :2])
        Q, X = np.concatenate([lowQ, A[1:, :, :2]]), np.concatenate([lowX, A[1:, :, 2:]])
        hold = X[:, 0].copy()
        X = push_out(who, X, least, 3)
        if lowest < .14:
            X[:max(2, R1 // 3)] = push_out(who, X[:max(2, R1 // 3)], least, 4, p.get("shoes", True))
        X[R1:, 0, 0] = 0
        X[:R1 + 1, 0] = hold[:R1 + 1]
        # darts: the cloth is a little shorter there
        sh = np.ones(Q.shape[:2])
        if dart > 0:
            fall = np.clip((Q[..., 1] - (rise - p.get("dart_length", .10))) / p.get("dart_length", .10), 0, 1)
            um = np.linspace(0, 1, C + 1)[None]
            bump = np.exp(-.5 * ((um - .45) / .22) ** 2)
            bump = bump / bump.mean()
            sh = 1 - dart / (wq + dart) * fall * bump
        # every column is as long as the way over the body: this is what darts, ironing and years of trying do for a tailor
        k = max(1, R2 // 6)
        pick = np.unique(np.r_[np.arange(R1, R1 + R2, k), R1 + R2])
        l3, l2 = (np.linalg.norm(np.diff(A_[pick], axis=0), axis=2).sum(0) for A_ in (X, Q))
        ratio = np.clip(l3 / l2 * p.get("rise_ease", 1.0), .88, 1.25)
        for _ in range(4):
            ratio[1:-1] = .5 * ratio[1:-1] + .25 * (ratio[2:] + ratio[:-2])
        # a little short at the side: there spare length has nowhere to go and would stand up as a tuck under the waistband
        ratio *= 1 - p.get("side_short", .065) * ease_curve((np.linspace(0, 1, C + 1) - .35) / .65)
        sv = np.ones(Q.shape[:2])
        # the legs stand apart in the reference pose, so the outer side has a shorter way than the inner one
        pick = np.unique(np.linspace(0, R1, 7).astype(int))
        l3, l2 = (np.linalg.norm(np.diff(A_[pick], axis=0), axis=2).sum(0) for A_ in (X, Q))
        leg = np.clip(l3 / l2, .94, 1.06)
        for _ in range(4):
            leg[1:-1] = .5 * leg[1:-1] + .25 * (leg[2:] + leg[:-2])
        k = np.clip((np.arange(len(sv)) - R1 + 2) / max(R2 * .3, 1), 0, 1)[:, None]
        sv = 1 + (leg - 1)[None] * (1 - k) + (ratio - 1)[None] * k
        parts[f] = Q, X, sh, sv, C
    kw = dict(region=p.get("region", "main"), keep=p.get("keep", 0.0), gap=p.get("gap", .0025), mu=p.get("mu", .3), crumple=p.get("crumple", 1.0), thick=p.get("thick", .002))
    Qf, Xf, sf, vf, Cf = parts[True]
    Qb, Xb, sb, vb, Cb = parts[False]
    m = .5 * (vf[:, -1] + vb[:, -1])
    vf[:, -1] = vb[:, -1] = m
    # seams between front and back start at the same place
    for r in range(len(Xf)):
        m = .5 * (Xf[r, -1] + Xb[r, -1])
        Xf[r, -1] = Xb[r, -1] = m
        if r <= R1:
            m = .5 * (Xf[r, 0] + Xb[r, 0])
            Xf[r, 0] = Xb[r, 0] = m
    fl = lambda A: A[:, ::-1]
    # zip, facing and double cloth make the fly stiff
    st = 1 + (p.get("fly_stiff", 5) - 1) * ease_curve((.050 - np.abs(Qf[..., 0] - Qf[:, :1, 0])) / .02) * ease_curve((Qf[..., 1] - .02) / .04)
    G.panel("front_l", Xf, Qf, p["cloth"], su=sf, sv=vf, stiff=st, **kw)
    G.panel("front_r", fl(Xf) * MIR, fl(Qf) * [-1, 1], p["cloth"], su=fl(sf), sv=fl(vf), stiff=fl(st), **kw)
    G.panel("back_l", fl(Xb), fl(Qb) * [-1, 1], p["cloth"], su=fl(sb), sv=fl(vb), **kw)
    G.panel("back_r", Xb * MIR, Qb, p["cloth"], su=sb, sv=vb, **kw)
    R = R1 + R2
    o, i_, m = p.get("side_seam", "plain"), p.get("inseam_seam", "plain"), p.get("seat_seam", "plain")
    G.sew(Seg("front_l", "right", 0, R), Seg("back_l", "left", 0, R), o)
    G.sew(Seg("front_r", "left", 0, R), Seg("back_r", "right", 0, R), o)
    G.sew(Seg("front_l", "left", 0, R1), Seg("back_l", "right", 0, R1), i_)
    G.sew(Seg("front_r", "right", 0, R1), Seg("back_r", "left", 0, R1), i_)
    G.sew(Seg("front_l", "left", R1, R), Seg("front_r", "right", R1, R), "front_middle")
    G.sew(Seg("back_l", "right", R1, R), Seg("back_r", "left", R1, R), m)
    G.lines["waist"] = [Seg("front_l", "top", 0, Cf), Seg("back_l", "top", 0, Cb), Seg("back_r", "top", 0, Cb), Seg("front_r", "top", 0, Cf)], True
    G.lines["hem_l"] = [Seg("front_l", "bottom", 0, Cf), Seg("back_l", "bottom", 0, Cb)], True
    G.lines["hem_r"] = [Seg("front_r", "bottom", 0, Cf), Seg("back_r", "bottom", 0, Cb)], True
    info = dict(R1=R1, R2=R2, Cf=Cf, Cb=Cb, Yc=Yc, rise=rise, inseam=L, top=Yc + rise)
    G.notes["trousers"] = info
    return info


# ---------------------------------------------------------------- bands: neckbands, ribbed hems and cuffs, waistbands
def band(G: Garment, name, line, width, s, up=True, ratio=.9, cloth="rib", region="rib", lean=None, closed=None, widen=0.0, **kw):
    """A strip sewn to a line of points. up: it grows away from the garment upwards (neck), else downwards (hem, cuff).

    ratio: length of the strip compared with the line (below 1 it gathers the cloth). widen: how much longer the free edge is than the seam."""
    segs, shut = G.lines[line]
    shut = shut if closed is None else closed
    ids = G.ids(line)
    A = G.X[ids]
    # table length of the line, piece by piece
    q = [G.inside(sg, 0)[1] for sg in segs]
    step = np.concatenate([np.linalg.norm(np.diff(x, axis=0), axis=1) for x in q])
    x = np.r_[0, np.cumsum(step)] * ratio
    x -= x[-1] / 2
    inner = np.concatenate([(G.X[G.inside(sg, 1)[0]])[(1 if i else 0):] for i, sg in enumerate(segs)])
    R = cells(width, s, 2)
    d = geom.normalize(A - inner)
    for _ in range(3 * len(A) // 20):
        d = geom.normalize(.5 * d + .25 * (np.roll(d, 1, 0) + np.roll(d, -1, 0))) if shut else geom.normalize(np.vstack([d[:1], .5 * d[1:-1] + .25 * (d[2:] + d[:-2]), d[-1:]]))
    if lean is not None:
        d = geom.normalize(d * (1 - lean[0]) + np.asarray(lean[1]) * lean[0])
    v = np.linspace(0, 1, R + 1)
    X = A[None] + v[:, None, None] * width * d[None]
    if shut:
        X[:, -1] = X[:, 0]
    X = push_out(G.who, X, kw.get("gap", .002) + .001)
    X[0] = A
    Q = np.stack([x[None] * (1 + widen * v[:, None]), np.broadcast_to(v[:, None] * width, (R + 1, len(x)))], -1)
    if not up:
        X, Q = X[::-1], Q[::-1] * [1, -1]
    P = G.panel(name, X, Q, cloth, region=region, **kw)
    n = len(ids) - 1
    G.sew(Seg(name, "bottom" if up else "top", 0, n), segs, "band")
    if shut:
        G.sew(Seg(name, "left", 0, -1), Seg(name, "right", 0, -1), "hidden")
    G.lines[name] = [Seg(name, "top" if up else "bottom", 0, n)], shut
    return P


# ---------------------------------------------------------------- collars
def _up_dir(G, segs, shut):
    """Direction from the garment out over a line, inside the cloth, for every point of the line."""
    ids = np.concatenate([(G.ids(s) if i == 0 else G.ids(s)[1:]) for i, s in enumerate(segs)])
    inner = np.concatenate([G.X[G.inside(s, 2)[0]][(1 if i else 0):] for i, s in enumerate(segs)])
    d = geom.normalize(G.X[ids] - inner)
    for _ in range(12):
        d[1:-1] = .5 * d[1:-1] + .25 * (d[2:] + d[:-2])
    return ids, geom.normalize(d)


def _even(V, rounds):
    """Vectors along a line, evened out; the ends stay."""
    V = np.array(V, float)
    for _ in range(rounds):
        V[1:-1] = .5 * V[1:-1] + .25 * (V[2:] + V[:-2])
    return V


def part_collars(G, fine=None, room=.0022):
    """After the drape: lifts the leaf of every fold collar off its own stand and off the garment where they came through each other (collars that are open at the throat). fine: see drape.finer."""
    from hm.outfit.fit import settle

    def part(X, faces, leaf, name):
        ids = np.unique(leaf[:-2])  # not the fold itself
        walls = []
        for names in ([name + "_stand"], [k for k in G.panels if k not in (name, name + "_stand") and k.startswith(("front", "back", "yoke"))]):
            F = faces(names)
            T = geom.triangulate(F)[0]
            N = geom.vertex_normals(X, F)
            used = np.unique(F)
            c = X[np.unique(faces([name + "_stand"]))].mean(0)
            if len(names) == 1 and ((X[used] - c) * N[used] * [1, 0, 1]).sum() < 0:
                N = -N
            walls.append((geom.Surface(X, T), N, room, .009))
        return settle(X, faces([name]), walls, rounds=6, spread=6, only=ids)

    for name in [k for k in G.panels if k + "_stand" in G.panels]:
        G.X = part(np.asarray(G.X, float), lambda names: G.faces(names)[0], G.panels[name].ids, name)
        if fine is not None:
            at = np.zeros(max(b for _, b in fine["span"].values()), int)
            at[fine["uvF"].ravel()] = fine["F"].ravel()
            of = lambda names: fine["F"][np.any([(fine["uvF"][:, 0] >= fine["span"][k][0]) & (fine["uvF"][:, 0] < fine["span"][k][1]) for k in names], axis=0)]
            a, b = fine["span"][name]
            R, C = G.panels[name].ids.shape
            fine["X"] = part(np.asarray(fine["X"], float), of, at[a:b].reshape(2 * R - 1, 2 * C - 1), name).astype(np.float32)


def fold_collar(G: Garment, s, line="neck", stand=.032, stand_front=.026, leaf=.044, point=.072, spread=-.030, trim=.0, cloth="stiff", region="main", roll=.0024, lie=.0032, name="collar", rank=2, up=.9, lean_in=1.0, closed=0.0, form=1.0, keep=.9, profile=None, across=False):
    """Shirt or coat collar on an open neckline: a stand, and a leaf that folds over it and lies on the shoulders. Panels <name>_stand and <name>.

    leaf: height at the centre back, point: length of the front edge, spread: how far the points swing towards the middle (negative: apart, -.030 is an ordinary shirt, -.055 cut away),
    trim: metres that stay free at both ends of the stand (the button overlap), up: how upright the stand is (0 follows the shirt, 1 vertical), lean_in: 1 the stand leans against the neck, 0 it stands off,
    lie: how high the leaf lies above the garment.
    Call drape.presettle(G) first, so that the collar is built on a neckline that has found its place.
    across: for deep necklines (jackets): stand and leaf are at right angles to the line everywhere, also where it runs down the chest.
    profile: length of the leaf column by column from its front ends towards the back, instead of leaf and point (notched collars).
    closed: metres by which the ends of the stand lie over each other when the collar is buttoned, 0: open at the throat."""
    who = G.who
    segs, shut = G.lines[line]
    ids, d = _up_dir(G, segs, shut)
    A = G.X[ids]
    q = [G.inside(sg, 0)[1] for sg in segs]
    step = np.concatenate([np.linalg.norm(np.diff(x, axis=0), axis=1) for x in q])
    x = np.r_[0, np.cumsum(step)]
    x -= x[-1] / 2
    n = len(ids)
    even = lambda V, k: _even(V, k)
    a = np.abs(x) / x[-1]  # 0 centre back, 1 front ends
    hs = stand + (stand_front - stand) * ease_curve((a - .35) / .65)
    axis = np.array([0, 1.0, .18])  # the neck leans forwards
    axis /= np.linalg.norm(axis)
    c = A.mean(0)
    rad = A - c
    rad -= axis * (rad @ axis)[:, None]
    rad = even(geom.normalize(rad), 4)
    e = geom.normalize(even(geom.normalize(d * (1 - up) + axis * up), 6))
    if across:
        T = geom.normalize(even(np.gradient(A, axis=0), 2))
        dp = geom.normalize(d - T * np.einsum("nd,nd->n", d, T)[:, None])  # towards the opening
        ap = axis - T * (T @ axis)[:, None]
        steep = np.linalg.norm(ap, axis=1)[:, None]  # 1 where the line is level, near 0 where it runs down
        e = geom.normalize(even(dp * (1 - up * steep ** 3) + ap / np.maximum(steep, .05) * up * steep ** 3, 4))
    # the stand leans against the neck: how much room is there at its upper edge
    top = A + hs[:, None] * e
    room, t = who.surface.raycast(top + rad * .002, -rad, 1e-6, .08)
    lean = even(np.clip((np.where(t >= 0, room, .02) - .002 - .0055) / hs, -.10, .55)[:, None], 10)[:, 0] * lean_in * (steep[:, 0] ** 2 if across else 1)
    e = geom.normalize(e - rad * lean[:, None])
    Rs = cells(stand, s, 3)
    v = np.linspace(0, 1, Rs + 1)[:, None, None]
    X = A[None] + v * hs[None, :, None] * e[None]
    X = push_out(who, X, .003)
    X[0] = A
    kw = dict(region=region, keep=keep, form=form, mu=.3, gap=.0025, thick=.0022, crumple=.2)
    G.panel(name + "_stand", X, np.stack([np.broadcast_to(x[None], (Rs + 1, n)), v[..., 0] * hs[None]], -1), cloth, rank=1, **kw)
    G.sew(Seg(name + "_stand", "bottom", 0, n - 1), segs, "band")
    top, base = X[-1], A
    k0 = int(np.searchsorted(x, x[0] + trim)) if trim else 0
    k1 = n - 1 - k0
    J = np.arange(k0, k1 + 1)
    m = len(J)
    xx = x[J] - x[J].mean()
    b = np.abs(xx) / xx[-1]
    ll = leaf + (point - leaf) * ease_curve((b - .45) / .55) if profile is None else np.interp(np.minimum(np.arange(m), np.arange(m)[::-1]), np.arange(len(profile)), profile)
    w = np.sign(xx) * spread * ease_curve((b - .62) / .38)  # sideways reach of the free edge
    Rl = cells(max(leaf, point) + .004, s, 4)
    tt = np.linspace(0, 1, Rl + 1)
    tan = geom.normalize(even(np.gradient(top, axis=0), 4))[J]
    # the leaf goes over the stand and then lies on the garment itself
    NN = geom.vertex_normals(G.X, G.faces()[0])
    depth = 7
    rows = [np.concatenate([(G.X[i] + NN[i] * (lie + .0008))[(1 if g else 0):] for g, i in enumerate(G.inside(sg, k)[0] for sg in segs)]) for k in range(1, depth + 1)]
    rows = np.stack([even(r, 3) for r in rows])  # (depth, n, 3)
    if across:
        from .shapes import walk

        F_ = G.faces([k for k in G.panels if k.startswith(("front", "back", "sleeve"))])[0]
        N_ = geom.vertex_normals(G.X, F_)
        D_ = np.cross(T, N_[ids])
        D_ *= -np.sign(np.einsum("nd,nd->n", D_, dp))[:, None]
        P_, V_, _ = walk(geom.Surface(G.X, F_), N_, A, D_, max(leaf, point, *(profile or [0])) + .045)
        rows = P_[1:] + V_[1:] * (lie + .0008)
    Y = np.empty((Rl + 1, m, 3))
    fine = np.linspace(0, 1, 60)
    for i, j in enumerate(J):
        o = rad[j] - e[j] * (rad[j] @ e[j])
        o /= np.linalg.norm(o)
        arcp = [top[j] + o * roll * (1 - np.cos(z)) + e[j] * roll * np.sin(z) for z in np.linspace(0, np.pi, 9)]
        p1 = top[j] + o * 2 * roll
        p2 = base[j] + o * (2 * roll + .003) + e[j] * (lie + .001)
        far = rows[:, j]
        far = far[np.linalg.norm(far - base[j], axis=1) > .007]
        path = np.vstack([arcp, np.linspace(p1, p2, 14)[1:], far, far[-1] + (far[-1] - far[-2]) * np.arange(1, 6)[:, None]])
        path = np.vstack([path[:9], resample(path[8:], 40)[1:]])
        for _ in range(14):
            path[10:-1] = .5 * path[10:-1] + .25 * (path[9:-2] + path[11:])
        l = arc(path)
        want = fine * ll[i]
        P = np.stack([np.interp(want, l, path[:, z]) for z in range(3)], 1)
        P = P + tan[i] * (w[i] * (fine ** 1.3))[:, None]  # points of the front swing sideways
        Y[:, i] = np.stack([np.interp(1 - tt, fine, P[:, z]) for z in range(3)], 1)
    Y = np.stack([even(r, 2) for r in Y])
    Y = push_out(who, Y, .0065, 2)
    Y[-1] = top[J]
    Q = np.stack([xx[None] + w[None] * (1 - tt[:, None]) ** 1.3, -(1 - tt[:, None]) * ll[None]], -1)
    G.panel(name, Y, Q, cloth, rank=rank, **kw)
    G.sew(Seg(name, "top", 0, m - 1), Seg(name + "_stand", "top", k0, k1), "hidden")
    G.hinges.append(Seg(name, "top", 0, m - 1))
    if closed:
        a_ = np.array([(x[0] + closed * u, stand_front * v_) for u in (.25, .5, .75) for v_ in (.2, .5, .8)])
        G.glue.append((name + "_stand", a_, name + "_stand", a_ + [x[-1] - x[0] - closed, 0], .0022))
    G.notes[name] = dict(k0=k0, n=n, stand=float(stand), length=float(x[-1] * 2))
    return x, hs


def open_front(G: Garment, part=(.02, .05), reach=.17):
    """A front that hangs open: both halves are pushed aside by part[0] metres at the neckline and part[1] at the hem."""
    for n, m in (("front_l", 1), ("front_r", -1)):
        P = G.panels[n]
        q = P.Q
        lo, hi = q[..., 1].min(), q[..., 1].max()
        g = part[1] + (part[0] - part[1]) * np.clip((q[..., 1] - lo) / (hi - lo), 0, 1)
        x = q[..., 0] * m
        d = (g - np.minimum(x, 0)) * np.clip(1 - np.maximum(x, 0) / reach, 0, 1) ** 1.5
        X = G.X[P.ids].copy()
        X[..., 0] += m * d
        X[1:-1] = push_out(G.who, X, P.gap + .002, 2)[1:-1]
        keep = q[..., 1] > hi - .001  # the shoulder seam stays where it is
        G.X[P.ids[~keep]] = X[~keep]


def lay_over(G: Garment, half, dist, fade=.022, rounds=4):
    """After a drape without ranks: the strip of the left front that covers the right one is laid `dist` metres outside it, softly."""
    L, R = G.panels["front_l"], G.panels["front_r"]
    F = G.faces(["front_r"])[0]
    S, N = geom.Surface(G.X, F), geom.vertex_normals(G.X, F)
    k = np.clip((half + fade - L.Q[..., 0]) / fade, 0, 1)
    k = k * k * (3 - 2 * k)
    X = G.X[L.ids].copy()
    top = R.Q[:, -1, 1].max()
    d = np.zeros(k.shape)
    m = (k > 0) & (L.Q[..., 1] < top + .001)
    tri, bary, _, at = S.closest(X[m], max_dist=.05)
    n = geom.normalize(np.einsum("nk,nkd->nd", bary, N[S.T[np.maximum(tri, 0)]]))
    d[m] = np.where(tri >= 0, np.clip(dist - np.einsum("nd,nd->n", X[m] - at, n), 0, .02), 0) * k[m]
    dirs = np.zeros(X.shape)
    dirs[m] = n
    u = d.copy()
    for _ in range(rounds):  # no steps: neighbours come along
        q = np.pad(u, 1, mode="edge")
        u = np.maximum(d, .25 * (q[:-2, 1:-1] + q[2:, 1:-1] + q[1:-1, :-2] + q[1:-1, 2:]))
    G.X[L.ids[m]] += (dirs * u[..., None])[m]


def overlap(G: Garment, half, buttons, lift=.0032, spread_=.0035):
    """Close an opened front: the left front lies over the right one and both are held together at the buttons (heights on the table)."""
    P, R = G.panels["front_l"], G.panels["front_r"]
    P.rank = (0.0, half + .012, 1)
    N = geom.vertex_normals(G.X, G.faces()[0])
    k = np.clip((half + .010 - P.Q[..., 0]) / .010, 0, 1)
    ids, first = np.unique(P.ids.ravel(), return_index=True)
    G.X[ids] += N[ids] * (lift * k.ravel()[first])[:, None]
    pts = np.array([(dx, y + dy) for y in buttons for dx in (-spread_, 0, spread_) for dy in (-spread_, 0, spread_)])
    G.glue.append(("front_l", pts, "front_r", pts, lift * .8))
