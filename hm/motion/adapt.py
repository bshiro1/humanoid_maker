"""Fits a stored clip to one body: other proportions, thick or thin, bare feet or heels.

* Feet roll over heel and ball without sliding, and the hips sink where a leg would have to be longer than it is.
* Hands and elbows keep the distance to the skin that they have on the average body, so arms neither enter a belly nor float beside a thin waist.
"""
from __future__ import annotations

import functools

import numpy as np

from . import core
from .core import dot, soft, unit

SIDES = ("left", "right")
LEVELS, AROUND = 18, 24
FRONT = np.array([0.0, 0, 1])


def _len(J, *names):
    _, at, _ = core.bones()
    return sum(float(np.linalg.norm(J[at[a]] - J[at[b]])) for a, b in zip(names, names[1:]))


def leg_length(J):
    return _len(J, "left_leg", "left_knee", "left_foot")


# ---------------------------------------------------------------- feet
def sole(J, side, base=0.0):
    """Heel and ball of the foot in the rest pose, on the floor"""
    _, at, _ = core.bones()
    A, T = J[at[side + "_foot"]], J[at[side + "_toe_base"]]
    f = unit((T - A) * [1, 0, 1])
    k = float(np.linalg.norm((T - A) * [1, 0, 1]))
    return np.array([A[0] - f[0] * .33 * k, base, A[2] - f[2] * .33 * k]), np.array([T[0], base, T[2]])


def plant(A, R, H, B, down, loop, step=None):
    """Ankle path A (T, 3) corrected so that the foot (world turns R, heel H and ball B relative to the ankle) does not slide while `down` (T,).
    Returns the new path. Loops are laid out three times in a row and the middle one is kept; `step` = travel of one round."""
    if loop:
        n = len(A) - 1
        step = A[-1] - A[0]
        A3 = np.concatenate([A[:-1] + step * i for i in (-1, 0, 1)] + [A[:1] + 2 * step])
        R3 = np.concatenate([R[:-1]] * 3 + [R[:1]])
        d3 = np.concatenate([down[:-1]] * 3 + [down[:1]])
        out = plant(A3, R3, H, B, d3, False)[n:2 * n + 1]
        return np.concatenate([out[:-1], out[:1] + step])
    h, b = dot(R, H), dot(R, B)
    w = 1 / (1 + np.exp(np.clip((h[:, 1] - b[:, 1] + .014) / .0025, -40, 40)))[:, None]  # 1: the weight is on the heel; a flat foot turns on its ball
    T, out, off = len(A), A.copy(), np.zeros_like(A)
    known = np.zeros(T, bool)
    idx = np.nonzero(down)[0]
    for s in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1) if len(idx) else ():
        P = np.empty((len(s), 3))
        P[0] = 0
        for i, (t0, t1) in enumerate(zip(s, s[1:])):  # the point that carries the weight stands still
            k = (w[t0] + w[t1]) / 2
            P[i + 1] = P[i] - k * (h[t1] - h[t0]) - (1 - k) * (b[t1] - b[t0])
        P += (A[s] - P).mean(0)
        P[:, 1] = -np.minimum(h[s, 1], b[s, 1])
        off[s], known[s] = P - A[s], True
    if known.any():
        t = np.arange(T)
        k = np.nonzero(known)[0]
        prev, nxt = np.searchsorted(k, t, "right") - 1, np.searchsorted(k, t, "left")
        a, c = k[np.clip(prev, 0, None)], k[np.clip(nxt, None, len(k) - 1)]
        x = core.ease(np.where(c > a, (t - a) / np.maximum(c - a, 1), 0))[:, None]
        mid = off[a] * (1 - x) + off[c] * x
        out = A + np.where(known[:, None], off, mid)
    low = np.minimum(h[:, 1], b[:, 1]) + out[:, 1]
    out[:, 1] += np.maximum(-low, 0)
    return out


def tread(F, B, h, down, loop):
    """Calms a foot that carries weight. F, B: world turns of foot and toes (T, 3, 3), h: heel minus ball height of the source (T,).
    A foot that lies flat keeps still (actors' markers tremble, floors do not); toes stay flat on the floor while the heel rises."""
    T = len(F)
    if loop:
        n = T - 1
        three = lambda x: np.concatenate([x[:-1]] * 3 + [x[:1]])
        f, b = tread(three(F), three(B), three(h), three(down), False)
        return np.concatenate([f[n:2 * n], f[n:n + 1]]), np.concatenate([b[n:2 * n], b[n:n + 1]])
    d = dot(F, FRONT)
    yaw = np.unwrap(np.arctan2(d[:, 0], d[:, 2]))
    flat = lambda y: core.rot(np.stack([0 * y, y, 0 * y], 1))
    F2, y2, w2 = F, yaw.copy(), np.zeros(T)
    lies = down & (np.abs(h) < .022)
    idx = np.nonzero(lies)[0]
    for s in np.split(idx, np.nonzero(np.diff(idx) > 1)[0] + 1) if len(idx) else ():
        if len(s) < 4:
            continue
        y = yaw[s]
        still = np.ptp(soft(y, 2)) < np.radians(14)
        y2[s] = np.median(y) if still else soft(y, 7)
        i = np.arange(len(s))
        a = i / 4 if s[0] > 0 and not (s[0] == 0) else np.ones(len(s))
        e = (len(s) - 1 - i) / 4 if s[-1] < T - 1 else np.ones(len(s))
        w2[s] = core.ease(np.minimum(a, e))
    F2 = core.mix(F, flat(y2), w2)
    d = dot(F2, FRONT)
    up = np.degrees(np.arcsin(np.clip(-d[:, 1], -1, 1)))  # how steep the foot stands on its toes
    p = core.ease(soft(down.astype(float), 1.5)) * core.ease((75 - np.abs(up)) / 30)
    toes = core.mix(core.mix(B, F2, w2), flat(np.arctan2(d[:, 0], d[:, 2])), p * (1 - w2))
    return F2, F2 @ core.rot(soft(core.vec(np.swapaxes(F2, 1, 2) @ toes), 1.2))


# ---------------------------------------------------------------- the skin of the trunk as a table
@functools.lru_cache(maxsize=1)
def _trunk():
    from .. import poses

    b, at, _ = core.bones()
    q = poses._skin()
    from .. import model

    m = model.base()
    ids = q["body"]
    W = np.asarray(m.weights[ids].todense())
    main = m.deform_control[W.argmax(1)]
    use = np.isin(main, [at[n] for n in ("hips", "spine_1", "spine_2", "spine_3", "left_shoulder", "right_shoulder", "left_leg", "right_leg")])
    return ids[use]


def _heights(J):
    """Heights that mean the same place on every body: mid thigh, hip joint, the spine, arm pit"""
    _, at, _ = core.bones()
    y = lambda n: J[at[n], 1]
    leg, knee = (y("left_leg") + y("right_leg")) / 2, (y("left_knee") + y("right_knee")) / 2
    return np.array([leg - .6 * (leg - knee), leg, y("spine_1"), y("spine_2"), y("spine_3"), y("spine_3") + .8 * ((y("left_arm") + y("right_arm")) / 2 - y("spine_3"))])


def surface(J, V):
    """Radius of the trunk (levels x directions) around its middle line, in the rest pose"""
    P = V[_trunk()]
    y = _heights(J)
    u = np.interp(P[:, 1], y, np.arange(len(y)), left=-1, right=99) / (len(y) - 1) * (LEVELS - 1)
    ok = (u >= 0) & (u <= LEVELS - 1)
    P, u = P[ok], u[ok]
    mid = np.interp(np.arange(LEVELS), u[np.argsort(u)], soft(P[np.argsort(u), 2], 40))
    z = P[:, 2] - np.interp(u, np.arange(LEVELS), mid)
    r, a = np.hypot(P[:, 0], z), np.arctan2(P[:, 0], z)
    out = np.zeros((LEVELS, AROUND))
    for i in range(LEVELS):
        for k in range(AROUND):
            d = (a - 2 * np.pi * k / AROUND + np.pi) % (2 * np.pi) - np.pi
            g = np.exp(-((u - i) / .8) ** 2 - (d / .22) ** 2)
            out[i, k] = np.average(r, weights=g ** 1.0 * np.maximum(r, .02) ** 4 + 1e-12)  # leans toward the outermost skin
    return dict(y=y, mid=mid, r=out)


def _radius(S, u, a):
    u, a = np.clip(u, 0, LEVELS - 1.001), (a % (2 * np.pi)) / (2 * np.pi) * AROUND
    i, k = u.astype(int), a.astype(int) % AROUND
    f, g = u - i, a - np.floor(a)
    r = S["r"]
    return (r[i, k] * (1 - g) + r[i, (k + 1) % AROUND] * g) * (1 - f) + (r[i + 1, k] * (1 - g) + r[i + 1, (k + 1) % AROUND] * g) * f


def _seen(S, J, G, X, p):
    """Points p (T, 3) as seen from the trunk at rest: level, direction, distance from the middle line, and the world direction outward"""
    _, at, _ = core.bones()
    lo, hi = at["hips"], at["spine_3"]
    a = dot(np.swapaxes(G[:, lo], 1, 2), p - X[:, lo]) + J[lo]
    c = dot(np.swapaxes(G[:, hi], 1, 2), p - X[:, hi]) + J[hi]
    w = core.ease(((a[:, 1] + c[:, 1]) / 2 - S["y"][2]) / (S["y"][4] - S["y"][2]))[:, None]
    q = a * (1 - w) + c * w
    u = np.interp(q[:, 1], S["y"], np.arange(len(S["y"])), left=-9, right=99)
    n = len(S["y"]) - 1
    beyond = np.where(u < 0, S["y"][0] - q[:, 1], np.where(u > n, q[:, 1] - S["y"][-1], 0))
    u = np.clip(u, 0, n) / n * (LEVELS - 1)
    z = q[:, 2] - np.interp(u, np.arange(LEVELS), S["mid"])
    r, d = np.hypot(q[:, 0], z), np.arctan2(q[:, 0], z)
    out = np.stack([np.sin(d), np.zeros_like(d), np.cos(d)], 1)
    return u, d, r, unit(dot(G[:, lo], out) * (1 - w) + dot(G[:, hi], out) * w), beyond


# ---------------------------------------------------------------- the whole body
def _limb(G, X, i, k, S, end, l1, l2, pole):
    """Turns two bones (i, i + 1) so that their end reaches a place. Keeps the twist they have."""
    mid, end = core.two_bones(S, end, l1, l2, pole)
    G[:, i] = core.between(X[:, i + 1] - X[:, i], mid - S) @ G[:, i]
    G[:, i + 1] = core.between(X[:, i + 2] - X[:, i + 1], end - mid) @ G[:, i + 1]
    return mid, end


def _hinge(G, X, J, i, loop, axis=(1.0, 0, 0)):
    """A knee is a hinge, and so is an elbow. Recorded motion says where hip, knee and ankle are, but its thigh and shin are often turned about their own length, and the knee bends sideways.
    Turns both (i, i + 1) about their length so that the front of the bent knee looks where it bends to; the foot keeps its direction. A nearly straight knee follows the moments around it.
    axis: what the joint turns about in the rest pose."""
    from scipy.linalg import solveh_banded

    axis = np.asarray(axis, float)

    u, f = unit(X[:, i + 1] - X[:, i]), unit(X[:, i + 2] - X[:, i + 1])
    c = np.cross(u, f)
    n = np.linalg.norm(c, axis=1)
    x = dot(G[:, i], axis)
    x = unit(x - u * (x * u).sum(1, keepdims=True))
    bent = c / np.maximum(n, 1e-6)[:, None]
    a = np.arctan2((np.cross(x, bent) * u).sum(1), (x * bent).sum(1))  # how far the thigh is off
    w = np.clip((n - .20) / .25, 0, 1)
    if w.max() < .05:
        return
    mid = np.arctan2((w * np.sin(a)).sum(), (w * np.cos(a)).sum())
    a = np.where(w > 0, (a - mid + np.pi) % (2 * np.pi) - np.pi, 0) + mid
    k = np.nonzero(w > 0)[0]
    a[k] = np.unwrap(a[k])
    T, pull = len(a), 3.0  # neighbours in time
    b = np.zeros((2, T))
    b[1] = w + 1e-3 + pull * np.r_[1, np.full(T - 2, 2), 1]
    b[0, 1:] = -pull
    y = (w + 1e-3) * a
    if loop:  # the beginning is the end: three rounds in a row, the middle one counts
        b = np.concatenate([b] * 3, 1)
        b[1] = np.tile(w + 1e-3, 3) + pull * np.r_[1, np.full(3 * T - 2, 2), 1]
        b[0, 1:] = -pull
        t = solveh_banded(b, np.tile(y, 3))[T:2 * T]
    else:
        t = solveh_banded(b, y)
    h = x * np.cos(t)[:, None] + np.cross(u, x) * np.sin(t)[:, None]
    for k, d in ((i, u), (i + 1, f)):
        r, y = unit(J[k + 1] - J[k]), h - d * (h * d).sum(1, keepdims=True)
        y0 = unit(axis - r * (axis @ r))
        G[:, k] = np.stack([d, unit(y), np.cross(d, unit(y))], -1) @ np.stack([r, y0, np.cross(r, y0)], -1).T


def _elbows(L, J, root, loop):
    """Elbows bend like hinges too: before, the crook of the elbow looked 40 degrees to the side in most recorded clips and up to 120 in some, and the skin of the upper arm was wrung.
    Wrists go no further than wrists go (70 degrees). Places and the turns of the hands stay."""
    _, at, _ = core.bones()
    G, X = core.fk(J, L, root)
    for side in SIDES:
        i = at[side + "_arm"]
        d = unit(J[i + 2] - J[i + 1])
        _hinge(G, X, J, i, loop, unit(np.cross(J[i + 1] - J[i], d)))
        R = np.swapaxes(G[:, i + 1], 1, 2) @ G[:, i + 2]
        q = np.stack([1 + R[:, 0, 0] + R[:, 1, 1] + R[:, 2, 2], R[:, 2, 1] - R[:, 1, 2], R[:, 0, 2] - R[:, 2, 0], R[:, 1, 0] - R[:, 0, 1]], 1)
        t = core.rot((2 * np.arctan2(q[:, 1:] @ d, np.maximum(q[:, 0], 1e-9)))[:, None] * d)  # the turn along the forearm is free
        s = core.vec(R @ np.swapaxes(t, 1, 2))
        a = np.degrees(np.linalg.norm(s, axis=1))
        less = np.where(a > 50, 50 + 20 * (1 - np.exp(-(a - 50) / 20)), a) / np.maximum(a, 1e-6)
        out = G[:, i + 1] @ core.rot(s * less[:, None]) @ t
        G[:, i + 3:i + 23] = (out @ np.swapaxes(G[:, i + 2], 1, 2))[:, None] @ G[:, i + 3:i + 23]
        G[:, i + 2] = out
    return core.local(G)


def _soles(G, X0, J0, G0, most=6.0):
    """A foot on the floor lies on its whole width: recorded feet stood on their edge by up to 26 degrees"""
    _, at, _ = core.bones()
    for side in SIDES:
        f = at[side + "_foot"]
        h = np.minimum(*(X0[:, f, 1] + dot(G0[:, f], q - J0[f])[:, 1] for q in sole(J0, side)))
        roll = np.degrees(np.arcsin(np.clip(G[:, f, 1, 0], -1, 1)))
        w = core.ease((.07 - h) / .05) * core.ease((G[:, f, 1, 1] - .35) / .3) * core.ease((60 - np.abs(np.degrees(np.arcsin(np.clip(G[:, f, 1, 2], -1, 1))))) / 25)
        G[:, f:f + 2] = core.rot(G[:, f, :, 2] * np.radians((np.clip(roll, -most, most) - roll) * w)[:, None])[:, None] @ G[:, f:f + 2]


def fit(clip, J, V=None, room=True):
    """clip: dict(L (T, 64, 3, 3) turns, root (T, 3) travel of the hips on the average body, down (T, 2) feet on the floor, loop, and hints).
    -> (local turns, travel of the hips) for the body with joints J and unposed skin V."""
    names, at, up = core.bones()
    J = np.asarray(J, float)
    J0, V0 = core.template()
    L, loop = np.array(clip["L"], float), bool(clip["loop"])
    T = len(L)
    s = leg_length(J) / leg_length(J0)
    G0, X0 = core.fk(J0, L, clip["root"])
    root = clip["root"] * s
    if clip.get("ground"):  # on the floor the thickness of the body counts, not the length of the legs
        root = _rest_on_floor(L, root, clip, J, V, J0, V0, G0, X0, loop)
    G, X = core.fk(J, L, root)
    # feet
    if not clip.get("ground") and (clip.get("lock", True) or clip.get("stance", True)):  # not in the water, not on a wall
        _soles(G, X0, J0, G0)
    down = np.asarray(clip["down"], bool)
    wide = 0.0
    if V is not None and clip.get("stance", True):
        wide = max(0.0, _stance(J, V) - _stance(J0, V0) * s) * clip.get("wide", .75)
    goal, foot = {}, {}
    for k, side in enumerate(SIDES):
        f = at[side + "_foot"]
        A = J[f] + (X0[:, f] - J0[f]) * s
        if clip.get("ground"):
            A[:, 1] = X[:, f, 1] * (1 - down[:, k]) + A[:, 1] * down[:, k]
        out = unit(dot(G[:, at["hips"]], [1.0, 0, 0]) * [1, 0, 1]) * (1 if side == "left" else -1)
        A = A + out * wide * np.clip(1.4 - (X0[:, f, 1:2] - .08) / .35, 0, 1)
        H, B = sole(J, side)
        if clip.get("lock", True) and down[:, k].any() and not clip.get("ground"):
            H0, B0 = sole(J0, side)
            foot[side] = tread(G[:, f], G[:, f + 1], dot(G[:, f], H0 - B0)[:, 1], down[:, k], loop)
            G[:, f], G[:, f + 1] = foot[side]
        goal[side] = plant(A, G[:, f], H - J[f], B - J[f], down[:, k], loop) if clip.get("lock", True) and down[:, k].any() else A
    # hips sink where a leg is too short
    reach, need = leg_length(J) * .9985, np.zeros(T)
    use = {side: (np.ones(T, bool) if not clip.get("ground") else down[:, k]) for k, side in enumerate(SIDES)}
    for side in SIDES:
        d = goal[side] - X[:, at[side + "_leg"]]
        flat = np.hypot(d[:, 0], d[:, 2])
        tall = np.sqrt(np.maximum(reach ** 2 - flat ** 2, 0))
        need = np.maximum(need, np.where(use[side] & (down[:, SIDES.index(side)] | (-d[:, 1] > tall)), -d[:, 1] - tall, 0))
    need = np.maximum(need, 0)
    if need.max() > 1e-4:
        from scipy.ndimage import maximum_filter1d

        m = maximum_filter1d(need, 5, mode="wrap" if loop else "nearest")
        root = root - soft(m, 1.6, loop)[:, None] * [0, 1, 0]
        X = X - soft(m, 1.6, loop)[:, None, None] * [0, 1, 0]
    for k, side in enumerate(SIDES):
        i = at[side + "_leg"]
        toe = unit(((J[i + 3] - J[i + 2]) * [1, 0, 1]))
        bend = unit(J[i + 1] - (J[i] + J[i + 2]) / 2) + 2 * FRONT + toe
        pole = dot(G[:, i], unit(bend))
        way, knee = unit(X[:, i + 2] - X[:, i]), X[:, i + 1] - X[:, i]
        knee = knee - way * (knee * way).sum(1, keepdims=True)
        sure = np.clip((np.linalg.norm(knee, axis=1) / np.linalg.norm(J[i + 1] - J[i]) - .06) / .14, 0, 1)[:, None]  # a bent knee stays on its side of the leg
        pole = unit(pole - way * (pole * way).sum(1, keepdims=True)) * (1 - sure) + unit(knee) * sure
        old = X[:, i + 2].copy()
        end = goal[side]
        if clip.get("ground"):
            w = soft(down[:, k].astype(float), 1.5, loop)[:, None]
            end = old * (1 - w) + end * w
        l1, l2 = np.linalg.norm(J[i + 1] - J[i]), np.linalg.norm(J[i + 2] - J[i + 1])
        mid, tip = _limb(G, X, i, k, X[:, i], end, l1, l2, pole)
        P = X.copy()
        P[:, i + 1], P[:, i + 2] = mid, tip
        _hinge(G, P, J, i, loop)
    # arms
    if room and V is not None:
        _arms(clip, J, V, J0, V0, G, G0, X0, root, s, loop)
        _clear(J, V, G, root, loop, clip.get("rounds", 5))
        if clip.get("seated"):
            _lay(J, V, G, root, loop)
        return _elbows(_steady(core.local(G), np.asarray(clip["L"], float), loop), J, root, loop), root
    return _elbows(core.local(G), J, root, loop), root


def _steady(L, L0, loop):
    """A nearly straight arm does not say where its elbow points, so making room for the body can flip it from one frame to the next. Spreads such jumps over some frames."""
    _, at, _ = core.bones()
    pace = lambda R: np.linalg.norm(core.vec(np.swapaxes(R[:-1], -1, -2) @ R[1:]), axis=-1)
    L, T = L.copy(), len(L)
    for side in SIDES:
        j = [at[f"{side}_{k}"] for k in ("shoulder", "arm", "elbow", "hand")]
        most = np.maximum(np.radians(13), 1.35 * pace(L0[:, j]) + np.radians(5))
        for r in range(5):
            bad = (pace(L[:, j]) > most).any(1)
            if not bad.any():
                break
            w = np.r_[bad, False].astype(float) + np.r_[False, bad]
            w = np.clip(soft(np.maximum(w > 0, 0).astype(float), 2.0, loop) * 2.2, 0, 1)[:, None, None, None]
            u, _, v = np.linalg.svd(soft(L[:, j].reshape(T, -1), 2.2 + .5 * r, loop).reshape(T, len(j), 3, 3))
            u[..., :, 2] *= np.linalg.det(u @ v)[..., None]
            L[:, j] = core.mix(L[:, j], u @ v, np.broadcast_to(w[..., 0, 0], (T, len(j))))
    return L


def _stance(J, V):
    from .. import poses

    r = poses.Rig.__new__(poses.Rig)
    r.J, r.V, r.u = J, V, 1.0
    r.at, r.up = poses._names()
    return r.stance()


def _arms(clip, J, V, J0, V0, G, G0, X0, root, s, loop):
    _, at, _ = core.bones()
    S0, S = _table(J0, V0), clip.setdefault("_skin", None) or surface(J, V)
    clip["_skin"] = S
    _, X = core.fk(J, core.local(G), root)
    arm = _len(J, "left_arm", "left_elbow", "left_hand") / _len(J0, "left_arm", "left_elbow", "left_hand")
    lay = np.clip(np.maximum(np.abs(dot(np.swapaxes(G0[:, at["hips"]], 1, 2), unit(X0[:, at["left_knee"]] - X0[:, at["left_leg"]]))[:, 1]) - .5, 0) / .3, 0, 1)
    goals = {}
    for side in SIDES:
        i = at[side + "_arm"]
        for j, thick, reach in ((i + 1, .050, .10), (i + 2, .036, .13), (at[side + "_hand_middle_1"], .026, .13)):
            u0, _, r0, _, b0 = _seen(S0, J0, G0, X0, X0[:, j])
            u, d, r, out, b = _seen(S, J, G, X, X[:, j])
            _, d0, *_ = _seen(S0, J0, G0, X0, X0[:, j])
            gap0 = np.maximum(r0 - _radius(S0, u0, d0), thick)
            gap = r - _radius(S, u, d)
            near = np.exp(-(np.maximum(gap0 - thick, 0) / reach) ** 2) * np.exp(-(b0 / .10) ** 2)
            near = near * np.where(u0 < (LEVELS - 1) / 5, lay, 1)  # below the hip joint the table only holds while the thighs hang down
            push = near * (gap0 - gap)
            push = np.where(push < 0, push * .6, push)
            goals[side, j - i if j < i + 3 else 3] = soft(push, 1.2, loop)[:, None] * out
        el = X[:, i + 1] + goals[side, 1]
        wr = X[:, i + 2] + np.where(np.linalg.norm(goals[side, 2], axis=1, keepdims=True) > np.linalg.norm(goals[side, 3], axis=1, keepdims=True), goals[side, 2], goals[side, 3])
        goals[side] = [el, wr]
    if clip.get("head"):  # a hand that belongs to the face: phone, cup, tears
        hd = at["head"]
        size = np.linalg.norm(J[hd] - J[at["neck"]]) / np.linalg.norm(J0[hd] - J0[at["neck"]])
        for side, w in clip["head"].items():
            h = at[side + "_hand"]
            p = X[:, hd] + dot(G[:, hd] @ np.swapaxes(G0[:, hd], 1, 2), X0[:, h] - X0[:, hd]) * size
            near = np.exp(-(np.maximum(np.linalg.norm(X0[:, h] - X0[:, hd], axis=1) - .22, 0) / .10) ** 2)[:, None] * w
            goals[side][1] = goals[side][1] * (1 - near) + p * near
    if clip.get("both"):  # both hands on one thing: the second hand keeps its place on it
        l, r = at["left_hand"], at["right_hand"]
        rel = X0[:, l] - X0[:, r]
        near = np.exp(-(np.maximum(np.linalg.norm(rel, axis=1) - .45, 0) / .12) ** 2)[:, None]
        m = (goals["left"][1] + goals["right"][1]) / 2
        goals["left"][1] = goals["left"][1] * (1 - near) + (m + rel / 2 * arm) * near
        goals["right"][1] = goals["right"][1] * (1 - near) + (m - rel / 2 * arm) * near
    for side in SIDES:
        i = at[side + "_arm"]
        l1, l2 = np.linalg.norm(J[i + 1] - J[i]), np.linalg.norm(J[i + 2] - J[i + 1])
        el, wr = goals[side]
        line = unit(wr - X[:, i])
        pole = el - X[:, i]
        pole = pole - line * (pole * line).sum(1, keepdims=True)
        old = X[:, i + 1] - X[:, i]
        hinge = dot(G[:, i], unit(J[i + 1] - (J[i] + J[i + 2]) / 2))  # where the elbow points when the arm is stretched
        pole = pole + hinge * np.exp(-(np.linalg.norm(pole, axis=1, keepdims=True) / .03) ** 2) * .03
        _limb(G, X, i, 0, X[:, i], wr, l1, l2, pole)


def _clear(J, V, G, root, loop, rounds, every=4, gap=.002):
    """Moves arms and fingers out of trunk, head and legs, measured on the real skin of every fourth frame. Changes G."""
    from scipy.spatial import cKDTree

    from .. import model, poses

    names, at, _ = core.bones()
    b, q = model.base(), poses._skin()
    T, ids = len(G), q["body"]
    ts = np.unique(np.r_[np.arange(0, T, every), T - 1])
    N0 = model.vertex_normals(V.astype(np.float32), b).astype(float)[ids]
    L = core.local(G)
    X = core.fk(J, L, root)[1]
    B, A = core.skin(V[ids], b.weights[ids], core.deform(J, L[ts], G[ts], X[ts]))
    N = core.unit(np.einsum("tnij,nj->tni", A, N0))
    trees = [(cKDTree(p), p, n) for p, n in zip(B, N)]
    for side in SIDES:
        i = at[side + "_arm"]
        pts, main = q["limb"][side], q["limb_joint"][side]
        l1, l2 = np.linalg.norm(J[i + 1] - J[i]), np.linalg.norm(J[i + 2] - J[i + 1])
        upper = main == i
        along = np.clip((V[pts] - J[i]) @ (J[i + 1] - J[i]) / l1 ** 2, 0, 1)
        lower = np.clip((V[pts] - J[i + 1]) @ (J[i + 2] - J[i + 1]) / l2 ** 2, 0, 1)
        share = np.where(upper, .7 * along, np.where(main == i + 1, .7 + .3 * lower, 1.0))  # how much of a push the wrist takes, the elbow takes the rest
        elbow = np.where(upper, along, np.where(main == i + 1, 1 - .6 * lower, .12))
        here = np.empty((len(ts), len(pts), 3))
        for _ in range(rounds):
            X = core.fk(J, core.local(G), root)[1]
            dw, de = np.zeros((len(ts), 3)), np.zeros((len(ts), 3))
            for m in np.unique(main):
                here[:, main == m] = X[ts, m][:, None] + (V[pts[main == m]] - J[m]) @ np.swapaxes(G[ts, m], 1, 2)
            for k, t in enumerate(ts):
                P = here[k]
                tree, skin, N = trees[k]
                d, j = tree.query(P, distance_upper_bound=.08)
                ok = np.isfinite(d)
                n = N[np.where(ok, j, 0)]
                bad = np.where(ok, gap - np.where(upper, .010, 0) - np.einsum("ni,ni->n", P - skin[np.where(ok, j, 0)], n), 0)
                bad = np.maximum(bad, 0)
                if bad.max() < .002:
                    continue
                w = bad ** 2
                for out, part in ((dw, share), (de, elbow)):
                    v = w * part
                    if v.sum() > 1e-9:
                        o = core.unit((v[:, None] * n).sum(0))
                        out[k] = o * min(float((bad * part).max()), .05)
            if max(np.abs(dw).max(), np.abs(de).max()) < .002:
                break
            f = np.arange(T)
            dw, de = (soft(np.stack([np.interp(f, ts, x[:, a]) for a in range(3)], 1), 1.5, loop) for x in (dw, de))
            el, wr = X[:, i + 1] + de * 1.35, X[:, i + 2] + dw * 1.25
            line = unit(wr - X[:, i])
            pole = el - X[:, i]
            pole = pole - line * (pole * line).sum(1, keepdims=True)
            hinge = dot(G[:, i], unit(J[i + 1] - (J[i] + J[i + 2]) / 2))
            pole = pole + hinge * np.exp(-(np.linalg.norm(pole, axis=1, keepdims=True) / .03) ** 2) * .03
            hand = G[:, i + 2:i + 23].copy()
            _limb(G, X, i, 0, X[:, i], wr, l1, l2, pole)
            G[:, i + 2:i + 23] = hand


def _lay(J, V, G, root, loop, every=3, near=.085):
    """Hands of somebody who sits lie on the middle of the thighs: what floats a few centimetres over them or half beside them comes down there. Changes G."""
    from scipy.spatial import cKDTree

    from .. import model, poses

    _, at, _ = core.bones()
    b, q, T = model.base(), poses._skin(), len(G)
    ids = q["body"]
    ids = ids[np.isin(b.deform_control[np.asarray(b.weights[ids].argmax(1)).ravel()], [at["left_leg"], at["right_leg"]])]
    ts, f = np.unique(np.r_[np.arange(0, T, every), T - 1]), np.arange(T)
    L = core.local(G)
    X = core.fk(J, L, root)[1]
    B, A = core.skin(V[ids], b.weights[ids], core.deform(J, L[ts], G[ts], X[ts]))
    N = unit(np.einsum("tnij,nj->tni", A, model.vertex_normals(V.astype(np.float32), b).astype(float)[ids]))
    for side in SIDES:
        i = at[side + "_arm"]
        pts, main = q["limb"][side], q["limb_joint"][side]
        pts, main = pts[main > i + 1], main[main > i + 1]
        down = np.zeros((len(ts), 3))
        for k, t in enumerate(ts):
            P = X[t, main] + np.einsum("nij,nj->ni", G[t, main], V[pts] - J[main])
            c, aside = P.mean(0), []
            for s in SIDES:
                a, e = X[t, at[s + "_leg"]], X[t, at[s + "_knee"]] - X[t, at[s + "_leg"]]
                o = a + e * np.clip((c - a) @ e / (e @ e), 0, 1.05) - c
                o = (o - e * (o @ e) / (e @ e)) * [1, 0, 1]
                aside.append(o)
            o = min(aside, key=np.linalg.norm)
            o = o * core.ease((.16 - np.linalg.norm(o)) / .05) * min(.9, .07 / max(np.linalg.norm(o), 1e-9))
            P = P + o
            d, j = cKDTree(B[k]).query(P)
            h = ((P - B[k][j]) * N[k][j]).sum(1)
            over = np.nonzero((d * d - h * h < .025 ** 2) & (h > 0))[0]
            if len(over) and h[over].min() < near:
                m = over[np.argsort(h[over])[:6]]
                g = h[m].mean()
                down[k] = (o - unit(N[k][j[m]].mean(0)) * (g - .002)) * core.ease((near - g) / .03)
        if np.abs(down).max() < .002:
            continue
        wr = X[:, i + 2] + soft(np.stack([np.interp(f, ts, down[:, a]) for a in range(3)], 1), 1.5, loop)
        line = unit(wr - X[:, i])
        pole = X[:, i + 1] - X[:, i]
        hand = G[:, i + 2:i + 23].copy()
        _limb(G, X, i, 0, X[:, i], wr, np.linalg.norm(J[i + 1] - J[i]), np.linalg.norm(J[i + 2] - J[i + 1]), pole - line * (pole * line).sum(1, keepdims=True))
        G[:, i + 2:i + 23] = hand


@functools.lru_cache(maxsize=1)
def _average():
    return surface(*core.template())


def _table(J0, V0):
    return _average()


# ---------------------------------------------------------------- lying, crawling, falling
def lowest(L, root, J, V, every=2):
    """Height of the lowest skin in every frame"""
    from .. import model, poses

    b = model.base()
    q = poses._skin()
    ids = np.concatenate([q["body"], q["limb"]["left"], q["limb"]["right"]])[::every]
    names, _, _ = core.bones()
    G, X = core.fk(J, L, root)
    return core.skin(np.asarray(V, float)[ids], b.weights[ids], core.deform(J, L, G, X))[0][..., 1].min(1)


def _rest_on_floor(L, root, clip, J, V, J0, V0, G0, X0, loop):
    if V is None:
        return root
    low0 = np.asarray(clip["low"], float) if clip.get("low") is not None else np.zeros(len(L))
    low = lowest(L, root, J, V)
    fix = np.where(low0 < .03, np.maximum(low0, 0) - low, np.maximum(-low, 0))
    return root + soft(fix, 1.5, loop)[:, None] * [0, 1, 0]
