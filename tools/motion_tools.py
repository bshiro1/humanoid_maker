"""Cutting, closing, blending, restyling and layering clips on the average body. Only used by tools/build_motion.py.

A clip here: dict(L (T, 64, 3, 3), root (T, 3), and hints). Times are seconds.
"""
from __future__ import annotations

import functools
import pathlib
import sys

import numpy as np

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "tools")]
import motion_sources as ms  # noqa: E402
import retarget as rt  # noqa: E402

from hm import poses  # noqa: E402
from hm.motion import adapt, core  # noqa: E402
from hm.motion.core import dot, soft, unit  # noqa: E402

SRC = ROOT.parent / "_sources"
FPS = core.FPS
NAMES, AT, UP = core.bones()
J0, V0 = core.template()
MAIN = [i for i, n in enumerate(NAMES) if "_hand_" not in n]
ARM = {s: [AT[f"{s}_{k}"] for k in ("shoulder", "arm", "elbow", "hand")] for s in ("left", "right")}
FING = {s: [i for i, n in enumerate(NAMES) if n.startswith(s + "_hand_")] for s in ("left", "right")}


# ---------------------------------------------------------------- sources
def _cal(take, frame, fingers):
    R, P = rt.level(take["R"][frame], take["P"][frame], take["names"])
    tip = None
    if not fingers:
        Y = R[0] @ take["R"][frame][0].T
        h = take["P"][frame][take["names"].index("hips")] * [1, 0, 1]
        tip = {k: Y @ (v[frame] - h) for k, v in take["tip"].items()}
    a = [take["names"].index(s + "_foot") for s in ("left", "right")]
    return rt.calibrate(P, R, take["names"], fingers, tip), {"left": P[a[0], 1], "right": P[a[1], 1]}


@functools.lru_cache(maxsize=2)
def _ual(k):
    u = ms.glb(SRC / f"quaternius-ual/glb/UAL{k}_Standard_RM.glb")
    return u, _cal(u["A_TPose"], 0, True)


@functools.lru_cache(maxsize=3)
def _actor(who):
    f = {"Female1": "Female1_A01_Stand", "Male1": "Male1_A1_Stand", "Male2": "Male2_A1_Stand"}[who]
    return _cal(ms.bvh(SRC / f"accad-mocap/bvh/{f}.bvh"), 20, False)


def _smooth(take, loop, s=.95):
    """These clips were keyed by hand with very hard changes from one frame to the next"""
    from scipy.ndimage import gaussian_filter1d

    n = len(take["R"]) - (1 if loop else 0)
    way = take["root"][-1] - take["root"][0]
    line = (np.arange(len(take["R"])) / (len(take["R"]) - 1))[:, None] * way
    f = lambda x: gaussian_filter1d(x, s, axis=0, mode="wrap" if loop else "nearest")
    q = f(core.quat(take["R"])[:n])
    # the last frame of a loop may sit on the other half of the sphere
    a = core.quat(take["R"])
    if loop:
        flip = np.where((a[0] * a[-1]).sum(-1, keepdims=True) < 0, -1, 1)
        three = np.concatenate([a[:-1] * flip, a[:-1], a[:-1] * flip])
        q = gaussian_filter1d(three, s, axis=0)[n:2 * n]
    P = f((take["P"] - line[:, None])[:n])
    if loop:
        q, P = np.concatenate([q, q[:1]]), np.concatenate([P, P[:1]])
    return take | {"R": core.mat(q / np.linalg.norm(q, axis=-1, keepdims=True)), "P": P + line[:, None]}


def ual(name):
    for k in (1, 2):
        u, (cal, low) = _ual(k)
        if name in u:
            c = rt.retarget(_smooth(u[name], name.endswith("_Loop")), cal, low)
            return c | {"src": "Quaternius Universal Animation Library " + ("2 " if k == 2 else "") + name}
    raise KeyError(name)


def acc(name, a=0.0, b=None, face="start"):
    """Seconds a to b of an ACCAD take. The person looks along +Z at the start, on average, or walks along +Z."""
    who = {"F": "Female1", "M": "Male1", "N": "Male2"}[name[0]]
    v = ms.bvh(SRC / f"accad-mocap/bvh/{who}{name[1:]}.bvh")
    at = {n: i for i, n in enumerate(v["names"])}
    low = {s: np.percentile(v["P"][:, at[s + "_foot"], 1], 3) for s in ("left", "right")}
    c = rt.retarget(v, _actor(who)[0], low)
    i, j = int(a * FPS), len(c["L"]) if b is None else int(b * FPS) + 1
    c = {"L": c["L"][i:j], "root": c["root"][i:j], "src": f"ACCAD {who}{name[1:]}"}
    return aim(c, face)


# ---------------------------------------------------------------- directions
def yaw_of(L):
    d = dot(L[:, 0], [0.0, 0, 1])
    return np.unwrap(np.arctan2(d[:, 0], d[:, 2]))


def turn(c, a):
    """Turns the whole clip about the vertical axis; `a` may change over time"""
    Y = rt._yaw(np.broadcast_to(np.asarray(a, float), (len(c["L"]),)))
    L = c["L"].copy()
    L[:, 0] = Y @ L[:, 0]
    hip = J0[0] * [1, 0, 1]
    r = c["root"] + hip
    r = dot(Y, r) if np.ndim(a) == 0 else r
    return c | {"L": L, "root": r - hip}


def aim(c, face="start"):
    y = yaw_of(c["L"])
    if face == "travel":
        d = c["root"][-1] - c["root"][0]
        a = np.arctan2(d[0], d[2])
    elif face == "chest":
        d = dot(core.fk(J0, c["L"], c["root"])[0][:, AT["head"]], [0.0, 0, 1])
        a = np.arctan2(d[:, 0].mean(), d[:, 2].mean())
    elif face == "mean":
        a = y.mean()
    else:
        a = y[:10].mean()
    c = turn(c, -a)
    return c | {"root": c["root"] - c["root"][0] * [1, 0, 1]}


# ---------------------------------------------------------------- loops and joints between clips
def distance(A, B):
    """How different poses are (degrees, weighted toward legs and hips)"""
    w = np.array([2.0 if i in (0, 1) or "leg" in NAMES[i] or "knee" in NAMES[i] else .5 if "hand" in NAMES[i] or "foot" in NAMES[i] else 1.0 for i in MAIN])
    a = np.linalg.norm(core.vec(np.swapaxes(A[..., MAIN, :, :], -1, -2) @ B[..., MAIN, :, :]), axis=-1)
    return np.degrees((a * w).sum(-1) / w.sum())


def cycle(c, shortest, longest, blend=.25, start=0.0, end=None, travel=True, way=0.0):
    """The best loop inside a take: two moments with the same pose and the same movement; the last `blend` seconds flow into the first pose."""
    L, r = c["L"], c["root"]
    n, k = len(L), max(int(blend * FPS), 2)
    e = n if end is None else int(end * FPS)
    best = (1e9, 0, 0)
    for a in range(max(k, int(start * FPS)), e - int(shortest * FPS)):
        b = np.arange(a + int(shortest * FPS), min(a + int(longest * FPS) + 1, e - 1))
        if not len(b) or a < 2:
            continue
        d = distance(L[a][None], L[b]) + distance(L[a - 2][None], L[b - 2]) + 60 * np.abs(r[a, 1] - r[b, 1])
        if way:
            d = d + 99 * (np.hypot(*(r[b] - r[a])[:, [0, 2]].T) < way)
        i = int(d.argmin())
        if d[i] < best[0]:
            best = (d[i], a, b[i])
    q, a, b = best
    y = yaw_of(L[[a, b]])
    bend = y[1] - y[0]
    out = {"L": L[a - k:b + 1], "root": r[a - k:b + 1]}
    if travel:  # nobody walks perfectly straight: take the curve out
        t = (np.arange(len(out["L"])) - k) / (b - a)
        Y = rt._yaw(-bend * t)
        d = np.diff(out["root"], axis=0, prepend=out["root"][:1])
        out["root"] = out["root"][0] + np.cumsum(dot(Y, d), 0)
        out["L"] = out["L"].copy()
        out["L"][:, 0] = Y @ out["L"][:, 0]
    L, r = out["L"], out["root"]
    m = b - a
    x = core.ease(np.arange(1, k + 1) / k)
    step = r[k + m] - r[k]
    step[1] = 0
    L, r = L.copy(), r.copy()
    L[m + 1:m + k + 1] = core.mix(L[m + 1:m + k + 1], L[1:k + 1], np.repeat(x[:, None], L.shape[1], 1))
    r[m + 1:m + k + 1] = r[m + 1:m + k + 1] * (1 - x[:, None]) + (r[1:k + 1] + step) * x[:, None]
    L, r = L[k:], r[k:]
    L[-1] = L[0]
    r[-1] = r[0] + step
    c = c | {"L": L, "root": r - r[0] * [1, 0, 1], "loop": True}
    c["fit"] = round(float(q), 1)
    if travel:
        d = c["root"][-1]
        a = np.arctan2(d[0], d[2])
        a = a - np.round(a / (np.pi / 2)) * np.pi / 2  # forward, back or sideways
        c = turn(c, -a)
        c["root"] = c["root"] - c["root"][0] * [1, 0, 1]
    return c


def back_and_forth(c):
    """A loop out of a short quiet take: there and back again, eased"""
    n = len(c["L"])
    t = (1 - np.cos(np.linspace(0, 2 * np.pi, 2 * n - 1))) / 2 * (n - 1)
    return at_times(c, t) | {"loop": True}


def at_times(c, t):
    i = np.clip(np.floor(t).astype(int), 0, len(c["L"]) - 2)
    f = t - i
    L = core.mix(c["L"][i], c["L"][i + 1], np.repeat(f[:, None], c["L"].shape[1], 1))
    r = c["root"][i] * (1 - f[:, None]) + c["root"][i + 1] * f[:, None]
    return c | {"L": L, "root": r}


def tempo(c, k):
    """k > 1: slower"""
    n = max(int(round((len(c["L"]) - 1) * k)), 2)
    return at_times(c, np.linspace(0, len(c["L"]) - 1, n + 1))


def part(c, a, b=None):
    j = None if b is None else int(b * FPS) + 1
    i = int(a * FPS)
    r = c["root"][i:j]
    return c | {"L": c["L"][i:j], "root": r - r[0] * [1, 0, 1], "loop": False}


def join(*clips, blend=.2):
    """One after the other, flowing into each other"""
    out = clips[0]
    k = int(blend * FPS)
    for c in clips[1:]:
        L, r = c["L"], c["root"] + (out["root"][-1] - c["root"][0]) * [1, 0, 1]
        x = core.ease(np.linspace(1, 0, k + 1))[1:]
        n = min(k, len(L) - 1)
        L, r = L.copy(), r.copy()
        held = np.repeat(out["L"][-1:], n, 0)
        L[:n] = core.mix(L[:n], held, np.repeat(x[:n, None], L.shape[1], 1))
        r[:n] = r[:n] * (1 - x[:n, None]) + out["root"][-1] * x[:n, None]
        out = out | {"L": np.concatenate([out["L"], L[1:]]), "root": np.concatenate([out["root"], r[1:]])}
    return out


def settle_in(c, start=None, end=None, a=.25, b=.35):
    """Begins and ends in the poses of other clips (their first frame), so that clips chain"""
    L, r = c["L"].copy(), c["root"].copy()
    for ref, k, first in ((start, int(a * FPS), True), (end, int(b * FPS), False)):
        if ref is None:
            continue
        x = core.ease(np.linspace(1, 0, k + 1))
        s = slice(0, k + 1) if first else slice(len(L) - k - 1, None)
        x = x if first else x[::-1]
        L[s] = core.mix(L[s], np.repeat(ref["L"][:1], k + 1, 0), np.repeat(x[:, None], L.shape[1], 1))
        r[s, 1] = r[s, 1] * (1 - x) + ref["root"][0, 1] * x
    return c | {"L": L, "root": r}


# ---------------------------------------------------------------- style
def deg(pitch=0, yaw=0, roll=0):
    return poses._turn(pitch, yaw, roll)


def style(c, swing=1.0, legs=1.0, bob=1.0, reach=None, **turns):
    """swing/legs: how far arms and legs move around their middle position. turns: joint = (pitch, yaw, roll) degrees added all the time."""
    L = c["L"].copy()

    def scale(i, k):
        m = L[:, i]
        mid = m[0]
        for _ in range(4):
            mid = mid @ core.rot(core.vec(mid.T @ m).mean(0))
        L[:, i] = mid @ core.rot(core.vec(mid.T @ m) * k)

    for s in ("left", "right"):
        if swing != 1:
            for n in ("arm", "elbow"):
                scale(AT[f"{s}_{n}"], swing)
        if legs != 1:
            for n in ("leg", "knee", "foot"):
                scale(AT[f"{s}_{n}"], legs)
    for n, a in turns.items():
        L[:, AT[n]] = L[:, AT[n]] @ deg(*a) if n != "hips" else deg(*a) @ L[:, AT[n]]
    r = c["root"].copy()
    r[:, 1] = r[:, 1].mean() + (r[:, 1] - r[:, 1].mean()) * bob
    r[:, [0, 2]] *= legs
    return c | {"L": L, "root": r}


def fingers(c, left="relaxed", right="relaxed", seed=1):
    """Hand shapes with a little life"""
    L = c["L"].copy()
    T = len(L)
    rng = np.random.default_rng(seed)
    r = poses.Rig(J0, V0)
    t = np.arange(T) / max(T - 1, 1)
    for s, shape in (("left", left), ("right", right)):
        if shape is None:
            continue
        r.hand(s, shape)
        wave = {}
        for i in FING[s]:
            R = r.rot.get(NAMES[i])
            if R is None:
                L[:, i] = np.eye(3)
                continue
            f = NAMES[i].split("_")[2]
            if f not in wave:
                n = max(1, round(T / FPS / 3.5))
                wave[f] = .10 * np.sin(2 * np.pi * (n * t + rng.random())) * (1 if shape in ("relaxed", "open", "limp") else .25)
            v = core.vec(np.asarray(R, float))
            L[:, i] = core.rot(v[None] * (1 + wave[f])[:, None])
    return c | {"L": L}


# ---------------------------------------------------------------- hand-made movement
def pose_clip(name, frames=2):
    """A still of a ready-made pose of hm.poses on the average body"""
    p = poses.pose({"pose.name": name, "pose.variation": 0.0}, J0, V0)
    L = np.tile(np.eye(3), (len(NAMES), 1, 1))
    for j, R in p.items():
        L[AT[j]] = poses._mat(R)
    L[AT["left_eye"]] = L[AT["right_eye"]] = np.eye(3)
    return {"L": np.repeat(L[None], frames, 0), "root": np.repeat(np.array([p.root], float), frames, 0), "src": "self-made"}


def alive(still, breath, amount=1.0, joints=("spine_1", "spine_2", "spine_3", "neck", "head", "left_shoulder", "right_shoulder", "left_arm", "right_arm"), hips=.6):
    """Gives a still the small movements of a living person taken from a quiet standing loop"""
    T = len(breath["L"])
    L = np.repeat(still["L"][:1], T, 0)
    for n in joints:
        i = AT[n]
        m = breath["L"][:, i]
        L[:, i] = L[:, i] @ core.rot(core.vec(m[0].T @ m) * amount * (.5 if "arm" in n else 1))
    i = 0
    m = breath["L"][:, 0]
    L[:, 0] = L[:, 0] @ core.rot(core.vec(m[0].T @ m) * amount * hips)
    r = still["root"][:1] + (breath["root"] - breath["root"][:1]) * [hips, 0, hips] * amount
    out = still | {"L": L, "root": r, "loop": True, "src": still["src"] + " on " + breath["src"]}
    return restep(out, {"L": np.repeat(still["L"][:1], T, 0), "root": np.repeat(still["root"][:1], T, 0)}) if hips else out


def keyed(base, keys, only=None, hold=None):
    """Lays hand-made key poses over a clip. keys: [(seconds, function(rig) or None)]: the function moves joints of a poses.Rig that already stands like the clip
    at that moment; None gives the body back to the clip. only: names of joints that may change."""
    L, r = base["L"].copy(), base["root"].copy()
    T = len(L)
    got = []
    for t, fn in keys:
        i = min(int(round(t * FPS)), T - 1)
        if fn is None:
            got.append((i, None, None))
            continue
        q = poses.Rig(J0, V0)
        q.rot = {n: L[i, k].copy() for n, k in AT.items()}
        q.root = r[i].copy()
        before = {n: v.copy() for n, v in q.rot.items()}
        fn(q)
        new = {n: poses._mat(v) for n, v in q.rot.items() if np.abs(poses._mat(v) - before[n]).max() > 1e-6 and (only is None or n in only)}
        got.append((i, new, q.root - r[i]))
    used = sorted({n for _, k, _ in got if k for n in k})
    out, move = L.copy(), np.zeros((T, 3))
    for (i0, a, ra), (i1, b, rb) in zip(got, got[1:]):
        if i1 <= i0:
            continue
        t = np.arange(i0, i1 + 1)
        x = core.ease((t - i0) / (i1 - i0))
        for n in used:
            k = AT[n]
            A = np.repeat(a[n][None], len(t), 0) if a and n in a else L[t, k]
            B = np.repeat(b[n][None], len(t), 0) if b and n in b else L[t, k]
            out[t, k] = core.mix(A, B, x)
        move[t] = (0 if ra is None else ra) * (1 - x[:, None]) + (0 if rb is None else rb) * x[:, None]
    return base | {"L": out, "root": r + move, "src": "self-made on " + base["src"].replace("self-made on ", "")}


def wiggle(c, joint, axis, amount, hz, phase=0.0, a=0.0, b=None, lag=.12):
    """A swinging joint (degrees) between two moments"""
    T = len(c["L"])
    t = np.arange(T) / FPS
    b = T / FPS if b is None else b
    w = core.ease((t - a) / lag) * core.ease((b - t) / lag)
    if c.get("loop") and a == 0 and b >= (T - 1) / FPS:
        w = np.ones(T)
        hz = max(1, round(hz * (T - 1) / FPS)) / ((T - 1) / FPS)
    v = np.radians(amount) * w * np.sin(2 * np.pi * (hz * (t - a) + phase))
    L = c["L"].copy()
    L[:, AT[joint]] = L[:, AT[joint]] @ core.rot(v[:, None] * np.asarray(axis, float))
    return c | {"L": L}


# ---------------------------------------------------------------- feet
def contacts_of(c):
    k = c.get("loop")
    if not k:
        return rt.contacts(c, fast=_fast(c))
    n = len(c["L"]) - 1
    step = c["root"][-1] - c["root"][0]
    three = {"L": np.concatenate([c["L"][:-1]] * 3), "root": np.concatenate([c["root"][:-1] + step * i for i in (-1, 0, 1)])}
    d = rt.contacts(three, fast=_fast(c))[n:2 * n]
    return np.concatenate([d, d[:1]])


def _fast(c):
    """Runners' feet are never quite still in a take"""
    v = np.linalg.norm((c["root"][-1] - c["root"][0])[[0, 2]]) / max(len(c["L"]) - 1, 1) * FPS
    return float(np.clip(.32 + .28 * max(v - 1.2, 0), .32, 1.6))


def feet_on(c, plan, pole=None):
    """Legs that carry the hips from given ankles. plan: {side: (ankle places (T, 3), world turns of the foot (T, 3, 3))}"""
    G, X = core.fk(J0, c["L"], c["root"])
    for s, k in (("left", 1.0), ("right", -1.0)):
        P, R = plan[s]
        i = AT[s + "_leg"]
        g = np.concatenate([dot(G[:, 0], [k * .12, 0, 1.0])]) if pole is None else np.repeat([[k * pole[0], pole[1], pole[2]]], len(P), 0)
        g = g if pole is not None else unit(g + unit(dot(R, [0.0, 0, 1]) * [1, 0, 1]) * .7)
        H, K, A = J0[i], J0[i + 1], J0[i + 2]
        mid, end = core.two_bones(X[:, i], P, np.linalg.norm(K - H), np.linalg.norm(A - K), unit(g + [0, .8, 0]))  # the knees of somebody who sits are in front and up
        # thigh and shin with the hinge of the knee square to the bend
        x, y = unit(mid - X[:, i]), unit(end - mid)
        h, bent = np.cross(np.broadcast_to(g, x.shape), x), np.cross(x, y)
        w = core.ease((np.linalg.norm(bent, axis=1, keepdims=True) - .1) / .2)  # a bent knee says itself where its front is: the thigh of somebody who sits points where the pole points
        h = unit(h) * (1 - w) + unit(bent) * w
        f = lambda d, h: np.stack([d, unit(h - d * (h * d).sum(1, keepdims=True)), np.cross(d, unit(h - d * (h * d).sum(1, keepdims=True)))], 2)
        h0 = np.cross([0, 0, 1.0], unit(K - H))
        G[:, i] = f(x, h) @ np.swapaxes(f(unit(K - H)[None], h0[None]), 1, 2)
        G[:, i + 1] = f(y, h) @ np.swapaxes(f(unit(A - K)[None], h0[None]), 1, 2)
        G[:, i + 2] = R
        if c.get("toes") is None:
            G[:, i + 3] = G[:, i + 2]
    return c | {"L": core.local(G)}


def restep(c, like, move=(0, 0, 0)):
    """The hips of `c` have moved: legs reach for the feet of the clip `like` again"""
    G, X = core.fk(J0, like["L"], like["root"])
    c = c | {"root": c["root"] + np.asarray(move, float)}
    g = core.fk(J0, c["L"], c["root"])[0]
    out, x = core.fk(J0, c["L"], c["root"])
    for s in ("left", "right"):
        i = AT[s + "_leg"]
        l1, l2 = np.linalg.norm(J0[i + 1] - J0[i]), np.linalg.norm(J0[i + 2] - J0[i + 1])
        adapt._limb(out, x, i, 0, x[:, i], X[:, i + 2], l1, l2, unit(dot(G[:, i], [0.0, 0, 1]) + dot(G[:, i + 2], [0.0, 0, 1])))
        out[:, i + 2], out[:, i + 3] = G[:, i + 2], G[:, i + 3]
    return c | {"L": core.local(out)}


def lower(c, by, pitch=0.0):
    """Bends the knees: hips lower, feet where they were"""
    L = c["L"].copy()
    L[:, 0] = deg(pitch) @ L[:, 0]
    return restep(c | {"L": L}, c, (0, -by, -np.radians(pitch) * .05))
