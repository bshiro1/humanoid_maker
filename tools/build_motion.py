"""Builds data/motion/clips.npz: python tools/build_motion.py [words from clip names]   (needs ../_sources/quaternius-ual and ../_sources/accad-mocap)

Every clip is one small function; `@clip(id, label, group, words, ...)` lists it. With words only those clips are made anew, the others are kept.
"""
from __future__ import annotations

import functools
import io
import json
import os
import sys
import traceback

import numpy as np
from motion_tools import (AT, FPS, J0, NAMES, ROOT, V0, acc, adapt, aim, alive, at_times, back_and_forth, contacts_of, core, cycle, deg, dot, feet_on, fingers, join, keyed, lower,
                          part, pose_clip, poses, restep, rt, settle_in, soft, style, tempo, turn, ual, unit, wiggle)

OUT = ROOT / "data" / "motion" / "clips.npz"
CLIPS = {}


def clip(id, label, group, words="", **hints):
    def wrap(fn):
        CLIPS[id] = dict(fn=fn, label=label, group=group, words=words, hints=hints)
        return fn
    return wrap


@functools.lru_cache(maxsize=None)
def base(name):
    """Clips that others are made from"""
    if name == "man":
        return fingers(cycle(acc("M_A2_Sway"), 4.5, 7.5, 1.0, travel=False), seed=2)
    if name == "woman":
        return fingers(cycle(acc("F_A02_Sway"), 4, 8, 1.0, travel=False), seed=3)
    if name == "walk":
        return fingers(cycle(acc("M_B3_Walk", face="travel"), .9, 1.4), seed=4)
    if name == "walk_f":
        return fingers(cycle(acc("F_B03_Walk1", face="travel"), .9, 1.35), seed=5)
    if name == "guard":
        return fingers(cycle(acc("N_E8_Bounce", face="chest"), .8, 2.5, .3, travel=False), "fist", "fist", seed=6)
    raise KeyError(name)


def quiet(n=None):
    return base("man")


def arms(r, right=None, left=None, shape_r=None, shape_l=None, of="chest", **kw):
    """Key pose helper: wrist, elbow direction, fingers, palm for one or both arms"""
    for s, a, h in (("right", right, shape_r), ("left", left, shape_l)):
        if h:
            r.hand(s, h)
        if a:
            r.reach(s, *a, of=of, **kw)


# ================================================================ standing
@clip("idle", "Standing, breathing", "idle", "idle stand wait breathe default neutral")
def _():
    return base("man")


@clip("idle_woman", "Standing, weight on one leg", "idle", "idle stand wait female relaxed shift weight")
def _():
    return base("woman")


@clip("idle_look", "Looking around", "idle", "idle look around search curious bored")
def _():
    return fingers(cycle(acc("F_A04_Look"), 7, 13, .8, travel=False), seed=8)


@clip("idle_arms_crossed", "Standing with crossed arms", "idle", "idle arms crossed fold wait guard bouncer stern", both=False)
def _():
    return alive(pose_clip("arms_crossed"), base("man"), .8, joints=("spine_1", "spine_2", "spine_3", "neck", "head"))


@clip("idle_hands_on_hips", "Hands on hips", "idle", "idle hands on hips impatient bossy")
def _():
    return alive(pose_clip("hands_on_hips"), base("woman"), .7, joints=("spine_1", "spine_2", "spine_3", "neck", "head"))


@clip("listen", "Listening and nodding", "talk", "listen nod attentive conversation")
def _():
    c = base("woman")
    c = wiggle(c, "head", (1, 0, 0), 5, 1.6, 0, .7, 2.2)
    c = wiggle(c, "head", (1, 0, 0), 3.5, 1.5, 0, 3.4, 4.6) if len(c["L"]) > 4.8 * FPS else c
    return style(c, head=(2, 3, 5), neck=(1, 2, 2)) | {"loop": True}


for _i, (_a, _b, _w) in enumerate(((16.5, 25.0, "explain"), (24.5, 33.6, "describe big story"), (33.0, 41.0, "shrug doubt question")), 1):
    @clip(f"talk_{_i}", f"Talking with the hands {_i}", "talk", "talk speak gesture conversation dialogue " + _w, mood="friendly")
    def _(a=_a, b=_b, i=_i):
        return fingers(cycle(acc("F_D3_ConversationGestures", a, b), 4, 8, .6, travel=False), "open" if i == 2 else "relaxed", "relaxed", seed=10 + i)


@clip("talk_calm", "Talking calmly, hands in front", "talk", "talk speak calm teacher salesman present explain", mood="friendly")
def _():
    b = base("man")
    A = lambda x, y, z, p=.3: ((x, y, z), (.8, -1, -.2), (-.35, .30, .85), (-p, .75, -.3))
    k = [(0, lambda r: arms(r, A(.13, -.13, .27), A(.13, -.15, .26))), (.7, lambda r: arms(r, A(.20, -.05, .33, .1), A(.15, -.12, .27))), (1.5, lambda r: arms(r, A(.14, -.12, .28), A(.21, -.06, .32, .1))),
         (2.2, lambda r: arms(r, A(.24, -.04, .31, 0), A(.24, -.05, .31, 0))), (3.1, lambda r: arms(r, A(.12, -.12, .28), A(.12, -.13, .27)))]
    end = (len(b["L"]) - 1) / FPS
    k = [x for x in k if x[0] < end - .6] + [(end, k[0][1])]
    c = keyed(b, k)
    return wiggle(wiggle(c, "head", (.8, .5, 0), 3, .9), "spine_3", (0, 1, 0), 2, .5)


# ================================================================ gestures
@clip("wave", "Waving", "gesture", "wave hello hi greet goodbye", mood="friendly")
def _():
    b = base("man")
    up = lambda x: lambda r: (r.hand("right", "open", .8, .35), r.reach("right", (.30 + x, .30, .19), (.75, -1, -.2), (.05 + x * 3.2, 1, .05), (-.10, 0, 1)))
    c = keyed(part(b, 0, 3.0), [(0, None), (.55, up(.03)), (.80, up(-.05)), (1.05, up(.06)), (1.30, up(-.05)), (1.55, up(.06)), (1.80, up(-.04)), (2.05, up(.03)), (2.75, None)])
    return style(c, head=(0, 0, 3))


@clip("nod", "Nodding yes", "gesture", "nod yes agree approve", mood="content")
def _():
    c = part(base("man"), 0, 1.7)
    c = wiggle(c, "head", (1, 0, 0), 9, 1.9, 0, .2, 1.5)
    return wiggle(c, "neck", (1, 0, 0), 5, 1.9, -.04, .2, 1.5)


@clip("shake_head", "Shaking the head, no", "gesture", "shake head no refuse deny disagree", mood="stern")
def _():
    c = part(base("man"), 0, 1.9)
    c = wiggle(c, "head", (0, 1, 0), 15, 1.6, 0, .15, 1.75)
    return wiggle(c, "neck", (0, 1, 0), 8, 1.6, -.04, .15, 1.75)


@clip("shrug", "Shrugging", "gesture", "shrug dont know whatever unsure", mood="confused")
def _():
    def up(r):
        for s in ("left", "right"):
            r._shrug[s] = 16
            r.hand(s, "open", .7)
            r.reach(s, (.27, -.08, .20), (.5, -1, -.4), (.55, .15, .8), (.15, 1, -.1))
    c = keyed(part(base("man"), 0, 1.9), [(0, None), (.45, up), (1.05, up), (1.75, None)])
    return keyed(c, [(0, None), (.45, lambda r: r.set("head", r.rot["head"] @ deg(-3, 0, 9))), (1.05, lambda r: r.set("head", r.rot["head"] @ deg(-2, 0, 9))), (1.75, None)])


@clip("point", "Pointing ahead", "gesture", "point there direction show command", events={"hit": .5}, mood="focused")
def _():
    f = lambda z: lambda r: (r.hand("right", "point"), r.reach("right", (.07, .17, z), (.7, -1, -.1), (-.02, .03, 1), (-.35, -1, 0), of="stage"))
    back = lambda r: (r.hand("right", "point", .8), r.reach("right", (.17, .02, .22), (.6, -1, -.4), (-.05, .35, .9), (-.5, -.8, 0)))
    c = keyed(part(base("man"), 0, 2.1), [(0, None), (.28, back), (.5, f(.54)), (1.45, f(.52)), (2.0, None)])
    return c


@clip("clap", "Clapping", "gesture", "clap applause applaud bravo", mood="happy", both=True)
def _():
    b = part(base("man"), 0, 2.4)
    def at(gap):
        def f(r):
            for s, z in (("right", .015), ("left", -.01)):
                r.hand(s, "flat", .9)
                r.reach(s, (.030 + gap, -.02 + z, .30), (.9, -.9, -.2), (-.10 - gap, .62, .72), (-1, .05 * (1 if s == "right" else -1), -.1), free=True)
        return f
    k, t = [], 0.0
    while t < 2.39:
        k += [(t, at(.105)), (t + .2, at(.0))]
        t += .4
    c = keyed(b, k + [(2.4, at(.105))])
    c["L"][-1], c["root"][-1] = c["L"][0], c["root"][0]
    n = len(c["L"])
    return c | {"L": _closed(c["L"], 8), "root": np.repeat(c["root"][:1], n, 0), "loop": True}


def _closed(L, k):
    """Lets the last k frames flow into the first one"""
    x = core.ease(np.linspace(0, 1, k + 1))
    out = L.copy()
    legs = [i for i in range(64)]
    out[-k - 1:, legs] = core.mix(L[-k - 1:, legs], np.repeat(L[:1, legs], k + 1, 0), np.repeat(x[:, None], len(legs), 1))
    return out


@clip("cheer", "Cheering", "gesture", "cheer celebrate victory win hooray happy", mood="laughing")
def _():
    return fingers(cycle(acc("N_D9_Victory1", 1.6, 6.5, "mean"), 1.2, 4.0, .4, travel=False) | {"loop": True}, "fist", "fist")


@clip("taunt", "Come on then", "fight", "taunt provoke challenge fight arms wide", mood="angry")
def _():
    return fingers(acc("N_D12_ReadyToTaunt1ToReady", .3, 4.0, "chest"), "loose_fist", "loose_fist")


@clip("laugh", "Laughing", "gesture", "laugh lol funny giggle", mood="laughing")
def _():
    c = part(base("man"), 0, 3.0)
    n = len(c["L"])
    t = np.arange(n) / FPS
    w = core.ease(t / .4) * core.ease((3.0 - t) / .6)
    L = c["L"].copy()
    ha = w * np.maximum(np.sin(2 * np.pi * 4.6 * t), -.3) * (1 - .45 * np.sin(2 * np.pi * .75 * t))
    for j, a, s in (("spine_2", 2.2, 5), ("spine_3", 3.0, 5), ("neck", -2.0, -7), ("head", -2.6, -9)):
        L[:, AT[j]] = L[:, AT[j]] @ core.rot(np.radians((ha * a + w * s * (1 - .6 * np.clip(np.sin(2 * np.pi * .33 * t), 0, 1)))[:, None]) * np.array([1.0, 0, 0]))
    for s, k in (("left", 1), ("right", -1)):
        L[:, AT[s + "_shoulder"]] = L[:, AT[s + "_shoulder"]] @ core.rot(np.radians((ha * 3.5 + w * 4)[:, None]) * np.array([0, 0, k]))
    c = c | {"L": L}
    return keyed(c, [(0, None), (.6, lambda r: r.touch("right", "belly", (-1, .15, .25), (1, -.5, -.2))), (2.2, lambda r: r.touch("right", "belly", (-1, .15, .25), (1, -.5, -.2))), (2.95, None)])


@clip("cry", "Crying into the hands", "gesture", "cry weep sad sob mourn grief", mood="crying", head={"left": 1.0, "right": 1.0})
def _():
    b = style(base("man"), spine_1=(4, 0, 0), spine_2=(8, 0, 0), spine_3=(9, 0, 0), neck=(12, 0, 0), head=(13, 0, 0))
    def f(r):
        for s in ("left", "right"):
            r.hand(s, "cup", .7)
            r.reach(s, (.050, -.045, .150), (.6, -1, .15), (-.10, 1, -.12), (0, .1, -1), of="head", free=True)
    n = (len(b["L"]) - 1) / FPS
    c = keyed(b, [(0, f), (n, f)])
    for j, a in (("spine_3", 1.7), ("head", 1.4), ("left_shoulder", 0), ("spine_2", 1.0)):
        c = wiggle(c, j, (1, 0, 0), a, 2.6)
    return c


@clip("bow", "Bowing", "gesture", "bow polite greet respect thanks japanese", mood="content")
def _():
    def f(r):
        r.set("hips", r.rot["hips"] @ deg(24))
        r.root[2] -= .07
        r.root[1] -= .012
        for j, a in (("spine_1", 6), ("spine_2", 7), ("spine_3", 6), ("neck", 6), ("head", 4)):
            r.set(j, r.rot[j] @ deg(a))
        for s in ("left", "right"):
            r.hand(s, "flat", .8)
            P = r.world(s + "_leg")[1]
            K = r.world(s + "_knee")[1]
            k = 1 if s == "left" else -1
            r.arm(s, P * .5 + K * .5 + np.array([k * .075, .03, .055]), (k * .6, .2, -1), (0, -1, .15), (-k, 0, -.3))
    c = part(base("man"), 0, 2.6)
    return restep(keyed(c, [(0, None), (.8, f), (1.45, f), (2.4, None)]), c)


@clip("salute", "Military salute", "gesture", "salute military soldier respect", mood="stern")
def _():
    a = pose_clip("salute")
    c = part(base("man"), 0, 2.3)
    up = lambda r: [r.set(n, a["L"][0, AT[n]]) for n in NAMES if n.startswith("right_") and any(k in n for k in ("shoulder", "arm", "elbow", "hand"))]
    return keyed(c, [(0, None), (.5, up), (1.5, up), (2.2, None)])


@clip("think", "Thinking, hand on the chin", "gesture", "think ponder wonder chin idea", mood="thoughtful", head={"right": .7})
def _():
    return alive(pose_clip("thinking"), base("woman"), .8, joints=("spine_1", "spine_2", "spine_3"))


@clip("check_watch", "Looking at the watch", "gesture", "watch time late impatient hurry", mood="bored")
def _():
    f = lambda r: (r.hand("left", "loose_fist", .8), r.reach("left", (.02, .02, .27), (1, -.45, -.1), (-1, .12, .12), (0, -.75, .6)), r.set("neck", r.rot["neck"] @ deg(9, 5)), r.set("head", r.rot["head"] @ deg(13, 6)))
    return keyed(part(base("man"), 0, 2.4), [(0, None), (.55, f), (1.6, f), (2.3, None)])


@clip("stretch", "Stretching", "idle", "stretch yawn wake tired morning", mood="tired")
def _():
    c = acc("F_D2_Wait", 25.4, 29.6)
    return fingers(settle_in(c, base("man"), base("man"), .35, .5), "loose_fist", "loose_fist")


# ================================================================ walking and running
@clip("walk", "Walking", "move", "walk normal stroll forward")
def _():
    return base("walk")


@clip("walk_woman", "Walking, female", "move", "walk female woman hips feminine")
def _():
    return base("walk_f")


@clip("walk_tired", "Walking, tired", "move", "walk tired exhausted slow sad heavy", mood="tired")
def _():
    return tempo(style(base("walk"), swing=.5, legs=.78, bob=.9, spine_1=(5, 0, 0), spine_2=(7, 0, 0), spine_3=(8, 0, 0), neck=(10, 0, 0), head=(5, 0, 0), left_shoulder=(0, -7, -4), right_shoulder=(0, 7, 4)), 1.38)


@clip("walk_confident", "Walking, confident", "move", "walk confident proud strut swagger hero boss", mood="confident")
def _():
    c = style(base("walk"), swing=1.4, legs=1.06, spine_1=(-2, 0, 0), spine_2=(-3, 0, 0), spine_3=(-4, 0, 0), neck=(1, 0, 0), head=(3, 0, 0), left_shoulder=(0, 6, 1), right_shoulder=(0, -6, -1))
    n = (len(c["L"]) - 1) / FPS
    return wiggle(wiggle(c, "spine_3", (0, 1, 0), 5, 1 / n, .1), "spine_1", (0, 0, 1), 3, 1 / n, .3)


@clip("walk_sneak", "Sneaking", "move", "sneak stealth creep quiet thief tiptoe", mood="focused")
def _():
    c = lower(style(base("walk"), swing=.35, legs=.8, bob=.5, spine_1=(6, 0, 0), spine_2=(8, 0, 0), spine_3=(5, 0, 0), neck=(-6, 0, 0), head=(-9, 0, 0)), .125, pitch=9)
    fore, rear = ((.13, -.13, .27), (.5, -1, -.45), (-.25, .10, 1), (-.75, -.65, 0)), ((.20, -.30, .02), (.35, -.4, -1), (-.10, -.55, .8), (-.9, -.2, -.2))  # the hand opposite to the front foot feels ahead, the other one stays at the hip
    X = core.fk(J0, c["L"], c["root"])[1]
    n = (len(c["L"]) - 1) / FPS
    left = X[0, AT["left_foot"], 2] > X[0, AT["right_foot"], 2]
    a, b = lambda r: arms(r, fore, rear, "relaxed", "loose_fist"), lambda r: arms(r, rear, fore, "loose_fist", "relaxed")
    return tempo(keyed(c, [(0, a if left else b), (n / 2, b if left else a), (n, a if left else b)]), 1.55)


@clip("walk_injured", "Limping, hand on the side", "move", "walk limp injured hurt wounded pain", mood="pain")
def _():
    c = style(base("walk"), swing=.5, legs=.68, bob=.6, spine_1=(5, 0, -4), spine_2=(7, 0, -5), spine_3=(5, 0, -2), neck=(4, 0, 4), head=(0, 0, 4))
    d = contacts_of(c)[:, 1].astype(float)
    w = soft(d, 2.5, True)  # weight on the bad right leg: quick, stiff, the trunk tips over it
    L = c["L"].copy()
    k = AT["right_knee"]
    L[:, k] = core.rot(core.vec(L[:, k]) * .45)
    for j, a in (("spine_1", 5), ("spine_2", 5)):
        L[:, AT[j]] = L[:, AT[j]] @ core.rot(np.radians(w * a)[:, None] * np.array([.5, 0, 1.0]))
    c = c | {"L": L}
    c["root"] = c["root"] - (w * .028)[:, None] * [0, 1, 0]
    t = np.linspace(0, 1, len(L))
    n = len(L) - 1
    speed = 1 + .45 * (soft(d, 2, True) - d.mean())  # shorter on the bad leg
    x = np.concatenate([[0], np.cumsum(speed[:-1])])
    c = at_times(c, np.interp(np.linspace(0, x[-1], int(n * 1.45) + 1), x, np.arange(n + 1)))
    n = (len(c["L"]) - 1) / FPS
    f = lambda r: r.touch("right", "waist", (-.75, -.15, .65), (1, -.3, -.5))
    return keyed(c, [(0, f), (n, f)])


@clip("walk_drunk", "Staggering", "move", "walk drunk stagger dizzy sway", mood="drunk")
def _():
    a, b = base("walk"), tempo(base("walk"), 1.3)
    c = join(a, b, tempo(a, 1.12), b, blend=.12)
    c = style(c, swing=.8, legs=.85, spine_1=(3, 0, 0), neck=(6, 0, 0)) | {"loop": True}
    T = (len(c["L"]) - 1) / FPS
    for j, ax, am, h, p in (("spine_1", (.3, 0, 1), 7, 1, 0), ("spine_2", (0, 1, .4), 7, 2, .2), ("neck", (.6, 0, 1), 8, 2, .4), ("head", (1, .5, .6), 7, 1, .7), ("left_arm", (0, 0, 1), 9, 1, .3), ("right_arm", (0, 0, 1), 9, 2, .1)):
        c = wiggle(c, j, ax, am, h / T, p)
    t = np.linspace(0, 2 * np.pi, len(c["L"]))
    c["root"] = c["root"] + np.stack([.09 * np.sin(t) + .04 * np.sin(2 * t + 1) - .04 * np.sin(1), 0 * t, 0 * t], 1)
    c["L"][-1] = c["L"][0]
    return c


@clip("walk_zombie", "Shambling like a zombie", "move", "walk zombie undead monster shamble", mood="dead")
def _():
    return ual("Zombie_Walk_Fwd_Loop") | {"loop": True}


@clip("jog", "Running", "move", "run jog forward")
def _():
    return fingers(cycle(acc("M_C03_Run", face="travel"), .55, 1.0, .15), "loose_fist", "loose_fist")


@clip("sprint", "Sprinting", "move", "sprint run fast flee chase", mood="effort")
def _():
    return ual("Sprint_Loop") | {"loop": True}


@clip("walk_back", "Walking backwards", "move", "walk back backwards retreat")
def _():
    return fingers(cycle(acc("M_B6_WalkBackwards"), .8, 1.7), seed=9)


for _s, _f in (("left", "M_B22_SideStepLeft"), ("right", "M_B23_SideStepRight")):
    @clip(f"strafe_{_s}", f"Side steps to the {_s}", "move", "strafe side step sidestep " + _s)
    def _(f=_f):
        return fingers(cycle(acc(f), .6, 2.0, .2, way=.35), seed=11)


def _turning(angle, steps, seconds):
    """Turning on the spot: the head leads, the trunk follows, the feet step round one after the other"""
    b = part(base("man"), 0, seconds)
    n = len(b["L"])
    t = np.arange(n) / FPS
    a = np.radians(angle)
    go = lambda t0, t1: core.ease((t - t0) / (t1 - t0))
    end = seconds - .15
    body = go(.08, end - .1)
    L = b["L"].copy()
    lead = go(0, end * .62) - body
    for j, k in (("spine_1", .12), ("spine_2", .16), ("spine_3", .18), ("neck", .22), ("head", .32)):
        L[:, AT[j]] = L[:, AT[j]] @ core.rot((np.clip(lead * a * k * 1.6, -.5, .5))[:, None] * np.array([0, 1.0, 0]))
    c = turn(b | {"L": L}, body * a)
    first = "left" if angle > 0 else "right"
    G, X = core.fk(J0, b["L"], b["root"])
    plan = {}
    each = (end - .1) / (steps * 2) * 1.15
    for s in ("left", "right"):
        o = 0 if s == first else 1
        y, h = np.zeros(n), np.zeros(n)
        for i in range(steps):
            t0 = .1 + (2 * i + o) * (end - .1) / (steps * 2)
            x = np.clip((t - t0) / each, 0, 1)
            y += core.ease(x) / steps
            h += np.sin(np.pi * x) ** 1.3 * .055
        f = AT[s + "_foot"]
        p0 = X[0, f] * [1, 0, 1]
        Y = rt._yaw(y * a)
        P = dot(Y, p0)
        P[:, 1] = X[0, f, 1] + h
        plan[s] = (P, Y @ G[:1, f])
    c["root"] = c["root"] - (np.sin(np.pi * np.clip(t / end, 0, 1)) * .012)[:, None] * [0, 1, 0]
    return feet_on(c, plan)


for _s, _k in (("left", 1), ("right", -1)):
    @clip(f"turn_{_s}_90", f"Turning on the spot, {_s} 90 degrees", "move", "turn rotate " + _s)
    def _(k=_k):
        return _turning(90 * k, 1, 1.05)


@clip("turn_180", "Turning round on the spot", "move", "turn around rotate 180 back")
def _():
    return _turning(180, 2, 1.75)


@clip("crouch_idle", "Crouching", "move", "crouch idle hide duck low stealth")
def _():
    return ual("Crouch_Idle_Loop") | {"loop": True}


@clip("crouch_walk", "Walking crouched", "move", "crouch walk stealth low hide")
def _():
    return ual("Crouch_Fwd_Loop") | {"loop": True}


@clip("crawl", "Crawling on all fours", "move", "crawl prone tunnel vent", ground=True, stance=False)
def _():
    return fingers(cycle(acc("F_A11_CrawlForward", 1.5, 15, "travel"), 1.2, 4.5, .4), "press", "press")


@clip("jump", "Jumping up and landing", "move", "jump leap hop spring whole complete", events={"takeoff": .67, "land": 1.2}, mood="effort")
def _():
    """Knees and arms swing down, the legs push off, half a second in the air as gravity has it, the legs catch the fall"""
    c = part(base("man"), 0, 2.1)
    n = len(c["L"])
    t = np.arange(n) / FPS
    lean = lambda r, hip, back, look: ([r.set(j, r.rot[j] @ deg(a)) for j, a in (("hips", hip), ("spine_1", back * .3), ("spine_2", back * .35), ("spine_3", back * .35), ("neck", look * .45), ("head", look * .55))])
    both = lambda r, *a, h="relaxed": [(r.hand(s, h), r.reach(s, *a)) for s in ("left", "right")]
    down = lambda r: (lean(r, 30, 16, -22), both(r, (.25, -.33, -.24), (.3, .2, -1), (0, -.75, -.6), (-.6, 0, -.7)))
    off = lambda r: (lean(r, 2, -5, -3), both(r, (.22, .30, .33), (1, -.6, -.2), (0, .8, .6), (-.7, -.4, .4), h="open"))
    peak = lambda r: (lean(r, 6, 3, 2), both(r, (.37, .24, .23), (1, -.7, -.3), (.3, .6, .7), (-.4, -.7, .4), h="open"))
    meet = lambda r: (lean(r, 9, 7, 5), both(r, (.38, -.02, .27), (.9, -.8, -.4), (.25, -.05, .95), (-.3, -1, .1), h="open"))
    deep = lambda r: (lean(r, 31, 17, -14), both(r, (.29, -.21, .27), (.8, -.7, -.5), (.1, -.35, .9), (-.45, -.9, 0)))
    c = keyed(c, [(0, None), (.38, down), (.67, off), (.93, peak), (1.18, meet), (1.44, deep), (2.03, None)])
    low, g, t0, y0, v, t1 = .26, 9.81, .67, .085, 2.5, 1.195
    k0, k1 = np.clip((t - .40) / (t0 - .40), 0, 1), np.clip((t - t1) / .25, 0, 1)
    air = (t > t0) & (t < t1)
    y1 = y0 + v * (t1 - t0) - g / 2 * (t1 - t0) ** 2
    y = np.where(t <= .40, -low * core.ease((t - .04) / .36), np.where(t <= t0, -low + (y0 + low) * k0 ** 2, np.where(air, y0 + v * (t - t0) - g / 2 * (t - t0) ** 2, np.where(t < 1.445, -.23 + (y1 + .23) * (1 - k1) ** 2, -.23 * (1 - core.ease((t - 1.445) / .55))))))
    sink = np.clip(-y / low, 0, 1)
    c["root"] = c["root"] + np.stack([0 * t, y, -.10 * sink], 1)
    heel = 50 * k0 ** 2 * (t <= t0) + air * (50 - 26 * core.ease((t - t0) / (t1 - t0))) + 24 * (1 - core.ease((t - t1) / .07)) * (t >= t1)  # degrees the heels are up
    tuck = np.sin(np.pi * np.clip((t - t0) / (t1 - t0), 0, 1)) ** 1.2
    G, X = core.fk(J0, base("man")["L"][:1], base("man")["root"][:1])
    plan, R = {}, core.rot(np.radians(heel)[:, None] * np.array([1.0, 0, 0]))
    for s in ("left", "right"):
        f = AT[s + "_foot"]
        P = X[0, f + 1] + dot(R, X[0, f] - X[0, f + 1]) + np.where(air, y - y0 + (y0 - y1) * (t - t0) / (t1 - t0), 0)[:, None] * [0, 1, 0] + tuck[:, None] * [0, .15, -.12]
        plan[s] = (P, R @ G[:1, f])
    c = feet_on(c, plan, pole=(.16, 0, 1))
    for s in ("left", "right"):  # toes stay on the ground while the heels are up
        c["L"][:, AT[s + "_toe_base"]] = core.rot(np.radians(-heel * np.where(air, .35, 1))[:, None] * np.array([1.0, 0, 0]))
    return c | {"down": np.repeat((~air)[:, None], 2, 1), "src": "self-made on " + base("man")["src"]}


@clip("jump_start", "Jump: take-off", "move", "jump leap start takeoff", lock=False)
def _():
    return part(ual("Jump_Start"), 0, .75)


@clip("jump_air", "Jump: in the air", "move", "jump air fall loop", lock=False, room=False)
def _():
    return ual("Jump_Loop") | {"loop": True}


@clip("jump_land", "Jump: landing", "move", "jump land landing", lock=False)
def _():
    return ual("Jump_Land")


@clip("fall", "Falling, arms rowing", "move", "fall falling flail drop panic", mood="screaming", lock=False)
def _():
    c = join(*[ual("Jump_Loop")], blend=.1) | {"loop": True}
    c = part(c, 0, 1.5) | {"loop": True}
    c["L"] = np.repeat(c["L"][:1], len(c["L"]), 0)
    c["root"] = np.repeat(c["root"][:1], len(c["L"]), 0)
    for s, k in (("left", 1), ("right", -1)):
        c = wiggle(c, s + "_arm", (0, .8 * k, k), 34, 2, 0 if k > 0 else .4)
        c = wiggle(c, s + "_arm", (1, 0, 0), 26, 2, .25 if k > 0 else .65)
        c = wiggle(c, s + "_elbow", (0, k, 0), 14, 2, .1)
        c = wiggle(c, s + "_leg", (1, 0, 0), 20, 1.4, 0 if k > 0 else .5)
        c = wiggle(c, s + "_knee", (1, 0, 0), 16, 1.4, .15 if k > 0 else .65)
    return wiggle(wiggle(c, "spine_2", (1, 0, .5), 6, .7), "head", (1, 0, 0), 6, 1.4)


@clip("roll", "Rolling forward", "move", "roll dodge evade tumble", ground=True, stance=False, lock=False)
def _():
    return ual("Roll")


@clip("cartwheel", "Cartwheel", "move", "cartwheel acrobat gymnast trick", ground=True, stance=False)
def _():
    return fingers(acc("F_D6_CartWheel", .3, 4.3, "start"), "open", "open")


@clip("skip", "Skipping happily", "move", "skip hop child happy dance", mood="happy")
def _():
    return fingers(cycle(acc("F_A13_Skipping", face="travel"), .7, 1.7, .2), seed=12)


# ================================================================ sitting and lying
@clip("sit_down", "Sitting down on a chair", "sit", "sit down chair bench")
def _():
    return _chair(ual("Sitting_Enter"), False)


def _chair(c, rises):
    """Both feet stay in front of the chair: the actor's rear foot stood in the middle of it. Standing, the hips are over the feet as in idle."""
    b = base("man")
    e, s = (0, -1) if rises else (-1, 0)  # the frame on the chair, the frame on the feet
    G, X = core.fk(J0, c["L"], c["root"])
    plan = {q: (np.repeat(X[[e], AT[q + "_foot"]], len(X), 0), np.repeat(G[[e], AT[q + "_foot"]], len(X), 0)) for q in ("left", "right")}
    c = settle_in(c, None if rises else b, b if rises else None, .5, .5)
    Xb, X = core.fk(J0, b["L"][:1], b["root"][:1])[1][0], core.fk(J0, c["L"], c["root"])[1]
    feet = [AT["left_foot"], AT["right_foot"]]
    way = Xb[0] - Xb[feet].mean(0) + np.mean([p[0][0] for p in plan.values()], 0) - X[s, 0]
    x = np.linspace(0, 1, len(X))
    w = core.ease((x - .30) / .70) if rises else 1 - core.ease(x / .70)
    return feet_on(c | {"root": c["root"] + w[:, None] * way}, plan)


@clip("sit_idle", "Sitting", "sit", "sit chair idle wait bench")
def _():
    return ual("Sitting_Idle_Loop") | {"loop": True}


@clip("sit_talk", "Sitting and talking", "sit", "sit talk chair conversation", mood="friendly")
def _():
    return ual("Sitting_Talking_Loop") | {"loop": True}


@clip("sit_stand_up", "Standing up from a chair", "sit", "stand up get up chair")
def _():
    return _chair(ual("Sitting_Exit"), True)


@clip("sit_ground", "Sitting on the ground", "sit", "sit ground floor camp fire", ground=True, stance=False)
def _():
    return alive(pose_clip("sit_ground"), base("woman"), .7, hips=0, joints=("spine_2", "spine_3", "neck", "head"))


@clip("kneel", "Kneeling", "sit", "kneel knee propose pray", ground=True, stance=False)
def _():
    return alive(pose_clip("kneel"), base("man"), .6, hips=0, joints=("spine_2", "spine_3", "neck", "head"))


def _asleep(name, hz=.25):
    c = pose_clip(name, 121) | {"loop": True}
    for j, a in (("spine_2", 1.1), ("spine_3", 1.5), ("neck", -1.6)):
        c = wiggle(c, j, (1, 0, 0), a, hz)
    return c


@clip("lie", "Lying on the back, breathing", "sit", "lie sleep back rest bed", ground=True, stance=False, mood="sleeping")
def _():
    return _asleep("lie_back")


@clip("sleep_side", "Sleeping on the side", "sit", "sleep lie side bed rest", ground=True, stance=False, mood="sleeping")
def _():
    return _asleep("lie_side")


@clip("get_up", "Getting up from the ground", "sit", "get up stand rise recover", ground=True, stance=False)
def _():
    return ual("LayToIdle")


# ================================================================ dancing
@clip("dance", "Dancing, easy groove", "dance", "dance club party groove music", mood="happy")
def _():
    return ual("Dance_Loop") | {"loop": True}


def _dance(kind):
    beat, bars = .5, 8  # 120 beats a minute
    n = int(round(beat * bars * FPS)) + 1
    t = np.arange(n) / FPS / beat  # in beats
    s = lambda f, p=0.0: np.sin(2 * np.pi * (t * f + p))
    L = np.repeat(base("man")["L"][:1], n, 0)
    G, X = core.fk(J0, L[:1], base("man")["root"][:1])
    add = lambda j, pitch=0, yaw=0, roll=0: L.__setitem__((slice(None), AT[j]), L[:, AT[j]] @ core.rot(np.radians(np.stack(np.broadcast_arrays(pitch, yaw, roll, t)[:3], 1).astype(float))))
    bounce = .5 - .5 * np.cos(2 * np.pi * t)
    side = np.sin(np.pi * t / 2 + .3 * np.sin(np.pi * t))  # weight from foot to foot, two beats each way
    root = np.stack([.095 * side, -.035 - .030 * bounce, 0 * t], 1)
    L[:, 0] = core.rot(np.radians(np.stack([0 * t + 3, -9 * side, 6.5 * side], 1)))
    add("spine_1", 2, 5 * side, -6 * side), add("spine_2", 3 * bounce, 4 * side, -5 * side), add("spine_3", 4 * bounce - 2, 6 * side, 1 * side)
    add("neck", -4 * bounce, -5 * side, 3 * side), add("head", 6 * bounce - 3, -5 * side, 4 * side)
    c = {"L": L, "root": root, "loop": True, "src": "self-made"}
    end = (n - 1) / FPS
    keys = []
    for i in range(bars + 1):
        d = 1 if i % 2 else -1
        if kind == 1:  # elbows bent, fists rolling at the ribs
            f = lambda r, d=d: arms(r, ((.20, -.06 + .06 * d, .22 + .05 * d), (1, -.7, -.5), (-.45, .45, .75), (-.7, -.2, -.6)), ((.20, -.06 - .06 * d, .22 - .05 * d), (1, -.7, -.5), (-.45, .45, .75), (-.7, -.2, -.6)), "loose_fist", "loose_fist")
        else:  # hands in the air
            f = lambda r, d=d: arms(r, ((.30 - .05 * d, .40 + .05 * d, .10), (1, -.3, .1), (-.10 - .25 * d, 1, .10), (-.3, .1, 1)), ((.30 + .05 * d, .40 - .05 * d, .10), (1, -.3, .1), (-.10 + .25 * d, 1, .10), (-.3, .1, 1)), "open", "open")
        keys.append((min(i * beat, end), f))
    c = keyed(c, keys)
    plan = {}
    for q, k in (("left", 1), ("right", -1)):
        f = AT[q + "_foot"]
        free = np.clip(-side * k, 0, 1)  # the foot without weight lifts its heel, or taps inward
        P = np.repeat(X[:1, f], n, 0) + np.stack([k * (.05 - .07 * core.ease(free) * (kind == 1)), .035 * np.sin(np.pi * core.ease(free)) * (kind == 1) + .030 * core.ease(free) * (kind == 2), .0 * t], 1)
        R = G[:, f] @ core.rot(np.radians(core.ease(free) * 16)[:, None] * np.array([1.0, 0, 0]))
        plan[q] = (P, R)
    c = feet_on(c, plan)
    c["L"][-1], c["root"][-1] = c["L"][0], c["root"][0]
    return c


@clip("dance_side", "Dancing, side step", "dance", "dance party step disco pop", mood="happy", lock=False)
def _():
    return _dance(1)


@clip("dance_hands_up", "Dancing, hands in the air", "dance", "dance concert festival rave hands up", mood="laughing", lock=False)
def _():
    return _dance(2)


@clip("dance_capoeira", "Capoeira move", "dance", "capoeira martial dance kick spin brazil", ground=True, stance=False)
def _():
    return fingers(acc("N_G7_Capoeira", 0, None, "start"), "open", "open")


# ================================================================ working and using things
@clip("pick_up", "Picking something up from the floor", "work", "pick up grab take loot item floor", events={"hit": 1.05})
def _():
    c = acc("M_A5_PickUpBox", .9, 4.3)
    return fingers(settle_in(c, base("man"), base("man"), .3, .6), "grip_thick", "grip_thick")


@clip("pick_up_table", "Taking something from a table", "work", "pick up take table item use", events={"hit": .4})
def _():
    return ual("PickUp_Table")


@clip("carry_idle", "Holding a box", "work", "carry hold box crate idle", both=True)
def _():
    return alive(pose_clip("carry_box"), base("man"), .8, joints=("spine_1", "spine_2", "neck", "head"))


@clip("carry_walk", "Carrying a box", "work", "carry walk box crate", both=True)
def _():
    return fingers(cycle(acc("M_B20_WalkWithBox", face="travel"), .9, 1.5), "press", "press")


@clip("push", "Pushing something heavy", "work", "push heavy box cart", mood="effort", both=True)
def _():
    return ual("Push_Loop") | {"loop": True}


@clip("pull", "Pulling something heavy", "work", "pull drag heavy rope", mood="effort", both=True)
def _():
    c = ual("Push_Loop")
    c = c | {"L": c["L"][::-1].copy(), "root": (c["root"][::-1] - c["root"][-1] * [0, 0, 1]).copy(), "loop": True}
    c = restep(style(c, hips=(-38, 0, 0), spine_1=(-2, 0, 0), spine_2=(-2, 0, 0), neck=(12, 0, 0), head=(8, 0, 0)), c, move=(0, .03, -.22))
    n = (len(c["L"]) - 1) / FPS
    f = lambda r: [r.grip(s, (.09, -.10, .44), (-1, .1, 0), (-.05, .1, 1), (.8, -1, -.2), of="chest") for s in ("left", "right")]
    return keyed(c, [(0, f), (n, f)])


@clip("open_door", "Opening a door", "work", "door open enter handle use interact", events={"hit": .6})
def _():
    g = lambda x, y, z: lambda r: r.grip("right", (x, y, z), (-1, .05, 0), (-.05, .15, 1), (.7, -1, -.2), of="stage", shape="grip")
    c = keyed(part(base("man"), 0, 2.2), [(0, None), (.55, g(.10, -.22, .43)), (.75, g(.09, -.27, .43)), (1.25, g(.0, -.26, .56)), (1.45, g(-.01, -.24, .57)), (2.1, None)])
    lean = lambda r: (r.set("spine_1", r.rot["spine_1"] @ deg(6, 4)), r.set("spine_2", r.rot["spine_2"] @ deg(5, 6)))
    return keyed(c, [(0, None), (.75, None), (1.3, lean), (1.5, lean), (2.1, None)])


@clip("press_button", "Pressing a button", "work", "press button use interact switch lever", events={"hit": .7})
def _():
    f = lambda z: lambda r: (r.hand("right", "point"), r.reach("right", (.03, .02, z), (.8, -1, -.1), (-.02, .05, 1), (-.3, -1, 0), of="stage"))
    return keyed(part(base("man"), 0, 1.7), [(0, None), (.5, f(.42)), (.7, f(.50)), (.9, f(.43)), (1.6, None)])


@clip("climb_ladder", "Climbing a ladder", "move", "climb ladder up", lock=False, stance=False, room=False, mood="focused")
def _():
    return _climb(.30, .17, .30, 1.2, 3)


@clip("climb_wall", "Climbing a wall", "move", "climb wall rock cliff mountain", lock=False, stance=False, room=False, mood="effort")
def _():
    return _climb(.46, .30, .33, 2.0, 1)


def _climb(rung, wide, gap, seconds, cfg):
    """Hands and feet take turns on rungs; the body rises evenly"""
    n = int(seconds * FPS) + 1
    t = np.arange(n) / (n - 1)
    L = np.tile(np.eye(3), (n, len(NAMES), 1, 1))
    rise = 2 * rung
    sway = np.sin(2 * np.pi * t)
    root = np.stack([.025 * sway * (1 + (cfg == 1)), rise * (t - .06 / np.pi * np.sin(4 * np.pi * t) / 2), 0 * t], 1)
    L[:, 0] = core.rot(np.radians(np.stack([0 * t + 7, 5 * sway, -4 * sway * (1 + (cfg == 1))], 1)))
    for j, a in (("spine_1", 2), ("spine_2", 2), ("spine_3", 0), ("neck", -9), ("head", -12)):
        L[:, AT[j]] = core.rot(np.radians(np.stack([0 * t + a, -2 * sway, 2 * sway], 1)))
    c = fingers({"L": L, "root": root, "src": "self-made", "loop": True}, "grip", "grip")
    G, X = core.fk(J0, c["L"], root)
    grab = lambda p: rise * (np.floor(t + p) + core.ease(np.clip(((t + p) % 1 - .62) / .38, 0, 1))) - rise * p  # still for a while, then one step of two rungs
    reach = lambda p: np.sin(np.pi * np.clip(((t + p) % 1 - .62) / .38, 0, 1))
    z0 = J0[0, 2] + gap + .10
    r = poses.Rig(J0, V0)
    G = G.copy()
    for s, k, p in (("left", 1, 0.0), ("right", -1, .5)):
        i = AT[s + "_arm"]
        W = np.stack([0 * t + k * wide, 1.42 + rung * .55 + grab(p) + .02 * reach(p) - rung * 0, z0 - .05 - .07 * reach(p)], 1)
        X = core.fk(J0, core.local(G), root)[1]
        l1, l2 = np.linalg.norm(J0[i + 1] - J0[i]), np.linalg.norm(J0[i + 2] - J0[i + 1])
        adapt._limb(G, X, i, 0, X[:, i], W, l1, l2, np.repeat(unit([[k * .8, -1, -.15]]), n, 0))
        K, N, _ = r.hand_axes(s)
        want = poses._frame(np.array([-k * .1, .85, .5]), np.array([0, -.45, 1.0])) @ poses._frame(K, N).T
        rel = np.swapaxes(G[:, i + 2], 1, 2) @ np.repeat(want[None], n, 0)
        for j in [i + 2] + [q for q, m in enumerate(NAMES) if m.startswith(s + "_hand_")]:
            pass
        loc = core.local(G)
        loc[:, i + 2] = np.swapaxes(G[:, i + 1], 1, 2) @ want
        G = core.fk(J0, loc, root)[0]
    plan = {}
    for s, k, p in (("left", 1, .5 if cfg == 3 else .75), ("right", -1, 0.0 if cfg == 3 else .25)):
        P = np.stack([0 * t + k * (.10 if cfg == 3 else .20), .28 + grab(p) + .03 * reach(p), z0 - .19 - .09 * reach(p)], 1)
        plan[s] = (P, np.repeat((deg(-8 if cfg == 3 else -20, k * (4 if cfg == 3 else 24)))[None], n, 0))
    c = feet_on({"L": core.local(G), "root": root, "src": "self-made", "loop": True}, plan, pole=(.35, 0, 1))
    c["L"][-1] = c["L"][0]
    c["travel_up"] = rise
    return c


@clip("swim", "Swimming", "move", "swim crawl water stroke", lock=False, stance=False, room=False, ground=False, water=True)
def _():
    return ual("Swim_Fwd_Loop") | {"loop": True}


@clip("tread_water", "Treading water", "move", "swim idle tread water float", lock=False, stance=False, room=False, water=True)
def _():
    return ual("Swim_Idle_Loop") | {"loop": True}


@clip("drink", "Drinking from a cup", "work", "drink cup water potion bottle", head={"right": 1.0}, events={"hit": 1.0})
def _():
    hold = lambda r: r.grip("right", (.10, -.06, .27), (0, 1, -.05), (-.55, .10, .80), (.8, -1, -.2), of="chest", shape="grip_thick")
    def sip(r, tilt=0):
        r.set("neck", r.rot["neck"] @ deg(-4 - tilt * .3)), r.set("head", r.rot["head"] @ deg(-3 - tilt * .7))
        r.grip("right", (.050, -.050 - tilt * .0016, .168), (-.1, 1, -.35 - tilt * .035), (-.85, .22, .30), (.55, -1, .15), of="head", shape="grip_thick", free=True)
    c = keyed(part(base("man"), 0, 3.2), [(0, None), (.5, hold), (1.0, lambda r: sip(r, 0)), (1.35, lambda r: sip(r, 13)), (1.9, lambda r: sip(r, 15)), (2.3, hold), (3.1, None)])
    return c


@clip("eat", "Eating with the hand", "work", "eat food bite snack chew", head={"right": 1.0}, mood="chewing", events={"hit": .8})
def _():
    hold = lambda r: (r.hand("right", "pinch"), r.reach("right", (.10, -.05, .25), (.8, -1, -.2), (-.45, .45, .75), (-.55, .2, -.8)))
    bite = lambda r: (r.set("neck", r.rot["neck"] @ deg(5)), r.set("head", r.rot["head"] @ deg(4)), r.hand("right", "pinch"), r.reach("right", (.085, -.085, .205), (.85, -1, .1), (-.55, .75, -.40), (-.35, .15, -1), of="head", free=True))
    c = keyed(part(base("man"), 0, 3.4), [(0, None), (.45, hold), (.8, bite), (1.05, bite), (1.5, hold), (1.95, bite), (2.2, bite), (2.6, hold), (3.3, None)])
    return c


@clip("phone", "Talking on the phone", "work", "phone call talk mobile", mood="friendly", head={"right": .8, "left": .3})
def _():
    return alive(pose_clip("phone_call"), base("woman"), 1.0, joints=("spine_1", "spine_2", "spine_3"))


@clip("texting", "Writing a message on the phone", "work", "phone text message scroll mobile", both=True)
def _():
    c = alive(pose_clip("texting"), base("man"), .8, joints=("spine_1", "spine_2", "neck", "head"))
    return _tap(c, ("left", "right"), ("thumb",), 3.4, 13)


def _tap(c, sides, which, hz, amount):
    T = (len(c["L"]) - 1) / FPS
    for a, s in enumerate(sides):
        for i, f in enumerate(which):
            j = f"{s}_hand_{f}_{2 if f == 'thumb' else 1}"
            e = J0[AT[f"{s}_hand_{f}_3"]] - J0[AT[f"{s}_hand_{f}_1"]]
            ax = np.cross(unit(e), poses.Rig(J0, V0).hand_axes(s)[1])
            p = (i * .37 + a * .53) % 1
            n1, n2 = max(1, round(hz * (.8 + .1 * i) * T)), max(1, round(.45 * T + i % 2))
            t = np.linspace(0, 1, len(c["L"]))
            v = np.maximum(np.sin(2 * np.pi * (n1 * t + p)), -.2) * (.55 + .45 * np.sin(2 * np.pi * (n2 * t + p)))
            c["L"][:, AT[j]] = c["L"][:, AT[j]] @ core.rot(np.radians(amount * v)[:, None] * unit(ax))
    return c


@clip("type", "Typing at a desk", "sit", "type keyboard computer desk office hacker sit", mood="focused")
def _():
    c = alive(pose_clip("sit_desk"), base("man"), .5, hips=0, joints=("spine_2", "spine_3", "neck", "head"))
    T = (len(c["L"]) - 1) / FPS
    c = wiggle(wiggle(c, "left_arm", (0, 1, 0), 1.6, .7), "right_arm", (0, 1, 0), 1.8, .9, .3)
    return _tap(c, ("left", "right"), ("index", "middle", "ring", "pinky"), 3.0, 15)


@clip("read", "Reading a book, turning a page", "work", "read book study library", mood="focused", both=True)
def _():
    c = alive(pose_clip("read"), base("man"), .8, joints=("spine_1", "spine_2", "neck", "head"))
    n = (len(c["L"]) - 1) / FPS
    a = lambda x, y, z: lambda r: (r.hand("right", "pinch", .8), r.reach("right", (x, y, z), (.75, -1, -.2), (-.55, .42, .72), (-.35, .55, -.7)))
    return keyed(c, [(0, None), (1.6, None), (2.0, a(.13, .01, .29)), (2.45, a(.0, .03, .31)), (2.8, a(-.03, -.005, .30)), (3.3, None), (n, None)])


@clip("hammer", "Hammering", "work", "hammer tool work build smith repair craft", mood="focused", events={"hit": .47})
def _():
    b = pose_clip("hammer", 34) | {"loop": True}
    up = lambda r: (r.set("spine_2", r.rot["spine_2"] @ deg(-3, -7)), r.grip("right", (.20, .20, .13), (-.1, .75, -.65), (.0, .5, .85), (1, -.5, -.3), of="chest"))
    dn = lambda r: (r.set("spine_2", r.rot["spine_2"] @ deg(5, 5)), r.grip("right", (.10, -.19, .36), (-.05, .15, 1), (-.1, -.9, .45), (1, -.5, -.3), of="chest"))
    return keyed(b, [(0, up), (.10, up), (.47, dn), (.55, dn), (1.1, up)])


@clip("repair_kneeling", "Repairing something on the ground", "work", "repair fix tool kneel mechanic craft", mood="focused")
def _():
    return ual("Fixing_Kneeling")


@clip("chop", "Chopping with an axe", "work", "chop axe wood tree tool mine pickaxe", mood="effort")
def _():
    return ual("TreeChopping_Loop") | {"loop": True}


# ================================================================ fighting
@clip("fight_idle", "Fighting stance", "fight", "fight idle guard stance boxing ready", mood="determined")
def _():
    return base("guard")


for _id, _l, _f, _w, _h in (("punch_jab", "Quick punch, left", "N_E1_JabLeft", "punch jab left fast", None), ("punch_cross", "Strong punch, right", "N_E4_CrossRight", "punch cross right strong hit", None), ("punch_hook", "Hook, left", "N_E5_HookLeft", "punch hook left", None),
                        ("punch_uppercut", "Uppercut, right", "N_E8_UppercutRight", "punch uppercut right", None), ("kick_front", "Front kick", "N_G2_FrontKick", "kick front leg", None), ("kick_round", "Roundhouse kick", "N_G9_RoundhouseRight", "kick roundhouse high spin leg", None),
                        ("block_high", "Blocking a high blow", "N_E11_BlockLeftHigh", "block parry defend guard high", None), ("dodge_left", "Dodging to the left", "N_E19_DodgeLeft", "dodge evade lean left", None), ("dodge_right", "Dodging to the right", "N_E20_DodgeRight", "dodge evade lean right", None), ("duck", "Ducking under a blow", "N_E22_DuckRight", "duck dodge evade under", None)):
    @clip(_id, _l, "fight", "fight " + _w, mood="effort")
    def _(f=_f, id=_id):
        c = acc(f, 0, None, "chest")
        return fingers(_trimmed(c), "fist", "fist") if "block" not in id else fingers(_trimmed(c), "loose_fist", "loose_fist")


def _trimmed(c, before=.22, after=.40):
    """Keeps the action: from a moment before the first quick movement until the person is quiet again"""
    from hm.motion import core as k

    X = k.fk(J0, c["L"], c["root"])[1]
    ends = [AT[n] for n in ("left_hand", "right_hand", "left_foot", "right_foot", "head")]
    v = soft(np.linalg.norm(np.gradient(X[:, ends], axis=0), axis=2).max(1) * FPS, 2)
    busy = np.nonzero(v > max(.28 * v.max(), .5))[0]
    a, b = max(busy[0] - int(before * FPS), 0), min(busy[-1] + int(after * FPS), len(v) - 1)
    r = c["root"][a:b + 1]
    return c | {"L": c["L"][a:b + 1], "root": r - r[0] * [1, 0, 1]}


def _blow(first, later, seconds=1.0, step=.20):
    """From a quiet stand into the blow within a tenth of a second, one foot steps back and catches the fall, then upright again"""
    b = part(base("man"), 0, seconds)
    c = keyed(b, [(0, None), (.10, first(1)), (.23, first(.95)), (.48, later), (seconds - .06, None)])
    G, X = core.fk(J0, b["L"], b["root"])
    t = np.arange(len(X)) / FPS
    go, home = core.ease((t - .09) / .17), core.ease((t - .56) / .26)
    up = np.sin(np.pi * np.clip((t - .09) / .17, 0, 1)) + .8 * np.sin(np.pi * np.clip((t - .56) / .26, 0, 1))
    away = np.stack([-.03 * (go - home), .05 * up, -step * (go - home)], 1)
    return feet_on(c, {s: (X[:, AT[s + "_foot"]] + away * (s == "right"), G[:, AT[s + "_foot"]]) for s in ("left", "right")})


def _reel(k, hips, turns, away):
    def f(r):
        r.set("hips", r.rot["hips"] @ deg(*(k * a for a in hips)))
        for j, a in turns.items():
            r.set(j, r.rot[j] @ deg(*(k * x for x in a)))
        r.root += np.array(away) * k
    return f


@clip("hit_front", "Hit in the chest", "fight", "hit hurt damage chest front pain react", mood="pain", events={"hit": .07})
def _():
    def first(k):
        def f(r):
            _reel(k, (-9, 0, 0), {"spine_1": (6, 0, 0), "spine_2": (13, 4, 0), "spine_3": (15, 5, 0), "neck": (9, 0, 0), "head": (10, 3, 4)}, (.0, -.055, -.115))(r)
            arms(r, ((.21, -.17, .33), (.8, -.8, -.4), (-.05, -.10, 1), (-.45, -.9, .1)), ((.24, -.12, .32), (.8, -.8, -.4), (.05, .02, 1), (-.45, -.9, .1)), "relaxed", "open")
        return f
    def later(r):
        _reel(.45, (-6, 0, 0), {"spine_1": (9, 0, 0), "spine_2": (13, 6, 0), "spine_3": (13, 6, 0), "neck": (9, 0, 0), "head": (6, 0, 0)}, (.0, -.05, -.12))(r)
        r.hand("right", "press", .8)
        r.touch("right", "chest", (-.85, .30, .15), (1, -.7, -.1), of="chest", part=.55)
        r.hand("left", "loose_fist", .7)
        r.reach("left", (.25, -.33, .13), (.5, -.5, -1), (-.05, -.75, .6), (-.9, 0, -.2))
    return _blow(first, later)


@clip("hit_head", "Hit in the face", "fight", "hit hurt damage head face pain react", mood="pain")
def _():
    def first(k):
        def f(r):
            _reel(k, (-6, -8, 0), {"spine_1": (-3, -5, 0), "spine_2": (-4, -9, 3), "spine_3": (-4, -11, 4), "neck": (-7, -15, 5), "head": (-9, -20, 8)}, (.0, -.035, -.085))(r)
            arms(r, ((.28, -.22, .16), (.7, -.5, -1), (.2, -.45, .8), (-.6, -.7, 0)), ((.34, -.16, .18), (.8, -.5, -.9), (.35, -.25, .85), (-.5, -.8, 0)), "relaxed", "open")
        return f
    def later(r):
        _reel(.5, (2, -4, 0), {"spine_1": (6, -4, 0), "spine_2": (12, -8, 0), "spine_3": (12, -8, 0), "neck": (16, -8, 0), "head": (16, -10, 4)}, (.0, -.05, -.09))(r)
        r.hand("left", "press", .8)
        r.touch("left", "cheek", (-.35, .90, -.1), (.7, -1, .2), of="head", part=.55)
        r.hand("right", "loose_fist", .7)
        r.reach("right", (.27, -.30, .12), (.5, -.5, -1), (-.05, -.7, .6), (-.9, 0, -.2))
    return _blow(first, later, 1.1, .16)


@clip("hit_back", "Hit from behind", "fight", "hit hurt damage back behind react", mood="pain")
def _():
    f = lambda k: lambda r: ([r.set(j, r.rot[j] @ deg(a * k)) for j, a in (("spine_1", -6), ("spine_2", -7), ("spine_3", -6), ("neck", -5), ("head", -7))], r.set("hips", r.rot["hips"] @ deg(-5 * k)),
                             r.root.__iadd__(np.array([0, -.02, .085]) * k), [r.reach(s, (.30, -.10, -.02), (.4, -.3, -1), (.55, -.35, .7), (-.2, -1, 0)) for s in ("left", "right")])
    b = part(base("man"), 0, .95)
    return restep(keyed(b, [(0, None), (.18, f(1)), (.32, f(.75)), (.88, None)]), b)


@clip("knock_down", "Knocked down", "fight", "knock down fall hit knockback thrown", ground=True, stance=False, mood="pain", lock=False)
def _():
    return ual("Hit_Knockback")


@clip("death", "Dying, falling down", "fight", "death die dead fall kill", ground=True, stance=False, mood="dead", lock=False)
def _():
    return ual("Death01")


@clip("death_forward", "Dying, onto the knees and forward", "fight", "death die dead knees collapse front", ground=True, stance=False, mood="dead", lock=False)
def _():
    b, k, d = part(base("man"), 0, 3.0), pose_clip("kneel_both"), fingers(acc("M_A9_LieDown", 0, .2), "limp", "limp")
    n = len(b["L"])
    L, r = b["L"].copy(), b["root"].copy()
    t = np.arange(n) / FPS
    x = np.clip((t - .15) / .60, 0, 1) ** 1.7  # falling gets faster
    y = np.clip((t - 1.15) / .72, 0, 1) ** 2.1
    K, D = np.repeat(k["L"][:1], n, 0), np.repeat(d["L"][:1], n, 0)
    yaw = float(np.arctan2(*dot(D[0, 0], [0, 1.0, 0])[[0, 2]]))  # the head must fall forward
    D[:, 0] = rt._yaw(-yaw) @ D[:, 0]
    e = lambda w: np.repeat(w[:, None], L.shape[1], 1)
    L = core.mix(core.mix(L, K, e(x)), D, e(y))
    slump = core.ease((t - .5) / .5) * (1 - y)
    for j, a in (("spine_2", 10), ("spine_3", 10), ("neck", 18), ("head", 16)):
        L[:, AT[j]] = L[:, AT[j]] @ core.rot(np.radians(a * slump * (1 - y))[:, None] * np.array([1.0, 0, 0]))
    r = r * (1 - x[:, None]) + (k["root"][0] * [0, 1, 0] + [0, 0, .10]) * x[:, None]
    r = r * (1 - y[:, None]) + (d["root"][0] * [0, 1, 0] + [0, 0, .62]) * y[:, None]
    return {"L": L, "root": r, "src": "self-made on " + b["src"]}


@clip("sword_idle", "Sword ready", "weapon", "sword idle guard stance blade", mood="determined")
def _():
    return ual("Sword_Idle") | {"loop": True}


@clip("sword_slash", "Sword slash", "weapon", "sword slash attack swing cut melee", mood="effort")
def _():
    return ual("Sword_Attack")


@clip("sword_combo", "Sword, three blows", "weapon", "sword combo attack chain melee", mood="effort")
def _():
    return ual("Sword_Regular_Combo")


@clip("sword_stab", "Sword stab", "weapon", "sword stab thrust lunge attack", mood="effort", events={"hit": .52})
def _():
    g = ual("Sword_Idle")
    b = part(join(g, g), 0, 1.35)
    back = lambda r: (r.set("spine_2", r.rot["spine_2"] @ deg(0, -14)), r.set("spine_3", r.rot["spine_3"] @ deg(-2, -10)), r.root.__iadd__([0, -.02, -.06]), r.grip("right", (.20, -.08, .06), (-.25, .10, 1), (-.1, -.55, .8), (.6, -.6, -1), of="chest"))
    out = lambda r: (r.set("spine_1", r.rot["spine_1"] @ deg(6, 8)), r.set("spine_2", r.rot["spine_2"] @ deg(5, 14)), r.set("spine_3", r.rot["spine_3"] @ deg(3, 14)), r.root.__iadd__([0, -.09, .17]), r.grip("right", (.04, .06, .56), (-.03, .02, 1), (0, -.75, .65), (.6, -1, -.1), of="stage"))
    return restep(keyed(b, [(0, None), (.32, back), (.52, out), (.68, out), (1.25, None)]), b)


@clip("sword_block", "Blocking with the sword", "weapon", "sword block parry defend", mood="effort")
def _():
    return ual("Sword_Block")


@clip("shield_idle", "Behind the shield", "weapon", "shield idle guard defend block", mood="determined")
def _():
    return ual("Idle_Shield_Loop") | {"loop": True}


def _draw(r, by=0.0):
    """The string hand at the jaw, the forearm in line with the arrow, elbow at shoulder height. by: metres that the hand is still in front of (or behind) the jaw"""
    R, h = r.world("head")
    S = r.world("left_arm")[1]  # the bow arm: straight ahead at the height of the shoulder
    ahead = unit(np.array([-.05, .03, 1.0]))
    r.hand("left", "grip")
    r.arm("left", S + ahead * r.arm_len * .965, (.7, -.6, 0), (-.05, .45, 1), (-1, 0, .05), free=True)
    bow = r.world("left_hand")[1]
    jaw = h + R @ np.array([-.062, -.060, .105])
    back = unit(jaw - bow)
    W = jaw + back * (.085 - by)
    elbow = W + back * .26 + np.array([0, .015, 0])
    r.hand("right", "grip" if by <= .3 else "loose_fist", .8)
    r.arm("right", W, elbow - r.world("right_arm")[1], -back, np.cross([0, 1.0, 0], back) * -1, free=True)


def _archer():
    still = turn(pose_clip("archery"), np.radians(-56))  # the feet stand along the line of the shot and the chest looks to the side: facing the target, the string arm had to go through the neck
    b = alive(still, base("man"), .45, joints=("spine_1", "spine_2"))
    n = (len(b["L"]) - 1) / FPS
    return keyed(b, [(0, _draw), (n, _draw)])


@clip("bow_shoot", "Drawing the bow and shooting", "weapon", "bow arrow archer draw shoot aim", mood="focused", rounds=1, events={"hit": 1.75})
def _():
    def after(r):
        _draw(r, -.045)
        r.hand("right", "open", .7)
    return keyed(part(_archer(), 0, 2.5), [(0, lambda r: _draw(r, .36)), (.25, lambda r: _draw(r, .36)), (1.05, _draw), (1.74, _draw), (1.86, after), (2.05, after), (2.5, lambda r: _draw(r, .36))])


@clip("bow_aim", "Aiming with the bow", "weapon", "bow arrow archer aim hold drawn", mood="focused", rounds=1)
def _():
    return _archer()


@clip("pistol_idle", "Pistol held low", "weapon", "pistol gun idle ready low police", both=True, mood="focused")
def _():
    return alive(pose_clip("pistol_ready"), base("man"), .7, joints=("spine_1", "spine_2", "neck", "head"))


@clip("pistol_aim", "Aiming a pistol", "weapon", "pistol gun aim two hands", both=True, mood="focused")
def _():
    return alive(pose_clip("pistol_aim"), base("man"), .45, joints=("spine_1", "spine_2"))


def _recoil(c, back, lift, times, both=True):
    """The kick of a gun, felt in arms and shoulders"""
    L, t = c["L"].copy(), np.arange(len(c["L"])) / FPS
    k = sum(np.where(t >= a, np.clip((t - a) / .034, 0, 1) * np.exp(-np.maximum(t - a - .034, 0) / .085), 0) for a in times)
    for s, q in (("right", -1), ("left", 1)):
        L[:, AT[s + "_shoulder"]] = L[:, AT[s + "_shoulder"]] @ core.rot(np.radians(k * back * .5)[:, None] * np.array([0, q, 0.0]))
        L[:, AT[s + "_arm"]] = core.rot(np.radians(-k * lift)[:, None] * np.array([1.0, 0, 0])) @ L[:, AT[s + "_arm"]]
    for j, a in (("spine_3", -.25), ("spine_2", -.2), ("head", .2)):
        L[:, AT[j]] = L[:, AT[j]] @ core.rot(np.radians(k * a * back)[:, None] * np.array([1.0, 0, 0]))
    return c | {"L": L, "loop": False}


@clip("pistol_shoot", "Shooting a pistol", "weapon", "pistol gun shoot fire", both=True, mood="focused", events={"hit": .1})
def _():
    return _recoil(part(alive(pose_clip("pistol_aim"), base("man"), .45, joints=("spine_1", "spine_2")), 0, .6), 5, 9, (.1,))


@clip("pistol_reload", "Reloading a pistol", "weapon", "pistol gun reload magazine", mood="focused", both=True, events={"hit": 1.15})
def _():
    c = part(alive(pose_clip("pistol_aim"), base("man"), .45, joints=("spine_1", "spine_2")), 0, 2.0) | {"loop": False}
    gun = lambda r: (r.grip("right", (.055, -.02, .30), (-.15, .85, -.35), (-.35, .30, .9), (.9, -1, -.1), of="chest", shape="trigger"), r.set("neck", r.rot["neck"] @ deg(8, -2)), r.set("head", r.rot["head"] @ deg(8, -2)))
    def pouch(r):
        gun(r), r.hand("left", "pinch"), r.touch("left", "hip", (-.1, -1, .3), (.6, .2, -1))
    def load(r):
        gun(r), r.hand("left", "grip_thick"), r.reach("left", (.035, -.135, .265), (.8, -1, -.1), (-.65, .62, .45), (-.5, .75, 0), free=True)
    return keyed(c, [(0, None), (.35, gun), (.70, pouch), (.80, pouch), (1.15, load), (1.35, load), (1.9, None)])


@clip("rifle_idle", "Rifle held low", "weapon", "rifle gun idle soldier patrol ready", both=True, mood="focused")
def _():
    return alive(pose_clip("rifle_ready"), base("man"), .7, joints=("spine_1", "spine_2", "neck", "head"))


@clip("rifle_aim", "Aiming a rifle", "weapon", "rifle gun aim soldier sniper", both=True, mood="focused")
def _():
    return alive(pose_clip("rifle_aim"), base("man"), .4, joints=("spine_1", "spine_2"))


@clip("rifle_shoot", "Shooting a rifle, three shots", "weapon", "rifle gun shoot fire burst", both=True, mood="focused", events={"hit": .1})
def _():
    return _recoil(part(alive(pose_clip("rifle_aim"), base("man"), .4, joints=("spine_1", "spine_2")), 0, .9), 4, 2.2, (.1, .2, .3))


@clip("rifle_walk", "Walking with a rifle", "weapon", "rifle gun walk patrol soldier", both=True, mood="focused")
def _():
    a = pose_clip("rifle_ready")
    b = style(base("walk"), spine_1=(2, 0, 0), spine_2=(3, 0, 0), neck=(-2, 0, 0))
    n = (len(b["L"]) - 1) / FPS
    f = lambda r: [r.set(m, a["L"][0, AT[m]]) for m in NAMES if any(k in m for k in ("shoulder", "_arm", "elbow", "hand"))]
    return keyed(b, [(0, f), (n, f)])


@clip("throw", "Throwing overhand", "weapon", "throw grenade stone ball spear", mood="effort")
def _():
    return ual("OverhandThrow")


@clip("cast_spell", "Casting a spell", "weapon", "cast spell magic wizard fireball", mood="determined", events={"hit": .75})
def _():
    return join(ual("Spell_Simple_Enter"), ual("Spell_Simple_Shoot"), ual("Spell_Simple_Exit"), blend=.12)


# ================================================================ writing
def finish(id, c):
    """Contacts, events and the tidy form that is stored"""
    h = {"loop": False, "ground": False} | {k: v for k, v in CLIPS[id]["hints"].items()}
    h["loop"] = bool(c.get("loop", False))
    c = c | h
    L, root = c["L"], c["root"]
    if h["loop"]:
        L = L.copy()
        L[-1] = L[0]
        root = root.copy()
        root[-1, 1] = root[0, 1] + (c["travel_up"] if "travel_up" in c else 0)
        if np.hypot(*(root[-1] - root[0])[[0, 2]]) < .10:
            root[:, [0, 2]] -= (root[-1] - root[0])[[0, 2]] * np.linspace(0, 1, len(root))[:, None]
    c["L"], c["root"] = L, root
    c["down"] = np.asarray(c["down"], bool) if "down" in c else contacts_of(c)
    X = core.fk(J0, L, root)[1]
    for k, s in enumerate(("left", "right")):  # a foot that hardly stirs stays on the floor
        d, f = c["down"][:, k], X[:, AT[s + "_foot"]]
        off = np.nonzero(~d)[0]
        for g in np.split(off, np.nonzero(np.diff(off) > 1)[0] + 1) if len(off) and d.any() else ():
            if np.ptp(f[max(g[0] - 1, 0):g[-1] + 2], axis=0).max() < .03 and f[g, 1].max() < J0[AT[s + "_foot"], 1] + .05:
                d[g] = True
    if h.get("lock") is False and not h["ground"]:
        c["down"] = contacts_of(c) if id.startswith(("jump_land", "jump_start", "dance")) else np.zeros((len(L), 2), bool)
    if h["ground"]:
        c["low"] = adapt.lowest(L, root, J0, V0)
        c["root"] = root = root + soft(np.maximum(-c["low"], 0) - np.where(c["low"] < .05, np.maximum(c["low"], 0), 0) * (id not in ("cartwheel", "roll", "dance_capoeira")), 1.5, h["loop"])[:, None] * [0, 1, 0]
        c["low"] = adapt.lowest(L, root, J0, V0)
    ev = dict(h.get("events", {}))
    if CLIPS[id]["group"] in ("fight", "weapon") and not h["loop"] and "hit" not in ev and any(k in id for k in ("punch", "kick", "sword", "throw", "block")):
        G, X = core.fk(J0, L, root)
        ends = [AT[n] for n in (("left_foot", "right_foot") if "kick" in id else ("left_hand", "right_hand"))]
        v = np.linalg.norm(np.gradient(X[:, ends] - X[:, :1], axis=0), axis=2).max(1)
        ev["hit"] = round(int(np.argmax(soft(v, 1))) / FPS, 2)
    if CLIPS[id]["group"] == "move" and c["down"].any() and not c["down"].all():
        for k, s in enumerate(("left", "right")):
            d = c["down"][:, k]
            on = [i for i in range(1, len(d)) if d[i] and not d[i - 1]]
            if on:
                ev["step_" + s] = [round(i / FPS, 2) for i in on]
    c["events"] = ev
    return c


def store(done, out=OUT):
    z = {}
    if out.exists():
        with np.load(out) as old:
            z = {k: old[k] for k in old.files}
    meta = json.loads(str(z.get("meta", "{}")))
    for id, c in done.items():
        for k in [k for k in z if k.startswith(id + ".")]:
            del z[k]
        q = core.quat(c["L"])
        move = [i for i in range(q.shape[1]) if np.abs(q[:, i] - q[0, i]).max() > 4e-4]
        z[id + ".still"] = np.round(q[0] * 32767).astype(np.int16)
        z[id + ".move"] = np.array(move, np.uint8)
        z[id + ".q"] = np.round(q[:, move] * 32767).astype(np.int16)
        z[id + ".root"] = c["root"].astype(np.float32)
        z[id + ".down"] = np.packbits(c["down"].astype(bool), axis=0)
        if "low" in c:
            z[id + ".low"] = c["low"].astype(np.float16)
        d, r = CLIPS[id], c["root"][-1] - c["root"][0]
        m = {"label": d["label"], "group": d["group"], "tags": sorted(set(d["words"].split())), "frames": len(q), "loop": c["loop"], "travel": [round(float(x), 3) for x in r], "events": c["events"], "source": c.get("src", "self-made")}
        for k in ("mood", "both", "head", "ground", "lock", "stance", "room", "rounds", "water"):
            if k in c and k in d["hints"]:
                m[k] = c[k]
        meta[id] = m
    order = {k: i for i, k in enumerate(CLIPS)}
    meta = {k: meta[k] for k in sorted((k for k in meta if k in order), key=order.get)}
    z = {k: v for k, v in z.items() if k != "meta" and k.rsplit(".", 1)[0] in meta}
    z["meta"] = np.array(json.dumps(meta))
    out.parent.mkdir(parents=True, exist_ok=True)
    b = io.BytesIO()
    np.savez_compressed(b, **z)
    tmp = out.with_suffix(".tmp")
    tmp.write_bytes(b.getvalue())
    os.replace(tmp, out)
    return len(meta), len(b.getvalue())


def main(words):
    done = {}
    for id in CLIPS:
        if words and not any(w == id or (w.endswith("*") and id.startswith(w[:-1])) for w in words):
            continue
        try:
            done[id] = finish(id, CLIPS[id]["fn"]())
            c = done[id]
            print(f"{id:20s} {len(c['L']) / FPS:5.2f}s travel {np.round((c['root'][-1] - c['root'][0])[[0, 2]], 2)} fit {c.get('fit', '')} down {c['down'].mean(0).round(2)} {c['events']}")
        except Exception:
            print("FAILED", id, traceback.format_exc().splitlines()[-1], traceback.format_exc().splitlines()[-3].strip())
    print(store(done))


if __name__ == "__main__":
    main(sys.argv[1:])
