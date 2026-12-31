"""Animations: a library of clips that fits itself to every body, moving faces, and speech.

    catalogue()                                 {id: {label, group, tags, seconds, loop, speed ...}}
    clip("walk", ch)                            turns of all joints over time for this character (30 frames a second)
    sample(ch, ["idle", "walk"])                what the exporters write into game files
    speak("Hello there!")                       lip-sync: weights of the ARKit shapes over time (see hm/motion/face.py)
    preview(ch, "walk", "walk.mp4")             a film, or a strip of frames when the name ends in .jpg or .png

Clips count from the A-pose of hm.model: every joint turns about the world axes of the rest pose, relative to its parent (as in hm.poses).
Names may be loose: "run", "sword attack" and "sitting" are understood. Data: data/motion (tools/build_motion.py), notes: docs/notes/motion.md.
"""
from __future__ import annotations

import functools
import json
import pathlib
import re

import numpy as np

from . import adapt, core
from .face import alive, moods, speak  # noqa: F401

DATA = pathlib.Path(__file__).resolve().parents[2] / "data" / "motion"
GROUPS = {"idle": "Standing", "talk": "Talking", "gesture": "Gestures", "move": "Moving", "sit": "Sitting and lying", "dance": "Dancing", "work": "Doing things", "fight": "Fighting", "weapon": "Weapons"}
WORDS = {"run": "jog", "running": "jog", "attack": "sword_slash", "die": "death", "sit": "sit_idle", "talk": "talk_1", "stand": "idle", "crouch": "crouch_idle", "punch": "punch_cross", "kick": "kick_front", "strafe": "strafe_left",
         "turn": "turn_180", "shoot": "pistol_shoot", "reload": "pistol_reload", "aim": "pistol_aim", "block": "block_high", "dodge": "dodge_left", "hit": "hit_front", "sneak": "walk_sneak", "climb": "climb_ladder", "stand_up": "sit_stand_up", "sleep": "lie",
         "sword_attack": "sword_slash", "magic": "cast_spell", "bow_draw": "bow_shoot", "carry": "carry_walk", "tired_walk": "walk_tired", "guard": "fight_idle", "backwards": "walk_back", "walk_backwards": "walk_back", "yes": "nod", "no": "shake_head",
         "somersault": "roll", "forward_roll": "roll", "tumble": "roll", "get_hit": "hit_front", "hurt": "hit_front", "get_shot": "hit_front", "pain": "hit_front", "wounded": "walk_injured", "wake_up": "get_up", "wake": "get_up", "roar": "taunt", "provoke": "taunt",
         "argue": "talk_2", "conversation": "talk_1", "speak": "talk_1", "heal": "cast_spell", "carry_box": "carry_walk", "collapse": "death", "ladder": "climb_ladder", "fists": "fight_idle", "wait": "idle_look", "bored": "idle_look", "hop": "jump", "leap": "jump", "lying": "lie", "lie_down": "lie"}
STARTER = ("idle", "walk", "jog", "sprint", "strafe_left", "strafe_right", "walk_back", "jump_start", "jump_air", "jump_land", "crouch_idle", "crouch_walk", "talk_1", "wave", "sit_down", "sit_idle", "sit_stand_up", "pick_up", "punch_cross", "hit_front", "death")


@functools.lru_cache(maxsize=1)
def _data():
    with np.load(DATA / "clips.npz") as z:
        d = {k: z[k] for k in z.files}
    return d, json.loads(str(d.pop("meta")))


def names():
    return list(_data()[1])


def _steps(id, m):
    """Seconds at which the feet land in a loop. The last frame of a loop is its first one again, so a step may well fall on 0."""
    c = raw(id)
    n, out = m["frames"] - 1, {}
    for f, side in enumerate(("left", "right")):
        on = c["down"][:n, f]
        if not on.any():  # so fast that no foot ever rests: the moment it is lowest
            y = core.fk(core.template()[0], c["L"], c["root"])[1][:n, core.bones()[1][f"{side}_foot"], 1]
            on = np.arange(n) == int(np.argmin(y))
        t = [int(i) for i in np.nonzero(on & ~np.roll(on, 1))[0]]
        t = [a for k, a in enumerate(t) if k == 0 or a - t[k - 1] > .15 * core.FPS]
        if t:
            out[f"step_{side}"] = [round(a / core.FPS, 2) for a in t]
    return out


@functools.lru_cache(maxsize=1)
def _table():
    out = {}
    for k, m in _data()[1].items():
        s = (m["frames"] - 1) / core.FPS
        d = np.array(m["travel"])
        if m["loop"] and np.linalg.norm(d) > .05 and not k.startswith(("crawl", "climb", "swim")):
            m["events"] = {e: t for e, t in m["events"].items() if not e.startswith("step_")} | _steps(k, m)
        out[k] = {"label": m["label"], "group": GROUPS[m["group"]], "tags": tuple(m["tags"]) + (m["group"], "loop" if m["loop"] else "once"), "seconds": round(s, 2), "loop": m["loop"], "travel": m["travel"],
                  "speed": round(float(np.linalg.norm(d)) / s, 2) if m["loop"] and np.linalg.norm(d) > .05 else 0.0, "events": m["events"], "mood": m.get("mood"), "source": m["source"]}
    return out


def catalogue():
    """Every clip: label, group, tags, seconds, loop, travel (metres, x to the left, y up, z forward), speed of loops, events (seconds: hit, steps)."""
    return {k: dict(v) for k, v in _table().items()}


def find(name):
    """The id of the clip that is meant; ValueError with suggestions when nothing fits."""
    t = _table()
    k = re.sub(r"[^a-z0-9]+", "_", str(name).lower()).strip("_")
    if k in t:
        return k
    if k in WORDS:
        return WORDS[k]
    for q in (k[:-3], k[:-3] + "e", k[:-4]) if k.endswith("ing") else ():  # jumping, waving, sitting
        if q in t or q in WORDS:
            return WORDS.get(q, q)
    w = set(k.split("_"))
    alike = lambda own: .3 if any(len(b) > 3 and (b in a or len(a) > 3 and a in b) for a in w for b in own) else 0.0  # "moonwalk" is nearer to walking than to standing
    owns = {i: set(v["tags"]) | set(i.split("_")) for i, v in t.items()}
    rare = {a: .1 / max(sum(a in own for own in owns.values()), 1) for a in w}  # in "a sword fight" the sword says more: fewer clips have it
    score = {i: max(len(w & own) / len(w), alike(own)) + sum(rare[a] for a in w & own) - .01 * n / len(t) for n, (i, own) in enumerate(owns.items())}
    best = max(score, key=score.get)
    if score[best] > .6:
        return best
    if score[best] <= 0:  # nothing alike: what there is, by its kind
        kinds = {}
        for i, v in t.items():
            kinds.setdefault(v["group"], []).append(i)
        raise ValueError(f"There is no motion clip '{name}' and none like it. There are: " + "; ".join(f"{g}: {', '.join(x[:4])}{' ...' if len(x) > 4 else ''}" for g, x in kinds.items()) + ". All: find(kind=\"motions\") or find_options with kind motions.")
    near = [i for i in sorted(score, key=score.get, reverse=True)[:6] if score[i] > 0]
    raise ValueError(f"There is no motion clip '{name}'. Closest: {', '.join(near)}. All: find(kind=\"motions\") or find_options with kind motions.")


LEVEL = {"idle", "talk", "gesture", "move", "work", "sit"}  # groups in which people keep their eyes level
HANGING = {"walk_zombie", "walk_drunk", "roll", "cartwheel", "crawl", "climb_ladder", "climb_wall", "swim", "tread_water", "fall", "jump_air", "lie", "sleep_side", "get_up"}


def _level(L, most=9.0):
    """Neck and head lean to the side by at most so many degrees. Some recorded actors let the head hang by 20 to 45, which looks like a broken neck.
    The lean of the whole clip is scaled, so it stays as smooth as it was."""
    _, ix, up = core.bones()
    G, L = core.fk(core.template()[0], L, np.zeros((len(L), 3)))[0], L.copy()
    for n in ("neck", "head"):
        i = ix[n]
        lean = np.arcsin(np.clip(G[:, i, 1, 0], -1, 1))  # of the line from ear to ear against the horizon
        k = min(1.0, np.radians(most) / max(np.abs(lean).max(), 1e-6))
        G[:, i] = core.rot(G[:, i, :, 2] * (lean * (k - 1))[:, None]) @ G[:, i]
        L[:, i] = np.swapaxes(G[:, up[i]], -1, -2) @ G[:, i]
    return L


def _blades(L, loop=False, easy=6.0, share=.28, low=-8.0):
    """Shoulder blades rise with the arm, about a third of its way, not by themselves: recorded shoulders rode up to 60 degrees toward the ears and people had no neck.
    What is more than that is cut to a quarter. The upper arm keeps its direction."""
    _, ix, up = core.bones()
    J, L = core.template()[0], L.copy()
    G = core.fk(J, L, np.zeros((len(L), 3)))[0]
    for side in ("left", "right"):
        s = ix[side + "_shoulder"]
        C, d0 = np.swapaxes(G[:, up[s]], -1, -2), core.unit(J[s + 1] - J[s])
        d, u = core.dot(C @ G[:, s], d0), core.dot(C @ G[:, s + 1], core.unit(J[s + 2] - J[s + 1]))
        e = np.degrees(np.arcsin(np.clip(d[:, 1], -1, 1)) - np.arcsin(d0[1]))
        high = easy + share * np.maximum(np.degrees(np.arccos(np.clip(-u[:, 1], -1, 1))) - 40, 0)
        want = np.where(e > high, high + .25 * (e - high), np.where(e < low, low + .25 * (e - low), e))
        if np.abs(want - e).max() < .5:
            continue
        R = core.rot(core.soft(core.unit(np.cross(d, [0.0, 1, 0])) * np.radians(want - e)[:, None], 1.5, loop))
        new = G[:, up[s]] @ R @ C @ G[:, s]
        L[:, s], L[:, s + 1] = C @ new, np.swapaxes(new, -1, -2) @ G[:, s + 1]
    return L


def raw(id):
    """The stored clip on the average body"""
    d, meta = _data()
    m = meta[id]
    q = np.repeat(d[id + ".still"][None].astype(float), m["frames"], 0)
    q[:, d[id + ".move"]] = d[id + ".q"]
    q /= np.linalg.norm(q, axis=-1, keepdims=True)
    c = {k: v for k, v in m.items() if k in ("loop", "both", "head", "ground", "lock", "stance", "room", "rounds", "mood", "events")}
    c |= {"L": core.mat(q), "root": d[id + ".root"].astype(float), "down": np.unpackbits(d[id + ".down"], axis=0)[: m["frames"]].astype(bool)}
    if m["group"] != "weapon" or not m.get("both"):  # two hands on a gun were placed by hand
        c["L"] = _blades(c["L"], c["loop"])
    if m["group"] in LEVEL and id not in HANGING and not m.get("head"):
        c["L"] = _level(c["L"])
    if id + ".low" in d:
        c["low"] = d[id + ".low"].astype(float)
    return c


def _other_hand(c, side):
    """The clip with left and right changed when the hand on `side` does most of it, else None: somebody with a staff in the right hand waves with the left one"""
    names, at, _ = core.bones()
    J = core.template()[0]
    X = core.fk(J, c["L"].astype(float), c["root"].astype(float))[1]
    way = {s: float(np.linalg.norm(np.diff(X[:, at[s + "_hand"]] - X[:, at["spine_3"]], axis=0), axis=1).sum()) for s in ("left", "right")}
    if way[side] < 1.5 * way["left" if side == "right" else "right"]:
        return None
    swap = [at[n.replace("left_", "right_", 1) if n.startswith("left_") else n.replace("right_", "left_", 1) if n.startswith("right_") else n] for n in names]
    M = np.array([-1.0, 1, 1])
    return dict(c, L=c["L"][:, swap] * M[:, None] * M, root=c["root"] * M, travel=c["travel"] * M, down=c["down"][:, ::-1])


def clip(name, ch=None, root_motion=None):
    """dict(name, label, fps, loop, L (T, 64, 3, 3), root (T, 3) travel of the hips, travel, speed, down (T, 2) feet on the floor, events, mood) for a character.

    ch: hm.character.Character or None for the average body. root_motion: True keeps the way that loops cover, False holds everything in place,
    None (default): loops stay in place, single actions keep their way."""
    id = find(name)
    if ch is None or not hasattr(ch, "cached"):
        c = _fitted(id, ch)
    else:
        from .. import outfit

        thick = outfit.clothed(ch)[1]  # arms swing outside the coat
        c = ch.cached(f"motion.{id}", lambda: _fitted(id, ch, thick), float(np.abs(ch.shape.J).sum()), float(np.abs(ch.shape.V[::37]).sum()), float(thick.sum()))
    c = dict(c)
    if hasattr(ch, "cached"):
        from ..outfit import hold

        calm = _table()[id]["group"] in ("Standing", "Talking") or id.startswith(("walk", "strafe", "turn"))
        things = [it for it in hold.held(ch) if it.info.get("hand")] if _table()[id]["group"] == "Gestures" else []
        other = _other_hand(c, hold.side_of(things[0])) if len(things) == 1 else None
        if other:  # the free hand waves, points or salutes, the other one goes on holding
            c, calm = other, True
        c["L"] = hold.grip(c["L"], ch, calm)  # what is held stays in the fist
    n = len(c["L"])
    if root_motion is False or (root_motion is None and c["loop"]):
        way = c["travel"] if c["loop"] else c["travel"] * [1, 0, 1]
        c["root"] = c["root"] - way * np.linspace(0, 1, n)[:, None]
    return c


@functools.lru_cache(maxsize=1)
def _thighs():
    from .. import model

    b = model.base()
    w = np.asarray(b.weights[:, [i for i, n in enumerate(b.deform_names) if n.startswith(("left_leg", "right_leg"))]].sum(1)).ravel()
    return w > .5


def _fitted(id, ch, thick=None):
    c = raw(id)
    c["seated"] = id in SEATS and id != "type"  # there the hands belong over a desk
    if ch is None:
        J, V = core.template()
    else:
        if thick is not None and c["seated"]:  # the skirt of a jacket falls open there and trousers are tight: hands lie on the thigh, not on the air above it
            thick = np.where(_thighs(), np.minimum(thick, .008), thick)
        J, V = np.asarray(ch.shape.J, float), np.asarray(ch.shape.V if thick is None else ch.clad(thick), float)
    L, root = adapt.fit(c, J, V, room=c.get("room", True))
    if c["loop"]:
        L[-1] = L[0]
    t = _table()[id]
    way = root[-1] - root[0]
    s = (len(L) - 1) / core.FPS
    return {"name": id, "label": t["label"], "fps": core.FPS, "loop": c["loop"], "L": L, "root": root, "down": c["down"], "travel": way, "speed": float(np.linalg.norm(way)) / s if c["loop"] else 0.0, "events": t["events"], "mood": c.get("mood")}


def sample(ch, names=None, rig=None, root_motion=None, face=True):
    """[{name, label, fps, loop, joints (T, 64, 4) quaternions x y z w, root (T, 3) metres, morphs {shape: (T,)}, events, speed, travel}] for the exporters.

    names: list or text with commas; None or "all" = everything, "starter" = the 21 clips that most games need. face: blinks, eye movements and the mood of the action."""
    if names is None or (isinstance(names, str) and names.strip().lower() in ("all", "everything")):
        names = list(_table())
    elif isinstance(names, str):
        names = [x for x in re.split(r"[,;]+", names) if x.strip()]
    names = [y for x in names for y in (STARTER if str(x).strip().lower() == "starter" else (x,))]
    out, seen = [], set()
    for x in names:
        id = find(x)
        if id in seen:
            continue
        seen.add(id)
        c = clip(id, ch, root_motion)
        L, m = c["L"], None
        if face:
            f = _face(c, id, ch)
            m = f["morphs"]
            _, at, _ = core.bones()
            L = L.copy()
            eyes = core.rot(np.stack([-f["eyes"][:, 1], f["eyes"][:, 0], 0 * f["eyes"][:, 0]], 1))
            L[:, at["left_eye"]] = L[:, at["right_eye"]] = eyes
        x = {"name": id, "label": c["label"], "fps": c["fps"], "loop": c["loop"], "joints": core.quat(L).astype(np.float32), "root": c["root"].astype(np.float32), "morphs": m,
             "events": c["events"], "speed": round(c["speed"], 3), "travel": [round(float(v), 3) for v in c["travel"]]}
        if (way := _moves(c, ch)) is not None:
            x["moves"] = way
        if ch is not None and (s := seat(ch, id, c["root"])):
            x["seat"] = {"top": round(float(s["top"]), 3), "centre": [round(float(v), 3) for v in s["centre"]], "size": [round(float(v), 3) for v in s["size"]]}
        out.append(x)
    return out


def _moves(c, ch=None):
    """[x, z] metres by which a single action leaves its place (a lunge, a roll, a fall), or None. Who sits down does not: the hips go back and the feet stay."""
    if c["loop"]:
        return None
    _, at, _ = core.bones()
    F = [at[n] for n in ("left_foot", "left_toe_base", "right_foot", "right_toe_base")]
    _, X = core.fk(core.template()[0] if ch is None else np.asarray(ch.shape.J, float), c["L"][[0, -1]], c["root"][[0, -1]])
    feet, hips = (X[1, F] - X[0, F]).mean(0)[[0, 2]], (c["root"][-1] - c["root"][0])[[0, 2]]
    return [round(float(v), 3) for v in hips] if np.hypot(*feet) > .12 and feet @ hips > 0 else None


SEATS = {"sit_down": "sit", "sit_idle": "sit", "sit_talk": "sit", "sit_stand_up": "sit", "type": "sit_desk"}  # clips on a chair, and the pose that knows how high it is


def seat(ch, id, root, thick=None):
    """The chair that fits this person in such a clip: {"top" its height, "centre" (x, z), "size" (width, depth)}, metres from the character's own place; None for other clips"""
    from .. import outfit, poses

    if id not in SEATS:
        return None
    p = poses.pose({"pose.name": SEATS[id], "pose.variation": 0.0}, ch.shape.J, ch.clad(outfit.clothed(ch)[1] if thick is None else thick))
    x, y, z = np.asarray(root, float)[np.argmin(np.asarray(root)[:, 1])] - np.asarray(p.root)
    return dict(p.seat, top=p.seat["top"] + y, centre=(p.seat["centre"][0] + x, p.seat["centre"][1] + z))


def _face(c, id, ch):
    """Blinks and the mood that belongs to an action"""
    from .. import poses

    T = len(c["L"])
    sec = (T - 1) / core.FPS
    seed = sum(map(ord, id)) + int(getattr(ch, "seed", 0) or 0) % 1000
    mood = c["mood"]
    shut = mood in ("sleeping",) or (mood == "dead")
    f = alive(sec, seed, loop=c["loop"], blinks=sec > 1.6 and not shut, frames=T)
    m, w = f["morphs"], np.ones(T)
    if mood == "dead" and not c["loop"]:  # pain first, then nothing
        w = core.ease(np.linspace(-.6, 1.4, T))
        for k, v in poses.mood("pain", .8).items():
            m[k] = np.maximum(m.get(k, 0), v * (1 - w))
    elif not c["loop"] and mood:
        x = np.linspace(0, sec, T)
        w = core.ease(x / .25) * core.ease((sec - x) / .35)
    if mood:
        for k, v in poses.mood(mood, .8).items():
            m[k] = np.clip(np.maximum(m.get(k, 0), v * w), 0, 1)
    if shut:
        f["eyes"] = f["eyes"] * 0
        m = {k: v for k, v in m.items() if not k.startswith("eyeLook")}
    if id.startswith("talk") or id == "sit_talk":  # the lips move with the hands: speech without meaning, in a loop
        s = speak([(q, i * .13, i * .13 + .13) for i, q in enumerate(_babble(sec, seed))], mood=None, eyes=False, seed=seed)["morphs"]
        e = core.ease(np.linspace(0, sec, T) / .2) * core.ease((sec - np.linspace(0, sec, T)) / .2)
        for k, v in s.items():
            v = np.resize(np.pad(v, (0, max(T - len(v), 0))), T) * e * .8
            m[k] = np.clip(np.maximum(m.get(k, 0) * (.7 if k.startswith("mouth") else 1), v), 0, 1)
    f["morphs"] = {k: np.asarray(v, np.float32) for k, v in m.items()}
    return f


def _babble(sec, seed):
    rng = np.random.default_rng(seed)
    out = []
    while len(out) * .13 < sec - .3:
        for _ in range(int(rng.integers(3, 7))):
            out += [str(rng.choice(["PP", "DD", "nn", "SS", "kk", "FF", "TH", "RR"])), str(rng.choice(["aa", "E", "I", "O", "U"]))]
        out += ["sil"] * 2
    return out[: max(int(sec / .13) - 1, 1)]


def sources(names=None):
    """The entries of data/motion/SOURCES.json that the given clips need (all without names), for credits"""
    s = json.loads((DATA / "SOURCES.json").read_text(encoding="utf-8"))
    used = " ".join(_table()[find(n)]["source"] for n in (names or _table()))
    return [e for e, k in zip(s, ("ACCAD", "Quaternius", "self-made")) if k in used]


def preview(ch, name, out, tier=4, **kw):
    """A film (.mp4) or a strip of eight frames (.jpg .png) of a clip on this character's body"""
    from . import film as p

    out = str(out)
    return p.film(ch, find(name), out, **kw) if out.lower().endswith((".mp4", ".webm", ".mov")) else p.save(out, p.strip(ch, find(name), **kw))
