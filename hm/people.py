"""Believable people out of the blue, families, mixtures and crowds. Everything returns a spec (a small dict) for `hm.api.create`.

    randomize(seed=7)                                              an everyday adult: size, face, colours, hair and clothes that belong together
    randomize(sex="female", age=(30, 45), theme="winter")          wishes are controls or words; (low, high) = anything between, [a, b] = one of them
    randomize(like=anna, keep=("face", "body"))                    the same person with new hair, clothes and make-up
    crowd(12, "medieval village", seed=3)                          different people who belong together, with sensible roles
    mix(a, b, .3)  child(mother, father, seed)  sibling(a, seed)  parent(a, seed)  older(a, 25)

The same seed gives the same person. Everybody is 18 or older. Tables of names, colours, hairstyles, clothes and themes: hm/people_tables.py.
"""
from __future__ import annotations

import functools
import math
import re
import secrets
import zlib

import numpy as np

from . import people_tables as T
from . import registry, scenes

GROUPS = {  # what `keep` understands -> beginnings of control names; sections of the control list in capitals
    "face": ("identity.face_seed", "identity.face_mix", "identity.distinct", "identity.asymmetry", "identity.attractive", "Face"), "sex": ("identity.sex",), "age": ("identity.age",), "ancestry": tuple("identity." + k for k in T.WORLD), "body": ("Body",),
    "skin": ("skin.", "wrinkles.", "freckles.", "moles.", "marks."), "eyes": ("eyes.",), "teeth": ("teeth.", "gums.", "tongue.", "mouth."), "hair": ("hair.", "bodyhair."), "beard": ("beard.",), "brows": ("brows.", "lashes."), "scars": ("scar.", "scars."), "tattoos": ("tattoo",),
    "makeup": ("Makeup", "nails.", "toenails.", "face_paint."), "outfit": ("Clothes",), "pose": ("Pose",),
}
GROUPS["clothes"], GROUPS["identity"] = GROUPS["outfit"], ("identity.",)
PERSON = ("sex", "age", "ancestry", "face", "body", "skin", "eyes", "teeth", "brows", "scars", "tattoos")  # what stays when only the styling changes


# ---------------------------------------------------------------- small helpers
@functools.lru_cache(maxsize=1)
def _controls():
    P = registry.params()
    return P, registry.defaults(), {p.id: set(c[0] for c in p.choices) for p in P.values() if p.kind == "choice"}


def _in(group):
    P = _controls()[0]
    marks = GROUPS[group]
    return [k for k, p in P.items() if any(p.section == m if m[0].isupper() else k.startswith(m) for m in marks)]


def _table(text):
    """'bob 6 pixie 3' -> {'bob': 6.0, 'pixie': 3.0}"""
    t = text.split()
    return {t[i]: float(t[i + 1]) for i in range(0, len(t) - 1, 2)}


def _pick(r, table):
    if isinstance(table, str):
        table = _table(table)
    if not isinstance(table, dict):
        return table[int(r.integers(len(table)))]
    w = np.array(list(table.values()), float)
    return list(table)[int(np.searchsorted(np.cumsum(w) / w.sum(), r.random(), side="right").clip(0, len(w) - 1))]


def _bell(r, mean, sd, lo=-1e9, hi=1e9):
    return float(np.clip(mean + sd * np.clip(r.standard_normal(), -2.6, 2.6), lo, hi))


def _values(spec):
    """All control values of a spec, a preset name, words or a Character"""
    if hasattr(spec, "values") and hasattr(spec, "spec"):
        return dict(spec.values), spec.name, spec.seed
    if isinstance(spec, str):
        from . import api

        spec = api.read(spec)
    vals, _ = registry.resolve(spec)
    return vals, str(spec.get("name") or "Humanoid"), int(spec.get("seed") or 0)


def _character(vals, name="Humanoid", seed=0):
    from .character import Character

    return Character({"name": name, "seed": seed}, values=dict(vals))


def _spec(vals, name, seed, **more):
    """Only what differs from the defaults, checked against the controls that exist here"""
    P, D, C = _controls()
    vals = {k: v for k, v in vals.items() if k in P and not (P[k].kind == "choice" and v not in C[k])}
    for k in ("body.type", "face.shape", "nose.shape", "eyes.shape", "lips.shape", "jaw.shape"):  # nothing that could not be seen
        if vals.get(k, "natural") == "natural":
            vals.pop(k + "_amount", None)
    if vals.get("beard.style") == "none":
        vals = {k: v for k, v in vals.items() if k == "beard.style" or not k.startswith("beard.")}
    for k, v in vals.items():
        p = P[k]
        if p.kind == "slider":
            vals[k] = float(min(max(float(v), p.min), p.max))
        elif p.kind == "int":
            vals[k] = int(min(max(int(v), p.min), p.max))
    return {"humanoid": 1, "name": name, "seed": int(seed)} | more | {"params": registry.compact(vals)}


def name_for(r, vals):
    """A made-up name that fits sex and origin"""
    a = {k: vals.get("identity." + k, 0) for k in T.NAMES}
    k = _pick(r, a) if sum(a.values()) > 0 else _pick(r, T.WORLD)
    first = T.NAMES[k][0 if vals.get("identity.sex", 0) < .5 else 1].split()
    last = T.NAMES[_pick(r, a) if sum(a.values()) > 0 else k][2].split()
    return f"{first[int(r.integers(len(first)))]} {last[int(r.integers(len(last)))]}"


# ---------------------------------------------------------------- a body, a face, colours
def _origin(r):
    a = {_pick(r, T.WORLD): 1.0}
    if r.random() < .17:  # two different roots
        b = _pick(r, T.WORLD)
        if b not in a:
            w = round(float(r.uniform(.3, .7)), 2)
            a = {next(iter(a)): w, b: round(1 - w, 2)}
    return a


def _age(r):
    lo, hi = _pick(r, {(18, 30): 25, (30, 40): 20, (40, 50): 18, (50, 60): 16, (60, 70): 12, (70, 88): 9})
    return float(round(r.uniform(lo, hi)))


def _shared(anc, key):
    """The table of a person's origins, blended"""
    out = {}
    for k, w in anc.items():
        t = T.ORIGIN[k][key]
        s = sum(t.values())
        for c, x in t.items():
            out[c] = out.get(c, 0) + w * x / s
    return out


def _body(r, v, anc, role):
    sex, age = v["identity.sex"], v["identity.age"]
    m = sex > .5
    tall = sum(w * T.ORIGIN[k]["tall"] for k, w in anc.items())
    old = max(age - 45, 0)
    h = _bell(r, 163.5 + 13 * sex + tall, 6.4 + .7 * sex, 146, 203) - .11 * old
    fit = _bell(r, .10 * m - .006 * old, .27, -.8, .9)
    trained = r.random() < .16 * (1 - min(old / 40, 1))
    if trained:
        fit += r.uniform(.35, .7)
    mean = np.interp(age, [18, 30, 45, 60, 75, 90], [22.4, 24.0, 25.8, 26.6, 25.9, 24.2]) + .4 * m
    b = float(np.clip(math.exp(math.log(mean) + (.15 if not trained else .07) * np.clip(r.standard_normal(), -2.1, 2.4)), 17.2, 41))
    if "bmi" in role:
        b = r.uniform(*role["bmi"])
    if "muscle" in role:
        fit = r.uniform(*role["muscle"])
    if fit > .5 and b < 21.5:  # muscles weigh something
        b = 21.5 + (fit - .5) * 5
    v |= {"body.height": round(h, 1), "body.bmi": round(float(b), 1), "body.muscle": round(float(fit), 2), "body.type": _pick(r, "natural 74 slim 3 athletic 3 stocky 4 lanky 4 swimmer 1 runner 2 heavyset 2 rectangle 3" if m else "natural 70 curvy 6 hourglass 5 pear 6 rectangle 4 petite 3 slim 3 apple 2 dancer 1")}
    v["body.type_amount"] = round(r.uniform(.35, .8), 2)
    for k, sd in (("shoulders.width", .20), ("shoulders.slope", .22), ("hips.width", .20), ("waist.width", .15), ("body.leg_ratio", .22), ("arms.length", .16), ("neck.length", .20), ("glutes.size", .20), ("glutes.projection", .2), ("belly.size", .14), ("hands.size", .20), ("feet.size", .18), ("legs.calf_size", .2), ("torso.length", .15), ("chest.width", .15), ("body.frame", .2)):
        v[k] = round(_bell(r, 0, sd, -.6, .6), 2)
    if not m:
        v["chest.bust"], v["chest.bust_sag"] = round(_bell(r, .02, .34, -.7, .8), 2), round(_bell(r, .006 * old, .16, -.3, .6), 2)


def _face(r, v, anc, role):
    sex, age = v["identity.sex"], v["identity.age"]
    v |= {"identity.face_seed": int(r.integers(1, 2**31 - 1)), "identity.distinct": round(_bell(r, .86, .12, .5, 1.25), 2), "identity.attractive": round(float(r.beta(2.0, 3.6)), 2), "identity.asymmetry": round(_bell(r, 1.05, .25, .4, 1.9), 2), "face.masculine": round(_bell(r, 0, .11, -.3, .3), 2),
          "face.age_effect": round(_bell(r, 1, .17, .6, 1.4), 2)}
    # skin
    fair = anc.get("european", 0)
    v |= {"skin.tone_shift": round(_bell(r, 0, .16, -.5, .5), 2), "skin.undertone": round(_bell(r, 0, .3, -.8, .8), 2), "skin.redness": round(_bell(r, .02, .2, -.5, .6), 2), "skin.pores": round(_bell(r, .10 * sex + .003 * (age - 40), .25, -.6, .7), 2), "skin.texture": round(_bell(r, .1 * sex, .22, -.6, .6), 2), "skin.oil": round(_bell(r, 0, .25, -.6, .6), 2),
          "moles.amount": round(float(np.clip(r.gamma(3, .09), .05, .8)), 2), "marks.dark_circles": round(_bell(r, .24 + .12 * anc.get("south_asian", 0), .2, -.1, .9), 2), "wrinkles.amount": round(_bell(r, 0, .22, -.6, .6), 2), "marks.capillaries": round(float(np.clip(.03 + .004 * (age - 25) * fair + .05 * r.random(), 0, .5)), 2)}
    if r.random() < .26 * (age < 30) + .06 * (age < 45):
        v["marks.acne"] = round(r.uniform(.08, .38), 2)
    if r.random() < .06:
        v["marks.acne_scars"] = round(r.uniform(.15, .5), 2)
    if fair > .5 and age > 32 and r.random() < .08:
        v["marks.rosacea"] = round(r.uniform(.15, .5), 2)
    if r.random() < .05:
        k = _pick(r, "scar.brow 3 scar.cheek 2 scar.chin 3 scar.lip 1.5 scar.forehead 2 scar.nose 1")
        v[k], v["scars.side"] = round(r.uniform(.3, .7), 2), _pick(r, ("left", "right"))
    if r.random() < .05 + .06 * (sex < .5):
        v["marks.beauty"] = _pick(r, "left_cheek 3 right_cheek 3 above_lip_left 2 above_lip_right 2 chin_left 1 jaw_left 1 jaw_right 1 under_eye_left 1")
    if r.random() < .012:
        v["marks.vitiligo" if anc.get("african", 0) + anc.get("south_asian", 0) > .5 else "marks.birthmark"] = .35 if anc.get("african", 0) + anc.get("south_asian", 0) > .5 else _pick(r, ("cafe_au_lait", "neck", "forehead"))
    # colours that belong together
    v["hair.color"] = _pick(r, _shared(anc, "hair"))
    light = {"blond", "ash_blond", "light_blond", "honey", "strawberry", "dark_blond", "ginger", "red"}
    eyes = _shared(anc, "eyes")
    if v["hair.color"] in light:  # fair hair and light eyes come together
        eyes = {k: x * (2.6 if T.EYE_LIGHT[k] > .55 else .45) for k, x in eyes.items()}
        v["skin.tone_shift"] = round(v["skin.tone_shift"] - .12, 2)
    v["eyes.color"] = _pick(r, eyes)
    red = v["hair.color"] in ("ginger", "red", "strawberry", "auburn")
    if r.random() < (.72 if red else .20 * fair + .05):
        v["freckles.amount"], v["freckles.spread"] = round(float(np.clip(r.gamma(2.2, .14 if red else .08), .05, .8)), 2), round(r.uniform(.2, .8), 2)
    v |= {"eyes.limbal_ring": round(float(np.clip(1.25 - .008 * age + .2 * r.standard_normal(), .3, 1.7)), 2), "eyes.veins": round(float(np.clip(.2 + .003 * age + .08 * r.standard_normal(), .05, .7)), 2), "eyes.pattern_seed": int(r.integers(1, 10**6)), "eyes.pupil_size": round(_bell(r, .12 - .005 * (age - 30), .18, -.5, .5), 2)}
    if age > 62 and r.random() < .3:
        v["eyes.arcus"] = round(r.uniform(.2, .8), 2)
    # teeth
    v |= {"teeth.whiteness": round(_bell(r, .1 - .007 * max(age - 30, 0), .25, -.8, .7), 2), "teeth.crooked": round(float(np.clip(r.gamma(2, .1), .02, .7)), 2), "teeth.wear": round(float(np.clip(.05 + .006 * (age - 18) + .06 * r.standard_normal(), 0, .7)), 2)}


# ---------------------------------------------------------------- hair, make-up, clothes
def coily(anc):
    return anc.get("african", 0) + .10 * anc.get("latin", 0) > .42


def _stage(age):
    return 0 if age < 34 else 1 if age < 57 else 2


def _known(ids, control):
    C = _controls()[2].get(control, set())
    return {k: w for k, w in ids.items() if k in C} if isinstance(ids, dict) else [k for k in ids if k in C]


def _hair(r, v, anc, role):
    sex, age, stage = v["identity.sex"], v["identity.age"], _stage(v["identity.age"])
    s = "f" if sex < .5 else "m"
    table = _table(T.HAIR[s, int(coily(anc))][stage])
    wish = role.get("hair_" + s)
    if wish:
        fits = [k for k in wish if k in table]
        if coily(anc) and not fits:  # a mohawk or a bun works on all hair, straight cuts do not
            wish = [k for k in wish if k not in ("long_straight", "hime", "curtains", "long_men", "messy_medium", "bedhead")] or list(table)
        table = {k: table.get(k, 2.0) for k in wish}
    if role.get("old") and not wish:  # before clippers
        table = {k: w * (.1 if "fade" in k or k in ("undercut", "faux_hawk", "quiff", "spiky", "textured_crop", "skin_fade", "asymmetric_bob", "beach_waves", "bubble_ponytail", "blowout", "buzz", "flat_top") else 1) for k, w in table.items()} | ({"messy_medium": 6, "long_men": 5, "bedhead": 6, "bowl": 1.5} if s == "m" and not coily(anc) else {"single_braid": 6, "crown_braid": 5, "low_bun": 6, "double_braids": 2} if s == "f" and not coily(anc) else {})
    table = _known(table, "hair.style") or {"auto": 1}
    v["hair.style"] = _pick(r, table)
    v |= {"hair.length": round(_bell(r, 0, .2, -.5, .5), 2), "hair.density": round(_bell(r, 0, .2, -.5, .4), 2), "hair.volume": round(_bell(r, 0, .2, -.45, .5), 2), "hair.hairline": round(_bell(r, 0, .22, -.5, .5), 2), "hair.color_variation": round(r.uniform(.25, .6), 2), "hair.sun": round(r.uniform(.05, .5), 2),
          "hair.messiness": round(r.uniform(.03, .12) if role.get("tidy") else r.uniform(.08, .32), 2), "hair.flyaways": round(r.uniform(.12, .3) if role.get("tidy") else r.uniform(.22, .5), 2)}
    if not coily(anc) and v["hair.style"] not in ("buzz", "shaved", "bald"):
        a = anc.get("asian", 0)
        v["hair.texture"] = _pick(r, {"auto": 60, "straight": 12 + 30 * a, "wavy": 18 * (1 - a), "curly": 6 * (1 - a)})
    # grey, and what people do about it
    v["hair.grey"] = round(_bell(r, 0, .25, -.6, .6), 2)
    if s == "f" and age > 42 and r.random() < np.interp(age, [42, 55, 80], [.55, .5, .2]) and not role.get("old"):
        v["hair.grey"] = -1.0
        v["hair.root_length"] = round(max(0.0, r.uniform(-.1, .15)), 2)
    elif s == "f" and age < 60 and not role.get("old"):
        x = r.random()
        if x < .10 and not coily(anc) and v["hair.color"] in ("brown", "light_brown", "dark_blond", "ash_brown", "chestnut", "dark_brown"):
            v["hair.streaks"], v["hair.streak_style"], v["hair.streak_color"] = round(r.uniform(.25, .6), 2), _pick(r, ("fine", "face")), "#c9a26e"
        elif x < .16 and not role.get("tidy") and age < 38:
            v["hair.color"] = _pick(r, "dyed_black 3 cherry 3 copper 4 platinum 3 burgundy 3 pastel_pink 1 teal .6 purple .7 blue .5 lavender .6")
            v["hair.root_length"] = round(r.uniform(.05, .3), 2)
    # brows, beard
    if s == "f":
        v["brows.style"], v["brows.thickness"] = _pick(r, "auto 35 natural 22 soft 14 high_arch 6 tapered 7 straight 6 feathered 7 rounded 3"), round(_bell(r, -.05, .22, -.6, .5), 2)
    else:
        v["brows.style"], v["brows.thickness"] = _pick(r, "auto 42 natural 30 thick 9 bushy 5 straight 7 flat_thick 4"), round(_bell(r, .08, .24, -.5, .7), 2)
        t = _table(T.BEARD[0 if age < 26 else 1 if age < 50 else 2])
        a = anc.get("asian", 0)
        t = {k: w * (1 + 1.6 * a if k in ("none", "shadow") else 1 - .75 * a) for k, w in t.items()}
        if role.get("tidy"):
            t = {k: w * (1 if k in ("none", "shadow", "stubble", "short", "moustache", "goatee") else .25) for k, w in t.items()}
        if role.get("beard"):
            t = {k: 1 for k in role["beard"]}
        v["beard.style"] = _pick(r, _known(t, "beard.style") or {"auto": 1})
        v |= {"beard.density": round(_bell(r, 0, .22, -.6, .5), 2), "beard.patchiness": round(float(np.clip(r.gamma(2, .1), 0, .7)), 2), "beard.shadow": round(_bell(r, 0, .3, -.7, .7), 2), "bodyhair.amount": round(_bell(r, -.25 * a, .35, -1, .9), 2)}


def _makeup(r, v, role):
    if v["identity.sex"] >= .5:
        want = role.get("makeup") if isinstance(role.get("makeup"), list) else None
        if want and r.random() < .3:
            v["makeup.look"] = _pick(r, [k for k in want if k in ("none", "goth", "cyberpunk", "neon", "warrior", "kohl", "zombie", "vampire", "grunge")] or ["none"])
        return
    want = role.get("makeup", "daily")
    if v["identity.age"] > 70 and want == "daily" and r.random() < .5:
        want = "bare"
    v["makeup.look"] = _pick(r, _known(_table(T.MAKEUP[want]) if isinstance(want, str) else list(want), "makeup.look") or ["none"])
    v["makeup.amount"] = round(r.uniform(.65, 1.0), 2)
    if want not in ("bare",) and not role.get("old"):
        n = _pick(r, T.NAILS)
        if n != "none":
            v["nails.color"], v["nails.finish"] = n, _pick(r, ("cream", "gloss"))
        v["nails.length"] = round(float(np.clip(r.gamma(1.6, 1.4), .3, 9)), 1)


@functools.lru_cache(maxsize=1)
def _wardrobe():
    from .outfit import library

    cat = library.catalogue()
    kind = {}
    for k, i in cat.items():
        i = i if isinstance(i, dict) else i.info
        m = i.get("maps") or {}
        kind[k] = ("photo" if "color" in m and "mask" not in m else "dye", i["slot"], i.get("cut", "any"))
    return kind, {v[2]: k for k, v in library.SLOTS.items()}


def _outfit(r, v, line, role, season):
    """One line of the outfit tables -> clothes controls"""
    kind, slots = _wardrobe()
    pal = _pick(r, T.PALETTES)
    leather, used = _pick(r, T.LEATHERS), {}
    for part in line.split():
        pre, _, rest = part.partition("=")
        rest, _, chance = rest.partition("?")
        if pre not in slots or chance and r.random() * 100 >= float(chance):
            continue
        opts = [o.partition(":") for o in rest.split(",")]
        if v["identity.sex"] > .5:  # lines for everybody: men get the piece that is cut for them
            opts = [(T.FOR_MEN.get(i, i), "", c) for i, _, c in opts]
        opts = [(i, c) for i, _, c in opts if i in kind and kind[i][1] == slots[pre]]
        if opts:
            used[pre] = opts[int(r.integers(len(opts)))]
    for pre, (item, colour) in used.items():
        v[pre + ".item"] = item
        photo = kind[item][0] == "photo"
        x = r.random()
        if colour:
            v[pre + ".color"] = registry.parse_color(colour)
        elif item in ("shoulder_bag",) or pre in ("shoes", "belt", "gloves") and not photo:
            sole = "sneaker" in item or "running" in item
            c = _pick(r, T.SOLES if sole else T.LEATHERS) if pre == "shoes" and sole else leather
            if item.startswith("heels"):  # tan pumps look like bare feet
                c, x = _pick(r, {"#141416": 5, "#26222b": 2, "#5a1a22": 1.5, "#22304a": 1.5, "#d9d2c4": 1.5, pal[3]: 1.5}), 0
            if x < .75:
                v[pre + ".color"] = c
        elif "jeans" in item or "denim" in item:
            c = _pick(r, T.DENIM)
            if c and not photo:
                v[pre + ".color"] = c
        elif photo or pre in ("earrings", "necklace", "bracelet", "ring", "piercing", "watch", "glasses", "armor", "held", "held_left", "back", "tights", "socks", "undertop", "underwear"):
            continue
        elif pre in ("bottom",):
            if x < .8:
                v[pre + ".color"] = _pick(r, {pal[0]: 5, pal[1]: 3, pal[2]: 1 if season == "summer" else .3, "#17181b": 2})
        elif pre in ("top",):
            v[pre + ".color"] = _pick(r, {pal[2]: 4, pal[3]: 3, pal[4]: 1.4, "#17181b": 1.6, pal[1]: 1.6, "#f3f2ee": 2})
        elif pre in ("jacket", "layer"):
            if x < .7:
                v[pre + ".color"] = _pick(r, {pal[0]: 4, pal[1]: 3, pal[3]: 1.5, pal[4]: 1})
        elif pre == "dress":
            if x < .45 and not any(w in item for w in ("suit", "tuxedo", "swim", "bikini", "leopard", "denim", "scifi", "racing")):
                v[pre + ".color"] = _pick(r, {pal[3]: 4, pal[4]: 2, pal[0]: 3, pal[2]: 1})
        elif x < .7:
            v[pre + ".color"] = _pick(r, {pal[0]: 3, pal[3]: 3, pal[1]: 2, pal[4]: 1})
    for pre in ("top", "bottom", "jacket", "layer"):  # worn clothes are never quite new
        if pre in used:
            v[pre + ".fade"] = round(max(0.0, _bell(r, .10, .10, 0, .4)), 2)
    if "dress" not in used and "top" not in used and "undertop" not in used and v["identity.sex"] < .5:
        v["undertop.item"] = "sports_bra"
    if v.get("bottom.item") and "shorts" not in v["bottom.item"] and "socks.item" not in v and used.get("shoes", ("",))[0] and not any(k in used["shoes"][0] for k in ("sandal", "flip", "heels", "flats", "slipper")):
        v["socks.item"] = "socks_crew"
    v["outfit.look"] = "underwear"  # nothing else is added automatically


def _style(r, v, anc, role, season):
    s = "f" if v["identity.sex"] < .5 else "m"
    _hair(r, v, anc, role)
    _makeup(r, v, role)
    clothes = role.get("clothes") or {}
    lines = clothes.get(s) or clothes.get("u") or next(iter(clothes.values()), None)
    if lines:
        _outfit(r, v, lines[int(r.integers(len(lines)))], role, season)
    if "glasses.item" not in v and not role.get("old") and not role.get("bare") and r.random() < role.get("glasses", np.interp(v["identity.age"], [18, 45, 70], [.16, .27, .42])) and "mask.item" not in v:
        v["glasses.item"] = _pick(r, "glasses_classic 5 glasses_slim 3 glasses_halfrim 2.5 glasses_rimless 2 glasses_angular 1.5")
    if s == "f" and "earrings.item" not in v and r.random() < .38 and not role.get("bare"):
        v["earrings.item"] = _pick(r, "earrings_studs 5 earrings_hoops_small 4 earrings_pearl 2")
    if "tattoo1.design" not in v and not role.get("old") and r.random() < .13 * (v["identity.age"] < 58):
        v["tattoo1.design"], v["tattoo1.place"] = _pick(r, "rose 3 mandala 2 geometric 2 feather 2 stars 1 moon 1 compass 2 tribal 2 lotus 1.5 anchor 1 polynesian 1.5 snake 1"), _pick(r, "forearm_left 4 forearm_right 4 upper_arm_left 3 upper_arm_right 3 calf_left 1.5 shoulder_right 1 neck_back .6 hand_left .5")
        v["tattoo1.faded"] = round(r.uniform(.1, .5), 2)
    for k, x in (role.get("set") or {}).items():
        x = _pick(r, x) if isinstance(x, list) else round(float(r.uniform(*x)), 2) if isinstance(x, tuple) else x
        if k == "hair.color" and x != "auto" and x not in ("white",) and k in v and r.random() < .25:
            continue
        if not (k in ("hair.color", "eyes.color") and x == "auto"):
            v[k] = x
    for k, c in (("mood", "expression.mood"), ("pose", "pose.name")):
        if role.get(k):
            v[c] = _pick(r, role[k])
    if v.get("expression.mood", "neutral") not in ("neutral",):
        v["expression.strength"] = round(r.uniform(.6, .95), 2)
    v |= {"pose.mirror": bool(r.random() < .5), "pose.head_turn": round(_bell(r, 0, .05, -.15, .15), 2), "pose.head_tilt": round(_bell(r, 0, .06, -.2, .2), 2)}


# ---------------------------------------------------------------- themes
def themes():
    """{name: roles} of the ready-made themes. crowd() and randomize(theme=...) also understand a place and a time: hm/scenes.py"""
    return {k: [q[1] for q in t["roles"]] for k, t in T.THEMES.items()}


def _of(theme):
    return T.THEMES.get(theme) or scenes.MADE[theme]


def _theme(name, era=None):
    """The theme a text means: one of the ready-made ones, or people of a place and a time ("street market in 1890")"""
    return read_theme(name, era)[0]


def read_theme(name, era=None):
    """(theme, how sure that is: 1 it was said so, 0 only one word of it fits)"""
    if era in (None, "", "modern", "today", "now") and (name in T.THEMES or name in scenes.MADE):
        return name, 1
    n = " ".join(re.findall(r"[a-z0-9]+", str(name).lower().replace("_", " ").replace("-", " ")))
    if n in T.THEMES and era in (None, "", "modern", "today", "now"):
        return n, 1
    scene = scenes.read(name, era)
    if scene and scene[1]:  # a time was named
        return scenes.make(scene), 1
    best, score = None, 0
    whole = [k for k in T.THEMES if set(k.split()) <= set(n.split())]  # "a busy hospital"
    if whole and not (scene and scene[0] in ("market", "harbour", "airport", "station")):
        return max(whole, key=len), 1
    if scene and scene[0]:
        return scenes.make(scene), 1
    for k, t in T.THEMES.items():
        words = set((k + " " + t["words"]).replace("-", " ").split())
        s = sum((2 if w in k.split() else 1) for w in n.split() if w in words or w.rstrip("s") in words or w + "s" in words)
        s += sum(1.5 for q in t["roles"] if q[1] in n)
        if s > score:
            best, score = k, s
    if best is None:
        raise ValueError(f"There is no theme '{name}'. Themes: {', '.join(T.THEMES)}. Or a place and a time in words: {', '.join(k for k in scenes.PLACES if k not in T.THEMES)}, for example \"street market in 1890\", \"harbour 1700\", \"train station 1940s\", \"fantasy tavern\".")
    return best, 1 if score > 2 else 0


def _role(q):
    w, label, women, ages, clothes, more = q
    return dict(label=label, women=women, ages=ages, clothes=clothes) | more


def _any(r, v):
    if isinstance(v, tuple) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):
        x = r.uniform(*v)
        return round(x) if all(isinstance(q, int) for q in v) else round(float(x), 3)
    return _pick(r, list(v)) if isinstance(v, (list, set, tuple)) and len(v) else v


def _wishes(r, wishes):
    """{word or control: value} -> (values, the controls that were asked for)"""
    P, D, _ = _controls()
    said = {}
    for k, v in wishes.items():
        said[registry.locate(k) or k] = _any(r, v)
    if not said:
        return {}, set()
    probe = dict(D) | {"identity.sex": .4999, "identity.age": 28.125}  # odd numbers: whatever is different afterwards was asked for
    vals, notes = registry.resolve({"params": said}, base=probe)
    bad = [m["message"] for m in notes if m["level"] == "error"]
    if bad:
        raise ValueError(bad[0])
    asked = {k for k in vals if vals[k] != probe[k]} | {k for k in said if k in P}
    return vals, asked


# ---------------------------------------------------------------- the public functions
def randomize(seed=None, like=None, keep=None, theme=None, role=None, **wishes):
    """A believable adult. `like`: a person to start from; without `keep` the new one is of the same kind (sex, origin, about the same age and build),
    with keep=("face", "body", "skin", "eyes", "hair", "outfit" ...) those things stay exactly and the rest is new; keep="person" changes only the styling."""
    seed = int(secrets.randbelow(2**31 - 1) + 1) if seed is None else abs(int(seed)) % (2**31 - 1) + (int(seed) % (2**31 - 1) == 0)
    r = np.random.default_rng([seed, 20])
    era = wishes.pop("era", None)
    theme = _theme(theme or "street", era) if theme or era else None
    th = _of(theme or "city street")
    want, asked = _wishes(r, wishes)
    old, name = (None, None)
    if like is not None:
        old, name, _ = _values(like)
    keep = {"person": PERSON, "style": ("hair", "beard", "makeup", "outfit")}.get(keep, (keep,)) if isinstance(keep, str) else tuple(keep or ())
    for k in keep:
        if k not in GROUPS:
            raise ValueError(f"keep does not know '{k}'. It knows: person, style, {', '.join(GROUPS)}.")
    stay = {c for k in keep for c in _in(k)} if old else set()
    v = {}
    fixed = lambda c: want[c] if c in asked else old[c] if old and (c in stay or not keep) else None
    # who
    sex = fixed("identity.sex")
    roles = [_role(q) | {"w": q[0]} for q in th["roles"]]
    if role:
        roles = [q for q in roles if role.lower() in q["label"]] or roles
    if sex is not None:
        roles = [q | {"w": q["w"] * (q["women"] if sex < .5 else 1 - q["women"]) + 1e-6} for q in roles]
    age = fixed("identity.age")
    if age is not None:
        roles = [q | {"w": q["w"] * (1 if q["ages"][0] - 4 <= age <= q["ages"][1] + 6 else .02)} for q in roles]
    q = roles[_pick(r, {i: x["w"] for i, x in enumerate(roles)})]
    if sex is None:
        sex = float(r.random() >= q["women"])
        if r.random() < .05:
            sex = abs(sex - round(r.uniform(.05, .25), 2))
    if age is None:
        lo, hi = q["ages"]
        for _ in range(40):
            age = _age(r)
            if lo <= age <= hi:
                break
        age = float(min(max(age, lo), hi))
    elif old and not keep and "identity.age" not in asked:
        age = round(_bell(r, age, 5, 18, 92))
    v |= {"identity.sex": float(sex), "identity.age": float(max(18, age))}
    roots = ["identity." + k for k in T.WORLD]
    src = want if any(k in asked for k in roots) else old if old and (not keep or "ancestry" in keep or "face" in keep) else None
    anc = {k[9:]: src[k] for k in roots if src[k] > 0} if src else _origin(r)
    anc = anc or _origin(r)
    s = sum(anc.values())
    anc = {k: round(w / s, 3) for k, w in anc.items()}
    v |= {"identity." + k: w for k, w in anc.items()}
    _body(r, v, anc, q)
    if old and not keep:  # the same kind of build
        v |= {"body.height": round(_bell(r, _character(old).height_cm, 4, 146, 205), 1), "body.bmi": round(_bell(r, old["body.bmi"], 1.6, 17, 42), 1), "body.muscle": round(_bell(r, old["body.muscle"], .12, -1, 1.4), 2)}
    _face(r, v, anc, q)
    if old and "ancestry" not in keep and "skin" in keep:
        pass
    _style(r, v, anc, q, th.get("season", "any"))
    if q.get("job"):  # an occupation of another time or place: its whole outfit instead of single pieces
        for k in [k for k in v if _controls()[0].get(k) is not None and _controls()[0][k].section == "Clothes" and k.split(".")[0] not in ("earrings",)]:
            v.pop(k)
        v |= scenes.dress(r, v | {k: want[k] for k in asked}, q, asked)
    if any(k.startswith("hair.") for k in asked) and "hair.color" not in asked and want.get("hair.style") in ("bald", "shaved"):
        v.pop("hair.streaks", None)
    if "outfit.look" in asked:  # a whole look was named: no single pieces on top
        for k in [k for k in v if _controls()[0].get(k) is not None and _controls()[0][k].section == "Clothes"]:
            v.pop(k)
    for k in stay:
        v[k] = old[k]
    if stay and "face" in keep and old["identity.face_seed"] == 0:
        v["identity.face_seed"] = _values(like)[2]
    if asked & {k for k in _in("outfit") if k.endswith(".item")} and {"top.item", "bottom.item"} & asked and "dress.item" not in asked:
        v.pop("dress.item", None)
    for k in asked:
        v[k] = want[k]
    v["identity.age"] = max(18.0, v["identity.age"])
    label = name if name and "face" in keep else name_for(r, v)
    return _spec(v, label, seed, about=q["label"], tags=[theme or "city street", q["label"]])


def _apart(a, b):
    """How different two people look: 0 the same, 1 and more clearly different"""
    p, q = a["params"], b["params"]
    g = lambda d, k, x=0: d.get(k, x)
    d = 1.1 * abs(g(p, "identity.sex") - g(q, "identity.sex")) + min(abs(g(p, "identity.age", 28) - g(q, "identity.age", 28)) / 28, 1) * .7 + sum(abs(g(p, "identity." + k) - g(q, "identity." + k)) for k in T.WORLD) * .3
    d += .3 * (g(p, "hair.style") != g(q, "hair.style")) + .2 * (g(p, "hair.color") != g(q, "hair.color")) + min(abs(g(p, "body.bmi", 23) - g(q, "body.bmi", 23)) / 9, 1) * .35 + min(abs(g(p, "body.height", 170) - g(q, "body.height", 170)) / 18, 1) * .2
    wear = lambda d: {(k, x) for k, x in d.items() if k.endswith(".item")} | {(k, x) for k, x in d.items() if k in ("top.color", "dress.color", "jacket.color", "layer.color", "bottom.color")}
    x, y = wear(p), wear(q)
    return d + .55 * (1 - len(x & y) / max(len(x | y), 1))


def crowd(n, theme=None, seed=0, share=0, **wishes):
    """`n` different people who belong together. `share` = k: only k sets of clothes and k hairstyles for each sex are used by everybody, so a game needs
    few meshes and textures; the spec of a person then names whom it borrows from in "shares"."""
    theme = _theme(theme or "city street", wishes.pop("era", None))
    seed, n = abs(int(seed or 0)), int(n)
    r = np.random.default_rng([seed, 31])
    own = zlib.crc32(theme.encode()) % 99991  # two themes with one seed are not the same people in other clothes
    th = _of(theme)
    roles = [_role(q) | {"w": q[0]} for q in th["roles"]]
    want = np.array([q["w"] for q in roles], float)
    want = want / want.sum()
    given, out = np.zeros(len(roles)), []
    home = None if any(k in ("ethnicity", "ancestry", "origin", "species", "like") or k.startswith("identity.") and k != "identity.age" and k != "identity.sex" for k in wishes) else th.get("home") or T.ONE_PEOPLE.get(theme)
    beings = th.get("beings") if not {"species", "race", "fantasy.race", "like"} & set(wishes) else None
    for i in range(n):
        need = want * (i + 1) - given  # keeps the shares of the roles right even in a small crowd
        k = int(np.argmax(need + .35 * r.random(len(need)) * (want > 0)))
        for a, q in enumerate(roles):
            if q.get("once") and given[a] >= 1 and a == k:
                k = int(np.argmax(want))
        given[k] += 1
        best = None
        whence = {} if not home else {"ethnicity": home if isinstance(home, str) else _pick(r, dict(home))}
        if whence and (isinstance(home, str) or len(home) == 1) and i % 7 == 5:  # one from somewhere else
            whence = {}
        if beings and i % 5 in (1, 3):
            whence = whence | {"species": beings[int(r.integers(len(beings)))]}
        for t in range(7):  # nobody may look like somebody who is already there
            x = randomize(seed * 7919 + own + i * 101 + t * 17 + 1, theme=theme, role=roles[k]["label"], **(whence | wishes))
            far = min((_apart(x, y) for y in out), default=9)
            main = [k for k in ("dress.item", "top.item", "jacket.item") if x["params"].get(k, "none") != "none"]
            same = 0 if share or roles[k].get("uniform") else max((sum(y["params"].get(m) == x["params"][m] for y in out) for m in main), default=0)
            score = min(far, 1.2) - .3 * same / max(1, len(out) / 6)  # and not everybody in the same blouse
            if best is None or score > best[0]:
                best = (score, x)
            if far > 1.0 and not same:
                break
        out.append(best[1])
    if share:
        P = _controls()[0]
        for group in ("outfit", "hair"):
            ids = set(_in(group))
            for sex in (0, 1):
                who = [i for i, s in enumerate(out) if (s["params"].get("identity.sex", 0) >= .5) == bool(sex)]
                lend = who[:int(share)]
                for j, i in enumerate(who[int(share):]):
                    a = lend[j % len(lend)]
                    keep_colour = {k: x for k, x in out[i]["params"].items() if group == "hair" and k in ("hair.color", "hair.grey", "hair.melanin", "hair.redness")}
                    out[i]["params"] = {k: x for k, x in out[i]["params"].items() if k not in ids} | {k: x for k, x in out[a]["params"].items() if k in ids and k in P} | keep_colour
                    out[i].setdefault("shares", {})[group] = out[a]["name"]
        for s in out:
            if "shares" in s:
                s["facts"] = {"shares": s.pop("shares")}
    return out


# ---------------------------------------------------------------- families
def _sources(ch):
    return dict(ch.face_sources)


def _join(parts):
    """[(sources, weight)] -> "812:0.6, 45:0.4", the six strongest"""
    out = {}
    for src, w in parts:
        s = sum(src.values())
        for k, x in src.items():
            out[int(k)] = out.get(int(k), 0) + w * x / s
    top = sorted(out.items(), key=lambda t: -t[1])[:6]
    s = sum(x for _, x in top)
    return ", ".join(f"{k}:{x / s:.2f}" for k, x in top if x / s > .02)


def _hair_colour(ch):
    """Name of the natural hair colour, also when it is automatic"""
    from .hair import color, options

    v = ch.values["hair.color"]
    if v in color.NATURAL and v not in ("grey", "silver", "white"):
        return v
    m, red = options.natural(ch)
    t = {k: x for k, x in color.NATURAL.items() if k not in ("grey", "silver", "white")}
    return min(t, key=lambda k: (t[k][1] - m) ** 2 + .25 * (t[k][2] - red) ** 2)


def _eye_colour(ch):
    from .eyes.look import colour_id

    c = colour_id(ch)
    return c if c in T.EYE_LIGHT else "brown"


def _melanin(ch):
    from .skin import paint

    return paint.tone(ch)[0]


def _tone_to(vals, target, seed):
    """Sets the skin tone slider so that this person has a given amount of melanin"""
    vals["skin.tone"], vals["skin.tone_shift"], vals["skin.color"] = "auto", 0.0, ""
    for _ in range(3):
        have = _melanin(_character(vals, seed=seed))
        d = math.log(max(target, 1e-4) / max(have, 1e-4))
        vals["skin.tone_shift"] = float(np.clip(vals["skin.tone_shift"] + d / (.95 if d > 0 else .80), -1, 1))


def _blend_colour(a, b, t):
    if not a or not b:
        return a or b if t < .5 else b or a
    x, y = (np.array([int(c[i:i + 2], 16) for i in (1, 3, 5)], float) for c in (a, b))
    c = np.sqrt((1 - t) * x * x + t * y * y)
    return "#" + "".join(f"{int(round(q)):02x}" for q in c)


def _face_controls():
    return [k for k in _in("face") if not k.startswith("identity.")]


def mix(a, b, amount=.5):
    """Somebody between two people: 0 is `a`, 1 is `b`. Numbers and faces blend; hair, make-up and clothes come from the nearer one."""
    va, na, sa = _values(a)
    vb, nb, sb = _values(b)
    ca, cb = _character(va, na, sa), _character(vb, nb, sb)
    t = float(np.clip(amount, 0, 1))
    P = _controls()[0]
    near, whole = (va if t < .5 else vb), {k for g in ("hair", "beard", "makeup", "outfit", "tattoos", "scars", "pose") for k in _in(g)}
    v = {}
    va["body.height"], vb["body.height"] = ca.height_cm, cb.height_cm
    for k, p in P.items():
        x, y = va[k], vb[k]
        if k in whole or p.kind not in ("slider", "color"):
            v[k] = near[k]
        elif p.kind == "color":
            v[k] = _blend_colour(x, y, t) if x or y else ""
        else:
            v[k] = (1 - t) * x + t * y
    for k in ("face.shape", "nose.shape", "eyes.shape", "lips.shape", "jaw.shape", "body.type"):  # a named shape of one side fades out toward the other
        if va[k] != vb[k]:
            v[k + "_amount"] = near[k + "_amount"] * (abs(1 - 2 * t) if near[k] != "natural" else 1)
    v["identity.face_mix"] = _join([(_sources(ca), 1 - t), (_sources(cb), t)])
    v["identity.face_seed"] = ca.face_seed if t < .5 else cb.face_seed
    if va["eyes.color"] != vb["eyes.color"] or va["eyes.color"] == "auto":
        x, y = _eye_colour(ca), _eye_colour(cb)
        want = (1 - t) * T.EYE_LIGHT[x] + t * T.EYE_LIGHT[y]
        v["eyes.color"] = x if t < .2 else y if t > .8 else min(T.EYE_LIGHT, key=lambda k: abs(T.EYE_LIGHT[k] - want))
    if t not in (0, 1):
        _tone_to(v, math.exp((1 - t) * math.log(_melanin(ca)) + t * math.log(_melanin(cb))), sa if t < .5 else sb)
    return _spec(v, f"{na.split()[0]} and {nb.split()[0]}", sa if t < .5 else sb)


def _inherit_eyes(r, colours):
    """Each parent passes on one of two versions; the darker one shows."""
    pick = []
    for c in colours:
        l = T.EYE_LIGHT[c]
        hidden = c if l > .6 else _pick(r, {c: 2.2, "brown": 1.2, "hazel": .5, "green": .35, "blue": .7} if l > .15 else {c: 5, "dark_brown": 1})  # brown eyes may carry blue, very dark ones rarely
        pick.append(c if r.random() < .5 else hidden)
    a, b = sorted(pick, key=lambda c: T.EYE_LIGHT[c])
    return a if T.EYE_LIGHT[b] - T.EYE_LIGHT[a] > .12 or r.random() < .5 else b


def _inherit_hair(r, colours):
    from .hair import color

    m = [color.NATURAL[c][1] for c in colours]
    red = [color.NATURAL[c][2] for c in colours]
    x = max(m) * .62 + min(m) * .38 + r.normal() * .06  # dark is stronger
    h = min(red) * .6 + max(red) * .4 + r.normal() * .08
    if max(red) > .85 and max(m) < .62 and r.random() < .3:
        h, x = 1.0, min(x, .46)
    t = {k: q for k, q in color.NATURAL.items() if k not in ("grey", "silver", "white", "platinum")}
    return min(t, key=lambda k: (t[k][1] - x) ** 2 + .12 * (t[k][2] - h) ** 2)


def _relative(r, base, others, seed, sex, age, own=.25, spread=.35):
    """A blood relative of one or two people. `own` = how much of the face is nobody else's."""
    chars = [_character(*o) for o in others]
    v = dict(base)
    P = _controls()[0]
    w = r.dirichlet([6] * len(chars)) if len(chars) > 1 else np.array([1.0])
    for k in T.WORLD:
        v["identity." + k] = 0.0
    for c in chars:  # origins come half and half
        a = {k: c.values["identity." + k] for k in T.WORLD}
        s = sum(a.values())
        for k, x in a.items():
            v["identity." + k] += x / s / len(chars) if s else 0
    v["identity.face_mix"] = _join([(_sources(c), (1 - own) * q) for c, q in zip(chars, w)] + [({seed: 1.0}, own)])
    v |= {"identity.face_seed": seed, "identity.sex": float(sex), "identity.age": float(np.clip(round(age), 18, 95)), "identity.distinct": float(np.mean([c.values["identity.distinct"] for c in chars])), "identity.attractive": float(np.clip(np.mean([c.values["identity.attractive"] for c in chars]) + r.normal() * .08, 0, 1)), "identity.asymmetry": _bell(r, 1.05, .25, .4, 1.8)}
    male = {"neck.adams_apple", "chest.bust", "chest.bust_sag", "chest.pecs", "face.masculine", "body.masculine"}
    for k in _face_controls() + _in("body"):  # features set by hand run in the family: from one side, or between the two
        if k in ("body.height", "body.bmi", "body.muscle") or k in male:
            continue
        got = [c.values[k] for c in chars]
        if P[k].kind == "slider":
            d = _controls()[1][k]
            v[k] = float(d + (np.mean(got) - d if r.random() < .5 else got[int(r.integers(len(got)))] - d) * (1 - spread * r.random()))
        elif P[k].kind == "choice":
            v[k] = got[int(r.integers(len(got)))]
    # height: both parents count, sons are taller than daughters
    z = np.mean([(c.height_cm - (163.5 + 13 * c.sex)) / 6.8 for c in chars])
    v["body.height"] = round(float(np.clip(163.5 + 13 * sex + 6.8 * (.75 * z + .62 * np.clip(r.standard_normal(), -2, 2)) - .11 * max(age - 45, 0), 146, 208)), 1)
    b = np.mean([c.values["body.bmi"] - np.interp(c.age, [18, 45, 75], [22.4, 25.8, 25.9]) for c in chars])
    v["body.bmi"] = round(float(np.clip(np.interp(age, [18, 45, 75], [22.4, 25.8, 25.9]) + .5 * b + 1.8 * r.standard_normal(), 17.3, 40)), 1)
    v["body.muscle"] = round(_bell(r, .4 * np.mean([c.values["body.muscle"] for c in chars]) + .06 * sex, .2, -.7, 1), 2)
    v["eyes.color"], v["hair.color"] = _inherit_eyes(r, [_eye_colour(c) for c in chars] * (2 if len(chars) < 2 else 1)), _inherit_hair(r, [_hair_colour(c) for c in chars] * (2 if len(chars) < 2 else 1))
    m = [math.log(_melanin(c)) for c in chars]
    _tone_to(v, math.exp(np.mean(m) + r.normal() * (.10 + .12 * (max(m) - min(m)))), seed)
    f = max(c.values["freckles.amount"] for c in chars)
    v["freckles.amount"] = round(f * r.uniform(.4, 1.0), 2) if f and r.random() < .7 else 0.0
    for k in ("hair.texture", "hair.widows_peak", "hair.hairline_shape", "brows.style", "brows.thickness"):
        v[k] = chars[int(r.integers(len(chars)))].values[k]
    return v


def _seeded(seed, *more):
    key = 0
    for x in more:
        for c in str(x):
            key = (key * 131 + ord(c)) % (2**31 - 1)
    return np.random.default_rng([abs(int(seed or 0)), key]), (abs(int(seed or 0)) * 48271 + key) % (2**31 - 1) + 1


def child(mother, father, seed=0, sex=None, age=None):
    """A grown-up child of two people: the face takes after both, colours follow simple rules of inheritance, clothes and hairstyle are its own."""
    m, f = _values(mother), _values(father)
    r, own = _seeded(seed, m[1], f[1], m[2], f[2])
    sex = float(r.random() < .5) if sex is None else _sex(sex)
    young = min(m[0]["identity.age"], f[0]["identity.age"])
    age = float(np.clip(young - r.uniform(22, 36), 18, 70)) if age is None else max(18.0, float(age))
    base = _new(own, sex, age, m[0], f[0])
    v = _relative(r, base, [m, f], own, sex, age)
    return _spec(v, f"{_first(r, v, m[1], f[1])} {_last(f[1], m[1])}", own, about=f"child of {m[1]} and {f[1]}")


def sibling(a, seed=0, sex=None, age=None):
    """A brother or sister: clearly related, not a twin."""
    x = _values(a)
    r, own = _seeded(seed, x[1], x[2], "sibling")
    sex = float(r.random() < .5) if sex is None else _sex(sex)
    age = float(np.clip(x[0]["identity.age"] + r.choice([-1, 1]) * r.uniform(1.5, 8), 18, 92)) if age is None else max(18.0, float(age))
    v = _relative(r, _new(own, sex, age, x[0]), [x], own, sex, age, own=.42)
    return _spec(v, f"{_first(r, v, x[1])} {_last(x[1])}", own, about=f"{'sister' if sex < .5 else 'brother'} of {x[1]}")


def parent(a, seed=0, sex=None, age=None):
    """Mother or father of a person."""
    x = _values(a)
    r, own = _seeded(seed, x[1], x[2], "parent")
    sex = float(r.random() < .5) if sex is None else _sex(sex)
    age = float(np.clip(x[0]["identity.age"] + r.uniform(22, 36), 40, 92)) if age is None else max(18.0, float(age))
    v = _relative(r, _new(own, sex, age, x[0]), [x], own, sex, age, own=.40)
    return _spec(v, f"{_first(r, v, x[1])} {_last(x[1])}", own, about=f"{'mother' if sex < .5 else 'father'} of {x[1]}")


def older(a, years=20):
    """The same person after (or, with a negative number, before) some years. Never younger than 18."""
    v, name, seed = _values(a)
    ch = _character(v, name, seed)
    was = v["identity.age"]
    now = float(np.clip(was + years, 18, 95))
    d = now - was
    v["identity.age"] = now
    if v["identity.face_seed"] == 0:
        v["identity.face_seed"] = ch.face_seed
    if v["hair.color"] == "auto":
        v["hair.color"] = _hair_colour(ch)
    v["body.height"] = round(ch.height_cm - .11 * (max(now - 45, 0) - max(was - 45, 0)), 1)
    v["body.bmi"] = round(float(np.clip(v["body.bmi"] + np.interp(now, [18, 45, 70, 90], [-2.2, 0, .4, -1.2]) - np.interp(was, [18, 45, 70, 90], [-2.2, 0, .4, -1.2]), 16.5, 44)), 1)
    v["body.muscle"] = round(float(np.clip(v["body.muscle"] - .008 * (max(now - 40, 0) - max(was - 40, 0)), -1, 1.5)), 2)
    v["teeth.wear"] = float(np.clip(v["teeth.wear"] + .005 * d, 0, .8))
    v["teeth.whiteness"] = float(np.clip(v["teeth.whiteness"] - .007 * d, -1, 1))
    v["eyes.limbal_ring"] = float(np.clip(v["eyes.limbal_ring"] - .008 * d, .2, 2))
    v["hair.density"] = float(np.clip(v["hair.density"] - .004 * max(d, 0) * (1 if now > 45 else .3), -1, 1))
    if ch.sex > .5 and now > 40 and v["hair.loss"] in ("auto", "none") and v["hair.style"] not in ("bald", "shaved", "horseshoe"):  # what the genes of this face say
        v["hair.loss"] = "auto"
    if v["marks.acne"] and now > 32:
        v["marks.acne"] = 0.0
    return _spec(v, name, seed, about=f"{name} {abs(round(d))} years {'later' if d >= 0 else 'earlier'}")


def _sex(x):
    if isinstance(x, (int, float)):
        return float(x)
    return registry.resolve({"params": {"identity.sex": x}})[0]["identity.sex"]


def _new(seed, sex, age, *parents):
    """Hair, clothes and make-up of a relative: a new person of the same origin"""
    anc = {k: float(np.mean([p["identity." + k] for p in parents])) for k in T.WORLD}
    s = randomize(seed, **{"identity.sex": float(sex), "identity.age": float(age)}, **({"identity." + k: x for k, x in anc.items()} if sum(anc.values()) else {}))
    return registry.resolve(s)[0]


def _first(r, v, *taken):
    """A first name nobody else in the family has"""
    for _ in range(9):
        n = name_for(r, v).split()[0]
        if n not in " ".join(taken).split():
            break
    return n


def _last(*names):
    for n in names:
        p = n.split()
        if len(p) > 1:
            return p[-1]
    return names[0] if names[0] != "Humanoid" else ""
