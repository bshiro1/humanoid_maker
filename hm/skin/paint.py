"""Turns the skin controls of a character into a painted Canvas."""
from __future__ import annotations

import numpy as np

from .. import registry
from ..noise import fbm
from . import follicles, lipline, makeup, marks, pigment, tattoo, wrinkles
from .canvas import Canvas, up

TONES = {"albino": .0036, "porcelain": .0078, "fair": .0112, "light": .0150, "light_medium": .0205, "medium": .0285, "olive": .0310, "tan": .0390, "brown": .0560, "dark_brown": .0820, "deep": .1180, "ebony": .1750}
ANCESTRY_TONE = {"middle_eastern": .0245, "asian": .0190, "european": .0132, "african": .0870, "south_asian": .0370, "latin": .0265}  # measured medians of cheek skin


def step(a, b, x):
    t = np.clip((x - a) / (b - a), 0, 1)
    return t * t * (3 - 2 * t)


def darkness(m):
    """0 for fair skin .. 1 for very dark skin, from the melanin of the cheek."""
    return float(np.clip((np.log(m) - np.log(.02)) / (np.log(.12) - np.log(.02)), 0, 1))


def trunk(dark):
    """(melanin, blood) of neck and body relative to the cheek. Light faces are much rosier than the body below them, dark ones hardly."""
    return 1.12 + .22 * dark, .48 + .32 * dark


def sunny(cv):
    """0..1 on the body: skin that sees the sun in everyday clothes. Forearms and the outer side of the arms, a little the front of the neckline and the
    shins. Measured: the outer side of the arm holds 1.3 to 1.6 times the melanin of the inner side."""
    P = cv.A["P"]
    x, y, z = np.abs(P[..., 0]), P[..., 1], P[..., 2]
    a, c = np.array([.176, 1.371, -.013]), np.array([.532, 1.018, .035])  # shoulder and wrist of the base model
    u = (c - a) / np.linalg.norm(c - a)
    q = np.stack([x, y, z], -1) - a
    t = q @ u
    d = q - t[..., None] * u
    r = np.linalg.norm(d, axis=-1)
    n = np.array([-u[1], u[0], 0]) / np.hypot(u[0], u[1])
    arm = step(.0, .09, t) * step(.095, .070, r) * step(.62, .55, t)
    W = arm * (.35 + .65 * step(.12, .32, t)) * step(-.75, .55, (d @ n) / np.maximum(r, 1e-6))
    W = np.maximum(W, .45 * step(1.32, 1.40, y) * step(.11, .04, x) * step(.0, .05, z))
    return np.maximum(W, .30 * step(.46, .40, y) * step(.10, .16, y) * step(-.02, .03, z)).astype(np.float32)


def tone(ch):
    """Melanin, blood and a colour multiplier for the cheek of this character."""

    def make():
        v = ch.values
        r = ch.rng("skin tone")
        z1, z2, z3 = np.clip(r.standard_normal(3), -1.7, 1.7)
        if v["skin.tone"] == "auto":
            w = {k: v["identity." + k] for k in ANCESTRY_TONE}
            t = sum(w.values())
            if t < 1e-6:
                w, t = {"middle_eastern": 1, "asian": 1, "european": 1, "african": .6}, 3.6
            m = np.exp(sum(w[k] * np.log(ANCESTRY_TONE[k]) for k in w) / t + .33 * z1)
        else:
            m = TONES[v["skin.tone"]]
        s = v["skin.tone_shift"]
        m = float(np.clip(m * np.exp(s * (.95 if s > 0 else .80)), .003, .24))
        rosy = (.22 * v["identity.european"] + .14 * v["identity.middle_eastern"]) / max(sum(v["identity." + k] for k in ANCESTRY_TONE), 1)
        b = .0108 * np.exp(.14 * z2 + .10 * (ch.sex - .5) - .12 * ch.aging + rosy)
        red, u = v["skin.redness"], v["skin.undertone"] + (.55 if v["skin.tone"] == "olive" else 0) + .16 * z3
        b *= np.exp(red * (1.05 if red > 0 else 1.25)) * np.exp(-.18 * u)
        tint = np.array([1, .992, .885]) ** max(u, 0) * np.array([1, .99, 1.05]) ** max(-u, 0) * np.array([1, 1, .97]) ** ch.aging
        if v["skin.color"]:
            c = registry.linear(v["skin.color"])
            m, b, tint = pigment.solve(c)
            if pigment.foreign(tint) > 0:  # a colour no human has: living blood stays under it, or the being looks dipped in paint
                m, b, tint = pigment.solve(c, .0098 * np.exp(red * (1.05 if red > 0 else 1.25)))
        return float(m), float(np.clip(b, .0015, .07)), tuple(float(t) for t in tint)

    return ch.cached("skin_tone", make, ch.face_seed, ch.age, ch.sex, {k: x for k, x in ch.values.items() if k.startswith(("identity.", "skin.tone", "skin.undertone", "skin.redness", "skin.color"))})


# region: (melanin, blood), on the head relative to the cheek, on the body relative to `trunk`. Forehead, nose, chin, ear, neck, hand and palm follow
# the medians of 2,700 measured people of five origins, the rest anatomy and photographs. Neck: the same on both, so that the seam cannot be seen.
HEAD = {"forehead": (1.20, 1.05), "nose_tip": (1.15, 1.38), "nose_side": (1.12, 1.32), "nose_ridge": (1.10, 1.10), "alar_crease": (1.03, 1.18), "cheekbone": (1.0, 1.08), "undereye": (1.04, 1.13), "upperlid": (1.12, 1.40), "chin": (1.06, 1.30),
        "upperlip": (1.08, 1.06), "ear": (1.10, 1.40), "neck": (1.045, 1.04), "temple": (1.06, .86), "scalp": (.90, .60), "nostril": (1.25, 2.3), "mouthcorner": (1.10, 1.22), "glabella": (1.08, 1.12), "jaw": (1.04, .84)}
BODY = {"hand": (1.42, 1.0), "knuckle": (1.22, 1.9), "elbow": (1.30, 1.8), "knee": (1.22, 1.6), "foot": (1.36, 1.04), "armpit": (1.18, 1.0), "chest": (.99, 1.12), "back": (1.08, 1.0), "belly": (.90, .85), "neck": (1.045, 1.04)}


def noise(cv, mm, seed, octaves=3):
    """Smooth random map on the skin with features of about `mm` millimetres, roughly -1..1."""
    return fbm(cv.A["P"] * 1000, 1 / mm, octaves, seed=seed) / .33


def regions(ch, cv):
    """Region colours, large blotches, and where which kind of relief goes."""
    v = ch.values
    m, b, tint = tone(ch)
    s = int(ch.rng("skin").integers(1 << 30))
    dark, head = darkness(m), cv.part == "head"
    low = np.log(trunk(dark))
    cv.lm += np.log(m) + (0 if head else low[0])
    cv.lb += np.log(b) + (0 if head else low[1])
    even = 1 - (.8 if head else .4) * dark  # differences in melanin nearly vanish on dark faces
    for k, (dm, db) in (HEAD if head else BODY).items():
        if "r_" + k in cv.A:
            w, own = cv.r(k), low if head and k == "neck" else (0, 0)
            cv.lm += w * (own[0] + np.log(dm) * (1 if k == "neck" else even))
            cv.lb += w * (own[1] + np.log(db))
    sun, share = v["skin.sun"], 1 - .3 * dark
    if head:
        cv.lm += max(sun, 0) * .34 * share
        cv.lb += max(sun, 0) * .12
    else:
        W, n = sunny(cv), cv.r("neck")
        cv.lm += (W * (1 - n) * max(.29 + (.50 if sun > 0 else .29) * sun, 0) + n * max(sun, 0) * .34) * share
        cv.lb += (W * (1 - n) + n) * max(sun, 0) * .12
    k = (.35 + 1.3 * v["skin.blotchy"]) * (1 - .4 * dark)  # patches on dark skin would look orange
    cv.mot *= k * (1 + .80 * ch.aging)
    k *= 1 + .95 * min(ch.aging, 1)  # sun and years leave no face in one tone
    young = 1 - .45 * (1 - .4 * ch.sex) * max(1 - ch.aging / .35, 0) * (1 - min(v["skin.blotchy"], 0) - min(max(v["skin.blotchy"], 0) * 2, 1))  # brown clouds on a young face read as dirt; the red ones are life
    cv.lm += k * young * (.055 * noise(cv, 26, s + 1) + .050 * noise(cv, 7, s + 2))
    cv.lb += k * (.115 * noise(cv, 21, s + 3) + .105 * noise(cv, 6, s + 4) + .06 * noise(cv, 2.6, s + 5, 2))
    if not head:  # large faint clouds of more and less blood, as on every bare shoulder or thigh
        cv.lb += k * (.15 + .08 * ch.aging) * noise(cv, 55, s + 6)
    if cv.part == "head":
        bl = v["skin.blush"]
        flush = np.maximum.reduce([cv.r("cheek"), .60 * cv.r("nose_tip"), .45 * cv.r("nose_side"), .7 * cv.r("ear"), .35 * cv.r("chin")])
        cv.lb += bl * flush * (.95 + .25 * noise(cv, 5, s + 7))
        skin = 1.0 - np.maximum(cv.r("ear"), 0)
        cv.weights = {"nose": 1.6 * np.maximum.reduce([cv.r("nose_tip"), cv.r("nose_side"), .8 * cv.r("nose_ridge")]), "forehead": np.maximum.reduce([cv.r("forehead"), cv.r("glabella"), .7 * cv.r("temple")]),
                      "chin": np.maximum(cv.r("chin"), .9 * cv.r("upperlip")) * 1.2, "lid": 1.8 * np.maximum.reduce([cv.r("undereye") ** .7, cv.r("upperlid") ** .7, step(9, 4, cv.A["eye_s"])]), "neck": 1.2 * cv.r("neck"), "smooth": cv.r("ear") + .5 * cv.r("scalp")}
        cv.weights["cheek"] = .55 * skin * np.clip(1 - sum(cv.weights.values()), .08, 1)
        cv.poreness *= .55 + .9 * np.maximum.reduce([cv.r("nose_tip"), cv.r("nose_side"), .6 * cv.r("cheek"), .5 * cv.r("chin")])
        cv.poreness *= 1 - .45 * dark  # pores filled with dark skin are not black dots
        cv.poreness *= (.80 + .20 * ch.sex) * (1 - .40 * np.maximum(cv.r("temple"), .5 * cv.r("cheekbone"))) * (1 - .55 * cv.r("alar_crease"))  # the fold beside the nose has none: with them its upper end looked like a scar  # fine on women, finer toward the hairline: in light from the side the temple of a girl of 20 was pitted leather
        oily = np.maximum.reduce([cv.r("forehead"), cv.r("nose_tip"), cv.r("nose_ridge"), .8 * cv.r("nose_side"), .55 * cv.r("chin"), .45 * cv.r("cheekbone")])
        cv.rough += .04 - .11 * oily + .02 * cv.r("neck") + .025 * noise(cv, 9, s + 8) + .025 * noise(cv, 2.5, s + 18, 2)
        lips(ch, cv, m, b, s)
        cv.rough += .06 * cv.r("undereye") * step(2, 5, cv.A["eye_s"]) - .07 * step(5, 1.5, cv.A["eye_s"])  # moist at the lashes only: below them the skin has hardly any oil, and shone as a white band
    else:
        palm = np.maximum(cv.r("palm"), cv.r("sole"))
        cv.lm = cv.lm * (1 - palm) + palm * (np.log(m * (1 - .78 * dark ** .6)) + .05 * noise(cv, 5, s + 9))
        cv.lb += palm * (.30 + .15 * dark)
        hand = np.maximum(cv.r("hand") * (1 - cv.r("palm")), cv.r("knuckle"))
        cv.weights = {"hand": 1.3 * np.maximum.reduce([hand, cv.r("elbow"), .8 * cv.r("knee")]), "smooth": .9 * palm, "neck": cv.r("neck")}
        cv.weights["body"] = np.clip(1 - sum(cv.weights.values()), .05, 1)
        cv.poreness *= .5
        cv.rough += .09 + .02 * noise(cv, 14, s + 8)
    cv.rough += -.13 * max(v["skin.oil"], 0) - .10 * v["skin.oil"] * (cv.part == "head") * .5
    cv.wave += (9 * noise(cv, 2.4, s + 21, 2) + 15 * noise(cv, 6, s + 22, 2) + 26 * noise(cv, 16, s + 23, 2)) * (1 - .6 * (cv.r("ear") if cv.part == "head" else 0))
    t = v["skin.texture"]
    cv.amp *= (1 + .9 * t if t > 0 else 1 + .7 * t) * (1 + .45 * ch.aging) * (1.30 + .28 * ch.sex)  # judged beside portraits: with less than this highlights stay whole and the skin looks like wax
    if head:  # the forehead shines most and its net of lines averages out where recipes blend, so it needs more
        cv.amp *= 1 + .28 * np.maximum(cv.r("forehead"), .8 * cv.r("temple"))
        cv.amp *= 1 - (.10 + .16 * ch.sex + .14 * min(ch.aging, 1)) * np.maximum.reduce([cv.r("nose_tip"), cv.r("nose_side"), .8 * cv.r("nose_ridge")])  # its large pores are filled; as deep as the rest they are craters
    p = v["skin.pores"]
    cv.zoom = float(np.exp(.42 * p) * (1 + .06 * (ch.sex - .5)))
    cv.poreness *= np.exp(.9 * p)
    cv.tint = foreign_tint(cv, np.array(tint, np.float32), s) if v["skin.color"] else np.ones((cv.C, cv.C, 3), np.float32) * np.array(tint, np.float32)
    if head:
        cv.tint *= np.exp(cv.pink[..., None] * np.log(np.array([.99, .97, 1.24], np.float32)))
        cv.lm += dark * .24 * np.maximum(cv.r("upperlid"), .6 * cv.r("undereye"))  # the skin round the eyes is the darkest of a dark face
        cv.lb -= dark * .26 * cv.r("upperlid")
    cv.seed, cv.dark = s, dark


def foreign_tint(cv, tint, s):
    """The colour of green, blue or crimson beings, uneven as real skin is: it thins out where blood shines through (nose, ears, lids, lips, knuckles,
    palms), gathers at temples, neck and back, and drifts between yellowish and bluish in clouds and freckles."""
    far = pigment.foreign(tint)
    out = np.ones((cv.C, cv.C, 3), np.float32) * tint
    if far <= 0:
        return out
    r = cv.r
    if cv.part == "head":
        thin = np.maximum.reduce([.48 * r("nose_tip"), .34 * r("nose_side"), .34 * r("ear"), .42 * r("upperlid"), .44 * r("undereye"), .18 * r("cheek"), .22 * r("chin"), .60 * r("nostril"), .40 * r("mouthcorner"), .26 * r("alar_crease"), .15 * r("cheekbone")])
        deep = np.maximum.reduce([.9 * r("temple"), .8 * r("scalp"), .7 * r("jaw"), .6 * r("neck"), .35 * r("forehead"), .5 * r("glabella")])
    else:
        thin = np.maximum.reduce([.75 * r("knuckle"), .55 * r("elbow"), .50 * r("knee"), .80 * r("palm"), .80 * r("sole"), .25 * r("chest")])
        deep = np.maximum.reduce([.8 * r("back"), .5 * r("neck"), .5 * r("hand") * (1 - r("palm")), .4 * r("foot")])
    w = 1 - .62 * thin + .16 * deep + .075 * noise(cv, 22, s + 41) + .065 * noise(cv, 6.5, s + 42) + .05 * noise(cv, 2.2, s + 43, 2)
    w = 1 + far * (np.clip(w, .15, 1.5) - 1)
    out = np.exp(w[..., None] * np.log(np.maximum(tint, 1e-3)))
    drift = (.20 + .60 * noise(cv, 34, s + 44) + .42 * noise(cv, 9, s + 45)) * far  # mostly yellowish, bluish in places
    out *= np.exp(drift[..., None] * np.array([.045, .010, -.115], np.float32))
    cv.lm += far * (.10 * noise(cv, 13, s + 46) + .10 * deep + .16 * np.maximum(noise(cv, 3.1, s + 47, 2) - .55, 0))  # darker clouds and freckles
    return out.astype(np.float32)


def lips(ch, cv, m, b, s):
    """The red of the lips: soft irregular border, paler rim around it, darker and wetter toward the inside."""
    v = ch.values
    S, u, y = lipline.field(ch, cv.A), cv.A["lip_u"], cv.A["lip_y"]
    cv.lip_s = S  # make-up follows the same edge
    # What turns inward is moist red mucosa all the way into the corners, where the red of the lip is only a millimetre or two wide. Without this an
    # open mouth is a hole cut into skin.
    S = np.maximum(S, np.interp(cv.A["rim"], [0, 4.4, 5.8, 7.2, 8.6, 9.6], [9.5, 9.0, 6.6, 3.0, .2, -99])).astype(np.float32)
    near = S > -6
    n1, n2 = noise(cv, 1.6, s + 31, 2), noise(cv, 4.5, s + 32, 2)
    upper = step(-.6, .6, y + .4 - .8 * np.abs(u))
    old, dark = min(ch.aging * v["face.age_effect"], 1.2), darkness(m)  # with the years the border blurs and the red fades
    edge = S + (.10 + .10 * old) * n1 + (.16 + .22 * old) * n2
    L = step(-.95 - .45 * old, 1.50 + .60 * (1 - upper) + .6 * old, edge) * near * (1 - .10 * old) * (1 - .16 * ch.sex)  # the lips of men stand out less
    r = ch.rng("lips")
    k = float(np.exp(.16 * np.clip(r.standard_normal(), -1.6, 1.6)))
    red = v["lips.redness"]
    bl = np.clip(.034 * k * np.exp(red * (.75 if red > 0 else 1.2)) * (1 + .50 * (1 - ch.sex) * (1 - .5 * ch.aging)) * (1 - .10 * old), .003, .10)
    far = float(np.clip(pigment.foreign(np.array(tone(ch)[2], np.float32)) * 2, 0, 1)) if v["skin.color"] else 0.0  # no being has the pale lower lip of dark-skinned people but they
    # dark skin: the lower lip starts as dark as the skin around it and gets paler toward the mouth, on one person a lot, on another hardly
    pale = dark * (1 - far) * float(np.clip(.42 + .16 * r.standard_normal(), .15, .72)) * step(.6, 6.2, S + .35 * n2)
    mel = np.where(upper > .5, .92 + .05 * dark, .80 + .16 * dark * (1 - far) - pale + .14 * far) * np.exp(.8 * v["lips.dark"])
    bl = bl * np.where(upper > .5, 1 - .5 * dark, 1 - .35 * dark)
    cv.pink = L * dark * (1 - far)  # lips have no horny layer that yellows the light: on dark skin they are mauve, not orange
    inner = step(3.0, 7.0, S)
    wet = step(6.8, 8.8, S)  # where the lips touch each other and turn into the lining of the mouth: smooth, red and never dry
    middle = np.exp(-(u / .42) ** 2) * (1 - upper) * np.exp(-((S - 3.6) / 2.4) ** 2)  # the fullest part of the lower lip is stretched and paler
    cv.lm += L * (np.log(mel) + .06 * n2 - .26 * dark * np.where(upper > .5, inner, wet) - .05 * middle)
    cv.lb = cv.lb * (1 - L) + L * (np.log(bl) + .15 * n2 + .09 * n1 + .22 * inner + .30 * wet - .10 * (1 - upper) - .14 * middle)
    bow = upper * (.30 + .70 * np.exp(-(u / .34) ** 2)) + .22 * (1 - upper)  # where the pale raised rim is: above the middle of the upper lip
    bow = bow * max(1 - .8 * old, 0)
    roll = np.exp(-.5 * ((S + .9) / .75) ** 2) * near * bow
    cv.lm -= .08 * roll
    cv.lb -= .06 * roll  # paler, not bloodless: with less blood it was a yellow line round every mouth
    cv.wave += 20 * np.exp(-.5 * ((S + .45) / .70) ** 2) * near * bow
    cv.rough = cv.rough * (1 - L) + L * (.40 - .16 * inner - .10 * wet - .14 * max(v["lips.wet"], 0) + .10 * v["lips.dry"] * (1 - wet))
    cv.spec += .12 * L
    cv.mot *= 1 - .45 * L
    cv.lipmask, cv.lipinner = L, inner
    for w in cv.weights:
        cv.weights[w] = cv.weights[w] * (1 - L)
    cv.weights["lips"] = 2.0 * L * (1 - .7 * wet)
    cv.amp *= 1 + L * (-.15 + .75 * v["lips.dry"])


def paint(ch, part, size, tier=1) -> Canvas:
    cv = Canvas(part, size)
    cv.tier = tier
    regions(ch, cv)
    marks.before(ch, cv)
    cv.crepe = wrinkles.crepe(ch, cv)
    cv.relief(cv.zoom, cv.seed % 100003)
    G, B, F = wrinkles.draw(ch, cv)
    cv.fold += F
    cv.h += .26 * B * (1 - G / (G + B + 1)) - G
    cv.lines = G
    if part == "head":
        red = up(cv.lipmask, size) > .15
        cv.mk[..., 1][red] = (255 * (1 - np.exp(-(G[red] / 95.0) ** 1.4))).astype(np.uint8)  # not the fine net: made visible as colour it looks like hairs
    cv.pigments(cv.seed % 100019)
    if part == "head":
        f = cv.mk[..., 1][red].astype(np.float32) / 255
        cv.B[red] *= .97 + .16 * f
        cv.M[red] *= .99 + .05 * f
    follicles.apply(ch, cv)
    marks.spots(ch, cv)
    cv.h += up(cv.fold, size)
    cv.colour()
    tattoo.apply(ch, cv)
    if part == "head":
        cv.makeup = makeup.apply(ch, cv)
    marks.over(ch, cv)
    return cv


def surface_maps(cv):
    """Roughness, specular level and (only with metallic make-up) metal images, uint8."""
    S = cv.size
    pore, fur = cv.mk[..., 0].astype(np.float32) / 255, cv.mk[..., 1].astype(np.float32) / 255
    plate = cv.mk[..., 2].astype(np.float32) / 255
    R = np.clip(up(cv.rough, S) + .10 * pore + .05 * fur + .07 * (plate - .5), .05, .9)
    Sp = np.clip(up(cv.spec, S) * (1 - .65 * pore) * (1 - .25 * fur), 0, 1)
    metal = None
    if cv.metal is not None or cv.flakes is not None:
        metal = np.zeros((S, S), np.uint8) if cv.metal is None else (up(cv.metal, S) * 255 + .5).astype(np.uint8)
        if cv.flakes is not None:
            R[cv.flakes > 0] = .27
            metal = np.maximum(metal, (cv.flakes * .55).astype(np.uint8))  # a pure mirror shows the dark room around the lamps: such glitter was a sprinkle of soot
        metal = cv.fill(metal)
    return cv.fill((R * 255 + .5).astype(np.uint8)), cv.fill((Sp * 255 + .5).astype(np.uint8)), metal


def scatter_map(cv, size=1024):
    """How far light spreads in the skin, 0..1 of the material's radius (uint8). The rim of the eyelids is a thin plate of cartilage that lets little
    light through, folds let little through, and lips keep their fine lines. The wet side of the lips lets none through: the corner of a mouth is only 3 mm thick here, and daylight
    that came through it lit the last teeth of a laugh like embers."""
    import cv2

    A = cv.A
    rim = np.clip((A["eye_s"] + 7) / 1.5, 0, 1) * np.clip((1.6 - A["eye_s"]) / 2.2, 0, 1)
    k = (1 - (.80 + .15 * cv.dark) * rim - .25 * cv.lipmask) * np.interp(A["rim"], [4.5, 7.5], [.06, 1])
    if np.abs(cv.fold).max() > 5:  # where skin lies in a fold two layers touch: light that crept through the upper one made the crease of the eyelid glow like a rubber band
        deep = cv2.GaussianBlur(cv2.dilate(np.clip(-cv.fold.astype(np.float32), 0, 400), np.ones((9, 9), np.uint8)), (0, 0), 3)
        k = k * (1 - .70 * step(25, 130, deep))
    return (up(np.clip(k, 0, 1).astype(np.float32), size) * 255 + .5).astype(np.uint8)
