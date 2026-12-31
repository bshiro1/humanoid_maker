"""From the controls of a character to the numbers the hair engine needs. Everything 'auto' is decided here."""
from __future__ import annotations

import copy

import numpy as np

from . import color as C
from . import facial_styles as FS
from . import space as S
from .styles import CP, SHORT_COILS, STRAIGHT, STYLES

sstep = S.sstep


def place_values(m):
    """Values of a style table row at every place of the head."""
    from .engine import place_values as f

    return f(m)


def lerp(a, b, t):
    return a + (b - a) * t


# ---------------------------------------------------------------- automatic choices
def style_id(ch):
    v = ch["hair.style"]
    if v != "auto":
        return v
    r = ch.rng("hair", "style")
    sex, black = ch.sex, float(ch.ancestry[3])
    ids = [k for k, s in STYLES.items() if s["auto"] > 0]
    w = np.array([STYLES[k]["auto"] * lerp(*STYLES[k]["sexes"], sex) for k in ids])
    tex = np.array([STYLES[k]["group"] == "textured" for k in ids])
    w = w / np.maximum(np.where(tex, w[tex].sum() if tex.any() else 1, w[~tex].sum()), 1e-6)
    p = black ** 1.3 * .92 if tex.any() else 0
    w = w * np.where(tex, p, 1 - p)
    long_ = np.array([STYLES[k]["group"] == "long" for k in ids])
    w = w * np.where([STYLES[k]["group"] == "tied" and not STYLES[k].get("half") for k in ids], lerp(.45, 1, sex), 1)  # most women wear it loose
    old = np.clip((ch.age - 45) / 30, 0, 1)
    w = w * np.where(long_, 1 - .7 * old, 1)
    for _ in range(12):  # drawn again when this head cannot wear it; everybody else keeps the style they always had
        k = ids[int(np.searchsorted(np.cumsum(w) / w.sum(), r.random()).clip(0, len(ids) - 1))]
        if suits(ch, k):
            break
    return k


NEED_FRONT = {"curtains": 1.5, "bowl": 1.6, "pompadour": 2.2, "messy_medium": 2.4, "long_men": 2.6, "quiff": 2.8}  # hair that falls from the front corners: most recession (cm) it still covers


def suits(ch, sid):
    """Can this person wear a style nobody asked for? A curly ponytail needs curls of its own, long hair at the forehead a hairline that still has its corners."""
    if sid == "curly_ponytail" and own_texture(ch)[0] not in ("curly", "coily"):
        return False
    if (sid == "crown_braid" or high_ties(STYLES[sid])) and under_hat(ch):
        return False
    return sid not in NEED_FRONT or float(loss_state(ch, STYLES[sid])[0]) < NEED_FRONT[sid]


def high_ties(st):
    """Knots and tails on the upper half of the head, where a hat sits."""
    return any(t["at"][1] > 25 for t in st.get("ties", ()))


def under_hat(ch):
    """True when a hat sits tight on the head (its hair mode is "tuck" or "inside"): no knot fits between the two."""
    v = ch.values
    key = [v.get("outfit.look"), v.get("outfit.extra"), v.get("identity.age"), round(ch.sex, 2), [x for k, x in v.items() if k.endswith(".item")]]

    def look():
        from ..outfit import wear

        return any(it.info.get("hair") in ("tuck", "inside") for it, _ in wear.chosen(ch))

    return ch.cached("hair_under_hat", look, repr(key))


def worn_low(st):
    """The same style as one wears it under a hat: knots and tails sit in the nape, what was tied on top of loose hair hangs loose."""
    if st.get("half"):
        return copy.deepcopy(STYLES[st["rest"]]) | {"id": st["id"]}
    for t in st["ties"]:
        a = t["at"][0]
        if t["at"][1] > 25:
            t["at"] = (180, -15) if abs(a) > 150 else (float(np.sign(a)) * 126, -11)
            if "out" in t:
                t["out"] = (1.0, -.5)
    return st | {"puff": min(st.get("puff", 0), .06)}


def _pick(ch, key, table):
    r = ch.rng("hair", key)
    ids = [k for k, s in table.items() if s.get("auto", 0) > 0]
    w = np.array([table[k]["auto"] * lerp(*table[k].get("sexes", (1, 1)), ch.sex) for k in ids])
    return ids[int(np.searchsorted(np.cumsum(w) / w.sum(), r.random()).clip(0, len(ids) - 1))]


def brow_id(ch):
    v = ch["brows.style"]
    return v if v != "auto" else _pick(ch, "brow", FS.BROWS)


def lash_id(ch):
    v = ch["lashes.style"]
    return v if v != "auto" else _pick(ch, "lash", FS.LASHES)


def beard_id(ch):
    v = ch["beard.style"]
    if v != "auto":
        return v
    return _pick(ch, "beard", FS.BEARDS) if ch.sex > .6 else "none"


# ---------------------------------------------------------------- hair loss and hairline
LOSS = {  # recession of the corners (cm), crown, whole top, horseshoe, widening parting
    "none": (0, 0, 0, 0, 0), "mature": (1.0, 0, 0, 0, 0), "receding": (2.4, 0, .06, 0, 0), "deep": (4.0, .12, .22, 0, 0), "crown": (.8, .85, .10, 0, 0), "balding": (3.4, .97, .42, 0, 0),
    "horseshoe": (3.0, 1, 1, 1, 0), "diffuse": (.4, .35, .55, 0, .2), "part": (0, .15, .18, 0, .75),
}


def loss_state(ch, st):
    """(recession, crown, top, horseshoe, part) for this person."""
    v = ch["hair.loss"]
    if v == "auto" and st.get("loss"):
        v = st["loss"]
    if v == "auto":
        r = ch.rng("hair", "loss")
        u, w = r.random(2)
        t = np.clip((ch.age - 20) / 50, 0, 1.2)
        an = ch.ancestry
        risk = float(an @ [1.0, .62, 1.0, .78])
        m = sstep(.45, .8, ch.sex) * risk * u ** 1.25 * t * 1.25
        out = np.array([.75 * sstep(.4, .8, ch.sex) * np.clip(t * 2.2, .25, 1) + 3.4 * m, np.clip(m * 1.9 - .45, 0, 1), np.clip(m * 1.4 - .55, 0, .9), sstep(.93, 1.05, m), 0.0])
        if ch.sex < .5:
            f = np.clip((ch.age - 48) / 45, 0, 1) * w
            out += [.5 * f, .10 * f + .25 * f * w, .20 * f + .35 * f * w, 0, .25 * f + .35 * f * w]
    else:
        out = np.array(LOSS[v], float)
    out = out + [ch["hair.recession"] * 2.6, 0, 0, 0, 0]
    out[1] = np.clip(out[1] + ch["hair.crown_thinning"], 0, 1)
    out[2] = np.clip(out[2] + .8 * ch["hair.thinning"], 0, 1)
    return out


def loss_map(state, part):
    """Function pool -> (share of hair lost, thickness that is left)."""
    rec, crown, top, horse, pw = state

    def f(pl):
        h = pl.h
        x, y, z = np.abs(h[:, 0]), h[:, 1], h[:, 2]
        n = .8 * S.vnoise(h, 2.2, 91) + .3 * S.vnoise(h, .6, 92)
        d = np.linalg.norm(h - [.3, 20.0, -1.4], axis=1) + n
        lost = np.clip(crown * 1.15 * np.exp(-(d / (2.2 + 2.6 * crown)) ** 2.6), 0, .985)
        rim = np.interp(z, [-6, -3, 2, 8], [13.6, 14.6, 15.8, 16.8])
        cap = sstep(rim, rim + 2.4, y + .5 * n)
        lost = np.maximum(lost, cap * top * .93)
        lost = np.maximum(lost, horse * sstep(rim - .5, rim + .9, y + .5 * n) * .992)
        if pw:
            xp = part["x"] if part else 0.0
            lost = np.maximum(lost, pw * .85 * np.exp(-(np.abs(h[:, 0] - xp + .2 * n) / (1.0 + 1.2 * pw)) ** 2) * (y > 14) * (z > -3.5))
        mini = 1 - .55 * lost
        return lost, mini

    return f


TEXTURES = ("straight", "bend", "curly", "coily")
TEXTURE_SHARE = np.array([[.42, .45, .13, 0], [.86, .13, .01, 0], [.56, .37, .07, 0], [0, .02, .13, .85]])  # middle eastern, asian, white, black


def own_texture(ch):
    """(texture this person was born with, by ancestry; the two random numbers behind it)."""
    u = ch.rng("hair", "texture").random(2)
    return TEXTURES[int(np.searchsorted(np.cumsum(ch.ancestry @ TEXTURE_SHARE), u[0] * .9999).clip(0, 3))], u


def natural_texture(ch, st):
    """How this person's hair grows when nobody asked for a texture: by ancestry, the same for every style."""
    if st["kind"] != "free" or st["wave"] or st["group"] == "textured" or st["id"] in STRAIGHT:
        return None
    t, u = own_texture(ch)
    if t == "coily" and st["group"] in ("medium", "long"):  # worn long without a style of its own it is blown out or curled
        t = "curly" if u[1] < .5 else "straight"
    return t


def scalp(ch, tier=1, style=None):
    """All numbers for the scalp hair: (style row, options). None when there is no hair to grow."""
    sid = style or style_id(ch)
    if sid == "bald":
        return None
    st = copy.deepcopy(STYLES[sid])
    low = high_ties(st) and under_hat(ch)
    if low:
        st = worn_low(st)
    v = ch.group("hair")
    g = ch.rng("hair", "person")
    j = g.normal(size=8).clip(-2, 2)
    tx = v["texture"] if v["texture"] != "auto" else natural_texture(ch, st)
    tight = tx == "coily" and st["kind"] == "free" and st["group"] in ("short", "thinning")
    if tight:
        st.update(copy.deepcopy(SHORT_COILS))
    look = st["look"]
    wet = float(np.clip(max(v["wetness"], look.get("wet", 0)), 0, 1))
    o = dict(id=sid, tier=tier, low=low)
    # ---- hairline
    state = loss_state(ch, st)
    male = float(sstep(.35, .8, ch.sex))
    sh = v["hairline_shape"]
    ln = dict(st["line"])
    o["line"] = dict(
        height=1.6 * v["hairline"] + .25 * j[0] + .20 * male - .15 + ln.get("height", 0), recession=float(state[0]) - (.55 * (1 - male) if sh == "auto" else 0) + .18 * j[1] + {"m_shape": 2.0, "straight": -.7, "rounded": -.2}.get(sh, 0),
        peak=1.5 * v["widows_peak"] + {"widows_peak": 1.1}.get(sh, 0) + max(0, .16 * j[2]) * (sh == "auto"), square={"straight": 1.0, "rounded": -.5, "uneven": .1}.get(sh, .10 + .30 * male) + .1 * j[3],
        burn=2.4 * v["sideburns"] + 1.3 * male - .2 + ln.get("burn", 0), nape=1.3 * v["nape"] + .25 * j[4] - .3 * (1 - male), temple=.25 * j[5] + .15 * male + .35 * (1 - male))
    o["lopsided"] = 2.8 if sh == "uneven" else 1.0
    o["crisp"] = .75 if (tight or st["group"] == "textured") and st["fade"] else 0.0
    if o["crisp"] and sh == "auto":
        o["line"]["square"] += .35 * male
    # ---- parting and fringe
    part = dict(st["part"]) if st["part"] else None
    if v["part"] == "none" or (tight and v["part"] == "auto"):
        part = None
        if st["flow"] in ("fall", "side", "curtain"):
            st["flow"] = "back"
    elif v["part"] != "auto":
        x = {"center": 0.0, "left": 3.5, "right": -3.5}[v["part"]]
        if part is None:
            part = dict(CP, end=0.0)
            if st["flow"] in ("natural", "back", "up"):
                st["flow"] = "fall" if st["group"] in ("medium", "long") else "side"
                st["comb"] = None
        part |= dict(x=x, x2=x * .85)
    elif part and abs(part["x"]) > 1.5 and g.random() < .35 and ch["hair.style"] == "auto":  # some people part on the other side
        part |= dict(x=-part["x"], x2=-part["x2"])
    if part:
        d = 3.0 * v["part_shift"]
        part |= dict(x=part["x"] + d, x2=part["x2"] + d, end=part["end"] - 3.2 * v["part_depth"], gap=max(part.get("gap", .1) * (1 + 1.4 * v["part_width"]) + .10 * max(v["part_width"], 0) + .22 * state[4], 0), zigzag=.9 * float(sstep(.45, 1, v["part_zigzag"])), wander=.05 + .06 * abs(j[7]) + .30 * v["part_zigzag"])
    o["part"] = part
    fr = v["fringe"]
    o["fringe"] = {"auto": None, "none": {}, "straight": dict(depth=4.4, width=5.3, hem=11.7, soft=.25, len=130), "wispy": dict(depth=2.0, width=4.8, hem=11.4, soft=.8, len=120), "curtain": dict(depth=3.4, width=5.0, flow="curtain", len=125),
                   "left": dict(depth=3.8, width=5.4, flow="sweep", side=1, hem=11.0, soft=.6, len=140), "right": dict(depth=3.8, width=5.4, flow="sweep", side=-1, hem=11.0, soft=.6, len=140), "micro": dict(depth=3.0, width=5.2, hem=15.0, soft=.3, len=60)}[fr]
    f = o["fringe"] if o["fringe"] is not None else st["fringe"]
    if f:
        f = dict(f)
        f["depth"] = f.get("depth", 3.6) * (1 + .45 * v["fringe_thickness"])
        if f.get("len") and not f.get("hem"):
            f["len"] *= 1.45 ** v["fringe_length"]
        o["fringe"] = f
    o["fringe_drop"] = 2.0 * v["fringe_length"]
    # ---- length
    k = v["length"]
    o["length"] = 2 ** ((1.25 if st["group"] in ("short", "thinning", "textured") else .85) * k)
    o["hem_drop"] = k * (13 if st["group"] == "long" else 4.5)
    lay = v["layers"]
    st["lock_var"] = max(st["lock_var"] * (1 + min(lay, 0)) + .32 * max(lay, 0), 0)
    st["len_var"] = max(st["len_var"] * (1 + .8 * min(lay, 0)) + .12 * max(lay, 0), .01)
    if st["hem"]:
        st["hem"] = dict(st["hem"], soft=st["hem"].get("soft", .5) * 3.2 ** lay)
    st["turn"] = st.get("turn", 0) - .65 * v["ends"]
    # ---- fade
    fd = v["fade"]
    fade = st["fade"]
    if fd != "auto":
        fade = {"none": None, "taper": dict(lo=1.0, hi=8.0, mm=3.5), "low": dict(lo=4.5, hi=8.5, mm=.5), "mid": dict(lo=8, hi=12, mm=.5), "high": dict(lo=11, hi=15, mm=.5), "skin": dict(lo=9.5, hi=14, mm=.12), "undercut": dict(lo=14.4, hi=15.2, mm=3, mm2=4, hard=True)}[fd]
    if fade and v["fade_length"] > 0:
        fade = dict(fade, mm=v["fade_length"], mm2=v["fade_length"] + 1)
    o["fade"] = fade
    o["lines"] = int(v["shaved_lines"])
    # ---- texture
    w = st["wave"]
    short = max(st["len"].values()) <= 95
    if tx == "straight" and v["texture"] != "auto":
        w = None
    elif tight:
        pass
    elif tx == "bend":  # not straight, not yet wavy
        w = dict(r=2.6, wl=46, flat=.6, start=4, ramp=24, nest=.35) if short else dict(r=5.5, wl=105, flat=.55, start=50, ramp=90, nest=.4)
    elif tx == "curly" and short:
        w = dict(r=4.2, wl=15, flat=1.0, start=2, ramp=9, nest=0, mirror=False, lock=1, room=.02)
        st["clumps"] = [(9, .45, .8, .5, .5), (4.4, .85, .5, .4, .26), (1.9, .5, .6, .9, .3)]
        st["rise"] = {"all": (58, 26)}
        st["grav"] = (.35, 15, 70)
    elif tx == "wavy":
        w = dict(r=8, wl=74, flat=.6, start=25, ramp=70, nest=.35)
    elif tx == "curly":
        w = dict(r=7, wl=32, flat=1.0, start=8, ramp=45, nest=0, mirror=False)
        st["clumps"] = [(11, .78, .5, .35, .30), (4.8, .70, .5, .5, .30), (2.1, .5, .6, .9, .3)]
    elif tx == "coily":
        w = dict(r=3.2, wl=12, flat=1.0, start=3, ramp=14, nest=0, mirror=False, lock=1)
        st["clumps"] = [(9, .55, .6, .5, .5), (3.6, .72, .5, .5, .35), (1.8, .4, .6, .9, .4)]
        st["grav"] = (.35, 30, 140)
        st["rise"] = {"all": (60, 30)}
    c = v["curl"]
    if c:
        if w is None and c > 0:
            w = dict(r=7 * c, wl=80 - 30 * c, flat=.6 + .4 * c, start=20, ramp=60, nest=.3)
        elif w is not None:
            w = dict(w, r=w["r"] * 2.3 ** c, wl=w["wl"] * (1 - .12 * c))
            if c < -.97:
                w = None
    if w is not None:
        z = 1.75 ** v["curl_size"]
        w = dict(w, r=w["r"] * z, wl=w["wl"] * z)
        if w.get("fine"):
            w["fine"] = dict(w["fine"], r=w["fine"]["r"] * (1.6 ** c))
    o["wave"] = w
    if tx in ("curly", "coily") or (w and w["wl"] < 45 and st["kind"] == "free"):  # enough points for every turn
        lmax = max(st["len"].values()) * o["length"]
        turns = lmax / np.sqrt((2 * np.pi * w["r"]) ** 2 + w["wl"] ** 2)
        st["points"] = int(np.clip(max(st["points"], turns * 9), 16, 110))
        st["march"] = max(st["march"], int(np.clip(turns * 9, 24, 110)))
    # ---- body, disorder
    o["volume"] = float(np.clip(v["volume"] - .55 * wet * (look.get("wet", 0) < .9), -1, 1))
    o["gravity"] = 2 ** (.9 * v["weight"])
    o["messy"] = float(np.clip(v["messiness"] + look.get("messy", 0) - .15, 0, 1.2))
    o["clump"] = float(np.clip(1 + .55 * v["clumping"] + .25 * wet, .2, 1.8))
    o["clump_size"] = 1.7 ** v["lock_size"] * (1 + .15 * wet)
    o["frizz"] = (.10 + 3.6 * (v["frizz"] + .5 * look.get("frizz", 0)) ** 1.7) * (1 - .8 * wet)
    o["fly"] = float(np.clip(.004 + .085 * v["flyaways"] * (1 + look.get("fly", 0)), 0, .2)) * (1 - .8 * wet)
    o["fly_size"] = 1.0
    o["halo"] = float(np.clip(1 + 1.6 * v["flyaways"] + look.get("fly", 0) - .8, 0, 3)) * (1 - .95 * wet)  # short new hairs standing off
    o["baby"] = 2 ** (1.2 * v["baby_hairs"])
    o["whorl"], o["spin"] = st.get("whorl", 1.0 if st["group"] in ("short", "thinning") else .35), 1.0 if g.random() < .62 else -1.0
    if "whorl" not in st:  # only short hair turns around the whorl; combed or heavy hair lies over it (turned against the comb it would stand up as a tuft)
        o["whorl"] *= (1 - .8 * float(np.clip((st["len"].get("crown", st["len"].get("all", 60)) - 30) / 35, 0, 1))) * (.3 if st.get("flow") == "back" else 1)
    o["front_share"] = float(np.clip(st.get("front_share", .45) + .55 * v["forward"], 0, 1))
    tk = v["tuck"] if v["tuck"] != "auto" else st.get("tuck", "none")
    o["tuck"] = {"none": (), "left": (1,), "right": (-1,), "both": (1, -1)}[tk]
    o["one_side"] = st.get("one_side", 0) * (-1 if part and part["x"] > 0 and st.get("one_side") else 1)
    o["ball"] = (st.get("ball", 0) + 3.2 * k + 1.2 * v["volume"]) if st.get("shape") else 0.0  # size of a trimmed shape, cm
    # ---- how many and how thick
    an = ch.ancestry
    old = float(np.clip((ch.age - 45) / 40, 0, 1))
    many = 1.05 * (1 + .05 * j[6]) * (1 - .42 * old)
    o["frizz"] += .55 * old * (1 - wet)  # grey hair is wiry
    st["len_var"] += .10 * old
    st["lock_var"] += .10 * old
    if st["kind"] == "tied" and not look.get("wet"):  # an old woman does not comb her thin hair flat to the skull: it is pinned up loosely, with air under it
        st["puff"] = st.get("puff", 0) + .95 * old
        st["sag"] = st.get("sag", .05) + .05 * old
    o["messy"] = float(np.clip(o["messy"] + .16 * old * (st["kind"] == "free"), 0, 1.2))  # fine, dry hair does not lie as one smooth shell
    o["halo"], o["fly"] = o["halo"] + .9 * old, o["fly"] * (1 + .8 * old)
    if st["hem"]:
        st["hem"] = dict(st["hem"], soft=st["hem"].get("soft", .5) + 1.5 * old)
    o["count"] = 102000 * st["count"] * many * 2 ** (.95 * v["density"])
    o["micron"] = float(an @ [76, 86, 68, 76]) * (1 + .04 * j[7]) * (1 + .36 * v["thickness"]) * (1 - .10 * np.clip((ch.age - 55) / 40, 0, 1))
    if tier == 1:
        o["micron"] *= 1 + .45 * grey_share(ch, v["grey"])  # white hairs are coarser, and light goes through them: as thin as dark ones they were a mist in which one saw the wall behind
    o["loss"] = loss_map(state, part)
    o["points"] = None
    o["max_len"] = None
    turn = 1.0 if not w else float(np.sqrt(1 + (2 * np.pi * w["r"] / w["wl"]) ** 2 * .5 * (1 + w.get("flat", 1.0) ** 2)))
    o["len"] = float(np.percentile(place_values(st["len"]), 25)) * .1 * o["length"] / turn  # typical height of the hair in cm: the skin module shades the scalp of short cuts
    if fade:
        o["len"] = min(o["len"], 1.3)
    o["wet"] = wet
    if tier > 1:  # game tiers only need the shape of the hair: fewer, thicker strands
        o["count"] *= .36
    return st, o


# ---------------------------------------------------------------- colour
def natural(ch):
    """(melanin, redness) of the natural scalp hair, without grey."""
    v = ch["hair.color"]
    if v in C.GREYED:
        m, r = C.GREYED[v][1:]
    elif v in C.NATURAL:
        m, r = C.NATURAL[v][1:]
    else:
        g = ch.rng("hair", "color")
        u, w = g.random(), g.normal()
        an = ch.ancestry
        light = float(an[2]) ** 1.6
        dark = np.array([.88 + .06 * w * .5, .16])
        ids, p = ["soft_black", "dark_brown", "brown", "chestnut", "light_brown", "dark_blond", "honey", "blond", "auburn", "ginger"], np.array([.06, .22, .22, .08, .15, .11, .04, .06, .035, .025])
        k = C.NATURAL[ids[int(np.searchsorted(np.cumsum(p) / p.sum(), u).clip(0, 9))]]
        m = lerp(dark[0], k[1], light) if u < .5 or light > .55 else dark[0]
        r = lerp(dark[1], k[2], light)
        if float(an[0]) > .4 and u > .6:
            m, r = .80, .34
        m = m + .015 * w
    m = float(np.clip(m + .28 * ch["hair.melanin"] * (1 if ch["hair.melanin"] < 0 else (1 - m) * 1.6), .0, .985))
    r = float(np.clip(r + .5 * ch["hair.redness"], 0, 1))
    return m, r


def fineness(ch):
    """Fair hair is finer than dark hair. Kept out of the geometry, so a new colour does not need new strands."""
    return float(np.interp(natural(ch)[0], [.1, .4, .7], [.86, .95, 1.0]))


def grey_share(ch, value, slow=0.0):
    """Share of hairs that turned white. value: the -1..1 control, 0 = by age."""
    g = ch.rng("hair", "grey")
    onset = float(ch.ancestry @ [36, 41, 35, 45]) + 6.5 * float(np.clip(g.normal(), -1.6, 1.8)) + slow
    x = float(np.clip((ch.age - onset) / 40, 0, 1)) ** 1.35  # about a fourth of the hairs at 55, as counted on real heads
    return x + (1 - x) * value if value > 0 else x * (1 + value)


def _lin(hexa):
    from ..registry import linear

    return np.array(linear(hexa))


def tones(ch, part="hair"):
    """Colours of one kind of hair: absorption at the root, middle and tip, share of white hairs, variation."""
    m, r = natural(ch)
    v = ch.group("hair")
    base = C.melanin_sigma(m, r)
    if part == "hair":
        out = dict(var=v["color_variation"], grey=grey_share(ch, v["grey"]), pattern=v["grey_pattern"], sun=v["sun"], natural=base)
        hc = v["color"]
        if hc in C.GREYED:
            out |= dict(grey=max(out["grey"], C.GREYED[hc][0]) * (1 + .4 * min(v["grey"], 0)), pattern="even", sun=0.0)
        dye = _lin(v["dye_color"]) if hc == "custom" else _lin(C.FASHION[hc][1]) if hc in C.FASHION else None
        s = base
        if dye is not None or v["dye"] > 0:
            k = 1.0 if dye is not None else v["dye"]
            d = C.dye_sigma(dye if dye is not None else _lin(v["dye_color"]))
            s = base * (1 - k) + d * k
            out["grey"] *= 1 - k
            out["sun"] *= .4
            out["dyed"] = k
        out["sigma"] = s
        return out
    g = ch.group(part)
    name = g.get("color", "auto")
    if name == "custom":
        s = C.dye_sigma(_lin(g["dye_color"]))
        return dict(sigma=s, var=.15, grey=0.0, pattern="even", sun=0.0, natural=s, dyed=1.0)
    if name in C.FASHION:
        s = C.dye_sigma(_lin(C.FASHION[name][1]))
        return dict(sigma=s, var=.15, grey=0.0, pattern="even", sun=0.0, natural=s, dyed=1.0)
    white = C.GREYED[name][0] if name in C.GREYED else C.GREYED[v["color"]][0] * {"brows": .55, "beard": 1.0}.get(part, .3) if name == "auto" and v["color"] in C.GREYED else 0
    if name in C.GREYED:
        m, r = C.GREYED[name][1:]
    elif name in C.NATURAL:
        m, r = C.NATURAL[name][1:]
    elif part == "brows":  # darker than the hair; the brows of red heads stay red
        copper = float(np.clip((r - .74) / .24, 0, 1)) * float(np.clip((m - .22) / .10, 0, 1))
        fair = float(np.clip((.42 - m) / .22, 0, 1))  # blond people have light brown brows, not dark ones
        m = m + max(.80 - m, 0) * .46 * (1 - .62 * copper) * (1 - .34 * fair)
        r = r * (.85 + .13 * copper)
    elif part == "lashes":
        m = max(m + .12, .70)
        r = r * .6
    elif part == "beard":
        r = min(r + .45 * g["redness"], 1)
        m = m * (1 - .10 * g["redness"])
    elif part == "bodyhair":
        m = m * .93
    if part == "brows":
        m = np.clip(m + .3 * g["shade"] * (1 if g["shade"] < 0 else 1 - m), .0, .98)
    gs = grey_share(ch, g.get("grey", 0) if part == "beard" else 0.0, {"brows": 14, "lashes": 40, "beard": -2, "bodyhair": 16}[part]) if name == "auto" else 0.0
    gs = max(gs, white)
    if part != "beard" and v["grey"] < 0:
        gs *= 1 + v["grey"]
    s = C.melanin_sigma(m, r)
    return dict(sigma=s, var=.35, grey=float(gs), pattern="even", sun=.1, natural=s)
