"""What is special about a person, in words: for somebody who cannot see them (used by api.describe)."""
from . import registry

HEADS = {  # control -> the animal this head belongs to
    "fox_face": "fox", "cat_face": "cat", "bull_face": "bull", "bear_face": "bear", "rabbit_face": "rabbit", "horse_face": "horse", "pig_face": "pig", "rhino_face": "rhino", "goat_face": "goat", "sheep_face": "sheep",
    "deer_face": "deer", "mouse_face": "mouse", "bird_face": "bird", "croc_face": "crocodile", "ape_face": "ape", "shell_face": "insect", "dragon_face": "dragon", "newt_face": "amphibian", "muzzle": "wolf",
}
NAMES = {"wolfkin": "wolf", "catfolk": "cat", "foxfolk": "fox", "half_orc": "half-orc", "tiefling": "tiefling", "lizardfolk": "lizard", "dragonborn": "dragon", "catgirl": "", "none": ""}
MADE_OF = {"stone": "stone", "bark": "tree", "crystal": "crystal", "metal": "metal", "bandages": "mummy"}
OWN_SKIN = {"lizardfolk", "dragonborn", "catfolk", "wolfkin", "foxfolk", "robot", "alien", "goblin", "troll", "ghoul", "orc", "demon", "skeleton"}  # peoples that nobody asks for their continent
SURFACE = {"scales": "scales", "fine_scales": "fine scales", "fur": "fur", "stone": "skin of stone", "bark": "skin of bark", "crystal": "skin of crystal", "rotten": "rotting flesh", "metal": "skin of metal", "bandages": "linen bandages"}
CLOTHES = {"torn": "torn", "frayed": "frayed", "patches": "patched", "fade": "worn out", "dirt": "dirty", "mud": "muddy", "dust": "dusty", "stains": "stained", "blood": "bloody", "burnt": "burnt", "wet": "wet", "snow": "covered in snow"}
SKIN = {
    "marks.dirt": "dirt on the skin", "marks.mud": "mud on the skin", "marks.wet": "wet skin", "marks.sweat": "sweat", "marks.sunburn": "sunburn", "freckles.amount": "freckles", "marks.acne": "acne", "marks.acne_scars": "acne scars",
    "marks.vitiligo": "vitiligo", "marks.rosacea": "rosacea", "marks.dark_circles": "dark circles under the eyes", "eyes.tear_tracks": "tears on the cheeks",
}


def _label(pid, value):
    return next((c[1] for c in registry.params()[pid].choices if c[0] == value), str(value))


def _low(s):
    """"Bat ears" -> "bat ears", "V shape" stays."""
    return s[:1].lower() + s[1:] if s[1:2].islower() else s


def _much(x, weak=.25, strong=.7):
    return "a little " if x < weak else "very " if x > strong else ""


def _colour(c):
    return registry.color_name(c) if c else ""


def being(v):
    """The word before "man" or "woman" for somebody who is not simply human: "orc", "tiger", "android"; "" for people."""
    race = v["fantasy.race"]
    if race == "robot" or v["cyber.body"] != "none":
        return "robot"
    head = next((w for k, w in HEADS.items() if v.get("fantasy." + k, 0) > .6), "")
    if head == "cat":
        head = {"tiger": "tiger", "leopard": "leopard", "zebra": "striped cat"}.get(v["fantasy.markings"], "lion" if max(v["fur.mane"], v["fur.ruff"]) > .5 else "cat")
    elif head == "bird" and v["beak.style"] in ("raven", "eagle", "owl", "parrot", "heron", "duck"):
        head = v["beak.style"]
    if head:
        return head
    if v["fantasy.skin"] in MADE_OF and v["fantasy.skin_amount"] > .6 and v["fantasy.skin_area"] == "all":
        return MADE_OF[v["fantasy.skin"]]
    return NAMES.get(race, _label("fantasy.race", race).lower())


def human_skin(v):
    """Can anybody see where this person's family comes from?"""
    covered = v["fantasy.skin"] != "none" and v["fantasy.skin_amount"] > .6 and v["fantasy.skin_area"] == "all"
    return not (covered or v["fantasy.race"] in OWN_SKIN or v["cyber.body"] != "none" or any(v.get("fantasy." + k, 0) > .6 for k in HEADS))


def special(v):
    """Everything ordinary people do not have: ["fur", "horns: ram, curled", "machine left arm" ...]"""
    out, on = [], lambda k: v.get(k, "none") not in ("none", "", None)
    if on("fantasy.bones"):
        out.append("a walking skeleton of bare bones")
    if v.get("fantasy.snakes", 0) > .02:
        out.append("living snakes for hair")
    if v.get("fantasy.skull_side", "none") != "none":
        out.append(f"the {v['fantasy.skull_side']} half of the face a bare skull")
    if v.get("fantasy.growth", "none") != "none" and v["fantasy.growth_amount"] > .02:
        how = "traces of" if v["fantasy.growth_amount"] < .25 else "overgrown with" if v["fantasy.growth"] in ("moss", "lichen") else "covered in"
        out.append(f"{how} {v['fantasy.growth']}")
    if on("fantasy.skin") and v["fantasy.skin_amount"] > .05:
        s = "feathers" if v["fantasy.skin"] == "fur" and v["fantasy.bird_face"] > .5 else SURFACE[v["fantasy.skin"]]
        out.append(s + (" on parts of the body" if v["fantasy.skin_amount"] < .6 or v["fantasy.skin_area"] != "all" else ""))
    if on("fantasy.markings"):
        out.append(_low(_label("fantasy.markings", v["fantasy.markings"])))
    if on("horns.style"):
        out.append("horns: " + _low(_label("horns.style", v["horns.style"])) + (f" ({v['horns.broken']} broken off)" if on("horns.broken") else ""))
    if on("animal_ears.style"):
        out.append("fins at the ears" if v["animal_ears.style"] == "fin" else _low(_label("animal_ears.style", v["animal_ears.style"]).split(",")[0]) + " ears")
    elif v["ears.pointed"] > .25 or v["ears.elf_length"] > .25:
        out.append("long pointed ears" if v["ears.elf_length"] > .4 else "pointed ears")
    if on("beak.style"):
        out.append("beak: " + _low(_label("beak.style", v["beak.style"])))
    if on("tail.style"):
        out.append("tail: " + _low(_label("tail.style", v["tail.style"])))
    if on("hooves.style") and v.get("shoes.item") in ("none", "auto", "", None):
        out.append("cloven hooves" if v["hooves.style"] == "split" else "hooves of a horse")
    if on("fantasy.extra_eyes"):
        out.append(f"{v['fantasy.extra_eyes']} small black eyes on the forehead")
    if on("grown_wings.style"):
        out.append(" ".join(x for x in ("open" if v["grown_wings.spread"] > .5 else "folded", _colour(v["grown_wings.color"]), "wings of a bird" if v["grown_wings.style"] == "feather" else "wings of a " + v["grown_wings.style"]) if x))
    for k, w in (("crest.style", "crest"), ("antenna.style", "antennas"), ("halo.style", "halo"), ("face_plate.style", "face plate")):
        if on(k):
            out.append(f"{w}: {_low(_label(k, v[k]))}")
    for k, w, least in (("teeth.tusks", "tusks", .1), ("teeth.fangs", "fangs", .2), ("nails.claws", "claws", .2), ("fantasy.gills", "gills", .2), ("fantasy.warts", "warts", .3), ("fantasy.panels", "panel lines on the skin", .2), ("cyber.joints", "machine joints", .2)):
        if v[k] > least:
            out.append(w + (f" ({_low(_label('fantasy.broken_tusk', v['fantasy.broken_tusk']))} broken)" if k == "teeth.tusks" and on("fantasy.broken_tusk") else ""))
    if on("fantasy.glow") and v["fantasy.glow_strength"] > .05:
        out.append(f"{_low(_label('fantasy.glow', v['fantasy.glow']))} shining {_colour(v['fantasy.glow_color'])}")
    for k, one in (("cyber.arms", "arm"), ("cyber.legs", "leg")):
        if on(k):
            out.append({"left": f"machine left {one}", "right": f"machine right {one}", "both": f"machine {one}s", "hands": "machine hands"}[v[k]])
    if on("cyber.body"):
        out.append("the whole body is a machine (" + _low(_label("cyber.body", v["cyber.body"])).replace(":", ",") + ")")
    side = {"left": "left eye", "right": "right eye"}.get(v["eyes.special_side"], "both eyes")
    if on("eyes.artificial"):
        out.append(f"artificial, {side}: {_low(_label('eyes.artificial', v['eyes.artificial']))}")
    if on("eyes.contact"):
        out.append(f"contact lenses, {side}: {_low(_label('eyes.contact', v['eyes.contact']))}")
    if v["eyes.right_color"] != "same":
        out.append("the right eye has another colour: " + (_colour(v["eyes.right_custom"]) if v["eyes.right_color"] == "custom" else _low(_label("eyes.right_color", v["eyes.right_color"]))))
    if v["eyes.blind"] > .3 or v["eyes.cataract"] > .4:
        out.append(f"clouded, {side}")
    if v["eyes.glow"] > .1:
        out.append("glowing eyes")
    if v["eyes.pupil_shape"] not in ("round", "none"):
        out.append(_low(_label("eyes.pupil_shape", v["eyes.pupil_shape"]).split(" (")[0]) + " pupils")
    if v["eyes.sclera"] not in ("natural", "custom"):
        out.append(_low(_label("eyes.sclera", v["eyes.sclera"])) + " eyeballs")
    if on("teeth.metal"):
        out.append(f"{v['teeth.metal_kind'].replace('_', ' ')} teeth: {_low(_label('teeth.metal', v['teeth.metal']))}")
    if on("teeth.grill"):
        out.append(f"grill: {_low(_label('teeth.grill', v['teeth.grill']))}")
    if on("teeth.braces"):
        out.append("braces on the teeth")
    if v["teeth.missing"] > .1:
        out.append("missing teeth")
    return out


def makeup(ch):
    """The look and what of it anybody would notice: ["Smoky", "smoky eyes", "dark red lipstick"]"""
    from .skin.makeup import chosen

    v, m = ch.values, chosen(ch)
    out = [_label("makeup.look", v["makeup.look"]) + " look"] if v["makeup.look"] != "none" else []
    if m["eyeshadow"] != "none" and m["shadow"] > .15:
        out.append(f"{_colour(m['lid'])} eyeshadow, {_low(_label('eyeshadow.style', m['eyeshadow']))}")
    if m["liner"] != "none":
        out.append(f"eyeliner, {_low(_label('eyeliner.style', m['liner']))}")
    if m["lipstick"] > .15:
        out.append(f"{_colour(m['lip_color'])} lipstick, {_low(_label('lipstick.finish', m['lip_finish']))}")
    out += [w for k, w, least in (("blush", "blush", .25), ("mascara", "mascara", .3), ("coverage", "foundation", .4), ("glitter", "glitter", .05)) if m[k] > least]
    if m["under_marks"] != "none":
        out.append(_low(_label("makeup.accents", m["under_marks"])))
    if out and m["wear"] > .3:
        out.append("worn off")
    return out, m


def paint(m):
    """Face paint in words, or ""."""
    if m["face_paint"] == "none" or m["paint_amount"] < .05:
        return ""
    colours = [_colour(m[k]) for k in ("paint_color", "paint_color2", "paint_color3") if m[k]]
    return f"{_label('face_paint.design', m['face_paint'])} ({', '.join(dict.fromkeys(colours))})" + (", worn off" if m["paint_wear"] > .4 else "")


def clothes(v):
    """The state of the clothes: "very dirty, torn"."""
    return ", ".join(_much(v["outfit." + k]) + w for k, w in CLOTHES.items() if v["outfit." + k] > .08)


def skin(v):
    """Marks on the skin beside scars, bruises and tattoos."""
    out = [w for k, w in SKIN.items() if v[k] > (.4 if k == "marks.dark_circles" else .12)]
    if v["marks.beauty"] != "none":
        out.append("beauty mark: " + _low(_label("marks.beauty", v["marks.beauty"])))
    if v["marks.birthmark"] != "none":
        out.append("birthmark: " + _low(_label("marks.birthmark", v["marks.birthmark"])))
    return out


def nails(v):
    c = " and ".join(x for x in (_colour(v["nails.color"]), _colour(v["nails.color2"]) if v["nails.design"] != "plain" else "") if x)
    out = [c + " nail polish"] if c else []
    if v["nails.design"] != "plain":
        out.append(_low(_label("nails.design", v["nails.design"])))
    if v["nails.length"] > .4:
        out.append("long")
    return ", ".join(out)
