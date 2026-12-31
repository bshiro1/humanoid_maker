"""What people say about a body in one phrase -> controls: "black feathered wings", "cat ears and a tail", "a black eye",
"a mole on her cheek", "one blue eye and one green eye", "a prosthetic leg", "covered in mud", "glowing blue runes".

    read("a woman with ram horns and black claws")  -> ("a woman", {"horns.style": "ram", "nails.claws": .55, ...}, [notes])

hm/words.py calls it before a sentence is split, so that a horn never becomes a headband and "a glass eye" no pair of glasses.
Every rule belongs to a noun. The describing words are collected backwards from it and stop at the first one that says something
else; the place is read behind it. A rule that returns None leaves the words to the rest of the program."""
import functools
import re

from . import registry
from .animals import PHRASES_BEINGS

SIZES = {"tiny": -.7, "small": -.4, "little": -.4, "short": -.4, "stubby": -.6, "thin": 0, "big": .4, "large": .45, "long": .5, "tall": .4, "wide": .4, "broad": .4, "huge": .8, "giant": .9, "massive": .9, "enormous": .95, "gigantic": 1.0, "majestic": .5, "impressive": .4, "great": .4}
_LITTLE = frozenset("a an the his her their its my some two both pair of set very really quite rather extremely slightly and one single".split())
_LOOKS = frozenset("sharp pointed pointy curved curved curled curly straight thick thin heavy fluffy bushy smooth rough shiny glossy matte beautiful elegant ugly scary creepy fearsome terrifying cute real realistic natural nasty wicked evil dark bright pale light "
                   "deep old new fresh fine visible slight painted glowing broken torn tattered ragged".split())
_PLACE = re.compile(r"\s+(?:(?:all )?over|on|in|at|across|above|below|under|beside|near|next to|around|along|down|up|covering|through|between|from)\s+((?:(?:his|her|their|the|its|both|one|a|left|right|upper|lower|top|side|half|corner|middle|tip|of)\s+)*)"
                    r"(skin|face|cheeks?|cheekbones?|forehead|brows?|eyebrows?|chin|(?:upper |lower )?lips?|mouth|nose|temples?|eyes?|necks?|throat|jaw|head|back|arms?|forearms?|shoulders?|chest|belly|stomach|legs?|thighs?|hands?|fingers?|feet|toes?|body|whole body|entire body|limbs|spine)\b")
_NAMES = "his|her|their|the|its|a|an|my"


def _hex(word):
    return registry.named_color(word.replace("gray", "grey"))


@functools.lru_cache(maxsize=4096)
def _is_colour(w):
    if w in ("golden", "silvery", "bloody", "rusty", "clear"):
        return True
    return w in registry.SHADES or bool(_hex(w)) and w not in ("natural", "skin", "flesh", "bone")


def _colour(adj):
    """The last colour among describing words as (name, hex), or (None, None)"""
    words = {"golden": "gold", "silvery": "silver", "bloody": "blood red"}
    w = " ".join(words.get(x, x) for x in adj).split()
    for i in range(len(w)):
        for n in (3, 2, 1):
            t = " ".join(w[i:i + n])
            if len(w) - i >= n and w[i + n - 1] not in registry.SHADES and (c := _hex(t)):
                return t, c
    return None, None


def _size(adj, default=0.0):
    k = next((SIZES[x] for x in adj if x in SIZES and SIZES[x]), None)
    if k is None:
        return default
    return max(-1.0, min(1.0, round(k * (1.4 if "very" in adj or "extremely" in adj or "really" in adj else .6 if "slightly" in adj else 1.0), 2)))


def _kind(adj, table, default=None):
    for ws, v in table:
        if any(x in ws.split("|") for x in adj):
            return v
    return default


class _Ctx:
    """What a rule may know besides its own words"""

    def __init__(self, text):
        self.low = text.lower()
        self.out, self.notes, self.at = {}, [], 0

    def says(self, rx):
        return re.search(rf"\b(?:{rx})\b", self.low)

    def note(self, message, level="info"):
        if not any(n["message"] == message for n in self.notes):
            self.notes.append({"level": level, "param": "description", "message": message})


# ---------------------------------------------------------------- the rules: noun -> (words that may stand before it, what it means)
_BEASTS = "bear panda koala mouse rat horse donkey zebra pony doe fawn lamb pig boar piglet rhino demon demonic devil devilish satanic dragon draconic cat feline kitty kitten neko lion tiger wolf wolfs dog puppy fox kitsune bunny rabbit hare bat bird raven crow swan eagle angel angelic fairy fae pixie butterfly dragonfly insect moth lizard reptile reptilian crocodile snake serpent vampire " \
          "ram sheep goat ibex satyr faun bull ox cow buffalo minotaur unicorn deer stag elk moose reindeer gazelle animal beast monster cats dogs devils demons dragons angels bats wolves".split()


_SNAPPED = {"broken", "snapped", "cracked", "chipped", "splintered", "missing"}


def _horns(adj, place, noun, c):
    if _SNAPPED & set(adj):  # "a satyr with a broken horn": the horns are those of the people
        out = {"horns.broken": "left" if "left" in adj else "right" if "right" in adj or not noun.endswith("s") or "one" in adj else "both"}
        rest = [x for x in adj if x not in _SNAPPED and x not in ("one", "left", "right", "single")]
        style = _horns(rest, place, "horns", c) if rest else {}
        return (style if len(style) > 1 or style.get("horns.style") != "swept" else {}) | out
    if noun == "horn" and not ({"unicorn", "single", "one"} & set(adj) or place and place[1] in ("forehead", "head")):
        return None
    style = "branches" if noun.startswith("antler") else _kind(adj, (("unicorn|single|one", "single"), ("ram|sheep", "ram"), ("goat|ibex|satyr|faun|gazelle", "goat"), ("bull|ox|cow|buffalo|minotaur", "bull"), ("dragon|draconic|dragons", "dragon"), ("deer|stag|elk|moose|reindeer|branching|branched", "branches"),
                                                                     ("curled|curly|spiral|spiralling|twisted|corkscrew", "curl"), ("drooping|downward|hanging", "down"), ("small|tiny|little|short|stubby", "short")), "swept")
    out = {"horns.style": style}
    if style != "short" and (s := _size(adj)):
        out["horns.length"] = s
    if "thick" in adj or "heavy" in adj:
        out["horns.thickness"] = .5
    if "thin" in adj:
        out["horns.thickness"] = -.5
    if col := _colour(adj)[1]:
        out["horns.color"] = col
    return out


def _wings(adj, place, noun, c):
    name, col = _colour(adj)
    leather = {"bat", "bats", "dragon", "draconic", "dragons", "demon", "demonic", "demons", "devil", "devilish", "devils", "leathery", "leather", "vampire", "membrane"}
    kind = "leather" if leather & set(adj) else _kind(adj, (("butterfly", "butterfly"), ("dragonfly|insect", "dragonfly"), ("fairy|fae|pixie|lacewing|gossamer|transparent|moth", "lacewing"), ("bone|skeletal|skeleton", "bone"), ("feathered|feathery|feather|angel|angelic|angels|bird|raven|crow|swan|eagle", "feather")))
    if kind is None:
        kind = "leather" if c.says("demons?|devils?|succubus|incubus|dragonborn|dragon girl|vampires?|gargoyle|tiefling|imp") else "lacewing" if c.says("fair(?:y|ies)|pixie|fae|sprite") else "feather"
    if kind in ("leather", "butterfly", "bone"):
        out = {"back.item": {"leather": "wings_dragon", "butterfly": "wings_butterfly", "bone": "wings_bone"}[kind], "grown_wings.style": "none"}
        if col:
            out["back.color"] = col
            if kind == "leather":
                out["back.color2"] = col
        return out
    out = {"grown_wings.style": kind}
    if s := _size(adj):
        out["grown_wings.size"] = s
    if col:
        out["grown_wings.color"] = col
    if {"broken", "torn", "tattered", "ragged", "old"} & set(adj):
        out["grown_wings.wear"] = .8
    if {"spread", "open", "outstretched"} & set(adj):
        out["grown_wings.spread"] = .8
    return out


def _tail(adj, place, noun, c):
    if {"pony", "pig", "rat", "fish", "rats", "mermaid", "swallow", "shirt"} & set(adj) or noun == "tails" and not set(adj) & set(_BEASTS) and not c.says("fox|kitsune|nine tails"):
        return None
    style = _kind(adj, (("cat|feline|kitty|kitten|neko|lion|tiger|cats", "cat"), ("wolf|dog|puppy|wolfs|dogs|wolves", "wolf"), ("fox|kitsune|fluffy|bushy", "fox"), ("lizard|crocodile|reptile|reptilian|snake|scaly", "lizard"), ("dragon|draconic|dragons", "dragon"), ("devil|demon|demonic|devilish|satanic|forked|spaded|pointed|pointy|devils|demons", "devil")))
    if style is None:
        if {"bunny", "rabbit", "hare"} & set(adj):
            c.note("There is no rabbit's tail: tails are cat, wolf, fox, lizard, dragon and devil.", "warning")
            return {}
        style = {"cat": "cat", "wolf": "wolf", "fox": "fox"}.get(c.out.get("animal_ears.style")) or ("devil" if c.says("demons?|devils?|succubus|incubus|imp|tiefling|horns") else "wolf" if c.says("wol(?:f|ves)|dog") else "fox" if c.says("fox|kitsune") else "dragon" if c.says("dragons?|dragonborn") else "lizard" if c.says("lizard\\w*|reptil\\w*") else "cat")
    if noun == "tails" and c.says("nine tails|nine-tailed|several tails|many tails"):
        c.note("Only one tail can be worn at a time.", "info")
    out = {"tail.style": style}
    if s := _size(adj):
        out["tail.length"] = s
    if {"thick", "heavy"} & set(adj):
        out["tail.thickness"] = .5
    if col := _colour(adj)[1]:
        out["tail.color"] = col
    return out


def _beast_ears(adj, place, noun, c):
    style = _kind(adj, (("cat|kitty|kitten|neko|feline|lion|tiger|animal|beast|cats", "cat"), ("wolf|dog|puppy|wolfs|dogs", "wolf"), ("fox|kitsune", "fox"), ("rabbit|bunny|hare", "rabbit"), ("bear|panda|koala", "bear"), ("mouse|rat|mice", "mouse"), ("horse|donkey|zebra|pony", "horse"), ("deer|doe|stag|fawn|elk", "deer"), ("goat|sheep|ram|lamb|cow|bull|ox", "goat"), ("pig|boar|piglet", "pig"), ("rhino|rhinoceros", "rhino"), ("bat|bats", "bat"), ("fish|fin|finned|mermaid", "fin")))
    if style is None or c.says(r"ears (?:headband|hat|hoodie|beanie|hood|helmet|costume)"):
        return None
    out = {"animal_ears.style": style}
    if s := _size(adj):
        out["animal_ears.size"] = s
    if col := _colour(adj)[1]:
        out["animal_ears.color"] = col
    return out


def _halo(adj, place, noun, c):
    out = {"halo.style": _kind(adj, (("broken|cracked|shattered", "broken"), ("sun|radiant|spiked|rayed", "sun")), "ring")}
    if s := _size(adj):
        out["halo.size"] = s
    if col := _colour(adj)[1]:
        out["halo.color"] = col
    return out


_AREAS = (("arm|arms|forearm|forearms|leg|legs|thighs|hand|hands|limbs|shoulder|shoulders", "limbs"), ("back|spine", "back_limbs"), ("face|cheek|cheeks|forehead|cheekbones", "face"))


def _cover(kind):
    def rule(adj, place, noun, c):
        if "pair" in adj or c.says(r"dragonborn|lizard\w*|reptil\w*|kobold|drake|mermaid|merman|mer(?:folk|people)|naga|lamia|snake (?:wo)?man|cat ?folk|khajiit|tabaxi|wolf ?kin|wol(?:f|ves)|werewol\w+|worgen|fox ?folk|fox|beast ?(?:folk|man|kin)|gnoll"):
            return None  # they have it anyway: the colour is read with the people
        if kind == "fur" and not (place or {"covered"} & set(adj) or re.search(r"\b(?:wo)?m[ae]n(?: \w+){0,2} with\s*(?:\w+ ){0,3}$", c.low[:c.at])):
            return None
        out = {"fantasy.skin": "fine_scales" if kind == "scales" and {"fine", "small", "tiny", "snake", "fish", "serpent"} & set(adj) else kind}
        area = _kind([place[1]], _AREAS) if place else None
        if area:
            out["fantasy.skin_area"] = area
        elif not place and "covered" not in adj:
            out |= {"fantasy.skin_area": "patches", "fantasy.skin_amount": .7}
        if col := _colour(adj)[1]:
            out["fantasy.skin_color"] = col
        return out
    return rule


_SKINS = (("stone|rock|rocky|granite|marble|stony", "stone"), ("bark|wood|wooden|tree|barky", "bark"), ("crystal|crystalline|glass|diamond|ice|icy|gemstone", "crystal"), ("metal|metallic|steel|chrome|iron", "metal"), ("scaly|scaled|reptilian|reptile|snake|lizard|dragon|serpent|crocodile", "scales"), ("rotten|rotting|decaying|decayed", "rotten"), ("furry", "fur"))


def _skin(adj, place, noun, c):
    kind = _kind(adj, _SKINS)
    if kind is None or kind == "rotten" and c.says("zombies?|undead|ghouls?") or kind in ("scales", "fur") and _cover(kind)(["covered", *adj], None, noun, c) is None:
        return None
    out = {"fantasy.skin": kind}
    if col := _colour([x for x in adj if x not in ("ice", "steel", "iron", "rust", "stone", "crystal", "marble", "granite", "wood")])[1]:
        out["fantasy.skin_color"] = col
    return out


def _nails(adj, place, noun, c):
    claws = noun in ("claws", "talons", "claw", "talon")
    toe = noun.startswith("toe") or bool(place and place[1] in ("feet", "toe", "toes"))
    pre = "toenails" if toe else "nails"
    out = {}
    if claws:
        out[f"{pre}.claws"] = round(min(1.0, max(.25, .55 + .5 * _size(adj))), 2)
        if col := _colour(adj)[1]:
            out[f"{pre}.claw_color"] = col
        return out
    if {"clean", "short", "trimmed"} & set(adj) and not {"red", "black"} & set(adj):
        out[f"{pre}.length"] = 0.0
    name, col = _colour([x for x in adj if x not in ("rusty", "bloody")])
    if col and not (name == "yellow" and {"dirty", "old"} & set(adj)):
        out[f"{pre}.color"] = col
    if "long" in adj:
        out[f"{pre}.length"] = 16.0 if {"very", "extremely"} & set(adj) else 8.0
    for table, key in ((((("sharp|pointed|pointy|stiletto", "stiletto"), ("coffin|ballerina", "coffin"), ("almond", "almond"), ("oval", "oval"), ("round|rounded", "round"), ("square", "square"), ("bitten|chewed", "bitten"))), "shape"),
                       ((("dirty|grimy|filthy", "dirty"), ("yellowed|yellowing", "yellowed"), ("broken|brittle|cracked|split", "brittle"), ("bruised", "bruised"), ("ridged", "ridged")), "condition"),
                       ((("glitter|glittery|sparkly|glittering", "glitter"), ("matte", "matte"), ("chrome|mirror", "chrome"), ("metallic", "metallic"), ("holographic|holo", "holographic"), ("glossy|shiny", "gloss")), "finish"),
                       ((("french", "french"), ("ombre", "ombre"), ("flower|flowers|floral", "flowers"), ("heart|hearts", "hearts"), ("flame|flames", "flames"), ("striped|stripes", "stripes"), ("galaxy", "galaxy"), ("checkered|checked", "checker"), ("dotted|dots", "dots"), ("rhinestone|gem|gems|jewelled|jeweled", "gems")), "design")):
        if (v := _kind(adj, table)) is not None:
            out[f"{pre}.{key}"] = v
    if "stiletto" == out.get(f"{pre}.shape") and f"{pre}.length" not in out:
        out[f"{pre}.length"] = 8.0
    if "chipped" in adj:
        out[f"{pre}.chipped"] = .6
    if not col and ({"painted", "polished", "manicured"} & set(adj) or "polish" in noun or "varnish" in noun) and not {"no", "clear"} & set(adj):
        out[f"{pre}.color"] = _hex("red")
    if noun == "manicure" and not out:
        out = {f"{pre}.length": 4.0, f"{pre}.finish": "gloss"}
    if not out:
        return None
    if toe:
        out["toenails.same"] = False
    return out


GLOWS = {"red": "#ff2a18", "crimson": "#ff1c1c", "blue": "#3a8bff", "green": "#38ff5a", "yellow": "#ffd21e", "gold": "#ffb21e", "golden": "#ffb21e", "orange": "#ff7a1a", "purple": "#a94bff", "violet": "#a94bff", "white": "#eef4ff", "pink": "#ff5ac8", "cyan": "#45e6ff", "turquoise": "#45e6ff", "teal": "#2ff0d0"}


_SPOT = (("cheek|cheeks|face|cheekbone", "{s}_cheek"), ("lip|lips|mouth", "above_lip_{s}"), ("eye|eyes", "under_eye_{s}"), ("chin", "chin_{s}"), ("nose", "nose"), ("temple|temples", "temple_left"), ("forehead|head", "forehead"), ("brow|brows|eyebrow|eyebrows", "between_brows"), ("jaw", "jaw_{s}"))


def _mole(adj, place, noun, c):
    if noun == "moles":
        return {"moles.amount": .85 if {"many", "lots"} & set(adj) else .65}
    if noun in ("birthmark", "birthmarks", "port-wine stain", "port wine stain"):
        side = "right" if place and "right" in place[0] else "left"
        out = {"marks.birthmark": _kind([place[1].split()[-1]] if place else [], (("cheek|cheeks|face|cheekbone|jaw|chin", f"port_wine_{side}"), ("forehead|head", "forehead"), ("eye|eyes", "eye"), ("neck|throat", "neck")), "port_wine_left" if "wine" in noun else "cafe_au_lait")}
        if s := _size(adj):
            out["marks.birthmark_size"] = s
        return out
    side = "right" if place and "right" in place[0] else "left"
    spot = _kind([place[1].split()[-1]] if place else [], _SPOT, None if place else "{s}_cheek")
    return {"marks.beauty": spot.format(s=side)} if spot else {"moles.amount": .5}


def _wrinkles(adj, place, noun, c):
    if place and place[1] in ("forehead", "eye", "eyes", "mouth", "neck", "hands", "lip", "lips"):
        return {{"forehead": "wrinkles.forehead", "eye": "wrinkles.crow", "eyes": "wrinkles.crow", "mouth": "wrinkles.smile", "neck": "wrinkles.neck", "hands": "wrinkles.hands", "lip": "wrinkles.lips", "lips": "wrinkles.lips"}[place[1]]: .8 if {"deep", "heavy"} & set(adj) else .5}
    if {"forehead", "neck", "eye", "smile", "frown"} & set(adj):
        return None
    return {"wrinkles.amount": .85 if {"deep", "heavy", "many", "strong", "pronounced", "severe", "lots", "lot", "tons", "loads"} & set(adj) else .25 if {"few", "slight", "fine", "light", "first", "small", "subtle"} & set(adj) else .55}


def _burn(adj, place, noun, c):
    if {"sun", "slight", "side"} & set(adj) and "sun" in adj:
        return None
    out = {"scar.burn": round(min(1.0, .65 + .4 * _size(adj)), 2)}
    if place:
        if place[1] not in ("face", "cheek", "cheeks", "head", "forehead", "jaw", "eye", "eyes", "cheekbones", "chin", "nose", "mouth", "skin"):
            return None
        if "right" in place[0]:
            out["scars.side"] = "right"
        elif "left" in place[0]:
            out["scars.side"] = "left"
    if {"fresh", "new"} & set(adj):
        out["scars.freshness"] = .8
    return out


def _stitches(adj, place, noun, c):
    spot = _kind([place[1].split()[-1]] if place else [], (("forehead|head|temple", "forehead"), ("cheek|cheeks|face|cheekbone", "cheek"), ("lip|lips|mouth", "lip"), ("eye|eyes", "eye"), ("brow|brows|eyebrow", "brow"), ("chin", "chin"), ("jaw", "jaw"), ("nose", "nose")), "forehead" if not place else None)
    if spot is None:
        return None
    c.note("Stitches are made as a fresh, sewn-looking scar.", "info")
    return {f"scar.{spot}": .75, "scars.freshness": .7}


def _limb(kind):
    def rule(adj, place, noun, c):
        made = {"prosthetic", "artificial", "mechanical", "metal", "metallic", "steel", "iron", "bionic", "robot", "robotic", "cyber", "cybernetic", "cyborg", "android", "machine", "mech", "mechanized", "chrome", "peg", "wooden", "prosthesis"} & set(adj)
        if not made:
            return None
        wood = {"peg", "wooden"} & set(adj)
        if wood and kind == "arms":
            return None
        if noun in ("hand", "hands"):
            v = "hands"
        elif noun.endswith("s") or noun == "feet" or {"two", "both"} & set(adj):
            v = "both"
        else:
            v = "right" if "right" in adj or c.says("right (?:arm|leg|hand|foot) (?:in)?to|right (?:arm|leg|hand|foot) (?:is|with|by)") else "left"
        out = {f"cyber.{kind}": v}
        if wood:
            c.note("There is no wooden leg: an artificial leg of metal is used (cyber.legs).", "info")
        if {"rusty", "old", "worn"} & set(adj):
            out["cyber.wear"] = .7
        if col := _colour([x for x in adj if x not in ("steel", "iron", "chrome", "rusty", "metal")])[1]:
            out["cyber.color"] = col
        return out
    return rule


def _tusk(adj, place, noun, c):
    if not {"broken", "snapped", "cracked", "chipped", "missing", "splintered", "half"} & set(adj):
        return None
    return {"fantasy.broken_tusk": "left" if "left" in adj else "right" if "right" in adj or "one" in adj or not noun.endswith("s") else "both"}


def _hooves(m, c):
    _, col = _colour(m.group(0).split())
    return {"hooves.style": "single" if re.search("horse|pony|donkey|zebra|unicorn|centaur|single", m.group(0)) else "split", "shoes.item": "none", "socks.item": "none"} | ({"hooves.color": col} if col else {})


def _more_eyes(m, c):
    """Small black eyes on the forehead (hm/fantasy/manyeyes.py): "eight eyes" are six more"""
    t = m.group(0)
    n = next((k for w, k in (("eight", 8), ("six", 6), ("four", 4), ("two", 2)) if w in t), 8)
    n -= 0 if re.search("forehead|brow|extra|additional", t) else 2
    return {"fantasy.extra_eyes": {2: "two", 4: "four"}.get(n, "six")}


def _gills(adj, place, noun, c):
    return {"fantasy.gills": round(min(1.0, .55 + .4 * max(0.0, _size(adj))), 2)}


def _freckles(adj, place, noun, c):
    out = {"freckles.amount": .9 if {"many", "lots", "heavy", "lot", "tons", "loads", "countless"} & set(adj) or place and place[1] in ("body", "whole body", "entire body") else .3 if {"few", "light", "faint", "slight", "subtle"} & set(adj) else .55}
    if place and place[1] in ("body", "whole body", "entire body", "shoulders", "chest", "arms", "skin"):
        out["freckles.spread"] = .8
    if {"dark", "strong"} & set(adj):
        out["freckles.contrast"] = .6
    return out


def _tongue(adj, place, noun, c):
    out = {}
    if {"forked", "split", "snake", "serpent", "lizard", "snakelike"} & set(adj):
        out["tongue.forked"] = True
    if "pierced" in adj:
        out["tongue.piercing"] = True
    if (col := _colour(adj)[1]) and not {"silver", "golden", "gold", "silvery"} & set(adj):  # a silver tongue only talks well
        out["tongue.color"] = col
    return out or None


_BODY_WORDS = {"prosthetic", "artificial", "mechanical", "metal", "metallic", "steel", "iron", "bionic", "robot", "robotic", "cyber", "cybernetic", "cyborg", "android", "machine", "mech", "mechanized", "chrome", "peg", "wooden", "left", "right", "prosthesis"}
RULES = (  # (nouns, words that may describe them, meaning)
    ("horns?|antlers?", _SNAPPED | {"half", "one", "both", "left", "right", "curved", "curled", "spiral", "spiralling", "twisted", "corkscrew", "drooping", "downward", "hanging", "swept", "branching", "branched", "ridged"}, _horns),
    ("wings", {"feathered", "feathery", "feather", "leathery", "leather", "membrane", "skeletal", "skeleton", "bone", "transparent", "gossamer", "spread", "open", "outstretched", "lacewing"}, _wings),
    ("tails?", {"forked", "spaded", "scaly", "pony", "pig", "rat", "fish", "rats", "mermaid", "swallow", "shirt"}, _tail),
    ("ears", {"furry", "finned", "fin", "fish", "mermaid", "fluffy"}, _beast_ears),
    ("halo", {"broken", "cracked", "shattered", "sun", "radiant", "spiked", "rayed", "floating"}, _halo),
    ("scales", {"covered", "in", "with", "fish", "snake", "patches", "few"}, _cover("scales")),
    ("fur", {"covered", "in", "with", "soft"}, _cover("fur")),
    ("skin", {w for ws, _ in _SKINS for w in ws.split("|")} | {"like", "hard"}, _skin),
    ("(?:finger ?|toe ?)?nails(?: polish| varnish)?|nail (?:polish|varnish|lacquer)|manicure|claws?|talons?", {"stiletto", "coffin", "ballerina", "almond", "oval", "round", "rounded", "square", "bitten", "chewed", "dirty", "grimy", "filthy", "yellowed", "yellowing", "broken", "brittle", "cracked", "split", "bruised", "ridged", "glitter", "glittery",
        "sparkly", "chrome", "metallic", "holographic", "french", "ombre", "flower", "floral", "heart", "flame", "striped", "galaxy", "checkered", "dotted", "gem", "rhinestone", "polished", "manicured", "chipped", "clean", "trimmed", "acrylic", "fake", "gel", "finger", "toe"}, _nails),
    ("moles?|beauty ?(?:mark|spot)s?|birthmarks?|port[- ]wine stain", {"many", "lots", "prominent", "raised"}, _mole),
    ("wrinkles", {"many", "strong", "pronounced", "severe", "few", "first", "subtle", "lots", "lot", "tons", "loads", "forehead", "neck", "eye", "smile", "frown", "facial", "face"}, _wrinkles),
    ("burns?(?: scars?| marks?)?|burn wounds?", {"severe", "bad", "horrible", "terrible", "healed", "sun", "acid"}, _burn),
    ("stitches|sutures|stitched (?:wound|cut|scar)s?", {"few"}, _stitches),
    ("arms?|hands?|forearms?", _BODY_WORDS, _limb("arms")),
    ("legs?|foot|feet", _BODY_WORDS, _limb("legs")),
    ("tongue", {"forked", "split", "snake", "serpent", "lizard", "pierced", "snakelike"}, _tongue),
    ("gills", {"open", "red"}, _gills),
    ("tusks?", {"broken", "snapped", "cracked", "chipped", "missing", "splintered", "half", "one", "both", "left", "right"}, _tusk),
    ("freckles", {"many", "lots", "lot", "tons", "loads", "countless", "few", "faint", "subtle", "strong"}, _freckles),
)
OFF = {_horns: {"horns.style": "none"}, _wings: {"grown_wings.style": "none", "back.item": "none"}, _tail: {"tail.style": "none"}, _beast_ears: {"animal_ears.style": "none"}, _halo: {"halo.style": "none"}, _mole: {"marks.beauty": "none", "marks.birthmark": "none"}, _wrinkles: {"wrinkles.amount": -1.0}, _burn: {"scar.burn": 0.0},
       _skin: {"fantasy.skin": "none"}, _tongue: {"tongue.forked": False}, _freckles: {"freckles.amount": 0.0}, _gills: {"fantasy.gills": 0.0}}
OFF |= {f: {"fantasy.skin": "none"} for _, _, f in RULES if f.__qualname__.startswith("_cover")} | {f: {"cyber.arms" if n.startswith("arms") else "cyber.legs": "none"} for n, _, f in RULES if f.__qualname__.startswith("_limb")}
_STEP = {_horns: ("horns.length", "horns.thickness", .25), _wings: ("grown_wings.size", None, .25), _tail: ("tail.length", "tail.thickness", .25), _beast_ears: ("animal_ears.size", None, .25), _halo: ("halo.size", None, .25), _nails: ("nails.length", None, 4.0)}  # longer, thicker, by how much
_MAIN = ("horns.style", "grown_wings.style", "back.item", "tail.style", "animal_ears.style", "halo.style", "nails.claws", "toenails.claws", "fantasy.skin", "fantasy.skin_area", "fantasy.skin_amount")  # not touched when only "her wings" get another colour
_NO = re.compile(r"(?:\bno|\bnot any|\bwithout|\bremove|\bdelete|\btake off|\btake away|\blose|\bget rid of|\bdrop|\berase|\bhide|\black(?:s|ing)?)\s+(?:any |the |his |her |their |its |those |these |all )*$")
_MORE = ("thicker", "thinner")
_LONGER = {"bigger": 1, "larger": 1, "longer": 1, "taller": 1, "huger": 1, "smaller": -1, "shorter": -1, "tinier": -1}
_NOT_AFTER = re.compile(r"\s+(?:tattoos?|prints?|logos?|motifs?|patterns?|patches|headbands?|hats?|hoodies?|beanies?|costumes?|necklaces?|earrings?|pendants?|rings?|brooch\w*|coats?|jackets?|collars?|trims?|lined|lining|boots?|capes?|cloaks?|vests?|rugs?|stoles?|scar(?:f|ves)|warmers?|cuffs?|eyeliner|tips?|rimmed|bags?|"
                        r"guards?|wraps?|bands?|armou?r|shields?|crowns?|helmets?|tone|colou?r|care|cream|tight|suits?|pads?|braces?|bones?|hair|muscles?|cut)\b|-(?:rimmed|shaped|like|tone|tight|colou?red)")
_NOT_BEFORE = re.compile(r"(?:\btattoos?(?: of| with)?|\bprint(?:ed)?(?: of| with)?|\bpicture of|\bembroidered(?: with)?|\bimage of|\blogo of|\bhelmet with|\bmask with|\bhat with|\bcap with|\bheadband with|\bhood with|\bcoat with|\bjacket with|\bboots with|\bmade of|\btrimmed with|\blined with|\bshirt with|\bhoodie with|\bdress with)\s*(?:an?|the|two|some)?\s*$")


@functools.lru_cache(maxsize=1)
def _rules():
    return [(re.compile(rf"(?<![\w-])(?:{n})(?![\w'])"), frozenset(w), f) for n, w, f in RULES]


def _before(text, start, own):
    """The describing words right before a noun -> (words, where they begin)"""
    words, at = [], start
    toks = list(re.finditer(r"[#\w][\w'-]*|[^\s\w]", text[:start]))
    i = len(toks) - 1
    while i >= 0:
        w = toks[i].group().lower().removesuffix("'s").rstrip("'")
        if text[toks[i].end():at].strip(" "):
            break
        if w in own or w in SIZES or w in _LOOKS or w in _BEASTS or w in _LITTLE or _is_colour(w) or w == "," and words and i and (toks[i - 1].group().lower() in own | set(SIZES) | _LOOKS or _is_colour(toks[i - 1].group().lower())):
            words.insert(0, w)
            at = toks[i].start()
            i -= 1
            continue
        parts = w.split("-")
        if len(parts) > 1 and all(p in own or p in SIZES or p in _LOOKS or p in _BEASTS or p in ("like", "looking") or _is_colour(p) for p in parts):  # demon-like, blood-red
            words[:0] = parts
            at = toks[i].start()
            i -= 1
            continue
        break
    while words and words[0] in ("and", "of", ",", "in", "with"):  # "blue eyes and | black horns": the first word belongs to the sentence
        n = re.match(r"\s*(?:and|of|,|in|with)\s*", text[at:], re.I)
        at += n.end() if n else 0
        words.pop(0)
    return [w for w in words if w != ","], at


# ---------------------------------------------------------------- whole phrases that are no "adjective noun place"
_COL = r"((?:(?:very|bright|dark|light|pale|deep|ice|icy|steel|sky|electric|neon|emerald|golden|blood|honey|olive|grey|gray|blue|green)[ -])?[a-z]+)"
_EYE_WORDS = {"icy blue": "ice_blue", "gray": "grey", "golden": "gold", "black": "near_black", "dark": "dark_brown", "bright blue": "light_blue", "bright green": "light_green", "emerald": "deep_green", "emerald green": "deep_green", "sky blue": "light_blue", "steel blue": "blue_grey", "pale blue": "ice_blue", "dark blue": "deep_blue", "blood red": "crimson", "milky": "white"}


def _eye(name):
    ids = registry.params()["eyes.color"].choice_ids
    n = re.sub(r"[ -]+", " ", name.strip().lower())
    n = _EYE_WORDS.get(n, n.replace("gray", "grey").replace(" ", "_"))
    return n if n in ids and n not in ("auto", "custom") else next((x for x in (n.split("_")[-1],) if x in ids and x not in ("auto", "custom")), None)


def _two_eyes(m, c):
    a, b = _eye(m.group(1)), _eye(m.group(2))
    return {"eyes.color": a, "eyes.right_color": b} if a and b else None


def _odd_eyes(m, c):
    said = [e for x in re.findall(r"[a-z]+(?: (?:blue|green|brown|grey))?", (m.groupdict().get("said") or "")) if (e := _eye(x))]
    said = list(dict.fromkeys(said))[:2]
    a, b = said if len(said) == 2 else (said + ["brown", "blue"])[:2] if said and said[0] != "brown" else ("blue", "brown")
    return {"eyes.color": a, "eyes.right_color": b}


def _all_black(m, c):
    w = next(x for x in m.groups() if x)
    return {"black": {"eyes.color": "black", "eyes.sclera": "black"}, "white": {"eyes.color": "white", "eyes.sclera": "porcelain", "eyes.pupil_shape": "none"}, "red": {"eyes.color": "crimson", "eyes.sclera": "blood"}}.get(w)


def _blind_eye(m, c):
    return {"eyes.blind": .85, "eyes.special_side": "right" if "right" in m.group(0) else "left"}


def _false_eye(m, c):
    kind = {"glass": "glass", "robot": "camera", "robotic": "camera", "cybernetic": "camera", "cyber": "camera", "bionic": "camera", "mechanical": "clockwork", "prosthetic": "glass", "artificial": "glass", "fake": "glass", "led": "led", "steel": "steel", "camera": "camera", "camera lens": "camera", "clockwork": "clockwork", "holographic": "hologram", "hologram": "hologram", "crystal": "gem", "gem": "gem", "jewelled": "gem"}[m.group("kind")]
    out = {"eyes.artificial": kind, "eyes.special_side": "right" if "right" in m.group(0) else "left"}
    if m.group("two"):
        out["eyes.special_side"] = "both"
    for w in (m.group("col") or "").split():
        if h := GLOWS.get(w) or _hex(w):
            out |= {"eyes.artificial_color": h} | ({"eyes.glow": 1.2, "eyes.glow_color": h} if "glowing" in m.group("col") else {})
    if "glowing" in (m.group("col") or "") and "eyes.glow" not in out:
        out["eyes.glow"] = 1.2
    return out


def _glow(m, c):
    col = next((h for w in (m.group("a") or "").split() + (m.groupdict().get("b") or "").split() if (h := GLOWS.get(w) or _hex(w))), None)
    n = m.group("what")
    kind = "veins" if n.startswith("vein") else "cracks" if n.startswith(("crack", "fissure")) else "circuits" if n.startswith(("circuit", "line", "wire")) else "spots" if n.startswith(("spot", "dot", "freckle")) else "runes"
    out = {"fantasy.glow": kind, "fantasy.glow_strength": 1.2 if "glow" in m.group(0) else .45}
    if col:
        out["fantasy.glow_color"] = col
    return out


_DIRT = {"mud": {"marks.mud": .7, "outfit.mud": .8}, "dirt": {"marks.dirt": .7, "outfit.dirt": .8}, "filth": {"marks.dirt": .8, "outfit.dirt": .8, "outfit.stains": .4}, "grime": {"marks.dirt": .7, "outfit.dirt": .7}, "dust": {"outfit.dust": .85, "marks.dirt": .3}, "sand": {"outfit.dust": .8, "marks.dirt": .25}, "flour": {"outfit.dust": .8},
         "soot": {"marks.dirt": .85, "outfit.dirt": .6}, "ash": {"outfit.dust": .8, "marks.dirt": .5}, "coal": {"marks.dirt": .85, "outfit.dirt": .7}, "sweat": {"marks.sweat": .85, "outfit.wet": .25}, "oil": {"marks.dirt": .5, "outfit.stains": .7}, "grease": {"marks.dirt": .5, "outfit.stains": .7}, "snow": {"outfit.snow": .8}, "blood": {"blood.splatter": .75, "blood.hands": .7, "outfit.blood": .6}, "paint": {"outfit.stains": .8}, "slime": {"marks.wet": .8, "outfit.wet": .6, "outfit.stains": .9, "outfit.stain_color": "#7fae4f"}, "goo": {"marks.wet": .8, "outfit.wet": .6, "outfit.stains": .9, "outfit.stain_color": "#7fae4f"}, "honey": {"marks.wet": .6, "outfit.stains": .8, "outfit.stain_color": "#b87a1e"}, **{w: {"outfit.stains": .85, "outfit.stain_color": h} for ws, h in (("chocolate gravy", "#3a1f12"), ("ketchup sauce", "#8f1d14"), ("coffee tea", "#4a2c18"), ("wine", "#5a1326"), ("ink", "#10131c"), ("food soup cake", "#8a5a2c")) for w in ws.split()}, "scars": {"scar.cheek": .6, "scar.brow": .5, "scar.chin": .5, "scar.forehead": .4}, "freckles": {"freckles.amount": .9, "freckles.spread": .5},
         "sweat and dirt": {"marks.sweat": .7, "marks.dirt": .7, "outfit.dirt": .5}, "sweat and blood": {"marks.sweat": .7, "blood.splatter": .7, "outfit.blood": .5}, "dirt and blood": {"marks.dirt": .7, "outfit.dirt": .7, "blood.splatter": .7, "outfit.blood": .5}, "blood and mud": {"marks.mud": .7, "outfit.mud": .7, "blood.splatter": .7, "outfit.blood": .5}}


def _covered(m, c):
    key = re.sub(r"\s+", " ", m.group("in"))
    d = _DIRT.get(key) or _DIRT.get(" and ".join(reversed(key.split(" and "))))
    if d is None and " and " in key:
        d = {k: v for x in key.split(" and ") for k, v in _DIRT.get(x, {}).items()}
    if d and m.groupdict().get("hue") and "outfit.stains" in d and (h := _hex(m.group("hue"))):
        d = d | {"outfit.stain_color": h}
    return dict(d) if d else None


def _war_paint(m, c):
    cols = [h for w in re.findall(r"[a-z]+", m.group("a") or "") if (h := _hex(w))]
    place = m.group("place") or ""
    out = {"face_paint.design": "war_band" if "eye" in place else "tribal" if "tribal" in m.group(0) else "war_stripes"}
    if cols:
        out["face_paint.color"] = cols[0]
    if len(cols) > 1:
        out["face_paint.color2"] = cols[1]
    return out


def _cannot(what, why):
    def rule(m, c):
        c.note(f"Not available: {what}. {why}", "warning")
        return {}
    return rule


def _missing_limb(kind):
    def rule(m, c):
        side = "right" if "right" in m.group(0) else "left"
        c.note(f"No body part can be missing: the {side} {kind[:-1]} is made as an artificial one (cyber.{kind}={side}). Set it to 'none' for a natural {kind[:-1]}.", "info")
        return {f"cyber.{kind}": side}
    return rule


def _ear_rings(m, c):
    return {"earrings.item": "earrings_punk" if re.search(r"many|multiple|several|lots|lot of|ears full", m.group(0)) else "earrings_studs"}


def _paint_look(m, c):
    k = re.sub(r"[ -]", "_", m.group("k"))
    k = {"sugar_skull": "sugar_skull", "day_of_the_dead": "sugar_skull", "calavera": "sugar_skull", "skeleton": "skull", "spider_web": "spiderweb", "cracked": "cracked_doll", "porcelain_doll": "cracked_doll", "broken_doll": "cracked_doll"}.get(k, k)
    if k in registry.params()["makeup.look"].choice_ids:
        return {"makeup.look": k}
    return {"face_paint.design": k} if k in registry.params()["face_paint.design"].choice_ids else None


def _look(m, c):
    from . import words
    mood = words._moods().get(words._norm(m.group("mood")))
    return {"expression.mood": mood} if isinstance(mood, str) else None


_WHO = rf"(?:(?:{_NAMES}) )?"
_COLOURS = r"(?:(?:[a-z]+ (?:and )?){1,3}?)"
PHRASES = (  # tried in this order, before the nouns
    *PHRASES_BEINGS,  # "overgrown with moss", "half of his face a skull"
    (rf"\b(?:with |has |have |having )?one {_COL}(?: eye)?,? (?:and|&) (?:one|the other|another|an?|(?:his|her|their) other) {_COL} eye\b", _two_eyes),
    (rf"\bone {_COL} eye,? (?:and|&) (?:one|the other|another|the other one)(?: is)? {_COL}\b", _two_eyes),
    (rf"\b{_WHO}{_COL} left eye,? (?:and|&) {_WHO}{_COL} right eye\b", _two_eyes),
    (rf"\bleft eye (?:is |= ?)?{_COL},? (?:and )?{_WHO}right eye (?:is |= ?)?{_COL}\b", _two_eyes),
    (r"\b(?:has )?(?:complete |central |sectoral )?heterochromia(?: eyes)?(?:[ ,:(]+(?:with )?(?P<said>(?:one )?[a-z]+(?: blue| green| brown| grey)? (?:eye )?(?:and|/|&) (?:one )?[a-z]+(?: blue| green| brown| grey)?)(?: eyes?)?\)?)?", _odd_eyes),
    (r"\b(?:two )?(?:different(?:ly)?|mismatched|odd|mismatching)[ -](?:colou?red )?eyes\b(?:[ ,:(]+(?P<said>(?:one )?[a-z]+(?: blue| green)? and (?:one )?[a-z]+(?: blue| green)?)\)?)?", _odd_eyes),
    (r"\beyes (?:(?:of|in|with|have|are) )?(?:two )?(?:a )?different colou?rs?\b", _odd_eyes),
    (r"\bburn victim\b|\b(?:badly |severely |horribly )?burn(?:ed|t) face\b|\bhalf (?:of )?(?:his|her|their|the) face (?:is |was )?(?:badly |severely )?burn(?:ed|t)\b", lambda m, c: {"scar.burn": .9} | ({"scars.side": "right"} if c.says("right side") else {})),
    (r"\b(black|white|red) eyes,? (?:without|with no|and no|no) (?:any )?(?:whites?|pupils?)\b|\b(?:all|completely|entirely|totally|solid|pure|fully|pitch)[ -](black|white|red) eyes\b|\bentire eyes? (?:is |are )?(black|white|red)\b|\beyes (?:that )?(?:are )?(?:all|completely|entirely|totally|solid|fully|pitch)[ -](black|white|red)\b", _all_black),
    (r"\b(?:one |a |the )?(?:blind|milky|clouded|cloudy|dead)(?: white| grey)? (?:in (?:one|the left|the right|his left|his right|her left|her right) eye|(?:left |right )?eye)\b(?!s)|\bblind on one (?:eye|side)\b|\bone (?:blind|milky|clouded|white|dead) eye\b", _blind_eye),
    (r"\b(?:an? |one |the )?(?P<col>(?:glowing )?(?:red |blue |green |yellow |orange |white )?)(?P<two>two )?(?P<kind>glass|robot|robotic|cybernetic|cyber|bionic|mechanical|prosthetic|artificial|fake|led|steel|camera(?: lens)?|clockwork|holographic|hologram|crystal|gem|jewelled) (?:left |right )?eye\b(?!s|wear|glass)", _false_eye),
    (r"\b(?:(?:a|one|two|both|his|her|the|swollen|big|bad|left|right|black) )*(?:black (?:left |right )?eye)\b(?!s)(?! ?(?:shadow|liner|patch|make))(?: (?:on|at) (?:the|his|her|their) (?:left|right)(?: side| eye)?)?", lambda m, c: {"bruise.eye_right" if "right" in m.group(0) else "bruise.eye_left": .7} | ({"bruise.eye_left": .7, "bruise.eye_right": .7} if "two" in m.group(0) or "both" in m.group(0) else {})),
    (rf"\b(?:with )?tears (?:running |streaming |rolling |flowing )?(?:down|on) {_WHO}(?:face|cheeks?)\b|\btear[- ]stained (?:face|cheeks)\b|\bin tears\b", lambda m, c: {"eyes.tears": .9, "eyes.tear_tracks": .8, "eyes.redness": .4}),
    (rf"\btears in {_WHO}eyes\b|\b(?:teary|tearful|tear[- ]filled|watery)(?:[ -]eye[sd]| eyes)\b", lambda m, c: {"eyes.tears": .65, "eyes.wetness": .85, "eyes.redness": .25}),
    (r"\b(?:an? |some |the )?(?P<a>(?:(?!with\b|and\b|has\b|have\b|having\b|of\b)[a-z]+ ){0,2})glowing (?P<b>(?:(?!with\b|and\b)[a-z]+ ){0,2}?)(?P<what>veins?|cracks?|fissures|runes?|rune tattoos|symbols|sigils|glyphs|tattoos?|markings?|marks|patterns?|circuit lines|circuits?|circuitry|lines|wires|spots|dots|freckles)(?: (?:all )?(?:on|over|in|under|across|along|covering) (?:(?:his|her|their|the|its|whole|entire) )*(?:skin|body|face|arms?|chest|back|hands?|neck|legs?))?\b", _glow),
    (r"\b(?P<a>(?:(?:red|blue|green|purple|golden|gold|white|orange|yellow|pink|cyan|black|dark|ancient|magic|magical|arcane|strange|mystic|mystical) )*)(?P<what>runes|sigils|glyphs|arcane symbols|magic symbols|circuit lines|circuits|circuitry|cracks)(?: (?:carved|painted|etched|burned|drawn|running|tattooed))?(?: (?:all )?(?:into|on|over|in|under|across|along|covering) (?:(?:his|her|their|the|its|whole|entire) )*(?:skin|body|face|arms?|chest|back|hands?|neck|legs?))\b", _glow),
    (r"\b(?:is |was |all |and )?(?:covered|cover(?: him| her| them| it)?|caked|smeared|splattered|spattered|splashed|coated|plastered|drenched|soaked|dusted|full)(?: (?:all over|from head to toe|head to toe))? (?:in|with|of|by) (?:(?:fresh|dried|wet|dry|thick|sticky|slimy|gooey|some|lots of|a lot of|a layer of|battle|(?P<hue>red|black|brown|green|blue|yellow|orange|purple|pink|white|grey|gray|golden|silver)) )*(?P<in>(?:mud|dirt|filth|grime|dust|sand|flour|soot|ash|coal|sweat|oil|grease|snow|blood|paint|slime|goo|honey|chocolate|gravy|ketchup|sauce|coffee|tea|wine|ink|food|soup|cake|scars|freckles)(?: and (?:mud|dirt|grime|dust|soot|sweat|oil|grease|blood|ash))?)\b", _covered),
    (rf"\b(?P<a>(?:(?:red|blue|black|white|green|yellow|orange|brown|dark|bright|and|stripes? of) )*)(?:tribal |viking |celtic |native |smeared )?(?:war[ -]?paint|tribal (?:face )?paint|face[ -]?paint)(?: (?P<place>(?:on|across|over|around|under|below) (?:(?:his|her|their|the|its|both) )*(?:face|cheeks?|eyes?|nose|forehead|body|skin)))?\b", _war_paint),
    (r"\b(?:an? )?(?P<k>half[ -]skull|sugar[ -]skull|day of the dead|calavera|skull|skeleton|clown|mime|jester|tiger|leopard|cat|butterfly|zombie|spider ?web|cracked doll|broken doll|porcelain doll|cracked|ghost|geisha|egyptian|scales|camouflage|camo)[ -](?:face )?(?:make[ -]?up|face[ -]?paint|paint)(?: on (?:his|her|their|the) face)?\b", _paint_look),
    (r"\b(?:one|single)[ -]armed\b|\b(?:missing|lost|without|lacks|lacking) (?:an?|one|his|her|their|the)(?: left| right| one)? (?:arm|hand|forearm)\b|\b(?:with )?(?:only )?one arm\b(?! (?:up|raised|in|on|behind|around|folded))|\b(?:left|right|an?) arm (?:is )?missing\b|\bamputated (?:left |right )?arm\b|\barm amputee\b", _missing_limb("arms")),
    (r"\b(?:one|single)[ -]legged\b|\b(?:missing|lost|without|lacks|lacking) (?:an?|one|his|her|their|the)(?: left| right| one)? (?:leg|foot)\b|\b(?:with )?(?:only )?one leg\b(?! (?:up|raised|over|crossed|in))|\b(?:left|right|a) leg (?:is )?missing\b|\bamputated (?:left |right )?leg\b|\b(?:leg )?amputee\b", _missing_limb("legs")),
    (r"\b(?:(?:multiple|many|several|lots of|a lot of|some|two|three) )*ear(?:lobe)? piercings?\b|\b(?:multiple|many|several|lots of) piercings (?:in|on) (?:(?:his|her|their|the|both|left|right) )*ears?\b|\b(?:both )?ears? pierced\b|\bpierced ears?\b", _ear_rings),
    (r"\b(?:an? |one |the )?(?:single )?(?:gold|golden|silver|steel|metal) tooth\b", lambda m, c: {"teeth.metal": "one", "teeth.metal_kind": "silver" if "silver" in m.group(0) else "steel" if "steel" in m.group(0) or "metal" in m.group(0) else "gold"}),
    (rf"\b(?:an? )?(?:small |big |wide |little |slight )*gap (?:between|in) {_WHO}(?:two )?(?:upper )?(?:front )?teeth\b|\bgap[ -]?toothed\b|\btooth gap\b|\bdiastema\b", lambda m, c: {"teeth.gap": .85 if "big" in m.group(0) or "wide" in m.group(0) else .35 if "small" in m.group(0) or "slight" in m.group(0) or "little" in m.group(0) else .6}),
    (rf"\b(?:with )?{_WHO}tongue (?:is )?(?:sticking |hanging |poking )?out\b|\bstick(?:s|ing) out {_WHO}tongue\b", lambda m, c: {"expression.tongueOut": .9, "expression.jawOpen": .25}),
    (r"\b(?:light |deep |heavy |bad |severe |old )*acne scars?(?:ring)?\b|\bpock[ -]?marks?\b|\bpock[ -]?marked(?: face| skin)?\b|\bpitted skin\b", lambda m, c: {"marks.acne_scars": .8 if re.search("heavy|deep|bad|severe", m.group(0)) else .55}),
    (r"\b(?:sharp |small |long |pointed |big )*vampire (?:fangs|teeth)\b", lambda m, c: {"teeth.fangs": .8 if "long" in m.group(0) or "big" in m.group(0) else .55}),
    (r"\b(?:an? )?(?:monobrow|uni-?brow|connected (?:eye)?brows)\b", lambda m, c: {"brows.style": "unibrow"}),
    (r"\bmono[ -]?lid(?:s|ded)?(?: eyes)?\b|\bsingle eyelids\b|\bepicanthic folds?\b", lambda m, c: {"eyes.shape": "monolid"}),
    (r"\b(?:visible |defined |ripped |washboard |chiselled |chiseled |rock hard |strong )*(?:abs|abdominals|washboard stomach|washboard belly|eight[ -]pack)\b", lambda m, c: {"belly.abs": .8, "body.definition": .35}),
    (r"\b(?:hunched|bent|crooked|hunch)[ -]?back(?:ed)?\b|\bstooped (?:back|posture|over)\b", lambda m, c: {"back.hunch": .65, "pose.slouch": .4}),
    (r"\balbin(?:ism|istic)\b", lambda m, c: {"skin.tone": "albino", "hair.color": "white", "brows.color": "white", "lashes.color": "white", "eyes.color": "ice_blue"}),
    (r"\bmade (?:entirely |completely |out )?of (?P<m>stone|rock|marble|granite|wood|bark|crystal|glass|ice|diamond|metal|steel|gold|silver|bronze|copper)\b(?! (?:jewel|chain|ring|armou?r))", lambda m, c: None if re.search(r"(?:crown|ring|armou?r|mask|helmet|necklace|chain|sword|belt|jewel\w*|bracelet|staff|shoes|shirt|cloth\w*)\s*$", c.low[:m.start()]) else {"fantasy.skin": {"stone": "stone", "rock": "stone", "marble": "stone", "granite": "stone", "wood": "bark", "bark": "bark", "crystal": "crystal", "glass": "crystal", "ice": "crystal", "diamond": "crystal"}.get(m.group("m"), "metal")} | ({"fantasy.skin_color": _hex(m.group("m"))} if m.group("m") in ("gold", "silver", "bronze", "copper") else {})),
    (rf"\b(?:with |has |have |wears |wearing )?(?:an? |the )?(?:very |slightly |rather |deeply )?(?P<mood>[a-z]+(?: [a-z]+)?) (?:look|expression|facial expression|gaze|stare|glare)(?: (?:on|in) {_WHO}(?:face|eyes))?\b(?! (?:like|as|at|good|great|cool|and feel))", _look),
    (r"\b(?:four|six|extra|multiple|several|three) arms\b|\b(?:third|extra) arm\b", _cannot("more than two arms", "Every body has two arms and two legs.")),
    (r"\b(?:two|three|second|multiple) heads?\b", _cannot("a second head", "Make two people and join them in your engine.")),
    (rf"\b(?:with |has |have |having )?{_WHO}(?:(?:cloven|split|single|big|small|large|heavy|black|dark|brown|grey|gray|white|pale|golden|red|goat|devil|demon|deer|cow|bull|ox|pig|boar|sheep|satyr|faun|horse|pony|donkey|zebra|unicorn|centaur)(?:'?s)? )*(?:hooves|hoofs|hoof|hoofed feet|hooved feet)(?: (?:for|instead of|in place of|as) {_WHO}(?:feet|foot|shoes))?\b", _hooves),
    (r"\b(?:with |has |have |having )?(?:(?:two|four|six|eight|several|many|multiple|extra|more|some|a few|additional|small|little|tiny|black|dark|spider|beady|shiny) )*eyes (?:on|across|over) (?:(?:his|her|their|the|its) )?(?:forehead|brow)\b|\b(?:(?:two|four|six|eight) )?(?:extra|additional|many|multiple|several) (?:(?:small|little|tiny|black|dark|spider|beady|shiny) )*eyes\b|\b(?:four|six|eight) (?:(?:small|little|tiny|black|dark|spider|beady|shiny) )*eyes\b|\bspider(?:'?s)? eyes\b", _more_eyes),
    (r"\b(?:a |one |single )?(?:third eye|three eyes|extra eyes|many eyes|multiple eyes|four eyes|eye on (?:his|her|the) forehead)\b|\bcyclops\b", _cannot("more or fewer than two eyes", "A face paint or tattoo can suggest one: tattoo1.design=eye, tattoo1.place=forehead.")),
    (r"\b(?:an? )?hook (?:for a |as a |instead of a )?(?:left |right )?hand\b|\bhook for a hand\b|\bhand(?: is)? replaced (?:by|with) a hook\b", _cannot("a hook hand", "An artificial hand is there: cyber.arms=left or hands.")),
    (r"\b(?:six|seven|four|three|extra|missing) fingers?\b", _cannot("another number of fingers", "Every hand has five fingers.")),
    (r"\b(?:made (?:entirely |completely |out )?of|made from) (?:pure |living |liquid )?(?:slime|goo|jelly|water|fire|flames?|smoke|sand|gas|light|shadows?)\b", _cannot("a body of slime, water or fire", "Skin of any colour, gloss and glow is there: skin.color, skin.oil, fantasy.glow; \"a slime girl\", \"a fire demon\", \"a water elemental\" are known.")),
    (r"\bcentaur(?:s|ess)?\b|\bhorse body\b", _cannot("the body of a horse", "Every body has two legs. Horse's ears and a tail are there: animal_ears.style, tail.style.")),
    (r"\b(?:with |wears |wearing )?(?:an? )?hearing aids?\b", _cannot("hearing aids", "Nearest: outfit headset (hat.item=headset).")),
    (r"\b(?:an? )?tentacles?\b", _cannot("tentacles", "Nearest: horns.style, tail.style or fantasy.gills.")),
    (r"\b(?:sitting |seated )?(?:in|with|using|on) an? (?:electric )?wheelchair\b|\bwheelchair user\b", lambda m, c: (c.note("There is no wheelchair: the person sits (pose sit_chair); put your engine's own chair under them.", "warning"), {"pose": "sitting on a chair"})[1]),
)


@functools.lru_cache(maxsize=1)
def _compiled():
    return [(re.compile(p), f) for p, f in PHRASES]


_HINT = re.compile(r"\b(?:horns?|hoof\w*|hoov\w+|antlers?|wings|tails?|ears?|halo|scales|fur|skin|\w*nails?|manicure|claws?|talons?|moles?|beauty|birthmarks?|port|wrinkles|burns?|stitch\w*|sutures|arm|arms|hand|hands|forearms?|legs?|foot|feet|tongue|eyes?|eyed|heterochromia|tears|teary|tearful|glow\w*|runes|sigils|glyphs|symbols|circuit\w*|cracks|cover|covered|caked|smeared|sp\w+tered|splashed|coated|plastered|"
                   r"drenched|soaked|dusted|full|\w*paint|makeup|make-up|make up|\w+armed|armed|legged|amputee|pierced|piercings?|tooth|teeth|\w*toothed|diastema|acne|pock\w*|pitted|fangs|\w*brow|brows|eyebrows|mono\w*|eyelids|epicanthic|abs|abdominals|washboard|pack|back|hunch\w*|stooped|albin\w+|made|heads?|cyclops|hook|fingers?|tentacles?|centaur\w*|horse|hearing|wheelchair|gills|tusks?|freckles|look|expression|gaze|stare|glare|spider|arach\w+|driders?|insect\w*|mantis|bug|ant|beetle|moth|wasp|bee|fly|cockroach|slimes?|jelly|goo|ooze|blob|moss\w*|lichen\w*|overgrown|frost\w*|rime|slimy|skull|bone)\b", re.I)


def _changed(f, adj, noun, tail, own, c, has):
    """"make her horns longer", "paint the nails black", "turn his wings into bat wings" -> (controls, letters used behind the noun), or (None, 0)"""
    m = re.match(r"\s+(?:to (?:be |look )?|into |look |be |are |is )?((?:much |a (?:bit|little|lot) |slightly |way |even |very |really )?)([a-z][a-z-]*(?:(?:,| and|) (?!and\b|with\b|the\b|her\b|his\b|make\b|give\b|add\b)[a-z][a-z-]*){0,3})(?=\s*(?:$|[,.;]|and\b|with\b))", tail)
    said = m.group(2).replace(",", " ").split() if m else []
    said = [x for x in said if x != "and"]
    if said and not all(x in _LONGER or x in _MORE or x in own or x in SIZES or x in _LOOKS or x in _BEASTS or _is_colour(x) for x in said):
        said, m = [], None
    how = {"much": 1.8, "way": 2, "even": 1, "a lot": 1.8, "a bit": .6, "a little": .6, "slightly": .5}.get(m.group(1).strip() if m else "", 1.0)
    steps = [x for x in [*adj, *said] if f in _STEP and (x in _LONGER or x in _MORE)]
    got = f([x for x in [*adj, *said] if x not in steps], None, noun, c) or {}
    mine = steps or set(adj) & {"the", "her", "his", "their", "its"} and not set(adj) & {"a", "an", "some"}
    if f is _beast_ears and not got and has.get("animal_ears.style") in (None, "none"):  # "bigger ears" are the ears of a human being
        return None, 0
    there = any(has.get(k) not in (None, "none", "auto", 0) for k in got if k in ("horns.style", "grown_wings.style", "tail.style", "animal_ears.style", "halo.style", "nails.claws")) or f is _wings and str(has.get("back.item")).startswith("wings")
    if (mine or there) and not (set(adj) | set(said)) & (own | set(_BEASTS)) - {"covered", "in", "with"}:
        got = {k: v for k, v in got.items() if k not in _MAIN}
    for x in steps:
        k = _STEP[f][0] if x in _LONGER else _STEP[f][1]
        k = "nails.claws" if k == "nails.length" and noun.startswith(("claw", "talon")) else k
        if k:
            by = (.2 if k == "nails.claws" else _STEP[f][2]) * how * (_LONGER.get(x) or (1 if x == "thicker" else -1))
            got[k] = f"{by:+.2f}"
    return (got, m.end() if m and said else 0) if got else (None, 0)


def read(text, change=False):
    """(the text without the phrases about the body, {control: value}, [notes]). change: the text is a wish about somebody who exists already
    (their values, or True): "black horns" keeps the shape of horns that are there"""
    text = str(text)
    if not _HINT.search(text):
        return text, {}, []
    text = text.replace("’", "'")
    c = _Ctx(text)
    P = registry.params()

    def keep(got):
        for k, v in got.items():
            if k in P or "." not in k:
                c.out[k] = v

    for rx, f in _compiled():
        for _ in range(4):
            m = rx.search(text.lower())
            if not m:
                break
            got = f(m, c)
            if got is None:
                break
            keep(got)
            text = text[:m.start()] + " , " + text[m.end():]
            c.low = text.lower()
    for rx, own, f in _rules():
        at = 0
        while m := rx.search(text.lower(), at):
            at = m.end()
            low = text.lower()
            if _NOT_AFTER.match(low, m.end()) or _NOT_BEFORE.search(low[:m.start()]):
                continue
            adj, start = _before(low, m.start(), own | set(_LONGER) | set(_MORE) | {"much", "even"} if change else own)
            if _NOT_BEFORE.search(low[:start]) or text[m.start()].isupper() and re.search(r"[A-Z][\w'.]*\s+$", text[:m.start()]):  # Captain Horn, Mr. Nails
                continue
            place = _PLACE.match(low, m.end())
            covered = re.search(r"\b(?:is |are )?(?:covered|clad)(?: all over| entirely| completely)? (?:in|with|by)\s*$", low[:start])
            if covered:
                adj, start = ["covered", *adj], covered.start()
            like = re.match(r"\s+(?:like|of)\s+(?:an? |the )?([a-z]+)\b", low[m.end():])  # "horns like a ram", "skin like stone"
            if like and (like.group(1) in _BEASTS or f is _skin and like.group(1) in own):
                adj = adj + [like.group(1)]
            else:
                like = None
            c.at, end = start, place.end() if place else m.end() + (like.end() if like else 0)
            if (gone := _NO.search(low[:start])) and f in OFF or f is _nails and gone and m.group(0).startswith(("claw", "talon")):
                got, start = OFF.get(f, {"nails.claws": 0.0, "toenails.claws": 0.0}), gone.start()
            elif change and not place and not like:
                got, more = _changed(f, adj, m.group(0), low[m.end():], own, c, change if hasattr(change, "get") else {})
                end += more
            else:
                got = f(adj, (place.group(1).split(), place.group(2)) if place else None, m.group(0), c)
            if got is None:
                continue
            keep(got)
            text = text[:start] + " , " + text[end:]
            c.low = text.lower()
            at = start + 3
    if not c.out and not c.notes:
        return text, {}, []
    text = re.sub(r"\b(?:with|and|has|have|having|plus|but|also)\s*(?:an?|the|his|her|their|its|some)?\s*(?=[,;.]|$)", " ", re.sub(r"\s+", " ", text), flags=re.I)
    if change:
        text = re.sub(r"\b(?:turn|change|make|replace|swap|transform)\s+(?:his|her|their|the|its)\s+(?:left |right |both |real |natural )?[a-z]+\s+(?:into|with|to|by|for)\s*(?=[,;.]|$)", " ", text, flags=re.I)  # "turn her right arm into | a robot arm"
        text = re.sub(r"(?:^|(?<=[,;.]))\s*(?:and |then )*(?:please )?(?:make|give|add|put|turn|change|set|paint|dye|colou?r|let|have)?(?: (?:him|her|them|it|the|his|their|its|an?|on|have|get))*\s*(?=[,;.]|$)", " ", text, flags=re.I)
    text = re.sub(r"(?:\s*,)+\s*(?=and\b|with\b)", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"\s*,(?:\s*,)+", ",", re.sub(r"\s+,", ",", text))).strip(" ,;"), c.out, c.notes
