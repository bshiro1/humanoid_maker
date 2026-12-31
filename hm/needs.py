"""Nothing may silently do nothing. A detail whose main control is off (a lip liner colour without lip liner, the size of a tattoo that was never
chosen, the colour of a hat nobody wears) switches the main control on, and the notes say so. A main control that was set to 0 or "none" in the same
breath always wins; then the notes say that the detail has no effect.

registry.resolve calls `switch_on` last. Specs that this program wrote itself ("humanoid": 1) are taken as they are.
"""
from __future__ import annotations

import functools
import re

# details > main control = value that switches it on. Details without a dot belong to the part of the first one.
TABLE = """
lipstick.second_color > lipstick.style = two_tone
lipstick.color,finish,style,second_color,overline > lipstick.amount = 0.8
lipstick.liner_color > lipstick.liner = 0.6
blush.color,style > blush.amount = 0.5
highlight.color > highlight.amount = 0.5
glitter.color,place,size > glitter.amount = 0.6
eyeshadow.crease,outer,height > eyeshadow.style = gradient
eyeshadow.amount,lid,finish > eyeshadow.style = wash
eyeliner.wing > eyeliner.style = winged
eyeliner.smudge > eyeliner.style = smudged
eyeliner.color,thickness > eyeliner.style = classic
brows.makeup_color > brows.makeup = 0.6
makeup.contour_color > makeup.contour = 0.5
makeup.shade,base_finish > makeup.coverage = 0.5
face_paint.color,color2,color3,amount,wear > face_paint.design = war_stripes
hair.dye_color > hair.dye = 1.0
hair.streak_color,streak_style > hair.streaks = 0.5
hair.tip_color,ombre_softness > hair.ombre = 0.6
hair.root_color,root_natural > hair.root_length = 0.3
hair.second_color > hair.two_tone = true
hair.grey_pattern > hair.grey = 0.4
hair.fade_length > hair.fade = mid
beard.dye_color > beard.color = custom
beard.length,density,patchiness,cheek_line,neck_line,moustache,volume,curl,messiness,thickness,pointed,color,dye_color,redness,grey > beard.style = short
brows.dye_color > brows.color = custom
lashes.dye_color > lashes.color = custom
eyes.color_outer,color_inner,color_ring > eyes.color = custom
eyes.right_custom > eyes.right_color = custom
eyes.sclera_color > eyes.sclera = custom
eyes.central_color > eyes.central = 0.6
eyes.sector_color,sector_angle,sector_side > eyes.sector = 0.5
eyes.contact_color > eyes.contact = circle
eyes.artificial_color > eyes.artificial = first
eyes.glow_color,glow_part > eyes.glow = 1.0
teeth.metal_kind > teeth.metal = one
hooves.size,color,hair > hooves.style = split
teeth.braces_kind,braces_color > teeth.braces = both
teeth.grill_place > teeth.grill = gold
nails.claw_color > nails.claws = 0.6
nails.color2 > nails.design = french
nails.condition_amount > nails.condition = dirty
toenails.claw_color > toenails.claws = 0.6
toenails.color2 > toenails.design = french
toenails.condition_amount > toenails.condition = dirty
toenails.length,shape,condition,condition_amount,color,color2,finish,design,chipped,gel,claws,claw_color > toenails.same = false
marks.birthmark_size > marks.birthmark = port_wine_left
scars.side,freshness > scar.* = scar.cheek 0.6
bruise.age > bruise.* = bruise.eye_left 0.6
blood.dry > blood.* = blood.splatter 0.5
freckles.size,spread,contrast > freckles.amount = 0.5
expression.strength > expression.mood = happy
outfit.stain_color > outfit.stains = 0.5
low_poly.outline_color > low_poly.outline = 0.5
fantasy.skin_color,skin_color2,skin_area,skin_size,sheen > fantasy.skin = fine_scales
fantasy.growth_amount,growth_color > fantasy.growth = moss
fantasy.markings_color > fantasy.markings = tiger
fantasy.snake_color > fantasy.snakes = 1.0
fantasy.tusk_thickness,broken_tusk > teeth.tusks = 0.8
horns.color,length,thickness,curl,spread,broken > horns.style = swept
fantasy.shading_color > fantasy.shading = 0.6
fantasy.glow_color,glow_strength > fantasy.glow = first
cyber.color > cyber.arms = both
"""
SHAPES = re.compile(r"^(\w+)\.(shape|type)_amount$")  # how strong a ready-made shape is: we cannot guess which one was meant
GARMENT = {"top": "t-shirt", "bottom": "jeans", "dress": "dress", "layer": "sweater", "jacket": "jacket", "shoes": "sneakers", "hat": "cap", "glasses": "glasses", "gloves": "gloves", "neckwear": "scarf", "socks": "socks", "tights": "tights", "belt": "belt", "mask": "mask",
           "necklace": "necklace", "bracelet": "bracelet", "watch": "watch", "ring": "ring", "earrings": "earrings", "piercing": "piercing", "armor": "armor", "held": "bag", "held_left": "shield"}
DETAILS = frozenset("color color2 color3 fabric pattern pattern_color pattern_color2 pattern_size fit fade torn dirt print print_text print_image print_place print_size print_color print_color2 print_style print_font".split())  # what is said of a garment, not which one
ALONE = frozenset("skin.color gums.color tongue.color nails.color toenails.color eyes.pupil_color mouth.inner_color eyeliner.waterline hair.tie_color".split())  # colours that need nobody


@functools.lru_cache(maxsize=1)
def rules():
    """[(details, main control or part.*, value)] for the controls that exist here, special cases first"""
    from . import registry

    P = registry.params()
    out, seen = [], set()
    for line in TABLE.strip().splitlines():
        a, _, b = line.partition(" > ")
        main, _, on = b.partition(" = ")
        head = a.split(".")[0]
        ds = tuple(d for d in (x if "." in x else f"{head}.{x}" for x in a.split(",")) if d in P)
        if main.endswith(".*"):
            if any(k.startswith(main[:-1]) for k in P) and ds:
                out.append((ds, main, tuple(on.split())))
                seen |= set(ds)
            continue
        if not ds or main not in P:
            continue
        out.append((ds, main, _value(P[main], on)))
        seen |= set(ds)
    for i in range(1, 5):
        t = f"tattoo{i}."
        if t + "design" in P:
            out += [((t + "text",), t + "design", "text"), (tuple(t + x for x in ("place", "size", "turn", "flip", "color", "faded") if t + x in P), t + "design", "tribal")]
            seen |= {k for k in P if k.startswith(t)}
    heads = {}
    for k in P:
        heads.setdefault(k.split(".")[0], []).append(k)
    for h, ks in heads.items():  # parts nobody described above: "horns.color" needs "horns.style", "scales.color" needs "scales.amount"
        if f"{h}.item" in P or h in ("expression", "pose", "outfit", "low_poly", "identity", "makeup", "marks", "eyes", "teeth", "hair", "skin"):
            continue
        main = next((f"{h}.{n}" for n in ("style", "design", "kind", "type", "amount") if f"{h}.{n}" in P and P[f"{h}.{n}"].default in ("none", 0.0) and (P[f"{h}.{n}"].kind == "choice" or P[f"{h}.{n}"].min == 0)), None)
        if main is None or any(m == main for _, m, _ in out):
            continue
        ds = tuple(k for k in ks if k != main and k not in seen and not (P[k].kind == "slider" and P[k].min == 0 and P[k].default == 0 or P[k].kind == "choice" and P[k].default == "none"))
        if ds:
            out.append((ds, main, _value(P[main], "first" if P[main].kind == "choice" else "0.6")))
    return out


def _value(p, text):
    if p.kind == "choice":
        ids = p.choice_ids
        return text if text in ids else next((c for c in ids if c not in ("none", "auto", "natural", "same", "plain", "clean", "")), ids[0])
    return {"true": True, "false": False}.get(text) if text in ("true", "false") else float(text)


def _empty(p, v):
    return v in ("", "auto", "none", False, None) if p.kind != "slider" and p.kind != "int" else v == p.default


def _is_off(vals, main, P):
    if main.endswith(".*"):
        return not any(vals[k] for k in P if k.startswith(main[:-1]) and k not in ("bruise.age", "blood.dry") and P[k].kind == "slider")
    p, v = P[main], vals[main]
    if main == "beard.style":
        return v == "none" or v == "auto"
    if main == "hair.dye":
        return v < .02 and vals["hair.color"] != "custom"
    if main == "toenails.same":
        return v is True
    if main == "lipstick.style":
        return v not in ("two_tone", "gradient", "ombre")
    if main == "hair.fade":
        return v == "none" or v == "auto" and not vals["hair.style"].endswith("_fade")
    if main.endswith(".design") and main[:-6] + "image" in P and vals[main[:-6] + "image"]:
        return False
    if main == "expression.mood":
        return v == "neutral" and not any(vals[k] for k in P if k.startswith("expression.") and P[k].kind == "slider" and k != "expression.strength")
    if p.kind == "choice":
        return v in ("none",) or v == p.default and v in ("natural", "same", "plain", "clean") or (main.endswith(".color") and v != "custom")
    return not v if p.kind != "slider" else v <= 1e-6


def _by_look(vals, main):
    """Does the chosen make-up look bring this along?"""
    look = vals.get("makeup.look", "none")
    if look == "none" or main.split(".")[0] not in ("lipstick", "blush", "highlight", "glitter", "eyeshadow", "eyeliner", "brows", "makeup", "face_paint"):
        return False
    try:
        from .skin.looks import LOOKS
        from .skin.makeup import KEYS
    except ImportError:
        return False
    x = LOOKS.get(look, {}).get(KEYS.get(main, ""), 0)
    return x not in (0, "none", "")


@functools.lru_cache(maxsize=256)
def _brings(race, main):
    """Has this people fur, scales or metal arms of its own? Then its colour needs no switch."""
    if race == "none":
        return False
    from . import registry
    from .fantasy import races

    v = races.defaults(registry.defaults() | {"fantasy.race": race}, 0).get(main)
    return v not in (None, "none", "", 0, 0.0)


STAYS = -.8  # what hair.grey becomes when somebody of a certain age is to have brown hair


def _hair_as_asked(vals, given, notes):
    """Age turns hair white. Who asks for brown hair gets brown hair at any age, with a little grey in it."""
    from .hair.color import GREYED, NATURAL

    age = vals["identity.age"]
    if "hair.color" in given and "hair.grey" not in given and age > 42 and vals["hair.color"] in NATURAL and vals["hair.color"] not in GREYED and abs(vals["hair.grey"]) < 1e-6:
        vals["hair.grey"] = STAYS
        name = str(vals["hair.color"]).replace("_", " ")
        notes.add("info", "hair.grey", f"{name[0].upper() + name[1:]} hair was asked for, so at {age:g} only a little of it is grey: set hair.grey={STAYS}. With hair.grey=0 age decides.")
        if "beard.grey" not in given and "beard.color" not in given and abs(vals["beard.grey"]) < 1e-6 and vals["beard.style"] != "none" and vals["identity.sex"] >= .5:
            vals["beard.grey"] = -.5
    elif "identity.age" in given and not {"hair.color", "hair.grey"} & given and vals["hair.grey"] == STAYS:  # somebody made older turns grey after all
        vals["hair.grey"] = 0.0
        if vals["beard.grey"] == -.5 and "beard.grey" not in given:
            vals["beard.grey"] = 0.0


def switch_on(vals, given, notes, seed=0):
    """`given`: ids of everything that was asked for in this call. Changes `vals`."""
    from . import registry

    P = registry.params()
    given = set(given)
    told = set()
    h = float(vals.get("body.height") or 0)
    if "body.height" in given and 0 < h < 140:  # a halfling of 110 cm: the body is made at 140, the engine makes it smaller
        if h > 20:
            notes.add("warning", "body.height", f"{h:.0f} cm was asked for, the smallest body is 140 cm. It was made 140 cm tall: scale the exported figure by {h / 140:.2f} in your game.")
        vals["body.height"] = 140.0
    try:
        _suit(vals, given, notes)
        _white_tie(vals, given, notes)
        _company(vals, given, notes)
        _covered(vals, notes)
        if not getattr(notes, "inside", False):  # the outfit of a role is not known yet while its hair is read: a cap nobody chose would cost the wizard his hat
            _hinted(vals, given, notes, seed)
            _calm(vals, given, notes, seed)
            _dressed(vals, given, notes, seed)
            _under(vals, given, notes)
            _top_free(vals, given, notes)
            if vals["outfit.look"] in _ITS_HUE and vals["dress.item"] not in ("auto", "none") and "dress.color" not in given and vals["dress.color"] in ("auto", None, ""):
                vals["dress.color"] = _ITS_HUE[vals["outfit.look"]]  # "a bride in a lace dress with long sleeves"
    except ImportError:  # no wardrobe
        pass
    _hair_as_asked(vals, given, notes)
    for ds, main, on in rules():
        ask = [d for d in ds if d in given and not _empty(P[d], vals[d])]
        if not ask or not _is_off(vals, main, P):
            continue
        if main.split(".")[0] in ("fantasy", "cyber", "horns", "tail", "animal_ears", "crest", "hooves", "antenna", "halo", "grown_wings") and main not in given and _brings(vals.get("fantasy.race", "none"), main):
            continue
        if main == "hair.grey" and (vals["identity.age"] >= 42 and vals[main] > -.7 or main in told):  # grey by age already
            continue
        what = ", ".join(ask)
        if main.endswith(".*"):
            if any(k in given for k in P if k.startswith(main[:-1]) and k not in ask):
                continue
            vals[on[0]] = float(on[1])
            notes.add("info", ask[0], f"{what} shows only together with one of {main}: set {on[0]}={on[1]}.")
            continue
        if main == "beard.style" and vals["beard.style"] == "auto" and "beard.style" in given:
            continue
        if main == "beard.style" and vals["identity.sex"] < .5 and "beard" not in getattr(notes, "spoken", ()):  # "grizzled" is said of women too
            vals.update({d: P[d].default for d in ask})
            continue
        if main == "expression.mood" and vals[main] == "neutral" and main in given:  # the strength came with a role
            vals.update({d: P[d].default for d in ask})
            continue
        if main == "eyes.color" and main in given and vals[main] != "custom" and vals.get("fantasy.race", "none") != "none":  # the species has its own eyes, the user asked for others
            continue
        if main in given and main not in told:
            loud = [d for d in ask if vals[d] != P[d].default]
            if loud and not getattr(notes, "inside", False):  # a role that has grey hair and no beard is not a contradiction of the user
                notes.add("warning", main, f"{', '.join(loud)} has no effect, because {main} is {_say(vals[main])}.")
            continue
        if _by_look(vals, main):
            continue
        old = vals[main]
        vals[main] = on
        told.add(main)
        given.add(main)
        notes.add("info", main, f"{what} shows only with {main}: set {main}={_say(on)} (it was {_say(old)}).")
    if vals.get("fantasy.snakes", 0) > .3 and vals["hair.style"] != "bald" and "hair.style" not in given:  # they grow where the hair would be
        vals["hair.style"] = "bald"
        notes.add("info", "hair.style", "The snakes take the place of the hair: set hair.style=bald.")
    look = vals.get("makeup.look", "none")
    if look != "none":  # "this look, but without lipstick": 0 is what a look replaces, so it needs a hair more
        for k in given:
            if k.split(".")[0] in ("lipstick", "blush", "highlight", "glitter", "brows", "mascara", "makeup", "face_paint") and P[k].kind == "slider" and P[k].min == 0 and P[k].default == 0 and vals[k] == 0 and _by_look(vals, k):
                vals[k] = 1e-4
    if ("makeup.amount" in given or "makeup.wear" in given) and look == "none" and "makeup.look" not in given and not any(vals[k] for k in ("lipstick.amount", "blush.amount", "makeup.coverage", "mascara.amount")) and vals["eyeshadow.style"] == vals["eyeliner.style"] == "none" and not (vals["makeup.amount"] == 1 and not vals["makeup.wear"]):
        if vals["makeup.amount"] > 0:
            vals["makeup.look"] = "natural" if vals["makeup.amount"] < 1.1 else "glam" if "glam" in P["makeup.look"].choice_ids else "natural"
            notes.add("info", "makeup.look", f"makeup.amount shows only with make-up: chose makeup.look={vals['makeup.look']}.")
    for k in given:
        m = SHAPES.match(k)
        if m and vals[k] != P[k].default and vals.get(f"{m[1]}.{m[2]}") == "natural":
            notes.add("warning", k, f"{k} has no effect until {m[1]}.{m[2]} is one of {', '.join(c for c in P[f'{m[1]}.{m[2]}'].choice_ids[1:9])}.")
    _nothing_over(vals, given, P, seed, getattr(notes, "from_role", None), getattr(notes, "own", ()))
    _clothes(vals, given, notes, P, seed)
    if getattr(notes, "shade", None):
        _shade_all(vals, notes, P, seed)
    if getattr(notes, "dye", None):
        _dye_all(vals, given, notes, P, seed)
    if getattr(notes, "fit", None) is not None:
        _fit_all(vals, given, notes, P, seed)
    if any(k.startswith("outfit.") or k.partition(".")[2] in DETAILS and f"{k.partition('.')[0]}.item" in P for k in given):
        try:
            from .outfit import wear

            for level, key, text in wear.remarks(_Person(vals, seed)):
                notes.add(level, key, text)
        except ImportError:  # no wardrobe
            pass


def _nothing_over(vals, given, P, seed, role=None, own=()):
    """Somebody who asks for a white T-shirt wants to see it: what the automatic outfit would wear over the garments that were named stays in the wardrobe."""
    named = {k[:-5] for k in given if k.endswith(".item") and vals[k] not in ("auto", "none", "")}
    if vals["outfit.look"] not in ("auto", role) or not named & {"top", "bottom", "dress", "layer", "jacket"}:
        return
    over = {"layer", "jacket", "neckwear", "belt"} if "dress" in named else {"layer", "jacket"} if "top" in named else {"jacket"} if "layer" in named else set()
    if vals["outfit.look"] == role and named & {"top", "dress", "layer", "jacket"} and not _over_armour(vals["jacket.item"] if "jacket" in named else ""):  # "a soldier in a red T-shirt": the outfit of a role gives way as well
        over |= {"armor"}
    try:
        from .outfit import library, wear

        have = library.catalogue()
        swim = [s for s in ("dress", "bottom") if s in named and vals[f"{s}.item"] in have and "swim" in (library.item(vals[f"{s}.item"]).info.get("tags") or ())]
        from .outfit import looks

        his = (looks.table().get(role) or {}).get("wear") or {}  # the shorts of a boxer are swimming trunks in the wardrobe, and he keeps his gloves and boots
        swim = [s for s in swim if (his.get({"dress": "one_piece"}.get(s, s)) or {}).get("item") != vals[f"{s}.item"]]
        if swim and not named & {"top", "layer", "jacket", "shoes"}:
            over = {"layer", "jacket", "neckwear", "belt", "shoes", "socks", "gloves", "hat"} | ({"top"} if swim == ["bottom"] and vals["identity.sex"] > .5 else set())
        auto = {library.SLOTS[it.slot][2] for it, _ in wear.chosen(_Person(vals, seed))} if over else ()
    except Exception:  # noqa: BLE001 - without the wardrobe nothing is worn
        return
    for s in over - named - set(own):
        if s in auto and vals.get(f"{s}.item") == "auto" and not any(k.startswith(s + ".") for k in given):
            vals[f"{s}.item"] = "none"


def _over_armour(item):
    """A tabard is made to be worn over mail and plate: the knight keeps his armour under it."""
    from .outfit import library

    return item in library.catalogue() and library.item(item).layer > library.SLOTS["armor"][1]


def _say(v):
    return "automatic" if v == "" else str(v).lower() if isinstance(v, bool) else f"{v:g}" if isinstance(v, float) else str(v)


class _Person:
    """Just enough of a character to ask what it wears"""

    def __init__(self, vals, seed):
        self.values, self.seed = vals, int(vals.get("identity.face_seed") or 0) or seed
        self.sex = float(vals["identity.sex"])
        self.age = float(vals["identity.age"])

    def __getitem__(self, k):
        return self.values[k]

    def rng(self, *key):
        from .character import rng

        return rng(self.seed, *key)


def _clothes(vals, given, notes, P, seed):
    """A colour, cloth or pattern for something that is not worn: put it on."""
    slots = {}
    for k in given:
        pre, _, what = k.partition(".")
        if what in DETAILS and f"{pre}.item" in P and not _empty(P[k], vals[k]):
            slots.setdefault(pre, []).append(k)
    if not slots:
        return
    for pre, ks in slots.items():
        if any(x in given and vals[x] for x in (f"{pre}.pattern_color", f"{pre}.pattern_color2", f"{pre}.pattern_size")) and not vals.get(f"{pre}.pattern") and f"{pre}.pattern" in P:
            if f"{pre}.pattern" not in given:
                own = vals[f"{pre}.item"] in _patterned()
                if not own:
                    vals[f"{pre}.pattern"] = "stripes" if "stripes" in P[f"{pre}.pattern"].choice_ids else P[f"{pre}.pattern"].choice_ids[-1]
                    notes.add("info", f"{pre}.pattern", f"{', '.join(k for k in ks if 'pattern_' in k)} shows only with a pattern: chose {pre}.pattern={vals[f'{pre}.pattern']}.")
    try:
        from .outfit import library, wear

        worn = {library.SLOTS[it.slot][2]: it for it, _ in wear.chosen(_Person(vals, seed))}
    except Exception:  # noqa: BLE001 - without the wardrobe there is nothing to put on
        return
    for pre, ks in slots.items():
        if pre in worn:
            info = worn[pre].info
            n = max(len(info.get("regions", ())), len(info.get("colors", ())) if "mask" in (info.get("maps") or {}) else 0) or 1  # a painted thing has an area for every colour it came with
            for i in (2, 3):
                if f"{pre}.color{i}" in ks and i > n:
                    notes.add("warning", f"{pre}.color{i}", f"{worn[pre].info.get('label', worn[pre].id)} has only {n} part{'s' if n > 1 else ''} to colour, so {pre}.color{i} does not show.")
            continue
        item = f"{pre}.item"
        what = ", ".join(sorted(ks))
        if item in given and vals[item] == "none":
            notes.add("warning", item, f"{what} has no effect, because {item} is none.")
            continue
        if pre in ("underwear", "undertop"):  # hidden under the clothes, but worn when they are off
            notes.add("info", what, f"{what} is covered by the clothes; outfit.look=underwear shows it.")
            continue
        parts_ = [p for p in ("jacket", "layer", "top", "bottom") if p in worn] if pre == "dress" else []
        if parts_ and any(vals.get(f"{p}.item") not in ("auto", "none", None) for p in parts_):  # an oversized suit that is made of a jacket and trousers
            for k in ks:
                for p in parts_:
                    q = f"{p}.{k.partition('.')[2]}"
                    if q in P and q not in given:
                        vals[q] = vals[k]
            continue
        new = _some(pre, vals)
        if new is None:
            notes.add("warning", item, f"{what} has no effect: the wardrobe has nothing for this place ({pre}).")
            continue
        vals[item] = new
        label = next((c[1] for c in P[item].choices if c[0] == new), new)
        notes.add("info", item, f"{what} was given, but nothing is worn there: put on {label} ({item}={new}). Other choices: find(\"\", kind=\"clothes\", slot=\"{pre}\").")


@functools.lru_cache(maxsize=1)
def _patterned():
    from .outfit import library

    return {k for k, d in library.catalogue().items() if any(r.get("pattern") for r in d.get("regions") or ())}


def _some(pre, vals):
    """A plain thing for this place that suits the person"""
    from . import registry, words

    ids = [c for c in registry.params()[f"{pre}.item"].choice_ids if c not in ("auto", "none")]
    if not ids:
        return None
    p = words.pick(GARMENT.get(pre, pre), words.Values(vals, registry.Notes(), pre), pre)
    return p.item.id if p.item and p.item.id in ids else ids[0]


def _is_suit(x):
    """A suit with shirt and tie, not a jumpsuit, a hero suit or a swimsuit."""
    return bool(re.match(r"suit(?:_|$)|.*tuxedo", str(x)))


def _suit(vals, given, notes):
    """A suit of the wardrobe has its own shirt and tie: colours asked for them go there, and no second tie is worn on top."""
    from .outfit import library, looks

    x, have = vals["dress.item"], library.catalogue()
    asked = "dress.item" in given  # by name, not only the usual suit of a lawyer
    if x == "auto" and "outfit.look" in given:  # the outfit "black suit" and a red tie
        x = looks.table().get(vals["outfit.look"], {}).get("wear", {}).get("one_piece", {}).get("item")
        if x and _is_suit(x):
            vals["dress.item"] = x
    if x not in have or not _is_suit(x):
        return
    named = lambda pre: f"{pre}.item" in given and vals[f"{pre}.item"] not in ("auto", "none")
    parts = lambda: {r.get("name"): r.get("dye", 1) for r in have[vals["dress.item"]].get("regions") or ()}
    bare = "top.item" in given and vals["top.item"] == "none" and x != "suit_skirt"  # a cream suit and no shirt under it
    if "neckwear.item" in given and vals["neckwear.item"] == "none" and "tie" in parts() and not any("has its own tie" in m["message"] for m in notes) and not ((parts()["tie"] or 1) > 1 and f"dress.color{parts()['tie']}" in given) and not named("top") and not bare and "dress_shirt" in have:  # a navy suit without a tie
        n = parts().get("shirt")
        vals["top.item"], vals["top.color"] = "dress_shirt", (vals.get(f"dress.color{n}") if n and n > 1 else "") or "#f1f1ee"
        given |= {"top.item", "top.color"}
        no_tie = True
    else:
        no_tie = False
    mid, top, tie = vals["layer.item"] if named("layer") else "", vals["top.item"] if named("top") else "", named("neckwear") and "tie" in vals["neckwear.item"]
    printed = bool(top) and "top.pattern" in given and vals["top.pattern"] not in ("solid", "auto", "none", "")  # a businessman in a Hawaiian shirt: the shirt of the suit is plain
    own = top in ("dress_shirt", "shirt_and_tie") and not printed and not mid  # what is asked for is the shirt that the suit has anyway
    own = own and not no_tie
    apart = bare or no_tie or bool(mid) or bool(top) and not own and (x != "suit_skirt" or "shirt" in top and "tshirt" not in top)  # jacket and trousers instead of the suit with its shirt and tie
    if tie and "tie" in parts() and not apart:
        bow = "bow" in vals["neckwear.item"]
        if bow != (x in ("suit_bow_tie", "tuxedo_white")):
            own = {"suit_black": "#15161a", "suit_slim": "#15161a", "suit_navy": "#1a2747", "suit_double_breasted": "#3a3d44", "suit_bow_tie": "#77797d", "tuxedo_white": "#f4f3f0"}.get(x, "#15161a")
            vals["dress.item"] = x = "suit_bow_tie" if bow else "suit_double_breasted"
            vals["dress.color"] = vals["dress.color"] or own
            given.add("dress.color")
        n = parts().get("tie")
        hue = vals["neckwear.color"] or ("#15161a" if bow else "#8a1a22")
        if n:
            vals[f"dress.color{n if n > 1 else ''}"] = hue
            given.add(f"dress.color{n if n > 1 else ''}")
        elif vals["neckwear.color"] and "neckwear.color" in given:
            notes.add("warning", "neckwear.color", f"The tie of {have[x]['label']} cannot be coloured.")
        for k in ("item", "color", "color2", "pattern", "fabric"):
            if f"neckwear.{k}" in vals:
                vals[f"neckwear.{k}"] = "none" if k == "item" else type(vals[f"neckwear.{k}"])()
                given.discard(f"neckwear.{k}")
        notes.add("info", "neckwear.item", f"{have[x]['label']} has its own tie" + (f": dress.color{n}={hue}." if n else "."))
    if mid and not top:  # a lawyer in a red sweater: it lies under the jacket, not over the whole suit
        vals["top.item"], vals["top.color"] = ("tshirt_white", "") if "shirt" in mid and not tie else ("dress_shirt", "#f1f1ee")
        given |= {"top.item", "top.color"}
    if named("top") or bare:
        top = vals["top.item"]
        if own and not bare:
            n = parts().get("shirt")
            if n and vals["top.color"]:
                vals[f"dress.color{n}"] = vals["top.color"]
                given.add(f"dress.color{n}")
            notes.add("info", "top.item", f"{have[x]['label']} has its own shirt" + (f": dress.color{n}={vals['top.color']}." if n and vals["top.color"] else "."))
            for k in ("item", "color", "color2", "pattern", "fabric"):
                if f"top.{k}" in vals:
                    vals[f"top.{k}"] = "auto" if k == "item" else type(vals[f"top.{k}"])()
                    given.discard(f"top.{k}")
        elif apart:  # a suit over a T-shirt or a turtleneck: jacket and trousers instead of the suit with its shirt
            hue = vals["dress.color"] or {"suit_black": "#15161a", "suit_slim": "#15161a", "suit_navy": "#1a2747", "suit_bow_tie": "#77797d"}.get(x, "#2b2d33")
            for pre, item in (("jacket", "jacket_double_breasted" if vals["identity.sex"] >= .5 else "jacket_women"), ("bottom", "skirt_business" if x == "suit_skirt" else "trousers_wool")):
                if pre == "bottom" and asked and not named("shoes") and "outfit.look" not in given:  # still a suit: no sneakers by chance
                    vals["shoes.item"] = "shoes_oxford" if vals["identity.sex"] >= .5 else "heels_pump"
                    given.add("shoes.item")
                if pre == "jacket" and mid and not asked and "waistcoat" not in mid:  # "a lawyer in a red sweater" comes without the jacket
                    vals["jacket.item"] = "none"
                    given.add("jacket.item")
                elif item in have and not named(pre):
                    vals[f"{pre}.item"], vals[f"{pre}.color"] = item, hue
                    for k in ("pattern", "fabric"):
                        vals[f"{pre}.{k}"] = vals[f"dress.{k}"]
                    given |= {f"{pre}.item", f"{pre}.color"}
            for k in ("item", "color", "color2", "color3", "pattern", "fabric"):
                vals[f"dress.{k}"] = "none" if k == "item" else type(vals[f"dress.{k}"])()
                given.discard(f"dress.{k}")
            notes.add("info", "dress.item", f"{have[x]['label']} has its own shirt{' and tie' if no_tie else ''}, so the suit is made of a jacket and trousers{'' if bare else ' over ' + have[top]['label']}." if named("jacket") else f"{have[mid]['label']} instead of the jacket of the suit. Set jacket.item to put one on.")


def _names_colour(text):
    from . import words

    return bool(words._colours(text)[0])


_ACCENTS = ("head", "back", "held", "held_left", "mask", "eyewear")  # what an outfit chosen for the sake of one garment does not bring along
# a garment of one people asks for the rest of its outfit: {garment: (its outfit, the part that takes the same colour)}
_ONE_OUTFIT = {"sherwani": ("sherwani_black", ""), "hakama": ("hakama_haori_him", ""), "haori": ("hakama_haori_him", ""), "choli": ("lehenga_bride", "bottom"), "skirt_lehenga": ("lehenga_bride", "top"), "ao_dai": ("ao_dai_her", ""), "salwar": ("salwar_kameez_him", ""), "gambeson": ("gambeson_guard", "")}


def _white_tie(vals, given, notes):
    """A tailcoat or a dinner jacket is worn over a white shirt, dark trousers and a bow tie: not over jeans and not over another suit."""
    from .outfit import library, looks

    x, have = vals["jacket.item"], library.catalogue()
    if x not in ("coat_tails", "jacket_dinner") or "jacket.item" not in given or vals["identity.sex"] < .5:
        return
    body = looks.table().get(vals["outfit.look"], {}).get("wear", {}).get("one_piece", {}).get("item", "")
    if vals["outfit.look"] != "auto" and not body.startswith(("suit", "tuxedo")) or f"dress.item" in given and vals["dress.item"] not in ("auto", "none"):
        return
    tails, put = x == "coat_tails", []
    if body:
        vals["dress.item"] = "none"
        given.add("dress.item")
    for pre, item, hue in (("top", "dress_shirt", "#f4f3f0"), ("layer", "waistcoat", "#f1efe9" if not body else "#15161a"), ("bottom", "trousers_tuxedo", ""), ("neckwear", "bow_tie_silk", "#f4f3f0" if tails and not body else "#15161a"), ("shoes", "shoes_oxford", "#121214")):
        if item in have and vals[f"{pre}.item"] == "auto" and (tails or pre != "layer"):
            vals[f"{pre}.item"] = item
            given.add(f"{pre}.item")
            put.append(f"{pre}.item={item}")
            if hue and not vals[f"{pre}.color"]:
                vals[f"{pre}.color"] = hue
    if put:
        notes.add("info", "jacket.item", f"{have[x]['label']}: chosen to go under it: {', '.join(put)}.")


_ITS_LOOK = {  # garments that several outfits share -> the one that says least about its wearer
    "toga": "toga_him", "robe_wizard": "wizard_robe", "robe_hooded": "monk", "jumpsuit": "mechanic_coverall", "leotard": "dancer_her", "gown_medieval": "court_lady", "gown_fluted": "red_gown", "armor_plate": "knight", "armor_mail": "man_at_arms", "armor_leather": "ranger", "armor_cuirass": "legionary",
    "armor_vest": "soldier", "armor_vest_black": "security_guard", "scifi_fighter": "star_pilot", "suit_bow_tie": "black_tuxedo", "suit_double_breasted": "double_breasted", "tunic_viking": "viking", "yukata": "kimono_him", "hero_suit_dark": "hero_night", "wetsuit": "diver", "dress_shift": "shift_dress",
    "dress_summer": "midsummer_her", "cassock": "priest", "thobe": "thobe_him", "scifi_suit_stealth": "voyager", "nightgown": "bedtime_her", "dress_corset_puff": "saloon", "chiton_long": "gown_her_antique", "suit_slim": "slim_suit", "suit_navy": "navy_suit", "sari": "sari_teal", "kimono": "kimono_her",
    "hanfu": "hanfu_her", "hanbok": "hanbok_her", "abaya": "abaya_her", "dress_victorian": "victorian_dress_her", "dress_shirt_long": "forties_day_her", "dress_tiered_floral": "floral_sundress", "swimsuit": "beach_her", "tunic_antique": "tunic_him_antique"}
_CASUAL = ("overalls_denim",)  # worn by anybody: no tool belt comes with it unless the sentence speaks of work


def _its_look(x, home, who, notes, T, have):
    """The outfit that goes with one garment: the words of the sentence choose it, then the plainest. "A man in a robe" is no cossack and "a man in a toga" no Maasai."""
    said = set(re.findall(r"[a-z]{3,}", str(getattr(notes, "heard", "")).lower())) - {"man", "woman", "him", "her", "his", "and", "with", "the", "old", "young", "red", "black", "blue", "white", "green", "for", "she", "who"}
    best = (-1, None)
    for k, d in T.items():
        if d["wear"].get(home, {}).get("item") != x or d["for"] not in ("any", who, "male" if k == _ITS_LOOK.get(x) else who):
            continue
        own = {w for w in k.split("_") if len(w) > 2} | set(re.findall(r"[a-z]{3,}", d["label"].lower()))
        mark = 3 * len(own & said) + 2 * len({w for t in d["tags"] for w in t.lower().split()} & said) + (2.5 if k == _ITS_LOOK.get(x) else 0 if x in _ITS_LOOK or x in _CASUAL else 1)
        if x in _CASUAL and not mark or x in _ITS_LOOK and not mark:
            continue
        best = max(best, (mark, k), key=lambda b: b[0])
    return best[1]


def _company(vals, given, notes):
    """No sneakers with a ball gown and no baseball cap with plate armour: what was not named follows the look the garment belongs to."""
    from .outfit import library, looks

    T, have = looks.table(), library.catalogue()
    who = "male" if vals["identity.sex"] >= .5 else "female"
    now = vals["outfit.look"]
    if "outfit.look" in given and now != "auto":
        wear = T.get(now, {}).get("wear", {})
        if who == "female" and wear and not {"top", "one_piece", "underwear_top"} & set(wear) and vals["top.item"] == vals["dress.item"] == vals["undertop.item"] == "auto" and "sports_bra" in have:
            if any(f"{s}.item" in given and vals[f"{s}.item"] not in ("auto", "none", "") for s in ("layer", "jacket")) and "tshirt_tucked" in have:  # her cardigan takes the place of the closed hoodie of the outfit: something belongs under it
                vals["top.item"] = "tshirt_tucked"
                notes.add("info", "top.item", f"outfit.look={now} has no top: added a T-shirt under what you named.")
            else:
                vals["undertop.item"] = "sports_bra"
                notes.add("info", "undertop.item", f"outfit.look={now} has no top: added a sports bra.")
        return
    for home, pre in (("one_piece", "dress"), ("armor", "armor")):
        x = vals.get(f"{pre}.item")
        if f"{pre}.item" not in given or x not in have or x.startswith("robot_arm") or now != "auto" and (pre == "armor" or T.get(now, {}).get("wear", {}).get(home, {}).get("item") == x):
            continue
        k = _its_look(x, home, who, notes, T, have)
        if k is None:
            continue
        vals["outfit.look"] = k
        if T[k]["wear"][home].get("color") and not vals[f"{pre}.color"] and _names_colour(getattr(notes, "heard", "")):  # the black dress that was asked for is worn in blue by this outfit
            vals[f"{pre}.color"] = (have[x].get("colors") or [""])[0]
        off = [q for s, (_, _, q, _) in library.SLOTS.items() if s in _ACCENTS and s in T[k]["wear"] and vals[f"{q}.item"] == "auto"]
        for q in off:
            vals[f"{q}.item"] = "none"
        notes.add("info", "outfit.look", f"Shoes and the rest were chosen to go with {have[x]['label']} (outfit.look={k})." + (f" Left out, set it to auto to wear it: {', '.join(q + '.item' for q in off)}." if off else ""))
        return
    smart = f"sweater_vest_{'him' if who == 'male' else 'her'}"
    if now == "auto" and "layer.item" in given and vals["layer.item"] == "waistcoat" and vals.get("layer.fabric") not in ("denim", "denim_dark", "leather", "leather_worn", "suede") and smart in T:  # a waistcoat goes with a shirt and good shoes, not with cargo trousers
        vals["outfit.look"] = smart
        notes.add("info", "outfit.look", f"Shirt, trousers and shoes were chosen to go with {have['waistcoat']['label']} (outfit.look={smart}).")
        return
    for pre in ("jacket", "top", "bottom"):
        x = vals.get(f"{pre}.item")
        k, same = _ONE_OUTFIT.get(x, ("", ""))
        if now != "auto" or f"{pre}.item" not in given or k not in T:
            continue
        vals["outfit.look"] = k
        if same and vals[f"{pre}.color"] and vals[f"{same}.item"] == "auto" and not vals[f"{same}.color"]:
            vals[f"{same}.color"] = vals[f"{pre}.color"]
        off = [q for s, (_, _, q, _) in library.SLOTS.items() if s in _ACCENTS and s in T[k]["wear"] and vals[f"{q}.item"] == "auto"]
        for q in off:
            vals[f"{q}.item"] = "none"
        notes.add("info", "outfit.look", f"The rest was chosen to go with {have[x]['label']} (outfit.look={k})." + (f" Left out, set it to auto to wear it: {', '.join(q + '.item' for q in off)}." if off else ""))
        return


def _covered(vals, notes):
    """A widow in a long grey skirt: the skirt takes the place of her dress, so she needs something above it too"""
    from .outfit import library, looks

    d = looks.table().get(vals["outfit.look"], {})
    wear, tags, female = d.get("wear", {}), set(d.get("tags", ())), vals["identity.sex"] < .5
    if "one_piece" not in wear or {"top", "underwear_top", "layer"} & set(wear) or vals["bottom.item"] in ("auto", "none", "") or vals["dress.item"] != "auto" or any(vals[f"{s}.item"] != "auto" for s in ("top", "layer", "undertop", "armor")):
        return
    old = tags & {"medieval", "fantasy", "renaissance", "viking", "georgian", "pirate", "antique"}
    vals["top.item"] = "shirt_boho" if old else "dress_shirt" if not female else "crop_top" if vals["identity.age"] < 35 and tags & {"stage", "party", "club", "pop", "concert", "punk", "goth"} else "blouse_silk"
    hue = wear["one_piece"].get("color") or (library.catalogue().get(wear["one_piece"].get("item"), {}).get("colors") or [""])[0]
    if hue and not vals["top.color"]:
        vals["top.color"] = hue
    notes.add("info", "top.item", f"The dress of this outfit made room for what you named below, so a top was added (top.item={vals['top.item']}).")


def _hinted(vals, given, notes, seed):
    """A tricorn and a long red coat: the shirt, trousers and boots of a pirate go with them, not jeans and sneakers."""
    said = getattr(notes, "clothes", None)
    if not said or vals["outfit.look"] != "auto" or "outfit.look" in given or not any(k.endswith(".item") and vals[k] not in ("auto", "none", "") for k in given):
        return
    from . import lexicon, roles
    from .outfit import library, looks

    text = ", ".join([*said, vals["hair.style"].replace("_", " ") if "hair.style" in given else ""])
    role = next((r for rx, r in lexicon.HINTS if re.search(rx, text)), None)
    look = role and role in roles.table() and roles.look(role, None, vals["identity.sex"] >= .5, seed, vals.get("fantasy.race", "none"))
    wear = looks.table().get(look, {}).get("wear") if look else None
    if not wear:
        return
    vals["outfit.look"] = notes.from_role = look
    off = [q for s, (_, _, q, _) in library.SLOTS.items() if s in _ACCENTS and s in wear and vals[f"{q}.item"] == "auto"]
    if vals["dress.item"] not in ("auto", "none") or "one_piece" in wear and any(vals[f"{q}.item"] not in ("auto", "none") for q in ("top", "bottom")):
        off += [q for q in ("belt",) if "belt" in wear and vals["belt.item"] == "auto"]
    for q in off:
        vals[f"{q}.item"] = "none"
    notes.add("info", "outfit.look", f"What nobody named was chosen to go with '{said[0]}': outfit.look={look}." + (f" Left out, set it to auto to wear it: {', '.join(q + '.item' for q in off)}." if off else ""))


def _calm(vals, given, notes, seed):
    """The outfit nobody asked for stays in the background: no cap on the hair somebody has described, no flowers on "a woman in black"."""
    from .outfit import library, looks, wear

    if vals["outfit.look"] != "auto" or "outfit.look" in given:
        return
    T, have = looks.table(), library.catalogue()
    if getattr(notes, "dye", None) and not getattr(notes, "changing", False) and not any(k.endswith(".item") for k in given) and _as_people(vals, seed)["outfit.look"] == "auto":  # an angel in gold keeps the robe of an angel
        who = "male" if vals["identity.sex"] >= .5 else "female"
        plain = lambda w: w.get("pattern", "solid") in ("", "solid") and not w.get("print") and not have[w["item"]].get("printed") and not have[w["item"]].get("pattern") and not any(r.get("pattern") for r in have[w["item"]].get("regions") or ())
        body = lambda d: [w for s, w in d["wear"].items() if s in ("top", "bottom", "one_piece", "mid", "outer")]
        fit = [k for k, d in T.items() if "everyday" in d["tags"] and not {"old", "home", "work"} & set(d["tags"]) and d["for"] in ("any", who) and "head" not in d["wear"] and all(plain(w) and "print" not in str(have[w["item"]].get("tags")) and "denim" not in w["item"] and "jeans" not in w["item"] for w in body(d))]
        if fit:
            vals["outfit.look"] = fit[int(_Person(vals, seed).rng("plain").integers(len(fit)))]
    if any(k in given for k in ("hair.style", "hair.length", "hair.color", "hair.texture", "hair.dye", "hair.dye_color")) and vals["hat.item"] == "auto" and "hat.item" not in given:
        if any(it.slot == "head" for it, _ in wear.chosen(_Person(vals, seed))):
            vals["hat.item"] = "none"


# what headgear hides: {item: parts}, and which words speak of these parts
_LOWER = {"beard", "lips", "nose"}
_HIDES = {"helmet_great": {"hair", "eyes", "face"} | _LOWER, "helmet_motorcycle": {"hair", "eyes", "face"} | _LOWER, "helmet_corinthian": {"hair", "face"} | _LOWER, "helmet_skull": {"hair", "face"} | _LOWER, "balaclava": {"hair", "face"} | _LOWER,
          "bandana_mask": _LOWER, "mask_medical_flat": _LOWER, "mask_respirator": _LOWER, "mask_plague": _LOWER | {"face"}}
_HIDES |= {h: {"hair"} for h in "helmet_nasal helmet_viking helmet_horned_black helmet_steel beanie beanie_slouch beanie_slouchy hat_knit_fold hat_sherpa cap_baseball cap_baseball_washed durag hood_monk swim_cap cap_surgical".split()}
_SPEAKS = {"hair": "hair", "hairstyle": "hair", "hair_color": "hair", "beard": "beard", "eyes": "eyes", "expression": "face", "mood": "face", "makeup": "face", "scars": "face", "face": "face", "lips": "lips", "nose": "nose", "teeth": "lips"}
_ABOUT = {"hair": "hair", "beard": "beard", "eyes": "eyes", "nose": "nose", "lips": "lips", "mouth": "lips", "teeth": "lips", "freckles": "face", "makeup": "face", "expression": "face", "face": "face", "jaw": "face", "cheeks": "face", "cheekbones": "face", "chin": "face"}


_ITS_HUE = {"bride": "#f5f2ea", "widow_black": "#17171b"}
_ON_TOP = frozenset("quiff pompadour slick_back undercut faux_hawk mohawk spiky flat_top bowl bedhead messy_medium wet_look high_ponytail curly_ponytail high_pigtails top_knot man_bun messy_bun chignon space_buns half_up half_up_bun half_up_space_buns crown_braid afro big_afro short_afro curly_fro high_top afro_puff double_puffs bantu_knots cornrows zigzag_cornrows balding horseshoe combover_bald bald shaved big_curls hime".split())  # what these are is seen on the top of the head
_NO_COVER = frozenset("antlers_deer antlers_moose head_mirror flower_crown hair_flower hair_ribbon hairband headband headphones headset headset_gaming horns_gazelle horns_longhorn horns_ridged horn_unicorn crown_gold crown_thorns tiara earmuffs visor_sport sweatband head_fins".split())


def _top_free(vals, given, notes):
    """"A baker, her hair in a messy topknot": the cap that only comes with the outfit would hide what was described."""
    from .outfit import library, looks

    if vals["hat.item"] != "auto" or not ("hair" in (said := getattr(notes, "described", getattr(notes, "spoken", ()))) or "hair.style" in given and "occupation" not in said) or vals["hair.style"] not in _ON_TOP or re.search(r"\b(?:hat|cap|helmet|helm|headgear|hood|hooded|uniform|armou?r)\b", getattr(notes, "heard", "")):
        return
    x = (looks.table().get(vals["outfit.look"], {}).get("wear") or {}).get("head", {}).get("item")
    if x and x not in _NO_COVER:
        vals["hat.item"] = "none"
        notes.add("info", "hat.item", f"{library.catalogue()[x]['label']} belongs to this outfit and would hide the hair you described, so it was left out: hat.item={x} puts it on.")


def _under(vals, given, notes):
    """"A knight with long red hair" wants to show the hair: the closed helmet that only comes with the outfit stays off."""
    from .outfit import looks

    if "outfit.look" in getattr(notes, "given", ()) or re.search(r"\b(?:helmet|helm|helmeted|visor|mask|masked|hooded|hood|balaclava|headgear)\b", getattr(notes, "heard", "")):
        return
    wear = looks.table().get(vals["outfit.look"], {}).get("wear") or {}
    said = {_SPEAKS[k] for k in getattr(notes, "spoken", ()) if k in _SPEAKS} | {_ABOUT[k.split(".")[0]] for k in getattr(notes, "given", ()) if k.split(".")[0] in _ABOUT} | ({"face"} if "identity.attractive" in getattr(notes, "given", ()) else set())
    for slot, pre in (("head", "hat"), ("mask", "mask")):
        it = (wear.get(slot) or {}).get("item")
        if vals[f"{pre}.item"] != "auto" or it not in _HIDES:
            continue
        if pre == "hat" and re.search(r"(?i)\b(?:cap|hat|beret|beanie|bonnet|crown|turban|headscarf|hijab)\b", getattr(notes, "heard", "")):
            continue  # "a mechanic whose cap hides ginger hair": asked for by name
        lost = sorted(said & _HIDES[it])
        if lost == ["hair"] and _HIDES[it] == {"hair"} and "hair" not in getattr(notes, "described", said):  # the hair is the role's own: nobody described it
            continue
        if lost and not getattr(notes, "changing", False):
            vals[f"{pre}.item"] = "none"
            notes.add("info", f"{pre}.item", f"{it} belongs to this outfit but would hide what was described ({', '.join(lost)}): left off. {pre}.item={it} puts it on.")
        elif lost or "face" in _HIDES[it] and not getattr(notes, "changing", False):
            notes.add("info", f"{pre}.item", f"{it} hides {'the ' + ' and the '.join(lost) if lost else 'the face'}. {pre}.item=none takes it off.")


def _dressed(vals, given, notes, seed):
    """Somebody whose automatic outfit is a dress and who is given a T-shirt needs trousers as well."""
    from .outfit import library, wear

    if vals["outfit.look"] != "auto" or not any(k.endswith(".item") for k in given):
        return
    bra = "undertop.item" in given and vals["top.item"] == "none" and vals["dress.item"] == "auto"
    worn = {library.SLOTS[it.slot][2]: it.id for it, _ in wear.chosen(_Person(vals, seed))}
    if bra and "dress" in worn:
        vals["dress.item"] = "none"
        worn.pop("dress")
    if "dress" in worn or not bra and not {"top", "bottom"} & {k[:-5] for k in given if k.endswith(".item") and vals[k] not in ("auto", "none")}:
        return
    have, male = library.catalogue(), vals["identity.sex"] >= .5
    rng = _Person(vals, seed).rng("dressed")
    for pre, ids in (("bottom", ("jeans", "trousers_belted", "jeans_classic") if male else ("leggings",) if bra or worn.get("top") in ("tank_muscle", "compression_shirt", "tshirt_cropped_sport", "rash_guard") else ("jeans_tight", "trousers_wool", "jeans_cropped", "jeans_classic")), ("top", ("tshirt", "tshirt_white") if male else ("tshirt_tight", "tank_ribbed", "tshirt_tucked"))):
        ids = [i for i in ids if i in have]
        if pre in worn or vals[f"{pre}.item"] != "auto" or bra and pre == "top" or not ids or "swim" in str((have.get(worn.get("bottom"), {}) or {}).get("tags")):
            continue
        vals[f"{pre}.item"] = ids[int(rng.integers(len(ids)))]
        notes.add("info", f"{pre}.item", f"Added {have[vals[f'{pre}.item']]['label']}, because the automatic outfit is a dress.")


def _as_people(vals, seed):
    """What this people wears when nobody chose anything: hm/fantasy/races.py settles that only after the words"""
    if vals.get("fantasy.race", "none") == "none" or vals.get("outfit.look", "auto") != "auto":
        return vals
    from .fantasy import races

    return dict(vals) | {k: v for k, v in races.defaults(dict(vals), seed).items() if k.startswith("outfit.") or k.endswith(".item") and vals.get(k, "auto") == "auto"}


def _fit_all(vals, given, notes, P, seed):
    """"in baggy clothes", "in tight clothes": whatever is worn."""
    from .outfit import library, wear

    worn = {library.SLOTS[it.slot][2] for it, _ in wear.chosen(_Person(_as_people(vals, seed), seed))}
    done = [f"{p}.fit" for p in ("top", "dress", "layer", "jacket", "bottom") if p in worn and f"{p}.fit" in P and f"{p}.fit" not in given]
    vals.update({k: notes.fit for k in done})
    if done:
        notes.add("info", "clothes", f"The clothes are {'loose' if notes.fit > 0 else 'tight'}: {', '.join(done)} = {notes.fit}.")


def _shade_all(vals, notes, P, seed):
    """"Make his clothes darker": every garment a step from the colour it has now"""
    from . import words
    from .outfit import library, wear

    done = []
    for it, style in wear.chosen(_Person(_as_people(vals, seed), seed)):
        pre = library.SLOTS[it.slot][2]
        now = style.get("color") or words._made_in(it.id)
        if f"{pre}.color" not in P or pre in ("underwear", "undertop") or not re.fullmatch(r"#[0-9a-fA-F]{6}", str(now)):
            continue
        vals[f"{pre}.color"] = words._shifted(now, notes.shade)
        done.append(f"{pre}.color={vals[f'{pre}.color']}")
    notes.add("info" if done else "warning", "clothes", f"The clothes are {notes.shade}: {', '.join(done)}." if done else f"Nothing that is worn could be made {notes.shade}.")


def _dye_all(vals, given, notes, P, seed):
    """Clothes "all black", "in dark colours": whatever is worn and got no colour of its own."""
    try:
        from .outfit import library, wear

        worn = [library.SLOTS[it.slot][2] for it, _ in wear.chosen(_Person(_as_people(vals, seed), seed))]
    except Exception:  # noqa: BLE001 - without the wardrobe there is nothing to dye
        return
    hues, everything = notes.dye
    if getattr(notes, "dye_main", False) and "top" in worn and {"jacket", "layer"} & set(worn):
        worn.remove("top")
    done = []
    for i, pre in enumerate([p for p in ("top", "dress", "layer", "jacket", "bottom") + (("shoes", "socks", "hat", "gloves", "belt", "neckwear", "armor") if everything else ()) if p in worn]):
        if f"{pre}.color" in P and f"{pre}.color" not in given:
            vals[f"{pre}.color"] = hues[{"top": 0, "dress": 0, "bottom": 1, "layer": 2, "jacket": 1}.get(pre, i) % len(hues)]
            done.append(f"{pre}.color={vals[f'{pre}.color']}")
    if done:
        notes.add("info", "clothes", f"The clothes got their colour: {', '.join(done)}.")
