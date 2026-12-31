"""Clothes, shoes and accessories. The controls are made from the slots and items of the wardrobe."""
from ..outfit import fabric, library, looks, pattern, prints, state
from ..registry import choice, color, integer, items, slider, text

S = "Clothes"
A = dict(affects=("outfit",))
G, D, R = "Outfit", "Condition of the clothes", "Prints"
_cat = library.catalogue()
_fabrics = [("", "As made")] + [(k, f["label"]) for k, f in fabric.table().items()]
_patterns = [("", "As made")] + [(k, d[0]) for k, d in pattern.DESIGNS.items()]
_arts = [("", "None"), ("text", "Words", ("lettering", "slogan", "name", "text")), ("number", "Big number", ("team number", "player number", "jersey number")), ("image", "Own picture", ("logo", "photo", "custom image"))] + [(k, a["label"], tuple(a.get("words") or ())) for k, a in prints.ARTS.items()]
_styles, _fonts = list(prints.STYLES.items()), [("", "As it suits")] + list(prints.FONTS.items())
WORDS = {"top": ("shirt", "t-shirt"), "bottom": ("trousers", "pants", "skirt", "jeans"), "dress": ("suit", "jumpsuit", "gown", "costume", "uniform"), "jacket": ("coat", "outerwear"), "hat": ("cap", "helmet", "headwear"), "glasses": ("sunglasses", "goggles", "eyewear"), "shoes": ("boots", "sneakers", "footwear"),
         "layer": ("sweater", "vest", "hoodie", "cardigan"), "undertop": ("bra",), "tights": ("stockings", "leggings under"), "neckwear": ("tie", "scarf"), "back": ("backpack", "cape", "wings"), "armor": ("armour",), "held": ("prop", "weapon", "bag"), "held_left": ("left hand", "other hand", "shield", "off hand")}
TIPS = {
    "fade": "Colour rubbed off on folds, edges and seams; on trousers also the thighs and knees.", "creases": "Small folds from sitting, packing or sleeping in the clothes. -1 = freshly ironed.", "pilling": "Little balls of fibre on wool, knitwear and cotton. Leather, metal and plastic do not pill.",
    "patches": "Pieces of other cloth sewn over worn places. Soft clothes only, not shoes.", "torn": "Real holes and rips with loose threads: knees and elbows first. The skin or the layer below shows through.", "frayed": "Open edges dissolve into threads. Woven and knitted clothes only.",
    "stains": "Coffee, sweat, grease. A colour can be chosen with outfit.stain_color.", "dirt": "Grime all over, most of it at hems, seams and in folds.", "mud": "Thick wet and dry mud that climbs from the shoes: .3 = to the knees, 1 = above the waist.", "dust": "Pale dust, most of it on shoulders and everything that faces up.",
    "blood": "A wound on the chest or belly bleeds through every layer, with runs and drops.", "burnt": "Scorched brown, then black, then burnt away with ragged edges.", "wet": "Cotton and wool turn dark and heavy; leather, nylon and plastic get drops.", "snow": "Snow lies on shoulders, sleeves and shoes, flakes stick to the rest.",
}


def _condition(k, id, label, tip="", per=False):
    _, plus, words = state.STATES[k]
    lo = -1 if per or k == "creases" else 0
    minus = {"creases": "freshly ironed", "fade": "new", "dirt": "clean", "wet": "dry", "torn": "whole"}.get(k, "none")
    return slider(id, label, S, per or D, 0, lo, 1, plus, minus, tip or TIPS[k], () if per else words, **A)


_print_item = {"type": "object", "properties": {
    "slot": {"type": "string", "enum": ["auto"] + [d[2] for d in library.SLOTS.values() if d[3] >= 2], "description": "Which piece carries it; auto = the outermost piece on the upper body"},
    "print": {"type": "string", "enum": [a[0] for a in _arts if a[0]], "description": "Left out: words when text is given, the own picture when image is given"},
    "text": {"type": "string", "description": "Words or a number; | starts a new line"}, "image": {"type": "string", "description": "Path of an own PNG or JPG"},
    "place": {"type": "string", "enum": list(prints.PLACES)}, "size": {"type": "number", "description": "1 = usual size", "minimum": .2, "maximum": 3}, "style": {"type": "string", "enum": list(prints.STYLES)}, "font": {"type": "string", "enum": list(prints.FONTS)},
    "color": {"type": "string"}, "color2": {"type": "string"}, "color3": {"type": "string"}, "x": {"type": "number", "description": "metres to the reader's right"}, "y": {"type": "number", "description": "metres up"}, "angle": {"type": "number", "description": "degrees, anticlockwise"}}}
_extra = {"type": "object", "properties": {"item": {"type": "string", "enum": list(_cat)}} | {k: {"type": "string"} for k in ("color", "color2", "color3")} | {"fabric": {"type": "string", "enum": [f[0] for f in _fabrics]}, "pattern": {"type": "string", "enum": [f[0] for f in _patterns]}, "pattern_color": {"type": "string"},
          "pattern_color2": {"type": "string"}, "pattern_size": {"type": "number"}, "fit": {"type": "number"}, "fade": {"type": "number"}, "torn": {"type": "number"}, "dirt": {"type": "number"}, "creases": {"type": "number"}}, "required": ["item"]}

PARAMS = [
    choice("outfit.look", "Look", S, G, "auto", [("auto", "Everyday clothes")] + [(k, d["label"], tuple(d["tags"])) for k, d in looks.table().items()], "A complete outfit. Every single piece below can still be changed.", ("outfit", "clothes", "clothing", "costume"), **A),
    choice("outfit.tuck", "Shirt tucked in", S, G, "auto", [("auto", "As it suits"), ("in", "Tucked in"), ("out", "Untucked")], aliases=("tucked",), **A),
    choice("outfit.boots", "Tall boots", S, G, "auto", [("auto", "Over the trousers"), ("under", "Under the trousers")], **A),
    choice("outfit.lining", "Lining under lace and sheer cloth", S, G, "auto", [("auto", "Where one would see the underwear"), ("off", "None: see-through")], "A dress, skirt, trousers or blouse that is given lace, tulle, chiffon or mesh as its material gets a lining in its own colour.", ("lined", "sheer clothes", "see-through clothes"), **A),
    *[_condition(k, f"outfit.{k}", state.STATES[k][0]) for k in state.STATES],
    color("outfit.stain_color", "Colour of the stains", S, D, "", "Empty: coffee, sweat or grease. Choose one for paint, wine, slime ...", ("paint stains", "stain colour"), **A),
    integer("outfit.marks", "Another arrangement", S, D, 0, 0, 999, "Moves every hole, stain, patch and splash to another place.", ("mark seed", "wear seed"), **A),
    items("outfit.extra", "More pieces", S, G, _extra, tip="Anything from the wardrobe on top of the slots, for example a second necklace.", **A),
    items("outfit.prints", "More prints", S, R, _print_item, tip="Any number of prints on any piece, for example a name and a number on the back: [{\"slot\": \"top\", \"print\": \"number\", \"text\": \"9\", \"place\": \"back\"}]. One print per piece is easier with top.print and the like.", aliases=("prints", "logos"), **A),
]
for slot, (label, _, pre, rich) in library.SLOTS.items():
    mine = [(k, d["label"], tuple(d.get("tags", ()))) for k, d in _cat.items() if d["slot"] == slot or slot == "held_left" and d["slot"] == "held" and d.get("hand")]
    g = label
    PARAMS += [
        choice(f"{pre}.item", label, S, g, "auto", [("auto", "From the look"), ("none", "None")] + mine, aliases=(pre, *WORDS.get(pre, ())), **A),
        color(f"{pre}.color", f"{label}: main colour", S, g, "", "Empty: as made.", **A), color(f"{pre}.color2", f"{label}: second colour", S, g, "", **A), color(f"{pre}.color3", f"{label}: third colour", S, g, "", **A),
    ]
    if rich >= 2:
        PARAMS += [choice(f"{pre}.fabric", f"{label}: material", S, g, "", _fabrics, **A), choice(f"{pre}.pattern", f"{label}: pattern", S, g, "", _patterns, **A),
                   color(f"{pre}.pattern_color", f"{label}: pattern colour", S, g, "", **A), color(f"{pre}.pattern_color2", f"{label}: second pattern colour", S, g, "", **A), slider(f"{pre}.pattern_size", f"{label}: pattern size", S, g, 0, -2, 2, "large", "small", **A)]
    if rich >= 3:
        PARAMS += [slider(f"{pre}.fit", f"{label}: fit", S, g, 0, -1, 1, "loose, oversized", "tight", **A), slider(f"{pre}.fade", f"{label}: worn out", S, g, 0, 0, 1, "faded", "new", **A),
                   _condition("torn", f"{pre}.torn", f"{label}: torn", "Holes and rips in this piece only. Below 0: whole, whatever outfit.torn says.", g)]
    if rich >= 3 or pre == "shoes":
        PARAMS += [_condition("dirt", f"{pre}.dirt", f"{label}: dirt", "Dirt on this piece only. Below 0 keeps it clean of all the mud, dust, stains, blood and snow of the outfit.", g)]
    if rich >= 3:
        places = [(k, v[0]) for k, v in prints.PLACES.items() if (k in ("left_leg", "right_leg", "seat")) == (pre == "bottom") or (pre == "dress" and k in ("left_leg", "right_leg"))]
        PARAMS += [
            choice(f"{pre}.print", f"{label}: print", S, g, "", _arts, "A picture, words or a number on this piece. More than one: outfit.prints.", (f"{pre} graphic", f"{pre} logo", f"{pre} artwork"), **A),
            text(f"{pre}.print_text", f"{label}: words of the print", S, g, "", "Any words or number. | starts a new line. Alone it prints just the words; with a graphic it replaces the words in it.", (f"{pre} text", f"{pre} slogan", f"{pre} lettering", f"{pre} number", f"text on {pre}"), **A),
            text(f"{pre}.print_image", f"{label}: own picture", S, g, "", "Path of a PNG or JPG on this computer. Clear parts of a PNG stay cloth.", (f"{pre} image", f"{pre} picture"), **A),
            choice(f"{pre}.print_place", f"{label}: place of the print", S, g, places[0][0], places, aliases=(f"{pre} print position",), **A),
            slider(f"{pre}.print_size", f"{label}: size of the print", S, g, 0, -1, 1, "huge", "small", "0 = the usual size for the place, 1 = twice as large.", **A),
            color(f"{pre}.print_color", f"{label}: colour of the print", S, g, "", "Empty: the colours of the design; words choose a colour that can be read.", (f"{pre} text color",), **A), color(f"{pre}.print_color2", f"{label}: second colour of the print", S, g, "", **A),
            choice(f"{pre}.print_style", f"{label}: kind of print", S, g, "ink", _styles, aliases=(f"{pre} embroidery",), **A), choice(f"{pre}.print_font", f"{label}: letters", S, g, "", _fonts, aliases=(f"{pre} font",), **A),
        ]
