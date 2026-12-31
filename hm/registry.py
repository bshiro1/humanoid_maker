"""Every control the humanoid maker has, in one searchable list.

A control ("param") has an id such as `nose.width`, a kind, a range, a default, plain-language descriptions and
aliases. The studio, the JSON Schema, the command line and the MCP tools are all generated from this list, so a new
control only has to be declared once, in a module of `hm/params/`.

A character spec is JSON:
    {"name": "Mara", "seed": 812, "params": {"identity.sex": "female", "nose.width": -0.2, ...}}
Nested objects work too ({"nose": {"width": -0.2}}), as do aliases, named colours and plain words ({"hair": "long wavy blond",
"weight": "80 kg", "clothes": ["white t-shirt", "blue jeans"]}, see hm/words.py). `resolve` turns any of that into a full set of
values and explains, in words an AI can act on, everything it guessed or had to correct.
"""
from __future__ import annotations

import colorsys
import dataclasses
import difflib
import functools
import importlib
import json
import math
import os
import pathlib
import pkgutil
import re
import unicodedata
import zlib

ROOT = pathlib.Path(__file__).resolve().parents[1]
CACHE = ROOT / "data" / "cache" / "controls.json"

SECTIONS = ["Identity", "Body", "Face", "Eyes", "Skin", "Makeup", "Hair", "Clothes", "Marks", "Fantasy", "Pose", "Output"]


@dataclasses.dataclass(frozen=True)
class Param:
    id: str
    kind: str  # slider | int | color | choice | toggle | text | list
    default: object
    label: str
    section: str
    group: str
    min: float | None = None
    max: float | None = None
    choices: tuple = ()  # of (id, label) or (id, label, tags)
    plus: str = ""  # what the top of the range looks like
    minus: str = ""  # what the bottom looks like
    tip: str = ""
    aliases: tuple = ()
    affects: tuple = ("shape",)  # products to rebuild: shape skin makeup eyes hair outfit pose
    unit: str = ""
    item: dict | None = None  # JSON Schema of one entry when kind == "list"

    @property
    def choice_ids(self):
        return [c[0] for c in self.choices]

    def describe(self):
        d = {"id": self.id, "kind": self.kind, "label": self.label, "section": self.section, "group": self.group, "default": self.default}
        if self.min is not None:
            d["min"], d["max"] = self.min, self.max
        for k in ("plus", "minus", "tip", "unit"):
            if getattr(self, k):
                d[k] = getattr(self, k)
        if self.choices:
            d["choices"] = [c[0] for c in self.choices]
        if self.aliases:
            d["aliases"] = list(self.aliases)
        if self.item:
            d["item"] = self.item
        return d


# ---------------------------------------------------------------- helpers for hm/params/*.py
def slider(id, label, section, group, default=0.0, lo=-1.0, hi=1.0, plus="", minus="", tip="", aliases=(), affects=("shape",), unit=""):
    return Param(id, "slider", float(default), label, section, group, float(lo), float(hi), (), plus, minus, tip, tuple(aliases), tuple(affects), unit)


def integer(id, label, section, group, default, lo, hi, tip="", aliases=(), affects=("shape",), unit=""):
    return Param(id, "int", int(default), label, section, group, lo, hi, (), "", "", tip, tuple(aliases), tuple(affects), unit)


def color(id, label, section, group, default="", tip="", aliases=(), affects=("skin",)):
    """default "" = automatic / none; then the user may also pass "auto" to go back to it."""
    return Param(id, "color", parse_color(default) if default else "", label, section, group, None, None, (), "", "", tip, tuple(aliases), tuple(affects))


def choice(id, label, section, group, default, choices, tip="", aliases=(), affects=("shape",)):
    ch = tuple(c if isinstance(c, (tuple, list)) else (c, c.replace("_", " ").capitalize()) for c in choices)
    return Param(id, "choice", default, label, section, group, None, None, tuple(tuple(c) for c in ch), "", "", tip, tuple(aliases), tuple(affects))


def text(id, label, section, group, default="", tip="", aliases=(), affects=("shape",)):
    return Param(id, "text", str(default), label, section, group, None, None, (), "", "", tip, tuple(aliases), tuple(affects))


def toggle(id, label, section, group, default=False, tip="", aliases=(), affects=("shape",)):
    return Param(id, "toggle", bool(default), label, section, group, None, None, (), "", "", tip, tuple(aliases), tuple(affects))


def items(id, label, section, group, item, default=(), tip="", aliases=(), affects=("outfit",)):
    return Param(id, "list", list(default), label, section, group, None, None, (), "", "", tip, tuple(aliases), tuple(affects), "", item)


# ---------------------------------------------------------------- colours
NAMED = {
    "black": "#0b0b0c", "white": "#f4f3f0", "grey": "#808285", "gray": "#808285", "silver": "#b9bcc0", "charcoal": "#36383c", "red": "#b3161f", "crimson": "#8f0f22", "burgundy": "#5c1224",
    "maroon": "#561419", "scarlet": "#c81d13", "pink": "#e08aa0", "hot pink": "#e2327f", "rose": "#c4576a", "coral": "#e56a54", "peach": "#eda98b", "orange": "#d9661b", "rust": "#97431d", "amber": "#d08a1c",
    "gold": "#c59b3c", "yellow": "#e3c02c", "mustard": "#b98a1e", "cream": "#ece2cb", "beige": "#cdb697", "tan": "#b48a5f", "khaki": "#8f8560", "brown": "#5f3c25", "chocolate": "#43281a", "olive": "#5a5c2c",
    "green": "#2f7a3b", "forest": "#1f4a2b", "emerald": "#137a55", "mint": "#a3d5bb", "teal": "#17696b", "turquoise": "#2ba6a3", "cyan": "#28a8c4", "sky": "#7db6de", "blue": "#2457a8", "navy": "#1a2747",
    "denim": "#3d5577", "indigo": "#37327c", "purple": "#64308a", "violet": "#7a4bb0", "lavender": "#b3a3d6", "lilac": "#c2a6d0", "magenta": "#b02380", "plum": "#59224c", "nude": "#c08d78", "bronze": "#87592d",
}


MORE = dict(zip(*[iter("""blond #c8a46a blonde #c8a46a platinum #dcd2bd ginger #b5561f auburn #6b2e1c brunette #4a2f1e ivory #efe8d6 ebony #2a1c16 jet #09090a caramel #a86f3d honey #c08a3e copper #a65e2e brass #a98942 ochre #b27a25
wine #581426 ruby #931226 sapphire #143f8c jade #2f7d5b aqua #4cc0c0 azure #3a83c9 salmon #e58c75 apricot #eda26a lemon #e8d84a lime #8fbf2f fuchsia #c4268b mauve #a37d97 taupe #84776a sand #c9b48e camel #b08850 slate #56616c
graphite #3d3f43 onyx #111214 snow #f8f8f6 eggshell #ece6d6 pearl #e6e1d6 steel #7d858d gunmetal #34383d champagne #dcc9a0 blood #6f0d10 rose_gold #c08a74 hazel #7f6236 mahogany #4c1f17 walnut #54382a sepia #6b4b30 terracotta #b1583a
brick #8a3a2a clay #a5674a skin #c4967a flesh #c4967a petrol #17505c royal #2445a5 cobalt #1f4aa6 cerulean #2f86b8 periwinkle #8f97d6 orchid #b565b0 raspberry #a81e50 cherry #8d1024 tomato #cb3f2a pumpkin #cf6a1c sunflower #e6b325
pistachio #a7bf85 sage #8c9a7b moss #5a6433 pine #234636 hunter #28452f seafoam #9fd3bd electric_blue #1e63ff neon #39e639 neon_green #39e639 neon_pink #ff2f9a neon_yellow #e8f531 neon_orange #ff6a1a army #4b5233 military #4b5233 camo #5b5a3c
off_white #ece8de oxblood #4a1016 vermilion #c93a20 cyan_blue #28a8c4 ash #8d8b86 smoke #6f7174 coffee #3e2a1e espresso #2b1c15 cinnamon #8c4f2b almond #d8bd9c wheat #d9c28f straw #cfb571 natural #d8cdb8 light_denim #7f9ab8
powder_pink #e3b5ae marine_blue #1f4f7f marine #1f4f7f ice_blue #bfdcea petrol_blue #17505c petrol_green #1c5a55 golden #c59b3c saffron #e09a1f tangerine #e8762b royal_purple #54257c mocha #7b5a48 mocha_brown #7b5a48 jet_black #09090a ultramarine #24349c peacock #11606e peacock_blue #11606e
berry_red #7d1f45 heather_gray #9b9ca3 vanilla_cream #f0e6c8 vanilla #f0e6c8 pea_green #8a9440 canary #f0d84a canary_yellow #f0d84a blood_red #6f0d10 blush_pink #e3b5ae grape_purple #4b2a63 stone_beige #b9ae9c coffee_brown #3e2a1e cognac #8a4a24 cognac_brown #8a4a24 ash_gray #8d8b86 smoke_gray #6f7174 pitch_black #070708
avocado #6a7a3a avocado_green #6a7a3a kelly_green #1f8a3a ocean_blue #1f6a94 butter_yellow #f0df9a flame_red #cf3a1c strawberry_red #d0354a mulberry #7a2348 greige #b8ac9c earthy_brown #6e5236 brick_red #8a3a2a bordeaux #541422 bubblegum_pink #f08fb8 duck_egg_blue #a9cdc9 duck_egg #a9cdc9 prussian_blue #14304f
fern_green #4f7a3f racing_green #12402a british_racing_green #12402a blood_orange #d14a1f fire_engine_red #c4161c cranberry #8a1a30 amethyst #8a5fb0 ecru #dccfb2 alabaster #eee9df honey_gold #c08a3e slate_gray #56616c pearl_white #e6e1d6 moss_green #5a6433 pine_green #234636 wheat_beige #d9c28f clay_brown #a5674a
bottle_green #1b3f2c sea_green #3a8a78 swamp_green #4a5230 apple_green #86b03a midnight #15193a midnight_blue #15193a powder_blue #b0c8dc baby_blue #a9cce6 baby_pink #f0b9c4 dusty_rose #b9838a dusty_pink #c99a9c rose_pink #d9748a cherry_red #a3142a ruby_red #931226 rust_red #8a3520 tomato_red #cb3f2a wine_red #581426 burnt_orange #b5501c
lemon_yellow #e8d84a sunflower_yellow #e6b325 mustard_yellow #b98a1e chocolate_brown #43281a denim_blue #3d5577 cornflower_blue #6e8fd0 sky_blue #7db6de steel_blue #56748f slate_blue #5a6484 electric_blue #1e63ff navy_blue #1a2747 royal_blue #2445a5 cobalt_blue #1f4aa6 emerald_green #137a55 forest_green #1f4a2b hunter_green #28452f
olive_green #5a5c2c sage_green #8c9a7b mint_green #a3d5bb lime_green #8fbf2f army_green #4b5233 military_green #4b5233 jade_green #2f7d5b seafoam_green #9fd3bd salmon_pink #e58c75 snow_white #f8f8f6 bone #ddd3bd bone_white #ddd3bd oatmeal #cfc3ab porcelain_white #efeeea ink_blue #1b2236 ink_black #0c0d12""".split())] * 2))
MORE = {k.replace("_", " "): v for k, v in MORE.items()}
CSS = dict(re.findall(r"([a-z]+)([0-9a-f]{6})", "aliceblue" "f0f8ff antiquewhitefaebd7 aquamarine7fffd4 bisqueffe4c4 blanchedalmondffebcd blueviolet8a2be2 burlywooddeb887 cadetblue5f9ea0 chartreuse7fff00 cornflowerblue6495ed cornsilkfff8dc darkblue00008b darkcyan008b8b darkgoldenrodb8860b "
    "darkgraya9a9a9 darkgreen006400 darkkhakibdb76b darkmagenta8b008b darkolivegreen556b2f darkorangeff8c00 darkorchid9932cc darkred8b0000 darksalmone9967a darkseagreen8fbc8f darkslateblue483d8b darkslategray2f4f4f darkturquoise00ced1 darkviolet9400d3 deeppinkff1493 "
    "deepskyblue00bfff dimgray696969 dodgerblue1e90ff firebrickb22222 forestgreen228b22 ghostwhitef8f8ff goldenroddaa520 greenyellowadff2f hotpinkff69b4 indianredcd5c5c lavenderblushfff0f5 lawngreen7cfc00 lemonchiffonfffacd lightbluead" "d8e6 lightcoralf08080 "
    "lightcyane0ffff lightgrayd3d3d3 lightgreen90ee90 lightpinkffb6c1 lightsalmonffa07a lightseagreen20b2aa lightskyblue87cefa lightslategray778899 lightsteelblueb0c4de lightyellowffffe0 limegreen32cd32 linenfaf0e6 mediumaquamarine66cdaa mediumblue0000cd "
    "mediumorchidba55d3 mediumpurple9370db mediumseagreen3cb371 mediumslateblue7b68ee mediumvioletredc71585 midnightblue191970 mintcreamf5fffa mistyroseffe4e1 moccasinffe4b5 navajowhiteffdead oldlacefdf5e6 olivedrab6b8e23 orangeredff4500 palegoldenrodeee8aa "
    "palegreen98fb98 paleturquoiseafeeee palevioletreddb7093 papayawhipffefd5 peachpuffffdab9 perucd853f powderblueb0e0e6 rebeccapurple663399 rosybrownbc8f8f royalblue4169e1 saddlebrown8b4513 sandybrownf4a460 seagreen2e8b57 siennaa0522d skyblue87ceeb "
    "slateblue6a5acd slategray708090 springgreen00ff7f steelblue4682b4 thistled8bfd8 yellowgreen9acd32"))
SHADES = {"dark": (.55, 1.0, 0), "deep": (.6, 1.15, 0), "light": (1.0, .75, .38), "pale": (1.0, .6, .5), "pastel": (1.0, .7, .5), "bright": (1.12, 1.25, .04), "vivid": (1.1, 1.35, 0), "neon": (1.25, 1.6, 0), "electric": (1.2, 1.5, 0), "dusty": (.95, .55, .12), "muted": (.92, .6, .06), "faded": (1.0, .6, .2),
          "dirty": (.72, .7, .04), "washed": (1.0, .6, .25), "soft": (1.0, .75, .22), "warm": (1, 1, 0), "cool": (1, 1, 0), "medium": (1, 1, 0), "hot": (1.05, 1.4, 0), "rich": (.85, 1.2, 0), "very": (1, 1, 0), "matte": (1, 1, 0), "shiny": (1, 1, 0), "metallic": (1, 1, 0), "glossy": (1, 1, 0)}


def parse_color(v):
    """Anything reasonable -> '#rrggbb' (sRGB): hex, [r, g, b], 'rgb(1, 2, 3)', 'navy', 'dark olive green', 'pale pink'."""
    if isinstance(v, dict) and {"r", "g", "b"} <= {str(k).lower() for k in v}:
        d = {str(k).lower(): x for k, x in v.items()}
        v = [d["r"], d["g"], d["b"]]
    if isinstance(v, (list, tuple)) and len(v) in (3, 4):
        f = [float(c) for c in v[:3]]
        if max(f) <= 1.0:
            f = [c * 255 for c in f]
        return "#%02x%02x%02x" % tuple(int(min(max(round(c), 0), 255)) for c in f)
    s = str(v).strip().lower()
    m = re.fullmatch(r"(?:#|0x)?([0-9a-f]{3}|[0-9a-f]{6}|[0-9a-f]{8})", s)
    if m and not s.isalpha():
        h = m.group(1)
        if len(h) == 3:
            h = "".join(c * 2 for c in h)
        return "#" + h[:6]
    m = re.fullmatch(r"rgba?\(([^)]*)\)", s)
    if m:
        c = [float(x.strip(" %")) * (2.55 if "%" in x else 1) for x in re.split(r"[,\s/]+", m.group(1).strip())]
        if len(c) >= 3:
            return parse_color([x / 255 for x in c[:3]]) if max(c[:3]) > 1 else parse_color(c[:3])
    out = named_color(s)
    if out:
        return out
    near = difflib.get_close_matches(s, [*NAMED, *MORE], 3)
    raise ValueError(f"'{v}' is not a colour. Use '#rrggbb' or a name such as {', '.join(near or ['red', 'navy', 'dark green'])}.")


def named_color(s):
    """A colour in words -> '#rrggbb', or None."""
    s = re.sub(r"[^a-z]+", " ", s.lower()).strip()
    s = re.sub(r"\b(colou?r(ed)?|tone|hue|ish)\b", "", s).strip()
    for t in (s, s.replace("grey", "gray"), s.replace(" ", "")):
        for d in (NAMED, MORE):
            if t in d:
                return d[t]
    w = s.split()
    if len(w) == 1 and s.replace("grey", "gray") in CSS:
        return "#" + CSS[s.replace("grey", "gray")]
    if len(w) == 1 and w[0].endswith("ish"):  # reddish, brownish
        w = ["dusty", re.sub(r"(dd|nn)?ish$", lambda m: (m.group(1) or "")[:1], w[0])]
        w[1] = {"purpl": "purple", "whit": "white", "blu": "blue"}.get(w[1], w[1])
    if len(w) > 1 and w[0] in SHADES:  # dark green, pale dusty pink
        rest = named_color(" ".join(w[1:]))
        if rest:
            k, sat, white = SHADES[w[0]]
            r, g, b = (int(rest[i:i + 2], 16) / 255 for i in (1, 3, 5))
            h, l, q = colorsys.rgb_to_hls(r, g, b)
            c = colorsys.hls_to_rgb(h, min(l * k, 1), min(q * sat, 1))
            return parse_color([min(x + (1 - x) * white, 1) * 255 + .01 for x in c])
    if len(w) > 1 and s.replace(" ", "").replace("grey", "gray") in CSS:
        return "#" + CSS[s.replace(" ", "").replace("grey", "gray")]
    if len(w) == 2:  # blue green: half and half
        a, b = (named_color(x) if x not in SHADES else None for x in w)
        if a and b:
            return parse_color([(int(a[i:i + 2], 16) + int(b[i:i + 2], 16)) / 2 + .01 for i in (1, 3, 5)])
    return None


def color_name(v):
    """'#5c1224' -> 'burgundy': the closest name, for people and for AIs that cannot see."""
    try:
        h = parse_color(v)
    except ValueError:
        return str(v)
    lab = _lab(h)
    names = [(n, c) for n, c in [*NAMED.items(), *((k, MORE[k]) for k in ("ivory", "wine", "copper", "taupe", "sand", "camel", "slate", "salmon", "lime", "sage", "ochre", "petrol", "mauve")), ("bright blue", "#1e63ff"), ("bright blue", "#0a45ff"), ("bright blue", "#2f55f5"), ("bright blue", "#0000ff"), ("blue", "#0033aa"), ("violet", "#7a2fd0"), ("violet", "#8a2be2"), ("violet", "#5b2ee8"), ("violet", "#9b30ff")] if n not in ("gray", "denim", "nude")]
    vivid = math.hypot(lab[1], lab[2]) > 9
    names = [(n, c) for n, c in names if not (vivid and n in ("white", "grey", "silver", "charcoal", "black", "slate") and lab[0] > 12)]
    best = min(names, key=lambda t: sum(k * (a - b) ** 2 for k, a, b in zip((.5, 1, 1), lab, _lab(t[1]))))
    d = lab[0] - _lab(best[1])[0]
    return ("light " if d > 14 and best[0] not in ("white", "cream") else "dark " if d < -14 and best[0] != "black" else "") * (best[0] != "bright blue" or d > 14) + (best[0] if d <= 14 else best[0].replace("bright ", ""))


def _lab(h):
    r, g, b = linear(h)
    x, y, z = (.4124 * r + .3576 * g + .1805 * b) / .9505, .2126 * r + .7152 * g + .0722 * b, (.0193 * r + .1192 * g + .9505 * b) / 1.089
    f = lambda t: t ** (1 / 3) if t > .008856 else 7.787 * t + 16 / 116
    return 116 * f(y) - 16, 500 * (f(x) - f(y)), 200 * (f(y) - f(z))


def linear(hex_color):
    """'#rrggbb' -> linear RGB tuple"""
    h = hex_color[1:] if isinstance(hex_color, str) and len(hex_color) == 7 and hex_color[0] == "#" else parse_color(hex_color)[1:]
    c = [int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)]
    return tuple(x / 12.92 if x <= 0.04045 else ((x + 0.055) / 1.055) ** 2.4 for x in c)


# ---------------------------------------------------------------- the list
def _stamp():
    """Changes whenever a file changes that the list of controls is made of: the code in hm/ and the small JSON files in data/."""
    import hashlib

    h = hashlib.sha1()

    def scan(d, ending, deep):
        try:
            for e in sorted(os.scandir(d), key=lambda e: e.name):
                if e.is_dir():
                    if deep and e.name != "__pycache__":
                        scan(e.path, ending, deep - 1)
                elif e.name.endswith(ending):
                    s = e.stat()
                    h.update(f"{e.name}{s.st_mtime_ns}{s.st_size}".encode())
        except OSError:
            pass

    scan(ROOT / "hm", ".py", 2)
    for d in ("data/hair", "data/fabrics", "data/fantasy", "data/stylized", "data/nails", "data/skin", "data/eyes", "data/mouth", "data/outfit", "data/outfit/looks"):
        scan(ROOT / d, ".json", 0)
    items = ROOT / "data" / "outfit" / "items"
    for n in sorted(os.listdir(items)) if items.exists() else ():
        try:
            s = os.stat(items / n / "item.json")
            h.update(f"{n}{s.st_mtime_ns}{s.st_size}".encode())
        except OSError:
            pass
    return h.hexdigest()


def _build():
    """Import every module of hm/params and read the wardrobe. Takes a few seconds, so the result is kept on disk."""
    from . import params as pkg

    out: dict[str, Param] = {}
    mods = sorted(pkgutil.iter_modules(pkg.__path__), key=lambda m: m.name)
    for m in mods:
        for p in importlib.import_module(f"{pkg.__name__}.{m.name}").PARAMS:
            if p.id in out:
                raise ValueError(f"control {p.id} is declared twice")
            if p.section not in SECTIONS:
                raise ValueError(f"control {p.id} has unknown section {p.section}")
            out[p.id] = p
    order = {s: i for i, s in enumerate(SECTIONS)}
    out = dict(sorted(out.items(), key=lambda kv: order[kv[1].section]))
    clothes, looks = {}, {}
    try:
        from .outfit import library
        from .outfit import looks as looks_

        for k, d in library.catalogue().items():
            reg = d.get("regions") or []
            clothes[k] = {"slot": d["slot"], "prefix": library.SLOTS[d["slot"]][2], "label": d.get("label", k), "tags": list(d.get("tags", ())), "cut": d.get("cut", "any"), "fabrics": sorted({r.get("fabric") or "" for r in ([r for r in reg if r.get("name") == "main"] or [r for r in reg if r.get("dye") == 1] or reg[:1])} - {""}), "see_through": bool(d.get("see_through"))}
        for k, d in looks_.table().items():
            looks[k] = {"label": d["label"], "tags": list(d["tags"]), "for": d.get("for", "any"), "wear": d["wear"]}
    except ImportError:
        pass
    return {"params": out, "clothes": clothes, "looks": looks}


@functools.lru_cache(maxsize=1)
def index():
    """{"params", "clothes", "looks"}, from data/cache when nothing changed: that makes `python -m hm find ...` answer at once."""
    st = _stamp()
    try:
        js = json.loads(CACHE.read_text(encoding="utf8"))
        if js.get("stamp") == st:
            lists = [tuple(tuple(tuple(x) if isinstance(x, list) else x for x in c) for c in l) for l in js["lists"]]
            P = {}
            for r in js["params"]:
                r["choices"] = lists[r["choices"]]
                r["aliases"], r["affects"] = tuple(r["aliases"]), tuple(r["affects"])
                P[r["id"]] = Param(**r)
            return {"params": P, "clothes": js["clothes"], "looks": js["looks"]}
    except (OSError, ValueError, KeyError, TypeError):
        pass
    d = _build()
    try:  # choices repeat a lot (every garment has the same 65 fabrics), so each list is written once
        lists, where = [], {}
        rows = []
        for p in d["params"].values():
            if p.choices not in where:
                where[p.choices] = len(lists)
                lists.append(p.choices)
            rows.append({f.name: getattr(p, f.name) for f in dataclasses.fields(p)} | {"choices": where[p.choices]})
        text = json.dumps({"stamp": st, "lists": lists, "params": rows, "clothes": d["clothes"], "looks": d["looks"]}, ensure_ascii=False)
        CACHE.parent.mkdir(parents=True, exist_ok=True)
        t = CACHE.with_name(f"controls_{os.getpid()}.tmp")
        t.write_text(text, encoding="utf8")
        os.replace(t, CACHE)
    except (OSError, TypeError, ValueError):
        pass
    return d


def params() -> dict[str, Param]:
    return index()["params"]


def defaults() -> dict:
    return {k: (list(p.default) if p.kind == "list" else p.default) for k, p in params().items()}


def presets() -> dict:
    """Ready-made people from data/presets: id -> spec."""
    out = {}
    d = ROOT / "data" / "presets"
    for f in sorted(d.glob("**/*.json")) if d.exists() else ():
        try:
            js = json.loads(f.read_text(encoding="utf8"))
        except ValueError:
            continue
        if isinstance(js, dict) and "params" in js:
            out[str(js.get("id") or f.stem)] = js
        else:
            for k, s in js.items() if isinstance(js, dict) else ((str(x.get("id") or x.get("name")), x) for x in js if isinstance(x, dict)):
                if isinstance(s, dict) and "params" in s:
                    out[str(k)] = {"name": str(k)} | s
    return out


def find_preset(name):
    """The id of a preset, from its id, name or label in any spelling."""
    n = _norm(name)
    for k, s in presets().items():
        if n in (_norm(k), _norm(s.get("name", "")), _norm(s.get("label", ""))):
            return k
    return None


# ---------------------------------------------------------------- names in any spelling
SPELL = {"colour": "color", "colours": "colors", "coloured": "colored", "grey": "gray", "greying": "graying", "greyish": "grayish", "moustache": "mustache", "moustaches": "mustaches", "moustached": "mustached", "armour": "armor", "armoured": "armored", "jewellery": "jewelry", "pyjamas": "pajamas", "centre": "center",
         "eyebrow": "brow", "eyebrows": "brows", "eyelash": "lash", "eyelashes": "lashes", "blonde": "blond", "blondes": "blond", "tanned": "tan", "smokey": "smoky", "hoody": "hoodie", "trainers": "sneakers", "spectacles": "glasses", "eyeglasses": "glasses", "specs": "glasses", "tooth": "teeth",
         "foot": "feet", "tummy": "belly", "stomach": "belly", "abdomen": "belly", "tattooed": "tattoo", "breasts": "bust", "breast": "bust", "boobs": "bust", "buttocks": "glutes", "butt": "glutes", "bum": "glutes", "booty": "glutes", "rear": "glutes", "nostrils": "nostril", "dreadlocks": "locs", "dreads": "locs",
         "tshirts": "tshirt", "tee": "tshirt", "tees": "tshirt", "sunnies": "sunglasses", "yrs": "years", "chiselled": "chiseled", "sceptre": "scepter", "plait": "braid", "plaits": "braids", "plaited": "braided", "fibre": "fiber", "mould": "mold", "aging": "ageing", "kilos": "kg", "kilograms": "kg", "kilogram": "kg", "kgs": "kg",
         "lbs": "lb", "pounds": "lb", "centimeters": "cm", "centimetres": "cm", "meters": "m", "metres": "m", "waistcoat": "vest", "waistcoats": "vests", "jumper": "sweater", "jumpers": "sweaters", "pullover": "sweater", "pullovers": "sweaters"}
JOIN = {"t shirt": "tshirt", "t shirts": "tshirt", "tee shirt": "tshirt", "make up": "makeup", "eye brow": "brow", "eye brows": "brows", "eye lash": "lash", "eye lashes": "lashes", "eye liner": "eyeliner", "eye shadow": "eyeshadow", "lip stick": "lipstick", "pony tail": "ponytail", "pony tails": "ponytails", "pig tails": "pigtails",
        "side burns": "sideburns", "hair style": "hairstyle", "hair cut": "haircut", "hair line": "hairline", "jaw line": "jawline", "cheek bone": "cheekbone", "cheek bones": "cheekbones", "sun glasses": "sunglasses", "turtle neck": "turtleneck", "facepaint": "face paint", "dread locks": "locs", "swim suit": "swimsuit",
        "jump suit": "jumpsuit", "sweat shirt": "sweatshirt", "sweat pants": "sweatpants", "rain coat": "raincoat", "trench coat": "trenchcoat", "over coat": "overcoat", "neck tie": "necktie", "bow tie": "bowtie", "under wear": "underwear", "back pack": "backpack", "head band": "headband", "wrist band": "wristband",
        "eye patch": "eyepatch", "mo hawk": "mohawk", "top knot": "topknot", "waist coat": "vest", "over alls": "overalls", "bodyhair": "body hair", "skintone": "skin tone", "skincolor": "skin color", "haircolor": "hair color", "eyecolor": "eye color", "bodytype": "body type", "necklength": "neck length", "race ethnicity": "ethnicity",
        "five o clock shadow": "stubble", "5 o clock shadow": "stubble", "gray hair": "gray hair", "wrist watch": "wristwatch", "ear ring": "earring", "ear rings": "earrings", "nose ring": "nosering", "side part": "sidepart", "comb over": "combover", "buzzcut": "buzz cut", "crewcut": "crew cut", "flattop": "flat top"}
_JOIN = re.compile(r"\b(" + "|".join(sorted(JOIN, key=len, reverse=True)) + r")\b")


@functools.lru_cache(maxsize=1 << 16)
def _norm(s):
    """'noseWidth', 'Nose-Width', 'nose_width' -> 'nose width'. British and American spelling become the same word."""
    s = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", " ", str(s))
    if not s.isascii():
        s = unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()
    s = re.sub(r"['`]", "", s.lower())
    s = " ".join(SPELL.get(w, w) for w in re.sub(r"[^a-z0-9]+", " ", s).split())
    return _JOIN.sub(lambda m: JOIN[m.group(1)], s)


def _stem(w):
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 4 and w.endswith(("sses", "shes", "ches", "xes")):
        return w[:-2]
    if len(w) > 3 and w.endswith("s") and not w.endswith(("ss", "us", "is")):
        return w[:-1]
    return w


@functools.lru_cache(maxsize=1 << 16)
def _key(s):
    """Like _norm, without plurals."""
    return " ".join(_stem(w) for w in _norm(s).split())


FILL = frozenset("the of a an my his her their its for in on and level amount value slider control parameter param setting settings type style kind strength intensity is has have with overall general base main".split())
HEADS = {  # other words for the first part of a control id: "shirt color" -> top.color
    "top": "shirt tshirt blouse", "bottom": "pant trouser jean skirt short legging", "jacket": "coat outerwear blazer", "dress": "gown suit jumpsuit robe", "layer": "sweater hoodie cardigan vest", "shoes": "shoe footwear boot sneaker heel sandal", "hat": "cap helmet headwear headgear beanie", "glasses": "sunglass eyewear goggle",
    "brows": "brow", "lashes": "lash", "beard": "facial_hair mustache goatee", "hair": "haircut hairstyle", "gloves": "glove", "socks": "sock", "earrings": "earring", "neckwear": "scarf tie bandana", "tights": "stocking", "undertop": "bra", "armor": "armor", "held": "weapon prop bag", "held_left": "shield", "back": "backpack cape cloak",
    "lipstick": "lip_gloss", "face_paint": "war_paint", "nose": "nasal", "belly": "gut", "legs": "leg", "arms": "arm", "hands": "hand", "ears": "ear", "eyes": "eye", "lips": "lip", "hips": "hip", "shoulders": "shoulder", "feet": "feet", "cheeks": "cheek", "cheekbones": "cheekbone", "freckles": "freckle", "wrinkles": "wrinkle",
    "tattoo1": "tattoo", "eyelids": "eyelid", "bodyhair": "body_hair",
}


@functools.lru_cache(maxsize=1)
def _alias_map():
    """[exact names, names without plurals, sets of words]: each maps to a control id. Earlier declarations win."""
    from . import words

    exact, stems, sets = {}, {}, {}

    def put(name, pid):
        n = _norm(name)
        exact.setdefault(n, pid)
        stems.setdefault(_key(n), pid)
        sets.setdefault(frozenset(_key(n).split()), pid)

    P = params()
    for p in P.values():
        put(p.id, p.id)
    for a, pid in words.ALIASES.items():
        if pid in P:
            put(a, pid)
    for p in P.values():
        put(p.label, p.id)
        put(p.group + " " + p.label, p.id)
    for p in P.values():
        for a in p.aliases:
            put(a, p.id)
    heads = {}
    for h, ws in HEADS.items():
        for w in ws.split():
            heads.setdefault(w.replace("_", " "), h)
    return exact, stems, sets, heads


def locate(name):
    """The id of the control that a name in any spelling means, or None: 'noseWidth', 'width of the nose', 'eyebrow thickness', 'face.nose.width'."""
    if name in params():
        return name
    exact, stems, sets, heads = _alias_map()
    parts = str(name).split(".")
    for i in range(len(parts)):  # "face.nose.width" -> "nose.width"
        t = " ".join(parts[i:])
        n, k = _norm(t), _key(t)
        hit = exact.get(n) or stems.get(k)
        if hit:
            return hit
        w = k.split()
        hit = sets.get(frozenset(w))
        if hit:
            return hit
        for m in (2, 1):  # "shirt color" -> "top color"
            h = heads.get(" ".join(w[:m])) if len(w) > m else None
            if h:
                hit = stems.get(_key(h + " " + " ".join(w[m:])))
                if hit:
                    return hit
        less = [x for x in w if x not in FILL]
        if less and len(less) < len(w):
            hit = stems.get(" ".join(less)) or sets.get(frozenset(less))
            if hit:
                return hit
    return None


def _flatten(d, prefix, out, known, keep):
    for k, v in d.items():
        key = f"{prefix}.{k}" if prefix else str(k)
        if isinstance(v, dict) and v and key not in known and not keep(key, v):
            _flatten(v, key, out, known, keep)
        else:
            out[key] = v


# ---------------------------------------------------------------- values in any form
class Notes(list):
    """Messages collected while reading a spec: {"level": info | warning | error, "param", "message"}."""

    def add(self, level, param, text):
        self.append({"level": level, "param": param, "message": text})

    @property
    def errors(self):
        return [m for m in self if m["level"] == "error"]


WORDS = {  # plain words that sliders with a real-world meaning understand
    "identity.sex": {"female": 0, "woman": 0, "f": 0, "feminine": .15, "girl": 0, "lady": 0, "androgynous": .5, "neutral": .5, "nonbinary": .5, "non binary": .5, "masculine": .85, "male": 1, "man": 1, "m": 1, "boy": 1, "guy": 1},
    "identity.age": {"young": 21, "young adult": 23, "adult": 32, "middle aged": 50, "older": 62, "old": 72, "elderly": 80, "ancient": 95},
    "body.height": {"very short": 148, "short": 158, "average": 0, "medium": 0, "tall": 186, "very tall": 200, "normal": 0},
    "body.bmi": {"underweight": 17, "skinny": 17.5, "thin": 18.5, "slim": 19.5, "lean": 21, "average": 23, "normal": 23, "curvy": 26, "chubby": 28, "overweight": 29, "heavy": 32, "fat": 34, "obese": 37},
    "pose.slouch": {"upright": -.7, "straight": -.7, "erect": -.8, "regal": -.7, "royal": -.7, "proud": -.7, "noble": -.6, "confident": -.5, "military": -.9, "stiff": -.8, "good": -.5, "perfect": -.7, "heroic": -.7, "normal": 0, "neutral": 0, "relaxed": .2, "casual": .15,
                    "slouched": .6, "slouching": .6, "slouchy": .6, "bad": .6, "poor": .6, "hunched": .85, "hunched over": .9, "stooped": .85, "bent": .8, "slumped": .9, "tired": .5, "lazy": .5},
    "body.muscle": {"average": 0, "normal": 0, "soft": -.6, "toned": .35, "fit": .5, "athletic": .6, "muscular": 1, "very muscular": 1.3, "bodybuilder": 1.5},
}


_SAME = {"big": "large", "huge": "large", "tiny": "small", "little": "small", "broad": "wide", "slim": "thin", "skinny": "thin", "high": "tall", "plump": "full", "pointy": "pointed"}
UP = frozenset("big large huge giant high strong heavy thick long wide full tall deep intense extreme lots much many more prominent pronounced severe bold great massive enormous increased bigger larger higher stronger heavier thicker longer wider fuller taller deeper broad broader plus sharp defined visible dense rich".split())
DOWN = frozenset("small tiny little low weak light thin short narrow flat shallow less few minor subtle faint soft slight reduced smaller lower weaker lighter thinner shorter narrower flatter minus sparse minimal delicate petite fine".split())
_MOST = {"extreme": 1.0, "massive": 1.0, "enormous": 1.0, "giant": 1.0, "huge": .9}
AMOUNTS = {"very": 1.0, "extremely": 1.0, "super": 1.0, "really": 1.0, "extra": 1.0, "incredibly": 1.0, "slightly": .3, "a bit": .3, "a little bit": .3, "a little": .3, "a touch": .2, "bit": .3, "somewhat": .45, "moderately": .5, "fairly": .6, "rather": .6, "pretty": .6, "quite": .8, "much": .9, "a lot": .9, "lots": .9, "subtly": .25, "way": 1.0, "too": 1.0}


def _forms(text):
    """'wider, fuller' -> every form a person might type: wider wide full fuller ..."""
    out = set()
    for w in _norm(text).split():
        out.add(w)
        if len(w) > 4 and w.endswith("er"):
            out |= {w[:-2], w[:-1]} | ({w[:-3] + "y"} if w.endswith("ier") else set()) | ({w[:-3]} if w[-3] == w[-4] else set())
    return out | {k for k, v in _SAME.items() if v in out}


def _strength(n):
    """'very wide' -> (1.0, 'wide')"""
    k, again = None, True
    while again:
        again = False
        for word, amount in AMOUNTS.items():
            if n.startswith(word + " "):
                n, k, again = n[len(word) + 1:], amount, True
    return k, n


_STEP = {"body.height": 6.0, "identity.age": 10.0, "body.bmi": 2.5}  # what "taller", "older", "heavier" mean


def _stepped(p, now, d, k):
    step = _STEP.get(p.id, .12 * (p.max - p.min)) * {None: 1, .3: .5, .2: .33, .25: .4, .9: 2, 1.0: 2}.get(k, 1.25)
    if p.min == 0 == now and d > 0 and p.id not in _STEP:  # "more freckles" for somebody without any
        step = max(step, .3 * p.max)
    return float(now + d * step)


def _compares(n, p):
    """+1 / -1 when the word asks for a step from here ("wider", "less"), else 0."""
    if p.id == "body.height" and n in ("taller", "shorter", "smaller"):
        return 1 if n == "taller" else -1
    if n in ("more", "bigger", "larger", "higher", "stronger", "greater", "increase", "up"):
        return 1
    if n in ("less", "smaller", "lower", "weaker", "decrease", "reduce", "down", "fewer"):
        return -1
    if n.endswith("er") and len(n) > 4:
        for text, sign in ((p.plus, 1), (p.minus, -1)):
            f = _forms(text)
            if n in f or n[:-2] in f or n[:-1] in f or n[:-3] in f:
                return sign
    return 0


def _word_value(p: Param, t: str, now=None):
    """'male', 'slightly wide', "6'1", '1.8 m', 'a bit wider' (a step from `now`) -> number, or None"""
    n = _norm(t)
    if now is not None:  # somebody who exists gets older, not old
        k, m = _strength(n)
        d = _compares(m, p)
        if d:
            return _stepped(p, now, d, k)
    if p.id == "identity.age":
        from . import words

        a = words.age_in_words(t)
        if a is not None:
            return a
    table = WORDS.get(p.id, {})
    if n in table:
        return float(table[n])
    if p.unit == "cm":
        h = height_cm(t)
        if h is not None:
            return h
    k, n = _strength(n)
    if n in table:
        return float(p.default + (table[n] - p.default) * (1.15 if (k or .7) > .7 else .6)) if p.default else float(table[n])
    if n in ("neutral", "average", "normal", "default", "medium", "standard", "regular", "natural", "balanced", "moderate") and k is None:
        return float(p.default if p.min < p.default or n not in ("medium", "moderate") else p.min + .5 * (p.max - p.min))
    k = .7 if k is None else k
    for text, end in ((p.plus, p.max), (p.minus, p.min)):
        if text and n and (n == _norm(text) or n in _forms(text) or n in [_norm(x) for x in re.split(r",| and | or ", text)]):
            return float(p.default + k * (end - p.default)) if end != p.default else float(end)
    w = n.split()
    if p.min >= 0 and p.default <= p.min + .5 * (p.max - p.min):  # an amount: none ... some ... heavy
        few = {"slight": .25, "subtle": .25, "light": .25, "faint": .2, "little": .25, "small": .25, "few": .25, "some": .4, "mild": .3, "soft": .3, "low": .25, "partial": .5, "half": .5, "yes": .6, "heavy": .85, "strong": .8, "severe": .9, "lots": .85, "many": .8, "high": .8, "extreme": 1, "covered": 1, "deep": .8, "large": .8, "big": .8, "bold": .8, "dark": .8, "thick": .8, "intense": .9, "total": 1, "complete": 1, "completely": 1}
        if len(w) == 1 and w[0] in few:
            return float(p.min + min(few[w[0]] * (1.2 if k > .7 else 1), 1) * (p.max - p.min))
    if len(w) == 1 and p.min < p.default < p.max:
        if w[0] in UP:
            return float(p.default + max(k, _MOST.get(w[0], 0)) * (p.max - p.default))
        if w[0] in DOWN:
            return float(p.default + k * (p.min - p.default))
    return None


def height_cm(t):
    """'6\\'1"', '5 foot 10', '1.8 m', '178cm', '70 in' -> cm, or None"""
    t = str(t).strip().lower().replace("’", "'").replace("”", '"').replace("′", "'").replace("″", '"')
    m = re.fullmatch(r"(\d)\s*(?:'|ft\.?|feet|foot)\s*(?:and\s*)?(\d{0,2}(?:\.\d+)?)\s*(?:\"|in\.?|inch(?:es)?|'')?(?: tall)?", t)
    if m:
        return (int(m.group(1)) * 12 + float(m.group(2) or 0)) * 2.54
    m = re.fullmatch(r"(\d+(?:[.,]\d+)?)\s*(m|metres?|meters?|cm|centimet(?:er|re)s?|in|inch(?:es)?|\")(?: tall)?", t)
    if m:
        x, u = float(m.group(1).replace(",", ".")), m.group(2)
        return x * (1 if u.startswith("c") else 2.54 if u[0] in 'i"' else 100)
    return None


def _height_number(v):
    """A bare number for a height: metres, feet, inches and centimetres are far enough apart to tell."""
    if 1.2 <= v < 2.4:
        return v * 100, "metres"
    if 4.5 <= v < 7.5:
        f = int(v)
        inch = round((v - f) * 100) if round((v - f) * 100) in (10, 11) else (v - f) * 10  # 5.8 and 5.11 are read as 5'8" and 5'11"
        return (f * 12 + min(inch, 11.9)) * 2.54, "feet"
    if 54 <= v <= 90:
        return v * 2.54, "inches"
    return v, ""


_LEFT_OPEN = {"", "random", "any", "anything", "whatever", "default", "auto", "automatic", "unspecified", "not specified", "unknown", "undefined", "null", "n/a", "na", "tbd"}


def coerce(p: Param, v, notes: Notes, now=None):
    """Any reasonable value -> a valid one. `now`: the present value, so that "+0.2" and "a bit wider" are steps from there."""
    if v is None or isinstance(v, (list, tuple, dict)) and not v and p.kind != "list" or isinstance(v, str) and v.strip().lower() in _LEFT_OPEN and v not in p.choice_ids:
        return p.default
    try:
        if p.kind in ("slider", "int"):
            if isinstance(v, bool):
                v = (p.min + .6 * (p.max - p.min) if p.max <= 3 and p.id != "identity.sex" else 1.0) if v else (0.0 if p.min <= 0 else p.default)
            if isinstance(v, (list, tuple)) and len(v) == 1:
                v = v[0]
            if isinstance(v, str):
                t = v.strip().lower()
                step = re.fullmatch(r"([+-]=?)\s*([0-9.]+)\s*(%|[a-z\"]*)", t)
                if step and now is not None:
                    u = step.group(3)
                    x = float(step.group(2)) * ((p.max - p.default or 1) / 100 if u == "%" else 1 if p.unit != "cm" or not u else 2.54 if u[0] in 'i"' else 30.48 if u[0] == "f" else 100 if u in ("m", "meter", "meters", "metre", "metres") else 1)
                    v = now + (x if step.group(1)[0] == "+" else -x)
                elif t in ("max", "maximum", "full", "100%"):
                    v = p.max
                elif t in ("min", "minimum"):
                    v = p.min
                elif t in ("none", "off", "no", "false", "zero", "without", "absent", "gone", "clear"):
                    v = max(0, p.min)
                elif t in ("auto", "automatic", "default", ""):
                    v = p.default
                elif t in ("true", "on", "yes", "present", "visible", "some") and (t in ("true", "on") or _word_value(p, t, now) is None):
                    return coerce(p, True, notes, now)
                else:
                    w = _word_value(p, t, now)
                    m = re.fullmatch(r"([-+]?(?:[0-9]*\.)?[0-9]+)\s*(%?)\s*(?:/\s*(10|100))?\s*([a-z/²2]*)", t)
                    if w is not None:
                        v = w
                    elif m:
                        v = float(m.group(1))
                        if m.group(2) or m.group(3):
                            v = v / float(m.group(3) or 100) * p.max
                    else:
                        raise ValueError(f"'{v}' is not a value for this slider. Give a number from {p.min:g} ({p.minus or 'least'}) to {p.max:g} ({p.plus or 'most'})" + (f", or a word such as {', '.join(list(WORDS[p.id])[:6])}" if p.id in WORDS else "") + ".")
            v = float(v)
            if not math.isfinite(v):
                raise ValueError("must be a finite number.")
            if p.unit == "cm" and v:
                h, unit = _height_number(v)
                if unit:
                    notes.add("info", p.id, f"{v:g} was read as {unit}: {h:.0f} cm.")
                    v = h
                elif v < p.min + 100:
                    notes.add("warning", p.id, f"{v:g} cm is too small for an adult; used 140 cm.")
                    v = 140.0
            elif p.max <= 3 and 3 < abs(v) <= 100:
                notes.add("info", p.id, f"{v:g} was read as {v:g}%: this control goes from {p.min:g} to {p.max:g}.")
                v = v / 100 * p.max
            if p.id == "identity.age" and v < p.min:
                notes.add("warning", p.id, f"Characters are always adults: used {p.min:g} years.")
                v = p.min
            c = min(max(v, p.min), p.max)
            if c != v:
                notes.add("warning", p.id, f"{v:g} is outside {p.min:g} to {p.max:g}; used {c:g}.")
            return int(round(c)) if p.kind == "int" else round(c, 6)
        if p.kind == "color":
            if isinstance(v, bool) or v == 0 or isinstance(v, str) and v.strip().lower() in ("", "auto", "none", "natural", "default", "automatic", "no", "off", "false", "yes", "true", "on", "normal"):
                return p.default
            return parse_color(v)
        if p.kind == "toggle":
            if isinstance(v, str):
                return v.strip().lower() in ("1", "true", "yes", "on", "y")
            return bool(v)
        if p.kind == "choice":
            ids = p.choice_ids
            if isinstance(v, bool):
                if not v:
                    return "none" if "none" in ids else p.default
                if v:
                    return next(c for c in ids if c not in ("none", "auto", ""))
            if not isinstance(v, (str, int, float)):
                raise ValueError(f"give the id of one option as text, for example '{next((c for c in ids if c not in ('auto', 'none', 'natural')), ids[0])}'.")
            if v in ids:
                return v
            n = _key(v)
            for c in p.choices:
                if n in (_key(c[0]), _key(c[1])):
                    return c[0]
            if n in ("no", "off", "without", "nothing", "false", "none", "0"):
                return "none" if "none" in ids else p.default
            if n in ("yes", "true", "on"):
                return coerce(p, True, notes, now) if "none" in ids else p.default
            near = difflib.get_close_matches(n, [_key(c) for c in ids], 3, .4)
            sug = [c for c in ids if _key(c) in near] or [c for c in ids if c][:6]
            raise ValueError(f"'{v}' is not an option. Closest: {', '.join(sug)}. See all of them with control(\"{p.id}\").")
        if p.kind == "list":
            if isinstance(v, (bool, int, float)):  # nothing to put on a list
                return p.default
            if isinstance(v, (str, dict)):
                v = [v] if v else []
            return [x for x in v if x not in (None, "", {}, [])]
        return ", ".join(map(str, v)) if isinstance(v, (list, tuple)) else str(v)
    except (TypeError, ValueError, StopIteration) as e:
        keep = p.default if now is None else now
        notes.add("error", p.id, f"{p.id}: {e} Kept {'the default' if now is None or now == p.default else 'the old value'} ({keep if keep != '' else 'automatic'}).")
        return keep


META = ("name", "seed", "format", "humanoid", "preset", "notes", "based_on", "tier", "label", "tags", "about", "id", "version", "summary", "facts", "changed", "_notes", "_inside", "$schema", "schema")


def resolve(spec: dict, base: dict | None = None, relative=False):
    """spec (any accepted shape) -> (values for every param, notes). Order: preset, plain words, controls named exactly. `relative`: `base` is a
    person to change, so "+0.2" and "wider" are steps from there."""
    from . import origins, remarks, words

    P = params()
    notes = Notes()
    spec = dict(spec or {})
    try:
        notes.seed = int(spec.get("seed") or 0)
    except (TypeError, ValueError):  # a word is a fine seed too
        notes.seed = zlib.crc32(str(spec["seed"]).encode()) % 2**31
    notes.name = str(spec.get("name") or "") or None if base is None else None  # words that say no origin leave it to the name
    vals = dict(base) if base is not None else defaults()
    if spec.get("preset") and base is None:
        k = find_preset(spec["preset"])
        if k is None:
            notes.add("error", "preset", f"There is no preset called '{spec['preset']}'. Find one with find(\"...\", kind=\"presets\").")
        else:
            vals, n = resolve({k_: v for k_, v in presets()[k].items() if k_ != "preset"}, vals)
            notes += [m for m in n if m["level"] == "error"]
    notes += [dict(m) for m in spec.get("_notes") or ()]
    body = {k: v for k, v in spec.items() if k not in META and k != "params"}
    inner = spec.get("params")
    if inner is not None and not isinstance(inner, dict):
        notes.add("error", "params", "params must be an object of control ids and values.")
        inner = {}
    flat = {}
    _flatten(body, "", flat, P, words.keeps)
    _flatten(inner or {}, "", flat, P, words.keeps)
    flat = remarks.keys(flat, notes, relative, bool(spec.get("_inside")))  # {"npc_type": "nurse", "scrubs_color": "maroon"}
    hue = next((k for k in flat if _key(k) in ("color", "colour")), None)
    wears = [k for k in flat if _key(k) in ("outfit", "dress", "gown", "suit", "clothes", "jacket", "coat", "top", "shirt", "skirt") and isinstance(flat[k], str)]
    if hue and hue not in P and len(wears) == 1 and isinstance(flat[hue], str):  # {"outfit": "evening gown", "color": "emerald"}
        flat[wears[0]] = f"{flat.pop(hue)} {flat[wears[0]]}"
    given, spoken, moved = {}, [], {}
    for k, v in flat.items():
        if isinstance(v, str):
            v = words.tidy_value(k, v, vals, relative)
        m = re.match(r"(?i)(add|set|change|new|with|has|remove|no|without|take_off)[ _]+(\w.*)", k)
        if m and k not in P and words.meaning(k, v)[0] is None:  # "add_scar", "remove_hat"
            k, v = m.group(2), "none" if m.group(1).lower() in ("remove", "no", "without", "take_off") and v is not False else v
        what, x = ("control", k) if k in P else words.meaning(k, v)
        if what == "control":
            given[x] = (k, v)
        elif what == "words":
            spoken.append((x, k, v))
        elif got := words.rescue(k, v, vals):
            spoken.append((got[0], k, got[1]))
        elif words.OUTPUT.fullmatch(_key(k.split(".")[-1])):
            notes.add("info", k, f"'{k}' is no part of a person: it is chosen when pictures or files are made, for example export_humanoid(engine=\"unity\", tiers=[2, 3, 4]).")
        else:
            near = [h["id"] for h in search(k.replace(".", " "), 3)]
            notes.add("error", k, f"There is no control called '{k}'." + (f" Did you mean {', '.join(near)}?" if near else "") + " Look it up with find(\"...\").")
    extra = {}
    if base is None and "identity.sex" not in given and not spec.get("preset") and not any(m["param"] == "identity.sex" for m in notes):
        s = words.sex_of_name(spec["name"]) if spec.get("name") else None
        if s is None and words.bearded(given, spoken):
            vals["identity.sex"] = 1.0
            notes.add("info", "identity.sex", "A beard was asked for, so this is a man. Set identity.sex (0 female to 1 male) for something else.")
        elif s is None and not any(m.name == "femininity" for m, _, _ in spoken) and (got := words.sex_of_role(spoken, notes.seed)) is not None:
            vals["identity.sex"], sure = got
            if not sure:
                notes.add("info", "identity.sex", f"Nothing says whether this is a woman or a man: made a {'man' if got[0] else 'woman'}. Set identity.sex (0 female to 1 male).")
        if s:
            vals["identity.sex"] = s
            notes.add("info", "identity.sex", f"{spec['name']} is usually the name of a man. Set identity.sex (0 female to 1 male) if that is wrong.")
    if base is None and spec.get("name") and not spec.get("preset") and not any(P[k].group == "Ancestry" for k in given) and not {"ethnicity", "species", "description"} & {m.name for m, _, _ in spoken} and vals["fantasy.race"] == "none" and "fantasy.race" not in given:
        o = origins.of_name(spec["name"])
        if o:
            spoken.append((words.meaning("ethnicity", o)[1], "name", o))
            notes.add("info", "ethnicity", f"Nothing says where {spec['name']} comes from, so the name decided: {o}. Set ethnicity if that is wrong.")
    old = re.match(r"\s*(\d{3,6})\b", str(given.get("identity.age", ("", ""))[1]).replace(",", ""))
    if old and int(old.group(1)) > 110 and (vals["fantasy.race"] != "none" or "fantasy.race" in given or any(m.name in ("species", "description") or words.names_a_being(v) for m, _, v in spoken)):  # an elf of 300 is no old man
        del given["identity.age"]
        notes.add("info", "identity.age", f"{old.group(1)} years: beings do not grow old like people. Set identity.age (18 to 95) to how old this one should look.")
    for pid, (k, v) in given.items():
        now = vals[pid] if relative else None
        if pid == "body.height" and relative and not now:  # 0 means average
            now = words._height(vals)
        kind = P[pid].kind
        if isinstance(v, (dict, list, tuple)) and kind in ("choice", "color") and "color" in pid:
            try:
                v = parse_color(v)
            except (TypeError, ValueError):
                pass
        if isinstance(v, (list, tuple)) and len(v) == 1 and kind != "list":
            v = v[0]
        if isinstance(v, str) and kind in ("choice", "slider", "color"):  # a word that is no option, number or colour here may still say something
            more = {"choice": words.fit_choice, "slider": words.fit_slider, "color": words.fit_color}[kind](pid, v, vals, notes)
            if more:
                to = [c[:-5] for c in more if c.endswith(".item") and c != pid and more[c] not in ("auto", "none")]
                if pid.endswith(".item") and len(to) == 1 and more.get(pid, vals[pid]) == vals[pid]:  # "top.item": "hoodie" is worn in layer
                    moved[pid[:-5]] = to[0]
                vals[pid] = more.pop(pid, vals[pid])
                extra |= more
                continue
        if isinstance(v, str) and kind in ("choice", "slider", "color"):  # "body.type": "slender", "skin.details": "sweaty"
            trial = Notes()
            coerce(P[pid], v, trial, now)
            if any(m["level"] != "info" for m in trial) and (got := words.rescue(k, v, vals) or words.rescue(pid, v, vals)):
                more = got[0].run(k, got[1], vals, notes, relative)
                if pid in more:  # "burns": "left side of the face" sets the burn itself and its side
                    vals[pid] = coerce(P[pid], more.pop(pid), notes)
                extra |= more
                continue
        vals[pid] = coerce(P[pid], v, notes, now)
    for c, x in extra.items():
        if c not in given:
            vals[c] = coerce(P[c], x, notes)
    for old, new in moved.items():
        words.along(old, new, given, vals, base if relative else None, notes)
    asked = notes.asked = set(extra)  # grows while the words are read; hm/words.py looks at it
    notes.given, notes.spoken = frozenset(given), frozenset(m.name for m, _, _ in spoken)
    notes.heard = " ".join(str(v) for _, _, v in spoken).lower()
    worn = {}  # slot -> the garment a key of its own put there
    for m, k, v in sorted(spoken, key=lambda t: (t[0].rank, t[0].name == "garment")):  # single garments after the outfit they belong to
        out = m.run(k, v, vals, notes, relative)
        if m.name == "garment":
            to = [c[:-5] for c in out if c.endswith(".item") and out[c] not in ("auto", "none")]
            mine = words.slot_of(k)
            if len(to) == 1 and mine and to[0] != mine and f"{mine}.item" not in given:  # {"top": "hoodie", "top_color": "black"}
                words.along(mine, to[0], given, vals, base if relative else None, notes)
                notes.given = frozenset(given)
            for c in [c for c in out if c.endswith(".item") and out[c] not in ("auto", "none")]:
                pre = c[:-5]
                if worn.setdefault(pre, out[c]) != out[c] and pre not in ("dress", "bottom", "shoes", "gloves", "socks") and "outfit.extra" in P:  # a helmet and a headset: both are worn
                    piece = {x: out.pop(f"{pre}.{x}") for x in ("item", "color", "color2", "fabric", "pattern") if f"{pre}.{x}" in out}
                    out["outfit.extra"] = [*(out.get("outfit.extra") or vals["outfit.extra"]), piece]
                    notes.add("info", k, f"{piece['item']} is worn together with {worn[pre]} (outfit.extra).")
        for c, x in out.items():
            if c not in P:
                continue
            if c in given:
                if len(out) == 1:
                    notes.add("info", k, f"'{k}' was ignored because {c} is set directly.")
                continue
            vals[c] = coerce(P[c], x, notes, vals[c] if relative else None)
            asked.add(c)
    if base is None and "beard.color" in asked and not any(m.name.startswith("hair") for m, _, _ in spoken) and not any(k.startswith("hair.") for k in given) and vals["beard.color"] not in ("auto", "custom") and (
            "hair.color" not in asked or any(m.name == "occupation" for m, _, _ in spoken)):
        vals["hair.color"] = vals["beard.color"]  # a wizard with a black beard has no white hair, and a man with a red beard no blond one
    look = getattr(notes, "being_look", None)
    if look and not {"outfit.look", "top.item", "bottom.item", "dress.item"} & (asked | set(given)):  # a medusa without a word about her clothes
        vals["outfit.look"] = look.split("|")[-1 if vals["identity.sex"] >= .5 else 0]  # "for her|for him"
        asked.add("outfit.look")
    if "outfit.look" in asked and "outfit.look" not in given:
        vals["outfit.look"] = words._for_sex(vals["outfit.look"], vals)
    if relative and "outfit.look" in asked | set(given):  # a new outfit replaces everything that was worn before, not only what lies on top
        for pre in ("top", "bottom", "dress", "layer", "jacket", "armor", "shoes", "socks", "tights", "belt", "neckwear", "gloves", "hat", "mask", "back"):
            mine = [k for k in P if k.startswith(pre + ".") and "shape" not in P[k].affects]  # back.hunch is a back, no cape
            if not any(k in asked or k in given for k in mine):
                vals.update({k: P[k].default for k in mine})
        if "outfit.extra" in P and "outfit.extra" not in asked | set(given):
            vals["outfit.extra"] = P["outfit.extra"].default
    if relative and base is not None:  # another garment starts as it is made: the white of a lab coat is no colour for the leather jacket that replaces it
        for it in [k for k in asked | set(given) if k.endswith(".item") and k in P]:
            if vals[it] != base.get(it) and not (base.get(it) == "auto" and words.worn_by_look(base, it) == vals[it]):
                pre = it[:-4]
                vals.update({k: P[k].default for k in P if k.startswith(pre) and k != it and k not in asked and k not in given and "shape" not in P[k].affects})
    if (given or asked or getattr(notes, "dye", None) or getattr(notes, "shade", None) or getattr(notes, "fit", None) is not None) and not spec.get("humanoid"):  # our own files are taken as they are
        from . import needs

        try:
            seed = int(spec.get("seed") or 0)
        except (TypeError, ValueError):
            seed = 0
        notes.changing = relative  # somebody who is there already keeps the clothes nobody spoke of
        notes.inside = bool(spec.get("_inside"))  # one word of a larger description
        needs.switch_on(vals, asked | set(given), notes, seed)
    race = "fantasy.race"
    if race in P and not spec.get("humanoid") and (vals.get(race, "none") != "none" or (base is not None and base.get(race, "none") != "none")):  # an orc starts with other defaults than a human
        from .fantasy import races

        try:
            seed = int(spec.get("seed") or 0)
        except (TypeError, ValueError):
            seed = 0
        vals = races.settle(vals, asked | set(given), before=dict(base) if base is not None else None, seed=seed)
    return vals, notes


def compact(vals: dict) -> dict:
    """Only the values that differ from the defaults. The sex always stays: without it a surname like Ahmed or James would be read as the name of a man."""
    P = params()
    out = {"identity.sex": round(float(vals["identity.sex"]), 4)} if "identity.sex" in vals else {}
    for k, v in vals.items():
        d = P[k].default
        if isinstance(v, float):
            if abs(v - d) > 1e-6:
                out[k] = round(v, 4)
        elif v != d:
            out[k] = v
    return out


# ---------------------------------------------------------------- search
@functools.lru_cache(maxsize=1)
def _search_index():
    rows, df = [], {}
    for i, p in enumerate(params().values()):
        f = {}

        def put(text, w):
            for t in _key(text).split():
                if f.get(t, 0) < w:
                    f[t] = w

        put(p.section, .4)
        put(p.tip, .6)
        shared = p.section == "Clothes" and p.id.split(".")[-1] in ("fabric", "pattern")  # the same 65 fabrics at every garment
        for c in () if shared else p.choices:
            put(f"{c[0]} {c[1]}", .8)
            for t in c[2] if len(c) > 2 else ():
                put(t, .7)
        put(p.plus + " " + p.minus, 1.6)
        put(" ".join(_forms(p.plus) | _forms(p.minus)), 1.5)
        put(p.group, 1.7)
        for a in p.aliases:
            put(a, 2.6)
        put(p.label, 3)
        put(p.id, 3)
        names = [_key(x) for x in (p.id, p.label, *p.aliases)]
        less = 1.0
        if p.id.startswith("expression.") and p.kind == "slider":
            less = .82
        elif re.match(r"tattoo[2-4]|.*\.(color[23]|pattern_\w+)$", p.id):
            less = .78
        rows.append((p, f, names, less, i))
        for t in f:
            df[t] = df.get(t, 0) + 1
    n = len(rows)
    return rows, {t: math.log(1 + n / c) for t, c in df.items()}


def search(query: str, limit=12, section=None):
    """Rank controls by how well they match plain words. Returns descriptions."""
    from . import words

    q = _key(query)
    if not q:
        return []
    ws = [w for w in q.split() if w not in FILL] or q.split()
    rows, idf = _search_index()
    top = max(idf.values())
    known = locate(query)
    lead = words.leads(query)  # controls behind a plain-word key: "build" -> body.bmi, body.muscle ... or behind the name of an option: "arms crossed"
    q_ = " ".join(ws)
    hits = []
    for p, f, names, less, i in rows:
        if section and p.section.lower() != section.lower():
            continue
        s = tot = 0.0
        for w in ws:
            k = min(idf.get(w, top), 6)
            best = f.get(w, 0)
            for o, share in words.related(w):
                best = max(best, share * f.get(o, 0))
            if not best and len(w) > 4:  # typing mistakes and word parts
                best = max((.75 * f[t] for t in f if len(t) > 3 and abs(len(t) - len(w)) < 3 and t[0] == w[0] and difflib.SequenceMatcher(None, w, t).ratio() > .82), default=0)
            s += k * best
            tot += k
        s = s / tot if tot else 0
        if s <= 0:
            continue
        s *= less
        s += 1.0 * max(len(set(ws) & set(n.split())) / max(len(ws), len(n.split())) for n in names)
        if q in names or q_ in names:
            s += 2.5
        if p.id == known:
            s += 3
        if p.id in lead:
            s += 2.6 - .12 * lead.index(p.id)
        hits.append((s, -i, p))
    for pid in lead if not section else ():
        if pid in params() and not any(h[2].id == pid for h in hits):
            hits.append((2.2 - .1 * lead.index(pid), 0, params()[pid]))
    hits.sort(key=lambda t: (-t[0], -t[1]))
    floor = max(.75, .25 * hits[0][0]) if hits else 0
    out = []
    for s, _, p in hits[:limit]:
        if s >= floor:
            d = p.describe() | {"score": round(s, 2)}
            fit = words.options_like(query, p)
            out.append(d | {"matching_options": fit} if fit else d)
    return out


def schema(short=False) -> dict:
    """JSON Schema of a character spec. short: without the sixty fabrics and patterns repeated for every garment."""
    props = {}
    for p in params().values():
        d = " ".join(x for x in (p.label + ".", p.tip, f"High: {p.plus}." if p.plus else "", f"Low: {p.minus}." if p.minus else "") if x)
        s = {"description": d, "default": p.default}
        if p.kind == "slider":
            s |= {"type": "number", "minimum": p.min, "maximum": p.max}
        elif p.kind == "int":
            s |= {"type": "integer", "minimum": p.min, "maximum": p.max}
        elif p.kind == "color":
            s |= {"type": "string", "pattern": "^#[0-9a-fA-F]{6}$" if p.default else "^(#[0-9a-fA-F]{6})?$"}
        elif p.kind == "choice":
            s |= {"type": "string", "enum": p.choice_ids} if not (short and len(p.choices) > 24) else {"type": "string", "description": d + f" One of {len(p.choices)} options, listed by control(\"{p.id}\")."}
        elif p.kind == "toggle":
            s |= {"type": "boolean"}
        elif p.kind == "list":
            s |= {"type": "array", "items": p.item or {}}
        else:
            s |= {"type": "string"}
        props[p.id] = s
    return {"$schema": "https://json-schema.org/draft/2020-12/schema", "title": "Humanoid", "type": "object",
            "properties": {"name": {"type": "string"}, "seed": {"type": "integer"}, "preset": {"type": "string"},
                           "params": {"type": "object", "properties": props, "additionalProperties": False}}}


if __name__ == "__main__":
    print(json.dumps(schema())[:2000])

MORE |= {"ruddy": "#c4675c", "rosy": "#dd8a8a", "flushed": "#d4706c", "blushing": "#dd8a8a"}
MORE |= {k.replace("_", " "): "#" + v for k, _, v in (x.partition("=") for x in """forest_green=24452c hunter_green=2a4a33 bottle_green=153b2c olive_drab=55592c olive_green=5f6334 army_green=4a5333 moss_green=5a6636 pine_green=1f4a3a sage_green=8a9a7a mint_green=a5d6b9 sea_green=3c8468
    navy_blue=1a2747 midnight_blue=151b38 royal_blue=2445a5 steel_blue=4d7193 sky_blue=86bfe0 powder_blue=b4cfdb baby_blue=b3d2ea light_blue=9fbfdd slate_grey=5f6b76 slate_gray=5f6b76 charcoal_grey=3a3c40 charcoal_gray=3a3c40 light_brown=96704c burnt_orange=b5521b
    baby_pink=f0c3cf aubergine=3d1f38 eggplant=3d1f38 bone=e3dccb oatmeal=d6c9b1 earth_brown=6b4a33 chestnut=6b3420""".split())}  # as cloth has them: the names of the web are far too loud

for _id, _t in {"body.height": {"petite": 156, "tiny": 150}, "wrinkles.amount": {"light": -.3, "few": -.3, "slight": -.2, "fine": -.2, "faint": -.3, "some": .2, "moderate": .1, "medium": .1, "deep": .6, "heavy": .8, "lots": .7, "many": .7}}.items():
    WORDS[_id] = _t | WORDS.get(_id, {})
