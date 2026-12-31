"""Understands what people and AIs type without having read anything.

registry.resolve asks `meaning(key, value)` about every key that is not a control id. It is either one control in another
spelling ("noseWidth", "width of the nose", "eyebrow thickness") or a macro: a plain-word key that sets several controls
({"hair": "long wavy blond"}, {"weight": "80 kg"}, {"clothes": ["white t-shirt", "blue jeans"]}). Every guess is written to the notes, and a
control that is named exactly always wins over a macro. The vocabulary lies in hm/lexicon.py.

    @macro("weight", ...)            the function gets (value, values) and returns {control: value}
    find("red dress", "clothes")     search in everything that can be chosen
    describe_to_spec("tall old fisherman, grey beard")   a whole person in words
"""
from __future__ import annotations

import dataclasses
import difflib
import functools
import math
import re
import zlib

from . import lexicon as lx
from . import animals, aside, details, dressed, hear, origins, parts, registry, remarks, roles, sayings
from .registry import _key, _norm, _stem

ALIASES = lx.ALIASES
_SPLIT = re.compile(r"\s*(?:[,;+&\n]|/(?!\d)|\band\b|\bwith\b|\bbut\b)\s*")


# ---------------------------------------------------------------- numbers in words
def number(t, unit=""):
    """The first number in a text (with the unit removed), or None."""
    if isinstance(t, bool) or t is None:
        return None
    if isinstance(t, (int, float)):
        return float(t)
    m = re.search(r"-?\d+(?:[.,]\d+)?", str(t))
    return float(m.group(0).replace(",", ".")) if m else None


_TENS = {"teen": 15, "teens": 15, "twenties": 20, "thirties": 30, "forties": 40, "fourties": 40, "fifties": 50, "sixties": 60, "seventies": 70, "eighties": 80, "nineties": 90, "twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ONES = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9}
_AGES = {"child": 18, "kid": 18, "teen": 18, "teenager": 18, "teenage": 18, "adolescent": 18, "youth": 19, "very young": 19, "young": 22, "young adult": 23, "youthful": 24, "twenty something": 25, "thirty something": 35, "adult": 32, "grown up": 34, "mature": 45, "middle aged": 50, "middle age": 50, "midlife": 48, "older": 62, "senior": 68, "aging": 60, "ageing": 60,
         "aged": 70, "old": 72, "retired": 68, "veteran": 48, "elder": 74, "elderly": 80, "very old": 86, "ancient": 93, "centenarian": 95}


def _spell_ages(text):
    """"a sixty-year-old woman", "a man of 45", "an octogenarian" -> with digits and "years old", as the rest of this file reads them."""
    tens = "|".join(x for x in _TENS if x.endswith("ty"))
    num = rf"(?:(?:{tens})(?:[- ](?:{'|'.join(_ONES)}))?|eighteen|nineteen)"

    def digits(m):
        w = m.group(1).lower().replace("-", " ").split()
        n = {"eighteen": 18, "nineteen": 19}.get(w[0]) or _TENS[w[0]] + (_ONES[w[1]] if len(w) > 1 else 0)
        return f"{m.group(0)[:m.start(1) - m.start(0)]}{n:.0f} years old"

    text = re.sub(rf"(?i)\b({num})[- ]?(?:years?|yrs?)(?:[- ]?olds?)?\b", digits, text)
    text = re.sub(rf"(?i)\b(?:aged?|is) (?:of )?({num})\b", digits, text)
    text = re.sub(r"(?i)\b(quadra|quinqua|sexa|septua|octo|nona|cente)(?:genarian|narian)s?\b", lambda m: f"{dict(quadra=45, quinqua=55, sexa=65, septua=75, octo=85, nona=92, cente=95)[m.group(1).lower()]} years old", text)
    return re.sub(r"(?i)\b(man|woman|person|guy|lady|gentleman|male|female|fellow|[a-z]+(?:er|or|ist|ian|king|queen|cop|cook|chef|nurse|monk|nun)) of (?:about |around |some )?(1[89]|[2-9]\d)\b(?! ?(?:cm|kg|%|[a-z]+s\b))", r"\1, \2 years old,", text)


@functools.lru_cache(maxsize=None)
def _photo(id):
    """True for a garment with a colour photograph of its own: only there a print can be part of the cloth. All others are plain until they get a pattern."""
    from .outfit import library

    return "pattern" in str(sorted(library.item(id).info)) or any(library.ITEMS.joinpath(id).glob("*color*"))


@functools.lru_cache(maxsize=None)
def _two_parts(id):
    """True for a garment on which a second colour shows"""
    from .outfit import library

    info = library.item(id).info
    return max(len(info.get("regions", ())), len(info.get("colors", ())) if "mask" in (info.get("maps") or {}) else 0) > 1


def _bare_ages(text):
    """"woman 30", "man, 50, grey hair", "Tom (45)": a bare number from 18 to 99 next to the person is the age, and "35-40" is something in between"""
    text = re.sub(r"(?i)(\b(?:man|woman|guy|lady|gentleman|male|female|aged?|between|ages|about|around),? ?\(?)?\b(1[89]|[2-9]\d) ?(?:-|\u2013|to|and|or) ?(1[89]|[2-9]\d)\b(?! ?(?:cm|kg|kilos?|%|pounds?|lbs?))( ?(?:years?|yrs?|yo)\b(?:[ -]old)?)?", lambda m: f"{'' if re.match('(?i)between|age|about|around', m.group(1) or '') else m.group(1) or ''}{(int(m.group(2)) + int(m.group(3))) // 2} years old" if (m.group(1) or m.group(4)) and 0 < int(m.group(3)) - int(m.group(2)) < 16 else m.group(0), text)
    text = re.sub(r"(?i)\b(?!(?:ages?|number|group|crew|team|class|size|height|weight|bmi|distance|speed|set|pack|total|waist|chest|hips?|count|level|out|each|all|one|any|most|some|temperature|summer|winter|spring|autumn|years?|day|night|bus|road|route|room|flat|house|shirt|jersey|model) )([a-z][a-z-]{2,}) of (1[89]|[2-9]\d)(?=\s*(?:$|[,.;:!?()]|(?:with|who|whose|in|and|from|wearing|has|having|is|at|on|but|called|named)\b))", r"\1, \2 years old", text)  # "a tired nurse of 44 with red hair"
    return re.sub(r"(?i)\b(man|woman|guy|lady|gentleman|male|female|girl|boy|lad)(,? ?\(?)(1[89]|[2-9]\d)\b(?![-\u2013]\d|\)?[ -]?(?:cm|kg|kilos?|%|pounds?|lbs?|years?|yrs?|yo|y/o|inch|feet|ft|[a-z]+s\b|[.'\u2019\"/]\d))", r"\1\2\3 years old", text)


def _centuries(text):
    """"a 300 year old vampire": (text without it, 300). How old somebody is says nothing about how old an elf looks."""
    m = re.search(r"(?i)\b(?:an? )?((?:\d[\d,. ]*)?\d{3}|(?:(?:many|several|\w+) )?(?:hundreds?|thousands?|centur(?:y|ies)|millenni(?:a|um))(?: of)?)[- ]*(?:years?|yrs?)?[- ]?old\b", text)
    return (text[:m.start()] + " " + text[m.end():], m.group(1)) if m else (text, None)


def _just_yes(value, itself):
    """{"beard": "yes"}, {"beard": "beard"}, "a man with a beard" say that it is there and no more: True. Everything else comes back as it was."""
    if isinstance(value, str) and re.fullmatch(rf"(?:(?:yes|yeah|true|on|some|any|a|an|the|his|her|their|with|has|have|one|normal|regular|ordinary|default|natural|visible|present|{itself})(?: |$))+", _norm(value)):
        return True
    return value


def age_in_words(t):
    """'mid 40s' -> 45, 'early thirties' -> 32, '60 years old' -> 60, 'elderly' -> 80, or None"""
    n = _norm(t)
    n = re.sub(r"\b(in|his|her|their|the|about|around|approximately|roughly|circa|age|years?|old man|old woman|of|year)\b", " ", n) if not n.startswith(("old", "very old")) else n
    n = " ".join(n.split())
    m = re.search(r"\b(\d{1,3})\s*(?:to|or)?\s*(\d{2})?\b(?!s\b)", n)
    if m and not re.search(r"\d0 ?s\b", n):
        a = float(m.group(1))
        return (a + float(m.group(2))) / 2 if m.group(2) and float(m.group(2)) > a else a
    base = None
    m = re.search(r"\b(\d)0 ?s\b", n)
    if m:
        base = int(m.group(1)) * 10
    else:
        w = n.split()
        for i, x in enumerate(w):
            if x in _TENS:
                if x.endswith("ty") and "something" not in w:
                    return float(_TENS[x] + (_ONES.get(w[i + 1], 0) if i + 1 < len(w) else 0))
                base = _TENS[x]
    if base:
        return float(max(18, base + (2 if "early" in n else 8 if "late" in n else 5)))
    n = n.replace(" old", "").strip() if n not in ("old", "very old") else n
    for k in (n, _norm(t)):
        if k in _AGES:
            return float(_AGES[k])
    return None


_OPEN = {"", "none", "random", "randomised", "randomized", "any", "anything", "whatever", "default", "auto", "automatic", "unspecified", "not specified", "not set", "unknown", "undefined", "null", "nil", "n a", "na", "tbd", "todo", "surprise me", "your choice", "you choose", "up to you", "does not matter", "doesn t matter", "yes", "true", "on", "no", "false", "normal", "standard", "x"}


def _says_nothing(value, *own):
    """Whether a value leaves the choice to us: null, "", [], {}, true, "random", "default", or only the name of the thing itself."""
    if value is None or isinstance(value, bool) or isinstance(value, (list, tuple, dict)) and not value:
        return True
    return isinstance(value, str) and (_norm(value) in _OPEN or _norm(value) in {_norm(str(o).split(".")[-1]) for o in own})


# ---------------------------------------------------------------- macros
@dataclasses.dataclass(frozen=True)
class Macro:
    name: str
    fn: object
    rank: int  # later ranks win: who the person is, then build, then single features, then measurements
    doc: str
    example: object
    sets: tuple = ()
    dicts: bool = False  # takes {...} as it is

    def run(self, key, value, vals, notes, relative=False):
        V = Values(vals, notes, key, relative)
        steps = {}
        if isinstance(value, str) and _norm(value) in ("remove", "removed", "off", "take off", "gone", "delete", "deleted", "take away", "lose"):
            value = "none"
        if isinstance(value, str) and _norm(value) in ("same", "unchanged", "keep", "as before", "as is", "no change"):
            notes.add("info", key, f"{key} stays as it is.")
            return {}
        if isinstance(value, str):  # cheeks "red from the cold"
            value = re.sub(r"(?i)\b(from|because of|due to) (the |too much |all the )?(cold|wind|heat|sun|alcohol|drinking|crying|work|age|years|stress|fear|anger|fighting)\b[^,.;]*", "", value).strip(" ,;") or value
        if relative and isinstance(value, str):
            steps, value = step(self.name, value, V)
        before = len(notes)
        try:
            out = (self.fn(value, V) or {}) if str(value).strip() or not steps else {}
        except (TypeError, ValueError, AttributeError, KeyError, IndexError):  # a list or an object where a word is expected
            out = V.fail(f"{key} cannot be read from {_short(value)}. {self.doc}, for example {self.example!r}.")
        if not out and any(m["level"] == "error" for m in notes[before:]) and _says_nothing(value, key, self.name):  # "eyes": null, "species": "none", "hair": "random"
            del notes[before:]
            V.told = True
        out = steps | out
        if out and not V.told:
            notes.add("info", key, f"{_short(value)} became {_list(out)}.")
        return out


class Values(dict):
    """The present value of every control, handed to a macro. `say` explains, `fail` tells the caller what to do instead."""

    def __init__(self, vals, notes, key, relative=False):
        super().__init__(vals)
        self.notes, self.key, self.relative, self.told = notes, key, relative, False

    male = property(lambda s: s["identity.sex"] > .5)

    def pair(self, x):
        """(women, men) values become one, following the sex of the person."""
        return x if not isinstance(x, tuple) else round(x[0] + (x[1] - x[0]) * self["identity.sex"], 3) if isinstance(x[0], (int, float)) else x[int(self.male)]

    def say(self, text, level="info"):
        self.notes.add(level, self.key, text)
        self.told = self.told or level == "info"

    def fail(self, text):
        self.notes.add("error", self.key, text)
        self.told = True
        return {}


MACROS: dict[str, Macro] = {}


def macro(*names, rank=5, doc="", example=None, sets=(), dicts=False):
    def deco(fn):
        m = Macro(names[0], fn, rank, doc, example, tuple(sets), dicts)
        for n in names:
            MACROS.setdefault(_key(n), m)
        return fn

    return deco


def _short(v):
    s = v if isinstance(v, str) else str(v)
    return "'" + (s if len(s) < 70 else s[:67] + "...") + "'"


def _list(out):
    P = registry.params()
    t = [f"{k}={v if not isinstance(v, float) else round(v, 2)}" for k, v in out.items() if k in P and (v != 0 or not k.startswith("identity.") or k == "identity.sex")]  # "european=0" says nothing
    return ", ".join(t[:9]) + (f" and {len(t) - 9} more" if len(t) > 9 else "")


_SHAPE_KEY = re.compile(r"^(.*?)\s*(?:shape|type|form|style|look|description|size|appearance|feature|structure)?$")


@functools.lru_cache(maxsize=1)
def _part_words():
    return {_key(w): p for p, (_, ws, _) in lx.PARTS.items() for w in ws.split(",")}


@functools.lru_cache(maxsize=1)
def _slot_words():
    return {_ck(w): s for w, s in lx.SLOT_WORDS.items()}


_EXACTLY = {_key(k): v for k, v in {  # with a number, these mean one slider and not the whole part
    "biceps": "arms.biceps", "triceps": "arms.triceps", "forearms": "arms.forearm_size", "calves": "legs.calf_size", "thighs": "legs.thigh_size", "jawline": "jaw.definition", "pecs": "chest.pecs", "abs": "belly.abs",
    "brow line": "brow_ridge.size", "fingers": "hands.finger_length", "six pack": "belly.abs", "traps": "neck.traps", "lats": "back.lats"}.items()}


def meaning(key, value):
    """What a key that is not a control id stands for: ("control", id), ("words", Macro) or (None, None)."""
    parts = str(key).split(".")
    for i in range(len(parts)):
        t = _key(" ".join(parts[i:]))
        if not t:
            continue
        if t in _EXACTLY and isinstance(value, (int, float)) and _EXACTLY[t] in registry.params():
            return "control", _EXACTLY[t]
        m = MACROS.get(t)
        if m is None and (t.endswith((" cm", " kg", " lb", " in", " inch")) and t.rsplit(" ", 1)[0] in MACROS):
            m = MACROS[t.rsplit(" ", 1)[0]]
        if m is None:
            q = _SHAPE_KEY.match(t).group(1)
            part = _part_words().get(t) or (_part_words().get(q) if isinstance(value, (str, list, tuple, dict)) else None)
            if part and not (i == 0 and len(parts) == 1 and t in ("top", "bottom")):
                m = _part_macro(part)
        if m is None and t.split()[-1] in ("horn", "horns", "tail", "wing", "wings", "antler", "antlers", "hooves"):  # grown on, when the fantasy controls are there
            own = next((f"{a}.{b}" for a in (t.split()[-1], t.split()[-1] + "s") for b in ("style", "type", "kind", "design", "shape") if f"{a}.{b}" in registry.params()), None)
            if own:
                return "control", own
        if m is None and _ck(t) in _slot_words() and not isinstance(value, (int, float)) or m is None and _ck(t) in _slot_words() and isinstance(value, bool):
            m = _GARMENT
        if m is not None:
            return "words", m
        pid = registry.locate(".".join(parts[i:])) if i == 0 or "." not in str(key) else registry.locate(parts[i] if i == len(parts) - 1 else ".".join(parts[i:]))
        if pid and i and _key(parts[-1]) in _VAGUE and not _same_part(parts[0], pid):
            pid = None
        if pid:
            return "control", pid
    return None, None


_VAGUE = frozenset("length size width height depth color thickness shape type amount volume density texture angle curve design finish pattern fit style position tilt opening strength".split())


def _same_part(first, pid):
    """May 'first.length' mean this control? Only inside the same part of the body, or when `first` is just a box such as "appearance"."""
    f = str(first).strip().lower()
    part = _part_words().get(_key(f))
    heads = {f, _key(f).replace(" ", "_")} | (set(lx.PARTS[part][2]) if part else set())
    return pid.split(".")[0] in heads or not (part or any(k.startswith(f + ".") for k in registry.params()))


def keeps(key, value):
    """Should {key: {...}} stay together because a macro reads the whole object? Otherwise it is read as nested control names."""
    t = _key(str(key).replace(".", " "))
    m = MACROS.get(t) or MACROS.get(_key(str(key).split(".")[-1]))
    if m is not None and m.dicts:
        return True
    return _ck(str(key).split(".")[-1]) in _slot_words() and any(_key(k) in ("item", "type", "name", "kind", "garment", "description", "style") for k in value) and str(key).split(".")[-1] + ".item" not in registry.params()


def _nested(params, V):
    """Resolve other plain words inside a macro: only what changes comes back."""
    new, n = registry.resolve({"params": params, "seed": getattr(V.notes, "seed", 0), "_inside": True}, base=dict(V))
    if getattr(n, "from_role", None):
        V.notes.from_role = n.from_role
    if not hasattr(V.notes, "described"):  # what the user spoke of, before a role adds its own hair and mood
        V.notes.described = frozenset(getattr(V.notes, "spoken", ()))
    V.notes.spoken = frozenset(getattr(V.notes, "spoken", ())) | frozenset(getattr(n, "spoken", ()))
    V.notes.given = frozenset(getattr(V.notes, "given", ())) | frozenset(k for k in getattr(n, "given", ()) if k.split(".")[0] in ("hair", "beard", "eyes", "nose", "lips", "mouth", "teeth", "freckles", "makeup", "expression", "face", "jaw", "cheeks", "cheekbones", "chin"))
    V.notes.heard = f"{getattr(V.notes, 'heard', '')} {getattr(n, 'heard', '')}".strip()
    for m in n:
        if m["level"] != "info":
            V.notes.append(m)
    said = getattr(n, "asked", set()) | set(getattr(n, "given", ()))  # a 0 or "none" that was said counts too: a bear has no wolf's muzzle
    return {k: x for k, x in new.items() if x != V[k] or k in said}


def expand(table):
    """{"a|b": x} -> {"a": x, "b": x}, keys normalised"""
    return {_norm(k): v for ks, v in table.items() for k in ks.split("|")}


SHAPES = {p: expand(t) for p, t in lx.SHAPES.items()}
BUILDS = expand(lx.BUILDS)
_FORCE = {1.0: 1.45, .9: 1.3, .8: 1.15, .7: 1.0, .6: .85, .5: .75, .45: .65, .3: .45, .25: .4, .2: .3}


def _scaled(controls, k, V):
    P = registry.params()
    out = {}
    for c, x in controls.items():
        x = V.pair(x)
        p = P.get(c)
        if p is None:
            continue
        if k is not None and isinstance(x, (int, float)) and not isinstance(x, bool) and p.kind == "slider":
            x = p.default + (x - p.default) * _FORCE.get(k, 1.0)
        out[c] = x
    return out


def shape_words(part, text, V):
    """'very wide, slightly hooked' about a nose -> ({control: value}, words that were not understood)"""
    table, own = SHAPES[part], set(_part_words())
    out, left = {}, []
    for chunk in _SPLIT.split(str(text)):
        said = _norm(chunk)
        for key, hit in table.items():  # a jaw with a "double chin", eyes with "crow's feet": the name of another part belongs to the phrase
            if " " in key and key in said and own & {_stem(x) for x in key.split()} and re.search(rf"\b{key}\b", said):
                out |= _scaled(hit, None, V)
                said = re.sub(rf"\b{key}\b", " ", said)
        w = [x for x in said.split() if _stem(x) not in own and x not in ("shape", "shaped", "looking", "a", "an", "the", "of", "type", "size", "sized", "kind", "set", "s", "like", "forearm", "forearms", "finger", "fingers", "from", "break", "by", "with", "shouldered", "well") or x == "set" and "set" in chunk]
        i, k = 0, None
        while i < len(w):
            for n in range(min(4, len(w) - i), 0, -1):
                t = " ".join(w[i:i + n])
                if t in registry.AMOUNTS:
                    k = registry.AMOUNTS[t]
                    i += n
                    break
                kind = _shape_option(part, t)
                if kind and f"{part}.shape" not in out:  # one of the ready-made types: "aquiline"
                    out[f"{part}.shape"] = kind
                    if k is not None:
                        out[f"{part}.shape_amount"] = round(min(_FORCE.get(k, 1.0), 1.4), 2)
                    i, k = i + n, None
                    break
                hit = table.get(t) or table.get(t + " shaped") or table.get(t[:-2] if t.endswith("ly") else t)
                if hit is not None:
                    out |= _scaled(hit, k, V)
                    i, k = i + n, None
                    break
            else:
                hit = _by_slider(part, w[i], .7 if k is None else k)
                if hit:
                    out |= hit
                else:
                    left.append(w[i])
                i, k = i + 1, None
    return out, left


_PLAIN = frozenset("natural full thin wide small narrow broad long round flat straight strong weak large big tiny short high low".split())


def _shape_option(part, t):
    """The ready-made type of a part with this name (nose.shape, eyes.shape ...). Plain sizes stay with the sliders, which can be combined."""
    p = registry.params().get(f"{part}.shape")
    if p is None or p.kind != "choice" or t in _PLAIN and part != "face":
        return None
    own = set(_part_words()) | {"shaped", "set"}
    for e in _choice_entries(p.id):
        if e.id != "natural" and t in (_norm(e.id.replace("_", " ")), " ".join(w for w in _norm(e.label).split() if w not in own)):
            return e.id
    return None


def _by_slider(part, word, k):
    """A word that is not in the table: look for a slider of this part whose ends are described with it."""
    P = registry.params()
    main, _, heads = lx.PARTS[part]
    if word in _SMALL_WORDS:
        return None
    for p in P.values():
        if p.kind == "slider" and p.id.split(".")[0] in heads:
            for text, end in ((p.plus, p.max), (p.minus, p.min)):
                if text and word in _plain_ends(text):
                    return {p.id: p.default + k * (end - p.default)}
    if word in _COUNTS:  # "few teeth" are not small teeth
        return None
    if word in registry.UP:
        return {main: k * P[main].max}
    if word in registry.DOWN:
        return {main: P[main].min * k}
    return None


@functools.lru_cache(maxsize=None)
def _part_macro(part):
    main, words_, heads = lx.PARTS[part]
    P = registry.params()

    def fn(value, V):
        if isinstance(value, dict):
            return _nested({f"{part}.{k}": x for k, x in value.items()}, V)
        if isinstance(value, bool):
            if part == "sideburns":
                return {main: .8 if value else -1}
            return {} if value else {k: x for k, x in {"brows": {"brows.style": "none"}, "lashes": {"lashes.style": "none"}, "ears": {}}.get(part, {}).items()}
        t = " ".join(map(str, value)) if isinstance(value, (list, tuple)) and all(isinstance(x, str) for x in value) else value
        if isinstance(value, (list, tuple)):
            t = ", ".join(map(str, value))
        x = number(t) if not isinstance(t, str) or re.fullmatch(r"\s*[-+]?[\d.,]+\s*(%|cm|in|inch|inches|mm|m|\")?\s*", str(t)) else None
        if x is not None:
            if part in MEASURES and x > 15 and "%" not in str(t):
                return _measure({part: t}, V)
            return {main: float(x) if abs(x) <= 3 else t}
        if part in ("nose", "ears", "lips", "brows") and isinstance(t, str) and re.search(r"\bpierc(?:ed|ings?)\b", t.lower()):
            rest = re.sub(r"(?i)\b(?:with|and|a|has)?\s*pierc(?:ed|ings?)\b", " ", t).strip(" ,")
            return {"earrings.item": "earrings_studs"} | (fn(rest, V) if rest else {}) if part == "ears" else {"piercing.item": "piercing_nose_ring" if part == "nose" else "piercing_face_set"} | (fn(rest, V) if rest else {})
        if part == "back" and isinstance(t, str) and _norm(t) in ("none", "nothing", "no", "empty", "off", "bare"):  # nothing worn on the back
            return {"back.item": "none"}
        if part == "back" and _ck_any(t):  # "back": "backpack"
            return _garment_macro(t, V)
        if V.relative and registry._compares(registry._strength(_norm(t))[1], P[main]):
            return {main: t}
        out = {}
        if V.relative:
            out, t = _part_steps(part, t, V)
            if not t:
                return out
        if part in ("brows", "lashes"):
            colour, t = _hair_colour(t)
            if colour:
                out |= {f"{part}.{k}": x for k, x in colour.items()}
        if part == "lips":
            c, rest = _colours(t)
            if c and _norm(c[0][0]) not in ("nude", "rose", "peach"):
                out |= {"lipstick.color": c[0][1], "lipstick.amount": .8}
                t = rest
        if part == "face" and re.search(r"\bpaint(?:ed)?\b", str(t).lower()):
            return _facepaint(t, V)
        if part == "face":  # "heart-shaped with high cheekbones"
            pw, keep = _part_words(), []
            for piece in re.split(r"[,;]|\bwith\b|\band\b", str(t)):
                if {pw.get(_stem(x)) for x in _norm(piece).split()} - {None, "face"}:
                    got, bad = _any_part(piece, V)
                    out |= got
                    keep += [" ".join(bad)] if bad else []
                elif piece.strip():
                    keep.append(piece)
            t = ", ".join(keep)
            if not t:
                return out
        got, left = shape_words(part, t, V)
        out |= got
        if left:  # face "soot covered", mouth "singing"
            more, rest = _condition(" ".join(left))
            if more:
                out |= more
                left = rest
        if left and not out:
            words_known = [k for k in SHAPES[part] if " " not in k][:14]
            return V.fail(f"'{value}' is not a known {part} shape. Words that work: {', '.join(words_known)}. Or use sliders such as {', '.join([p.id for p in P.values() if p.id.split('.')[0] in heads][:6])}.")
        if left:
            V.notes.add("warning", V.key, f"Did not understand '{' '.join(left)}'.")
        return out

    ids = tuple(dict.fromkeys(c for t in SHAPES[part].values() for c in t))
    return Macro(part, fn, 5, f"The {part} in words", next(iter(SHAPES[part])), (main, *[i for i in ids if i.split('.')[0] in heads and i != main]))


def fit_slider(pid, v, vals, notes):
    """{"chin.shape": "cleft"}: a word that belongs to another slider of the same part. Returns {control: value} or None."""
    t = str(v).strip().lower()
    if not re.search(r"[a-z]{3}", t) or t in ("max", "maximum", "min", "minimum", "none", "off", "false", "true", "zero", "without", "absent", "gone", "clear", "auto", "automatic", "default", "full"):
        return None
    c = registry.named_color(t) if registry._word_value(registry.params()[pid], t, vals[pid]) is None else None
    if c:  # {"eyes.glow": "red"}, {"hair.streaks": "blue"}: the colour of something that has an amount
        from . import needs

        own = next((d for ds, main, _ in needs.rules() if main == pid for d in ds if registry.params()[d].kind == "color"), None)
        if own:
            notes.add("info", pid, f"{_short(v)} became {own}={c}.")
            return {own: c, pid: max(vals[pid], .8 if pid != "eyes.glow" else 1.4)}
    head = pid.split(".")[0]
    part = head if head in lx.PARTS else next((p for p, (_, _, heads) in lx.PARTS.items() if head in heads), None)
    if part is None or number(t) is not None or registry._word_value(registry.params()[pid], t, vals[pid]) is not None:
        return None
    out, left = shape_words(part, v, Values(vals, notes, pid))
    if out and not left:
        notes.add("info", pid, f"{_short(v)} became {_list(out)}.")
        return out
    return None


def fit_color(pid, v, vals, notes):
    """{"skin.color": "dark"}, {"beard.color": "salt and pepper"}: words for a colour that are not the name of one. Returns {control: value} or None."""
    if _norm(v) in ("", "auto", "none", "natural", "default", "automatic"):
        return None
    try:
        registry.parse_color(v)
        return None
    except (TypeError, ValueError):
        pass
    head = pid.split(".")[0]
    V = Values(vals, notes, pid)
    if pid == "skin.color":
        got = _skin(v, V)
    elif head in ("hair", "beard", "brows", "lashes"):
        c, _ = _hair_colour(v)
        got = {pid: c.get("dye_color") or _dye(c.get("color"))} if c else {}
        got = {k: x for k, x in got.items() if x}
    else:
        c, _ = _colours(v)
        got = {pid: c[0][1]} if c else {}
    if not got:
        return None
    if not V.told:
        notes.add("info", pid, f"{_short(v)} became {_list(got)}.")
    got.setdefault(pid, vals[pid])
    return got


# ---------------------------------------------------------------- who the person is
@macro("ethnicity", "race", "ancestry", "origin", "nationality", "heritage", "ethnic background", "descent", "ethnic group", "ethnic", "ethnicities", "racial background", "race ethnicity", "background ethnicity", "genes", "country", "identity ethnicity",
       rank=2, dicts=True, doc="Ancestry in words or shares; mixes work", example="half japanese, half irish", sets=tuple(sorted({k for w in lx.ANCESTRY.values() for k in w})))
def _ancestry(value, V):
    if isinstance(value, dict):
        out = {}
        for k, x in value.items():
            w = _ancestry_of(k)
            x = number(x) if not isinstance(x, bool) else float(x)
            if w is None:
                V.fail(f"'{k}' is not a known ancestry. Use for example african, asian, european, middle eastern, south asian, latin, japanese, mexican.")
                continue
            for c, y in w.items():
                out[c] = out.get(c, 0) + y * (x if x is not None else 1)
        return _shares(out)
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    value = animals.tidy(value)
    t = _norm(value)
    sp = [k for k in _species_words() if k in t and re.search(rf"\b{k}s?\b", t)]
    if sp and not any(re.search(rf"\b{k}\b", t) for k in ("human",)):
        return _species(value, V)
    parts, rest = ancestry_words(str(value))
    if not parts and (land := origins.placed(f"a person from {str(value).strip()}")[1]) and land != "west":  # {"nationality": "Senegal"}
        parts, rest = ancestry_words(land)
    if not parts:
        return V.fail(f"'{value}' is not a known ancestry. Use for example african, east asian, european, middle eastern, south asian, latin, japanese, half black half white, or set the identity.* sliders.")
    return _shares(parts)


def names_a_being(value):
    """Whether "elf", "half orc", ["dwarf"] is meant: not a people of this world."""
    t = _norm(value if isinstance(value, str) else " ".join(map(str, value)) if isinstance(value, (list, tuple)) else "")
    t = _norm(animals.tidy(t))
    return any(k in t and re.search(rf"\b{k}s?\b", t) for k in _species_words())


def _shares(out):
    P = registry.params()
    s = sum(out.values()) or 1
    return {k: 0.0 for k in P if P[k].group == "Ancestry"} | {k: round(x / s, 3) for k, x in out.items()}


def _ancestry_of(t):
    n = _norm(t)
    n = re.sub(r"^(identity|ancestry) ", "", re.sub(r" (ancestry|descent|origin|heritage|people|ethnicity|race)$", "", n))
    return lx.ANCESTRY.get(n) or lx.ANCESTRY.get(n.rstrip("s"))


def ancestry_words(text):
    """'half black half white', '70% asian and some european' -> ({control: share}, the text without those words)"""
    n = re.sub(r"(\d)\s*%", r"\1 percent", str(text).lower())
    n = re.sub(r"(?<!\d)1\s*/\s*2", "half", n)
    n = re.sub(r"(?<!\d)1\s*/\s*4", "quarter", n)
    n = re.sub(r"(?<!\d)3\s*/\s*4", "mostly", n)
    w = _norm(n).split()
    found, used, i = [], set(), 0
    share, at = None, []
    names = {"half": .5, "quarter": .25, "third": .33, "mostly": .75, "mainly": .75, "predominantly": .75, "primarily": .75, "part": .3, "partly": .3, "partially": .3, "some": .25, "hint": .15, "bit": .15, "touch": .15}
    while i < len(w):
        for k in range(min(4, len(w) - i), 0, -1):
            t = " ".join(w[i:i + k])
            a = lx.ANCESTRY.get(t) or (lx.ANCESTRY.get(t[:-1]) if t.endswith("s") else None)
            if a is not None:
                found.append((share, a))
                used |= set(range(i, i + k)) | set(at)
                i, share, at = i + k, None, []
                break
        else:
            if w[i] in names:
                share, at = names[w[i]], [i]
            elif w[i].replace(".", "").isdigit() and i + 1 < len(w) and w[i + 1] == "percent":
                share, at = float(w[i]) / 100, [i, i + 1]
                i += 1
            i += 1
    if not found:
        return {}, text
    free = [a for s, a in found if s is None]
    taken = sum(s for s, _ in found if s is not None)
    out = {}
    for s, a in found:
        q = s if s is not None else max(1 - taken, .2) / len(free)
        t = sum(a.values())
        for c, x in a.items():
            out[c] = out.get(c, 0) + q * x / t
    if not free and taken < .7:  # "quarter chinese" and nothing else: the rest stays open
        for c in ("identity.european", "identity.african", "identity.latin"):
            out[c] = out.get(c, 0) + (1 - taken) / 3
    return out, " ".join(x for i, x in enumerate(w) if i not in used)


@functools.lru_cache(maxsize=1)
def _peoples():
    """{word: id} of the peoples and beings the fantasy controls can make: 'kitsune' -> foxfolk. Empty without them."""
    p, out = registry.params().get("fantasy.race"), {}
    for c in p.choices if p is not None else ():
        for w in (c[0], c[1], *(c[2] if len(c) > 2 else ())) if c[0] != "none" else ():
            out.setdefault(_norm(w), c[0])
    return out


@functools.lru_cache(maxsize=1)
def _species_words():
    return sorted({_norm(k) for k in lx.SPECIES} | set(_peoples()), key=len, reverse=True)


@macro("species", "fantasy race", "creature", "creature type", "being", rank=1, doc="Elf, orc, vampire, zombie, android ...", example="orc", sets=("ears.pointed", "teeth.fangs", "teeth.tusks", "skin.color"))
def _species(value, V):
    value, tint = animals.dye(animals.tidy(value if isinstance(value, str) else " ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)))
    if tint:  # "species": "green orc"
        out = _species(value, V)
        return out | animals.colour(tint, dict(V) | out, getattr(V.notes, "seed", 0))
    n = _norm(value)
    k = next((k for k in _species_words() if k in n and re.search(rf"\b{k}s?\b", n)), None)
    if n not in _species_words() and not {"occupation", "clothes"} & set(getattr(V.notes, "spoken", ())):  # "elf ranger", "human wizard", "witch"
        who = roles.find(re.sub(rf"\b{k}s?\b", " ", n) if k else n)[0]
        if who.role:
            by = _species(k, V) if k else {}
            return by | _as_role(who.role, who.era, Values(dict(V) | by, V.notes, V.key))
    own = next((d for s, d in lx.SPECIES.items() if _norm(s) == k), {})
    if _peoples() and "species" not in own:  # a siren, a succubus and a gargoyle have more to them than the name of their people
        if k in _peoples() and k not in lx.BEINGS:
            return {"fantasy.race": _peoples()[k]}
        if k == "half elf":
            return {"fantasy.race": "elf", "fantasy.strength": .5}
        if k == "human":
            return {"fantasy.race": "none"}
        e = best(n, _choice_entries("fantasy.race"), .5) if k is None else None  # "fallen angel" has an entry of its own in the lexicon
        if e:
            return {"fantasy.race": e.id}
    if k is None:
        known = sorted(set(_peoples().values())) or list(lx.SPECIES)[:22]
        return V.fail(f"'{value}' is not a known species. Known: {', '.join(x.replace('_', ' ') for x in known)}. Or set ears.pointed, teeth.fangs, teeth.tusks, skin.color.")
    if k == "mermaid":
        V.notes.add("warning", V.key, "There is no fish tail: a mermaid gets the make-up and the hair, and keeps her legs.")
    d = dict(lx.SPECIES[next(s for s in lx.SPECIES if _norm(s) == k)])
    if d.get("note"):  # what this being lacks
        V.notes.add("warning", V.key, d["note"])
    d.pop("note", None)
    d |= {True: d.pop("m", None), False: d.pop("f", None)}[bool(V.male)] or {}  # the mane of a lion, the antlers of a stag
    V.notes.being_look = d.pop("outfit.look", None)  # worn when neither a role nor clothes are named
    race = _peoples().get(d.pop("species", None))  # only the name of the people: what follows from it is settled at the end, so a skeleton can still be a king
    out = _nested(d, V)
    return ({"fantasy.race": race} if race else {}) | {i: V[i] for i in d if i in registry.params() and i not in out} | out  # also what is plain: a rabbit girl has no cat's tail, a nymph no wings


@macro("being color", "creature color", "fur color", "fur colour", "scale color", "scales color", "shell color", "chitin color", "plumage color", "pelt color", "robot color", rank=1.5, doc="The colour of a being: its skin, coat, scales or shell, and the tail, ears and crest that go with them", example="dark green", sets=("skin.color", "fantasy.skin_color", "cyber.color"))
def _being_color(value, V):
    out = animals.colour(value, V, getattr(V.notes, "seed", 0), dyed=V.relative)
    return out or V.fail(f"'{value}' is not a colour that is known here. Say for example dark green, white, golden, or give '#rrggbb'.")


@macro("era", "setting", "time period", "period", "epoch", "century", "decade", "genre", "world", "theme", "universe", "game setting", "game genre", "time", rank=2.4, doc="The time or world somebody lives in: everything a role wears follows it", example="medieval", sets=("outfit.look",))
def _era(value, V):
    k = roles.find(f"{value} setting")[0].era or roles.era_in(f" {value} ")[0]
    if k is None:
        V.notes.add("warning", V.key, f"'{value}' is not a time or world with clothes of its own. Known: {', '.join(d['names'][0] for d in roles.eras().values() if d['names'])}.")
        V.told = True
        return {}
    V.notes.era = k
    if "occupation" in getattr(V.notes, "spoken", ()) or "outfit.look" in _taken(V):
        V.told = True
        return {}
    look = roles.era_look(k, V.male, getattr(V.notes, "seed", 0))
    if look:
        V.notes.from_role = look
    return {"outfit.look": look} if look else {}


def _taken(V):
    """Everything this very call has set already: a role never touches it"""
    return set(getattr(V.notes, "given", ())) | set(getattr(V.notes, "asked", ()))


def _as_role(role, era, V, person=True, wear=True):
    """What is typical of a role, without anything that was asked for"""
    P, said, seed = registry.params(), _taken(V), getattr(V.notes, "seed", 0)
    race = V.get("fantasy.race", "none")
    out = {}
    if person:
        origin = [k for k in ("identity.african", "identity.asian", "identity.european", "identity.middle_eastern", "identity.south_asian", "identity.latin") if k in P]
        t = roles.person(role, era, V.male, seed, race, V["identity.age"] if "identity.age" in said else None, V["identity.african"] / max(sum(max(V[k], 0) for k in origin), 1e-6))
        if said & set(origin):
            t.pop("ethnicity", None)
        if "scars" in t:
            t["scars"] = f"scar {t['scars']}"
        out |= _nested(t, V)
        if race != "none":  # a people knows better than a job how its hair, beard and body look
            from .fantasy import races

            by = races.defaults(dict(V), seed)
            out = {k: x for k, x in out.items() if k not in by or k == "identity.age"}
            if by.get("hair.style") == "bald":
                out = {k: x for k, x in out.items() if k.split(".")[0] not in ("hair", "beard", "makeup", "lipstick", "eyeliner", "eyeshadow", "scar", "scars", "bodyhair")}
        if "mood" in t and "expression.strength" not in out and out.get("expression.mood", "neutral") != "neutral":
            out["expression.strength"] = .6  # a mood that belongs to the face, not a grimace
    look = roles.look(role, era, V.male, seed, race) if wear else None
    if look:
        out["outfit.look"] = look
        V.notes.from_role = V.notes.role_look = look
    return {k: x for k, x in out.items() if k not in said}


@macro("occupation", "job", "role", "profession", "class", "character class", "career", "archetype", "character type", "work", rank=2.5, dicts=True, doc="A job or type of person, with a time if you like: a whole outfit, a typical age, build, hair and mood. Everything you name yourself wins", example="medieval tavern keeper", sets=("outfit.look", "identity.age"))
def _role(value, V):
    wear = True
    if isinstance(value, dict):
        wear, value = value.get("wear", True), value.get("role") or value.get("name") or value.get("type") or ", ".join(str(x) for k, x in value.items() if isinstance(x, str))
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    who, left = roles.find(str(value).replace("_", " "))
    if who.era:
        V.notes.era = who.era  # "a medieval lady": elegant clothes are a gown then
    if who.role:
        out = _as_role(who.role, who.era or getattr(V.notes, "era", None), V, person=not V.relative, wear=wear)
        left = " ".join(w for w in _norm(left).split() if w not in _SKIP and w not in _PEOPLE)
        if left and not V.relative:  # "grizzled veteran", "muscular"
            from .api import HumanoidError

            try:
                d = describe_to_spec(left, whole=False)
                more = {k: x for k, x in d["params"].items() if k not in ("identity.sex", "role", "era")}
                out |= {k: x for k, x in _nested(more, Values(dict(V) | out, V.notes, V.key)).items() if k not in _taken(V)}
                V.notes.extend(m for m in d["_notes"] if m["level"] != "info")
            except HumanoidError:
                V.notes.add("warning", V.key, f"Not understood: {left}.")
        return out
    n = _norm(value)
    out = {}
    r = role_in(n)
    if r:
        sex, traits = lx.ROLES[r]
        out |= _nested({k: x for k, x in traits.items() if k != "wear"}, V)
    if wear:
        look = best(n, entries("outfits"), .75)
        if look:
            out["outfit.look"] = look.id
        elif r:
            W = Values(dict(V) | out, registry.Notes(), V.key)
            got = _clothes(lx.ROLES[r][1].get("wear", ""), W, quiet=True)
            out |= got
            if not got:
                V.notes.add("warning", V.key, f"The wardrobe has no complete outfit for '{value}'. Look for pieces with find(\"{value}\", kind=\"clothes\").")
    if not out and not r:
        return V.fail(f"'{value}' is not a role with a look of its own. Describe the clothes instead, for example \"clothes\": [\"work shirt\", \"jeans\"].")
    return out


def role_in(n):
    """The longest known role in a text, or None"""
    w = " " + " ".join(_stem(x) for x in _norm(n).split()) + " "
    hit = [r for r in lx.ROLES if f" {_key(r)} " in w]
    return max(hit, key=len) if hit else None


@macro("build", "body type", "physique", "body shape", "figure", "body", "frame", "somatotype", "body build", "bodytype", "body figure", "silhouette", "stature and build", rank=3, doc="Body type in words", example="athletic", sets=("body.bmi", "body.muscle", "shoulders.width", "waist.width", "hips.width", "belly.size"))
def _build(value, V):
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    x = number(value) if not isinstance(value, str) or re.fullmatch(r"\s*[-+]?[\d.]+\s*%?\s*", value) else None
    if x is not None:
        return {"body.bmi": 23 + 12 * min(max(x if abs(x) <= 2 else x / 100, -.6), 1)}
    out, left = build_words(value, V)
    if not out:
        return V.fail(f"'{value}' is not a known build. Words that work: slim, skinny, athletic, muscular, stocky, burly, curvy, chubby, heavy, dad bod, average. Or set body.bmi and body.muscle.")
    if left:
        more, left = _any_part(" ".join(left), V)
        out |= more
    if left:
        V.notes.add("warning", V.key, f"Did not understand '{' '.join(left)}'.")
    return out


def build_words(text, V):
    out, left, k = {}, [], None
    w = [x for x in _norm(text).split() if x not in ("a", "an", "the", "body", "build", "frame", "type", "physique", "figure", "built", "of", "and", "but", "with", "yet")]
    i = 0
    seen = []
    while i < len(w):
        for n in range(min(3, len(w) - i), 0, -1):
            t = " ".join(w[i:i + n])
            if t in BUILDS:
                got = _scaled(BUILDS[t], k, V)
                for c, x in got.items():  # "lean but muscular": weight in the middle, everything else adds up
                    out[c] = (out[c] + x) / 2 if c == "body.bmi" and c in out else max(out[c], x, key=abs) if c in out and isinstance(x, (int, float)) else x
                seen.append(t)
                i, k = i + n, None
                break
            if t in registry.AMOUNTS:
                k = registry.AMOUNTS[t]
                i += n
                break
        else:
            left.append(w[i])
            i, k = i + 1, None
    return out, left


@macro("weight", "body weight", "mass", "weight kg", "weight lb", "body mass", "weighs", "weight in kg", "weight in lb", "kg", "lb", rank=6, doc="Weight in kg or lb (turned into body.bmi through the height), or a word", example="80 kg", sets=("body.bmi",))
def _weight(value, V):
    t = str(value).strip().lower()
    if V.relative and re.fullmatch(r"[+-]=?\s*[\d.]+\s*(kg|lbs?|pounds)?", t):
        x = number(t) * (.4536 if re.search("lb|pound", t) else 1)
        return {"body.bmi": V["body.bmi"] + x / (_height(V) / 100) ** 2}
    x = number(value)
    if x is None:
        w = registry.WORDS["body.bmi"].get(_norm(t))
        if w is not None:
            return {"body.bmi": w}
        out, left = build_words(t, V)
        return out or ({"body.bmi": t} if V.relative else V.fail(f"'{value}' is not a weight. Use kilograms (80), \"180 lb\" or a word such as slim, heavy."))
    h = _height(V) / 100
    if abs(x) <= 2 and not re.search("kg|lb|pound|stone", t):  # a slider value
        return {"body.bmi": 23 + (14 if x > 0 else 6.5) * x}
    pounds = bool(re.search(r"lb|pound", t + " " + _norm(V.key)))
    if "stone" in t or re.fullmatch(r"[\d.]+\s*st", t):
        kg = x * 6.35
    elif pounds:
        kg = x * .4536
    else:
        kg = x
        if not re.search("kg|kilo", t + _norm(V.key)) and x / h**2 > 43 and x * .4536 / h**2 > 16:
            kg = x * .4536
            V.say(f"{x:g} was read as pounds, because {x:g} kg is very heavy for {h * 100:.0f} cm. Write \"{x:g} kg\" if you mean kilograms.")
    bmi = _bmi_for(kg, V)
    V.say(f"{kg:.0f} kg at {h * 100:.0f} cm became body.bmi={bmi:.1f}.")
    return {"body.bmi": round(bmi, 2)}


def _height(V):
    h = V["body.height"]
    return min(max(h, 140), 215) if h > 100 else 163.5 * (1 - V["identity.sex"]) + 176.5 * V["identity.sex"]


def _bmi_for(kg, V):
    return kg / (_height(V) / 100) ** 2


@macro("body fat", "bodyfat", "body fat percentage", "fat percentage", "bf", "fat percent", rank=6, doc="Body fat in percent", example="15%", sets=("body.bmi", "body.muscle"))
def _bodyfat(value, V):
    x = number(value)
    if x is None:
        return {"body.bmi": value}
    x = x * 100 if 0 < x <= 1 else x
    d = x - (26 - 8 * V["identity.sex"])
    return {"body.bmi": 23 + .42 * d, "body.muscle": min(max(-.035 * d, -.5), .9)}


MEASURES = {"chest": "chest", "bust": "chest", "waist": "waist", "hips": "hips", "hip": "hips", "neck": "neck", "thigh": "thigh", "calf": "calf", "biceps": "biceps", "arms": "biceps", "wrist": "wrist", "ankle": "ankle", "head": "head", "forearm": "forearm", "knee": "knee", "legs": "inseam", "inseam": "inseam", "shoulders": "shoulders"}


@macro("measurements", "body measurements", "tape measurements", "bust waist hips", "bwh", "circumferences", "measures", "sizes", rank=8, dicts=True, doc="Tape measurements in cm, the body is fitted to them", example={"chest": 102, "waist": 84}, sets=("chest.width", "waist.width", "hips.width"))
def _measure(value, V):
    if isinstance(value, str):
        n = re.findall(r"\d+(?:\.\d+)?", value)
        if len(n) != 3:
            return V.fail("Measurements are an object such as {\"chest\": 102, \"waist\": 84, \"hips\": 98} in centimetres, or \"90-60-90\".")
        value = dict(zip(("chest", "waist", "hips"), n))
    goal = {}
    for k, x in value.items():
        c = _key(re.sub(r"(circumference|girth|size|cm|width|_)", " ", str(k).lower()))
        c = MEASURES.get(c) or MEASURES.get(c + "s") or c
        y = number(x)
        if y is None:
            continue
        if re.search(r"in\b|inch|\"", str(x) + " " + str(k).lower().replace("_", " ")) or (c in ("chest", "waist", "hips") and 20 <= y < 56):
            V.say(f"{k} {y:g} was read as inches: {y * 2.54:.0f} cm.")
            y *= 2.54
        goal[c] = y
    if "height" in goal:
        V.update(_nested({"height": f"{goal['height']} cm"}, V))
    from . import measure

    fit = getattr(measure, "fit", None)
    if fit is None:
        return V.fail("Fitting a body to tape measurements is not available. Use body.bmi, chest.width, waist.width and hips.width, and read the result with describe().")
    try:
        r = fit(dict(V), goal)
    except (TypeError, ValueError, KeyError) as e:
        return V.fail(f"Could not fit the measurements: {e}")
    out, note = (r[0], r[1:]) if isinstance(r, tuple) else (r, ())
    out = out.get("params", out) if isinstance(out, dict) else {}
    out = {k: x for k, x in out.items() if k in V and x != V[k]}
    V.say(f"The body was fitted to {', '.join(f'{k} {x:.0f} cm' for k, x in goal.items())}: {_list(out)}." + (f" {note[0]}" if note and isinstance(note[0], str) else ""))
    return out


# ---------------------------------------------------------------- colours in words
_NOT_COLOURS = {"natural", "denim", "clay", "straw", "ash", "smoke", "honey", "hazel", "skin", "flesh", "army", "military", "camo", "snow", "moss", "almond", "brick", "steel", "brass", "pearl", "blood", "hunter", "slate", "pine", "petrol", "royal", "ivory " if False else "", "wheat", "coffee"}


_HUES = {"red": 0, "orange": 28, "brown": 25, "yellow": 50, "green": 120, "blue": 220, "purple": 280, "pink": 340, "white": None, "black": None, "gray": None, "grey": None}


def _same_hue(c, word):
    import colorsys

    h, s, v = colorsys.rgb_to_hsv(*(int(c.lstrip("#")[i:i + 2], 16) / 255 for i in (0, 2, 4)))
    if _HUES[word] is None:
        return s < .22 and (v > .8 if word == "white" else v < .3 if word == "black" else .15 < v < .85)
    d = abs(h * 360 - _HUES[word]) % 360
    return s > .12 and min(d, 360 - d) < (55 if word in ("green", "blue") else 38)


# words that are a colour only on clothes ("a honey dress"), and what they are called in full
_ON_CLOTHES = {"honey": "honey gold", "petrol": "petrol blue", "slate": "slate gray", "pearl": "pearl white", "blush": "powder pink", "stone": "stone beige", "heather": "heather gray", "berry": "berry red", "grape": "grape purple", "strawberry": "strawberry red", "ash": "ash gray", "smoke": "smoke gray",
               "moss": "moss green", "brick": "brick red", "pine": "pine green", "wheat": "wheat beige", "coffee": "coffee brown", "clay": "clay brown", "blood": "blood red", "royal": "royal blue"}
_GARB = (r"(?:dress|gown|skirt|miniskirt|blouse|top|crop top|shirt|t-?shirt|tee|sweater|jumper|pullover|cardigan|hoodie|sweatshirt|turtleneck|tank|jacket|coat|overcoat|blazer|trench ?coat|parka|raincoat|suit|tuxedo|jumpsuit|overalls|dungarees|trousers|pants|jeans|shorts|leggings|chinos|tights|stockings|socks|scarf|shawl|"
         r"gloves|hat|beanie|cap|beret|tie|bow ?tie|vest|waistcoat|swimsuit|bikini|robe|bathrobe|tunic|polo|sari|kimono|apron|corset|cape|cloak|poncho|shoes|boots|heels|pumps|sneakers|trainers|loafers|sandals|flats|slippers|handbag|bag|belt|sash|headscarf|hijab|veil|uniform|outfit|clothes|clothing|tracksuit)")
_AS_HUE = re.compile(rf"(?i)\b({'|'.join(_ON_CLOTHES)})(?:(?:[- ]colou?red|[- ]toned)(?=\s+[a-z])|(?=\s+(?:(?!and\b|with\b|in\b|on\b|or\b|hair|eyes?\b|skin\b|prints?\b|pattern|shaped|buttons?\b|studs?\b|tree|wash|giant|stain|soak|splat|spat|smear|cover|drip|drench|trimmed|lined|gr[ae]y\b|white\b|pink\b|blue\b|green\b|red\b|brown\b|gold\b|beige\b|purple\b|blond|wedding\b)[a-z-]+\s+){{0,2}}?{_GARB}\b))")


def _as_hue(text):
    text = re.sub(r"(?i)\bblush[- ]pink\b(?! (?:lips|lipstick|cheeks|make))", "powder pink", re.sub(r"(?i)\bfire[- ]engine red\b", "flame red", text))
    return _AS_HUE.sub(lambda m: _ON_CLOTHES[m.group(1).lower()], text)


def _colours(text, extra=()):
    """'dark green and white striped' -> ([("dark green", "#1a4320"), ("white", "#f4f3f0")], "striped")"""
    s = _as_hue(str(text))
    out = []
    for h in re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", s):
        out.append((h, registry.parse_color(h)))
        s = s.replace(h, " ")
    w = _norm(s).split()
    keep, i = [], 0
    while i < len(w):
        for n in (3, 2, 1):
            t = " ".join(w[i:i + n])
            if len(w) - i < n or (n == 1 and (t in _NOT_COLOURS or t in registry.SHADES)) or w[i + n - 1] in registry.SHADES or w[i + n - 1] in ("knit", "wash"):
                continue
            if n > 1 and w[i] not in registry.SHADES and t not in registry.NAMED and t not in registry.MORE and t.replace(" ", "") not in registry.CSS:
                continue
            c = registry.named_color(t.replace("gray", "grey"))
            if c:
                out.append((t.replace("gray", "grey"), c))
                i += n
                if i < len(w) and w[i] in _HUES and t.split()[-1] not in _HUES and _same_hue(c, w[i]):
                    out[-1] = (f"{out[-1][0]} {w[i]}", c)  # mustard yellow, forest green
                    i += 1
                break
        else:
            keep.append(w[i])
            i += 1
    return out, " ".join(x for j, x in enumerate(keep) if not (x == "and" and (j == 0 or j == len(keep) - 1 or keep[j - 1] == "and")))


def _phrases(text, table):
    """Longest phrases of `table` in a text -> ([(phrase, value)], what is left)"""
    w = _norm(text).split()
    out, keep, i = [], [], 0
    while i < len(w):
        for n in range(min(6, len(w) - i), 0, -1):
            t = " ".join(w[i:i + n])
            if t in table:
                out.append((t, table[t]))
                i += n
                break
        else:
            keep.append(w[i])
            i += 1
    return out, " ".join(keep)


HAIR_COLORS = {_norm(k): v for k, v in lx.HAIR_COLORS.items()}


def _hair_colour(text):
    """'dark blond' -> ({"color": "dark_blond"}, rest); any other colour becomes a dye. Used for hair, brows, lashes and beard."""
    hexes = re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", str(text))
    if hexes:
        return {"color": "custom", "dye_color": registry.parse_color(hexes[0])}, re.sub(r"#[0-9a-fA-F]{3,6}\b", " ", str(text))
    got, rest = _phrases(text, HAIR_COLORS)
    got = [g for g in got if g[0] not in ("ash", "light", "dark", "fair") or not rest.strip()]
    if got:
        return {"color": got[0][1]}, rest if len(got) == 1 else rest + " " + " ".join(g[0] for g in got[1:])
    c, rest = _colours(text)
    if c:
        return {"color": "custom", "dye_color": c[0][1]}, rest
    return {}, text


# ---------------------------------------------------------------- hair and beard
def _vivid(text, V):
    """"neon hair", "dyed hair", "brightly coloured hair": some loud colour, always the same for the same person"""
    m = re.search(r"\b(?:neon|vivid|dyed|brightly colou?red|bright colou?red|unnatural(?:ly colou?red)?)\b", text)
    if not m or _hair_colour(text.replace(m.group(0), " "))[0]:
        return text
    return text.replace(m.group(0), ("neon pink", "neon blue", "neon green", "neon purple", "bright orange")[zlib.crc32(f"{getattr(V.notes, 'seed', 0)}/vivid".encode()) % 5], 1)


_UNDER_HAT = re.compile(r"(?i),?\s*\b(?:(?:half |partly |mostly |all |neatly |just )*(?:hidden|tucked|covered|stuffed|peeking|poking|sticking|flowing|spilling|falling|coming|visible|worn|held|kept|tied)(?: up| back| out| down| away)* )?(?:from )?(?:under(?:neath)?|beneath|below|by|with|and|in|into) (?P<hat>(?:(?:an?|the|his|her|their) )?(?:(?!and\b|with\b|hair\b)[a-z-]+ ){0,4}?(?:beanie|cap|hat|headband|head band|bandana|bandanna|beret|headscarf|head scarf|turban|hood|helmet|fedora|tricorn|flower ?crown|(?:hair ?)?ribbons?|hair ?bows?|bows?|scrunchies?|hair ?flower|hijab|sweatband|visor|cowboy hat|tiara|crown|circlet))\b")


@macro("hair", "hairstyle", "haircut", "hair style", "hair cut", "hairdo", "head hair", "hair description", "hair type and color", rank=5, doc="Length, texture, colour, style and condition in one phrase", example="long wavy blond",
       sets=("hair.style", "hair.color", "hair.length", "hair.texture", "hair.curl", "hair.volume", "hair.messiness", "hair.grey"))
def _hair(value, V):
    value = _just_yes(value, "hair|head of hair|haired")
    if isinstance(value, bool):
        return {} if value else {"hair.style": "bald"}
    x = number(value) if not isinstance(value, str) else None
    if x is not None:
        return {"hair.length": x if abs(x) <= 1 else x}
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    P = registry.params()
    if value in P["hair.style"].choice_ids:
        return {"hair.style": value}
    if not V.relative and (m := _UNDER_HAT.search(value)):  # {"hair": "long blond under a red beanie"}: the beanie is wanted as well
        worn_ = {k: x for k, x in (_clothes(re.sub(r"(?i)\b(?:hair ?)?(?:ribbons?|bows?|scrunchies?)$", "hairribbon", m.group("hat")), V, quiet=True) or {}).items() if k.startswith("hat.")}
        rest = (value[:m.start()] + " " + value[m.end():]).strip(" ,;")
        if worn_.get("hat.item", "none") not in ("none", "auto"):
            return worn_ | (_hair(rest, V) if re.search("[a-z]", rest.lower()) else {})
    t = _vivid(_norm(value), V)
    t = re.sub(r"\b(afro|dreadlocks|locs|braids|cornrows|mohawk|buzz ?cut|crew ?cut|twists|bantu knots)(?: hair)? (?:with )?(?:an? )?(?:side ?|middle ?|cent(?:er|re) ?|shaved in )?part(?:ing|ed)?\b", r"\1", t)
    out = {}
    m = re.search(r"\b(?:(?:with|and|add|adding|plus)\s+)?(?P<n>some|a bit of|a little|a touch of|touches of|hints of|flecks of|streaks of|(?:a )?few|lots of|much|more)\s+gr[ae]y(?:\s+(?:hairs?|strands?|streaks?|bits?|in it))?\b|\b(?:with|add|and)\s+gr[ae]y(?:\s+(?:hairs?|strands?|streaks?))?(?=$| (?!temples|sides|at|on))", t)
    t = re.sub(r"\btied (?:back|behind)\b", "ponytail", re.sub(r"\b(?:tied|pulled|put|pinned|piled) up\b|\bpinned back\b", "updo", t))
    two = re.search(r"\b(?:two ?toned?|split dyed?) (\w+) (?:and |half )?(\w+)\b", t)
    if two and _hair_colour(two.group(1))[0] and registry.named_color(two.group(2)):
        out |= {"hair.two_tone": True, "hair.second_color": registry.named_color(two.group(2))}
        t = t.replace(two.group(0), two.group(1))
    if m:  # "dark brown with some grey"
        out["hair.grey"] = "+0.35" if V.relative else .6 if m.group("n") in ("lots of", "much") else .2 if m.group("n") in ("a few", "few") else .35
        t = " ".join(t.replace(m.group(0), " ").split())
        if not t:
            return out
    whole = best(_hair_colour(t)[1], _choice_entries("hair.style"), .93) if len(t.split()) > 1 else None
    if whole and len(whole.title) > 1 and whole.title <= set(_tokens(t)):  # a "messy bun" is a style of its own, not a bun and a mess
        t = " ".join(x for x in t.split() if not set(_tokens(x)) & whole.title)
    else:
        whole = None
    m = re.search(r"\b(?:(?:with|and) )?((?:(?!with |and )\w+ ){0,2}\w+) (streak|streaks|highlight|highlights|tips|ends|roots|lowlights)\b", t)
    if m:  # with blue highlights
        c, _ = _hair_colour(m.group(1).replace("with", ""))
        col = c.get("dye_color") or _dye(c.get("color"))
        if col:
            what = m.group(2)
            t = t.replace(m.group(0), " ")
            words_left = _norm(m.group(1)).split()
            t += " " + " ".join(w for w in words_left if w not in _norm(" ".join([c.get("color", "").replace("_", " ")])).split() and registry.named_color(w) is None and w not in ("with", "light", "dark", "subtle"))
            out |= {"hair.ombre": .55, "hair.tip_color": col} if what in ("tips", "ends") else {"hair.root_length": .4, "hair.root_color": col, "hair.root_natural": False} if what == "roots" else {"hair.streaks": .4, "hair.streak_color": col}
    more, t = _phrases(t, {_norm(k): v for k, v in lx.HAIR_MORE.items()})
    for _, d in more:
        out |= d
    colour, t = _hair_colour(t)
    if not colour and (m := re.search(r"\b(dark|light|fair|black haired)\b", t)):  # "dark curly updo"
        colour, t = {"color": {"dark": "dark_brown", "light": "light_brown", "fair": "blond"}.get(m.group(1), "black")}, t.replace(m.group(0), " ")
    if colour.get("color") == "grey" and "hair.grey" in out:
        colour = {}
    out |= {f"hair.{k}": x for k, x in colour.items()}
    if "ombre" in t.split() or "balayage" in t.split():
        out |= {"hair.ombre": .6}
        t = re.sub(r"\b(ombre|balayage)\b", " ", t)
    w = [x for x in t.split() if x not in ("hair", "haired", "hairstyle", "haircut", "cut", "style", "styled", "a", "an", "the", "in", "of", "his", "her", "with", "natural", "naturally", "color", "colored", "dyed", "worn", "tied", "up" if "half" not in t else "", "back" if "slick" not in t and "swept" not in t and "comb" not in t and "pull" not in t else "", "pulled", "head", "and", "into", "on", "to", "at", "sides" if "shaved" not in t else "")]
    t = " ".join(w)
    who = int(V.male)
    names = {_norm(k): v for k, v in lx.HAIR_NAMES.items()}
    lengths, t2 = _phrases(t, lx.LENGTHS)
    textures, t2 = _phrases(t2, lx.TEXTURES)
    style = None
    if t:
        named, left = _phrases(t, names)
        label = best(t, _choice_entries("hair.style"), .8) if set(_norm(t2).split()) - registry.UP - registry.DOWN or named else None
        if label and (not named or label.score > .93 and label.title <= set(_tokens(t))):
            style, t2 = label.id, ""
            lengths, textures = lengths if _norm(label.label).find("long") < 0 and "short" not in _norm(label.label) else [], []
        elif named:
            n0 = max(named, key=lambda g: len(g[0]))
            style = n0[1][who]
            _, t2 = _phrases(t, names)
            lengths, t2 = _phrases(t2, lx.LENGTHS)
            textures, t2 = _phrases(t2, lx.TEXTURES)
            if {n[0] for n in named} & {"bangs", "fringe"} and len(named) > 1:
                n1 = next(n for n in named if n[0] not in ("bangs", "fringe"))
                style = n1[1][who]
                out["hair.fringe"] = "straight"
            if "undercut" in {n[0] for n in named} and len(named) > 1:
                style = next(n for n in named if n[0] != "undercut")[1][who]
                out["hair.fade"] = "undercut"
            if "fade" in {n[0] for n in named} and len(named) > 1:
                style = next(n for n in named if n[0] != "fade")[1][who]
                out["hair.fade"] = "mid"
    style = whole.id if whole else style
    long_, tex = lengths[0][1] if lengths else "", textures[0][1] if textures else ""
    if style:
        out["hair.style"] = style
        if long_ and style not in ("bald", "shaved"):
            out["hair.length"] = {"very short": -.7, "short": -.45, "chin": -.2, "medium": 0, "long": .45, "very long": .85}[long_]
        if tex:
            out["hair.texture"] = tex
    elif long_ or tex:
        f, m_, control = lx.HAIR_FIT[long_ or ("medium" if not V.male else "short")].get(tex) or lx.HAIR_FIT[long_ or "medium"][""]
        s = (f, m_)[who]
        out["hair.style"] = s
        if control:
            out["hair.texture"] = control
        elif tex == "curly" and s not in ("long_curly", "curly_fro", "tapered_curls"):
            out["hair.texture"] = tex
    left = [x for x in t2.split() if x not in ("long", "short", "bangs", "fringe", "two", "one", "other", "look", "temples", "please", "under", "hat", "beanie", "cap", "sides", "add", "some", "around", "neatly", "perfectly", "loosely", "hairline", "front", "over", "shoulder", "strands", "blunt", "treated") and x not in registry.AMOUNTS and x not in origins.FAMILY and x not in ("english", "british", "american", "spanish", "swedish", "european", "asian", "african")]
    if not out:
        e = ranked(str(value), _choice_entries("hair.style"))[:4]
        return V.fail(f"No hairstyle fits '{value}'. Closest: {', '.join(x.id for x in e) or 'bob, side_part'}. Search with find(\"...\", kind=\"hairstyles\").")
    if left:
        V.notes.add("warning", V.key, f"Hair: did not understand '{' '.join(left)}'.")
    return out


def _dye(color_id):
    """A colour for highlights and tips from the name of a hair colour."""
    if not color_id:
        return None
    return {"black": "#0c0a09", "dark_brown": "#2b1a10", "brown": "#4a2f1c", "chestnut": "#5a321c", "light_brown": "#7a5533", "auburn": "#6b2e1c", "red": "#8c3a1a", "ginger": "#b5561f", "strawberry": "#c98a5c", "dark_blond": "#8f6f45", "honey": "#b98a4a", "blond": "#c8a46a", "ash_blond": "#b5a07c", "light_blond": "#dcc592", "platinum": "#e6dcc4", "grey": "#8b8b8a", "silver": "#c0c2c4", "white": "#f0eeea",
            "cherry": "#7a1024", "bright_red": "#c0161c", "copper": "#a8552a", "pastel_blue": "#9cc4e4", "pastel_pink": "#efb3c4", "dyed_black": "#0b0b10"}.get(color_id) or registry.named_color(color_id.replace("_", " "))


@macro("beard", "facial hair", "mustache", "beard and mustache", "goatee", "stubble", "facial hair description", "beard mustache", rank=5, doc="Style, length and colour of the beard", example="short brown", sets=("beard.style", "beard.length", "beard.color", "beard.density"))
def _beard(value, V):
    own = _norm(V.key).split(".")[-1].split()[-1]
    value = _just_yes(value, "beard|bearded|facial hair|facial|" + own)
    if isinstance(value, bool) or value is None:
        return {"beard.style": {"mustache": "moustache", "goatee": "goatee", "stubble": "stubble"}.get(own, "full") if value else "none"}
    x = number(value) if not isinstance(value, str) else None
    if x is not None:
        x = x if x <= 1 else x / 100
        if own == "mustache":
            return {"beard.style": "moustache"} if x > 0 else {}
        if own == "stubble":
            return {"beard.style": "none" if x <= 0 else "shadow" if x < .25 else "stubble" if x < .65 else "heavy_stubble"}
        return {"beard.style": "none" if x <= 0 else "stubble" if x < .25 else "short" if x < .5 else "full" if x < .8 else "long"}
    if value in registry.params()["beard.style"].choice_ids:
        return {"beard.style": value}
    t = _norm(value)
    m = re.fullmatch(r"(?:a )?(?:bit of |little )?(light|faint|slight|soft|thin|heavy|thick|rough|long|short|dark|medium|some|yes)", t) if own == "stubble" else None
    if m:
        return {"beard.style": "heavy_stubble" if m.group(1) in ("heavy", "thick", "long", "rough") else "shadow" if m.group(1) in ("faint", "slight") else "stubble"}
    out = {}
    if own == "mustache":
        t = re.sub(r"\b(?:curled|curly|waxed|twirled|twisted)\b(?: (?:up|ends?|tips?))?", "handlebar", t)
        if "beard.style" in getattr(V.notes, "asked", ()) and V["beard.style"] in ("full", "short", "long", "viking", "wizard", "ducktail"):  # one style at a time: the beard keeps its shape
            return {"beard.moustache": .8, "beard.curl": .3} if "handlebar" in t else {"beard.moustache": .6}
    if re.search(r"\bsalt and pepper|graying\b", t):
        out["beard.grey"] = .5
        t = re.sub(r"\bsalt and pepper|graying\b", " ", t)
    t, some = re.subn(r"\b(?:with|and|going|turning|getting|streaked with|streaks of) (?:some |a (?:bit|touch|little) (?:of )?)?gray\b(?: (?:streaks?|hairs?|patches|strands))?", " ", t)
    if some:  # "black with some grey"
        out["beard.grey"] = .4
    colour, t = _hair_colour(t)
    out |= {f"beard.{k}": x for k, x in colour.items()}
    for w, d in (("matted", {"beard.messiness": .9, "beard.volume": .2}), ("tangled", {"beard.messiness": .8}), ("straggly", {"beard.messiness": .7, "beard.density": -.3}), ("messy", {"beard.messiness": .7}), ("unkempt", {"beard.messiness": .7}), ("scruffy", {"beard.messiness": .5}), ("bushy", {"beard.density": .5, "beard.volume": .4}), ("thick", {"beard.density": .5}), ("thin", {"beard.density": -.5}), ("sparse", {"beard.density": -.6}), ("curly", {"beard.curl": .6}), ("neat", {"beard.messiness": 0}), ("groomed", {"beard.messiness": 0}), ("trimmed", {"beard.messiness": .05})):
        if re.search(rf"\b{w}\b", t):
            out |= d
    t = " ".join(w for w in t.split() if w not in ("matted", "tangled", "straggly", "beard", "facial", "hair", "a", "an", "the", "with", "of", "and", "his", "in", "bearded"))
    table = {_norm(k): v for k, v in lx.BEARDS.items()}
    got, left = _phrases(t, table)
    if len(got) > 1:
        got = [g for g in got if g[0] not in ("trimmed", "neat", "groomed", "well groomed", "tidy")] or got
    e = best(t, _choice_entries("beard.style"), .85) if t else None
    if "mustache" in _norm(value) and not e and got:
        e2 = [g for g in got if g[1] in ("moustache", "chevron", "handlebar", "pencil", "horseshoe", "walrus", "fu_manchu")]
        got = e2 or got
        if any(g[1] in ("long", "full") for g in got) and not e2:
            got = [("mustache", "moustache")]
    if e:
        out["beard.style"] = e.id
    elif got:
        s = max(got, key=lambda g: (g[1] not in ("full", "short", "long"), len(g[0])))[1]
        if own == "mustache" and s in ("full", "short", "long"):
            s = {"full": "chevron", "short": "moustache", "long": "walrus"}[s]
        out["beard.style"] = s
        if "very long" in t:
            out["beard.length"] = .6
    elif out:
        out.setdefault("beard.style", {"mustache": "moustache", "goatee": "goatee", "stubble": "stubble"}.get(own, "full"))
    odd = [w for w in left.split() if w not in _BEARD_WORDS and number(w) is None] if t and not e and out else []
    if odd:
        V.notes.add("warning", V.key, f"Beard: did not understand '{' '.join(odd)}'.")
    if not out:
        return V.fail(f"No beard fits '{value}'. Styles: {', '.join(registry.params()['beard.style'].choice_ids[1:18])}.")
    return out


# ---------------------------------------------------------------- eyes, skin, smile
@macro("eyes", "eye", "eye description", "eye look", "eye color and shape", rank=5, doc="Colour and shape of the eyes", example="big green almond eyes", sets=("eyes.color", "eyes.size", "eyes.tilt", "eyes.spacing", "eyelids.hood"))
def _eyes(value, V):
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    x = number(value) if not isinstance(value, str) or re.fullmatch(r"\s*[-+]?[\d.]+\s*%?\s*", value) else None
    if x is not None:
        return {"eyes.size": value}
    out = {}
    if V.relative:
        value = re.sub(r"(?i)\b(green|blue|brown|gr[ea]y|r[e]d|black|yellow|purple|hazel|amber)(?:d?er|r)\b", r"\1", str(value))
        out, value = _part_steps("eyes", value, V)
        if not value:
            return out
    t = _norm(value)
    for k in ("dark circles", "kind", "gentle"):  # before "dark" is read as a colour
        if re.search(rf"\b{k}\b", t):
            out |= {c: x for c, x in SHAPES["eyes"][k].items() if c != "expression.mood" or c not in getattr(V.notes, "asked", ())}
            t = re.sub(rf"\b(?:with )?{k}(?: under(?: (?:his|her|the))?(?: eyes)?)?\b", " ", t)
            if not re.search(r"[a-z]{3}", re.sub(r"\b(?:eyes?|and|with|very|look|looking)\b", " ", t)):
                return out
    if re.search(r"\b(?:eye ?)?patch(?:ed)?\b", t):
        return _eyepatch(value, V)
    whole = re.search(r"\b(?:all|completely|fully|entirely|totally|solid) (black|white|red|yellow|blue|green|violet)\b|\b(black|red|yellow|blue|green) (?:sclera|eyeballs?)\b", t)
    if whole:  # no white left
        c = whole.group(1) or whole.group(2)
        iris = {"black": "near_black"}.get(c, c)
        return ({"eyes.color": iris} if iris in registry.params()["eyes.color"].choice_ids else {"eyes.color": "custom", "eyes.color_outer": registry.named_color(c)}) | {"eyes.sclera": {"red": "blood", "white": "porcelain"}.get(c, c)}
    m = re.search(r"\b(?:one|left)(?: eye)?(?: is)? (\w+(?: \w+)?)(?: eye)?(?: and)? (?:one|the other|right|another)(?: eye)?(?: is)? (\w+(?: \w+)?)", t)
    if m:
        a, b = (_eye_colour(m.group(i), V) for i in (1, 2))
        if a and b:
            return {"eyes.color": a.get("eyes.color"), "eyes.right_color": b.get("eyes.color")}
        dead = [bool(re.search(r"\b(?:milky|blind|cloudy|white|cataract|dead|glass|clouded|missing)\b", m.group(i))) for i in (1, 2)]
        if any(dead) and not all(dead) and (a or b):  # "one milky, one brown"
            return {"eyes.color": (a or b).get("eyes.color"), "eyes.blind": .8, "eyes.special_side": "left" if dead[0] else "right"}
    if "heterochromia" in t:
        c = [_eye_colour(p, V) for p in _SPLIT.split(t.replace("heterochromia", ","))]
        c = [x["eyes.color"] for x in c if x]
        return {"eyes.color": c[0] if c else "blue", "eyes.right_color": c[1] if len(c) > 1 else "brown" if not c or c[0] != "brown" else "green"}
    m = re.search(r"\b(?:(?:with|and) )?(?:an? )?(\w+) (?:flecks?|specks?|rings?|cent(?:er|re)s?|around the pupils?)\b(?: around the pupils?)?", t)
    if m and registry.named_color(m.group(1)):  # "hazel with gold flecks"
        out |= {"eyes.central": .5, "eyes.central_color": registry.named_color(m.group(1))}
        t = t.replace(m.group(0), " ")
    got = _eye_colour(t, V)
    glow = re.search(r"\b(glowing|luminous|glow)\b", t)
    if got:
        out |= {k: x for k, x in got.items() if k != "rest"}
        t = got["rest"]
    shapes, left = shape_words("eyes", t, V)
    out |= shapes
    if glow and got:
        c = registry.params()["eyes.color"]
        hexes = {"red": "#ff2a18", "crimson": "#ff1c1c", "blue": "#3a8bff", "electric_blue": "#3a9bff", "green": "#38ff5a", "neon_green": "#38ff5a", "yellow": "#ffd21e", "gold": "#ffb21e", "amber": "#ff9a1e", "orange": "#ff7a1a", "purple": "#a94bff", "violet": "#a94bff", "white": "#e8f2ff", "pink": "#ff5ab0"}
        out |= {"eyes.glow": 1.4, "eyes.glow_color": hexes.get(out.get("eyes.color"), out.get("eyes.color_outer", "#ffffff"))} if c else {}
    if {"bright", "piercing", "striking", "intense", "vivid", "sparkling", "brilliant"} & set(left):
        out.setdefault("eyes.brightness", .4)
    left = [w for w in left if w not in ("eye", "eyed", "iris", "color", "colored", "natural", "deep", "with", "and", "a", "sea", "ocean", "sky", "forest", "clear", "bright", "piercing", "striking", "intense", "vivid", "sparkling", "brilliant", "look", "looking", "looks", "beautiful", "pretty", "warm", "soft", "kind", "gentle", "expressive")]
    if not out:
        return V.fail(f"'{value}' is not a known eye colour or shape. Colours: blue, green, hazel, amber, brown, grey ... (find(\"\", kind=\"eye_colors\")). Shapes: almond, round, hooded, monolid, upturned, deep set.")
    if left:
        V.notes.add("warning", V.key, f"Eyes: did not understand '{' '.join(left)}'.")
    return out


_EYES = {"brown": "brown", "dark": "dark_brown", "black": "near_black", "blue": "blue", "green": "green", "gray": "grey", "steel gray": "blue_grey", "steel blue": "blue_grey", "gray blue": "blue_grey", "blue gray": "blue_grey", "gray green": "grey_green", "green gray": "grey_green", "hazel": "hazel", "hazel green": "hazel_green", "hazel brown": "hazel", "light blue": "light_blue", "pale blue": "ice_blue", "icy blue": "ice_blue", "ice blue": "ice_blue", "dark blue": "deep_blue",
         "deep blue": "deep_blue", "bright blue": "blue", "navy": "deep_blue", "sky blue": "light_blue", "sapphire": "deep_blue", "dark green": "deep_green", "bright green": "light_green", "emerald": "deep_green", "emerald green": "deep_green", "olive": "olive", "amber": "amber", "honey": "honey", "golden": "gold", "gold": "gold", "yellow": "yellow", "red": "red", "blood red": "crimson", "crimson": "crimson", "purple": "purple", "violet": "violet", "lavender": "lavender", "pink": "pink",
         "white": "white", "silver": "silver", "orange": "orange", "turquoise": "turquoise", "teal": "turquoise", "blue green": "blue_green", "green blue": "blue_green", "aqua": "turquoise", "light brown": "light_brown", "dark brown": "dark_brown", "deep brown": "dark_brown", "chestnut": "chestnut", "chocolate": "dark_brown", "copper": "copper", "neon green": "neon_green", "electric blue": "electric_blue", "light green": "light_green", "pale green": "light_green", "dark gray": "dark_grey", "light gray": "grey", "whiskey": "amber", "caramel": "honey", "warm brown": "chestnut", "medium brown": "brown"}


def _eye_colour(t, V):
    hexes = re.findall(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b", str(t))
    if hexes:
        return {"eyes.color": "custom", "eyes.color_outer": registry.parse_color(hexes[0]), "rest": ""}
    got, rest = _phrases(t, _EYES)
    ids = registry.params()["eyes.color"].choice_ids
    if got and got[0][1] in ids:
        return {"eyes.color": got[0][1], "rest": rest}
    c, rest = _colours(t)
    if c:
        return {"eyes.color": "custom", "eyes.color_outer": c[0][1], "rest": rest}
    return {}


_SKIN_L = (("porcelain", 82), ("fair", 77), ("light", 72), ("light_medium", 66), ("medium", 60), ("tan", 53), ("brown", 45), ("dark_brown", 37), ("deep", 29), ("ebony", 0))


_SUNNED = re.compile(r"(?i)\b(?:(lightly|slightly) |(deeply|very|well|heavily) )?(?:sun )?(?:tanned|bronzed|suntanned|sun ?kissed)\b")


@macro("skin", "skin tone", "skin color", "complexion", "skin type", "skin description", "skin shade", "skin condition", "tone", "skintone", "body color", rank=4, doc="Tone, condition and marks of the skin; any colour for creatures", example="pale with freckles", sets=("skin.tone", "skin.tone_shift", "skin.undertone", "skin.texture", "skin.oil", "skin.color"))
def _skin(value, V):
    if isinstance(value, (list, tuple)) and value and all(isinstance(x, (int, float)) for x in value):
        return _skin_hex(registry.parse_color(value), V)
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    x = number(value) if not isinstance(value, str) or re.fullmatch(r"\s*[-+]?[\d.]+\s*%?\s*", value) else None
    if x is not None:
        if 0 <= x <= 1:  # 0 light ... 1 dark
            L = 84 - 62 * x
            tone = next(t for t, lo in _SKIN_L if L >= lo)
            V.say(f"{value} was read as light (0) to dark (1): skin.tone={tone}.")
            return {"skin.tone": tone}
        return {"skin.tone_shift": value}
    P = registry.params()
    if value in P["skin.tone"].choice_ids:
        return {"skin.tone": value}
    m = re.search(r"#[0-9a-fA-F]{6}\b|#[0-9a-fA-F]{3}\b|rgba?\([^)]*\)", str(value))
    if m:
        return _skin_hex(registry.parse_color(m.group(0)), V)
    fitz = re.search(r"\b(?:fitzpatrick|type)\s*(vi|iv|v|iii|ii|i|[1-6])\b", str(value).lower())
    if fitz:
        k = {"i": 1, "ii": 2, "iii": 3, "iv": 4, "v": 5, "vi": 6}.get(fitz.group(1)) or int(fitz.group(1))
        return {"skin.tone": ("porcelain", "light", "light_medium", "tan", "dark_brown", "ebony")[k - 1]}
    t = re.sub(r"\b(skin|skinned|complexion|tone|toned|colored|color|hue)\b", " ", _norm(value))
    own, t = animals.skin(t, V)  # green on an orc is the green of something alive, white on a wolf the white of a coat
    if own and not t.strip():
        return own
    table = {_norm(k): v for k, v in lx.SKIN.items()}
    got, rest = _phrases(t, table)
    out = dict(own)
    for k, d in got:
        out |= {c: y for c, y in d.items() if not (c == "skin.tone" and "skin.tone" in out) and c not in own}
    if out.get("skin.tone") in ("tan", "brown", "light_medium") and (m := _SUNNED.search(re.sub(r"[-_]", " ", str(value)))):
        # tanned is somebody who was in the sun: an Irish farmer becomes no Indian by it, and an African one no lighter
        w = [V.get("identity." + k, 0) or 0 for k in ("european", "african", "asian", "south_asian", "latin", "middle_eastern")]
        k = (.32 if m.group(1) else .85 if m.group(2) else .55) * (1 - .7 * (w[1] + .4 * w[3]) / max(sum(w), 1e-6))
        out.pop("skin.tone")
        out |= {"skin.tone_shift": round(k, 2), "skin.sun": round(min(k + .1, .8), 2)}
    left = [w for w in rest.split() if w not in ("a", "with", "and", "very", "some", "bit", "slightly", "undertone", "lots", "of", "few", "the", "his", "her", "even", "healthy")]
    if left and "skin.tone" not in out:
        c, rest = _colours(" ".join(left))
        if c:
            out["skin.color"] = animals.living(" ".join(left)) if len(c) == 1 and animals.living(" ".join(left)) else c[0][1]  # blue as skin can be, not as paint
            if len(c) > 1:  # grey-green
                a, b = (registry.parse_color(x[1]).lstrip("#") for x in c[:2])
                out["skin.color"] = "#" + "".join(f"{(int(a[i:i + 2], 16) + int(b[i:i + 2], 16)) // 2:02x}" for i in (0, 2, 4))
            left = rest.split()
    if left:
        for w in list(left):
            pid = registry.locate(w)
            if pid and pid.split(".")[0] in ("marks", "wrinkles", "freckles", "moles", "scar", "scars", "skin", "blood", "bruise") and P[pid].kind == "slider":
                out[pid] = .5
                left.remove(w)
    if not out and not got:
        return V.fail(f"'{value}' is not a known skin tone. Tones: {', '.join(P['skin.tone'].choice_ids[1:])}; or a colour '#rrggbb'; or words such as pale, olive, freckled, weathered, oily.")
    if left:
        V.notes.add("warning", V.key, f"Skin: did not understand '{' '.join(left)}'.")
    return out


def _skin_hex(h, V):
    L, a, b = registry._lab(h)
    if a > 2 and b > 4 and b < 42 and a < 32 and 14 < L < 92 and abs(math.degrees(math.atan2(b, a)) - 55) < 28:
        tone = next(t for t, lo in _SKIN_L if L >= lo)
        V.say(f"{h} is a natural skin colour: used skin.tone={tone} so that blood, freckles and make-up stay right. Set skin.color={h} for exactly this colour.")
        return {"skin.tone": tone}
    return {"skin.color": h}


@macro("smile", "smiling", rank=6, doc="0 to 1", example=.4, sets=("expression.mouthSmileLeft", "expression.mouthSmileRight", "expression.mood"))
def _smile(value, V):
    if isinstance(value, str) and number(value) is None:
        return _mood(value + " smile", V)
    if isinstance(value, bool):
        return {"expression.mood": "happy"} if value else {}
    x = number(value)
    x = x if abs(x) <= 1 else x / 100
    return {"expression.mouthSmileLeft": max(x, 0), "expression.mouthSmileRight": max(x, 0)} if x >= 0 else {"expression.mouthFrownLeft": -x, "expression.mouthFrownRight": -x}


@macro("expression", "mood", "emotion", "facial expression", "face expression", "feeling", "emotional state", "attitude", "demeanor", "countenance", rank=5, doc="How the person looks at the moment", example="slight smile", sets=("expression.mood", "expression.strength"))
def _mood(value, V):
    P = registry.params()
    if value in P["expression.mood"].choice_ids:
        return {"expression.mood": value}
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    faces, plain = _phrases(_norm(value), {_norm(k): d for k, d in lx.FACES.items()})
    moods = lx.MOODS | lx.MOOD_WORDS
    if faces:  # "tongue out", "one eyebrow raised": single muscles, with or without a mood
        out = {c: x for _, d in faces for c, x in d.items()}
        mood, _ = _phrases(plain, _moods())
        return out | ({"expression.mood": mood[0][1]} if mood else {})
    k, n = registry._strength(_norm(value))
    n = re.sub(r"\b(expression|look|looking|face|mood|with|a|an|the|and)\b", " ", n)
    n = " ".join(n.split())
    got, rest = _phrases(n, moods)
    if not got:
        near = difflib.get_close_matches(n, moods, 1, .86)
        got = [(near[0], moods[near[0]])] if near else []
    if not got:
        return V.fail(f"'{value}' is not a known mood. Moods: {', '.join(P['expression.mood'].choice_ids)}. Single muscles: expression.jawOpen, expression.browInnerUp ...")
    worn_out = {"tired", "sleepy"}
    kinds = list(dict.fromkeys(g[1] for g in got))
    loud = [g for g in got if g[1] not in worn_out] or got
    mood = max(loud, key=lambda g: len(g[0]))
    out = {"expression.mood": mood[1]}
    if worn_out & set(kinds) and mood[1] not in worn_out:  # "tired and angry": the face shows the anger, the skin round the eyes the tiredness
        out |= {"marks.dark_circles": max(.5, V.get("marks.dark_circles", 0)), "under_eyes.bags": max(.35, V.get("under_eyes.bags", 0))}
        V.notes.add("info", V.key, f"One mood at a time: the face looks {mood[1]}, dark circles and bags under the eyes make it look tired as well.")
    elif len(others := [k_ for k_ in kinds if k_ != mood[1]]) and not V.told:
        V.notes.add("info", V.key, f"One mood at a time: '{mood[1]}' was taken, {', '.join(others)} left out. Mix with single muscles, for example expression.browInnerUp.")
    if k is not None and k != .7 or mood[0].startswith(("slight", "faint", "subtle", "small", "soft")):
        out["expression.strength"] = {1.0: 1.25, .9: 1.2, .8: 1.1, .3: .5, .25: .45, .2: .4, .45: .7}.get(k, .75)
    return out


@macro("pose", "stance", "body pose", "standing pose", "pose style", rank=5, doc="Pose for pictures; exports are always in the rest pose", example="arms crossed", sets=("pose.name",))
def _pose(value, V):
    P = registry.params()
    ids = P["pose.name"].choice_ids
    if value in ids:
        return {"pose.name": value}
    n = _norm(value)
    e = best(n, _choice_entries("pose.name"), .8)
    if e:
        return {"pose.name": e.id}
    got, _ = _phrases(re.sub(r"\b(pose|position|with|the)\b", " ", n), {_norm(k): v for k, v in lx.POSES.items()})
    got = [g for g in got if g[1] in ids]
    if got:
        return {"pose.name": max(got, key=lambda g: len(g[0]))[1]}
    return V.fail(f"There is no pose '{value}'. Poses: {', '.join(ids)}.")


def _both(name, doc, ids, **flat):
    @macro(name, *flat.get("also", ()), rank=6, doc=doc, example=True, sets=ids)
    def fn(value, V):
        x = number(value) if not isinstance(value, bool) else float(value)
        if x is None:
            x = {"no": 0.0, "none": 0.0, "false": 0.0, "slightly": .4, "half": .5}.get(_norm(value), 1.0)
        return {i: min(x if x <= 1 else x / 100, 1) for i in ids}


_both("eyes closed", "Close both eyes", ("expression.eyeBlinkLeft", "expression.eyeBlinkRight"), also=("closed eyes", "blink", "eye closed", "close eyes", "eyes shut", "blinking"))
_both("wink", "Close the left eye", ("expression.eyeBlinkLeft",), also=("winking",))
_both("squint", "Narrow both eyes", ("expression.eyeSquintLeft", "expression.eyeSquintRight"), also=("squinting", "eye squint"))
_both("raised eyebrows", "Lift both brows", ("expression.browOuterUpLeft", "expression.browOuterUpRight", "expression.browInnerUp"), also=("brow raise", "raise brows", "brows up", "raised brow"))
_both("frown", "Mouth corners and brows down", ("expression.mouthFrownLeft", "expression.mouthFrownRight", "expression.browDownLeft", "expression.browDownRight"), also=("frowning",))
_both("cheek puff", "Puffed cheeks", ("expression.cheekPuff",), also=("puffed cheeks",))


@macro("symmetry", "facial symmetry", "face symmetry", rank=5, doc="1 = perfectly symmetrical", example=.9, sets=("identity.asymmetry",))
def _symmetry(value, V):
    x = number(value) if not isinstance(value, bool) else float(value)
    if x is None:
        return {"identity.asymmetry": .2 if "asym" not in _norm(value) else 2.0}
    return {"identity.asymmetry": 2 * (1 - (x if x <= 1 else x / 100))}


@macro("femininity", "feminine", rank=0, doc="1 = female, 0 = male", example=.8, sets=("identity.sex",))
def _feminine(value, V):
    x = number(value) if not isinstance(value, bool) else float(value)
    return {"identity.sex": 1 - (x if x is not None and x <= 1 else (x or 100) / 100)}


@macro("teeth color", "tooth color", "teeth colour", rank=5, doc="White, yellow, gold ...", example="yellow", sets=("teeth.whiteness", "teeth.yellowing", "teeth.staining"))
def _teeth_colour(value, V):
    if number(value) is not None and not isinstance(value, str):
        return {"teeth.whiteness": value}
    out, left = shape_words("teeth", value, V)
    return out or V.fail(f"'{value}': use white, yellow, stained, rotten, gold or silver, or the sliders teeth.whiteness, teeth.yellowing, teeth.staining.")


@macro("chin size", rank=5, doc="Overall size of the chin", example=.4, sets=("chin.height", "chin.width", "chin.projection"))
def _chin(value, V):
    x = number(value)
    if x is None:
        out, _ = shape_words("chin", value, V)
        return out or V.fail(f"'{value}' is not a size. Use -1 to 1, or words: big, small, long, short, wide.")
    x = x if abs(x) <= 1 else x / 100
    return {"chin.height": .7 * x, "chin.width": .5 * x, "chin.projection": .5 * x}


# ---------------------------------------------------------------- marks on the skin
_SCAR = {"brow": "brow", "forehead": "forehead", "eye": "eye", "cheek": "cheek", "lip": "lip", "mouth": "lip", "nose": "nose", "chin": "chin", "jaw": "jaw", "face": "cheek", "burn": "burn", "burned": "burn", "burnt": "burn", "head": "forehead", "facial": "cheek", "temple": "brow"}


def _side(t):
    return "right" if re.search(r"\bright\b", t) else "left" if re.search(r"\bleft\b", t) else None


@macro("scars", "scar", "facial scars", "scarring", "facial scar", "face scars", "scarred", "face scar", "scratches", "scratch", "cuts", "gashes", "gash", "wounds", "wound", rank=5, dicts=True, doc="Where the scars are", example=["left cheek", "eyebrow"], sets=("scar.cheek", "scar.eye", "scar.brow", "scar.lip", "scar.nose", "scar.forehead", "scar.chin", "scar.jaw", "scar.burn", "scars.side"))
def _scars(value, V):
    fresh = {"scars.freshness": .8} if re.search(r"scratch|cut|gash|wound", _norm(V.key)) else {}
    if isinstance(value, bool) or value is None:
        return {"scar.cheek": .6, "scar.brow": .5} | fresh if value else {}
    x = number(value) if not isinstance(value, (str, dict, list, tuple)) else None
    if x is not None:
        return {"scar.cheek": x if x <= 1 else x / 100} if x > 0 else {}
    out = {}
    items = [value] if isinstance(value, dict) else _SPLIT.split(value) if isinstance(value, str) else list(value)
    if isinstance(value, dict) and not {"location", "place", "position", "where", "type", "side"} & {_key(k) for k in value}:
        return {f"scar.{_SCAR[_key(k)]}": (x if not isinstance(x, bool) else .6) for k, x in value.items() if _key(k) in _SCAR}
    for it in items:
        t = _norm(" ".join(f"{x}" for x in it.values()) if isinstance(it, dict) else it)
        if t in ("none", "no", ""):
            continue
        k = .9 if re.search(r"\b(big|large|deep|huge|long|severe|heavy|prominent|bad|nasty)\b", t) else .35 if re.search(r"\b(small|faint|thin|tiny|subtle|light|faded)\b", t) else .6
        w = [_stem(x) for x in t.split()]
        places = [_SCAR[x] for x in w if x in _SCAR] if "burn" not in _norm(V.key) else ["burn"]
        if "burn" in places:
            places = ["burn"]
        elif len(places) > 1:
            places = [p for p in dict.fromkeys(places) if p != "cheek" or "cheek" in w]
        if "eye" in places and "brow" in places:
            places = ["eye"]
        if not places:
            if re.search(r"\b(arms?|hands?|chest|back|legs?|body|shoulders?|neck|belly|torso|elbows?|knees?|forearms?|wrists?|fingers?|feet|foot|shins?|stomach|throat|knuckles?|ribs?|thighs?)\b", t):
                V.notes.add("warning", V.key, f"Scars can be placed on the face only (brow, eye, cheek, lip, nose, forehead, chin, jaw, burn), not '{it}'.")
                continue
            places = ["cheek", "brow"] if re.search(r"\b(many|multiple|several|lots|battle|some|yes|few|scar|across)\b", t) else ["cheek"]
        for p in places:
            out[f"scar.{p}"] = k
        s = _side(t)
        if s:
            out.setdefault("scars.side", s)
        if re.search(r"\b(fresh|bleeding|open|new)\b", t):
            out["scars.freshness"] = .8
        elif re.search(r"\b(old|faded|healed|pale|white|faint|subtle)\b", t):
            out.setdefault("scars.freshness", .15)
    return fresh | out if out else out


@macro("tattoos", "tattoo", "ink", "body art", "tattooed", rank=5, dicts=True, doc="Up to four tattoos: design and place", example=["dragon on the back", "skull on the left forearm"], sets=("tattoo1.design", "tattoo1.place", "tattoo2.design", "tattoo3.design", "tattoo4.design"))
def _tattoos(value, V):
    if value is None or value is False or value == [] or isinstance(value, str) and _norm(value) in ("none", "no", "no tattoos", "nothing", "remove", "removed", "remove all", "gone", "clear", "clean", "without", "0", "off", "delete"):
        return {f"tattoo{i}.design": "none" for i in (1, 2, 3, 4)}
    if isinstance(value, str) and re.fullmatch(r"(?:(?:many|lots|multiple|several|numerous|covered|heavy|heavily|extensive|everywhere|full body|all over|full of|of|in|them|different|body|inked) ?)+(?:tattoo(?:s|ed)?)?", _norm(value)) or isinstance(value, int) and not isinstance(value, bool) and value > 1:
        some = (("tribal", "upper_arm_left"), ("rose", "forearm_right"), ("skull", "chest"), ("compass", "neck_right"))[:value if isinstance(value, int) else 4]
        return {k: x for i, (d, p) in enumerate(some, 1) for k, x in ((f"tattoo{i}.design", d), (f"tattoo{i}.place", p))}
    plain_ = []
    items = [value] if isinstance(value, dict) else [x for x in re.split(r"[,;\n]|\band (?=[a-z]+ (?:tattoo|on))", value) if x.strip()] if isinstance(value, str) else ["tribal"] if value is True else list(value) if isinstance(value, (list, tuple)) else ["tribal"]
    P = registry.params()
    out, i = {}, 0
    used = set()
    for it in items:
        more = {}
        if isinstance(it, dict):
            d = {_key(k): x for k, x in it.items()}
            c = d.get("color")
            if c:
                try:
                    more["color"] = registry.parse_color(c)
                except ValueError:
                    pass
            if isinstance(d.get("size"), (int, float)):
                more["size"] = d["size"]
            it = " ".join(str(d[k]) for k in ("design", "type", "name", "style", "description", "motif", "place", "location", "position", "where", "side", "text") if d.get(k))
        t = _norm(it)
        if t in ("none", "no", ""):
            continue
        quote = re.search(r"[\"“']([^\"”']{1,40})[\"”']", str(it))
        both = re.search(r"\b(?:both|two|his|her|their)?\s*(forearms|upper arms|arms|hands|shoulders|legs|calves|thighs|biceps|sleeves)\b", t)
        two = bool(re.search(r"\bsleeves\b", t) and not _side(t) or re.search(r"\bsleeve\b", t) and re.search(r"\bboth\b", t))
        both = both or two
        spots = ["left forearm", "right forearm", "left upper arm", "right upper arm"][:4 if len(items) == 1 else 2] if two else ["forearm", "upper arm"] if re.search(r"\b(full )?sleeves?\b", t) else [f"left {both.group(1)}", f"right {both.group(1)}"] if both else [t]
        for spot in spots:
            i += 1
            if i > 4:
                V.notes.add("warning", V.key, "Only four tattoos fit on one person; the rest was left out.")
                return out
            place = _tattoo_place(spot, V, used, None if both else _side(t))
            if place is None:
                place = next(p for p in (P[f"tattoo{i}.place"].default, "forearm_left", "upper_arm_right", "chest_left", "neck_right") if p not in used)
            used.add(place)
            design = "text" if quote else None
            if design is None:
                e = best(re.sub(r"\b(under|below|above|behind|around|near|eyes?|ears?|wrists?|elbows?|ankles?|across|over|tattoo|on|the|left|right|arm|forearm|upper|lower|back|chest|neck|hand|face|leg|thigh|calf|shoulder|sleeve|full|small|big|large|of|a|an|his|her)\b", " ", t), _choice_entries("tattoo1.design"), .5)
                design, plain_ = e.id if e else None, [w for w in re.sub(r"\b(?:under|below|above|behind|around|near|eyes?|ears?|wrists?|elbows?|ankles?|across|over|tattoo(?:s|ed)?|on|the|left|right|arms?|forearms?|upper|lower|back|chest|neck|hands?|face|legs?|thighs?|calf|calves|shoulders?|sleeves?|full|small|big|large|of|a|an|his|her|their|in|with|from|to|one|two|both|black|colou?rful|colou?red|old|faded|fresh|intricate|detailed|simple|tiny|huge|many|some|several|heavily|covered|inked|body|biceps?|fingers|knuckles|throat|temples?|cheeks?|forehead|belly|stomach|ribs|side|has|and|he|she|visible|prominent|elaborate|traditional|modern|cool|beautiful|strange|weird|man|woman|person|all|down|up|entire|whole|that|which|is|are|red|blue|green|white|gold|golden|dark|light|design|designs|art|ink|piece|symbol|symbols|mark|marks|markings)\b", " ", t).split() if not w.isdigit()]
                design = design or {"parrot": "wings", "eagle": "wings", "raven": "wings", "crow": "wings", "swallow": "wings", "sparrow": "wings", "owl": "wings", "dove": "wings", "hawk": "wings", "falcon": "wings", "butterfly": "wings", "bat": "wings", "leaf": "feather", "leaves": "feather", "vine": "rose", "vines": "rose", "ivy": "rose", "tree": "feather", "blossom": "lotus", "lily": "lotus", "sunflower": "mandala", "sun": "mandala", "ship": "compass", "map": "compass", "clock": "compass", "whale": "koi_waves", "shark": "koi_waves", "fish": "koi_waves", "octopus": "koi_waves", "kraken": "koi_waves", "sea": "koi_waves", "ocean": "koi_waves", "serpent": "snake", "cobra": "snake", "viper": "snake", "crescent": "moon", "crucifix": "cross", "lines": "geometric", "triangle": "geometric", "number": "barcode", "numbers": "barcode", "name": "text", "letters": "text", "word": "text", "tear": "teardrop"}.get(next((w for w in reversed(plain_) if w in ("parrot", "eagle", "raven", "crow", "swallow", "sparrow", "owl", "dove", "hawk", "falcon", "butterfly", "bat", "leaf", "leaves", "vine", "vines", "ivy", "tree", "blossom", "lily", "sunflower", "sun", "ship", "map", "clock", "whale", "shark", "fish", "octopus", "kraken", "sea", "ocean", "serpent", "cobra", "viper", "crescent", "crucifix", "lines", "triangle", "number", "numbers", "name", "letters", "word", "tear")), "")) or {"flower": "rose", "floral": "rose", "flowers": "rose", "bird": "wings", "phoenix": "wings", "lion": "tribal", "wolf": "tribal", "japanese": "koi_waves", "koi": "koi_waves", "waves": "koi_waves", "maori": "polynesian", "celtic": "band", "norse": "runes", "viking": "runes", "cyber": "circuit", "star": "stars", "script": "text", "prison": "barbed_wire", "military": "wings"}.get(next((w for w in t.split() if w in ("flower", "floral", "flowers", "bird", "phoenix", "lion", "wolf", "japanese", "koi", "waves", "maori", "celtic", "norse", "viking", "cyber", "star", "script", "prison", "military")), ""), "tribal")
            if not quote and plain_unknown(plain_, design):
                V.notes.add("warning", V.key, f"There is no tattoo '{' '.join(plain_)}': took {design}. Designs: {', '.join(P['tattoo1.design'].choice_ids[1:])}; any words as text with tattoo{i}.design=text and tattoo{i}.text.")
            if not quote and (m := re.search(r"\b(finger|fingers|knuckles?|elbows?|ribs?|knees?|shins?|foot|feet|hips?|scalp|collarbones?|buttocks?)\b", t)) and _tattoo_place(t, V, set()) is None:
                V.notes.add("info", V.key, f"No tattoo fits on the {m[1]}: it is on {place.replace('_', ' ')}. Places: {', '.join(P['tattoo1.place'].choice_ids)}.")
            out |= {f"tattoo{i}.design": design, f"tattoo{i}.place": place} | {f"tattoo{i}.{k}": x for k, x in more.items()}
            if quote:
                out[f"tattoo{i}.text"] = quote.group(1)
            if re.search(r"\b(small|tiny)\b", t):
                out[f"tattoo{i}.size"] = -.8
            elif re.search(r"\b(big|large|huge|full)\b", t):
                out[f"tattoo{i}.size"] = .8
    return out


def plain_unknown(said, design):
    """Whether a tattoo was asked for by a name that no design has: a parrot, a ship"""
    from . import registry as r

    known = {t for c in r.params()["tattoo1.design"].choices for x in (c[0], c[1], *(c[2] if len(c) > 2 else ())) for t in _tokens(str(x))} | set(_tokens("flower floral flowers japanese waves maori celtic norse viking cyber star script prison military tattoo sailor gang yakuza samoan polynesian tribal norse wave quote writing lettering kanji"))
    return bool(said) and not any(_canon(w) in known or w in known or w.rstrip("s") in known for w in said)


def _tattoo_place(t, V, used, side=None):
    ids = registry.params()["tattoo1.place"].choice_ids
    s = _side(t) or side
    for word, stem in (("under eye", "under_eye"), ("under (?:the|his|her|one|both) (?:left |right )?eye", "under_eye"), ("(?:around|beside|next to|near|by|at|over) (?:the|his|her|one) (?:left |right )?eye", "temple"), ("eyebrow", "temple"), ("behind (?:the|his|her|one) (?:left |right )?ear", "neck"), ("throat", "neck"), ("knuckle", "hand"), ("finger", "hand"), ("collarbone", "chest"), ("stomach", "belly"), ("rib", "belly"), ("hip", "thigh"), ("knee", "thigh"), ("shin", "calf"), ("foot", "calf"), ("feet", "calf"), ("scalp", "temple"), ("head", "temple"), ("lower back", "lower_back"), ("upper back", "upper_back"), ("back of the neck", "neck_back"), ("nape", "neck_back"), ("neck", "neck"), ("forearm", "forearm"), ("upper arm", "upper_arm"), ("bicep", "upper_arm"), ("shoulder", "shoulder"), ("hand", "hand"), ("wrist", "forearm"), ("chest", "chest"), ("belly", "belly"), ("thigh", "thigh"), ("calf", "calf"), ("leg", "calf"), ("ankle", "calf"), ("temple", "temple"), ("forehead", "forehead"), ("cheek", "face"), ("face", "face"), ("arm", "upper_arm"), ("sleeve", "forearm"), ("back", "back")):
        if re.search(rf"\b{word}s?\b", t):
            for c in (f"{stem}_{s}" if s else stem, stem, f"{stem}_left", f"{stem}_right"):
                if c in ids and c not in used:
                    return c
    return None


# ---------------------------------------------------------------- make-up
_FINISH = ("matte", "satin", "glossy", "gloss", "metallic", "glitter", "shimmer", "shimmery", "velvet", "vinyl", "cream", "sheer", "foil", "dewy")


def _finish(t, pid):
    ids = registry.params()[pid].choice_ids
    for w in _FINISH:
        if re.search(rf"\b{w}\b", t):
            f = {"glossy": "gloss", "shimmery": "shimmer"}.get(w, w)
            if f in ids:
                return f, re.sub(rf"\b{w}\b", " ", t)
    return None, t


@macro("makeup", "make up", "cosmetics", "makeup description", "make up style", "makeup look", rank=4, dicts=True, doc="A look, or single parts in words", example="red lips, smokey eyes", sets=("makeup.look", "makeup.amount", "lipstick.color", "eyeshadow.style", "eyeliner.style", "blush.amount"))
def _makeup(value, V):
    value = _just_yes(value, "makeup|make up|made up|wearing")
    if value is None or value is False:
        return {"makeup.look": "none"}
    if value is True:
        return {"makeup.look": "natural"}
    if isinstance(value, dict):
        return _nested({(f"makeup.{k}" if f"makeup.{k}" in registry.params() else "lipstick" if _key(k) in ("lip", "lipstick") else "eyeshadow" if _key(k) in ("eye", "eyeshadow") else "blush" if _key(k) in ("cheek", "blush") else "makeup.look" if _key(k) in ("style", "type", "look", "preset") else k): x for k, x in value.items()}, V)
    x = number(value) if not isinstance(value, (str, list, tuple)) else None
    if x is not None:
        return {"makeup.look": "natural" if V["makeup.look"] == "none" else V["makeup.look"], "makeup.amount": value} if x > 0 else {"makeup.look": "none"}
    P = registry.params()
    if value in P["makeup.look"].choice_ids:
        return {"makeup.look": value}
    out, bad = {}, []
    items = list(value) if isinstance(value, (list, tuple)) else [p for p in _SPLIT.split(value) if p.strip()]
    for it in items:
        t = _norm(it)
        w = {_stem(x) for x in t.split()}
        if "lipstick" in w or "lip" in w or t.endswith("lips"):
            out |= _lipstick(re.sub(r"\b(lipstick|lips?)\b", " ", t), V)
        elif w & {"eyeliner", "liner", "winged", "kohl"} and "lip" not in w:
            out |= _eyeliner(re.sub(r"\b(eyeliner|liner)\b", " ", t), V)
        elif w & {"eyeshadow", "shadow"} or "eye" in w or "lids" in t.split():
            out |= _eyeshadow(re.sub(r"\b(eyeshadow|shadow|eyes?|eyelids?|lids?)\b", " ", t), V)
        elif "mascara" in w or "lash" in w:
            out["mascara.amount"] = .9 if w & {"heavy", "thick", "dramatic", "bold"} else .6
        elif w & {"blush", "blusher", "rouge"} or "cheek" in w:
            c, _ = _colours(t)
            out |= {"blush.amount": .75 if w & {"heavy", "strong", "bright"} else .3 if w & {"light", "soft", "subtle"} else .5} | ({"blush.color": c[0][1]} if c else {})
        elif w & {"foundation", "base", "concealer"}:
            out |= {"makeup.coverage": .75 if w & {"full", "heavy", "thick"} else .3 if w & {"light", "sheer"} else .5}
        elif w & {"contour", "contouring"}:
            out["makeup.contour"] = .6
        elif w & {"highlighter", "highlight"}:
            out["highlight.amount"] = .6
        elif w & {"glitter", "sparkle", "sparkly"}:
            out["glitter.amount"] = .6
        elif w & {"bronzer"}:
            out["makeup.bronzer"] = .5
        elif "freckle" in w:
            out["makeup.accents"] = "freckles"
        elif "paint" in w or "warpaint" in w or "stripe" in w:
            out |= _facepaint(it, V)
        else:
            looks = {_norm(k): v for k, v in lx.LOOKS.items()}
            e = best(t, _choice_entries("makeup.look"), .6)
            t2 = re.sub(r"\b(makeup|look|style)\b", " ", t).strip()
            got, _ = _phrases(t2, looks)
            if e and e.score > .8 or e and not got:
                out["makeup.look"] = e.id
            elif got:
                out["makeup.look"] = got[0][1]
                if got[0][0] in ("subtle", "light", "minimal"):
                    out["makeup.amount"] = .6
            else:
                bad.append(str(it))
    if bad:
        near = ", ".join(e.id for e in ranked(bad[0], entries("makeup"))[:4])
        V.notes.add("warning" if out else "error", V.key, f"No make-up found for '{', '.join(bad)}'." + (f" Closest looks: {near}." if near else "") + " All looks: find(\"\", kind=\"makeup\").")
    return out


@macro("lipstick", "lip color", "lip makeup", "lip gloss", "lips color", "lipstick and gloss", rank=6, doc="Colour and finish", example="matte dark red", sets=("lipstick.color", "lipstick.amount", "lipstick.finish"))
def _lipstick(value, V):
    m = re.fullmatch(r"(?:a bit |a little |much |slightly )?(darker|deeper|lighter|brighter|paler|stronger|more|bolder|less|softer|subtler)", str(value).strip().lower()) if V.relative else None
    if m:  # from the colour that is worn now
        w, on = m.group(1), V["lipstick.amount"]
        rgb = [int((V["lipstick.color"] or "#a3363d").lstrip("#")[i:i + 2], 16) for i in (0, 2, 4)]
        f = lambda c: "#" + "".join(f"{int(max(0, min(255, x))):02x}" for x in c)
        if w in ("darker", "deeper"):
            return {"lipstick.color": f([x * .62 for x in rgb]), "lipstick.amount": max(on, .8)}
        if w in ("lighter", "brighter", "paler"):
            return {"lipstick.color": f([x + (255 - x) * .35 for x in rgb]), "lipstick.amount": max(on, .7)}
        return {"lipstick.amount": min(on + .25, 1) if w in ("stronger", "more", "bolder") else max(on - .25, 0)}
    if isinstance(value, bool) or value is None:
        return {"lipstick.amount": .8} if value else {"lipstick.amount": 0.0}
    x = number(value) if not isinstance(value, (str, list, tuple)) else None
    if x is not None:
        return {"lipstick.amount": value}
    if isinstance(value, (list, tuple)):
        return {"lipstick.color": value, "lipstick.amount": .8}
    t = str(value) if "#" in str(value) else _norm(value)
    if t.strip() in ("none", "no", "natural", "nude natural", "bare"):
        return {"lipstick.amount": 0.0}
    out = {"lipstick.amount": 1.0 if re.search(r"\b(bold|heavy|strong|bright|full)\b", t) else .4 if re.search(r"\b(light|sheer|subtle|soft|faint)\b", t) else .8}
    f, t = _finish(t, "lipstick.finish")
    if f or "gloss" in _norm(V.key):
        out["lipstick.finish"] = f or "gloss"
    c, rest = _colours(re.sub(r"\b(bold|heavy|strong|subtle|full|lipstick|lip|lips)\b", " ", t))
    if c:
        out["lipstick.color"] = c[0][1]
    return out


@macro("eyeshadow", "eye makeup", "eye shadow", rank=6, doc="Style and colour", example="smoky blue", sets=("eyeshadow.style", "eyeshadow.lid", "eyeshadow.amount", "eyeshadow.finish"))
def _eyeshadow(value, V):
    if isinstance(value, bool) or value is None:
        return {"eyeshadow.style": "wash"} if value else {"eyeshadow.style": "none"}
    if not isinstance(value, (str, list, tuple)):
        return {"eyeshadow.amount": value} | ({"eyeshadow.style": "wash"} if V["eyeshadow.style"] == "none" else {})
    t = ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
    if _norm(t) in ("none", "no", "natural", "bare"):
        return {"eyeshadow.style": "none"}
    e = best(re.sub(r"\b(eyes?|eyeshadow|makeup)\b", " ", _norm(t)), _choice_entries("eyeshadow.style"), .45)
    out = {"eyeshadow.style": e.id if e and e.id != "none" else "wash"}
    f, t = _finish(_norm(t) if "#" not in t else t, "eyeshadow.finish")
    if f:
        out["eyeshadow.finish"] = f
    c, _ = _colours(t)
    for (name, h), slot in zip(c, ("lid", "crease", "outer")):
        out[f"eyeshadow.{slot}"] = h
    if c and len(c) == 1 and out["eyeshadow.style"] != "wash":
        out["eyeshadow.crease"] = registry.parse_color([int(c[0][1][i:i + 2], 16) * .55 for i in (1, 3, 5)] if max(int(c[0][1][i:i + 2], 16) for i in (1, 3, 5)) > 4 else c[0][1])
    if re.search(r"\b(heavy|bold|dramatic|dark)\b", _norm(value if isinstance(value, str) else t)):
        out["eyeshadow.amount"] = 1.0
    return out


@macro("eyeliner", "liner", "eye liner", rank=6, doc="Style and colour", example="black winged", sets=("eyeliner.style", "eyeliner.color", "eyeliner.thickness", "eyeliner.wing"))
def _eyeliner(value, V):
    if isinstance(value, bool) or value is None:
        return {"eyeliner.style": "classic" if value else "none"}
    if not isinstance(value, str):
        return {"eyeliner.style": "classic", "eyeliner.thickness": value} if number(value) else {"eyeliner.style": "none"}
    n = _norm(value)
    if n in ("none", "no"):
        return {"eyeliner.style": "none"}
    c, rest = _colours(value)
    e = best(re.sub(r"\b(eyeliner|liner|sharp|eye)\b", " ", rest), _choice_entries("eyeliner.style"), .45)
    out = {"eyeliner.style": e.id if e and e.id != "none" else "thick" if "thick" in n and "thick" in registry.params()["eyeliner.style"].choice_ids else "winged" if "wing" in n else "classic"}
    if "thick" in n or "heavy" in n or "bold" in n:
        out["eyeliner.thickness"] = .6
    if c:
        out["eyeliner.color"] = c[0][1]
    return out


@macro("blush", "blusher", "rouge", rank=6, doc="Amount or colour", example="soft pink", sets=("blush.amount", "blush.color"))
def _blush(value, V):
    if isinstance(value, bool):
        return {"blush.amount": .5 if value else 0.0}
    if not isinstance(value, str):
        return {"blush.amount": value}
    c, rest = _colours(value)
    n = _norm(value)
    if n in ("none", "no"):
        return {"blush.amount": 0.0}
    return {"blush.amount": .3 if re.search("soft|light|subtle", n) else .75 if re.search("heavy|strong|bright", n) else .5} | ({"blush.color": c[0][1]} if c else {})


@macro("face paint", "war paint", "warpaint", "facepaint", "face painting", "camo paint", rank=6, doc="Design and colour", example="blue war stripes", sets=("face_paint.design", "face_paint.color"))
def _facepaint(value, V):
    if isinstance(value, str):
        value = re.sub(r"(?i)\b(cyber\w*|techno?|futuristic|sci[ -]?fi|robot(ic)?)\b", "circuit", value)
    if isinstance(value, bool) or value is None:
        return {"face_paint.design": "war_stripes" if value else "none"}
    n = _norm(value)
    if value in registry.params()["face_paint.design"].choice_ids:
        return {"face_paint.design": value}
    if n in ("none", "no"):
        return {"face_paint.design": "none"}
    c, rest = _colours(value)
    e = best(re.sub(r"\b(face|paint|painted|painting|design)\b", " ", rest), _choice_entries("face_paint.design"), .45)
    out = {"face_paint.design": e.id if e and e.id != "none" else "war_stripes" if "war" in n or "strip" in n or not rest else "solid"}
    for (name, h), k in zip(c, ("color", "color2", "color3")):
        out[f"face_paint.{k}"] = h
    return out


@macro("wrinkled face", "age lines", rank=5, doc="More or fewer lines than usual for the age", example=.5, sets=("wrinkles.amount",))
def _wrinkled(value, V):
    return {"wrinkles.amount": .5 if value is True else value}


@macro("chest hair amount", rank=5, sets=("bodyhair.chest",))
def _chesthair(value, V):
    return {"bodyhair.chest": value}


# ---------------------------------------------------------------- matching names of things
@dataclasses.dataclass
class Entry:
    id: str
    label: str
    kind: str
    set: dict
    tags: tuple = ()
    words: dict = dataclasses.field(default_factory=dict)  # word -> how well it says what this is
    title: frozenset = frozenset()  # words of the label
    slot: str = ""
    cut: str = "any"
    more: dict = dataclasses.field(default_factory=dict)
    score: float = 0.0


@functools.lru_cache(maxsize=1 << 15)
def _canon(w):
    w = _stem(w)
    return lx.CANON.get(w, w)


def _tokens(text):
    return [_canon(w) for w in _norm(text).split()]


def _ck(text):
    return " ".join(_tokens(text))


_STOP = frozenset("a an the of in on with and or to for from some any his her their its my your is are one two three wearing wear wears worn-by dressed pair set piece style styled type kind like very really that this who has have having item clothing clothe garment made".split())


def _entry(id, label, kind, set_, tags=(), extra=(), **kw):
    w = {}
    for text, s in [(t, .8) for t in extra] + [(t, .85) for t in tags] + [(id.replace("_", " "), .95), (label, 1.0)]:
        for t in _tokens(re.sub(r"\bred[ _-]carpet\b", "gala", text)):  # a red dress is not one for the red carpet
            if t not in _STOP and w.get(t, 0) < s:
                w[t] = s
    return Entry(id, label, kind, set_, tuple(tags), w, frozenset(t for t in _tokens(label) if t not in _STOP), **kw)


@functools.lru_cache(maxsize=None)
def _choice_entries(pid):
    p = registry.params().get(pid)
    if p is None:
        return ()
    kind = next((k for k, v in KINDS.items() if v == pid), pid)
    return tuple(_entry(c[0], c[1], kind, {pid: c[0]}, c[2] if len(c) > 2 else ()) for c in p.choices if c[0] not in ("auto", ""))


@functools.lru_cache(maxsize=1)
def _wardrobe():
    out = []
    for k, d in registry.index()["clothes"].items():
        cut = {"male": ("man", "male"), "female": ("woman", "female")}.get(d["cut"], ())
        out.append(_entry(k, d["label"], "clothes", {d["prefix"] + ".item": k}, d["tags"], (*cut, *[f.replace("_", " ") for f in d["fabrics"]]), slot=d["prefix"], cut=d["cut"], more={"fabrics": d["fabrics"]}))
    return tuple(out)


def _looks():
    return tuple(_entry(k, d["label"], "outfits", {"outfit.look": k}, d["tags"], cut=d.get("for", "any"), more={"wears": {s: w.get("item", "") for s, w in d["wear"].items()}}) for k, d in registry.index()["looks"].items())


def _presets():
    return tuple(_entry(k, s.get("label") or s.get("name") or k, "presets", {"preset": k}, tuple(s.get("tags") or ()) + ((s["about"],) if isinstance(s.get("about"), str) else ())) for k, s in registry.presets().items())


def _motions():
    try:
        from . import motion
    except ImportError:
        return ()
    for name in ("catalogue", "catalog", "table", "motions"):
        f = getattr(motion, name, None)
        if callable(f):
            d = f()
            rows = d.items() if isinstance(d, dict) else ((x.get("id") or x.get("name"), x) for x in d)
            return tuple(_entry(str(k), str(v.get("label") or k) if isinstance(v, dict) else str(v), "motions", {"motion": k}, tuple(v.get("tags", ())) if isinstance(v, dict) else ()) for k, v in rows)
    return ()


def _roles():
    return tuple(_entry(k, label, "roles", {"role": roles.table()[k]["names"][0]}, tuple(names), more={"typical": typical}) for k, label, names, typical in roles.entries())


def _eras():
    return tuple(_entry(k, d["names"][0], "eras", {"era": d["names"][0]}, tuple(d["names"][1:])) for k, d in roles.eras().items() if d["names"])


KINDS = {  # kind -> the control whose options it lists, or a function
    "controls": None, "clothes": _wardrobe, "outfits": _looks, "hairstyles": "hair.style", "hair_colors": "hair.color", "beards": "beard.style", "brows": "brows.style", "lashes": "lashes.style", "makeup": "makeup.look", "facepaint": "face_paint.design", "tattoos": "tattoo1.design", "tattoo_places": "tattoo1.place",
    "eye_colors": "eyes.color", "skin_tones": "skin.tone", "contact_lenses": "eyes.contact", "poses": "pose.name", "moods": "expression.mood", "fabrics": "top.fabric", "patterns": "top.pattern", "presets": _presets, "motions": _motions, "roles": _roles, "eras": _eras,
}
KIND_WORDS = {_key(a): k for k, v in {
    "controls": "control,slider,sliders,parameter,params,setting", "clothes": "clothing,garment,item,wardrobe,accessory,accessories,cloth", "outfits": "outfit,look,looks,costume", "hairstyles": "hair,hairstyle,haircut,hair style,hair styles", "hair_colors": "hair color,hair colour", "beards": "beard,facial hair,mustache", "brows": "eyebrows,eyebrow",
    "lashes": "eyelashes,eyelash", "makeup": "make-up,make up,makeup look,cosmetics", "facepaint": "face paint,face_paint,war paint", "tattoos": "tattoo,ink", "tattoo_places": "tattoo place", "eye_colors": "eyes,eye color,eye colour,eyecolor", "skin_tones": "skin,skin tone,skin color", "contact_lenses": "contacts,contact lens,lenses", "poses": "pose,stance",
    "moods": "mood,expression,expressions,emotion", "fabrics": "fabric,material,materials", "patterns": "pattern,print", "presets": "preset,people,characters,person", "motions": "motion,animation,animations,anim", "roles": "role,job,jobs,occupation,occupations,profession,professions,archetype,archetypes,npc,npcs,character class,classes",
    "eras": "era,setting,settings,world,worlds,genre,genres,time,times,time period,period",
}.items() for a in (k, *v.split(","))}


def kind_of(kind):
    k = _key(kind)
    if k in ("all", "any", "everything", ""):
        return "all"
    if k in KIND_WORDS:
        return KIND_WORDS[k]
    from .api import HumanoidError

    raise HumanoidError(f"There is no kind '{kind}'. Kinds: all, {', '.join(KINDS)}.")


def entries(kind):
    k = kind_of(kind)
    f = KINDS[k]
    if f is None:
        return tuple(registry.params().values())
    return _choice_entries(f) if isinstance(f, str) else f()


@functools.lru_cache(maxsize=64)
def _rarity(kind, n):
    """How telling each word is among the entries of one kind."""
    df = {}
    es = entries(kind)
    for e in es:
        for t in e.words:
            df[t] = df.get(t, 0) + 1
    return {t: math.log(1 + len(es) / c) for t, c in df.items()}


def _hit(w, e):
    """How well one word fits an entry: 0..1"""
    s = e.words.get(w, 0)
    if s:
        return s
    near = lx.NEAR.get(w, "").split()
    s = max((.62 - .07 * i for i, o in enumerate(near) if e.words.get(o, 0) >= .85), default=0)
    if len(w) > 4:
        for t, x in e.words.items():
            if len(t) > 3 and x > .7:
                if w.endswith(t) or t.endswith(w):
                    s = max(s, (.6 if len(t) > 4 else .5) * x)
                elif w.startswith(t) or t.startswith(w):
                    s = max(s, (.7 if len(t) > 4 else .4) * x)
                elif t[0] == w[0] and abs(len(t) - len(w)) < 3 and difflib.SequenceMatcher(None, w, t).ratio() > .84:
                    s = max(s, .85 * x)
    return s


def ranked(query, es, limit=None):
    """Entries by how well they match, best first. score 1 = every word fits and nothing is left over."""
    w = [t for t in _tokens(query) if t not in _STOP]
    if not w:
        return [dataclasses.replace(e, score=.5) for e in es]
    out = []
    n = len(es)
    df = {t: sum(1 for e in es if t in e.words) for t in set(w)}
    weight = {t: min(math.log(1 + n / max(c, 1)), 3.5) if c else 2.2 for t, c in df.items()}
    tot = sum(weight[t] for t in w)
    q = _ck(query)
    for e in es:
        s = sum(weight[t] * _hit(t, e) for t in w) / tot
        if s < .2:
            continue
        s -= min(.035 * len(e.title - set(w)), .16)
        if q == _ck(e.label) or q == _ck(e.id):
            s = max(s, 1.0) + .1
        out.append(dataclasses.replace(e, score=round(s, 3)))
    out.sort(key=lambda e: (-e.score, len(e.label), e.id))
    return out if limit is None else out[:limit]


def best(query, es, least=.6):
    r = ranked(query, es, 1) if str(query).strip() else []
    return r[0] if r and r[0].score >= least and any(t not in _STOP for t in _tokens(query)) else None


# ---------------------------------------------------------------- clothes
HYPER = {"shoes": ("shoe", "footwear"), "hat": ("hat", "headwear", "headgear"), "jacket": ("jacket", "coat", "outerwear"), "glasses": ("glass", "eyewear"), "gloves": ("glove",), "mask": ("mask",), "necklace": ("necklace",), "earrings": ("earring",), "ring": ("ring",), "bracelet": ("bracelet",), "armor": ("armor",), "socks": ("sock",), "underwear": ("underwear",), "watch": ("watch",), "piercing": ("piercing",), "belt": ("belt",), "top": ("top",), "layer": ("sweater",), "tights": ("tight",), "neckwear": ("scarf", "tie")}


def _ck_any(text):
    """Does a text name something to wear?"""
    w = _tokens(text)
    sw = _slot_words()
    return any(" ".join(w[i:i + n]) in sw for n in (3, 2, 1) for i in range(len(w) - n + 1))


def _head_noun(text):
    """The word that says what the thing is: 'leather jacket with fur' -> ('jacket', slot). The last garment word before 'with'."""
    t = re.split(r"\b(?:with|over|under|from|made)\b", _norm(text))[0] or _norm(text)
    t = re.sub(r"\b(?:tight|short|flat|high|slip|pleat)\b(?= \w)", " ", t)  # tight jeans, not tights; short locs, not shorts
    w = _tokens(t)
    sw = _slot_words()
    for i in range(len(w), 0, -1):
        for n in (3, 2, 1):
            if i - n >= 0 and " ".join(w[i - n:i]) in sw:
                return " ".join(w[i - n:i]), sw[" ".join(w[i - n:i])]
    return None, None


_AUTO = frozenset("casual|everyday|normal|ordinary|regular|plain|civilian|civilian clothes|casual clothes|everyday clothes|normal clothes|street clothes|plain clothes|modern|contemporary|modern casual|casual modern|something casual|default|auto|automatic|random|any".split("|"))
_MILD = frozenset(t for w in ("simple plain basic classic modern new old vintage nice elegant fancy stylish fashionable expensive luxury luxurious cheap beautiful pretty cute cool practical sturdy rugged rough tough standard regular normal ordinary everyday casual formal smart "
                              "professional office work working matching traditional typical generic neat clean dirty muddy dusty wet bloody stained greasy oily sooty sweaty snowy soaked soiled grimy filthy grubby damp splattered worn torn faded washed patched creased crumpled wrinkled unbuttoned open closed buttoned rolled sleeve sleeves tucked untucked fine delicate solid colored "
                              "draped loosened loosely two handed one double bladed bloodied raw selvedge club team school college shining gleaming rumpled scuffed low forehead band lots neatly slightly very really quite many several colorful colourful bright dark light pale big small large tiny huge chunky thick thin heavy warm soft comfortable comfy male female men women mens womens unisex pair set his her good perfect well tailored custom designer sexy flashy gorgeous humble poor rich").split() for t in _tokens(w))
_EVERYDAY = frozenset("everyday casual plain office modern".split())
_SPECIAL = frozenset("sport running gym fantasy costume doctor nurse surgeon hospital medic demon swim beach football cycling dance ballet gym boxing steampunk gothic goth punk medieval ancient sci_fi cyberpunk animal fairy barbarian viking pirate monk party disco boho hippie base minotaur christmas".split())


@dataclasses.dataclass
class Pick:
    item: Entry | None
    slot: str
    style: dict
    near: list
    exact: bool = True
    noun: str = ""
    good: bool = True  # good enough for a role's outfit


@functools.lru_cache(maxsize=1)
def _usual():
    out = {}
    for k, v in lx.PLAIN.items():
        out.setdefault(tuple(x for x in _tokens(k) if x not in _STOP), tuple(v))  # "frock" and "dress" are one word: the first line decides
    return out


def _meant(w, core):
    """Which garments a plain name stands for: (the words of the longest such name in w, ids). 'black tactical vest' -> ({tactical, vest}, (armor_vest_black, armor_vest))"""
    T = _usual()
    for n in range(min(len(w), 5), 0, -1):
        for i in range(len(w) - n, -1, -1):
            k = tuple(w[i:i + n])
            if k in T and (not core or core in k):
                return set(k), T[k]
    return set(), ()


def _made_of(cloth, e):
    """"wool beanie", "cotton trousers", "steel armour": is the garment that goes by this name made of that cloth, or of one that passes for it? (The blazer that stands for "tweed jacket" is not.)"""
    got = set(e.more.get("fabrics", ()))
    return e.slot in ("glasses", "back", "held", "held_left") or not got or cloth in got or bool(got & set(lx.PASSES_FOR.get(cloth, "").split()))


def pick(text, V, slot=None):
    """'loose striped blue linen shirt' -> the best garment and what has to be painted or cut differently."""
    raw = re.sub(r"(?i)\bbutton[- ]?(down|up)s?( shirts?)?\b", "shirt", str(text))
    t = _norm(raw)
    noun, home = _head_noun(t)
    slot = slot or home
    colours, rest = _colours(raw)
    mats, r1 = _phrases(rest, {_norm(k): v for k, v in lx.MATERIALS.items()})
    if re.search(r"\blaced? ?up\b", t):  # boots that are laced are not made of lace
        mats = [m for m in mats if m[0] != "lace"]
    mats = sorted(mats, key=lambda m: m[0] in ("shimmering", "shimmery", "glimmering", "glittering", "glittery", "sparkling", "sparkly", "sheer", "transparent", "see through", "worn leather", "old leather"))  # "glittering silk": silk
    pats, r2 = _phrases(r1, {_norm(k): v for k, v in lx.PATTERNS.items()})
    fits, _ = _phrases(r2, {_norm(k): v for k, v in lx.FITS.items()})
    soft = {x for name, _ in (*colours, *mats, *pats, *fits) for x in _tokens(name)}
    w = [x for x in _tokens(re.sub(r"#[0-9a-f]{3,6}", " ", raw.lower())) if x not in _STOP]
    if not w:
        return Pick(None, slot or "", {}, [])
    nouns = set((noun or "").split())
    core = (noun or "").split()[-1] if noun else ""  # the "jacket" of a leather jacket
    own, plain = _meant(w, core)
    own |= {core}
    male = V.male
    colour_words = {x for name, _ in colours for x in _tokens(name) if x not in ("dark", "light", "bright", "pale", "deep", "neon")}  # a dark green cloak is not found in "Dark red cape"
    out = []
    pool = _wardrobe()
    df = {x: sum(1 for e in pool if e.words.get(x, 0) >= .85) for x in set(w)}
    for e in pool:
        if home and e.slot != home and slot != e.slot and e.id not in plain:
            fine = nouns and all(x in e.title for x in nouns) and core in (_head_noun(e.label)[0] or "").split()[-1:]  # "gown" also lives in other slots; shorts with a scarf belt are no scarf, kilt hose are no kilt
            if not fine:
                continue
        if e.id in lx.ONLY and not set(lx.ONLY[e.id].split()) & set(w):
            continue
        elif slot and e.slot != slot and not home:
            continue
        s = tot = 0.0
        head = 0.0
        for x in w:
            k = 3.0 if x == core else .55 if x in soft else 1.15 if df[x] < 12 else .9
            h = _hit(x, e)
            if x == core and e.id in plain:
                h = head = 1.0
            elif x == core:
                if x in HYPER.get(e.slot, ()) and x not in e.title:  # an apron is worn like a jacket, but it is none; ballet flats are ballet shoes
                    h = .3 if {"apron", "cardigan", "set"} & e.title else .86 if any(y != x and y not in soft and _hit(y, e) >= .85 for y in w) else .55
                head = max(head, h)
            s += k * h
            tot += k
        s /= tot
        extra = [x for x in e.title if x not in w]
        s -= min(.03 * len(extra), .15)
        if e.slot == "dress" and slot != "dress" and nouns and nouns & e.title and any(x in extra for x in ("dress", "gown", "robe", "suit", "set")):
            s -= .3  # a "hoodie dress" is no hoodie
        other = [x for x in extra if x not in ("denim", "camel", "rose") and x in registry.NAMED]
        if colours and other and not colour_words & e.title:
            s -= .12
        painted = pats and len(colours) > 1 and _photo(e.id)  # its own photograph has the colours it has
        if painted:
            s -= .35
        if len(colours) > 1 and not pats and not _two_parts(e.id):  # "a red and black dress"
            s -= .10
        if not pats and any(x in ("striped", "plaid", "leopard", "camouflage", "polka", "floral", "paisley", "printed", "tiered", "torn", "worn", "grimy", "patched", "demon", "skull", "horned") for x in extra):
            s -= .07
        told = {y for y in e.tags for x in w if x in _tokens(y.replace("_", " "))} or any(o in e.title for x in w for o in lx.NEAR.get(x, "").split()[:1])
        if e.id in plain:
            i, most = (.12 if len(own) > 1 else .05) * plain.index(e.id), .3 if len(own) > 1 else 0  # "monk robe" says more than "robe"
            s += .6 + most - i if all(x in own or x in colour_words or x in _MILD for x in w) else .4 + most - i if all(x in own or x in soft or x in _MILD or _hit(x, e) >= .63 for x in w) else .08 + most - i
        if (mats or pats) and not painted and core in e.title and all(set(_tokens(k)) & e.title for k, _ in (*mats, *pats)):  # a real denim skirt before a plain one in denim
            s += .45
        if "tie" in e.title and "tie" not in w and e.slot != "neckwear":  # a grey suit does not come with a bow tie
            s -= .12
        if home and e.slot != home and slot != e.slot and e.id not in plain:  # a "black tie" is no "black shirt with tie"
            s -= .25
        if "lace" in w and "up" not in w and re.search(r"(?i)\blaced|lace-?up", e.label):  # a lace blouse is not laced
            s -= .6
        if set(e.tags) & _EVERYDAY:
            s += .04
        elif set(e.tags) & _SPECIAL and not told and not (extra == [] and len(e.title) > 1):
            s -= .13
        if e.cut in ("male", "female") and (e.cut == "male") != male:
            s -= .22
        elif e.cut in ("male", "female"):
            s += .02
        out.append((s, head, e))
    out.sort(key=lambda r: (-r[0], len(r[2].label), r[2].id))
    near = [e for s, _, e in out[:4] if s > .3]
    if noun:
        out = [r for r in out if r[1] >= .5 or r[2].id in plain]
        good = [r for r in out if r[1] >= .85 or r[2].id in plain]  # a fedora is a hat, although its name does not say so
    else:
        good = [r for r in out if r[0] >= .5]
        out = good
    chosen = (good or out)[0][2] if (good or out) else None
    style, instead = {}, {}
    lost = [x for x in w if x not in own and x not in soft and x not in _MILD and _hit(x, chosen) < .63] if chosen else []
    if chosen and noun and core in lx.NO_STANDIN and core not in chosen.title:  # a bow tie is no scarf
        chosen, good = None, []
    other_ = bool(noun and re.search(lx.INSTEAD, t))
    if noun and (lost or other_ or not good or not (nouns <= chosen.title or chosen.id in plain)):
        bare = other_ or chosen is None or not good or not (nouns <= chosen.title or chosen.id in plain)  # nothing carries that name
        for rx, ids, add in lx.STANDINS:
            m = re.search(rx, t)
            if m and (bare or set(_tokens(m.group(0))) & set(lost)):
                e = next((e for i in ids.split() for e in pool if e.id == i), None)
                if e:  # also when it was found by itself: a tricorn is a fedora, and a black one
                    chosen, instead, good, lost = e, add, [], lost or [noun]
                    if e.id in lx.SAME_THING:
                        good, lost = [1], []
                    break
    from . import roles

    race = V.get("fantasy.race", "none")
    era = getattr(V.notes, "era", None) or next((x for t, x in dressed.BY_TAG if t in _tags_of(V.get("outfit.look", "auto"))), None)
    old = (era or (roles.RACE_ERA.get(race, "medieval") if race != "none" else None)) in ("medieval", "viking", "fantasy", "dark_fantasy") or bool({"medieval", "north"} & _tags_of(V.get("outfit.look", "auto")))
    cloth = {x for name, _ in mats for x in _tokens(name)} if core in ("dress", "gown") and (old or era in lx.DRESS_OF) else set()
    fine = era in lx.DRESS_SHINY and any(f in lx.DRESS_IN for _, f in mats)
    several = (lx.DRESS_SHINY[era] if fine else lx.DRESS_OF[era],) * 2 if core in ("dress", "gown") and era in lx.DRESS_OF or core in ("dress", "gown") and fine else (lx.ONE_OF_OLD if old else lx.ONE_OF).get(core)
    if chosen and chosen.id in plain and several and noun == core and not instead and own - (colour_words | cloth if core == "dress" else cloth) <= {core} and all(x == core or x in colour_words or x in cloth or x in ("dark", "light", "bright", "pale", "deep") for x in w):  # ten women in dresses do not all wear the same one
        ids = [i for i in several[int(male)].split() if any(e.id == i for e in pool)]
        ids = len(colours) > 1 and not pats and [i for i in ids if _two_parts(i)] or ids
        if ids:
            i = ids[zlib.crc32(f"{getattr(V.notes, 'seed', 0)} {core}".encode()) % len(ids)]
            chosen = next(e for e in pool if e.id == i)
    if chosen and core == "dress" and slot == "dress" and not (male or instead or era or old) and mats and mats[0][1] in lx.DRESS_IN and all(x in soft or x in _MILD or x in ("dress", "dark", "light", "bright", "pale", "deep") for x in w):
        ids = lx.DRESS_IN[mats[0][1]].split()
        i = ids[zlib.crc32(f"{getattr(V.notes, 'seed', 0)} {mats[0][1]}".encode()) % len(ids)]
        chosen, good, lost = next(e for e in pool if e.id == i), [1], []
    if chosen and core in ("dress", "gown") and slot == "dress" and not male and not instead and re.search(r"\b(?:long|flowing|maxi|floor length|full length|ankle length|sweeping|trailing|floor sweeping)\b", t) and all(
            x in soft or x in _MILD or x == core or x in ("long", "flow", "flowing", "maxi", "floor", "length", "full", "ankle", "sweep", "sweeping", "trail", "trailing", "summer") or x in ("dark", "light", "bright", "pale", "deep") for x in w):  # "a long flowing white dress"
        ids = [i for i in lx.DRESS_OF.get(era, lx.LONG_OF["old"] if old else lx.LONG_OF[core]).split() if any(e.id == i for e in pool)]
        ids = "summer" in w and [i for i in ids if i == "dress_halter_long"] or ids  # no ball gown for the beach
        if ids:
            i = ids[zlib.crc32(f"{getattr(V.notes, 'seed', 0)} long {core}".encode()) % len(ids)]
            chosen, good, lost = next(e for e in pool if e.id == i), [1], []
    elif chosen and core == "dress" and slot == "dress" and not male and not instead and not era and not old and re.search(r"\b(?:short|mini|knee length)\b", t) and all(x in soft or x in _MILD or x in ("dress", "short", "mini", "knee", "length", "dark", "light", "bright", "pale", "deep") for x in w):
        ids = mats and lx.DRESS_IN.get(mats[0][1]) or lx.ONE_OF["dress"][0]
        ids = ids.split()
        i = ids[zlib.crc32(f"{getattr(V.notes, 'seed', 0)} {core}".encode()) % len(ids)]
        chosen, good, lost = next(e for e in pool if e.id == i), [1], []
    if chosen and noun and not instead:  # the thing itself, in the colour it usually has: a flight suit is an olive jumpsuit
        add = next((add for rx, ids, add in lx.STANDINS if chosen.id in ids.split() and re.search(rx, t)), {})
        instead = {k: x for k, x in add.items() if not {"color": colours, "color2": colours, "fabric": mats, "pattern": pats, "pattern_color": pats}.get(k)}
    if chosen:
        have = chosen.title | {x for f in chosen.more.get("fabrics", ()) for x in _tokens(f.replace("_", " "))}
        if colours and not (colour_words & chosen.title and len(colours) == 1):
            style["color"] = colours[0][1]
            if len(colours) > 1:
                style["pattern_color" if pats else "color2"] = colours[1][1]
        said = set(_tokens(mats[0][0])) if mats else set()
        if mats and not (said <= have or said <= have | own and _made_of(mats[0][1], chosen)) and mats[0][0] not in ("mesh", "metal", "knit", "knitted", "gold metal"):
            style["fabric"] = mats[0][1]
            if mats[0][1] in lx.CLOTH_HUE and not colours:  # snakeskin is not olive because the jacket was
                style["color"] = lx.CLOTH_HUE[mats[0][1]]
        if pats and not set(_tokens(pats[0][0])) & (chosen.title | ({t for x in chosen.tags for t in _tokens(x)} if _photo(chosen.id) else set())):
            style["pattern"] = pats[0][1]
        if fits and not set(_tokens(fits[0][0])) & chosen.title:
            style["fit"] = fits[0][1]
        if re.search(r"\b(worn|faded|ripped|torn|old|ragged|tattered|distressed|washed|battered)\b", t) and not chosen.title & {"worn", "torn", "washed", "creased"} and style.get("fabric") not in ("leather_worn", "battered_steel"):
            style["fade"] = .6
    return Pick(chosen, chosen.slot if chosen else slot or "", instead | style, near, bool(good) and not lost, noun or "", bool(good or instead or chosen and lost))


def _own_piece(text, slot, V, loose=False):
    """"cowboy with boots", "king with a crown", "wizard in a black hat": the piece that comes with the outfit is meant. Its catalogue entry, or None"""
    from .outfit import library, looks

    look = V.get("outfit.look", "auto")
    home = next((s for s, d in library.SLOTS.items() if d[2] == slot), None)
    item = looks.table().get(look, {}).get("wear", {}).get(home, {}).get("item")
    e = next((e for e in _wardrobe() if e.id == item), None)
    if e is None or V.get(f"{slot}.item") != "auto":
        return None
    if slot == "dress" and re.search(r"\b(?:gowns?|evening|ball|sequins?|sequined|sequinned|cocktail|floor length|glittering|sparkling)\b", _norm(str(text))) and not re.search(r"gown|evening|robe|toga|kimono|flapper", f"{e.id} {e.label}".lower()):
        return None
    hues = {x for name, _ in _colours(str(text))[0] for x in _tokens(name)}
    w = [x for x in _tokens(text) if x not in _STOP]
    own = {t for x in e.tags for t in _tokens(x)} | set(e.title) | {_canon(x) for x in _norm(e.id).split()}
    noun = (_head_noun(text)[0] or "").split()[-1:]
    if slot == "top" and looks.table()[look]["wear"][home].get("print") in ("number", "text") and noun in (["jersey"], ["kit"]):  # what a player wears is his jersey
        return e if loose or all(x in hues or x in _MILD or x in ("jersey", "kit", "football", "soccer", "team", "sport", "sports", "volleyball", "basketball", "number") or x.isdigit() for x in w) else None
    if "scrub" in e.title and "scrub" not in w or slot == "top" and noun and noun[0] in ("shirt", "tshirt") and noun[0] not in re.sub(r"\bt[- _]shirt", "tshirt", f"{e.label} {e.id}".lower()).replace("_", " ").split():  # a nurse in a white shirt does not mean her scrubs, a red T-shirt is no henley
        return None
    for rx, ids, _ in () if loose else lx.STANDINS:  # "heavy boots" say more than the smart boots that come with the outfit
        if re.search(rx, _norm(text)):
            return e if e.id in ids.split() else None
    if slot == "dress" and noun and noun[0] in ("dress", "gown") and {"dress", "gown"} & {x for x in re.split(r"[_ ]", f"{e.id} {e.label}".lower())}:  # the dress of a queen is her gown
        own |= {"dress", "gown"}
    d = looks.table()[look]["wear"][home]
    if slot == "armor":  # "a samurai in full armour"
        own |= {"full", "complete", "whole", "traditional", "ceremonial", "heavy", "armor", "armour"}
    own |= {"plaid": {"plaid", "checked", "check", "checkered", "chequered", "tartan", "flannel"}, "gingham": {"gingham", "checked", "check", "checkered"}, "stripes": {"striped", "stripe", "stripy"}, "floral": {"floral", "flowery"}, "polka_dots": {"dotted", "polka", "dot"}}.get(d.get("pattern"), set())
    return e if noun and noun[0] in own and (loose or all(x in own or x in hues or x in _MILD for x in w)) else None


def worn_by_look(vals, item):
    """The garment that the outfit of this person puts at "shoes.item" and the like, or None"""
    from .outfit import library, looks

    home = next((s for s, d in library.SLOTS.items() if d[2] == item[:-5]), None)
    d = looks.table().get(vals.get("outfit.look"), {}).get("wear", {}).get(home)
    return d.get("item") if isinstance(d, dict) else d


def _own_uniform(text, V, trim=None):
    """"nurse in a blue uniform": the outfit of that occupation in this colour. Its controls, or None when something else is meant"""
    from .outfit import library, looks

    look, n = V.get("outfit.look", "auto"), _norm(text)
    if look == "auto" or not re.search(r"\b(?:uniform|outfit|work ?wear|costume|livery)$", n):
        return None
    hue, left = _colours(n)
    if not hue and not trim or [w for w in left.split() if w not in _SKIP and w not in ("uniform", "outfit", "workwear", "work", "wear", "costume", "livery", "crisp", "clean", "neat", "plain", "simple", "full", "smart")]:
        return None
    wear = looks.table().get(look, {}).get("wear", {})
    main = [s for s in (("one_piece",) if "one_piece" in wear else ("outer", "bottom") if "outer" in wear else ("top", "bottom")) if s in wear]
    if not hue:  # "a uniform with gold trim"
        return {c: trim for s in main if (c := f"{library.SLOTS[s][2]}.color2") in registry.params()} or None
    return {f"{library.SLOTS[s][2]}.color{'' if i == 0 else 2}": h[1] for s in main for i, h in enumerate(hue[:2]) if i == 0 or f"{library.SLOTS[s][2]}.color2" in registry.params()} or None


def _piece_of_job(text, V):
    """"the maid's cap", "a policeman's shoes": what the outfit of that job has there -> (catalogue entry, colours), or None"""
    from .outfit import library, looks

    names, w = roles.names(), _norm(text).split()
    for i in range(1, len(w)):
        for j in range(i):
            t = " ".join(w[j:i])
            role = names.get(t) or t.endswith("s") and names.get(t[:-1])
            slot = _head_noun(" ".join(w[i:]))[1] if role else None
            if not slot:
                continue
            male = V.male and slot != "dress" and _head_noun(" ".join(w[i:]))[0] not in ("skirt", "blouse")
            home, e = next((s for s, d in library.SLOTS.items() if d[2] == slot), None), None
            for sx in (male, not male):  # a man in a maid's cap
                d = looks.table().get(roles.look(role, getattr(V.notes, "era", None), sx, getattr(V.notes, "seed", 0), V.get("fantasy.race", "none")), {}).get("wear", {}).get(home)
                d = {"item": d} if isinstance(d, str) else d
                e = e or next((e for e in _wardrobe() if d and e.id == d["item"]), None)
                if e:
                    break
            if e:
                hue = _colours(" ".join(w[:j] + w[i:]))[0]
                return e, {k: x for k, x in d.items() if k in ("color", "color2", "fabric", "pattern", "pattern_color")} | ({"color": hue[0][1]} if hue else {})
    return None


def _tags_of(look):
    from .outfit import looks

    return set(looks.table().get(look, {}).get("tags", ()))


def _dyed_by_look(item, slot, look):
    from .outfit import library, looks

    return any(library.SLOTS[s][2] == slot and d.get("item") == item and d.get("color") for s, d in looks.table().get(look, {}).get("wear", {}).items())


def _worn_colour(V, slot):
    """The colour the chosen outfit gives to what is worn there, or None"""
    from .outfit import library, looks

    return next((d.get("color") for s, d in looks.table().get(V.get("outfit.look"), {}).get("wear", {}).items() if s in library.SLOTS and library.SLOTS[s][2] == slot and isinstance(d, dict)), None)


def _made_in(item):
    """The colour a garment was made in, as a control writes it"""
    from .outfit import library

    d = library.catalogue().get(item, {})
    return (d.get("colors") or [""])[0] or next((r["color"] for r in d.get("regions") or () if isinstance(r, dict) and r.get("dye") == 1 and r.get("color")), "")


def _wear(p: Pick):
    """The controls that put a picked garment on."""
    P = registry.params()
    out = {f"{p.slot}.item": p.item.id}
    for k, x in p.style.items():
        if f"{p.slot}.{k}" in P:
            out[f"{p.slot}.{k}"] = x
    return out


def _pieces(text):
    """'jeans, black and white striped shirt with a leather belt' -> one text per garment"""
    t = re.sub(r"\bsuit and (?:a )?tie\b", "suitandtie", re.sub(r"\bshirt and tie\b", "shirtandtie", _norm_keep(_generic(text))))
    thing = r"(necklace|earrings?|bracelets?|rings?|gloves|boots|shoes|belt|hat|scarf|bag)"
    t = re.sub(r"\b(pearl|gold|golden|silver|diamond|beaded|wooden|jade|ruby|emerald|sapphire|crystal|leather|black|white|red|blue|brown) " + thing + " and (?:matching )?" + thing + r"\b", r"\1 \2 and \1 \3", t)
    m = re.search(r"\bwith (?:\w+ ){0,2}?(studs?|spikes?|patch(?:es)?|zippers?|buttons?|embroidery|fringes?|pockets?|laces|buckles?|trim|logos?|prints?|collar|cuffs|ruffles|feathers|holes|sleeves|straps|sequins|pearls?)\b(?! (?:necklace|earring|ring))", t)
    if m:  # a jacket with studs is one garment, not a jacket and ear studs
        t = f"{ {'stud': 'studded', 'spike': 'spiked', 'patche': 'patched', 'patch': 'patched'}.get(m.group(1).rstrip('s'), m.group(1))} {t.replace(m.group(0), ' ')}"
    t = re.sub(r"\b(?:(\w+) )?scrubs\b(?! (?:top|shirt|trouser|pant))", lambda m: f"{m.group(1) or ''} scrubs top, {m.group(1) or ''} scrubs trousers", t)
    raw = [x for x in re.split(r"\s*(?:[,;+&\n]|\band\b|\bwith\b|\bover\b|\bunder\b|\bplus\b|\bunderneath\b|\bon top of\b|\bin\b)\s*", t) if x.strip()]
    out = []
    for r in raw:
        r = r.replace("shirtandtie", "shirt and tie").replace("suitandtie", "suit and tie")
        c, rest = _colours(r)
        if out and not _ck_any(r):
            out[-1] = out[-1] + " with " + r if _ck_any(out[-1]) else out[-1] + " " + r
        elif out and not _ck_any(out[-1]):
            two = _colours(out[-1])[0] and not _colours(out[-1])[1].strip() and c  # "dark blue and white dots silk blouse"
            out[-1] = out[-1] + (" and " if two else " ") + r
        else:
            out.append(r)
    return out


def _norm_keep(s):
    s = str(s)
    return s.lower() if "#" in s else ", ".join(_norm(x) for x in re.split(r"[,;\n+&]", s))


def slot_of(key):
    """"shirt", "outfit.top" -> top: where a garment of this name is worn"""
    return _slot_words().get(_ck(str(key).split(".")[-1]))


def along(old, new, given, vals, before, notes):
    """A garment can be worn in another place than the one it was given for: "top": a hoodie goes to `layer`. What was said about it (colour, print, mud) goes along"""
    from .outfit.wear import STYLE

    P, went = registry.params(), []
    for k in STYLE:
        a, b = f"{old}.{k}", f"{new}.{k}"
        if a in given and b in P and b not in given:
            vals[b], vals[a] = registry.coerce(P[b], vals[a], registry.Notes()), P[a].default if before is None else before[a]
            given[b] = given.pop(a)
            went.append(b)
    if went:
        notes.add("info", f"{old}.item", f"What was said about it went along: {', '.join(went)}.")


_OF_PIECE = re.compile(r"(?i)(.+?)[ _.-]+(colou?rs?|materials?|fabrics?|patterns?|print|graphic|text|condition|state|style|type|item)\s*$")


def _gathered(d):
    """{"top": "hoodie", "top_color": "black", "colors": {"shoes": "white"}, "shoes": "sneakers"} -> {"top": {"item": "hoodie", "color": "black"}, ...}: a key of its own about a garment that is named, too"""
    out = dict(d)

    def put(name, what, x):
        own = next((k for k in out if _key(k) == _key(name)), None)
        if own is None or isinstance(out[own], (list, tuple)) or out[own] in (None, False, "none", ""):
            return False
        piece = dict(out[own]) if isinstance(out[own], dict) else {} if out[own] is True else {"item": out[own]}
        out[own] = {re.sub(r"s$", "", what.lower().replace("colour", "color")): x} | piece
        return True

    for k, x in d.items():
        m = _OF_PIECE.fullmatch(str(k))
        if m and isinstance(x, str) and x and put(m[1], m[2], x):
            out.pop(k)
        elif _key(k) in ("colors", "colours", "color", "colour", "materials", "fabrics", "patterns") and isinstance(x, dict) and all([put(a, _key(k), b) for a, b in x.items()]):
            out.pop(k)
    return out


def _garment_text(k, v):
    """{"type": "jacket", "color": "black", "material": "leather"} or a plain value under a garment name -> words"""
    if isinstance(v, dict):
        d = {_key(a): b for a, b in v.items() if b not in (None, "", False)}
        main = " ".join(str(d[a]) for a in ("condition", "state", "fit", "color", "material", "fabric", "pattern", "style", "description", "type", "kind", "name", "item", "garment") if isinstance(d.get(a), (str, int, float)))
        v = main.replace("_", " ")
        if isinstance(on := d.get("print") or d.get("graphic") or d.get("logo") or d.get("motif"), str):
            v += f" with a {re.sub(r'(?i)^(?:an?|the) | (?:print|graphic|logo|motif)$', '', on)} print"
        if isinstance(on := d.get("text") or d.get("slogan") or d.get("lettering"), str):
            v += f' that says "{on}"'
    if v is True:
        return k
    v = _generic(str(v).replace("_", " "))
    own = _ck(k)
    if re.search(r"glass|goggle|spectacle|monocle", k.lower()):
        v = re.sub(r"(?i)\s+on (?:a |an |the |his |her |their )?(?:\w+ )?(?:chain|cord|string|strap|lanyard)s?\b", "", v)
    a, w, b = v.partition(" with ")
    if w and own in _slot_words() and not _ck_any(re.sub(r"(?i)\btight\b", " ", a)):  # jacket "black leather with studs"
        return f"{a} {k}{w}{b}"
    return v if _ck_any(re.sub(r"(?i)\b(?:tight|short|long|flat|light|platform)\b", " ", v)) or not own in _slot_words() else _generic(f"{v} {k}")


_CUT = {"tighter": -.35, "slimmer": -.35, "narrower": -.35, "smaller": -.3, "looser": .35, "baggier": .5, "wider": .35, "bigger": .35, "larger": .35, "roomier": .35}
_PIECE_FILL = frozenset("and with color colored colour coloured the her his their its that this all now instead completely totally entirely a an bit little lot much slightly way far more be is are looking".split())


def _on_now(V, slot):
    """What somebody wears there whose clothes nobody has named (outfit.look = auto): "make the shoes red" means these"""
    from . import needs
    from .outfit import library, wear

    seed = getattr(V.notes, "seed", 0)
    try:
        return next((it.id for it, _ in wear.chosen(needs._Person(needs._as_people(dict(V), seed), seed)) if library.SLOTS[it.slot][2] == slot), None)
    except Exception:  # noqa: BLE001 - without the wardrobe nobody wears anything
        return None


def _is_worn(noun, slot, V, ids):
    """Does this person wear such a thing: boots, an apron?"""
    worn = V.get(f"{slot}.item")
    e = ids.get(_in_look(V, slot, noun) or _on_now(V, slot) if worn == "auto" else worn)
    return e is not None and (_ck(noun) in e.words or _ck(noun) in HYPER.get(slot, ()))


def _same_piece(text, V, ids):
    """"jacket dark red", "the jeans black", "shoes a bit tighter" about somebody who wears one: the same piece in another colour, cloth or width, not another piece. None when a new one is meant"""
    from .outfit import wear

    state = re.compile(rf"(?i)\b(?:{'|'.join(wear.SAID)})\b")
    plain, muddy = state.sub(" ", text), bool(state.search(text))
    c, left = _colours(plain if muddy else text)
    w = [x for x in left.split() if x not in _PIECE_FILL]
    noun, slot = _head_noun(" ".join(x for x in w if x not in _CUT and x not in ("longer", "shorter")))
    if muddy and noun and slot and V.get(f"{slot}.item") not in ("none", None) and (same := {} if [_ck(x) for x in w] == [_ck(noun)] and _is_worn(noun, slot, V, ids) else _same_piece(plain, V, ids)) is not None:  # "muddy boots": the boots he has, with mud on them
        return same | wear.said(text, slot)
    if not noun or f"{slot}.color" not in V or V.get(f"{slot}.item") == "none":
        return None
    key = _ck(noun)
    if key == _ck("suit") and slot == "dress" and not re.match(r"(?:suit|tuxedo)", str(V["dress.item"] if V["dress.item"] != "auto" else _on_now(V, slot) or "suit")):  # a grey suit for the man in a jumpsuit is another garment
        return None
    rest = [x for x in w if _ck(x) != key]
    worn = V[f"{slot}.item"]
    if worn == "auto":
        worn = _in_look(V, slot, noun) or _on_now(V, slot)
    e = ids.get(worn)
    if e is None or not (key in e.words or key in HYPER.get(slot, ())) or len(rest) > 2:
        return None
    P, out = registry.params(), {f"{slot}.item": worn} if V[f"{slot}.item"] == "auto" else {}
    if (step := next((_SHADES[x] for x in rest if x in _SHADES), None)) and re.fullmatch(r"#[0-9a-fA-F]{6}", now := str(V[f"{slot}.color"] or _worn_colour(V, slot) or _made_in(worn))):  # "the jacket darker"
        out[f"{slot}.color"] = _shifted(now, step)
        rest = [x for x in rest if x not in _SHADES]
    cut = [x for x in rest if x in _CUT]
    if [x for x in rest if x in ("longer", "shorter")]:
        V.notes.add("warning", V.key, f"The length of '{e.label}' cannot be changed. Another cut: find(\"{'long' if 'longer' in rest else 'short'} {noun}\", kind=\"clothes\").")
        rest = [x for x in rest if x not in ("longer", "shorter")]
        if not rest and not c:
            return {}
    if cut and f"{slot}.fit" in V:
        p = P[f"{slot}.fit"]
        out[p.id] = round(min(max(V[p.id] + _CUT[cut[0]], p.min), p.max), 3)
        rest = [x for x in rest if x not in _CUT]
    if rest:  # "jacket leather": the cloth; "leather jacket" is another jacket
        if _ck(w[0]) != key:
            return None
        style = {k: x for k, x in pick(text, V, slot).style.items() if k in ("fabric", "pattern", "pattern_color") and f"{slot}.{k}" in V}
        said = " ".join(x for x in rest if x not in ("pattern", "print", "fabric", "cloth", "material"))
        for k, table in (("pattern", lx.PATTERNS), ("fabric", lx.MATERIALS)):  # "give the dress a floral pattern"
            g, left = _phrases(said, {_norm(a): b for a, b in table.items()})
            if g and not left.strip() and f"{slot}.{k}" in P and g[0][1] in P[f"{slot}.{k}"].choice_ids:
                style.setdefault(k, g[0][1])
        if not style:
            return None
        out |= {f"{slot}.{k}": x for k, x in style.items()}
    for (_, h), k in zip(c, ("color", "color2", "color3")):
        if f"{slot}.{k}" in V:
            out[f"{slot}.{k}"] = h
    return out if len(out) > (V[f"{slot}.item"] == "auto") else None


def _undone(x):
    """"open denim shirt" hangs open over what is below it, like the open flannel shirt, but plain"""
    return _UNDONE.sub(r"solid \1open flannel shirt", x) if isinstance(x, str) else x


_UNDONE = re.compile(r"(?i)\b(?:open|unbuttoned|undone) ((?:(?!(?:plaid|check|checked|checkered|flannel|tartan|lumberjack|collar|neck|with|and|over|under|hawaiian|floral|striped)\b)[a-z-]+ ){0,3})(?:shirt|button[- ]?(?:up|down)(?: shirt)?)\b")


@macro("clothes", "clothing", "outfit", "wearing", "garments", "attire", "wardrobe", "clothing items", "apparel", "dressed in", "wears", "costume description", "accessories", "accessory", "jewelry", "gear", "equipment", "clothing style", "outfit style", "fashion", "fashion style",
       rank=5, dicts=True, doc="What the person wears: words, a list, or one entry per garment", example={"top": "white t-shirt", "bottom": "blue jeans", "shoes": "sneakers"}, sets=("outfit.look", "top.item", "bottom.item", "dress.item", "jacket.item", "shoes.item"))
def _clothes(value, V, quiet=False):
    P = registry.params()
    if not quiet:
        value = details.clean(value, V.notes, slot_of)
        value = [_undone(x) for x in value] if isinstance(value, (list, tuple)) else _undone(value)
    if isinstance(value, str):  # "a black tracksuit"
        value = hear.worn(re.sub(r"(?i)^\s*(?:(?:wearing|dressed in|he wears|she wears|they wear) )?(?:an? |the |his |her |their |some )(?=\w)", "", value))
        if not quiet and (by := _whole_outfit(value, V)) is not None:
            V.told = True
            return by
    one_ = value[0] if isinstance(value, (list, tuple)) and len(value) == 1 else value
    if not quiet and isinstance(one_, str) and (dyed_ := _own_uniform(one_, V)):
        V.told = True
        return dyed_
    if value is None or value is False or isinstance(value, str) and _norm(value) in ("none", "naked", "nude", "nothing", "no clothes", "underwear", "underwear only", "undressed", "no"):
        if value not in (None, False) and _norm(value) in ("naked", "nude", "undressed"):
            V.notes.add("warning", V.key, "Base underwear is always worn.")
        return {"outfit.look": "underwear"} | {k: "auto" for k in P if k.endswith(".item") and k.split(".")[0] not in ("underwear", "undertop")}
    if isinstance(value, str) and _norm(value) in _AUTO:
        V.say("Everyday clothes that fit the person are chosen automatically.")
        return {"outfit.look": "auto"}
    if isinstance(value, str) and not quiet and (hues := _one_colour(value)):  # "all black", "green clothes": what is worn gets these colours (hm/needs.py)
        V.notes.dye = hues
        V.told = True
        return {}
    if not quiet and isinstance(value, (list, tuple)) and len(value) == 1 and isinstance(value[0], str):  # ["school uniform"]
        value = value[0]
        if (by := _whole_outfit(value, V)) is not None:
            V.told = True
            return by
    out = {}
    if not quiet and isinstance(value, str):  # "tee with a wolf print", "hoodie that says HELLO"
        value, out = _prints(value)
    elif not quiet and isinstance(value, (list, tuple)):
        got = [_prints(x) if isinstance(x, str) else (x, {}) for x in value]
        value, out = [x for x, _ in got], {k: y for _, d in got for k, y in d.items()}
    todo = []  # (text, slot asked for)
    if isinstance(value, dict):
        for k, v in (value if quiet else _gathered(value)).items():
            if f"outfit.{k}" in P and (P[f"outfit.{k}"].kind != "choice" or str(v) in P[f"outfit.{k}"].choice_ids):
                out[f"outfit.{k}"] = v
                continue
            if k in P:
                out[k] = v
                continue
            if isinstance(v, str) and _norm(v) in ("same", "unchanged", "keep", "as before", "as is", "no change"):
                continue
            word = _key(k)
            if word in ("accessory", "extra", "other", "item", "piece", "jewelry", "style", "description", "outfit", "type", "main", "layer", "color", "theme") and word not in ("layer",):
                if word == "color":
                    continue
                if isinstance(v, str) and not quiet and (by := _whole_outfit(v, V)) is not None:
                    out = by | out  # the garments that are named win
                    continue
                todo += [(x if not isinstance(x, dict) else _garment_text("", x), None) for x in (v if isinstance(v, (list, tuple)) else [v]) if x]
                continue
            slot = _slot_words().get(_ck(k)) or (k if f"{k}.item" in P else {"upper": "top", "upper body": "top", "torso": "top", "lower": "bottom", "lower body": "bottom", "legs": "bottom", "leg": "bottom", "head": "hat", "feet": "shoes", "foot": "shoes", "hands": "gloves", "hand": "gloves", "face": "mask", "eyes": "glasses", "neck": "neckwear", "full body": "dress", "body": "dress", "outer": "jacket", "outerwear": "jacket", "mid": "layer", "inner": "top", "waist": "belt", "one piece": "dress"}.get(word))
            if v is None or v is False or isinstance(v, str) and _norm(v) in ("none", "no", "nothing", ""):
                if slot:
                    out[f"{slot}.item"] = "none"
                continue
            if f"{slot}.item" in P and isinstance(v, str) and v in P[f"{slot}.item"].choice_ids:
                out[f"{slot}.item"] = v
                continue
            for x in v if isinstance(v, (list, tuple)) else [v]:
                todo.append((_garment_text(k, x), slot))
    elif isinstance(value, (list, tuple)):
        for x in value:
            by = None
            if isinstance(x, str) and not quiet and len(value) > 1:
                by = _whole_outfit(x, V)
                by = _costume(x, V) or None if by is None else by
            if by is not None:
                out |= by
                continue
            if isinstance(x, dict):
                d = {_key(a): b for a, b in x.items()}
                out_slot = _slot_words().get(_ck(str(d.get("slot") or d.get("category") or "")))
                todo.append((_garment_text(str(d.get("slot") or d.get("category") or ""), x), out_slot))
            else:
                todo += [(p, None) for p in (_pieces(x) if not quiet else [x])]
    else:
        whole = best(value, _looks_for(V, value), .72)
        if whole and not quiet and len(p := _pieces(value)) > 1 and all(_head_noun(x)[0] for x in p):  # "white t-shirt and blue jeans": two garments in these colours
            whole = None
        if whole and _head_noun(value)[0] and not whole.title <= set(_tokens(value)):  # "jeans" is one garment and not the outfit "Blazer and jeans"
            whole = None
        if whole:
            return {"outfit.look": whole.id} | out
        by = None if quiet else _costume(value, V)
        if by is not None:
            return {"outfit.look": "auto"} | by | out
        value = _generic(value)
        todo = [(p, None) for p in ([x.strip() for x in value.split(",")] if quiet else _pieces(value))]
    if not quiet and isinstance(value, dict):
        for i, (text, slot) in enumerate(todo):
            t, got = _prints(str(text))
            if got:
                todo[i], out = (t, slot), out | got
    failed, taken = [], {}
    if not quiet:
        V.notes.clothes = [*getattr(V.notes, "clothes", ()), *(_norm(t) for t, _ in todo)]  # hm/needs.py: a tricorn asks for the rest of a pirate
    ids = {e.id: e for e in _wardrobe()}
    for text, slot in todo:
        if not str(text).strip():
            continue
        trim = None
        if (m := re.search(r"(?i)\b((?:(?:dark|light|bright|pale|deep) )?[a-z]+)[ -]trimmed\b", str(text))) and (trim := registry.named_color(m[1].lower())):  # "blue gold-trimmed uniform"
            text = re.sub(r"\s{2,}", " ", str(text)[:m.start()] + str(text)[m.end():]).strip()
        same = _same_piece(str(text), V, ids) if V.relative and not quiet else None
        if same is not None:
            out |= same
            V.told = True
            continue
        bare = next((s for rx, s in _BARE if rx.fullmatch(_norm(text))), None)
        if bare and not quiet:
            over = {_head_noun(_norm(str(t)))[1] for t, _ in todo if t != text}  # "green jacket, no shirt": the jacket stays
            out |= {f"{s}.item": "none" for s in bare if s not in ("jacket", "layer") or s not in over}
            continue
        if not quiet and (m := re.fullmatch(r"(?:no|without|minus|sans)(?: (?:an?|any|the))? ([a-z -]+)", _norm(text))):  # "navy suit, no tie"
            kind = hear._slot(m[1])
            for one in kind if isinstance(kind, tuple) else (kind,):
                if f"{one}.item" in P:
                    out[f"{one}.item"] = "none"
            V.told = True
            continue
        if not quiet and re.search(r"(?i)[a-z]['\u2019]s? (?:dress|gown|uniform|outfit|clothes|costume|attire|garb|livery)\s*$", str(text)) and (got := _role_look(text, V)):  # "black maid's dress"
            out |= got
            V.told = True
            continue
        if not quiet and (_head_noun(str(text))[0] or "").split()[-1:] == ["belt"] and "gi_jacket" in (out.get("top.item"), V["top.item"], worn_by_look(V, "top.item") if V["top.item"] == "auto" else None) and (hue := _colours(str(text))[0]):
            out["top.color2"] = hue[0][1]  # the black belt of a karate master is sewn to his gi
            V.told = True
            continue
        if not quiet and slot in (None, "gloves") and (m := re.fullmatch(r"(.*?)\bgloves?", _norm(text))) and {"medic", "hospital"} & _tags_of(V.get("outfit.look", "auto")) and not _colours(m[1])[1].strip():
            text = f"{m[1]} medical gloves".strip()  # the blue gloves of a paramedic are no leather gloves
        got = None if quiet else _own_uniform(text, V, trim) or _made(text, V)
        if got:
            out |= got
            if trim:
                out |= {f"{c[:-6]}.color2": trim for c in got if c.endswith(".color") and f"{c[:-6]}.color2" in P and f"{c[:-6]}.color2" not in got}
            taken |= {c[:-5]: None for c in got if c.endswith(".item")}
            continue
        if str(text).strip().replace(" ", "_") in ids:
            e = ids[str(text).strip().replace(" ", "_")]
            p = Pick(e, e.slot, {}, [])
        else:
            p = pick(text, V, slot)
            if p.item is None and slot:
                p = pick(text, V)
            mine = None if quiet or V.relative or not p.slot or out.get("outfit.look", V["outfit.look"]) != V["outfit.look"] else _own_piece(text, p.slot, V)  # "widow, victorian gown, veil": the gown has brought another outfit
            if mine is None and p.slot == "layer" and not quiet and not V.relative and (under := _own_piece(text, "top", V)):  # the checked shirt of a farmer is worn under his dungarees
                mine, p = under, dataclasses.replace(p, slot="top")
            if mine and mine is not p.item and mine.id != (p.item and p.item.id):
                hue = _colours(str(text))[0]  # "navy suit" is the name of another suit: the one of the outfit has to be dyed
                p = dataclasses.replace(p, item=mine, exact=True, style={k: x for k, x in p.style.items() if k == "color"} or ({"color": hue[0][1]} if hue else {}))
            if not quiet and not p.exact and p.item is not None and (job := _piece_of_job(text, V)):
                p = dataclasses.replace(p, item=job[0], exact=True, style=job[1])
            if not mine and not quiet and not V.relative and p.slot and not p.exact and p.item is not None and not any(p.item.id in ids_.split() and re.search(rx, _norm(text)) for rx, ids_, _ in lx.STANDINS) and (near := _own_piece(text, p.slot, V, loose=True)):  # the beaded dress of a flapper: nothing is called so, but her outfit has a dress
                p = dataclasses.replace(p, item=near)
            if not mine and not quiet and not p.exact and p.item is not None and (m := re.fullmatch(r"(.+?) with ([^,]+)", str(text).strip())) and (q := pick(m[1], V, slot or p.slot)).exact and q.item:  # "round glasses with notebook"
                p = q
                V.notes.add("info", V.key, f"'{m[2]}' was left out: {q.item.label} comes without it.")
            if p.slot == "armor" and V.get("outfit.look") == "samurai" and p.item and p.item.id == "armor_leather" and not quiet:
                V.notes.add("warning", V.key, "There is no Japanese armour in the wardrobe: leather armour (armor.item=armor_leather) stands in for it.")
            if trim and p.item and f"{p.slot}.color2" in P:
                out[f"{p.slot}.color2"] = trim
            if mine and not p.style:  # it is worn already, in the colours of the outfit
                from .outfit import wear

                out |= wear.said(text, p.slot)  # "muddy boots"
                V.notes.own = {*getattr(V.notes, "own", ()), p.slot}  # and stays there: hm/needs.py
                V.told = True
                continue
        if p.item is None or quiet and not p.good:
            look = None if quiet or p.noun else best(text, _looks_for(V, text), .6)
            if look:
                out["outfit.look"] = look.id
            elif not quiet:
                failed.append((text, p))
            continue
        _shade(text, p)
        if not p.exact and not quiet:
            V.notes.add("warning", V.key, f"There is no '{re.sub(r'(?i)(hair|flower)(ribbon|flower|crown)', lambda m: m.group(1) + ' ' + m.group(2), str(text).strip())}' in the wardrobe. The closest is '{p.item.label}' ({p.slot}.item={p.item.id}).")
        if p.slot in taken and p.slot in ("gloves", "shoes") and taken[p.slot] is not None:  # boxing gloves and hand wraps
            if taken[p.slot].item.id != p.item.id and not quiet:
                V.notes.add("info", V.key, f"'{str(text).strip()}' was left out: {taken[p.slot].item.label} are worn there.")
            continue
        if p.slot in taken:  # two things for one slot: the second is worn on top as an extra piece
            out.setdefault("outfit.extra", list(V["outfit.extra"]))
            out["outfit.extra"] = [*out["outfit.extra"], {"item": p.item.id} | {k: x for k, x in p.style.items() if k in ("color", "color2", "fabric", "pattern")}]
            continue
        taken[p.slot] = p
        out |= _wear(p)
        if not quiet and re.search(r"(?i)\b(?:sheer|see[- ]?through|transparent|unlined)\b", str(text)):
            out["outfit.lining"] = "off"
        if "color" not in p.style and not quiet and _colours(str(text))[0] and _dyed_by_look(p.item.id, p.slot, V.get("outfit.look")):  # "a black dress" that this outfit wears in blue
            out[f"{p.slot}.color"] = _made_in(p.item.id)
        if not quiet:  # "ripped jeans", "tee with a wolf print", "muddy boots"
            from .outfit import wear

            out |= wear.said(text, p.slot)
    if taken and not quiet and not failed and set(taken) <= {"underwear", "undertop"}:
        if _key(V.key) in ("top", "shirt", "upperbody", "upper"):  # a sports bra worn as the top
            out |= {f"{s}.item": "none" for s in ("top", "layer", "jacket")}
        elif not V.relative:
            out["outfit.look"] = "underwear"
    if taken and not quiet:  # what was picked decides; a look that was set before must not add a dress on top
        now = getattr(V.notes, "asked", ())  # what other keys of this very call have chosen stays: overalls and a T-shirt
        if ("top" in taken or "bottom" in taken) and "dress" not in taken and V["dress.item"] not in ("auto", "none") and "dress.item" not in now:
            out["dress.item"] = "auto"
        if "dress" in taken:
            for s in ("top", "bottom"):
                if s not in taken and V[f"{s}.item"] not in ("auto", "none") and f"{s}.item" not in now:
                    out[f"{s}.item"] = "auto"
        if V.relative and "dress" in taken or V.relative and isinstance(value, (list, tuple, dict)) and {"top", "bottom"} <= set(taken):  # other clothes from head to foot: the waistcoat over the old shirt goes with it
            gone = [s for s in ("layer", "jacket", "armor", "neckwear") if s not in taken and f"{s}.item" not in out and f"{s}.item" not in now and (V[f"{s}.item"] not in ("auto", "none"))]
            out |= {f"{s}.item": "none" for s in gone}
            if gone:
                V.notes.add("info", V.key, f"What was worn over the old clothes came off with them: {', '.join(gone)}. Name it to keep it.")
    for text, p in failed:
        s = p.slot or "clothes"
        near = [e.id for e in p.near] or [e.id for e in ranked(text, [e for e in _wardrobe() if not p.slot or e.slot == p.slot], 4) if e.score >= .4]
        V.notes.add("error" if not out and not p.noun else "warning", V.key, f"Nothing in the wardrobe fits '{text}'." + (f" Closest: {', '.join(near)}." if near else "") + _in_a_pose(text) + _all_there_is(p.slot))
    V.told = V.told or (not out and bool(failed))
    return out


_WHOLE = re.compile(r"\b(uniform|outfit|costume|attire|clothes|clothing|gear|getup|garb|dress code|look|style|fashion|aesthetic|wardrobe|streetwear|wear)s?$")


@macro("outfit color", "outfit colors", "clothes color", "clothes colors", "clothing color", "clothing colors", "costume color", "uniform color", "garment color", "wardrobe color", "color scheme", "outfit palette", "outfit color scheme", rank=6,
       doc="One colour or two for the clothes that are worn, or a step: darker, lighter, brighter, duller", example="dark green", sets=("top.color", "bottom.color", "dress.color", "jacket.color"))
def _outfit_colour(value, V):
    text = ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else " and ".join(map(str, value.values())) if isinstance(value, dict) else str(value)
    V.told = True
    if (step := _SHADES.get(_norm(re.sub(r"(?i)\b(?:a bit|a little|much|slightly|clothes|clothing|colou?rs?)\b", " ", text)))):
        V.notes.shade = step  # hm/needs.py: a step from the colours that are worn
    elif hues := _one_colour(text):
        V.notes.dye, V.notes.dye_main = hues, not hues[1] and len(hues[0]) == 1  # a green suit keeps its white shirt
    else:
        return V.fail(f"{_short(value)} is no colour for clothes. For example \"dark green\", \"black and gold\", \"darker\".")
    return {}


def _shifted(hue, step):
    """A colour made darker, lighter, brighter or duller"""
    import colorsys

    h, l, s = colorsys.rgb_to_hls(*(int(hue[i:i + 2], 16) / 255 for i in (1, 3, 5)))
    l, s = {"darker": (l * .55, s), "lighter": (1 - (1 - l) * .6, s), "brighter": (l + (.5 - l) * .35, min(1, s * 1.5 + .1 * (s > .06))), "duller": (l, s * .5)}[step]
    return "#" + "".join(f"{round(255 * x):02x}" for x in colorsys.hls_to_rgb(h, l, s))


def _role_look(text, V):
    """'king', '1920s gangster outfit', 'black SWAT gear', 'medieval clothes' -> the outfit of that role or time, or None when the text names anything else"""
    who, left = roles.find(str(text).replace("_", " "))
    w = re.sub(r"['\u2019]", "", str(text).lower()).split()
    if w and w[-1].endswith("s") and w[-1][:-1] in roles.names() and _head_noun(str(text))[0]:  # "aviators", "white trainers", "grey joggers", "silk boxers": things to wear and not somebody
        return None
    if not who and len(w) > 1 and w[-1] in ("dress", "gown", "robe", "robes", "suit", "uniform", "outfit", "clothes", "costume", "attire", "garb", "livery"):  # "a black maid's dress"
        i = next((i for i in range(len(w) - 1) if w[-2].endswith("s") and " ".join(w[i:-1])[:-1] in roles.names()), None)
        if i is not None:
            who, left = roles.find(" ".join(w[i:-1])[:-1] + " outfit")[0], " ".join(w[:i])
            if w[-1] in ("dress", "gown") and V.male:
                V = Values(dict(V) | {"identity.sex": 0.0}, V.notes, V.key)
    if not who:
        return None
    hue, left = _colours(_norm(left))
    if [w for w in _norm(_WHOLE.sub("", _norm(left))).split() if w not in _SKIP and w not in _PEOPLE and w not in ("full", "typical", "traditional", "classic", "authentic", "simple", "complete", "standard", "dress", "robe", "suit", "whole")]:
        return None
    seed, race = getattr(V.notes, "seed", 0), V.get("fantasy.race", "none")
    era = who.era or getattr(V.notes, "era", None)
    if not who.role and era == "victorian" and not V.male and w[-1] in ("dress", "gown"):
        return {"outfit.look": "victorian_dress_her"} | ({"dress.color": hue[0][1]} if hue else {})
    look = roles.look(who.role, era, V.male, seed, race) if who.role else roles.era_look(era, V.male, seed)
    if not look:
        return None
    from .outfit import library, looks

    wear = looks.table().get(look, {}).get("wear", {})
    main = [s for s in (("one_piece",) if "one_piece" in wear else ("outer", "bottom") if "outer" in wear else ("top", "bottom")) if s in wear]
    return {"outfit.look": look} | ({f"{library.SLOTS[s][2]}.color": hue[0][1] for s in main} if hue else {})


def _whole_outfit(text, V):
    """'elegant clothes', 'a dirty winter outfit', 'traditional Korean dress' (hm/dressed.py) -> controls, or None"""
    got = dressed.wear(text, V.male, getattr(V.notes, "era", None), V.get("fantasy.race", "none"), getattr(V.notes, "seed", 0), getattr(V.notes, "role_look", None),
                       max(dressed._FOLK, key=lambda k: V.get(f"identity.{k}", 0)))
    if got is None:
        return None
    out, tell, fit = got
    for t in tell:
        V.notes.add("warning", V.key, t)
    if fit is not None:
        V.notes.fit = fit  # whatever is worn in the end gets it (hm/needs.py)
    return out


def _dyed_look(look, hues):
    """'a red spacesuit', 'green knight armour': the piece one sees first takes the colour"""
    from .outfit import looks

    w = looks.table().get(look, {}).get("wear", {})
    slot = next((s for s in ("armor", "outer", "one_piece") if s in w), None)
    if not hues or look == "underwear":
        return {}
    return {f"{s}.color": hues[0][1] for s in (({"outer": "jacket", "one_piece": "dress"}.get(slot, slot),) if slot else ("top", "bottom")) if f"{s}.color" in registry.params()}


def _costume(text, V):
    """'police uniform', 'medieval peasant clothes', 'cyberpunk': what a role wears, or pieces that share a style. None when it names garments."""
    n = _norm(text)
    by = _role_look(text, V)
    if by:
        return by
    look = next((lx.LOOK_NAMES[x] for x in (n, _norm(_colours(n)[1])) if x in lx.LOOK_NAMES), None)
    if look and "|" in look:  # what a queen and a king wear
        look = look.split("|")[V["identity.sex"] >= .5]
    if look and (look := _for_sex(look, V)) in registry.params()["outfit.look"].choice_ids:
        return {"outfit.look": look} | _dyed_look(look, _colours(n)[0])
    whole = _WHOLE.search(n)
    t = _WHOLE.sub("", n).strip()
    if not t or "," in str(text) or not whole and _head_noun(n)[0]:
        return None
    hue, plain = _colours(t)
    plain = _norm(plain)

    def dyed(got):  # "white medical uniform"
        return got | {f"{s}.color": hue[0][1] for s in ("top", "bottom", "dress", "jacket") if hue and got.get(f"{s}.item") not in (None, "none", "auto") and f"{s}.color" not in got}

    r = role_in(t) or (next((r for r in lx.ROLES if r.split()[0] == plain), None) if whole else None)  # "basketball uniform"
    if r and (whole or _key(r) in (_key(t), _key(plain))):
        W = Values(dict(V), registry.Notes(), V.key)
        got = _clothes(lx.ROLES[r][1].get("wear", ""), W, quiet=True)
        if got:
            return dyed(got)
    got = style_pieces(t, V)
    if got and not whole and len(_norm(t).split()) > 3:
        return None
    return dyed(got) if got else None


STYLES = {"swimwear": "swim beach", "swimming": "swim beach", "swim": "swim beach", "western": "western country cowboy", "futuristic": "sci_fi cyberpunk", "scifi": "sci_fi", "sci fi": "sci_fi", "science fiction": "sci_fi", "goth": "gothic goth", "gothic": "gothic goth", "smart casual": "office business", "business casual": "office business", "post apocalyptic": "post_apocalyptic survivor", "apocalyptic": "post_apocalyptic survivor", "wasteland": "post_apocalyptic survivor", "bohemian": "boho hippie", "boho": "boho hippie", "hippie": "hippie boho 1970s", "sporty": "sport gym", "sports": "sport gym", "gym": "gym sport", "workout": "gym sport", "athletic": "sport gym", "street": "street casual", "urban": "street casual", "fantasy": "fantasy medieval", "medieval": "medieval peasant fantasy", "peasant": "peasant medieval", "victorian": "vintage steampunk", "retro": "retro vintage", "vintage": "vintage retro", "military": "soldier army trooper", "tactical": "trooper soldier sci_fi", "party": "party", "beach": "beach swim", "summer": "summer", "winter": "winter", "elegant": "elegant evening formal", "formal": "formal elegant", "wedding": "wedding", "disco": "disco 1970s party", "medical": "doctor nurse hospital", "tribal": "barbarian", "rock": "rock punk", "metal": "rock punk biker", "grunge": "rock punk", "noir": "1940s vintage formal"}


def style_pieces(text, V):
    """An outfit out of garments that carry a style as a tag: 'steampunk', 'medieval', '1970s'."""
    n = _norm(text).replace("-", " ")
    pool = _wardrobe()
    known = {t for e in pool for t in e.tags}
    tags = next((v.split() for k, v in sorted(STYLES.items(), key=lambda x: -len(x[0])) if re.search(rf"\b{k}\b", n)), None) or [t for t in known if re.search(rf"\b{re.escape(t.replace('_', ' '))}\b", n) or t == n.replace(" ", "")]
    tags = [t for t in tags if t in known]
    if not tags:
        return {}
    male = V.male

    def top(slot):
        c = []
        for e in pool:
            if e.slot != slot or e.cut in ("male", "female") and (e.cut == "male") != male or male and slot in ("dress", "bottom") and re.search(r"dress|skirt|gown|kilt|bikini|swimsuit|leotard", e.id):
                continue
            hit = next((i for i, t in enumerate(tags) if t in e.tags), None)
            if hit is not None:
                c.append((hit, zlib.crc32((e.id + str(V.get("seed", ""))).encode()), e))
        return min(c, key=lambda x: x[:2]) if c else None

    out, whole, t, b = {}, top("dress"), top("top"), top("bottom")
    if whole and (not (t and b) or whole[0] < min(t[0], b[0])):
        out["dress.item"] = whole[2].id
    else:
        for s, x in (("top", t), ("bottom", b)):
            if x:
                out[f"{s}.item"] = x[2].id
    for s in ("shoes", "jacket", "layer", "armor", "hat"):
        x = top(s)
        if s == "hat" and not {"winter", "western", "steampunk", "police", "soldier", "army"} & set(tags):
            continue
        if x and x[0] == 0 and not (s == "layer" and "jacket.item" in out):
            out[f"{s}.item"] = x[2].id
    if "bottom.item" in out and "top.item" not in out and "dress.item" not in out and any(e.id == "tshirt" for e in pool):
        out["top.item"] = "tshirt"
    return out


def _garment_macro(value, V):
    """{"boots": "black leather"}, {"hat": True}, {"tie": None}: the key names the garment."""
    key = str(V.key).split(".")[-1]
    slot = _slot_words().get(_ck(key))
    if value is None or value is False or isinstance(value, str) and _norm(value) in ("none", "no", "nothing", "without", "off", "remove", "removed", "take off", "gone", "false", "0"):
        return {f"{slot}.item": "none"} if slot else {}
    if V.relative and slot and isinstance(value, str) and V.get(f"{slot}.item") not in (("none",) if slot in ("top", "bottom", "shoes") else ("none", "auto")) and f"{slot}.color" in V:  # {"shirt": "blue"}: the shirt that is worn gets blue
        c, left = _colours(value)
        if c and not [w for w in left.split() if w not in ("and", "with", "color", "colored", "a", "the")]:
            return {f"{slot}.color": c[0][1]} | ({f"{slot}.color2": c[1][1]} if len(c) > 1 and f"{slot}.color2" in V else {})
    on = value is True or isinstance(value, str) and _norm(value) in ("on", "yes", "true", "worn", "wearing", "wears one")
    mine = _in_look(V, slot, key) if on or isinstance(value, str) else None
    if mine:  # {"outfit": "swimmer", "goggles": "on"}, {"outfit": "chef", "hat": "black"}: the one that belongs to the outfit
        c, left = ([], "") if on else _colours(value)
        if on or c and not [w for w in left.split() if w not in ("and", "with", "color", "colored", "a", "the")]:
            return {f"{slot}.item": mine} | ({f"{slot}.color": c[0][1]} if c else {})
    value = True if on else value
    if slot == "piercing" and isinstance(value, (str, list, tuple)):
        vs = [re.sub(r"(?i)^\s*(?:pierced )?nose\s*(?:piercings?|studs?)?\s*$", "nose ring", str(x)) for x in (value if not isinstance(value, str) else re.split(r"[,;]|\band\b", value))]
        value = vs
        ears = [x for x in vs if re.search(r"\b(?:ears?|earlobes?|lobes?|helix|tragus|cartilage)\b", x.lower())]
        if ears:
            rest = [x for x in vs if x not in ears and x.strip()]
            return {"earrings.item": "earrings_studs"} | (_garment_macro(rest, V) if rest else {})
    if slot == "belt" and isinstance(value, str):
        c, left = _colours(value)
        if c and not left.strip() and not any(re.search(rf"\b{_norm(c[0][0])}\b", _norm(e.label)) for e in _choice_entries("belt.item")):
            value = f"leather {value}"
    if _ck(key) in ("uniform", "costume") and isinstance(value, str) and _head_noun(value)[0] and not _WHOLE.search(_norm(value)) and not roles.find(value)[0]:  # "navy skirt suit"
        return _clothes(value, V)
    if _ck(key) in ("uniform", "costume") and isinstance(value, str):
        got = _costume(f"{value} {_norm(key)}" if _ck(key) not in _ck(value) else value, V)
        if got:
            return {"outfit.look": "auto"} | got
    return _clothes([_garment_text(_norm(key), x) for x in (value if isinstance(value, (list, tuple)) else [value])], V)


_GARMENT = Macro("garment", _garment_macro, 5, "One garment: colour, material and kind in words", "black leather", (), True)


def fit_choice(pid, v, vals, notes):
    """A value that is not one of the options: match it by words. Returns {control: value} (the control itself included) or None."""
    P = registry.params()
    p = P[pid]
    n = _key(v)
    if v in p.choice_ids or not n or any(n in (_key(c[0]), _key(c[1])) for c in p.choices) or n in ("no", "off", "without", "nothing", "false", "auto", "automatic", "default", "random"):
        return {pid: "auto"} if n in ("automatic", "default", "random") and "auto" in p.choice_ids else None
    V = Values(vals, notes, pid)
    before = len(notes.errors)
    head, _, tail = pid.partition(".")
    if tail == "item":
        got = _clothes([v], V) if _ck_any(v) else _clothes({head: v}, V)
    elif pid == "hair.style":
        got = _hair(v, V)
    elif pid in ("hair.color", "brows.color", "lashes.color", "beard.color"):
        c, _ = _hair_colour(v)
        got = {f"{head}.{k}": x for k, x in c.items()}
    elif pid in ("eyes.color", "eyes.right_color"):
        c = _eye_colour(_norm(v) if "#" not in v else v, V)
        got = ({pid: c["eyes.color"]} | ({"eyes.color_outer" if pid == "eyes.color" else "eyes.right_custom": c["eyes.color_outer"]} if "eyes.color_outer" in c else {})) if c else {}
    elif pid == "beard.style":
        got = _beard(v, V)
    elif pid == "skin.tone":
        got = _skin(v, V)
    elif pid == "makeup.look":
        got = _makeup(v, V)
    elif pid == "outfit.look":
        got = _clothes(v, V)
    elif pid == "expression.mood":
        got = _mood(v, V)
    elif pid == "pose.name":
        got = _pose(v, V)
    elif pid == "eyeshadow.style":
        got = _eyeshadow(v, V)
    elif pid == "eyeliner.style":
        got = _eyeliner(v, V)
    elif pid == "face_paint.design":
        got = _facepaint(v, V)
    elif re.fullmatch(r"tattoo\d\.place", pid):
        q = _tattoo_place(_norm(v), V, set())
        got = {pid: q} if q else {}
    elif tail == "fabric":
        g, _ = _phrases(v, {_norm(k): x for k, x in lx.MATERIALS.items()})
        got = {pid: g[0][1]} if g and g[0][1] in p.choice_ids else {}
    elif tail == "pattern":
        g, _ = _phrases(v, {_norm(k): x for k, x in lx.PATTERNS.items()})
        got = {pid: g[0][1]} if g and g[0][1] in p.choice_ids else {}
    else:
        got = {}
    if not got and len(notes.errors) == before:
        part = head if head in lx.PARTS else next((q for q, (_, _, heads) in lx.PARTS.items() if head in heads), None)
        e = best(v, _choice_entries(pid), .6)
        got = {pid: e.id} if e else shape_words(part, v, V)[0] if part else {}
    if not got:
        return {pid: vals[pid]} if any(m["param"] == pid and m["level"] != "info" for m in notes) else None
    if not V.told:
        notes.add("info", pid, f"{_short(v)} became {_list(got)}.")
    got.setdefault(pid, vals[pid])
    return got


# ---------------------------------------------------------------- search
def leads(query):
    """Controls behind a plain-word key, most telling first: 'build' -> body.bmi, body.muscle ..."""
    t = _key(query)
    m = MACROS.get(t)
    if m is None:
        q = _SHAPE_KEY.match(t).group(1)
        part = _part_words().get(t) or _part_words().get(q)
        m = _part_macro(part) if part else None
    if m is not None and m.sets:
        return list(m.sets)
    if _ck(t) in _slot_words():
        return [_slot_words()[_ck(t)] + ".item"]
    out = [p for p in _option_names().get(" ".join(sorted(_tokens(query))), ())][:3]
    moods, rest = lx.MOODS | lx.MOOD_WORDS, [w for w in t.split() if w not in ("face", "look", "looking", "expression", "mood", "facial", "a", "an", "the", "very")]
    if rest and " ".join(rest) in moods and rest != t.split():  # "angry face", "sad look"
        out.insert(0, "expression.mood")
    c, rest = _colours(query)
    rest = " ".join(x for x in _norm(rest).split() if x not in _STOP)
    if c and rest:  # "red lips", "blue shirt": the colour of that thing
        part = _part_words().get(_key(rest))
        pid = "lipstick.color" if part == "lips" else f"{part}.color" if part else registry.locate(rest + " color") or _slot_words().get(_ck(rest), "") + ".color"
        if pid in registry.params():
            out.append(pid)
    return out


@functools.lru_cache(maxsize=1)
def _option_names():
    """The words of every option with a name of its own -> the controls that offer it: "arm cross" -> pose.name"""
    out = {}
    for p in registry.params().values():
        if p.kind == "choice" and not re.search(r"\.(fabric|pattern)$|^(tattoo[2-4]|toenails)\.", p.id):
            for e in _choice_entries(p.id):
                for n in {" ".join(sorted(_tokens(e.label))), " ".join(sorted(_tokens(e.id.replace("_", " "))))}:
                    if n and e.id not in ("none", "auto", "natural"):
                        out.setdefault(n, []).append(p.id)
    return {k: tuple(dict.fromkeys(v)) for k, v in out.items() if len(set(v)) < 4}


def options_like(query, p, limit=6):
    """The options of a choice that a search names: "ponytail" -> ["low_ponytail", "high_ponytail" ...]"""
    if p.kind != "choice":
        return []
    es = _choice_entries(p.id)
    own = {_ck(w) for w in f"{p.id} {p.label} {' '.join(p.aliases)}".replace(".", " ").replace("_", " ").split()}
    q = " ".join(w for w in _tokens(query) if w not in own and w not in _STOP)
    return [e.id for e in ranked(q, es, limit) if e.score >= .5 and e.id not in ("none", "auto")] if q else []


@functools.lru_cache(maxsize=4096)
def related(w):
    return tuple((k, float(s)) for k, s in (x.split(":") for x in lx.SEARCH.get(w, "").split()))


def thumbnail(pid, value):
    """Path of a small picture of an option, or None."""
    from pathlib import Path

    D = registry.ROOT / "data"
    head, _, tail = pid.partition(".")
    tries = [D / "outfit" / "items" / str(value) / "thumb.jpg"] if tail == "item" else [D / "outfit" / "looks" / f"{value}.jpg", D / "outfit" / "thumbs" / f"{value}.jpg"] if pid == "outfit.look" else [D / "presets" / f"{value}.jpg", D / "presets" / "thumbs" / f"{value}.jpg"] if pid == "preset" else []
    tries += [D / "thumbs" / pid / f"{value}.jpg", D / "thumbs" / f"{pid}.{value}.jpg", D / head / "thumbs" / f"{value}.jpg", D / head / "thumbs" / pid / f"{value}.jpg", D / head / "thumbs" / tail / f"{value}.jpg"]
    return next((str(t) for t in map(Path, tries) if t.exists()), None)


def _row(e, kind):
    d = {"id": e.id, "label": e.label, "kind": kind, "set": e.set, "score": round(e.score, 2)}
    if kind == "motions":  # no part of a person: film(ch, motion="walk")
        d["motion"] = d.pop("set")["motion"]
    if e.tags and kind in ("roles", "eras"):
        d["also_called"] = list(e.tags)
    elif e.tags:
        d["tags"] = list(e.tags)
    if e.more.get("typical"):
        d |= e.more["typical"]
    if e.slot:
        d["slot"] = e.slot
    if e.cut != "any":
        d["made_for"] = "men" if e.cut == "male" else "women"
    if e.more.get("wears"):
        d["wears"] = e.more["wears"]
    k, v = next(iter(e.set.items()))
    t = thumbnail(k, v)
    if t:
        d["picture"] = t
    return d


def find(query="", kind="controls", limit=20, slot=None, section=None, tag=None, sex=None, **filters):
    """See hm.api.find."""
    rows = _find(query, kind, limit, slot, section, tag, sex)
    w = [x for x in re.split(r"[\s,;/]+", str(query or "").strip()) if len(x) > 2 and _norm(x) not in ("and", "with", "the", "for", "that", "any", "all")]
    if len(w) > 1 and len(rows) < min(5, limit or 20) and kind_of(kind) not in ("clothes", "controls", "all"):  # "walk talk idle listen": every word is a wish of its own
        seen = {r["id"] for r in rows}
        each = [[r for r in _find(x, kind, limit, slot, section, tag, sex)] for x in w]
        for i in range(max(map(len, each), default=0)):
            for rs in each:
                if i < len(rs) and rs[i]["id"] not in seen and len(rows) < (limit or 20):
                    seen.add(rs[i]["id"])
                    rows.append(rs[i])
    return rows


def _find(query="", kind="controls", limit=20, slot=None, section=None, tag=None, sex=None):
    k = kind_of(kind)
    limit = max(1, int(limit or 20))
    if k == "all":
        rows = []
        for one in KINDS:
            if one in ("fabrics", "patterns", "tattoo_places") and not _norm(query):
                continue
            for h in _find(query, one, 6 if one not in ("clothes", "controls") else 10, slot=slot, section=section, tag=tag, sex=sex):
                s = h.get("score", 0) / (6 if one == "controls" else 1) + (.12 if one == "clothes" else 0)
                rows.append((s, h if "kind" in h and one != "controls" else h | {"control_kind": h.get("kind"), "kind": "controls"}))
        rows = [r for r in rows if r[0] >= (.45 if _norm(query) else 0)]
        rows.sort(key=lambda t: -t[0])
        return [h for _, h in rows[:limit]]
    if k == "controls":
        if not _norm(query):
            P = [p for p in registry.params().values() if not section or p.section.lower() == str(section).lower() or p.group.lower() == str(section).lower()]
            return [p.describe() | {"set": {p.id: example(p)}} for p in P[:limit]]
        rows = registry.search(query, limit, section)
        for r in rows:
            r["set"] = {r["id"]: _as_asked(query, registry.params()[r["id"]])}
        return rows
    es = entries(k)
    if slot:
        s = _slot_words().get(_ck(slot), slot)
        es = tuple(e for e in es if e.slot in ("", s, slot))
    if tag:
        es = tuple(e for e in es if _key(tag) in [_key(t) for t in e.tags])
    if sex:
        want = "male" if registry.WORDS["identity.sex"].get(_norm(sex), 0) > .5 else "female"
        es = tuple(e for e in es if e.cut in ("any", want))
    if not _norm(query):
        return [_row(e, k) for e in es[:limit]]
    if k == "clothes":
        rows = _find_clothes(query, es, limit)
        if _head_noun(query)[0] and len(_norm(query).split()) < 6:  # first what the same words would put on
            p = pick(query, Values(registry.defaults(), registry.Notes(), "clothes"), None)
            if p.item and any(e.id == p.item.id for e in es):
                top = dataclasses.replace(p.item, score=max([1.0] + [e.score for e in rows]), set=_wear(p))
                rows = [top, *(e for e in rows if e.id != top.id)][:limit]
                out = [_row(e, k) for e in rows]
                if not p.exact:
                    out[0]["closest"] = f"There is no '{query}'. This comes closest."
                return out
    else:
        rows = [e for e in ranked(query, es, limit) if e.score >= .3]
        rows = [e for e in rows if e.score >= .45 * rows[0].score]
    return [_row(e, k) for e in rows]


_IN_HAND = {"sword": "sword blade sabre saber katana rapier cutlass dagger knife machete", "bow": "bow longbow crossbow", "pistol": "pistol gun revolver blaster handgun", "rifle": "rifle shotgun musket carbine", "hammer": "hammer axe hatchet mace", "book": "book tome spellbook notebook bible", "cup": "cup mug coffee tea tankard beer", "phone": "phone smartphone mobile", "box": "box crate parcel package"}


def _in_a_pose(text):
    """Things in the hand exist only as props of a pose: say so."""
    from . import poses

    w = set(_norm(text).split())
    thing = next((k for k, ws in _IN_HAND.items() if w & set(ws.split())), None)
    ids = [k for k, d in poses.POSES.items() if thing and d.get("needs") == thing]
    return f" Pictures show a {thing} with the pose {' or '.join(ids[:3])}; it is not in the exported files, which have attachment points on the hands for the props of your game." if ids else " The exported files have attachment points on the hands for the props of your game." if thing or _head_noun(text)[1] == "held" or w & set("staff wand spear shield torch basket cane stick broom mop cigar cigarette whip bag flag banner lantern".split()) else ""


def _all_there_is(slot):
    """The end of "there is no such thing": what a small slot holds at all, or how to look it up."""
    if not slot:
        return " Search with find(\"...\", kind=\"clothes\")."
    have = sorted(e.label.lower() for e in _wardrobe() if e.slot == slot)
    return f" All there is for {slot}: {', '.join(have)}." if 0 < len(have) <= 10 else f" See find(\"\", kind=\"clothes\", slot=\"{slot}\")."


def _find_clothes(query, es, limit):
    """Like ranked(), but the word that names the garment counts most and colours can be painted."""
    noun, home = _head_noun(query)
    colours, rest = _colours(query)
    r = ranked(query, es)
    out = []
    for e in r:
        s = e.score
        if noun:
            h = max(_hit(x, e) for x in noun.split())
            other = h < .5 and noun.split()[-1] in ("dress", "gown")  # the slot also holds suits and overalls
            if h < .5 and noun in HYPER.get(e.slot, ()):
                h = .55
            if h < .5:
                continue
            s = -.35 * other + .55 * s + .5 * h - (.2 if e.slot != home and h < .9 else 0)
        paint = {}
        if colours and not set(_tokens(colours[0][0])) & e.title:
            paint = {f"{e.slot}.color": colours[0][1]}
            s += .1
        out.append(dataclasses.replace(e, score=round(min(s, 1.2), 3), set=e.set | paint))
    if noun and not out:  # only words such as "red" matched: show the slot itself
        out = [dataclasses.replace(e, score=.5) for e in es if e.slot == home and noun in HYPER.get(home, ())]
    out.sort(key=lambda e: (-e.score, len(e.label), e.id))
    return [e for e in out[:limit] if e.score >= .5 * out[0].score]


def _as_asked(query, p):
    """The value a search has in mind ("black wings" -> black, "ponytail" -> low_ponytail), else an example"""
    if p.kind == "color":
        c = _colours(query)[0]
        return c[0][1] if c else example(p)
    if p.kind == "choice":
        return next(iter(options_like(query, p, 1)), None) or example(p)
    if p.kind == "slider" and p.min < 0 and re.search(r"(?i)\b(?:less|smaller|narrow\w*|thin\w*|small|short\w*|low\w*|weak|flat)\b", str(query)) and p.default == 0:
        ends = lambda t: {re.sub(r"(?:er|est)$", "", x) for x in _tokens(str(t))}  # narrow, narrower
        q = ends(query)
        if len(q & ends(p.minus)) >= len(q & ends(p.plus)):
            return round(p.min * .5, 2)
    return example(p)


def example(p):
    """A value that visibly does something, for showing how a control is used."""
    if p.kind == "slider":
        if p.id == "body.height":
            return 182
        if p.id == "identity.age":
            return 45
        x = p.default + .5 * (p.max - p.default) if p.max > p.default else p.min
        return round(x, 2)
    if p.kind == "int":
        return int(min(p.max, max(p.min, p.default + 1)))
    if p.kind == "color":
        rgb = [int(p.default[i:i + 2], 16) for i in (1, 3, 5)] if re.fullmatch("#[0-9a-fA-F]{6}", p.default or "") else None
        return "#%02x%02x%02x" % tuple(int(c * .6) if max(rgb) > 90 else c + 70 for c in rgb) if rgb else "#8a7f74"     # another shade than now
    if p.kind == "toggle":
        return not p.default
    if p.kind == "choice":
        return next((c for c in p.choice_ids if c not in ("auto", "none", "", p.default)), p.default)
    if p.kind == "list":
        return [{"item": next(iter(registry.index()["clothes"]), "")}] if p.id == "outfit.extra" else []
    return "HOPE" if p.id.endswith(".text") else ""


# ---------------------------------------------------------------- a whole person in words
_PEOPLE = {"androgynous": .5, **{w: 0.0 for w in "woman women female lady girl gal she queen princess mother mom grandmother grandma granny wife daughter sister aunt nun witch waitress actress businesswoman policewoman bride heroine sorceress priestess goddess cowgirl maid ballerina mermaid duchess empress".split()},
           **{w: 1.0 for w in "man men male guy boy gentleman dude he king prince father dad grandfather grandpa husband son brother uncle monk wizard waiter actor businessman policeman fisherman fireman groom hero sorcerer priest cowboy duke emperor lad bloke swordsman lumberjack butler milkman mailman".split()}}
_SKIP = frozenset("ai a an the of in on with and or to for from his her their its is are he she they who that this very really quite some has have having wears wearing dressed looks looking like character person human realistic game style npc hero heroine protagonist main please create make me model photorealistic high detailed avatar as at by be should i want need give old year years "
                  "battle boss lord deaf mute my our your enemy ally gang player playable final leader member companion sidekick rival protagonist antagonist muslim christian jewish hindu buddhist sikh catholic random typical generic background playable main secondary rpg fps mmo tier version "
                  "age aged tall height cm kg about around but also single small big medium looks appearance features feature face body build skin hair eyes eye one two pair kind bit slightly left right somewhat full complete young male female man woman set piece pieces ".split())
_FACE_NOUNS = "nose lips lip mouth jaw jawline chin cheeks cheekbones cheekbone ears ear forehead brows brow lashes teeth neck shoulders chest waist hips belly arms hands legs thighs feet back"


_SCENE = frozenset("street market marketplace harbour harbor dock docks wharf pier station village town city square alley alleyway forest woods castle tavern bar pub inn kitchen office shop store school university campus hospital clinic church chapel cathedral temple palace ship deck bridge road roadside field fields farm "
                   "estate mansion manor house home garden park beach shore coast mountain mountains hills desert island cave dungeon tower camp mine factory warehouse workshop forge stall corner world district quarter neighbourhood neighborhood suburb suburbs slum slums countryside river riverside lake jungle swamp "
                   "ruins fair fairground circus theatre theater stage arena stadium court courtroom prison jail airport subway underground train platform club nightclub casino hotel lobby restaurant cafe museum library laboratory lab base outpost colony planet galaxy kingdom empire realm orbital".split())
_NATURE = frozenset("ageless techno wealthy rich poor bendy flexible clumsy lazy clever smart witty generous greedy lonely honest loyal famous popular retired unemployed divorced married widowed ambitious mysterious eccentric glamorous talented hardworking corrupt ruthless charismatic naive selfish "
                    "vegan vegetarian loud quiet host presenter michelin critic contestant reckless superstitious religious sarcastic cunning devious manipulative noble humble ordinary successful struggling homesick legendary infamous notorious funny silly goofy quirky funky cool awesome epic amazing interesting unique".split())
_PROPS = frozenset("cane crutch crutches stick mop broom bucket cookie burger hamburger pizza donut doughnut icecream lollipop sandwich bottle lantern radio walkie talkie briefcase suitcase basket axe spear wand torch flashlight shovel spade rake hoe pitchfork wrench spanner screwdriver drill camera map scroll potion "
                   "letter newspaper cigarette cigar key keys rope whip balloon flag football basketball volleyball baseball surfboard snowboard skis trophy sign placard banner smartphone cup mug bottle pen pencil controller joystick chainsaw saw pickaxe shuriken nunchucks handcuffs whistle badge jar jug barrel beer pipe lamp binoculars compass gavel megaphone stretcher needle thread grenade bomb dynamite coin coins cash gift present parcel package luggage stroller leash wheelbarrow ladder sack tray plate fork spoon pan pot ladle scissors comb paintbrush laptop tablet clipboard syringe scalpel cards dice baguette bread apple carrot fish parrot cat dog flower flowers bouquet candle microphone skateboard ball".split())

_NATURE |= sayings.NATURE
_PROPS |= sayings.PROPS


def _any_part(text, V):
    """'broad shoulders big nose' -> controls of whatever part each adjective stands before"""
    out, left = {}, []
    w = _norm(text).split()
    pw = _part_words()
    start = 0
    for i, x in enumerate(w):
        p = pw.get(_stem(x))
        if p:
            before = " ".join(w[start:i])
            if p in ("brows", "lashes"):
                c, before = _hair_colour(before)
                out |= {f"{p}.{k}": y for k, y in c.items()}
            got, bad = shape_words(p, before, V)
            out |= got
            left += bad
            start = i + 1
    return out, left + w[start:]


_RUNS = re.compile(r"\b(scars?|tears|blood|sweat|veins?|cracks?|lines?|stripes?|streaks?|tattoos?|stitches|burns?|drool|saliva|hair|braids?|locks|zipper|seams?|wrinkles?|drops|cuts?|wounds?)((?: (?!and\b|with\b|who\b|in\b)[a-z]+){0,2}?) (?:is |are |that |which )*(?:running|runs|run|ran|walking|racing) "
                   r"(?=(?:all |right |straight |half ?way )?(?:from|down|across|along|over|through|around|up|out)\b)", re.I)  # "a scar running down his cheek": the scar runs, not the man


_SAYS_WHO = re.compile(r"(?i)\b(she|her|hers|herself|he|his|him|himself)\b")


def describe_to_spec(text, name=None, seed=None, whole=True):
    """A person in plain words -> a spec. Everything that was not understood is listed in its notes.
    whole=False: only a part of a wish about somebody who has an ancestry already, so nothing may guess one"""
    from . import hands

    text = sayings.clean(text) if whole else text  # "NPC_014 | M | 62 | hat:none", "1girl, solo"
    rest, held, said = hands.take(text, whole)  # "with a sword and a shield", "leaning on a cane"
    if held and not re.search(r"(?i)[a-z]{2}", rest):
        return {"name": name or "", "seed": seed or 0, "params": held, "_notes": said}
    if held and (who := _SAYS_WHO.search(text)) and not _SAYS_WHO.search(rest):  # "a knight, a sword in her hand": the one word that says who this is went away with the sword
        rest = f"{'she' if who[1].lower()[0] == 's' or who[1].lower().startswith('her') else 'he'} is {rest}"
    d = _person_in_words(rest if held else text, name, seed, whole)
    if "held.item" in held and "held_left.item" not in held and hands.brings(d["params"]):  # "a red umbrella and a book": the umbrella has the right hand
        held = {k.replace("held.", "held_left."): v for k, v in held.items()}
    d["params"] |= held
    d["_notes"] += said
    return d


def _person_in_words(text, name, seed, whole):
    text = re.sub(r"(?i)\b(mascara|eyeliner|make-?up) (?:is |has |that |which )*(?:running|runs|run|ran)\b[^,.;]*", r"smeared \1", _RUNS.sub(r"\1\2 ", roles.undot(str(text))))
    seed = zlib.crc32(_norm(f"{name}, {text}" if name else text).encode()) % 2**31 if seed is None else seed  # the same words are the same person, another name is somebody else
    drawn, level = {}, []
    one = whole and re.search(r"(?i)\b(?:bodysuit|catsuit|jumpsuit|unitard|leotard|swimsuit|onesie)\b", text) and not re.search(r"(?i)\b(?:t-?shirt|shirt|top|jersey|hoodie|sweater|jumper|blouse|vest|sweatshirt|pullover|polo|jacket|coat)\b", text)
    text = remarks.hear(text, drawn, level, name) if whole else text  # "goggles pushed up on her forehead", "Anna's younger sister"
    if whole:  # "black sneakers with white soles"
        text, small = details.take(text)
        level += small
    text = hear._level(hear._bald_top(hear._prose(text, drawn, level), drawn), drawn, level, quality=False)  # "cel shaded", "low-poly", "cartoon style": how it is drawn, before the words about pictures go
    text, land = origins.placed(text) if whole else (text, None)  # before anybody corrects "from spain" to stains
    if land and not re.search(r"[a-z]{2}", text.lower()):
        text = "a person"
    text, does, aside_ = aside.take(text)  # the picture, the place and the pose
    wear = does.pop("_wear", None)  # "swimming in the sea", "asleep": what one wears for that when nothing else is said
    text = _as_hue(text)  # a blush dress is no make-up
    does, aside_ = drawn | does, level + aside_
    text = animals.tidy(text, aside_)  # "a tiger woman", "an anthropomorphic fox": one word
    if does and not re.search(r"[a-z]{2}", text.lower()):
        return {"params": does, "_notes": aside_} | ({"name": name} if name else {})
    text, sure, heard = hear.tidy(text)  # typing errors, slang, other languages, "no hat"
    text, tint = animals.dye(text)  # "a green orc in armour": what it is, and the colour of its skin
    if tint:
        sure["being color"] = tint
    heard = aside_ + heard
    sure = {k: v for k, v in does.items() if k not in sure} | sure
    older, temples, seen = sure.pop("_older", 0), sure.pop("_temples", False), sure.pop("_seen", 0)
    if sure and not re.search(r"[a-z]{2}", text.lower()):
        return {"params": sure, "_notes": heard} | ({"name": name} if name else {})
    try:
        first = re.match(r"\W*((?:[A-Z][\w'.-]*\s+){0,3}[A-Z][\w'-]+)(?=\s*(?:[,(:;.\u2013-]|$))", str(text)) if name and sex_of_name(name) is None else None
        called = first.group(1) if first and sex_of_name(first.group(1)) is not None else None  # name="npc_07", "Marta Olsen, 46, lighthouse keeper": the sentence says who it is
        d = _heard(text, called or name, seed, land)
        if called and "name" in d:
            d["name"] = name
    except Exception as e:
        if not sure or type(e).__name__ != "HumanoidError":
            raise
        d = {"params": {}, "_notes": [{"level": "warning", "param": "description", "message": f"Not understood: {text}. Use find(\"...\") to look for a control or a garment."}]} | ({"name": name} if name else {})
    p = d["params"]
    if wear and whole and not {"clothes", "outfit", "role", "species"} & set(p) and not any(k.startswith(("outfit.", "dress.", "top.", "bottom.", "jacket.", "layer.")) for k in p):
        d["params"] = p = {"outfit": wear} | p
    if "eyes" in sure and "eyes" in p:
        p["eyes"] = f"{sure.pop('eyes')}, {p['eyes']}"
    if "skin" in sure and isinstance(p.get("skin"), str):
        p["skin"] = f"{sure.pop('skin')}, {p['skin']}"
    for k, v in sure.items():
        if v == "none" or k not in p:
            p[k] = v
    if older:
        a = p.get("identity.age", p.get("age"))
        a = age_in_words(a) if isinstance(a, str) else a
        if a:
            p["identity.age"] = hear.looks_age(float(a), older, heard)
    if seen:  # "a man of 50 who looks thirty"
        if p.pop("age", None) or p.get("identity.age"):
            heard.append({"level": "info", "param": "identity.age", "message": f"identity.age is the age one sees: {seen}."})
        p["identity.age"] = seen
    if temples:  # black hair with grey temples is still black: about one white hair in five, most of them at the sides
        a = p.get("identity.age", p.get("age"))
        a = age_in_words(a) if isinstance(a, str) else a
        x = min(max(((float(a) if a else 45) - 39) / 40, 0), 1) ** 1.35  # white by age already, see hair.options.grey_share
        p["hair.grey"], p["hair.grey_pattern"] = round((.15 - x) / (1 - x) if x < .15 else .15 / x - 1, 2), "only_temples"
        heard.append({"level": "info", "param": "hair.grey", "message": "Only the temples are grey.", "temples": p["hair.grey"]})  # api._grey_temples makes it fit this very person
    d["_notes"] = heard + d["_notes"]
    if whole and set(p) <= {"identity.sex", "ethnicity"} and re.fullmatch(r"\s*(?:[A-Z][\w'\u2019.-]*\s*)+", text) and not re.fullmatch(r"(?i)\s*(?:an? )?(?:man|woman|person|human|male|female|guy|lady|gentleman|girl|boy|somebody|anybody)\s*", text):
        d["_notes"].append({"level": "warning", "param": "description", "message": f"{text.strip()} was read as a name, so chance decided what this person looks like. Say age, build, hair, clothes or a role. Real people and known characters are not copied."})
    if not whole and any(m["param"] == "ethnicity" and m["message"].startswith("Nothing says where") for m in d["_notes"]):
        p.pop("ethnicity", None)
        d["_notes"] = [m for m in d["_notes"] if not (m["param"] == "ethnicity" and m["message"].startswith("Nothing says where"))]
    land = str(d["params"].get("hair", "")).lower()
    if land in lx.ANCESTRY and land not in ("afro", "viking"):  # "a french chef": a country and no hairstyle
        del d["params"]["hair"]
        if "ethnicity" not in d["params"] or any(m["param"] == "ethnicity" and "chance decided" in m["message"] for m in d["_notes"]):
            d["params"]["ethnicity"] = land
            d["_notes"] = [m for m in d["_notes"] if not (m["param"] == "ethnicity" and "chance decided" in m["message"])]
    if one and not any(k.startswith("dress.print") for k in d["params"]):  # "a blue bodysuit with a yellow bolt": the print belongs on it, not on a T-shirt
        d["params"] = {re.sub(r"^top\.(?=print)", "dress.", k): v for k, v in d["params"].items()}
    return d


@functools.lru_cache(maxsize=1)
def _IS_MOOD():
    moods_ = "|".join(sorted((re.escape(k) for k in lx.MOODS if re.fullmatch(r"[a-z -]+", k)), key=len, reverse=True))
    return re.compile(rf"(?i)\s+(?:(?:who|that|and|he|she|they)\s+)*(?:is|are|was)\s+((?:(?:very|so|really|quite|a bit|a little|extremely|rather)\s+)?(?:{moods_}))\b(?!\s+(?:skin|hair|eyes?|nose|face|voice|years?))")


def _heard(text, name, seed, land=None):
    for rx, new in _SIMILES:
        text = rx.sub(new, text)
    said_ = text
    text = _LIKENESS.sub(_likeness, text)
    alike = text != said_  # "a French style chef" is like nobody
    text, does, heard = aside.take(text)  # 8k, cinematic lighting, on a white background; waving, sitting on a bench
    does.pop("_wear", None)
    whose = [w for w, rx in (("female", r"(?i)\b(?:her|hers|she|herself)\b"), ("male", r"(?i)\b(?:his|he|him|himself)\b")) if re.search(rx, text)]
    text, outfit, soft = dressed.take(text, dressed.land_in)  # in elegant clothes, dressed for a funeral
    if outfit and len(whose) == 1 and not re.search(r"(?i)\b(?:her|hers|she|his|he|him|(?:wo)?m[ae]n|girl|boy|lady|guy|(?:fe)?male|gentleman|mother|father|grand\w+)\b", text):  # "a painter with paint on her clothes"
        text = f"{whose[0]} {re.sub(r'(?i)^(?:an?|the) ', '', text)}"
    text = _IS_MOOD().sub(r", \1", text)  # "the man is tired"
    if outfit and not re.search(r"[a-z]{2}", re.sub(r"\b(?:with|and|the|is|was|has|have|some|from|his|her|he|she|they|him|them)\b", " ", text.lower())):
        return {"params": {"outfit": outfit} | does, "_notes": heard} | ({"name": name} if name else {})
    if does and not re.search(r"[a-z]{2}", text.lower()):
        return {"params": does, "_notes": heard} | ({"name": name} if name else {})
    text, body, said = parts.read(text)  # horns, wings, nails, a black eye, eyes of two colours, covered in mud ...
    if (body or said) and not re.search(r"[a-z]{2}", re.sub(r"\b(?:with|and|the|has|have|some|from|his|her)\b", " ", text.lower())):
        return {"params": body, "_notes": said} | ({"name": name} if name else {})
    if alike:
        said = [{"level": "warning", "param": "description", "message": "Real people and known characters are not copied: say what the face, the hair and the clothes should be like."}, *said]
    d = _people(text, name, seed, outfit and dressed.read(outfit.removesuffix(" clothes"))["land"] and dressed.land_in(outfit), land)
    if outfit and not (soft and {"clothes", "outfit", "role", "species"} & set(d["params"])) and not (outfit == "battle clothes" and "clothes" in d["params"]):
        if outfit == "traditional clothes" and (land := dressed.land_in(d["params"].get("ethnicity") or "")):
            outfit = f"traditional {land} clothes"
        d["params"] = {"outfit": outfit} | {k: v for k, v in d["params"].items() if k != "outfit"} | ({"clothes": d["params"]["outfit"]} if "outfit" in d["params"] and "clothes" not in d["params"] else {})
    return d | {"params": does | body | d["params"], "_notes": heard + said + d["_notes"]}


_SIMILES = tuple((re.compile(a, re.I), b) for a, b in (  # "a face like an angel" is no angel
    (r"\b(face|smile|looks|features) (?:like|of) an? (?:angel|goddess|doll|model)(?:'s)?\b", r"beautiful \1"), (r"\b(?:as )?(strong|brave|pale|white|tall|big|thin|skinny|fat|ugly|quiet|sly|fierce|pretty|beautiful|bald|old|stubborn|graceful|quick|fast|tough|healthy|blind|poor|rich|free|busy|sober|red|cold|happy) as an? (?:[a-z]+ )?[a-z]+\b", r"\1"),
    (r"(?:,? ?\b(?:who|that|and) )?\b(?:he |she |they )?look(?:s|ing)? (?:just |a bit |almost )?like an? (?:movie|film|hollywood|cinema|pop|tv|bollywood) (?:star|actor|actress)\b|(?:,? ?\b(?:who|that|and) )?\b(?:he |she |they )?look(?:s|ing)? (?:just )?like (?:a million (?:dollars|bucks)|an? (?:super ?model|fashion model|top model|model|greek god|greek goddess|goddess))\b", ", very attractive"),
    (r"\b(?:with |has |and )*(?:an? |the |his |her )?(?:voice|strength|grace|heart|temper|manners|agility|speed|reflexes|appetite|memory|courage|patience|soul|mind|instincts?|stare|stamina) (?:like|of) an? (?:[a-z]+ )?[a-z]+\b", " "),
    (r"\b(?:who |that |and )?(?:he |she |they )?(?:fights?|moves?|walks?|runs?|sings?|dances?|eats?|drinks?|smells?|thinks?|acts?|behaves?|talks?|speaks?|laughs?|sleeps?|swims?|climbs?|works?) like an? (?:[a-z]+ ){0,2}[a-z]+\b", " ")))
_LIKENESS = re.compile(r"\b(?:(?:who |that )?(?:looks?|looking|styled|modell?ed|based|inspired|resembl(?:es|ing)|reminiscent)(?: (?:just|exactly|a bit|a lot|very much))?(?: (?:like|after|on|by|of))? (?P<a>(?:[A-Z][\w'.]+)(?: [A-Z][\w'.]+){0,3})|(?P<b>(?:[A-Z][\w'.]+ ){0,2}[A-Z][\w'.]+)(?:[- ](?:like|esque|type|lookalike|look-alike)\b| style\b))(?:'s)?")


def _likeness(m):
    """'a man who looks like Some Actor' -> 'a man'. 'looks like Santa Claus' stays: that is a role"""
    said = (m.group("a") or m.group("b")).lower()
    if any(w in roles.names() for w in (said, said.split()[0], said.split()[-1])) and m.group("a") or _norm(said) in lx.SPECIES or any(w in lx.ANCESTRY for w in said.split()) or _norm(said) in roles._era_names() or _norm(said) in ("french", "english", "italian", "spanish", "victorian", "gothic", "viking", "western", "bob", "afro", "mohawk", "k pop", "ivy league", "wild west", "old hollywood", "new york", "harajuku", "bollywood"):
        return m.group(0)
    return " "


_LONG_AGO = frozenset("medieval roman greek egyptian viking japan pirate georgian victorian western".split())  # nobody wore a uniform of today then
_OLD_TIMES = frozenset("history medieval fantasy western pirate vintage warrior roman steampunk scifi cyberpunk royal".split())


def _time_of(d, who):
    """"1980s student", "1920s doctor": where a role has no outfit of that time, ordinary people wear what everybody wore then; a uniform stays the usual one and a note says so"""
    if who.era in ("modern", "military") or "outfit.look" in d["params"] or any(k.startswith(("look@georgian", "look@pirate") if who.era == "georgian" else "look@" + who.era) for k in roles.table()[who.role]):
        return
    male, seed = float(d["params"].get("identity.sex") or 0) >= .5, who.seed or 0
    tags = {c[0]: set(c[2]) if len(c) > 2 else set() for c in registry.params()["outfit.look"].choices}
    usual, then = roles.look(who.role, who.era, male, seed), roles.era_look(who.era, male, seed)
    has = tags.get(usual, set())
    if not usual or not then or usual == then or has & (_OLD_TIMES | {who.era}):
        return
    from . import scenes

    if who.role in scenes.SAME.get("late" if who.era in ("seventies", "eighties", "nineties") else "early" if who.era in ("twenties", "thirties", "forties", "fifties", "sixties") else None, ()):  # a doctor of 1970 and an archaeologist of 1930 wear what they wear today
        return
    if who.era in _LONG_AGO:
        d["_notes"].append({"level": "info", "param": "outfit.look", "message": f"There is no outfit of a {who.name or who.role} of that time ({(roles.eras()[who.era]['names'] or [who.era])[0]}): ordinary clothes of that time were taken. The one of today: outfit.look={usual}."})
        d["params"]["outfit.look"] = then
    elif has & {"job", "uniform", "police", "hospital", "medic", "soldier", "army", "sport", "costume", "beings"}:
        d["_notes"].append({"level": "warning", "param": "outfit.look", "message": f"There is no outfit of a {who.name or who.role} of that time ({(roles.eras()[who.era]['names'] or [who.era])[0]}): this is the usual one of today. Clothes of that time: outfit.look={then}, or find(\"{(roles.eras()[who.era]['names'] or [who.era])[0]}\", kind=\"outfits\")."})
    else:
        d["params"]["outfit.look"] = then


def _people(text, name, seed, folk=None, land=None):
    text, ages = _centuries(_bare_ages(_spell_ages(text)))
    text = re.sub(r"(?i)\b([a-z]+)[- ]wielding ([a-z]+)", r"\2 with a \1", str(text))
    text = re.sub(r"(?i)\b(?:pushing|approaching|nearing|almost|nearly|close to|going on) (\d\d)\b(?! ?(?:cm|kg|%|years?|yrs?))", r"\1 years old", text)
    text = re.sub(r"(?i)\bboxer (?:shorts|briefs)\b|\bboxers\b", "trunks", text)
    text = re.sub(r"(?i)\bbow (?:and|with|&) (?:an? )?(?:arrows?|quiver)\b", "quiver", text)
    text = re.sub(r"(?i)\bin ((?:an?|the|his|her|their|some) )?((?:(?!in\b)[\w'-]+ ){0,4}?(?!in\b)[\w'-]+)(?=\s*(?:$|[,.;]|\bwith\b|\band\b|\bwho\b))", lambda m: f"wearing {m.group(1) or ''}{m.group(2)}" if _head_noun(_norm(m.group(2)))[1] else m.group(0), text)  # a guest "in a blue shirt"
    text, worn = _dress_code(text)
    if worn and not re.search(r"[a-z]{2}", text.lower()):
        return {"params": {"outfit": worn}, "_notes": []} | ({"name": name} if name else {})
    whole = text
    called, rest = origins.leading_name(text)
    if name is None or called and rest:  # "Frank Doyle, 58, ..." says the name again
        name, text = name or called, rest
        if name and not text:
            return {"name": name, "seed": seed, "params": {}, "_notes": []}
    text, home = roles.frame(text)
    who, text = roles.find(text)
    text = _folk_alone(text)
    who.seed = seed
    who.era = who.era or home
    if who.role and not who.era and (e := sayings.era_of(whole)) and any(k.startswith(f"look@{e}") for k in roles.table().get(who.role, ())):  # "a watchman in gambeson and mail"
        who.era = e
    d = _phrases_first(text, name, who)
    d["seed"] = seed  # with the name, which is no longer in the text here
    if who and who.role:
        for m in d["_notes"]:  # "a team medic": the medic says it all
            if m["message"].startswith("Not understood: "):
                rest_ = [x for x in re.split(r"[\s,]+", m["message"][16:].split(". Use")[0]) if x and x.lower() not in _NATURE | _SKIP | sayings.BESIDE_A_ROLE]
                m["message"] = "Not understood: " + ", ".join(rest_) + m["message"][m["message"].index(". Use"):] if rest_ and ". Use" in m["message"] else m["message"] if rest_ else ""
        d["_notes"] = [m for m in d["_notes"] if m["message"]]
    if who:
        if who.role and not who.only_clothes:
            d["params"] = {"role": who.words()} | d["params"]
        elif who.role:
            c = d["params"].pop("clothes", [])
            dye = re.search(r"(?i)\b(?:in|wearing|wears|dressed in) (?:an? |his |her |the |their )?((?:(?:dark|light|bright|pale|black|white|gr[ae]y|navy|blue|red|green|brown|beige|tan|khaki|olive|yellow|orange|purple|pink|gold|silver|crimson|maroon|teal) )*(?:black|white|gr[ae]y|navy|blue|red|green|brown|beige|tan|khaki|olive|yellow|orange|purple|pink|gold|silver|crimson|maroon|teal))\s*(?=$|[,.;]|with\b|and\b|who\b)", text)  # a blue [police uniform]
            if dye:
                hue_ = {_norm(x) for x in dye.group(1).split()}
                for m in d["_notes"]:
                    if m["message"].startswith("Not understood: "):
                        rest_ = [x for x in m["message"][16:].split(".")[0].split(", ") if x not in hue_]
                        m["message"] = "Not understood: " + ", ".join(rest_) + m["message"][m["message"].index("."):] if rest_ else ""
                d["_notes"] = [m for m in d["_notes"] if m["message"]]
            d["params"]["clothes"] = [f"{dye.group(1) + ' ' if dye else ''}{who.words()} outfit", *(c if isinstance(c, list) else [c])]
        else:
            d["params"] = {"era": who.words()} | d["params"]
        if who.role and who.era and not who.only_clothes:
            _time_of(d, who)
    titled = re.match(r"\s*(?:The\s+|Old\s+|Young\s+)?([A-Z][a-z]+)\.?\s+[A-Z]", whole)
    if titled and (s := origins.title_sex(titled.group(1) + " x")) is not None and any("do not say whether" in m["message"] for m in d["_notes"]):  # Madame Rouge, fortune teller
        d["params"]["identity.sex"] = s
        d["_notes"] = [m for m in d["_notes"] if "do not say whether" not in m["message"]]
    if "ethnicity" not in d["params"] and who.role and who.name and not any(k.startswith("ethnicity") for k in roles.table()[who.role]) and [x for x in re.sub(r"\b(?:black|white|western|english|american|french|swiss|roman|spartan|viking|creole|human|mixed|any|bohemian|carib|copt|han|san|luo)\b", " ", who.name.lower()).split() if x in lx.ANCESTRY]:
        d["params"]["ethnicity"] = who.name  # an Inuit hunter: the name of the occupation says it
    guessed = False
    if "ethnicity" not in d["params"] and who.name and (o := next((roles.OF_NAME[w] for w in _norm(who.name).split() if w in roles.OF_NAME), None)):
        d["params"]["ethnicity"] = o  # the word for him says it: a tsar, a maharaja
    if "ethnicity" not in d["params"]:  # Yuki Tanaka, a baker from Lagos; elves have a face from somewhere too
        named = name or (d["name"] if d["name"] != (who.name or "").title() else "")
        o, why = next(((x, n) for n in (called, named) if n and (x := origins.of_name(n))), (None, named))
        if not o and not (who.role and any(k.startswith("ethnicity") for k in roles.table()[who.role])):
            o, why = land if land != "west" else None, "the place"
            if not o and folk and folk in lx.ANCESTRY:
                o, why = folk, "the clothes"
            if not o and who.era in origins.ERA_FOLK:
                o, why = origins.ERA_FOLK[who.era], "the time"
            if not o:
                o, why = hear.likely_origin(whole, seed, named, land == "west")
        if o:
            guessed = why not in (called, named, "the place")
            d["params"]["ethnicity"] = o
            d["_notes"].append({"level": "info", "param": "ethnicity", "message": f"Nothing says where this person comes from, so {why} decided: {o}. Set ethnicity if that is wrong."})
    given = d["params"].get("clothes")
    given = given if isinstance(given, list) else [given] if given else []
    dyed = re.fullmatch(r"(?:an? |the )?(?:(?:long|flowing|beautiful|elegant|silk|satin|ornate|royal) )*((?:[a-z]+ ){1,2})(?:dress|gown|robes?|clothes|kimono)", _norm(given[0])) if len(given) == 1 else None
    if who.role and not who.era and not who.only_clothes and not guessed and not {"outfit", "species"} & set(d["params"]) and (not given or dyed and _one_colour(dyed.group(1).strip()) and not _one_colour(dyed.group(1).strip())[1]) \
            and (cloth := dressed.ranked(who.role, d["params"].get("ethnicity", ""), dyed.group(1).strip() if dyed else "")):
        d["params"] = {"outfit": cloth} | {k: v for k, v in d["params"].items() if k != "clothes"}  # a Chinese empress is no queen of the European middle ages
    if not ages and not {"identity.age", "species"} & set(d["params"]) and (a := sayings.age_of(whole, who.role, who.name, seed)):  # "granny who sells jam", "old prospector", "pigtails and dental braces"
        d["params"]["identity.age"] = a[0]
        d["_notes"].append({"level": "info", "param": "identity.age", "message": f"No age was given; '{a[1]}' was read as about {a[0]:g}. Set identity.age if that is wrong."})
    m = re.search(r"(?i)\b(girl|boy|lad|lass)s?\b", whole)
    if m and "identity.age" not in d["params"]:
        d["params"]["identity.age"] = 19 + zlib.crc32(f"{seed}/{m.group(1)}".encode()) % 6
        d["_notes"].append({"level": "info", "param": "identity.age", "message": f"'{m.group(1)}' is read as a young adult of {d['params']['identity.age']}: everybody here is 18 or older. Set identity.age."})
    if ages and "identity.age" not in d["params"]:
        if "species" in d["params"]:
            d["_notes"].append({"level": "info", "param": "identity.age", "message": f"{ages}{'' if re.search('centur|millenni', ages) else ' years'}: beings do not grow old like people. Set identity.age (18 to 95) to how old this one should look."})
        else:
            d["params"]["identity.age"] = 95
    if re.search(r"(?i)\bmermaids?\b", text) and "species" not in d["params"]:  # the word also says that she is a woman
        d["params"] = {"species": "mermaid"} | d["params"]
    if worn:
        d["params"] = {"outfit": worn} | d["params"]
    return d


_WORN_TOO = {"crown", "wings", "headphones", "guitar", "heart", "star", "eye", "target", "flame", "bolt", "crossed_swords", "crossed_axes", "robot", "horse", "raven", "dove", "eagle", "owl", "fox", "wolf"}  # a woman in a shirt with a wolf: is it on the shirt or beside her?


@functools.lru_cache(maxsize=1)
def _art_words():
    """What a picture on a shirt can be called -> its id, longest first."""
    from .outfit import prints

    out = {}
    for k, a in prints.ARTS.items():
        for w in (k.replace("_", " "), a["label"].lower()):
            out.setdefault(w, k)
        if "_" in k and k.split("_")[0] not in ("crossed", "retro", "mountain", "moon", "yin", "dream"):
            out.setdefault(k.replace("_", " and "), k)
    for k, a in prints.ARTS.items():
        for w in a["words"]:
            if w in ("deer", "kraken", "trex", "lightning", "alien", "demon", "king", "queen", "sailor", "saturn", "beetle", "surf", "palm", "mustang"):
                out.setdefault(w, k)
    out |= {"sun": "arms_sun", "fleur de lis": "arms_lily", "lily": "arms_lily", "castle tower": "arms_tower", "serpent": "arms_serpent", "lightning": "bolt", "lightning bolt": "bolt", "flames": "flame", "swords": "crossed_swords", "axes": "crossed_axes", "mountain": "mountains", "roses and skull": "skull_roses", "rainbow": "retro_rainbow", "moon": "moon_phases", "wave": "great_wave", "dino": "dinosaur", "t-rex": "dinosaur", "smiley face": "smiley", "palm trees": "sunset", "palm tree": "sunset"}
    return dict(sorted(out.items(), key=lambda x: -len(x[0])))


_NOT_A_PRINT = frozenset("rose roses sailor king queen surf palm crown wings star stars heart hearts anchor sun moon guitar headphones mountain mountains wave number bolt flame flames cross eagle feather".split())  # a sailor shirt is a cut, a rose shirt a colour


@functools.lru_cache(maxsize=1)
def _pattern_rx():
    names = sorted({k for k in lx.PATTERNS if k not in ("solid", "plain", "rainbow", "flannel", "lumberjack", "flower")} | {k + "s" for k in ("polka dot",)}, key=len, reverse=True)
    hue = "|".join(sorted({k for k in lx.COLORS if re.fullmatch(r"[a-z ]+", k)} | {"black", "white", "red", "blue", "green", "yellow", "gold", "golden", "silver", "pink", "purple", "orange", "brown", "grey", "gray", "beige", "cream", "navy", "teal"}, key=len, reverse=True)) if hasattr(lx, "COLORS") else \
        "black|white|red|crimson|scarlet|burgundy|maroon|blue|navy|sky blue|turquoise|teal|green|olive|mint|yellow|mustard|gold|golden|silver|pink|purple|violet|lavender|lilac|orange|coral|brown|beige|cream|ivory|tan|grey|gray"
    adj = "small|little|tiny|large|big|bold|delicate|subtle|bright|colou?rful|traditional|pretty|busy|simple|fine|neat|all[- ]?over|woven|printed|embroidered|painted|light|dark|pale|faded"
    return re.compile(rf"(?i)[ ,]*\b(?:(?:that|which) (?:has|is|comes) )?(?:with|featuring|having|has|full of|covered (?:in|with)|decorated with|patterned with|printed with|patterned in|in)\s+(?:an?\s+|the\s+|some\s+|its\s+)?(?P<lead>(?:(?:{adj}|{hue})(?:\s+(?:and|&)\s+|\s+))*)(?P<what>{'|'.join(re.escape(n).replace(chr(92) + ' ', '[- ]') for n in names)})(?P<said>(?:\s+(?:patterns?|prints?|design|motifs?|patterning|fabric|on it|all over(?: it)?))*)\b(?![- ](?:shirt|dress|skirt|hat|scarf|jacket|coat|trousers|pants|boots|shoes|bag|tie|socks|top|blouse|sweater|hoodie|shorts|cape|cloak|apron|t-?shirt|tee|kimono|crown|wreath|tattoo|earring|necklace|mask|helmet|horns|tail|ears|eyes|eyed|hair|girl|boy|man|woman|queen|king|lady|on (?:her|his|their|the) (?:head|hair|face|neck|cheek|arm|leg|skin)|in (?:her|his|their|the) (?:hair|hand|hands|braids?))|\s+(?:on|across|over|down|along|up)\s+(?:the|its|his|her|their|both|each|one)\s+(?:left |right |upper |lower )?(?:sleeves?|arms?|back|front|chest|legs?|shoulders?|hem|cuffs?|collar|sides?|seat|pockets?|knees?))")


def _patterned(text):
    """"a white dress with red polka dots", "a shirt with a tartan pattern" -> "a white and red polka dots dress", "a tartan shirt": what stands behind the garment belongs to its cloth"""
    at = 0
    while m := _pattern_rx().search(text, at):
        at = m.end()
        before = text[:m.start()]
        part = re.split(r"[,.;:]|\b(?:in|wearing|wears|with|and|under|over|puts? on|dressed in)\b", before, flags=re.I)[-1]
        noun, slot = _head_noun(part) if part.strip() else (None, None)
        last = re.search(r"([\w'-]+)\s*$", part)
        if not noun or not last or _tokens(last.group(1))[-1:] != noun.split()[-1:] or slot not in ("dress", "top", "layer", "jacket", "bottom", "tights", "socks", "hat", "neckwear", "back", "gloves", "undertop", "underwear", "shoes"):
            continue
        n = len(noun.split())
        cut = re.search(rf"((?:[\w'-]+\s+){{{n - 1}}}[\w'-]+)\s*$", before)
        if not cut:
            continue
        what, lead = m.group("what").lower().replace("-", " "), re.sub(r"(?i)\b(?:traditional|pretty|busy|simple|neat|all[- ]?over|woven|printed|embroidered|painted|subtle|delicate|bright|bold|colou?rful|small|little|tiny|large|big|fine)\b", " ", m.group("lead"))
        lead = " ".join(lead.split())
        first, _, tail = what.partition(" ")
        if tail in lx.PATTERNS and lx.PATTERNS[tail] == lx.PATTERNS.get(what) and _colours(first)[0]:  # "white dots"; cherry blossoms are something else than blossoms
            lead, what = f"{lead} {first}".strip(), tail
        if _colours(what)[0]:  # "cherry blossoms" would lose its cherry to the colour of that name
            what = next((k for k, v in lx.PATTERNS.items() if v == lx.PATTERNS.get(what) and not _colours(k)[0]), what)
        size = re.search(r"(?i)\b(small|little|tiny|fine|large|big|bold)\b", m.group("lead"))
        if size and what in ("polka dots", "polka dot", "dots", "spots"):
            what = "big polka dots" if size.group(1).lower() in ("large", "big", "bold") else "small dots"
        elif size and lx.PATTERNS.get(what) in ("floral", "stripes"):
            wide = size.group(1).lower() in ("large", "big", "bold")
            what = what if lx.PATTERNS[what] == "floral" and wide else "small flowers" if lx.PATTERNS[what] == "floral" else "wide stripes" if wide else "thin stripes"
        own = bool(_colours(part)[0])
        if lead and not own and len(_colours(lead)[0]) < 2 and lx.PATTERNS.get(what) not in ("tartan", "plaid", "gingham", "buffalo_check", "madras") and not str(lx.PATTERNS.get(what)).startswith("camo"):
            lead = ("black" if re.search(r"(?i)\b(?:white|cream|ivory)\b", lead) else "white") + " and " + lead
            own = False
        if own and lead:  # the colours stand together: "a red and white small flowers summer dress"
            hue = max((h.end() for name, _ in _colours(part)[0] for h in re.finditer(rf"(?i)\b{re.escape(name)}\b", part)), default=0)
            if hue and m.start() - len(part) + hue <= cut.start():
                spot = m.start() - len(part) + hue
                text = re.sub(r"\s{2,}", " ", before[:spot] + f" and {lead} {what} " + before[spot:] + text[m.end():])
                at = len(before) + len(lead) + len(what) + 5
                continue
        mid = f"{'and ' if own and lead else ''}{lead} {what} "
        text = re.sub(r"\s{2,}", " ", before[:cut.start()] + mid + before[cut.start():] + text[m.end():])
        at = len(before) + len(mid)
    return text


def _prints(text):
    """'hoodie with a skull on the back', 'shirt that says "HELLO"', 'jersey with the number 7': (text without those words, {control: value})."""
    from .outfit import library

    out, rich = {}, {d[2] for d in library.SLOTS.values() if d[3] >= 3}
    art = "|".join(re.escape(w) for w in _art_words())
    as_print = "|".join(re.escape(w) for w in _art_words() if w not in _NOT_A_PRINT)
    text = re.sub(rf"(?i)\b({as_print})s?[- ](t-?shirts?|tees?|shirts?|tank tops?|hoodies?|sweat-?shirts?|sweaters?|jumpers?)\b", lambda m: f"{'t-shirt' if m.group(2).lower().startswith('shirt') else m.group(2)} with a {m.group(1)} print", text)  # "a skull shirt"
    adj = r"((?:(?:big|large|huge|giant|small|little|tiny|cool|white|black|red|blue|green|gold|golden|silver|yellow|pink|purple|orange|colou?rful|vintage|cracked|faded|embroidered|glitter|glittery|foil|howling|roaring|flying)\s+)*)"
    place = r"(\s+(?:printed\s+)?(?:on|across|over)\s+(?:the|its|his|her|their|my)\s+(front|back|chest|left chest|left sleeve|right sleeve|sleeve|left leg|right leg|leg|seat)s?\b)?"
    what = [
        ("art", re.compile(rf"(?i)\s*\b(?:with|featuring|showing|(?:that|which)\s+has|has)\s+(?:an?\s+|the\s+|one\s+)?{adj}({art})s?\b(\s+(?:print|graphic|logo|motif|emblem|picture|design|art|image|patch|drawing)\b)?{place}")),
        ("says", re.compile(rf"(?i:\s*\b(?:(?:that|which)\s+)?(?:says|saying|reads|reading|with\s+the\s+(?:words?|text|slogan|lettering|name)|with\s+(?:words?|text|slogan|lettering))\s*:?)\s*(\"[^\"]{{1,60}}\"|'[^']{{1,60}}'|[A-Z0-9][A-Z0-9 !?&.'-]*[A-Z0-9!?]|[\w!?-]+)(?i:{place})")),
        ("number", re.compile(rf"(?i)\s*\b(?:with|has)\s+(?:an?\s+|the\s+)?{adj}(?:number|no\.?|#)\s*(\d{{1,3}})\b{place}")),
    ]
    for kind, rx in what:
        for m in list(rx.finditer(text)):
            before = re.split(r"[,.;]|\band\b(?!.*\b(?:tee|shirt))", text[:m.start()])[-1]
            noun, slot = _head_noun(re.sub(r"(?i)\b(?:with|wearing|in)\b", " ", before)) if before.strip() else (None, None)
            pre = library.SLOTS[slot][2] if slot in library.SLOTS else slot
            if not noun or pre not in rich or not any(_head_noun(" ".join(before.split()[-n:]))[0] for n in (1, 2)):  # the garment stands right before it
                continue
            g = m.groups()
            if kind == "art":
                adjs, hit, said_print, _, where = g
                k = _art_words()[hit.lower()]
                if k in _WORN_TOO and not said_print and not where and pre not in ("top", "layer", "jacket"):
                    continue
                if k in ("crown", "wings", "headphones", "guitar") and not said_print and not where:
                    continue
                got = {"print": k}
            elif kind == "says":
                adjs, (hit, _, where) = "", g
                got = {"print_text": hit.strip("\"'")}
            else:
                adjs, hit, _, where = g
                got = {"print": "number", "print_text": hit}
            hue = _colours(adjs or "")[0]
            if hue:
                got["print_color"] = hue[0][1]
            if re.search(r"(?i)\b(?:big|large|huge|giant)\b", adjs or ""):
                got["print_size"] = .5
            elif re.search(r"(?i)\b(?:small|little|tiny)\b", adjs or ""):
                got["print_size"] = -.5
            for w, s in (("embroider", "embroidered"), ("cracked", "cracked"), ("vintage", "cracked"), ("foil", "foil"), ("glitter", "glitter")):
                if w in (adjs or "").lower():
                    got["print_style"] = s
            spot = {"back": "back", "left chest": "left_chest", "left sleeve": "left_sleeve", "right sleeve": "right_sleeve", "sleeve": "left_sleeve", "left leg": "left_leg", "right leg": "right_leg", "leg": "left_leg", "seat": "seat"}.get((where or "").lower())
            if spot and spot in registry.params()[f"{pre}.print_place"].choice_ids:
                got["print_place"] = spot
            out |= {f"{pre}.{k}": x for k, x in got.items()}
            text = text[:m.start()] + " " * (m.end() - m.start()) + text[m.end():]
    return re.sub(r"  +", " ", text).strip(), out


def _phrases_first(text, name=None, who=None):
    text = _patterned(text)
    text, printed = _prints(text)
    d = _fixed_first(text, name, who)
    return d | {"params": d["params"] | printed} if printed else d


_MACHINE = re.compile(r"(?i)\b(?:robots?|droids?|automat(?:on|a)s?|\w*bots?|mechs?|mecha)\b(?![ -](?:arms?|legs?|hands?|eyes?|costume|mask|suit|helmet|repair\w*|mechanic|engineer|toy|print|dog|parts?|factory|head|builder|expert|designer|pilot|operator|technician))")
_WEAR_OF_MACHINES = (  # how a robot has aged
    (re.compile(r"(?i),?\s*\b(?:(?:very|all|completely|slightly|partly|half|a bit|is|and) )*(?:rusty|rusted|rusting|corroded|(?:covered|caked|eaten|streaked) (?:in|with|by) rust|with (?:some |lots of |patches of |a lot of )?rust(?: (?:all over|(?:on|over|all over) (?:his|its|her|their|the) \w+))?|rust[- ](?:covered|eaten|stained|streaked))\b"), {"cyber.body": "veteran", "cyber.wear": .35}),
    (re.compile(r"(?i)\b(?:(?:very|really) )?(?:old|ancient|antique|obsolete|outdated|decommissioned|decrepit|beaten[- ]up|battered|abandoned|vintage|scrapyard|junkyard|ramshackle)\b"), {"cyber.body": "veteran"}),
    (re.compile(r"(?i)\b(?:(?:very|heavily|badly) )?(?:worn(?:[- ](?:out|down))?|weathered|scratched|scuffed|dented|chipped|damaged|banged[- ]up|battle[- ]?(?:scarred|worn|damaged))\b(?! (?:clothes|shirt|coat|jacket|cloak|boots))"), {"cyber.wear": .5}),
    (re.compile(r"(?i)\b(?:brand[- ]?new|factory[- ]?(?:new|fresh)|new|pristine|spotless|gleaming|immaculate)\b(?! (?:york|orleans|delhi|zealand|mexico|jersey))"), {"cyber.wear": -.8}), (re.compile(r"(?i)\bsleek\b"), {"cyber.body": "scout", "cyber.wear": -.5}))


def _aged_machine(text):
    """"a rusty old robot" -> ("a robot", {"cyber.body": "veteran", ...})"""
    if not _MACHINE.search(text):
        return text, {}
    out = {}
    for pattern, d in _WEAR_OF_MACHINES:
        text, n = pattern.subn(" ", text)
        if n:
            out = d | out
    return (re.sub(r"\s+", " ", re.sub(r"\s*,(?:\s*,)+", ",", text)).strip(" ,;"), out) if out else (text, out)


def _fixed_first(text, name=None, who=None):
    # Fixed phrases first ("crow's feet", "caught in the rain"), then everything else word by word.
    t, fixed = set_phrases(text)
    t, aged = _aged_machine(t)
    fixed |= aged
    if not fixed:
        return _describe(text, name, who)
    if not who and not re.search(r"[a-z]{3}", re.sub(r"\b(?:with|and|the|has|have|some|from|his|her)\b", " ", t.lower())):
        return {"params": fixed, "_notes": []} | ({"name": name} if name else {})
    d = _describe(t, name, who)
    return d | {"params": fixed | d["params"]}


def _shaped(w):
    """"big eyes", "full face": every word of it says nothing by itself, together they do"""
    return bool(w) and w[-1] in ("eyes", "eye", "face") and any(x in SHAPES["face" if w[-1] == "face" else "eyes"] for x in (" ".join(w[:-1]), *w[:-1]) if x not in ("male", "female", "young", "human", "left", "right"))


def _describe(text, name=None, who=None):
    """A person in plain words -> a spec. Everything that was not understood is listed in its notes."""
    text = str(text).strip()
    src = re.sub(r"[“”]", '"', text)
    P = registry.params()
    params, notes, clothes, makeup, leftover = {}, [], [], [], []
    scars, tattoos = [], []
    low = " " + re.sub(r"\s+", " ", src.lower()) + " "

    def take(pattern, group=0):
        nonlocal low
        m = re.search(pattern, low)
        if not m:
            return None
        low = low[:m.start()] + " " + low[m.end():]
        return m if group is None else m.group(group)

    him = re.search(r"\b(he|his|him|himself)\b", low), re.search(r"\b(she|her|hers|herself)\b", low)
    low = re.sub(r"\b((?:scars?|tattoos?|burns?|bruises?|cuts?|freckles|blood|dirt|mud|sweat|birthmark)(?: \w+){0,2}?) over\b", r"\1 on", low)
    # ---- numbers first: they cannot be mistaken
    m = take(r"\b(\d{2,3})[\s-]*(?:years?|yrs?|y)?[\s/-]*(?:old|yo|o)\b", None) or take(r"\baged?[\s:]*(?:of )?(\d{2,3})\b", None) or take(r"\b(\d{2,3}) years?\b(?: of age)?", None) or take(r"(?:^|(?<=[,;(]))\s*(1[89]|[2-9]\d)\s*(?=[,;).]|$)", None)
    if m:
        params["identity.age"] = int(m.group(1))
    m = "identity.age" not in params and take(r"\b(?:in (?:his|her|their|the) )?(early|mid|middle|late)?[\s-]*(?:(\d)0'?s|(twenties|thirties|forties|fifties|sixties|seventies|eighties|nineties))\b(?! (?:style|makeup|look|dress|hair|disco|jacket))", None)
    if m:
        params["identity.age"] = age_in_words(f"{m.group(1) or ''} {m.group(2) + '0s' if m.group(2) else m.group(3)}")
    m = take(r"\b(\d(?:\.\d+|,\d+)?\s*m(?:et(?:er|re)s?)?|\d{3}\s*cm|\d\s*(?:'|ft|feet|foot)\s*\d{0,2}\s*(?:\"|in(?:ches)?|'')?)(?: tall| high)?(?=[\s,.;])", 1)
    if m:
        params["body.height"] = m.strip()
    m = take(r"\b(\d{2,3}(?:\.\d+)?\s*(?:kg|kilos?|kilograms?|lbs?|pounds))\b", 1)
    if m:
        params["weight"] = m
    m = take(r"\b(?:named|called|name is|name:)\s+((?:(?:dr|mr|mrs|ms|miss|sir|dame|lady|lord|captain|sergeant|professor|father|sister|brother)\.? )?[a-z][\w'-]+(?: (?!(?:who|that|which|with|and|in|is|was|has|wearing|from|at|on|aged?|for|of|but|because|when|while|she|he|they|whose)\b)[a-z][\w'-]+)?)(?=[\s,.;])", 1)
    name = name or (m.title() if m else None)
    low = re.sub(r"\bfacial hair\b", "beard", low)
    # ---- one part of the sentence after the other
    low = re.sub(r"\b(salt)[ -](?:and|n|&)[ -](pepper)\b", r"\1_and_\2", low)
    low = re.sub(r"\bshirt and tie\b", "shirt_and_tie", low)
    low = re.sub(r"(\w)-(eyed|haired|skinned|faced|nosed|lipped|bearded|chested|shouldered|legged|jawed|cheeked|eared|chinned|toothed|bodied|built)\b", r"\1 \2", low)
    low = re.sub(r"\beyed\b", "eyes ,", low)
    for a, b in (("haired", "hair"), ("skinned", "skin"), ("faced", "face"), ("nosed", "nose"), ("lipped", "lips"), ("shouldered", "shoulders"), ("jawed", "jaw"), ("cheeked", "cheeks"), ("eared", "ears"), ("legged", "legs"), ("bearded", "beard"), ("chested", "chest"), ("bodied", "body"), ("built", "build"), ("moustached|mustached", "moustache")):
        low = re.sub(rf"\b(?:{a})\b", b + " ,", low)
    segs = re.split(r"[,.;\n!?()]+|\b(?:wearing|wears|dressed in|dressed as|clad in|sporting|with|who has|has|having|holding|carrying|who|that is|and is|he is|she is|they are|over|while)\b", low)
    # "and" separates only when both sides stand on their own
    parts = []
    for s in segs:
        bits = re.split(r"\band\b|&|\+", s)
        cur = bits[0]
        for b in bits[1:]:
            ca, cb = _colours(cur.split()[-1] if cur.split() else ""), _colours(" ".join(b.split()[:1]))
            if ca[0] and cb[0]:
                cur += " and " + b
            else:
                parts.append(cur)
                cur = b
        parts.append(cur)
    role, sexes, build = None, [], []
    species = None
    clothes_mode = False
    V = Values(registry.defaults(), registry.Notes(), "description")
    for s in parts:
        s = s.replace("_and_", " and ").strip()
        s = re.sub(r"^(a|an|the|some|his|her|their|in)\s+", "", s.strip())
        if not s.strip() or all(w in _SKIP for w in _norm(s).split()) and not _shaped(_norm(s).split()):
            m = re.search(r"\bvery (tall|short)\b", _norm(s))
            if m:
                params.setdefault("body.height", m.group(0))
            for w in _norm(s).split():
                _person_word(w, params, sexes, build)
            continue
        n = _norm(s)
        w = n.split()
        if all(x in _NATURE for x in w):  # "glamorous [diva]"
            leftover += w
            continue
        st = [_stem(x) for x in w]
        sset = set(st)
        for x in w:
            if x in _PEOPLE:
                sexes.append(_PEOPLE[x])
            elif x.endswith("woman"):
                sexes.append(0.0)
            elif x.endswith("man") and x not in ("human", "german", "roman", "ottoman", "shaman", "caiman") and not _surnamed(x, src):  # Dr. Lena Hoffman is no man
                sexes.append(1.0)
        # features
        if sset & {"scar", "scarred", "scarring"} and not sset & {"beard"}:
            scars.append(s)
            continue
        if sset & {"tattoo"}:
            tattoos.append(s)
            continue
        if not sexes and re.search(r"\b(?:comb ?over|bald(?:ing)?|receding|horseshoe|tonsure)\b", n) and not re.search(r"\b(?:she|her|woman|girl|lady)\b", src.lower()):  # hardly ever a woman, when nobody says it
            sexes.append(1.0)
        noun, slot = _head_noun(n)
        if sset & {"beard", "goatee", "stubble", "mustache", "unshaven"} or "clean shaven" in n or "five oclock shadow" in n:
            params["beard"] = (params.get("beard", "") + " " + s).strip() if not re.search(r"clean.?shaven", s) else "none"
            if "clean" not in n:
                sexes.append(1.0)
            continue
        if sset & {"lipstick", "eyeliner", "eyeshadow", "mascara", "makeup", "blush", "blusher"} or "smoky eyes" in n or "smoky eye" in n or re.search(r"\b(red|black|dark|glossy|purple|pink|painted|crimson|ruby|scarlet|burgundy) lips\b", n) or "face paint" in n or "warpaint" in sset:
            makeup.append(s)
            continue
        if "hair" in sset or (not {x for x in w if x not in _PEOPLE and x not in _AGES} <= _FIGURE and not {x for x in w if x not in _PEOPLE and x not in _AGES} <= lx.MOODS.keys() | lx.MOOD_WORDS.keys() and _names_a_cut(w, n) and slot in (None, "") ) or (set(w) & _HAIRY and (not slot or w[-1] in _HAIRY)):
            if set(w) & {"bald", "balding"}:  # "fat bald man": only that word is about hair
                hue = [x for x in f"{params.get('hair', '')} {s}".split() if x in _HAIR_HUES]
                params["hair"] = "bald" if "bald" in w else " ".join([*dict.fromkeys(hue), "balding"])
                w = [x for x in w if x not in hue]
                w = [x for x in w if x not in ("bald", "balding", "completely", "head", "headed", "hair", "partially", "slightly", "totally")]
                s = n = " ".join(w)
                if not s:
                    continue
            else:
                m2 = [x for x in w if x in _PEOPLE or x in _AGES]
                rest = _persons(" ".join(w), params, sexes, build, only=("person", "age")) if m2 else " ".join(w)
                params["hair"] = (params.get("hair", "") + " " + rest).strip()
                continue
        if sset & {"eye"} and not slot or w[-1:] == ["eyes"]:
            params["eyes"] = (params.get("eyes", "") + ", " + s).strip(", ")
            continue
        if sset & {"skin", "complexion"}:
            params["skin"] = (params.get("skin", "") + ", " + s).strip(", ")
            continue
        pw = [x for x in st if x in _part_words() and x not in ("back", "face")]
        if pw and not (slot and w[-1] not in _FACE_NOUNS.split()):
            hit = False
            got, bad = _any_part(n, V)
            if got:
                for c, x in got.items():
                    params[c] = x
                hit = True
                leftover += [b for b in bad if b not in _SKIP]
            if hit:
                continue
        if ("face" in sset) and not slot:
            got, bad = shape_words("face", re.sub(r"\bface\b", " ", n), V)
            if got:
                params |= got
                leftover += [b for b in bad if b not in _SKIP]
                continue
        if slot and len(w) > 1 and w[-1] in ("black", "white", "brown"):  # "the jeans black" says nothing about the person
            w = [w[-1], *w[:-1]]
            s = n = " ".join(w)
        # who, how old, what build, where from; what is left names clothes, a role or something unknown
        rest = _persons(n, params, sexes, build)
        sp = next((k for k in _species_words() if k in n and re.search(rf"\b{k}s?\b(?! (?:arms?|legs?|hands?|eyes?|limbs?)\b)", n)), None)  # before the persons are taken out: "cat girl", "lizard man"; a robot arm is worn
        if sp and sp != "human":
            species = sp
            rest = re.sub(rf"\b({'|'.join(sp.split())})s?\b", " ", rest)
        r = None if who and who.role else role_in(rest)
        rest_noun, rest_slot = _head_noun(rest)
        if r and (not rest_slot or _key(r) in _ck(rest) and _key(r) == _ck(rest)) and not (rest_slot and pick(rest, V).exact and len(rest.split()) > len(r.split())):
            role = role or r
            x = lx.ROLES[r][0]
            if x:
                sexes.append(1.0 if x == "m" else 0.0)
            rest = " ".join(t for t in rest.split() if _stem(t) not in _key(r).split())
            rest_noun, rest_slot = _head_noun(rest)
        rest = " ".join(t for t in rest.split())
        if rest_slot:
            clothes.append(s if rest_slot and _norm(s) == n and len(rest.split()) == len(w) else rest)
            continue
        if not rest.strip() or all(t in _SKIP for t in rest.split()):
            continue
        got, bad = _loose_words(rest, params, V, src)
        leftover += bad
    if role and clothes:  # "witch ... black hat": the hat of a witch
        for i, c in enumerate(clothes):
            if len(c.split()) < 4:
                p = pick(f"{role} {c}", V)
                if p.item and p.exact and set(_tokens(role)) <= (p.item.title | {t for x in p.item.tags for t in _tokens(x)}) and p.noun and p.noun in p.item.words:
                    clothes[i] = f"{role} {c}"
    known = set(STYLES) | (set() if who and who.role else {t.replace("_", " ") for e in _wardrobe() for t in e.tags})  # "captain" is no style of a starship pilot
    caps = [_norm(x) for x in re.findall(r"[^\W\d_][\w'-]*", re.split(r"[,.;:(\n]", src)[0]) if x[0].isupper()]
    own_name = set(caps) if any(x in _TITLES or any(x in names for names in lx.NAMES) for x in caps[:2]) else set()  # Mary Baker
    styles = [x for x in leftover if x in known and x not in own_name and x not in ("red", "white", "orange", "yellow", "brass", "rose", "snow", "plain", "print", "base", "modern", "animal", "party", "summer", "winter", "metal", "street", "rock")]
    if styles and style_pieces(" ".join(styles), V):
        leftover = [x for x in leftover if x not in styles]
        clothes = [" ".join(styles) + " outfit", *clothes]
    if makeup:
        params["makeup"] = ", ".join(makeup)
    if scars:
        params["scars"] = [re.sub(r"\s+", " ", s) for s in scars]
    if tattoos:
        params["tattoos"] = tattoos
    if clothes:
        params["clothes"] = clothes
    if build:
        params["build"] = ", ".join(build)
    if species:
        params["species"] = species
    if role:
        params["role"] = role
    if not sexes and bool(him[0]) != bool(him[1]):
        sexes = [1.0 if him[0] else 0.0]
    if not sexes and who and who.sex is not None:
        sexes = [who.sex]
    if not sexes and any(re.search(r"\b(?:dress|skirt|gown|heels|blouse|bikini|bra|sundress|leotard|tutu|bustier|corset)\b", c) for c in clothes):  # "tiny fairy, pink dress"
        sexes = [0.0]
    left = [x for x in dict.fromkeys(leftover) if x not in _SKIP and len(x) > 1]
    if left:  # "Captain Elena Vos, 45, ...": what nobody knows and starts with a capital letter is the name
        first = re.split(r"[,.;:(\n]", src)[0]
        caps = [x for x in re.findall(r"[^\W\d_][\w'-]*", first) if x[0].isupper() and (_norm(x) in left or x.lower() in left or "-" in x and all(y in left for y in _norm(x).split())) and not re.search(rf"\b(?:from|in|near|at)\s+(?:the\s+)?(?:[A-Z][\w'-]*\s+)*{re.escape(x)}\b", first)]  # not the place
        if caps and (len(caps) < 4):
            name = name or " ".join(caps)
            left = [x for x in left if x not in [_norm(c) for c in caps] and x not in [c.lower() for c in caps] and x not in [y for c in caps if "-" in c for y in _norm(c).split()]]  # McCall is "mc call" after _norm
    if not sexes and "identity.sex" not in params and name and sex_of_name(name) is not None:
        params["identity.sex"] = sex_of_name(name)
        notes.append({"level": "info", "param": "identity.sex", "message": f"{name} is usually the name of a {'man' if params['identity.sex'] else 'woman'}. Set identity.sex (0 female to 1 male) if that is wrong."})
    elif not sexes and "identity.sex" not in params and name and not (who and who.role and not who.only_clothes and roles.likely_sex(who.role, 0) == roles.likely_sex(who.role, 1) == roles.likely_sex(who.role, 2) == roles.likely_sex(who.role, 3) == roles.likely_sex(who.role, 5)) and (sound := origins.sex_of_sound(name)) is not None:
        params["identity.sex"] = sound
        notes.append({"level": "info", "param": "identity.sex", "message": f"{name} sounds like the name of a {'man' if sound else 'woman'}. Set identity.sex (0 female to 1 male) if that is wrong."})
    if sexes:
        params["identity.sex"] = sexes[0]
    elif "identity.sex" not in params and who and who.role and not who.only_clothes:
        s = params["identity.sex"] = roles.likely_sex(who.role, who.seed)
        notes.append({"level": "info", "param": "identity.sex", "message": f"The words do not say whether this is a woman or a man: made a {'man' if s else 'woman'}. Set identity.sex (0 female to 1 male)."})
    elif "identity.sex" not in params:
        s = params["identity.sex"] = (roles.being_sex(species, zlib.crc32(_norm(text).encode())) if species else None) or 0.0
        notes.append({"level": "info", "param": "identity.sex", "message": f"The words do not say whether this is a woman or a man: made a {'man' if s else 'woman'}. Set identity.sex (0 female to 1 male)."})
    params = {"identity.sex": params.pop("identity.sex")} | params if "identity.sex" in params else params
    left = [x for x in left if _key(x) not in lx.ROLES and not re.search(rf"\b(?:from|in|of|at|near)\s+(?:the\s+)?(?:[A-Z][\w'-]*\s+)*{re.escape(x.capitalize())}\b", src)]  # a nurse from Texas
    left = [x for x in left if roles.names().get(x) != "civilian"]  # "a neighbour, retired soldier": the soldier counts
    second = [x for x in left if who and who.role and x in roles.names()]
    if second:
        notes.append({"level": "info", "param": "description", "message": f"One occupation decides the clothes: {who.name} was taken, {', '.join(second)} was left out. Name the clothes to mix both."})
        left = [x for x in left if x not in second]
    if "ethnicity" in params:  # "half Korean": the share was read together with the people
        left = [x for x in left if x not in ("half", "quarter", "mostly", "part", "partly")]
    left = [x for x in left if x not in _SCENE or not re.search(rf"(?i)\b(?:at|in|on|by|near|outside|inside|behind|around|of|from|through)\b[^,.;]{{0,40}}\b{x}\b", src)]  # "at a street market": where somebody is
    nature = [x for x in left if x in _NATURE]
    if nature:
        notes.append({"level": "info", "param": "description", "message": f"{', '.join(nature)}: says nothing about the looks and was left out."})
    pets = [x for x in left if x in _PETS]
    if pets:
        notes.append({"level": "warning", "param": "description", "message": f"{', '.join(pets)}: animals are not made here, they come from your game. People with the features of animals are there: find(\"cat\")."})
    held = [x for x in left if x in _PROPS and x not in pets]
    if held:
        notes.append({"level": "warning", "param": "description", "message": f"{', '.join(held)}: things in the hand come from your game. The exported files have attachment points on both hands (grip_right and grip_left) for them."})
    left = [x for x in left if x not in _NATURE and x not in _PROPS and x not in _PETS]
    left, acts = _what_they_do(src, left)
    if acts:
        notes.append({"level": "info", "param": "description", "message": "Left out, says nothing about the looks: " + ", ".join(f"'{x}'" for x in acts) + f". {_ACTIONS}"})
    plain_folk = left and not who and set(params) <= {"identity.sex", "pose", "pose.look_x", "pose.head_turn"} and not sexes and (_is_somebody(text, left) or bool(re.search(r"(?i)\b(?:person|people|human|somebody|someone|character|npc|citizen|individual|adult)\b", text)))
    if plain_folk:
        notes.append({"level": "error", "param": "description", "message": f"Nothing is known here about '{' '.join(left)}': an ordinary person was made. Say in other words what this person wears and looks like."})
        left = []
    if left:
        notes.append({"level": "warning", "param": "description", "message": f"Not understood: {', '.join(left)}. Use find(\"...\") to look for a control or a garment."})
    if (not params or left and not sexes and set(params) <= {"identity.sex"}) and not who and not plain_folk:  # "asdf qwer" is nobody
        from .api import HumanoidError

        raise HumanoidError(f"Nothing in '{text[:80]}' could be understood. Describe age, sex, build, hair, face and clothes, for example \"tall old fisherman, grey beard, yellow raincoat\", or give a JSON object.")
    if name is None:
        w = (who and who.role and who.name) or role or species or ("woman" if not params.get("identity.sex", 0) else "man")
        name = w.title()
    return {"name": name, "seed": zlib.crc32(_norm(text).encode()) % 2**31, "params": params, "_notes": notes}


_PETS = frozenset("cat dog parrot fish raven crow falcon hawk owl eagle rat monkey horse pony puppy kitten snake pet goat sheep chicken cats dogs horses birds pigeon pigeons bird sheepdog camel donkey mule cow cattle pig pigs shark sharks whale dolphin elephant lion tiger bear hamster rabbit rabbits bee bees butterfly".split())


def _is_somebody(text, left):
    """'a croupier': real words for somebody, although no table here knows them. 'asdf qwer' and 'a chair' are nobody."""
    from . import hear

    t = _norm(text).split()
    last = t[-1] if t else ""
    return 1 < len(t) < 7 and t[0] in ("a", "an", "the", "my", "one", "some") and all(hear._english(x) for x in left) and bool(re.search(r"(?:er|or|ist|man|men|woman|women|ian|eer|ant|ent|ess|ee|ard|smith|wright|monger|keeper|master|maker|boy|girl|kid|lady|folk|ling|ster|ite|ic|ary|ive|ice|expert|fan|addict|chief|boss|star|hero|pro|geek|freak)s?$", last))


def _person_word(w, params, sexes, build):
    if w in _PEOPLE:
        sexes.append(_PEOPLE[w])
    if w in _AGES and "identity.age" not in params:
        params["identity.age"] = _AGES[w]
    if w in ("tall", "short") and "body.height" not in params:
        params["body.height"] = w


def _names_a_cut(w, n):
    """"a grey crew cut", "a black mohawk"; but "grey skin" is no skin fade"""
    left = [x for x in w if x not in _NOT_THE_CUT]
    if len(left) < 2:
        return best(n, _choice_entries("hair.style"), .8)
    hit = best(" ".join(left), _choice_entries("hair.style"), .8)
    return hit if hit and all(x in hit.words or x in hit.title or x in ("cut", "hair", "style", "hairstyle", "haircut") for x in left) else None  # "a tired single mum" has no single braid


_NOT_THE_CUT = frozenset("long short messy big neat white grey gray black brown blond blonde red ginger auburn silver golden".split())  # "a grey crew cut": what the name of a cut does not say
_HAIR_HUES = frozenset("white grey gray black brown blond blonde red ginger auburn silver dark light golden sandy graying greying".split())


_HAIRY = frozenset("sidecut parting updo hairline part ponytail ponytails braid braids plait plaits bun buns pigtails locs dreads dreadlocks afro mohawk bald balding undercut curls ringlets bangs fringe cornrows topknot bob pixie mullet hairdo buzz buzzcut tonsure twists quiff pompadour updo chignon perm".split())
_FIGURE = frozenset("thin thick slim lean skinny tall short big small heavy wide narrow full flat average medium and very quite rather too so really pretty fairly painfully extremely unhealthily is are a an bit little person".split())  # "thin" alone is the figure, not the hair
_THINGS = frozenset("""accent voice dog cat bird parrot sword axe knife gun rifle staff stick cane cigar cigarette pipe book bag basket briefcase suitcase umbrella chain frames rims lenses soles heels collar cuffs sleeves laces
    stripes buttons pockets zipper fabric cloth cotton denim knit fur makeup lipstick eyeliner nails polish tattoo tattoos scar scars wound bandage bandages stitches sunglasses glasses spectacles jewellery jewelry pearls piercing
    piercings headphones helmet armour armor shield cape cloak mask veil crown tiara wings horns tail appetite temper smile grin laugh steps stride""".split())
_BREAKS = frozenset("a an the of in on with and or who whose that which is are has have had his her their he she they wears wearing wear for to from at but".split())


def _of_a_thing(w, i):
    """Do the words after an adjective lead to something worn or held ("thick black wool | scarf") and not to the person? Then the adjective says nothing about the body."""
    slots = _slot_words()
    for j in range(i, min(i + 5, len(w))):
        if w[j] in _BREAKS or w[j] in _PEOPLE or w[j] in lx.ROLES:
            return False
        if w[j] in _THINGS or _ck(w[j]) in slots or j + 1 < len(w) and _ck(" ".join(w[j:j + 2])) in slots:
            return True
    return False


_LOOKS = frozenset("beautiful pretty handsome attractive gorgeous cute ugly stunning elegant plain".split())
_NO_GARMENT_WORD = frozenset("thick thin huge massive chunky heavy fat big large small tiny broad beautiful pretty handsome attractive gorgeous cute ugly stunning giant bulky solid strong".split())


def _persons(n, params, sexes, build, only=None):
    """Take the words about age, height, ancestry, build, mood and beauty out of a text and note them. Returns the rest."""
    w = n.split()
    i, rest = 0, []
    while i < len(w):
        for k in range(min(3, len(w) - i), 0, -1):
            t = " ".join(w[i:i + k])
            if (t in ("tall", "short", "very tall", "very short") or t in BUILDS or t in _AGES and t not in ("child", "kid", "teen", "teenager") or t.split()[-1] in _LOOKS or t in lx.MOODS or t in lx.ANCESTRY and t not in ("black", "white")) and not (t in lx.MOODS and w[i + k:i + k + 1] and w[i + k] in ("smile", "grin", "laugh", "smirk", "eyes", "face")) and _of_a_thing(w, i + k):
                if t in _NO_GARMENT_WORD or t in lx.MOODS:  # says something about the thing that no control has
                    break
                continue
            if t in _AGES:
                if t == "old" and i + k < len(w) and _ck(w[i + k]) in _slot_words():
                    continue
                params.setdefault("identity.age", _AGES[t])
                break
            if t in _PEOPLE:
                if t not in lx.ROLES or t in ("man", "woman"):
                    break
                continue
            if t in ("adult", "person", "human", "character", "people", "guy", "figure"):
                break
            if only and "all" not in only:
                continue
            if t in ("tall", "short", "very tall", "very short"):
                params.setdefault("body.height", t)
                break
            if t in ("beautiful", "pretty", "handsome", "attractive", "gorgeous", "good looking", "cute", "ugly", "stunning", "elegant", "plain looking"):
                for c, x in SHAPES["face"].get(t.replace(" looking", ""), {}).items():
                    params.setdefault(c, V_first(x))
                break
            if t in lx.ANCESTRY and not (k == 1 and t in ("black", "white", "roman", "american", "western", "mixed", "any", "human") and i + 1 < len(w) and (w[i + 1] not in _PEOPLE and w[i + 1] not in ("person", "male", "female", "elderly", "adult") and not w[i + 1].endswith("man") or _head_noun(" ".join(w[i + 1:]))[1])):  # a black cowboy, but a black cowboy hat
                got, _ = ancestry_words(" ".join(w))
                params.setdefault("ethnicity", " ".join(x for x in w if x in ("half", "quarter", "mostly", "part") or any(x in a.split() for a in lx.ANCESTRY)))
                break
            if t in ("average build", "normal build", "medium build", "average height", "medium height", "normal height", "build", "height"):
                break
            if t in ("tiny", "big", "heavy", "strong", "broad") and all(x in _AGES or x == t or x in _SKIP for x in w):  # "tiny old [lady]": the noun was taken as a role before
                build.append(t)
                break
            if t in BUILDS and t not in ("tall", "short", "big", "small", "heavy", "straight", "round", "large", "model", "average", "hero", "warrior", "soft", "standard", "giant", "bear", "tank", "dwarf", "solid", "cut", "medium", "compact", "tiny", "broad", "strong") or t in ("strong", "big", "heavy", "broad", "tiny", "average build") and i + k < len(w) and (w[i + k] in _PEOPLE or w[i + k].endswith("man")):
                build.append(t)
                break
            if t in lx.MOODS and t not in ("none", "default", "normal", "kind", "warm", "cold", "wise", "hip", "mean", "neutral", "bold", "cry", "cross"):
                old = params.get("expression")  # "tired and angry": _mood gets both, it mixes them or says which one it took
                params["expression"] = t if not isinstance(old, str) else old if t in old else f"{old}, {t}"
                break
            if k > 1 and _norm(t) in {_norm(p) for p in lx.POSES} or t in ("sitting", "seated", "walking", "fighting"):
                params.setdefault("pose", t)
                break
        else:
            rest.append(w[i])
            i += 1
            continue
        i += k
    return " ".join(rest)


def V_first(x):
    return x[0] if isinstance(x, tuple) else x


def _loose_words(text, params, V, raw=""):
    """Words that belong to no garment and no part: 'freckled', 'weathered', 'muddy', 'glasses'."""
    P = registry.params()
    bad = []
    w = [x for x in _norm(text).split() if x not in _SKIP]
    i = 0
    while i < len(w):
        for k in range(min(3, len(w) - i), 0, -1):
            t = " ".join(w[i:i + k])
            skin = {_norm(a): b for a, b in lx.SKIN.items()}
            if t in skin and skin[t] and t not in ("light", "dark", "medium", "white", "black", "brown", "golden", "warm", "clear", "clean", "natural", "human", "old", "bad", "soft", "deep"):
                if "skin.tone" in skin[t] and "skin" not in params and (m := _SUNNED.search((raw or str(text)).replace("-", " "))):
                    params["skin"] = m.group(0).lower()  # as much darker as the sun makes this very person
                    break
                for c, x in skin[t].items():
                    params.setdefault(c, x)
                break
            if t in SHAPES["face"] and t not in ("big", "large", "small", "long", "short", "strong", "wide", "flat", "square", "average", "normal", "human", "soft", "hard", "full", "natural"):
                for c, x in SHAPES["face"][t].items():
                    params.setdefault(c, V_first(x))
                break
            pid = registry.locate(t) if len(t) > 3 else None
            if pid and P[pid].kind == "slider" and P[pid].min == 0 and pid.split(".")[0] not in ("expression", "identity"):
                params.setdefault(pid, .55)
                break
            if t in HAIR_COLORS and t in ("blond", "brunette", "redhead", "ginger", "platinum blond"):
                params["hair"] = (params.get("hair", "") + " " + t).strip()
                break
        else:
            bad.append(w[i])
            i += 1
            continue
        i += k
    return {}, bad


# ---------------------------------------------------------------- changing somebody who exists
STEPS = {m: expand(t) for m, t in lx.STEPS.items()}
_MUCH = {None: 1.0, .2: .3, .25: .35, .3: .4, .45: .6, .5: .7, .6: .8, .8: 1.4, .9: 1.8, 1.0: 2.0}
_NOT_MORE = frozenset("slender tender clever bitter upper outer inner under over other leather silver copper amber ginger timber lavender soldier officer winter summer sweater sneaker trouser loafer slipper choker eyeliner liner blazer bomber fisher her never ever flower tiger water corner center finger shoulder powder feather cover".split())


def _more(w):
    """Is this word a step from here: wider, bigger, less ..."""
    return w in ("more", "less", "fewer") or len(w) > 4 and w.endswith("er") and w not in _NOT_MORE or w == "worse"


def step(name, text, V):
    """{"hair": "a bit longer, red"} about somebody who exists: ({control: value}, the words that are no steps)"""
    table = STEPS.get(name)
    if not table or not any(_more(w) for w in _norm(text).split()):
        return {}, text
    out, left = {}, []
    for chunk in _SPLIT.split(str(text)):
        k, n = registry._strength(_norm(chunk))
        n = " ".join(w for w in n.split() if w not in ("the", "a", "her", "his", "it", "now", "hair", "beard", "skin", "makeup", "build", "body", "than", "before", "even", "still", "in", "color", "tone", "looking"))
        k2, n = registry._strength(n)
        k, sign, rest = k2 if k is None else k, 1, []
        w = n.split()
        i = 0
        while i < len(w):
            for m in (3, 2, 1):
                t = " ".join(w[i:i + m])
                hit = table.get(t)
                if hit is None and t.startswith("less "):
                    hit, sign = table.get("more " + t[5:]), -1
                if hit is not None:
                    for c, x in hit.items():
                        if c in V:
                            now = _height(V) if c == "body.height" else V[c]
                            out[c] = round(out.get(c, now) + sign * x * _MUCH.get(k, 1.0), 4)
                    i, sign, k = i + m, 1, None
                    break
                sign = 1
            else:
                rest.append(w[i])
                i += 1
        if rest:
            left.append(" ".join(rest))
    return out, ", ".join(left)


def _part_steps(part, text, V):
    """'a bit wider, less pointed' about a nose that exists"""
    out, left = {}, []
    P = registry.params()
    for chunk in _SPLIT.split(str(text)):
        k, n = registry._strength(_norm(chunk))
        w = [x for x in n.split() if x not in ("the", "a", "her", "his", "even", "still", "than", "before")]
        if not any(_more(x) for x in w):
            left.append(chunk)
            continue
        sign = -1 if w and w[0] in ("less", "fewer") else 1
        w = [x for x in w if x not in ("more", "less", "fewer")] or ["big"]
        got, bad = shape_words(part, " ".join(w), V)
        if bad or not got:  # straighter -> straight, wavier -> wavy, bigger -> big
            for cut in (lambda x: x[:-2], lambda x: x[:-1], lambda x: x[:-3] + "y", lambda x: x[:-3]):
                g2, b2 = shape_words(part, " ".join(cut(x) if _more(x) else x for x in w), V)
                if g2 and not b2:
                    got, bad = g2, b2
                    break
        if bad or not got:
            left.append(chunk)
        for c, x in got.items():
            p = P[c]
            if isinstance(x, (int, float)) and not isinstance(x, bool) and p.kind == "slider":
                out[c] = round(min(max(V[c] + sign * (x - p.default) * .42 * _MUCH.get(k, 1.0), p.min), p.max), 4)
            else:
                out[c] = x
    return out, ", ".join(left)


def topic(key):
    """What a key talks about, so that two ways of saying the same thing can be told apart from two things: control id, macro name or None"""
    what, x = meaning(key, "x")
    return x if what == "control" else x.name if what == "words" and x is not _GARMENT else _slot_words().get(_ck(str(key).split(".")[-1]))


@functools.lru_cache(maxsize=1)
def _folk_rx():
    no = {"black", "white", "brown", "olive", "tan", "dark", "fair", "pale", "light", "mixed", "native", "island", "asian fusion"}
    return re.compile(r"(?i)\b(" + "|".join(sorted((re.escape(k) for k in lx.ANCESTRY if k not in no and k.split()[0] not in no), key=len, reverse=True)) + r")\s+(?=(?:with|in|wearing|who|whose|has|having)\b)")


def _strand_hue(name):
    """The colour of tips and streaks from a word, "" when the word is no colour"""
    try:
        return registry.named_color(name) or ""
    except Exception:
        return ""


def _folk_alone(text):
    """"a French florist with a wavy bob" without the florist is "a French with a wavy bob": where she comes from, not a French bob"""
    return _folk_rx().sub(r"\1 person ", text)


def sex_of_name(name):
    """0 for a woman's first name, 1 for a man's, None when it could be anybody"""
    from . import origins

    if origins.title_sex(name) is not None:
        return origins.title_sex(name)
    if re.match(r"(?i)\s*jean[- ](?:luc|paul|pierre|claude|jacques|marc|michel|louis|fran.ois|baptiste|ren.|yves|philippe)\b", str(name)):
        return 1.0
    w = _norm(name).split()
    while len(w) > 1 and w[0] in _TITLES:
        w = w[1:]
    for sex, names in enumerate(lx.NAMES):
        if w and w[0] in names and w[0] not in lx.NAMES[1 - sex]:  # only the first name: Nisha Ahmed is a woman, although Ahmed is a man's name
            return float(sex)
    return None


_TITLES = frozenset("mr mrs ms miss mister madam madame sir lt col colonel cmdr commander pvt cpl corporal admiral ensign chief count countess duke duchess baron baroness earl master marshal deputy coach captain cpt capt senator governor president mayor bishop pope saint st brother uncle aunt grandpa grandma nurse guard soldier warden sheriff specialist recruit cadet boss don dona signor senor monsieur herr frau old young big little tiny tall fat dr doctor prof professor captain cpt sergeant sgt lieutenant general major private agent officer inspector detective judge reverend father brother king prince lord sir queen princess lady sister mother mad crazy blind silent evil good dark red black white grey test hero npc the my".split())


_VERB = re.compile(r"^(?:please|now|then|also|and|but|just|maybe|can you|could you|i want|i would like|i d like|we need|let s|lets|try|do|with|he|she|they|it|should|needs?|must|to|make|give|put|add|let|get|have|has|turn|paint|dye|tint|recolou?r|colou?r(?= (?:the|her|his|their|its) )|set|change|keep|wear(?:ing)?|dress(?= (?:her|him|them|it|up|as|in|like)\b)|be|look|looks|her|him|them|his|their|its|it|the character|the person|this person|character|on|in|into|a pair of|some|a|an|the)\s+")
_SWAP = re.compile(r"^(?:swap|replace|exchange|trade|switch)\s+(?:out )?(?:the |her |his |their |its )?(.+?)\s+(?:for|with|by)\s+(.+)$")
_GONE = re.compile(r"^(?:take off|take away|remove|delete|lose|get rid of|drop|without|no|clear|strip|ditch|erase|stop wearing|not? wearing)\s+(?:(?:the|her|his|their|its|any|all|of|that|those|these)\s+)*(.+?)(?: off| away)?$")
_BECOMES = re.compile(r"^(?:(?:change|set|turn|switch|make|dye|colou?r|paint|replace|swap)\s+)?(?:the |her |his |their |its )?([a-z][a-z ._0-9]*?)\s*(?: to be| to| into| with|=|:)\s+(.+)$")


_TOO_MUCH = {"big": "smaller", "large": "smaller", "huge": "smaller", "small": "bigger", "tiny": "bigger", "long": "shorter", "short": "longer", "wide": "narrower", "narrow": "wider", "tight": "looser", "loose": "tighter", "baggy": "tighter", "dark": "lighter", "light": "darker", "pale": "darker",
        "bright": "darker", "thick": "thinner", "thin": "thicker", "full": "thinner", "round": "narrower", "pointy": "rounder", "pointed": "rounder", "flat": "fuller", "straight": "curlier", "curly": "straighter", "high": "lower", "low": "higher"}


_CLOTHES_WORDS = r"clothes|clothing|outfit|uniform|costume|garments?|jacket|coat|shirt|t-?shirt|top|blouse|sweater|hoodie|trousers|pants|jeans|shorts|skirt|dress|gown|suit|apron|cape|cloak|robe|shoes|boots|sneakers|gloves|hat"
_SKIN_WORDS = r"face|skin|cheeks?|nose|forehead|chin|jaw|lips?|mouth|brows?|eyes?|hands?|fists|knuckles|arms?|neck|chest|head|body"
_AMOUNTS = (  # what there can be more or less of: words, controls of the skin, controls of the clothes
    (r"(?:forehead|brow) (?:wrinkles|lines)", "wrinkles.forehead", ""), (r"crow'? ?s'? feet", "wrinkles.crow", ""), (r"(?:smile|laugh) (?:lines|wrinkles)", "wrinkles.smile", ""), (r"wrinkles", "wrinkles.amount", ""),
    (r"freckles", "freckles.amount", ""), (r"moles|beauty (?:spots|marks)", "moles.amount", ""), (r"eye ?bags|(?:puffy )?bags under (?:the |his |her |their )?eyes", "under_eyes.bags", ""),
    (r"(?:dark )?(?:circles|shadows|rings) (?:under|around) (?:the |his |her |their )?eyes|dark circles|eye circles", "marks.dark_circles", ""), (r"mud", "marks.mud", "outfit.mud"), (r"dirt|grime", "marks.dirt", "outfit.dirt"),
    (r"dust", "", "outfit.dust"), (r"snow", "", "outfit.snow"), (r"stains", "", "outfit.stains"), (r"blood", "blood.splatter blood.nose blood.mouth blood.head blood.hands", "outfit.blood"),
    (r"scars?", "scar.cheek scar.brow scar.eye scar.lip scar.nose scar.forehead scar.chin scar.jaw", ""), (r"bruis(?:es?|ing)", "bruise.cheek bruise.eye_left bruise.eye_right bruise.jaw bruise.lip bruise.knuckles bruise.body", ""),
    (r"blush|rouge", "blush.amount", ""), (r"lipstick", "lipstick.amount", ""), (r"tears", "eyes.tears eyes.tear_tracks", ""))
_MORE_LESS = re.compile(rf"\b(?:(?P<much>a (?:tiny |little )?bit|a little|a lot|much|some|slightly|even|far|way|lots|many) )?(?P<way>more|less|fewer) (?:{'|'.join(f'(?P<a{i}>{r})' for i, (r, _, _) in enumerate(_AMOUNTS))})\b"
                        rf"(?: (?:on|over|in|across|around) (?:the |his |her |their |both )?(?:whole )?(?P<where>{_SKIN_WORDS}|{_CLOTHES_WORDS})\b)?", re.I)


_MADE_UP = "makeup.amount lipstick.amount eyeshadow.amount blush.amount mascara.amount highlight.amount glitter.amount makeup.contour makeup.bronzer makeup.coverage".split()
_MAKEUP_STEP = re.compile(r"\b(?:(?P<much>a (?:little )?bit|a little|a lot|much|some|slightly|far|way) )?(?P<way>more|less|lighter|softer|subtler|weaker|heavier|stronger|bolder|thicker|darker) (?:of )?(?:the |her |his |their )?makeup\b")


def _more_or_less(s, has):
    """"more wrinkles", "a bit less mud on the boots", "fewer freckles": steps from what is there -> (the text without them, {control: value}, notes)"""
    P, out, notes = registry.params(), {}, []
    if has is not None and (m := _MAKEUP_STEP.search(s)):  # everything that is on the face, not only the strength of a look
        up = m.group("way") in ("more", "heavier", "stronger", "bolder", "thicker", "darker")
        k = {"a bit": 1.2, "a little bit": 1.2, "a little": 1.2, "slightly": 1.2, "some": 1.2, "a lot": 1.8, "much": 1.8, "far": 1.8, "way": 1.8}.get(m.group("much") or "", 1.4)
        k = k if up else {1.2: .75, 1.8: .3}.get(k, .55)
        on = [c for c in _MADE_UP if c in P and float(has.get(c) or 0) > .01 and has.get({"makeup.amount": "makeup.look", "eyeshadow.amount": "eyeshadow.style"}.get(c), "x") != "none"]
        if on:
            out |= {c: round(min(float(has[c]) * k, P[c].max), 3) for c in on}
            notes.append({"level": "info", "param": "changes", "message": f"{'More' if up else 'Less'} make-up: {', '.join(f'{c}={out[c]:g}' for c in on)}."})
            s = (s[:m.start()] + " " + s[m.end():]).strip(" ,;")
        elif not up:
            notes.append({"level": "info", "param": "changes", "message": f"'{m.group(0).strip()}': there is none of it."})
            s = (s[:m.start()] + " " + s[m.end():]).strip(" ,;")

    def step(m):
        i = next(i for i in range(len(_AMOUNTS)) if m.group(f"a{i}"))
        _, skin, cloth = _AMOUNTS[i]
        skin, cloth, where, up = skin.split(), cloth.split(), (m.group("where") or "").lower(), m.group("way").lower() == "more"
        if where and re.fullmatch(_CLOTHES_WORDS, where):
            ids = cloth or skin
        elif where:
            ids = [c for c in skin if where.rstrip("s")[:4] in c.split(".")[1]] or skin
            if up and ids == skin and len(skin) > 1:  # "more scars on the neck": a new one, read by the rest of this file
                return m.group(0)
        else:
            ids = skin + cloth
        x = {"a bit": .12, "a tiny bit": .08, "a little bit": .12, "a little": .12, "slightly": .12, "some": .2, "a lot": .45, "lots": .45, "much": .45, "far": .45, "way": .45, "many": .45}.get((m.group("much") or "").lower(), .25)
        if has is None:
            out[ids[0]] = f"{'+' if up else '-'}{x}"
            return " "
        now = {c: float(has.get(c) or 0) for c in ids}
        some = [c for c in ids if now[c] > .02] or (ids[:1] if len(ids) == 1 or where and up or up and not skin else [])
        if not some and up:
            return m.group(0)
        if not up and not some or not up and P[some[0]].min >= 0 and now[some[0]] <= .02:
            notes.append({"level": "info", "param": "changes", "message": f"'{m.group(0).strip()}': there is none of it."})
        for c in some:
            y = now[c] + x if up else now[c] - (max(x, now[c] * .4) if P[c].min >= 0 else x)
            out[c] = round(min(max(y, P[c].min), P[c].max), 3)
        return " "

    t = _MORE_LESS.sub(step, s)
    return (re.sub(r"\s+", " ", re.sub(r"\s*,(?:\s*,)+", ",", re.sub(r"(?:\band\b\s*)+(?=$|[,;.])|(?:^|(?<=[,;.]))\s*and\b", " ", t))).strip(" ,;") if t != s else s), out, notes


_OFTEN = r"(?:always|constantly|never|often|usually|sometimes|nervously|rarely|secretly|still|also|only|just|really|absent-?mindedly|compulsively|quietly|loudly|habitually|forever)"
_ACTS = re.compile(rf"""(?ix)(?:^|(?<=[.,;!?\n]))\s*(?:and\s+|but\s+)?(?:(?:who|that|which|he|she|they)\s+)?(?:{_OFTEN}\s+)*
    (?!has|is|was|wears|looks|likes\sto\swear|dresses|carries|sports|seems|appears|does|goes|as|his|this|its|less|plus|always|perhaps|besides|across|boss|princess|miss|mrs|ms)[a-z]{{3,}}s\s(?:[a-z][^.,;!?\n]*)
    |\b(?:who|that|he|she|they)\s+(?:{_OFTEN}\s+)*(?!has|is|was|wears|looks|dresses|carries|sports|seems|appears|does|goes|as|his|this|its)[a-z]{{3,}}s\b[^.,;!?\n]*
    |\b(?:is\s+)?{_OFTEN}\s+[a-z]+ing\b[^.,;!?\n]*
    |\b(?:nobody|no\sone|everyone|everybody|most\speople|few\speople)\b[^.,;!?\n]*""")  # "chews on a matchstick all the time": what somebody does


def _what_they_do(src, left):
    """The words of `left` that belong to what somebody does: (what remains, the clauses)"""
    acts = []
    for m in _ACTS.finditer(src):
        w = set(_norm(m.group(0)).split())
        first = next((x for x in re.findall(r"[a-z]+", m.group(0).lower()) if x not in ("and", "but", "who", "that", "he", "she", "they")), "")
        if _head_noun(first)[0] or first.endswith("s") and (meaning(first, "x")[0] or meaning(first[:-1], "x")[0]):  # "glasses with thick rims"
            continue
        if (hit := [x for x in left if x in w]) and (len(hit) > 1 or len(w) < 5):
            acts.append(re.sub(r"\s+", " ", re.split(r"\b(?:wearing|dressed)\b", m.group(0))[0]).strip(" ,"))
            left = [x for x in left if x not in hit]
    return left, acts


def _surnamed(word, src):
    """Is a word like 'coleman' or 'bowman' part of a name here? Dr. Priya Raman, Ms. Bowman"""
    m = re.search(rf"\b{word.capitalize()}\b", src)
    return bool(m) and (roles._surname(src[:m.start()]) or word not in roles.names() and bool(re.search(r"[A-Z][\w'\u2019.-]*\s+$", src[:m.start()])))


_ALL_WORN = re.compile(r"""(?ix)
    \b(?:re-?)?(?:dress|clothe|put|have|keep)\ (?:her|him|them|it|the\ (?:\w+\ )?\w+)\ (?:up\ )?(?:(?:all|completely|entirely|fully|only)\ )*in\b
    | \b(?:(?:she|he|they)\ )?(?:(?:should|must|has\ to|needs\ to|will|to|let\ (?:her|him|them)|make\ (?:her|him|them)|have\ (?:her|him|them))\ )?(?:be\ )?(?:wear(?:s|ing)?|dressed|clad|clothed)\b(?:\ in\b)?
    | \b(?:(?:make|turn|change|set|dye|colou?r|paint)\ )?(?:all\ )?(?:of\ )?(?:(?:the|her|his|their)\ )?(?:clothes|clothing|outfit|garments|attire)\b(?:\ (?:(?:should|must)\ be|in|to|into|all|a\ bit|a\ little|much|slightly|way|even))*
    | ^\s*(?:now\ )?(?=(?:all|everything|entirely|completely)\b)
    | ^\s*(?:now\ )?in\b""")
_NOW_PLEASE = re.compile(r"(?i)^\s*(?:(?:now|please|instead|too|again|today)\b\s*)+")
_AFTER_HUE = frozenset("and now please instead too but then with again today as from".split())
_SHADES = {"darker": "darker", "more dark": "darker", "less bright": "duller", "lighter": "lighter", "paler": "lighter", "brighter": "brighter", "more bright": "brighter", "more colorful": "brighter", "more colourful": "brighter", "less colorful": "duller", "less colourful": "duller", "duller": "duller", "more muted": "duller", "less saturated": "duller"}


def _all_worn(text):
    """'dress her in white and make her taller' -> ('make her taller', 'white'), 'make his clothes darker' -> ('', 'darker'): without this the white was her skin. (text, None) when no such thing is said"""
    for m in _ALL_WORN.finditer(text):
        tail = re.match(r"\s*((?:[A-Za-z][A-Za-z-]*|\#[0-9A-Fa-f]{3,6})(?:\s+(?:[A-Za-z][A-Za-z-]*|\#[0-9A-Fa-f]{3,6})){0,6})", text[m.end():])
        if not tail:
            continue
        w = tail.group(1).split()
        for n in range(len(w), 0, -1):
            x = " ".join(w[:n]).lower()
            if n < len(w) and w[n].lower() not in _AFTER_HUE or w[n - 1].lower() in ("and", "all", "in", "with"):
                continue
            step = _SHADES.get(x) if re.search(r"(?i)\b(?:clothes|clothing|outfit|garments|attire)\b", m.group(0)) else None
            if step or _one_colour(x):
                end = m.end() + re.match(r"\s*(?:\S+\s*){%d}" % n, text[m.end():]).end()
                whole = re.search(r"(?i)\b(?:all|completely|entirely|fully|everything|head)\b", m.group(0) + " " + x)
                x = re.sub(r"\b(?:all|completely|entirely|fully|everything|only|from head to (?:toe|foot)|head to (?:toe|foot)|clothes|clothing|outfit|garments)\b", " ", x)
                rest = f"{text[:m.start()]} {_NOW_PLEASE.sub('', text[end:])}"
                return re.sub(r"(?i)^(?:[\s,;.]|(?:and|then|but)\b)+|(?:[\s,;.]|\b(?:and|then|but))+$", "", re.sub(r"\s{2,}", " ", rest)), step or f"{'all ' if whole else ''}{' '.join(x.split())}"
    return text, None


_WASHED = re.compile(r"(?i)\b(?:(?:make|get) (?:her|him|them|it|this one) (?:all |completely |nice and )?clean(?: again)?|(?:clean|wash|scrub|hose) (?:her|him|them|it)(?: (?:up|down|off))?(?: clean)?(?: again)?|(?:she|he|they|it) (?:is|are|should be|must be|has to be|needs to be) (?:all )?clean(?: (?:again|now))?|(?:remove|clean off|wash off|wipe off|take off|get rid of) all (?:the )?(?:dirt|mess)|"
                     r"give (?:her|him|them) a (?:good )?(?:bath|wash|shower|scrub)|(?:she|he|they) (?:has|have) (?:just )?(?:had a (?:bath|shower|wash)|washed|showered))\b(?! (?:clothes|shirt|dress|suit|look|shaven|shave|cut|haircut|skin|face|hands))|^\s*clean(?: up| again)?[.! ]*$")
_DRIED = re.compile(r"(?i)\b(?:make (?:her|him|them|it) dry(?: again)?|dry (?:her|him|them|it)(?: (?:off|up|down))?|(?:she|he|they) (?:is|are|should be) dry(?: (?:again|now))?|clean and dry)\b|^\s*(?:and )?dry(?: off)?[.! ]*$")
_MESSES = r"(?:(?:the|all|her|his|their|that|any) )*(?:mud|dirt|dust|stains?|blood|snow|sweat|grime)"
_WIPED = re.compile(rf"(?i)\b(?:(?:wash|wipe|clean|scrub|brush|rinse|get|take|shake) (?P<a>{_MESSES}(?:(?:,| and|, and) {_MESSES})*) (?:off|away)|(?:remove|wash off|wipe off|brush off|clean off|get rid of|take away|lose|delete|no more|no|without) (?P<b>{_MESSES}(?:(?:,| and|, and) {_MESSES})*))\b"
                    rf"(?:(?: (?:from|off|of|on|in))* (?:(?:the|her|his|their|both) )+(?:(?P<skin>{_SKIN_WORDS})|(?P<cloth>{_CLOTHES_WORDS}))\b)?")


def _washed(text, has):
    """"clean him up", "dry her off" -> (what is left of the text, {control: 0})"""
    out, P = {}, registry.params()
    for pattern, ids in ((_WASHED, [k for k in P if k in ("marks.dirt", "marks.mud", "outfit.dirt", "outfit.mud", "outfit.dust", "outfit.stains", "outfit.blood", "outfit.burnt", "marks.sweat") or k.startswith("blood.") and k != "blood.dry"]), (_DRIED, ["marks.wet", "marks.sweat", "outfit.wet", "outfit.snow", "hair.wetness"])):
        if pattern.search(text):
            out |= {k: 0.0 for k in ids if has is None or has.get(k)}
            text = pattern.sub(" ", text)
            out.setdefault("marks.dirt" if pattern is _WASHED else "marks.wet", 0.0)

    def wiped(m):  # "wash the blood off her face", "remove the mud"
        for w in re.findall(r"mud|dirt|dust|stain|blood|snow|sweat|grime", (m.group("a") or m.group("b")).lower()):
            w = {"grime": "dirt", "stain": "stains"}.get(w, w)
            skin, cloth = next(((a.split(), b.split()) for r, a, b in _AMOUNTS if re.fullmatch(r, w)), ([], [])) if w != "sweat" else (["marks.sweat"], [])
            ids = skin if m.group("skin") and skin else cloth if m.group("cloth") and cloth else skin + cloth
            out.update({k: 0.0 for k in ids if has is None or has.get(k)} or {ids[0]: 0.0})
        return " "

    return _WIPED.sub(wiped, text), out


def edit_to_params(text, has=None):
    """'make her taller, wider nose, short red hair, take off the hat' -> ({control or word: value}, notes) for api.change. has: the values of the person"""
    from . import hands

    rest, held, said = hands.take(sayings.in_hands(text), False, has)  # "give him a sword", "put the shield away"
    params, notes = _change_in_words(rest if held else text, has) if not held or re.search(r"(?i)[a-z]{2}", rest) else ({}, [])
    return params | held, [*notes, *said]


def _change_in_words(text, has):
    params, rest, last, said_first = {}, [], None, []
    text = remarks.wish(text, params, said_first, has)  # "helmet off", "put him in a coat"
    text, small = details.take(text, wish=True)  # "give him red laces"
    said_first += small
    if not re.search(r"[A-Za-z]{2}", text):
        return params, said_first
    text, notes = hear.plain(text)
    notes = said_first + notes
    text = hear._no_being(text, notes, wish=True)  # "give him a zombie t-shirt" does not make a zombie of him
    text, tint = animals.wish(animals.tidy(text, notes), has)  # "make the orc green", "give her white fur"
    if tint:
        params["being color"] = tint
        if not re.search(r"[a-z]{2}", text.lower()):
            return params, notes
    text, washed = _washed(text, has)
    if washed:
        params |= washed
        if not re.search(r"[a-z]{2}", re.sub(r"(?i)\b(?:and|please|then|also)\b", "", text).lower()):
            return params, notes
    end = r"(?=\s*(?:$|[,.;!?]|(?:and|with|too|as well|please|instead|again)\b))"
    text = re.sub(r"(?i)\bput (?:on )?(?:some |a bit of |a little |a few )?(?:more |extra )?(?:weight|pounds|kilos) on (?:him|her|them)" + end, "heavier", text)
    text, hue = _all_worn(text)
    if hue:
        params["outfit color"] = hue
        if not re.search(r"[a-z]{2}", text.lower()):
            return params, notes
    text = re.sub(r"(?i)\bput ((?:(?! on |\bput\b)[^,.;])+) on (?:him|her|them)" + end, lambda m: ("" if re.match(r"(?i)(?:some |a bit |a little |a few )?(?:more|less|fewer|extra)\b", m.group(1)) else "add ") + m.group(1), text)  # "put a red hat on him"
    text = re.sub(r"(?i)\bnot (?:so|as|that|quite so|too) ([a-z]+)(?= [a-z]+)", r"less \1", text)
    text = re.sub(r"(?i)\b(dress (?:him|her|them|it)) up (?=(?:as|like|in)\b)", r"\1 ", text)

    def put(k, v):
        params[k] = f"{params[k]}, {v}" if isinstance(params.get(k), str) and isinstance(v, str) and v != "none" and params[k] != "none" and not v.startswith(("+", "-")) else v

    text = re.sub(r"(?i)\b(the|her|his|their) ([\w' -]{2,30}?) (?:should|must|has to|have to|needs? to|ought to) be ", r"make \1 \2 ", text)
    text = re.sub(r"(?i)\b(?:the|her|his|their) ([\w' -]{2,30}?) (?:is|are|looks?|seems?) (?:still )?(?:way |far |much |a bit |a little |slightly )?too ([a-z]+)\b(?:[,;.]? (?:and |so )?(?:please )?make (?:it|them) (?:a bit |a little |much )?[a-z]+er\b)?", lambda m: f"make the {m.group(1)} {_TOO_MUCH[m.group(2).lower()]}" if m.group(2).lower() in _TOO_MUCH else m.group(0), text)
    text, outfit = dressed.wish(text)  # "put her in winter clothes", "make her clothes black"
    if outfit:
        params["clothes"] = outfit
        if not re.search(r"[a-z]{2}", text.lower()):
            return params, notes
    s = re.sub(r"\bmake[- ]up\b", "makeup", str(text).strip().lower().replace("’", "'"))
    s, steps, said = _more_or_less(re.sub(r"\bgr[ae]y in (?:the |his |her |their )?hair\b", "grey hair", s), has)
    params, notes = params | steps, notes + said
    s, body, heard = parts.read(re.sub(r"\s+", " ", re.sub(r"\b(?:please|thank you|thanks|kindly)\b", " ", s)).strip(" ,;."), change=has or True)
    if body:  # "more" of something that has been read already
        s = re.sub(r"\b(?:(?:a bit|a little|a lot|much|some|slightly|even) )?(?:more|less|fewer)\s*(?=$|[,;.]|\band\b)", " ", s).strip(" ,;")
    s, fixed = set_phrases(s)
    params |= body | fixed
    notes = notes + heard
    s = re.sub(r"\b((?:a bit |much |slightly )?(?:\w{3,}er|(?:more|less) \w+)) and ((?:a bit |much |slightly )?(?:\w{3,}er|(?:more|less) \w+)) ([a-z]+)(?=\s*(?:$|[,;.]|and\b))",
               lambda m: f"{m.group(1)} {m.group(3)}, {m.group(2)} {m.group(3)}" if _more(m.group(1).split()[-1]) or m.group(1).split()[0] in ("more", "less") and meaning(m.group(3), "x")[0] and not meaning(m.group(1).split()[-1], "x")[0] else m.group(0), s)  # "longer and curlier hair"
    both = r"(hair|clothes|clothing|face|skin|hands|boots|shoes)"
    s = re.sub(r"\b(wet|soaked|dirty|muddy|dusty|clean|bloody|sweaty) " + both + " and (?:his |her |the )?" + both + r"\b", r"\1 \2, \1 \3", s)
    s, n = re.subn(r"(?:^|\s*[,;]|\s*\band\b)\s*(?:then )?(?:(?:roll|push|move|pull) back|recede|raise) (?:the |his |her |their )?hairline(?: a (?:bit|little))?", "", s)
    if n:
        params["hairline"] = "receding"
        s = s.strip(" ,;")

    def wish(p):  # "the jeans black", "her taller": something and what it should be like
        w = _norm(re.sub(r"^(?:(?:make|turn|paint|dye|colou?r|change|set|and|also) )*(?:the|her|his|their|its|him|them)? ?", "", p)).split()
        return bool(w) and not _head_noun(w[-1])[0] and (len(w) > 1 or _more(w[0])) and not w[-1] in ("hair", "skin", "eyes", "nose", "face", "beard", "lips", "body")

    def halves(p):  # "a rounder face and a double chin" are two wishes, "longer and curlier hair" is one
        m = re.match(r"^(.+?) and ((?:the|her|his|their|its) .+)$", p)
        if m and wish(m.group(1)) and wish(m.group(2)):  # "make the jeans black and the sneakers red"
            verb = re.match(r"(?:make|turn|paint|dye|colou?r|change|set)\b", p)
            return [m.group(1), *halves(f"{verb.group(0) if verb else 'make'} {m.group(2)}")]
        q = [x.strip() for x in re.split(r"\band\b", p) if x.strip()]
        w = [_norm(re.sub(r"^(?:give|make|add)? ?(?:her|him|them)? ?", "", x)).split() for x in q]
        own = lambda x: any(len(y) > 2 and y not in _SMALL_WORDS and not _more(y) and (meaning(y, "x")[0] or _head_noun(y)[0]) for y in x)
        steps = [y for y in w[0] if _more(y)] if w else []
        if len(q) == 2 and len(w[1]) == 1 and steps and own(w[0]) and own(w[1]):  # "a longer nose and chin"
            return [q[0], f"{steps[0]} {q[1]}"]
        return q if len(q) > 1 and any(_more(y) or y in ("more", "less", "fewer") for x in w for y in x) and all(own(x) for x in w) and not _GONE.match(p) else [p]

    for p in (h for p in re.split(r"[,;\n!]+|\.(?!\d)|\bthen\b|\band (?=(?:make|give|put|add|remove|take|change|set|turn|let|get|lose|delete|no|without|more|less|a bit|a little|slightly|much|dye|cut|shave|wear)\b|\w+er\b(?! and)|\d+(?:\.\d+)? ?(?:years?|yrs?|cm|centimet\w+|kg|kilos?|pounds?|lbs?|inch(?:es)?) )", s) for h in halves(p.strip())):
        p = p.strip()
        if not p:
            continue
        if not p.strip() or _said(p, params, put):
            continue
        m = re.match(r"^(?:and |in |the |with )*colou?r (?:is |to |should be |: ?)?(.+)$", p.strip())
        if m and last:  # "... a long braid, colour dark red"
            put(last, m.group(1))
            continue
        m = _GONE.match(re.sub(r"^(?:please|now|then|also|and|but|just|can you|could you|let s|lets|make (?:her|him|them)|with|has|have|she|he|they)\s+", "", p))
        if m:
            for x in re.split(r"\band\b|&|/", m.group(1)):
                x = x.strip()
                if re.search(r"\b(?:jewell?e?ry|jewels|bling)$", x):
                    params |= {s: "none" for s in ("necklace", "earrings", "bracelet", "ring", "piercing")}
                    continue
                noun, slot = _head_noun(x)
                key = slot if slot and f"{slot}.item" in registry.params() else x if meaning(x, "none")[0] else next((w for w in reversed(_norm(x).split()) if meaning(w, "none")[0]), None)
                if key:
                    params[key] = "none"
                else:
                    notes.append({"level": "warning", "param": "changes", "message": f"Nothing called '{x}' can be taken away."})
            continue
        m = re.search(r"\b(\d+(?:\.\d+)?|five|ten|fifteen|twenty|thirty|a few|some|a couple(?: of)?)\s*(?:more )?(years?|cm|centimet(?:er|re)s?|kg|kilos?|pounds?|lbs?|inch(?:es)?) (older|younger|taller|shorter|smaller|heavier|lighter|thinner|slimmer|fatter|more|less)\b", p)
        if m:
            n = {"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}.get(m.group(1), 4 if not m.group(1)[0].isdigit() else m.group(1))
            u = m.group(2)[0]
            params["age" if u == "y" else "height" if u in "ci" else "weight"] = f"{'-' if m.group(3) in ('younger', 'shorter', 'smaller', 'lighter', 'thinner', 'slimmer', 'less') else '+'}{n}" + {"y": "", "c": " cm", "i": " in", "k": " kg"}.get(u, " lb")
            continue
        m = _SWAP.match(p)
        if m and _head_noun(m.group(1))[1] and _head_noun(m.group(2))[1]:
            a, b = _head_noun(m.group(1))[1], _head_noun(m.group(2))[1]
            if a != b:
                params[a] = "none"
            put("clothes", m.group(2))
            continue
        m = _BECOMES.match(p) if " with " not in p or re.match(r"(?:replace|swap|change|switch|exchange|trade)\b", p) or re.search(r" to | into |=|:", p.split(" with ")[0]) else None  # "a long black coat with a scarf" are two garments
        if m and "#" not in m.group(1) and not re.search(r"\b(her|him|them|it)$", m.group(1)) and (meaning(m.group(1), m.group(2))[0] or _head_noun(m.group(1))[1]):
            k = m.group(1)
            last = k if meaning(k, m.group(2))[0] else _head_noun(k)[1]
            put(last, m.group(2))
            continue
        t, old = p, None
        while t != old:
            old, t = t, _VERB.sub("", t)
        t = re.sub(r"^(?:him|her|them|it) (?:into )?(?=an? \w)", "", t)  # make him a firefighter
        w = _norm(t).split()
        k, n = registry._strength(" ".join(w))
        if any(_more(x) for x in w):
            for table in ("person", "build"):
                hit = STEPS[table].get(n) or (STEPS[table].get("more " + n[5:]) if n.startswith("less ") else None)
                if hit:
                    f = _MUCH.get(k, 1.0) * (-1 if n.startswith("less ") and STEPS[table].get(n) is None else 1)
                    for c, x in hit.items():
                        params[c] = f"{x * f:+.3g}"
                    break
            else:
                steps = [x for i, x in enumerate(w) if _more(x) or x in registry.AMOUNTS or x in ("a", "bit", "lot", "little") and i < len(w) - 1 or i and w[i - 1] in ("more", "less") and not meaning(x, "x")[0]]
                others = [x for x in w if x not in steps and x not in ("the", "her", "his", "a", "of")]
                if steps and steps[-1] in ("more", "less") and others and not any(meaning(x, "x")[0] for x in others[:1]):
                    steps.append(others.pop(0))
                noun = next((" ".join(others[i:]) for i in range(len(others)) if meaning(" ".join(others[i:]), "x")[0]), None) or next((" ".join(others[:i]) for i in range(len(others), 0, -1) if meaning(" ".join(others[:i]), "x")[0]), None)
                hue = next((c for x in steps if _more(x) for c in (x[:-1], x[:-2], x[:-3], x[:-3] + "y") if registry.named_color(c)), None)
                if noun:
                    adj = [x for x in others if x not in noun.split()]
                    last = noun
                    put(noun, ", ".join([" ".join(steps)] + ([" ".join(adj)] if adj else [])))
                elif last and not others:  # "... darker and curlier", "bigger and bluer"
                    put(last, hue if hue and not STEPS.get(topic(last), {}).get(" ".join(steps)) else " ".join(steps))
                else:
                    rest.append(t)
            continue
        c, left = _colours(t)
        if last and c and not left.strip() or last in ("hair", "beard") and _hair_colour(t)[0] and not _hair_colour(t)[1].strip():  # "shorter beard, grey"
            put(last, t)
            continue
        last = None
        rest.append(t)
    if rest:
        from .api import HumanoidError

        r = ", ".join(rest)
        try:
            d = describe_to_spec(r, whole=False)
            q = d["params"]
            if not re.search(r"\b(man|woman|male|female|boy|girl|guy|lady|androgynous)\b", r):
                q.pop("identity.sex", None)
            for k_, v in q.items():
                if k_ in ("identity.age", "body.height") and isinstance(v, (int, float)) and re.search(r"(?i)\d|\b(?:late|mid|early)\b|(?:teen|twent|thirt|fort|fift|sixt|sevent|eight|ninet)", r):
                    params[k_] = v  # "younger, mid twenties": the number says more than the step
                params.setdefault(k_, v)
            notes += [m for m in d["_notes"] if m["param"] != "identity.sex"]
        except HumanoidError:
            notes.append({"level": "warning", "param": "changes", "message": f"Not understood: {r}. Use find(\"...\") to look for a control or a garment."})
    return params, notes


@macro("description", "prompt", "text", "describe", "bio", "character", "person", "persona", "who", "concept", "character concept", "character description", "physical description", "appearance", "looks", "summary text", "details", rank=1, doc="A whole person in words", example="tall old fisherman, grey beard, yellow raincoat")
def _description(value, V):
    if not isinstance(value, str):
        value = ", ".join(map(str, value)) if isinstance(value, (list, tuple)) else str(value)
    from .api import HumanoidError

    try:
        s = describe_to_spec(value, getattr(V.notes, "name", None), seed=getattr(V.notes, "seed", None))
    except HumanoidError as e:
        return V.fail(str(e))
    for m in s["_notes"]:
        if m["level"] != "info":
            V.notes.append(m)
    p = s["params"]
    if V["identity.sex"] and "identity.sex" in p:
        p.pop("identity.sex")
    return _nested(p, V)


def _ignored(*names, why):
    @macro(*names, rank=9, doc=why)
    def fn(value, V):
        V.say(f"'{V.key}' has no effect on the looks. {why}")
        return {}


_ACTIONS = "What somebody does is shown by a pose or a motion: animate_humanoid, find_options with kind motions."
_ignored("quirk", "quirks", "mannerism", "mannerisms", "tic", "tics", "nervous tic", "behaviour", "behavior", "behaviours", "behaviors", "gesture", "gestures", "catchphrase", "catch phrase", "motive", "motivation", "goal", "goals", "secret", "secrets", "alibi", "relationship",
         "relationships", "likes", "dislikes", "weakness", "weaknesses", "hobbies", "accent", "dialogue", "quote", "bio notes", "history", "fears", "abilities", "powers", "stats", "habits", why=_ACTIONS)


@macro("habit", rank=9, doc="What somebody always does; the habit of a monk or a nun is clothing", example="taps two fingers on the table")
def _habit(value, V):
    if re.search(r"(?i)\b(?:monk|nun|friar|abbot|abbess|robes?|wool|linen|hood(?:ed)?|cloth|true|yes)\b|^\s*(?:black|brown|white|gr[ae]y|dark|light)[a-z ]*$", str(value)):
        return _clothes(str(value) if "habit" in str(value).lower() else f"monk's habit, {value}" if value is True or _norm(value) in ("true", "yes") else f"{value} habit", V)
    V.say(f"'{V.key}' has no effect on the looks. {_ACTIONS}")
    return {}


_ignored("backstory", "story", "voice", "voice type", "language", "skills", "alignment", "hobby", "intelligence", "biography", why="Say how it shows: mood, clothes, scars, posture.")
_ignored("height unit", "units", "unit", "background", "camera", "lighting", "light", "resolution", "render", "art style", "quality", "lod", "polycount", "poly count", "texture size", "texture resolution", "engine", "file format", "rig", "animation", why="Pictures and exports have their own options: tier, light, views, engine.")


# ---------------------------------------------------------------- nails, bruises, and what no key fits
_NAIL_LENGTHS = (("extremely long", 24), ("very long", 16), ("extra long", 16), ("super long", 18), ("medium long", 5), ("medium", 3), ("long", 8), ("very short", .5), ("short", 1))


@macro("nails", "fingernails", "finger nails", "nail", "manicure", "nail polish", "nail varnish", "nail style", "toenails", "toe nails", "pedicure", rank=5, doc="Length, shape, colour and design of the nails", example="long red almond", sets=("nails.length", "nails.shape", "nails.color", "nails.finish", "nails.design"))
def _nails(value, V):
    if isinstance(value, str) and (m := re.findall(r"\b(claw|talon|chipped|peeling)", value.lower())):
        pre = "toenails" if "toe" in _norm(V.key) else "nails"
        rest = re.sub(r"(?i)\b(?:claws?|talons?|chipped|peeling)\b", " ", value).strip()
        return (_nails(rest, V) if rest else {}) | ({f"{pre}.claws": .7} if {"claw", "talon"} & set(m) else {}) | ({f"{pre}.chipped": .6} if {"chipped", "peeling"} & set(m) else {})
    P = registry.params()
    pre = "toenails" if re.search(r"toe|pedi", _norm(V.key)) else "nails"
    if isinstance(value, bool) or value is None:
        return {f"{pre}.color": registry.named_color("red")} if value and re.search(r"polish|varnish|cure", _norm(V.key)) else {}
    if isinstance(value, (list, tuple)):
        value = ", ".join(map(str, value))
    x = number(value) if not isinstance(value, str) else None
    if x is not None:
        return {f"{pre}.length": x}
    t, out = _norm(value), {}
    if t in ("none", "no", "natural", "clean", "plain", "normal", "bare", "neat", "trimmed"):
        return {f"{pre}.condition": "clean"}
    for w, x in _NAIL_LENGTHS:
        if re.search(rf"\b{w}\b", t):
            out[f"{pre}.length"] = x
            t = re.sub(rf"\b{w}\b", " ", t)
            break
    if re.search(r"\bclaws?\b", t):
        out[f"{pre}.claws"] = .8
    c, t = _colours(t)
    if c:
        out[f"{pre}.color"] = c[0][1]
        if len(c) > 1:
            out[f"{pre}.color2"] = c[1][1]
    left = []
    for w in t.split():
        for k in ("shape", "finish", "design", "condition"):
            o = next((o for o in P[f"{pre}.{k}"].choice_ids if o not in ("auto", "plain", "clean") and (w == _norm(o) or _stem(w) == _stem(_norm(o)))), None)
            if o:
                out[f"{pre}.{k}"] = o
                break
        else:
            q = {"glossy": ("finish", "gloss"), "shiny": ("finish", "gloss"), "sparkly": ("finish", "glitter"), "pointed": ("shape", "stiletto"), "sharp": ("shape", "stiletto"), "ballerina": ("shape", "coffin"), "bitten": ("shape", "bitten"), "broken": ("condition", "brittle"), "filthy": ("condition", "dirty")}.get(w)
            if w in ("pearl", "pearly", "milky", "nude"):
                out.setdefault(f"{pre}.color", "#d9b8a6" if w == "nude" else "#efe6dc")
            elif q and q[1] in P[f"{pre}.{q[0]}"].choice_ids:
                out[f"{pre}.{q[0]}"] = q[1]
            elif w not in ("nail", "nails", "polish", "polished", "painted", "with", "and", "a", "tips", "manicure", "varnish", "fingernails", "of", "the", "in", "colored", "manicured", "acrylic", "art"):
                left.append(w)
    if not out:
        return V.fail(f"'{value}' was not understood for the nails. Words that work: short, long, almond, stiletto, red, matte, french. Controls: {pre}.length, {pre}.shape, {pre}.color, {pre}.finish, {pre}.design.")
    if left:
        V.notes.add("warning", V.key, f"Nails: did not understand '{' '.join(left)}'.")
    return out


@macro("bruises", "bruise", "bruising", "black eye", "black eyes", "shiner", "bruised", "beaten up", "contusions", "scrapes", "grazes", "abrasions", "scraped", rank=5, dicts=True, doc="Where the bruises are", example=["left eye", "jaw"], sets=("bruise.eye_left", "bruise.eye_right", "bruise.cheek", "bruise.jaw", "bruise.lip", "bruise.knuckles", "bruise.body"))
def _bruises(value, V):
    P, key = registry.params(), _norm(V.key)
    both = {"bruise.eye_left": .6, "bruise.eye_right": .6}
    if isinstance(value, bool) or value is None:
        return {} if not value else both if "eyes" in key else {"bruise.eye_left": .7} if "eye" in key or "shiner" in key else {"bruise.cheek": .6, "bruise.eye_left": .5}
    x = number(value) if not isinstance(value, (str, dict, list, tuple)) else None
    if x is not None:
        x = x if x <= 1 else x / 100
        return {} if x <= 0 else {k: x for k in both} if "eyes" in key else {"bruise.eye_left": x} if "eye" in key else {"bruise.cheek": x, "bruise.eye_left": round(x * .8, 2)}
    if isinstance(value, dict) and all(f"bruise.{k}" in P for k in value):
        return {f"bruise.{k}": x for k, x in value.items()}
    out = {}
    for it in [value] if isinstance(value, dict) else _SPLIT.split(value) if isinstance(value, str) else list(value):
        t = " ".join(str(y) for y in it.values()) if isinstance(it, dict) else str(it)
        t = _norm(t if re.search(r"eye", t) or "eye" not in key else t + " eye")
        if t in ("none", "no", ""):
            continue
        k = .9 if re.search(r"\b(big|large|heavy|bad|severe|dark|deep)\b", t) else .35 if re.search(r"\b(small|light|faint|slight|old|fading)\b", t) else .65
        side = _side(t)
        n = len(out)
        if re.search(r"\beyes?\b", t):
            out |= {f"bruise.eye_{side}": k} if side else {a: k for a in both} if "eyes" in t or "both" in t else {"bruise.eye_left": k}
        for w, c in (("cheek|cheekbone|face", "cheek"), ("jaw|chin", "jaw"), ("lip|lips|mouth", "lip"), ("knuckles?|hands?|fists?", "knuckles"), ("body|ribs?|chest|arms?|legs?|torso|back|shoulders?|belly|stomach|elbows?|knees?|shins?|thighs?|hips?|feet|foot|ankles?|wrists?|neck", "body")):
            if re.search(rf"\b({w})\b", t):
                out[f"bruise.{c}"] = k
        if len(out) == n:
            out["bruise.cheek"] = k
    return out


OUTPUT = re.compile(r"tiers?|quality|quality tier|lods?|level of details?|poly ?gons?|polys?|poly ?count|tris?|triangles?|tri(angle)? count|poly(gon)? (count|budget)|texture (size|resolution|quality)|resolution|engine|game engine|target engine|platform|target platform|formats?|file formats?|export( format)?|"
                    r"rig|rigged|rigging|skeleton|animations?|animated|uvs?|output|file ?type")


def bearded(given, spoken):
    """Was a beard asked for? Then it is a man, unless something else says otherwise."""
    off = (None, False, 0, "", "none", "no", "auto", "clean shaven", "clean-shaven", "shaved", "shaven")
    return any(m.name == "beard" and (v.lower() if isinstance(v, str) else v if not isinstance(v, (dict, list, tuple)) else True) not in off for m, _, v in spoken) or any(p.startswith("beard.") and p != "beard.shadow" and v not in off for p, (_, v) in given.items() if not isinstance(v, (dict, list)))


def sex_of_role(spoken, seed):
    """(0 woman or 1 man, sure?) from {"role": "female guard"}, {"role": "waitress"}, {"role": "mafia boss"}. None without a role"""
    v = next((v for m, _, v in spoken if m.name == "occupation"), None) or next((v for m, _, v in spoken if m.name in ("clothes", "species")), None)
    if isinstance(v, dict):
        v = v.get("role") or v.get("name") or v.get("type")
    if not isinstance(v, str):
        return None
    who, left = roles.find(v.replace("_", " "))
    s = next((_PEOPLE[w] for w in _norm(left).split() if w in _PEOPLE), who.sex)
    if s is not None:
        return float(s), True
    if who.role:
        return roles.likely_sex(who.role, seed), False
    if any(m.name == "species" for m, _, _ in spoken) and (s := roles.being_sex(v, seed)) is not None:
        return s, False
    r = role_in(v)
    return (1.0 if lx.ROLES[r][0] == "m" else 0.0, True) if r and lx.ROLES[r][0] else None


def _named_option(value, V):
    pid, o = value
    V.say(f"Read as {pid}={o}.")
    return {pid: o}


_OPTION = Macro("option", _named_option, 5, "An option by its own name", True)


def rescue(key, value, vals):
    """A key nobody knows: does the reader of its part understand the words? "skin.weathered": true -> skin "weathered". Or is it the name of an option:
    "bindi": true -> makeup.accents. Returns (macro, value for it) or None."""
    head, _, sub = str(key).partition(".")
    if isinstance(value, str) and re.search(r"\bbruise|black and blue", value.lower()):
        return MACROS[_key("bruises")], f"{head} {sub}".replace("_", " ").strip()
    on = value is True or isinstance(value, (int, float)) and not isinstance(value, bool) and value > 0 or isinstance(value, str) and _norm(value) in ("yes", "true", "on", "visible", "present")
    if on and not isinstance(value, float):
        hit = _option_names().get(" ".join(sorted(_tokens((sub or head).replace("_", " ")))))
        if hit:
            e = next((e for e in _choice_entries(hit[0]) if " ".join(sorted(_tokens(e.label))) == " ".join(sorted(_tokens((sub or head).replace("_", " ")))) or _norm(e.id.replace("_", " ")) == _norm(sub or head)), None)
            if e:
                return _OPTION, (hit[0], e.id)
    m = MACROS.get(_key(head)) or (_part_macro(_part_words()[_key(head)]) if _part_words().get(_key(head)) else None)
    if m is None or not sub:
        return None
    w = _norm(sub)
    if on:
        tries = [w if not isinstance(value, float) or .35 <= value <= .8 else ("slightly " if value < .35 else "very ") + w]
    elif isinstance(value, str) and value.strip():
        tries = [value, f"{value} {w}"]
    else:
        return None
    for t in tries:
        n = registry.Notes()
        try:
            out = m.run(key, t, dict(vals), n)
        except Exception:  # noqa: BLE001 - it was only a try
            continue
        if out and not any(x["level"] != "info" for x in n):
            return m, t
    return None


@macro("personality", "character traits", "personality traits", "attitude", "demeanor", "demeanour", "temperament", "vibe", "aura", rank=3, doc="Shown as a mood on the face", example="shy", sets=("expression.mood",))
def _personality(value, V):
    for w in _SPLIT.split(value) if isinstance(value, str) else [str(x) for x in value] if isinstance(value, (list, tuple)) else ():
        e = best(w, _choice_entries("expression.mood"), .8)
        mood = e.id if e else {_norm(k): v for k, v in lx.MOODS.items()}.get(_norm(w))
        if mood and mood in registry.params()["expression.mood"].choice_ids:
            V.say(f"A personality shows on the face: expression.mood={mood}.")
            return {"expression.mood": mood}
    V.say(f"'{V.key}' has no effect on the looks. Say how it shows: mood, clothes, scars, posture.")
    return {}


@macro("ear piercings", "ear piercing", "pierced ears", rank=5, doc="Earrings", example="many", sets=("earrings.item",))
def _ear_piercings(value, V):
    if value in (None, False, 0, "none", "no"):
        return {"earrings.item": "none"}
    ids = registry.params()["earrings.item"].choice_ids
    if isinstance(value, str) and not re.search(r"\b(many|multiple|several|lots|full|numerous|various)\b", value.lower()):
        return _clothes({"earrings": value}, V)
    return {"earrings.item": next((i for i in (("earrings_studs", "earrings_punk") if value is True or value == 1 else ("earrings_punk", "earrings_studs")) if i in ids), "auto")}


@macro("left eye", "eye left", "right eye", "eye right", rank=6, doc="One eye that differs from the other", example="blind", sets=("eyes.color", "eyes.right_color", "eyes.special_side", "eyes.artificial", "eyes.blind"))
def _one_eye(value, V):
    side = _side(_norm(V.key))
    if isinstance(value, dict):
        value = " ".join(str(x) for x in value.values())
    if value in (None, True, False) or not isinstance(value, str):
        return {}
    n = registry.Notes()
    got = _eyes(re.sub(r"(?i)\b(mechanical|bionic|cybernetic|cyber\w*|robot|artificial|augmented|implant(ed)?)\b", "robotic", value), Values(dict(V), n, V.key))
    if re.search(r"(?i)\b(missing|lost|gone|patch(ed)?|eye ?patch)\b", value):
        got = got or {"eyes.blind": 1.0}
    if not got:
        return V.fail(f"'{value}' was not understood for one eye. Words that work: a colour, blind, glass, robotic, glowing red.")
    own = {k: x for k, x in got.items() if re.match(r"eyes\.(artificial|glow|blind|dull|contact|cataract)", k)}
    c, _ = _colours(value)
    if own:
        return own | {"eyes.special_side": side} | ({"eyes.artificial_color": c[0][1]} if c and "eyes.artificial" in own else {})
    if "eyes.color" not in got:
        return got
    return {"eyes.right_color": got["eyes.color"]} | ({"eyes.right_custom": got["eyes.color_outer"]} if "eyes.color_outer" in got else {}) if side == "right" else got


@macro("add", "put on", "give", "remove", "take off", "take away", "delete", "without", "lose", rank=7, doc="A change in words", example="glasses")
def _in_words(value, V):
    """{"remove": ["hat", "glasses"]}, {"add": "a red tie"}"""
    off = _norm(V.key) not in ("add", "put on", "give")
    items = [f"{x} {k}" if x is not True else str(k) for k, x in value.items()] if isinstance(value, dict) else list(map(str, value)) if isinstance(value, (list, tuple)) else [x for x in re.split(r",|\band\b", str(value)) if x.strip()]
    p, n = edit_to_params(", ".join(f"take off the {x.strip()}" if off else x.strip() for x in items))
    vals, n2 = registry.resolve({"params": p}, base=dict(V), relative=True)
    V.notes.extend(m for m in [*n, *n2] if m["level"] != "info")
    V.told = not p
    return {k: x for k, x in vals.items() if x != V[k]}


for _n in ("cloth", "cloths", "garb", "dress code", "clothes worn", "worn clothes", "clothing details"):
    MACROS.setdefault(_key(_n), MACROS[_key("clothes")])


@macro("mascara", rank=5, doc="0 to 1, or words", example="heavy", sets=("mascara.amount",))
def _mascara(value, V):
    if isinstance(value, bool) or value is None:
        return {"mascara.amount": .7 if value else 0}
    x = number(value) if not isinstance(value, str) or re.fullmatch(r"\s*[-+]?[\d.]+\s*%?\s*", value) else None
    if x is not None:
        return {"mascara.amount": value if not isinstance(value, str) else x if x <= 1 else x / 100}
    t = _norm(value)
    if t in ("none", "no"):
        return {"mascara.amount": 0}
    out = {"mascara.amount": 1.0 if re.search(r"heavy|thick|dramatic|bold|lots|dark", t) else .4 if re.search(r"light|natural|subtle|soft|little", t) else .7}
    if re.search(r"running|smudged|smeared|ruined|runny|streaked|cried", t):
        out["makeup.wear"] = .8
    return out


# ---------------------------------------------------------------- ways of speaking
_SMALL_WORDS = frozenset("all and the with over not very more less much out off from into than like side sides line one two none any both each no at on in of to it is a an bit little make him her his she".split())


def set_phrases(text):
    """'she has crow's feet, caught in the rain' -> (the text without them, {control: value})"""
    out = {}
    for pattern, d in lx.PHRASES:
        text, n = re.subn(pattern, " ", str(text), flags=re.I)
        if n:
            out |= {k: v for k, v in d.items() if k in registry.params()}
    if not out:
        return text, out
    text = re.sub(r"\b(?:with|and|has|have|having|plus)\s*(?=[,;.]|$)", " ", text)
    return re.sub(r"\s+", " ", re.sub(r"\s*,(?:\s*,)+", ",", text)).strip(" ,;."), out


@functools.lru_cache(maxsize=1)
def _moods():
    return {_norm(k): v for k, v in lx.MOODS.items()} | {m: m for m in registry.params()["expression.mood"].choice_ids}


def _condition(text):
    """Dirt, sweat, sunburn or a mood said about a part -> ({control: value}, words that are left)"""
    table = {_norm(k): v for k, v in lx.SKIN.items() if not any(c in ("skin.tone", "skin.color", "skin.tone_shift") for c in v)}
    got, rest = _phrases(text, table)
    out = {}
    for _, d in got:
        out |= d
    mood, rest = _phrases(rest, _moods())
    if mood:
        out["expression.mood"] = mood[0][1]
    return out, [w for w in rest.split() if w not in ("covered", "with", "in", "and", "a", "of", "from")]


_OPPOSITE = {a: b for b, q in {
    "smaller": "big large huge bulky prominent", "bigger": "small tiny", "narrower": "wide broad", "wider": "narrow slim", "shorter": "long tall", "longer": "short", "lower": "high", "higher": "low", "thinner": "thick full fat plump chubby puffy",
    "thicker": "thin sparse fine", "lighter": "dark tan tanned", "darker": "light pale bright white fair", "younger": "old aged", "older": "young youthful childish", "drier": "shiny oily greasy glossy wet", "oilier": "dry matte", "neater": "messy wild untidy scruffy",
    "messier": "neat tidy", "dirtier": "clean", "cleaner": "dirty", "rougher": "smooth", "smoother": "rough wrinkled bumpy", "straighter": "curly wavy frizzy", "curlier": "straight", "looser": "tight", "tighter": "loose baggy", "rounder": "sharp pointed pointy angular square",
    "weaker": "strong muscular buff", "stronger": "weak faint subtle", "less": "much many strong heavy bold", "more": "little few"}.items() for a in q.split()}
_PERSON_OPPOSITE = {a: b for b, q in {"taller": "short small", "shorter": "tall", "slimmer": "fat heavy big large chubby plump bulky wide", "heavier": "thin skinny slim slender light", "less muscular": "muscular buff strong bulky", "more muscular": "weak soft", "older": "young youthful childish", "younger": "old aged",
                                      "less attractive": "perfect pretty beautiful handsome attractive", "more unusual": "generic average boring plain ordinary normal", "less symmetrical": "symmetrical symmetric", "more feminine": "masculine manly", "more masculine": "feminine girly", "tanner": "pale light white", "paler": "dark tan tanned"}.items() for a in q.split()}


def opposite(adj, noun=None):
    """What somebody wants who says that something is too much of it: 'big' -> 'smaller'"""
    a = _norm(adj)
    if noun is None or _key(noun) in ("body", "build", "figure", "physique"):
        return _PERSON_OPPOSITE.get(a) or _OPPOSITE.get(a) or f"less {a}"
    if re.search(r"make ?up|liner|shadow|lipstick|blush", _key(noun)) and a in ("dark", "bright", "strong", "heavy", "bold", "thick"):
        return "less"
    return _OPPOSITE.get(a) or f"less {a}"


_HOW_MUCH = {"a bit": "a bit ", "a little": "a bit ", "a touch": "a bit ", "slightly": "a bit ", "somewhat": "a bit ", "way": "much ", "much": "much ", "far": "much ", "really": "much "}
_TOO = re.compile(r"(?:(a bit|a little|a touch|slightly|somewhat|way|much|far|just|really) )?too ([a-z]+(?: (?:together|apart))?)")
_CHANGE = re.compile(r"(?:by )?(?:about |around |roughly )?(\d+(?:[.,]\d+)?|a few|two|three|five|ten|fifteen|twenty|thirty)\s*(%|percent|years?|yrs?|cm|centimet(?:er|re)s?|kg|kilos?|lbs?|pounds?|in|inch(?:es)?)?\s*(more|less|[a-z]{3,}er)")
_FEWER = frozenset("less younger shorter smaller lower lighter thinner slimmer leaner skinnier narrower weaker fewer paler".split())


def tidy_value(k, v, vals, relative):
    """'same but longer' -> 'longer'; for somebody who exists also '10 years older' -> '+10' and 'too big' -> 'smaller'"""
    v = re.sub(r"(?i)\bdark (?:circles|rings|shadows) (?:under|beneath|below|around) (?:them|it|those)\b", "dark circles", v)
    v = re.sub(r"(?i)^(?:please )?(?:swap|change|switch|replace|make)d?(?: it| them| this| that)? (?:for|to|with|into) (?=\w)", "", v.strip())
    t = re.sub(r"(?i)^(?:the )?same(?: as (?:before|now))?\s*,?\s*(?:but|only|just|with)\s+", "", v.strip()) or v
    if not relative:
        return t
    s = t.lower()
    m = _CHANGE.fullmatch(s)
    if m:
        n = float({"a few": 4, "two": 2, "three": 3, "five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "thirty": 30}.get(m.group(1), m.group(1).replace(",", ".")))
        u = m.group(2) or ""
        if u in ("%", "percent"):
            pid = k if k in vals else registry.locate(k)
            if "weight" in _key(k):
                n, u = .72 * n, "kg"
            else:
                n, u = n / 100 * (vals[pid] if pid in vals and registry.params()[pid].kind == "slider" and registry.params()[pid].max > 5 else 1), ""
        return f"{'-' if m.group(3) in _FEWER else '+'}{n:g}" + ("" if not u or u[0] == "y" else f" {u}")
    m = _TOO.fullmatch(s)
    if m:
        return _HOW_MUCH.get(m.group(1), "") + opposite(m.group(2), k)
    return t


_LEAD = r"(?:(?:and|but|so|then|please|also|now|just|maybe)\s+)*"


def _said(p, params, put):
    """Whole ways to say a change: 'the nose is too big', 'make her about 45', 'increase muscle by 20%', 'lose some belly fat', 'look friendlier'. True when p was one."""
    t = p.strip()
    m = re.fullmatch(_LEAD + r"(?:(?:make|turn) (?:her|him|them|it)(?: look)?|(?:she|he|they) (?:is|are|should be|should look|must be|looks?)|should be|looks?|age)\s*(?:to )?(?:about|around|roughly|approximately|nearly|almost|more like|like)?\s*(\d\d)(?:[ -]?years?[ -]?old| ?yo| years| or so)?", t)
    if m and 18 <= int(m.group(1)) <= 100:
        params.pop("age", None)
        params["identity.age"] = int(m.group(1))
        return True
    key_of = lambda q: q if q and meaning(q, "x")[0] else next((w for w in reversed(q.split()) if w not in _SMALL_WORDS and meaning(w, "x")[0]), None)
    m = re.fullmatch(r"(.*?)\s*" + _TOO.pattern, t)
    if m:
        noun = " ".join(re.sub(r"\b(?:the|her|his|their|its|she|he|they|it|him|them|a|an|and|but|is|are|looks?|seems?|feels?|appears?|still|overall|person|character|whole|make|i|think|find|now|comes?|came|out)\b", " ", m.group(1)).split())
        key, adj = key_of(noun), m.group(3)
        if noun and not key:
            return False
        if key and re.search(r"\beyes?\b", _norm(key)) and adj.split()[0] in ("close", "far"):
            params["eyes.spacing"] = "+0.25" if adj.startswith("close") else "-0.25"
            return True
        word = _HOW_MUCH.get(m.group(2), "") + opposite(adj, key)
        if key:
            put(key, word)
            return True
        more, _ = edit_to_params(word)
        params.update({a: b for a, b in more.items() if a not in params})
        return bool(more)
    m = re.fullmatch(_LEAD + r"(?:(?:at|to|about|around|roughly|maybe|say|now|she is|he is|should be|make (?:her|him|them|it)|height|weight|weighing|of|is)\s+)*(\d{2,3}(?:\.\d+)?|\d\.\d{1,2}|\d' ?\d{0,2}\"?)\s*(cm|m|kg|kilos?|lbs?|pounds?)?(?: (?:tall|in height|in weight|heavy))?", t)
    if m and (m.group(2) or "'" in m.group(1)):
        tall = (m.group(2) or "cm")[0] in "cm"
        for k in ("height", "body.height") if tall else ("weight", "body.bmi"):
            params.pop(k, None)
        params["height" if tall else "weight"] = f"{m.group(1)} {m.group(2) or ''}".strip()
        return True
    m = re.fullmatch(_LEAD + r"(increase|raise|boost|up|reduce|decrease|lower|cut|drop)\s+(?:the |her |his |their )?(.+?)\s+by\s+(?:about |around )?(\d+(?:\.\d+)?)\s*(%|percent|years?|cm|kg|kilos?|lbs?|pounds?|in|inch(?:es)?)?", t)
    if m and key_of(m.group(2)):
        params[key_of(m.group(2))] = f"{m.group(3)} {m.group(4) or ''} {'more' if m.group(1) in ('increase', 'raise', 'boost', 'up') else 'less'}"
        return True
    m = re.fullmatch(_LEAD + r"(?:make (?:her|him|them) )?(lose|shed|drop|gain|put on|add)\s+(?:(?:some|a bit of|a little(?: bit of)?|a lot of|much|more|a few)\s+)?(?:of )?(?:the |her |his |their )?(weight|fat|body fat|belly fat|muscles?|muscle mass|belly|tummy|pounds|kilos)", t)
    if m:
        up, what = m.group(1) in ("gain", "put on", "add"), m.group(2)
        if "belly" in what or what == "tummy":
            params["belly.size"] = "+0.3" if up else "-0.3"
        elif "muscle" in what:
            put("muscle", "more" if up else "less")
        else:
            params["body.bmi"] = "+2.5" if up else "-2.5"
        return True
    old = None
    while t != old:
        old, t = t, _VERB.sub("", t)
    w = _norm(t).split()
    if 0 < len(w) <= 3:
        x = w[-1]
        forms = [x] if len(w) > 1 and w[-2] in ("more", "less") else [x[:-3] + "y", x[:-2], x[:-1]] if x.endswith("er") and len(x) > 4 else []
        mood = next((f for f in forms if f in _moods() and f not in ("cool", "warm", "cold", "hard", "soft", "strong", "tough", "wild", "open", "natural", "old", "young", "dark", "light")), None)
        if mood and all(y in ("more", "less", "much", "a", "bit", "little", "lot", "far", x) for y in w):
            put("mood", "neutral" if "less" in w else mood)
            return True
    return False


@macro("pregnant", "pregnancy", "months pregnant", "expecting", rank=6, doc="0 to 1, months, or words", example="8 months", sets=("belly.pregnant",))
def _pregnant(value, V):
    if isinstance(value, bool) or value is None:
        return {"belly.pregnant": .85 if value else 0}
    t = _norm(value)
    m = re.search(r"\d+(?:[.,]\d+)?", str(value))
    x = float(m.group(0).replace(",", ".")) if m else None
    if x is not None:
        if isinstance(value, str) and re.match(r"\s*[-+]", value):
            return {"belly.pregnant": value}
        x = x / 40 if "week" in t else x / 9 if x > 1 or "month" in t else x
        return {"belly.pregnant": min(x, 1.0)}
    if t in ("no", "none", "not"):
        return {"belly.pregnant": 0}
    return {"belly.pregnant": 1.0 if re.search(r"heavily|very|full term|due|last|third|late|highly|about to", t) else .3 if re.search(r"early|slight|barely|first|just", t) else .6 if re.search(r"second|mid|half", t) else .85}


_COUNTS = frozenset("few less more lots much many visible plus minus rich dense minor increased reduced fewer several".split())


@functools.lru_cache(maxsize=None)
def _plain_ends(text):
    """What the end of a slider is called: 'wide, flat at the tip' -> {'wide'}. Words from inside a longer description would turn anything into anything."""
    out = set()
    for alt in re.split(r"[,;/]|\bor\b|\band\b", str(text)):
        w = _norm(alt).split()
        if w and (len(w) == 1 or w[0] in ("very", "more", "quite") and len(w) == 2):
            out |= registry._forms(w[-1])
        elif len(w) == 2 and len(w[0]) > 4 and w[0] not in ("left", "right") and w[1] in ("tip", "bridge", "lid", "lids", "corners", "corner", "edge", "line", "ends", "end", "root", "nose", "chin", "jaw", "lips", "eyes", "ears", "nostrils", "look"):
            out |= registry._forms(w[0])
    return frozenset(out)


def _generic(text):
    """Names of makers become the kind of thing they are known for; nothing with a brand is made."""
    for pattern, kind in lx.MAKERS:
        text = re.sub(pattern, kind, str(text), flags=re.I)
    return text


def _for_sex(look, V):
    """pirate_her for a man -> pirate_him, where both exist"""
    m = re.fullmatch(r"(.+)_(her|him)", str(look))
    twin = m and f"{m.group(1)}_{'him' if V['identity.sex'] >= .5 else 'her'}"
    return twin if twin in registry.params()["outfit.look"].choice_ids else look


@macro("eyepatch", "eye patch", rank=6, doc="left or right", example="left", sets=("eyes.blind", "eyes.special_side"))
def _eyepatch(value, V):
    if value in (None, False) or _norm(value) in ("none", "no"):
        return {"eyes.blind": 0}
    side = _side(_norm(value)) or "left"
    items = [e for e in _wardrobe() if re.search(r"eye ?patch", _norm(e.label))]
    item = next((e for e in items if side in _norm(e.label).split()), items[0] if items else None)
    if item:
        return {f"{item.slot}.item": item.id}
    V.notes.add("warning", V.key, f"There is no eye patch in the wardrobe. The {side} eye was made blind instead (eyes.blind, eyes.special_side).")
    return {"eyes.blind": 1.0, "eyes.special_side": side}


@macro("abs", "six pack", "sixpack", "abdominals", "ab definition", "stomach muscles", rank=6, doc="0 to 1, or words", example="defined", sets=("belly.abs",))
def _abs(value, V):
    if isinstance(value, bool) or value is None:
        return {"belly.abs": .7 if value else 0}
    if not isinstance(value, str) or re.fullmatch(r"\s*[-+]?[\d.]+\s*%?\s*", value):
        return {"belly.abs": value}
    t = _norm(value)
    return {"belly.abs": 0 if t in ("none", "no", "flat", "soft") else 1.0 if re.search(r"shredded|ripped|chiseled|extreme|eight|very", t) else .35 if re.search(r"slight|light|hint|subtle|little|soft|faint", t) else .7}


_BARE = ((re.compile(r"bare ?foot(?:ed)?|bare feet|no shoes|without shoes"), ("shoes", "socks")), (re.compile(r"shirtless|topless|bare ?chest(?:ed)?|no shirt|bare torso"), ("top", "layer", "jacket", "dress")))


_BEARD_WORDS = frozenset("messy unkempt scruffy bushy thick thin sparse curly neat neatly groomed trimmed well very long short full big huge small light dark medium natural nice manly rugged kept maintained shaped styled style length little bit some day days old few three two week weeks growth rough slightly quite really on at face chin cheeks jaw around whole from to ear like is has he she it but not too more less no without clean almost nearly wild impressive epic magnificent coarse wiry soft fluffy untidy tidy mustache in for five oclock shadow peach fuzz fuzzy gray graying streaks streaked patches hairs".split())
_DYES = {"dark": ["#23252b"], "light": ["#d9d4c7"], "pale": ["#d9d4c7"], "pastel": ["#f0c9d2", "#bcd5ea"], "earthy": ["#8a6b4a", "#5d5a3c"], "earth": ["#8a6b4a", "#5d5a3c"], "neutral": ["#cdb697", "#77726a"], "colorful": ["#d9481c", "#1f5fbf", "#2f9a52"], "colourful": ["#d9481c", "#1f5fbf", "#2f9a52"], "bright": ["#d9481c", "#1f5fbf", "#2f9a52"], "neon": ["#ff2f9a", "#39ff5a"], "monochrome": ["#f4f3f0", "#15161a"]}
_DYE_FILL = frozenset("something anything all entirely completely fully totally only everything in of the a an clothes clothing outfit attire wear garments garment dressed tones tone color colors colored mostly mainly and very clad simple plain".split())


def _one_colour(text):
    """'all black', 'green clothes', 'dark clothes', 'black and white' -> ([colours], shoes and hat too); None when anything else is said"""
    t = re.sub(r"\b(?:from )?head to (?:toe|foot)\b", "all", str(text).lower() if "#" in str(text) else _norm(text))
    c, left = _colours(t)
    hues, w = [x[1] for x in c], left.split()
    if not hues:
        word = next((x for x in w if x in _DYES), None)
        if word is None:
            return None
        hues = _DYES[word]
        w = [x for x in w if x != word]
    if any(x not in _DYE_FILL for x in w):
        return None
    return hues[:3], bool({"all", "entirely", "completely", "fully", "totally", "everything"} & set(w))


def _dress_code(text):
    """'a mysterious woman in black', 'dress her all in white', 'in green clothes with a hood' -> (the rest, 'black clothes' or None)"""
    end = r"(?=\s*(?:$|[,.;!]|(?:with|who|on|at|holding|carrying|standing|sitting)\b|and (?:a|an|has|his|her|with|long|short|very)\b))"
    for m in re.finditer(r"(?i)(?:\b(?:dress|put|clothe) (?:her|him|them|it) )?(?:\b(?:dressed|clad|clothed) )?(?:\b(?:all|entirely|completely) )?\b(?:in|wearing) (?:all )?([a-z]+(?:[ -][a-z]+)?(?: and [a-z]+)?)(?: (?:clothes|clothing|outfit|attire|garments|colou?rs|tones))?" + end, str(text)):
        words_ = re.sub(r"(?i) (?:clothes|clothing|outfit|attire|garments|colou?rs|tones)$", "", m.group(1))
        if _one_colour(words_):
            every = "all " if re.search(r"(?i)\b(?:all|entirely|completely)\b", m.group(0)) else ""
            return re.sub(r"\s+", " ", text[:m.start()] + " " + text[m.end():]).strip(" ,"), f"{every}{words_} clothes"
    return text, None


_JEWELS = (  # words -> (what she wears, what he wears). "necklace_pendant/1" takes the colour of the stone in its second part
    (r"pearls?", ("necklace_pearl earrings_pearl_drop bracelet_pearl", "necklace_pearl ring_signet")),
    (r"diamonds?|crystals?|glittering|sparkling|sparkly", ("necklace_pendant/#f3f8fb earrings_diamond ring_solitaire", "earrings_diamond necklace_curb ring_signet")),
    (r"(?P<gem>emeralds?|ruby|rubies|sapphires?|amethysts?|turquoise|jade|topaz|opals?|gems?|gemstones?|jeweled|jewelled)", ("necklace_pendant/ earrings_gem/ ring_solitaire/", "necklace_pendant/ ring_signet")),
    (r"beads?|beaded|tribal|bone|wooden|wood|ethnic|shells?|african|native|boho|bohemian|hippie|primitive|handmade", ("necklace_beads earrings_hoops bracelet_leather", "necklace_beads bracelet_leather")),
    (r"goth|gothic|punk|skull|spiked|witchy|occult", ("necklace_goth earrings_punk rings_silver", "necklace_goth rings_silver")),
    (r"simple|delicate|dainty|minimal\w*|subtle|small|tiny|fine|modest|light|little|understated|discreet|thin", ("necklace_infinity earrings_studs", "necklace_curb")),
    (r"expensive|lavish|rich|heavy|ornate|big|chunky|many|royal|luxurious|elaborate|opulent|fancy|large|much|statement|extravagant", ("necklace_gold earrings_drop bracelet_bangles ring_solitaire", "necklace_gold ring_signet bracelet_cuff_gold")),
    (r"silver|platinum|steel|white gold", ("necklace_curb earrings_drop rings_silver", "necklace_curb rings_silver")), (r"gold|golden|rose gold|brass|bronze|copper", ("necklace_gold earrings_hoops bracelet_infinity ring_solitaire", "necklace_gold ring_signet")),
    (r"", ("necklace_pendant earrings_drop ring_solitaire", "necklace_curb ring_signet")))
_GEMS = {"emerald": "#1d7a4b", "rub": "#9b1426", "sapphire": "#1f4f9c", "amethyst": "#6b3fa0", "turquoise": "#2fa7a0", "jade": "#4f9a6b", "topaz": "#d39a2c", "opal": "#dfe9ea"}


def _jewelry(n, V):
    """'gold jewelry', 'delicate silver jewellery', 'emerald jewelry' -> a necklace, earrings, a bracelet and rings that belong together"""
    m, pair = next((m, p) for rx, p in _JEWELS if (m := re.search(rf"\b(?:{rx})\b" if rx else "", n)))
    have, P, got, names = {e.id: e for e in _wardrobe()}, registry.params(), {}, []
    metal = next((h for rx, h in ((r"silver|platinum|steel|white gold|diamonds?", "#cfd2d6"), (r"rose gold|copper", "#c98f7a"), (r"bronze|brass", "#a07a3a"), (r"gold|golden", "#d7b062")) if re.search(rf"\b(?:{rx})\b", n)), None)
    gem = next((h for w, h in _GEMS.items() if w in n), None)
    for part in pair[int(V.male)].split():
        item, stone, hue = part.partition("/")
        if item not in have:
            continue
        s = have[item].slot
        got[f"{s}.item"] = item
        names.append(have[item].label)
        if metal and have[item].slot in ("necklace", "earrings", "ring") and not re.search("pearl|beads|diamond$|goth|punk", item):
            got[f"{s}.color"] = metal
        if stone and (hue or gem) and f"{s}.color2" in P:
            got[f"{s}.color2"] = hue or gem
    if got:
        V.notes.add("info", V.key, f"{n[:1].upper() + n[1:]}: {', '.join(names)}.")
    return got or None


def _made(text, V):
    """'red tracksuit': nothing in one piece, but a hoodie and trousers of one colour make one"""
    n = _norm(text)
    if re.search(r"\beye ?patch\b", n):
        return _eyepatch(n, V)
    if re.search(r"\bjewell?e?ry$", n):
        return _jewelry(n, V)
    c, plain = _colours(n)
    pats, bare = _phrases(plain, {_norm(k): v for k, v in lx.PATTERNS.items()})
    mats, bare = _phrases(bare, {_norm(k): v for k, v in lx.MATERIALS.items()})
    kind = next((k for k in (n, _norm(plain), _norm(bare)) if k in lx.SETS), None)
    if kind is None:
        return None
    from .outfit import library

    pats, mats = (pats, mats) if kind == _norm(bare) != _norm(plain) else ([], [])
    pale = [x for x in c if x[0] not in ("white", "cream", "ivory", "off white")] or c
    have, got, names = {e.id: e for e in _wardrobe()}, {}, []
    for part in lx.SETS[kind].split(","):
        item, *hue = part.split()
        if item in have:
            s = have[item].slot
            got[f"{s}.item"] = item
            names.append(have[item].label)
            if hue:
                got[f"{s}.color"] = c[0][1] if c and s in ("top", "bottom", "layer", "jacket") else hue[0]
            if s in ("top", "bottom"):  # striped, red, silk pyjamas
                own = library.item(item).info.get("pattern")
                if pats and not (own and set(pats[0][0].split()) & set(have[item].tags)):
                    got[f"{s}.pattern"] = pats[0][1]
                if own and pats and c:
                    got[f"{s}.pattern_color"] = pale[0][1]
                elif own and c:
                    got |= {f"{s}.color": c[0][1], f"{s}.pattern": "solid"}
                if mats:
                    got[f"{s}.fabric"] = mats[0][1]
    if got:
        V.notes.add("info", V.key, f"There is no {kind} in one piece: put together from {', '.join(names)}.")
    return got or None


def _shade(text, p):
    """'dark tie', 'light trousers': no colour is named, but a red tie is not dark"""
    m = re.search(r"\b(dark|light)\b", _norm(text))
    if not m or p.style.get("color") or p.style.get("pattern") or _colours(text)[0]:
        return
    name = _norm(f"{p.item.id.replace('_', ' ')} {p.item.label}")
    if m.group(1) == "dark" and not re.search(r"\b(black|dark|navy|charcoal|jeans|wool|leather)\b", name):
        p.style["color"] = "#23252b"
    elif m.group(1) == "light" and p.slot in ("top", "bottom", "dress", "shoes") and not re.search(r"\b(white|cream|light|beige|ivory|dress shirt)\b", name):
        p.style["color"] = "#d9d4c7"


def _looks_for(V, asked=""):
    """The complete outfits this person can wear: no ball gown for a man, unless it is called by its id"""
    from .outfit import looks

    T, no = looks.table(), "female" if V["identity.sex"] >= .5 else "male"
    return [e for e in entries("outfits") if T.get(e.id, {}).get("for") != no or e.id == str(asked).strip()]


def _in_look(V, slot, key):
    """The garment for this slot that comes with the chosen outfit, if the word means it (goggles, helmet, gloves)"""
    from .outfit import library, looks

    look = V.get("outfit.look", "auto")
    if not slot or look in ("auto", "underwear") or V.get(f"{slot}.item") != "auto":
        return None
    home = next((s for s, d in library.SLOTS.items() if d[2] == slot), None)
    item = looks.table().get(look, {}).get("wear", {}).get(home, {}).get("item")
    return item if item and _stem(_norm(key)) in {_stem(x) for x in _norm(item.replace("_", " ")).split()} else None


_NOT_COLOURS = frozenset(_NOT_COLOURS) | {"linen"}  # a white linen shirt has one colour
