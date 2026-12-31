"""One door to everything the humanoid maker can do. The studio, the command line and the MCP server all come through here.

    from hm import api
    ch = api.create("tall old fisherman, grey beard, yellow raincoat")      # words, a dict, JSON text, a .json file or a preset name
    api.picture(ch, "C:/tmp/fisherman.jpg", views=("portrait", "full"))
    ch = api.change(ch, nose_width=.3, beard="long white")
    api.export(ch, "C:/game/Assets/Fisherman", engine="unity")

Nothing heavy is imported before it is needed: searching for controls and clothes answers at once.
"""
from __future__ import annotations

import copy
import json
import math
import os
import pathlib
import re
import tempfile
import time

import numpy as np

from . import details, registry

ROOT = pathlib.Path(__file__).resolve().parents[1]
VIEWS = {  # name -> (what it shows, height of the picture in metres or None for the whole person)
    "full": ("whole person", None), "upper_body": ("from the hips up", .95), "portrait": ("head and shoulders", .52), "head": ("head, tight", .335), "face": ("face only", .215), "closeup": ("eyes to mouth, film close-up", .135),
    "eyes": ("both eyes", .075), "eye": ("one eye, macro", .036), "mouth": ("lips", .075), "nose": ("nose", .075), "cheek": ("skin, macro", .055), "ear": ("ear, from the side", .11), "hair": ("hair", .36), "hands": ("left hand", .30),
    "feet": ("feet and shoes", .42), "legs": ("legs", 1.05),
}
ANGLES = {"front": 0, "three_quarter": 35, "side": 90, "profile": 90, "back": 180, "left": 90, "right": -90}  # words for the direction, degrees to the character's left
LIGHTS = {"studio": "soft neutral photo studio", "beauty": "even frontal light for faces and make-up", "dramatic": "hard side light", "outdoor": "sunny day", "overcast": "soft grey daylight", "forest": "green shade", "night_city": "coloured lights at night", "flat": "no shadows, to check colours"}
TIERS = {1: "cinematic", 2: "realistic", 3: "semi-realistic", 4: "medium", 5: "low poly"}


class HumanoidError(ValueError):
    """Something the caller can fix. The message says how."""


# ---------------------------------------------------------------- characters
def home():
    """Where characters, pictures and exports go when no folder is named. HM_HOME changes it."""
    d = pathlib.Path(os.environ.get("HM_HOME") or ROOT / "my_humanoids")
    try:
        d.mkdir(parents=True, exist_ok=True)
        return d
    except OSError:
        d = pathlib.Path(tempfile.gettempdir()) / "my_humanoids"
        d.mkdir(parents=True, exist_ok=True)
        return d


def file_name(name):
    return re.sub(r"[^\w-]+", "_", str(name)).strip("_")[:60] or "Humanoid"


def presets() -> dict:
    """Every ready-made person: name -> spec (with "label", "tags" and "about" when known)."""
    return registry.presets()


def read(spec=None, name=None, seed=None) -> dict:
    """Any way of describing a person -> a spec dict. Accepts a dict, JSON text, a .json file, a saved or preset name, a Character, or plain words."""
    if spec is None:
        return {}
    if hasattr(spec, "spec") and callable(spec.spec):
        return spec.spec()
    if isinstance(spec, dict):
        return dict(_unwrapped(spec))
    if isinstance(spec, pathlib.Path):
        spec = str(spec)
    if not isinstance(spec, str):
        raise HumanoidError(f"A character is described by a JSON object, a .json file, a preset name or plain words, not by {type(spec).__name__}.")
    s = spec.strip()
    if not s:
        return {}
    if s[0] in "{[":
        try:
            d = json.loads(s)
        except json.JSONDecodeError as e:
            raise HumanoidError(f"The JSON has a mistake in line {e.lineno}, column {e.colno}: {e.msg}. Near: {s[max(0, e.pos - 30):e.pos + 10]!r}") from None
        if isinstance(d, list):
            raise HumanoidError(f"This is a list of {len(d)}: one call makes one person. Call create once for each of them, or random_humanoids(count, \"theme\") for a group.")
        if not isinstance(d, dict):
            raise HumanoidError("The JSON must be one object, for example {\"name\": \"Mara\", \"params\": {\"nose.width\": 0.3}}.")
        return _unwrapped(d)
    if s.lower().endswith(".json") or (len(s) < 250 and ("/" in s or "\\" in s) and pathlib.Path(s).is_file()):
        p = pathlib.Path(s).expanduser()
        if not p.is_file():
            p2 = home() / "characters" / p.name
            if not p2.is_file():
                raise HumanoidError(f"There is no file {p}. Give the full path of a spec file, or describe the person in words.")
            p = p2
        try:
            d = json.loads(p.read_text(encoding="utf-8-sig"))
        except (json.JSONDecodeError, UnicodeDecodeError) as e:
            raise HumanoidError(f"{p.name} is not valid JSON: {e}") from None
        if isinstance(d, dict) and "spec" in d and "params" not in d:  # the .humanoid.json that lies next to every export
            d = d["spec"]
        if not isinstance(d, dict):
            raise HumanoidError(f"{p.name} must hold one JSON object.")
        d.setdefault("name", p.name.split(".")[0])
        return d
    f = home() / "characters" / f"{file_name(s)}.json"
    if f.is_file():
        return json.loads(f.read_text(encoding="utf8"))
    hit = registry.find_preset(s)
    if hit:
        return {"preset": hit}
    from . import words

    return words.describe_to_spec(s, name, None if seed in (None, "") else _seed(seed))


def create(spec=None, **params):
    """A character. `spec`: dict, JSON text, path of a .json, preset name, plain words or another Character. Keyword arguments go on top of it."""
    from .character import Character

    d = read(spec, params.get("name"), params.get("seed"))
    extra = _split(params)
    for k in ("name", "seed"):
        if k in extra:
            d[k] = extra.pop(k)
    if isinstance(d.get("params"), str):
        d = {k: v for k, v in d.items() if k != "params"} | {"description": d["params"]}
    t = next((d[k] for k in ("about", "summary", "humanoid") if isinstance(d.get(k), str) and " " in d[k].strip()), None)
    if t and not set(d) - set(registry.META) and not d.get("preset"):  # {"about": "a woman, 56"}: beside controls it is only a label, alone it is the wish
        d = {k: v for k, v in d.items() if k not in ("about", "summary", "humanoid")} | {"description": t}
    if d.get("seed") in (None, "") and not d.get("name") and not d.get("preset") and not isinstance(spec, str):
        t = next((q[k] for q in (d, d.get("params") if isinstance(d.get("params"), dict) else {}, extra) for k in ("description", "text", "prompt", "describe", "bio", "character") if isinstance(q.get(k), str) and q[k].strip()), None)
        if t:  # {"description": "a nurse"} without a name: another face than {"description": "a baker"}, and called Nurse
            from . import words

            q = words.describe_to_spec(t)
            d["name"], d["seed"] = q["name"], q["seed"]
    if d.get("seed") in (None, "") and d.get("name") and not d.get("preset"):  # every name is another face
        d["seed"] = str(d["name"])
    if extra:
        d["seed"] = _seed(d.get("seed"))
        vals, n1 = registry.resolve(d)
        vals, n2 = registry.resolve({"params": extra, "seed": d["seed"]}, base=vals)
        ch = Character({"name": d.get("name"), "seed": _seed(d.get("seed"))}, values=vals)
        ch.notes = registry.Notes(list(n1) + list(n2))
    else:
        ch = Character(d | {"seed": _seed(d.get("seed"))})
        if isinstance(spec, str) and not any(x.isalnum() for x in spec):
            ch.notes.add("warning", "description", "The description is empty, so this is a plain person. Say who it is, for example \"tall old fisherman, grey beard, yellow raincoat\".")
    return details.settle(_grey_temples(ch))


def _grey_temples(ch):
    """Words asked for grey temples: how much of the control `hair.grey` that takes depends on the age at which this very person turns grey."""
    for m in ch.notes:
        if "temples" in m and ch.values["hair.grey"] == m["temples"]:
            from .hair import options

            x, want = options.grey_share(ch, 0), .15
            ch.values["hair.grey"] = m["temples"] = round((want - x) / (1 - x) if x < want else want / x - 1, 3)
    return ch


def change(ch, words=None, **params):
    """A new character with some controls changed. Products that do not depend on them are not made again.

    Values may be relative: nose_width="+0.2", nose_width="a bit wider", body_height="+5". `words`: a sentence, "wider nose, take off the hat", or
    controls with their values, {"nose.width": .4}."""
    from .character import Character

    if isinstance(words, dict):
        words, params = None, {**words, **params}
    for k in ("change", "changes", "edit", "words", "wish", "instruction", "instructions", "text"):  # {"change": "make her older"}
        if not words and isinstance(params.get(k), str):
            words = params.pop(k)
    extra, said = _split(params), []
    if words:
        from .words import edit_to_params

        more, said = edit_to_params(words, ch.values)
        extra = more | extra
    if ch.values["body.height"] and (s := next((v for k, v in extra.items() if registry.locate(k) == "identity.sex"), None)) is not None and not any(registry.locate(k) == "body.height" or "height" in str(k).lower() for k in extra):  # the son of tall parents becomes a daughter: as tall among women as he was among men
        try:
            now = registry.resolve({"params": {"identity.sex": s}}, base=ch.values, relative=True)[0]["identity.sex"]
            f = 1.075 ** (now - ch.values["identity.sex"])
        except Exception:
            f = 1.0
        if abs(f - 1) > .03:
            extra["body.height"] = round(ch.values["body.height"] * f, 1)
            said = list(said) + [{"level": "info", "param": "body.height", "message": f"Women are 7 % shorter than men on average, so the height changed with the sex: {ch.values['body.height']:.0f} -> {extra['body.height']:.0f} cm. body.height sets another one."}]
    name, seed = extra.pop("name", ch.name), _seed(extra.pop("seed", ch.seed))
    vals, notes = registry.resolve({"params": extra, "seed": seed}, base=ch.values, relative=True)
    new = Character({"name": name, "seed": seed}, values=vals)
    keep = _unasked(ch, new, extra) if seed == ch.seed else {}
    if keep:
        new = Character({"name": name, "seed": seed}, values=vals | keep)
    new.notes = registry.Notes(list(said) + list(notes))
    details.settle(_grey_temples(new))
    new._cache = dict(ch._cache)
    new.hands_done = getattr(ch, "hands_done", False)  # the kept body has its hands and feet already
    if seed != ch.seed or any("shape" in p.affects and vals[k] != ch.values[k] for k, p in registry.params().items()):
        new._cache.pop("measure", None)
    return new


def _unasked(old, new, asked):
    """Ten years more must not change the haircut or the clothes that nobody chose: what "auto" came to before stays, unless sex, origin or people changed."""
    from .hair import options
    from .outfit import wear

    if any(old.values[k] != new.values[k] for k in old.values if k == "identity.sex" or k in ANCESTRY_WORDS or k == "fantasy.race"):
        return {}
    keep = {}
    for k, f in (("hair.style", options.style_id), ("beard.style", options.beard_id), ("outfit.look", wear.look_id)):
        if old.values[k] == new.values[k] == "auto" and "auto" not in (x for w, x in asked.items() if isinstance(x, str) and registry.locate(w) == k):
            a, b = f(old), f(new)
            if a != b:
                keep[k] = a
    return keep


def _split(params):
    """change(ch, params={...}, name=...) and change(ch, nose_width=1) both work; None means nothing."""
    p = dict(params)
    inner = p.pop("params", None)
    return {k: v for k, v in p.items() if not (k in ("name", "seed") and v is None)} | (dict(inner) if isinstance(inner, dict) else {})


def _seed(v):
    if v in (None, ""):
        return 0
    try:
        return int(v) % 2**31
    except (TypeError, ValueError):  # a word is a fine seed too
        import zlib

        return zlib.crc32(str(v).encode()) % 2**31


def save(ch, path=None):
    """Write the spec of a character. Without a path it goes to my_humanoids/characters/<name>.json. Returns the path."""
    p = pathlib.Path(path).expanduser() if path else home() / "characters" / f"{file_name(ch.name)}.json"
    if p.suffix.lower() != ".json":
        p = p / f"{file_name(ch.name)}.json"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(ch.spec(), indent=1, ensure_ascii=False), encoding="utf8")
    return str(p)


def saved():
    """Everything saved without naming a folder: [{"name", "file", "changed"}], newest first."""
    out = []
    for p in (home() / "characters").glob("*.json"):
        try:
            name = json.loads(p.read_text(encoding="utf8")).get("name") or p.stem
        except (OSError, ValueError, AttributeError):  # somebody else's file, or one that is being written
            name = p.stem
        out.append((p.stat().st_mtime, {"name": name, "file": str(p), "changed": time.strftime("%Y-%m-%d %H:%M", time.localtime(p.stat().st_mtime))}))
    return [d for _, d in sorted(out, key=lambda t: -t[0])]


# ---------------------------------------------------------------- facts
ANCESTRY_WORDS = {"identity.african": "African", "identity.asian": "East Asian", "identity.european": "European", "identity.middle_eastern": "Middle Eastern", "identity.south_asian": "South Asian", "identity.latin": "Latin American"}


def ancestry_words(v):
    w = sorted(((float(v[k]), n) for k, n in ANCESTRY_WORDS.items() if v[k] > .001), reverse=True)
    s = sum(x for x, _ in w)
    if not w:
        return "an even mix of all groups (nothing was chosen)"
    if len(w) == 1:
        return w[0][1]
    return ", ".join(f"{round(100 * x / s)}% {n}" for x, n in w)


def _label(pid, value):
    p = registry.params()[pid]
    return next((c[1] for c in p.choices if c[0] == value), str(value))


_HUE = re.compile(r"\b(?:(?:dark|light|pale) )?(?:black|white|red|blue|navy|green|gr[ea]y|brown|beige|tan|cream|silver|yellow|pink|purple|orange|dark|light)\b ?", re.I)


def _dyed(label):
    """"Black shift dress" in another colour -> "Shift dress": the colour stands next to it."""
    head, *rest = re.split(r"(,| with )", label, maxsplit=1)
    head = re.sub(r"\s+", " ", _HUE.sub("", head)).strip()
    return (head[:1].upper() + head[1:] + "".join(rest)).rstrip(", ") if head else label


def worn(ch):
    """What the person wears: [{"slot", "item", "label", "colour", "control"}], from the skin outwards."""
    try:
        from .outfit import library, wear
    except ImportError:
        return []
    out, v = [], ch.values
    for it, st in sorted(wear.chosen(ch), key=lambda t: t[1]["layer"]):
        c = [registry.color_name(x) + ("" if i == 0 else " " + _part_name(it, i + 1)) for i, x in enumerate(st["colors"]) if x]  # a red tie does not make a red suit
        label, pre = it.info.get("label", it.id), library.SLOTS[it.slot][2]
        one = {"slot": it.slot, "item": it.id, "label": _dyed(label) if st["colors"] and st["colors"][0] else label, "colour": ", ".join(c) or "as made", "control": pre + ".item"} | ({"pattern": st["pattern"]} if st.get("pattern") else {})
        if state := [w for k, w in (("torn", "torn"), ("dirt", "dirty"), ("fade", "worn out")) if v.get(f"{pre}.{k}", 0) > .15]:
            one["state"] = ", ".join(state)
        if (art := v.get(f"{pre}.print", "none")) not in ("none", "", None) or v.get(f"{pre}.print_text"):
            one["print"] = " ".join(x for x in ("" if art in ("none", "", None) else _label(f"{pre}.print", art), f"\"{v[f'{pre}.print_text']}\"" if v.get(f"{pre}.print_text") else "") if x)
        out.append(one)
    return out


def _part_name(it, dye):
    """Words for the second or third colour of a garment: "tie", "buttons", "soles and laces", "trim"."""
    own, out = details.NAMES.get(it.slot, {}), []
    for r in it.info.get("regions") or ():
        if r.get("dye") == dye:
            s = own.get(r.get("name")) or re.sub(r"[_\d]+", " ", str(r.get("name") or "")).strip()
            out.append(s if len(s) > 2 and s not in ("main", "cloth", "second", "other", "accent") else "trim")
    out = [s for s in dict.fromkeys(out) if s != "eyelets" or len(set(out)) == 1]
    return " and ".join(out[:2]) or "trim"


def _chosen(ch, pid):
    """What "auto" came to for this person, in words: 'Curtains (automatic)'."""
    import math

    from .eyes.look import colour_id
    from .hair import color, options
    from .skin import paint

    if pid == "hair.style":
        got = _label(pid, options.style_id(ch))
    elif pid == "beard.style":
        got = _label(pid, options.beard_id(ch))
    elif pid == "eyes.color":
        got = _label(pid, colour_id(ch))
    elif pid == "skin.tone":
        m = paint.tone(ch)[0]
        got = _label(pid, min(paint.TONES, key=lambda k: abs(math.log(paint.TONES[k] / m)) + (k in ("albino", "olive"))))
    elif pid == "hair.color":
        m, r = options.natural(ch)
        got = _label(pid, min(color.NATURAL, key=lambda k: abs(color.NATURAL[k][1] - m) + .7 * abs(color.NATURAL[k][2] - r)))
        white = options.grey_share(ch, ch["hair.grey"])
        got = "White" if white > .9 else f"{got}, mostly grey" if white > .55 else f"{got}, greying" if white > .2 else got
    else:
        return "chosen automatically"
    return f"{got} (automatic)"


def describe(ch, measure=True) -> dict:
    """Facts for somebody who cannot see the person."""
    from . import facts as say_

    v = ch.values
    h = ch.height_cm
    sex = "woman" if ch.sex < .35 else "man" if ch.sex > .65 else "androgynous person"
    facts = {"sex": sex, "age": round(ch.age), "height_cm": round(h, 1), "height_ft": "%d'%d\"" % divmod(round(h / 2.54), 12), "bmi": round(v["body.bmi"], 1), "ancestry": ancestry_words(v) if say_.human_skin(v) else "does not show"}
    if kind := say_.being(v):
        facts = {"being": kind} | facts
    if measure:
        m = ch.measure()
        facts["weight_kg"], facts["weight_lb"] = round(m["weight"]), round(m["weight"] * 2.2046)
        facts["measurements_cm"] = {k: x for k, x in m.items() if k not in ("height", "weight")}
    auto = lambda k: _chosen(ch, k) if v[k] == "auto" else _label(k, v[k])
    facts["skin"] = auto("skin.tone") if not v.get("skin.color") else registry.color_name(v["skin.color"])
    facts["eyes"] = auto("eyes.color")
    dyed = v.get("hair.dye", 0) > .05
    facts["hair"] = {"style": auto("hair.style"), "colour": registry.color_name(v["hair.dye_color"]) + " (dyed)" if dyed and v["hair.dye"] > .6 else auto("hair.color") + (f", partly dyed {registry.color_name(v['hair.dye_color'])}" if dyed else "")}
    if ch.sex > .5 or v["beard.style"] not in ("auto", "none"):
        facts["beard"] = auto("beard.style")
    if v["hair.wetness"] > .25:
        facts["hair"]["state"] = "wet"
    if special := say_.special(v):
        facts["special"] = special
    face, m = say_.makeup(ch)
    if face:
        facts["makeup"] = ", ".join(face)
    if x := say_.paint(m):
        facts["face_paint"] = x
    if x := say_.nails(v):
        facts["nails"] = x
    facts["wearing"] = worn(ch)
    if x := say_.clothes(v):
        facts["clothes_are"] = x
    if v["fantasy.bones"] != "none":  # nothing of a living body is left
        for k in ("skin", "eyes", "hair", "beard", "makeup", "nails"):
            facts.pop(k, None)
    marks = [registry.params()[k].label for k in v if k.split(".")[0] in ("scar", "bruise", "blood") and k not in ("blood.dry", "bruise.age") and v[k]]
    for i in (1, 2, 3, 4):
        if v.get(f"tattoo{i}.design", "none") != "none":
            marks.append(f"tattoo: {_label(f'tattoo{i}.design', v[f'tattoo{i}.design'])}, {_label(f'tattoo{i}.place', v[f'tattoo{i}.place']).lower()}")
    if marks := marks + say_.skin(v):
        facts["marks"] = marks
    facts["pose"], facts["mood"] = _label("pose.name", v["pose.name"]), _label("expression.mood", v["expression.mood"])
    clothes = [w["label"] for w in facts["wearing"] if not w["slot"].startswith("underwear")]
    from_ = "" if "nothing" in facts["ancestry"] or facts["ancestry"] == "does not show" else f", {facts['ancestry']} ancestry"
    who = "robot" if kind == "robot" else f"{kind} {sex}".strip() + f" of {facts['age']}"
    say = f"{ch.name}: {who}, {round(h)} cm" + (f", {facts['weight_kg']} kg" if measure else "") + f"{from_}, wearing " + (", ".join(clothes) if clothes else "underwear only")
    return {"name": ch.name, "seed": ch.seed, "summary": say, "facts": facts, "changed": registry.compact(v), "notes": [dict(n) for n in ch.notes]}


# ---------------------------------------------------------------- finding things
def find(query="", kind="controls", limit=20, **filters) -> list:
    """Search controls, clothes, outfits, hairstyles, beards, brows, lashes, makeup, facepaint, tattoos, poses, moods, presets, motions, eyes,
    hair_colors, skin_tones, fabrics, patterns ... or kind="all". Every hit has "id", "label" and "set": the control and value that use it.

    filters: slot="jacket" (clothes), section="Face" (controls), tag="short", sex="female"."""
    from . import words

    return words.find(query, kind, limit, **filters)


def kinds() -> dict:
    """Everything `find` can search: kind -> number of entries."""
    from . import words

    return {k: len(words.entries(k)) for k in words.KINDS}


def control(id) -> dict:
    """Everything about one control: range, meaning, and for a choice every option with label, tags and picture."""
    from . import words

    P = registry.params()
    pid = registry.locate(id)
    if pid is None:
        near = [h["id"] for h in registry.search(id, 4)]
        raise HumanoidError(f"There is no control called '{id}'." + (f" Closest: {', '.join(near)}." if near else "") + " Use find(\"what you want to change\").")
    p = P[pid]
    d = p.describe()
    if p.kind in ("slider", "int"):
        w = registry.WORDS.get(pid)
        d["accepts"] = f"a number from {p.min:g} to {p.max:g}" + (f", or a word: {', '.join(w)}" if w else ", or words such as 'very ...', 'slightly ...' with the words in plus/minus")
    if p.kind == "color":
        d["accepts"] = "'#rrggbb' or a colour name such as red, navy, cream" + ("; empty = automatic" if p.default == "" else "")
    if p.choices:
        d["options"] = [{"id": c[0], "label": c[1]} | ({"tags": list(c[2])} if len(c) > 2 and c[2] else {}) | ({"picture": t} if (t := words.thumbnail(pid, c[0])) else {}) for c in p.choices]
        d.pop("choices", None)
    d["example"] = {"params": {pid: words.example(p)}}
    head = pid.split(".")[0]
    d["related"] = [k for k in P if k.split(".")[0] == head and k != pid][:12]
    return d


# ---------------------------------------------------------------- people (hm/people.py)
def _people():
    try:
        from . import people
    except ModuleNotFoundError as e:
        if e.name == "hm.people":
            raise HumanoidError("Random people, families and crowds need hm/people.py, which is not installed here. Create characters with create() instead: every new seed is a new face.") from None
        raise
    return people


def randomize(seed=None, like=None, **wishes) -> dict:
    """A believable random person as a spec. `like`: words, a spec or a Character to stay close to. wishes: anything `create` understands."""
    return _own(_people().randomize(seed=seed, like=like, **wishes))


def mix(a, b, amount=.5) -> dict:
    """A person between two others: 0 is a, 1 is b."""
    return _own(_people().mix(_spec(a), _spec(b), amount))


def child(mother, father, seed=0) -> dict:
    """An adult child of two people."""
    return _own(_people().child(_spec(mother), _spec(father), seed))


def crowd(n, theme=None, seed=0, **wishes) -> list:
    """n different people who fit a theme: a place, a time or both, for example "medieval village", "street market in 1890", "army 1965".
    wishes: true for all of them, for example sex="female", or era="1890" for a theme that names only the place."""
    if isinstance(n, str) and not isinstance(theme, str):  # crowd("football team", 11), crowd("6 punks at a concert")
        n, theme = theme, n
    P = _people()
    if isinstance(theme, str) and (cast := _cast(theme)):  # "a wedding: bride, groom, two bridesmaids in green velvet, a priest"
        out = []
        for i, (label, text) in enumerate(cast[:60]):
            ch = create({"name": label, "description": text, "seed": (abs(int(seed or 0)) * 7919 + i * 101 + 1) % 2**31}, **wishes)
            out.append(_own({"name": label, "seed": ch.seed, "params": registry.compact(ch.values)}))
        return out
    if isinstance(theme, str) and not any(registry.locate(w) == "identity.sex" for w in wishes) and (mix := _sexes(theme)):  # "mercenaries, one woman"; "3 women and 2 men in office clothes"
        total, rest, parts = mix
        n, out = int(total or n or _how_many(rest)[0] or 8), []
        for j, (k, sex) in enumerate(parts):
            k = n - len(out) if k is None else min(k, n - len(out))
            out += crowd(k, rest or None, abs(int(seed or 0)) + j * 13, sex=sex, **wishes) if k > 0 else []
        return out
    if isinstance(theme, str):
        k, theme = _how_many(theme) if re.match(r"\s*\w", theme) else (None, theme)
        n, one = n or k or 8, _singular(theme)
        if not {"species", "race", "like"} & set(wishes):  # "zombies in office clothes": the office alone would be everybody but them
            from . import words

            try:
                read = words.describe_to_spec(one)["params"]
            except (ValueError, KeyError, HumanoidError):  # "qwertyuiop": read_theme() says what there is
                read = {}
            kind = read.get("species")
            if read.get("clothes") and re.search(r"(?i)\b(?:in|wearing)\b", theme):  # "orcs in chain mail", "waiters in white jackets": these clothes, not those of the place
                try:
                    return alike(n, one, seed, **{k: v for k, v in wishes.items() if k != "era"})
                except HumanoidError:
                    pass
            if isinstance(kind, str) and re.search(r"(?i)\b(?:in|wearing)\b", theme):  # their clothes, and the being in them
                try:
                    P.read_theme(theme, wishes.get("era"))
                except (ValueError, KeyError):
                    pass
                else:
                    out = []
                    for s in P.crowd(n, theme, seed, **wishes):
                        p = {k: v for k, v in s["params"].items() if k.split(".")[0] not in ("skin", "eyes", "marks", "expression", "makeup", "traits")}
                        out.append(_own({"name": s["name"], "seed": s["seed"], "params": registry.compact(create({"name": s["name"], "seed": s["seed"], "params": p | {"species": kind}}).values)}))
                    return out
            wishes = wishes | ({"species": kind} if isinstance(kind, str) else {})
        try:
            P.read_theme(theme, wishes.get("era"))
        except (ValueError, KeyError) as e:
            if re.search(r"(?i)\b(?:in|with|wearing|of|who)\b", theme) and re.search(r"[a-z]{3}", theme):  # "mercenaries in blackened steel armour": no place, but a kind of people
                try:
                    return alike(n, one, seed, **{k: v for k, v in wishes.items() if k not in ("species", "era")})
                except HumanoidError:
                    pass
            raise HumanoidError(str(e).strip("'\"")) from e
    try:
        return [_own(s) for s in P.crowd(n or 8, theme, seed, **wishes)]
    except (ValueError, KeyError) as e:
        raise HumanoidError(str(e).strip("'\"")) from e


_COUNT = {"one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12, "a dozen": 12, "fifteen": 15, "twenty": 20, "a couple of": 2, "a pair of": 2, "a few": 4, "several": 5, "some": 5}
_NUMBER = r"(\d{1,3}|" + "|".join(sorted(_COUNT, key=len, reverse=True)) + r")"


def _sexes(theme):
    """"mercenaries in black, one woman" -> (None, "mercenaries in black", [(1, "female"), (None, "male")]); "3 women and 2 men at a bar" -> (5, "at a bar", ...)"""
    who = r"(wom[ae]n|m[ae]n|females?|males?)\b"

    def sex(w):
        return "female" if w[0] in "wWfF" else "male"

    def count(w):
        return int(w) if w.isdigit() else _COUNT[w.lower()]
    if m := re.match(rf"(?i)\s*{_NUMBER} {who} *(?:and|,|\+|&) *{_NUMBER} {who}[ ,:]*", theme):
        return count(m[1]) + count(m[3]), theme[m.end():].strip(), [(count(m[1]), sex(m[2])), (count(m[3]), sex(m[4]))]
    if m := re.search(rf"(?i)[ ,;(]+(?:(?:with|including|and|only|of which|among them) )*{_NUMBER}(?: of (?:them|whom))?(?: is| are)?(?: an?)? {who}\)?(?=\s*(?:$|[,.;)]))", theme):
        return None, (theme[:m.start()] + theme[m.end():]).strip(), [(count(m[1]), sex(m[2])), (None, "male" if sex(m[2]) == "female" else "female")]
    return None


def _how_many(text):
    """"6 punks at a concert" -> (6, "punks at a concert"); "a wedding party of 5" -> (5, "a wedding party"); no number: (None, text)"""
    for rx in (rf"(?i)^\s*{_NUMBER}\s+(?!years?\b|cm\b|kg\b|-)(?=[a-z])", rf"(?i)\s+of {_NUMBER}\b(?! years?)"):
        if m := re.search(rx, text):
            k = m[1].lower()
            return int(k) if k.isdigit() else _COUNT[k], (text[:m.start()] + (" " if m.start() else "") + text[m.end():]).strip()
    return None, text


def _singular(text):
    """"zombies in office clothes" -> "zombie in office clothes": the first word that stands for many"""
    odd = {"men": "man", "women": "woman", "policemen": "policeman", "people": "person", "elves": "elf", "dwarves": "dwarf", "thieves": "thief", "wolves": "wolf", "firemen": "fireman", "fishermen": "fisherman", "witches": "witch", "coaches": "coach", "boxers": "boxer"}

    def one(m):
        w = m[0].lower()
        return odd.get(w) or (w[:-3] + "y" if w.endswith("ies") and w not in ("zombies", "hippies", "junkies", "groupies", "rookies", "yuppies", "cowgirlies") else w[:-1])
    return re.sub(rf"(?i)\b(?:{'|'.join(odd)}|[a-z]{{3,}}(?<!s)(?<!u)s)\b(?! of\b)", one, re.sub(r"(?i)^\s*(?:the|all|some|many|different|various) ", "", text), count=1)


def _cast(text):
    """"a wedding: bride, groom, two bridesmaids in green velvet, a priest" -> [("Bride", "bride"), ..., ("Bridesmaid 2", "bridesmaid in green velvet"), ...], or None"""
    from . import roles

    _, colon, tail = str(text).partition(":")
    if not colon or tail.count(",") + tail.count(";") + len(re.findall(r"\band\b", tail)) < 1:
        return None
    items = []
    for p in re.split(r"\s*[;,]\s*(?:and\s+)?|\s+and\s+(?=(?:an?|the|one|two|three|four|five|six|\d+)\s)", tail.strip(" .")):
        k, one = _how_many(re.sub(r"(?i)^(?:an?|the|one|his|her|their) ", "", p.strip()))
        one = _singular(one) if k else one
        who = roles.find(one)[0]
        if who.role or re.match(r"(?i)(?:[a-z-]+ ){0,3}(?:man|woman|girl|boy|guy|lady|person|father|mother|son|daughter|friend|twin|elf|dwarf|orc|robot|zombie)\b", one):
            items.append([k or 1, one, who.name or one.split()[0]])
        elif items and p.strip():  # "a knight, in black armour"
            items[-1][1] += ", " + p.strip()
    if len(items) < 2:
        return None
    return [(f"{name.title()} {i + 1}" if k > 1 else name.title(), one) for k, one, name in items for i in range(k)]


def alike(n, like, seed=None, **wishes) -> list:
    """n different people of one kind, all dressed the same: like="castle guard, chain mail, red tabard", or a spec or Character. For troops, staff, gangs."""
    import secrets

    from . import words

    P = _people()
    seed = secrets.randbelow(2**30) if seed is None else abs(int(seed))
    clothes, out, worn, names = set(P._in("outfit")), [], {}, set()
    for i in range(int(n)):
        s = seed * 7919 + i * 101
        if isinstance(like, str):
            d = words.describe_to_spec(like, seed=s % 2**31)
            p = {k: v for k, v in d["params"].items() if k != "identity.sex" or not any(registry.locate(w) == "identity.sex" for w in wishes)}
            ch = create({"name": "x", "seed": s % 2**31, "params": p | wishes})
            v = dict(ch.values)
            spec = {"params": registry.compact(v), "seed": s % 2**31}
        else:
            spec = randomize(s % 2**31, like=like, **wishes)
            v = registry.resolve(spec)[0]
            if not worn:
                worn = {0: (w := registry.resolve(_spec(like))[0]), 1: w}
        if isinstance(like, str) and "body.height" not in spec["params"]:
            spec["params"]["body.height"] = round(ch.height_cm + 6 * float(P.np.random.default_rng([s, 78]).normal()), 1)
        base = worn.setdefault(int(v["identity.sex"] > .5), v)
        spec["params"] = {k: x for k, x in spec["params"].items() if k not in clothes} | {k: x for k, x in registry.compact(base).items() if k in clothes}
        r, name = P.np.random.default_rng([s, 77]), None
        while not name or name in names:
            name = P.name_for(r, v)
        names.add(name)
        out.append(_own(spec | {"name": name}))
    return out


def _own(spec):
    """Mark a spec as made by this program: its values are final and nothing gets switched on for them (hm/needs.py)."""
    return {"humanoid": 1} | spec if isinstance(spec, dict) else spec


def _unwrapped(d):
    """{"character": {"name": "Zed", ...}} -> what is inside; {"character_name": "Vex"} -> a name"""
    if "name" not in d and (k := next((k for k in ("character_name", "characterName", "npc_name", "npcName", "full_name", "fullName", "display_name", "displayName") if isinstance(d.get(k), str)), None)):
        d = {"name": d[k]} | {a: b for a, b in d.items() if a != k}
    if len(d) == 1:
        k, v = next(iter(d.items()))
        if isinstance(v, list) and v and all(isinstance(x, (dict, str)) for x in v) and str(k).strip().lower() in ("characters", "npcs", "people", "persons", "humanoids", "humans", "cast", "crowd", "party", "enemies", "actors", "crew", "team"):
            if len(v) == 1 and isinstance(v[0], dict):
                return v[0]
            raise HumanoidError(f"This is a list of {len(v)}: one call makes one person. Call create once for each of them, or random_humanoids(count, \"theme\") for a group.")
        if isinstance(v, dict) and str(k).strip().lower() in ("character", "npc", "person", "humanoid", "human", "actor", "protagonist", "player", "avatar", "enemy", "subject", "character_sheet", "charactersheet", "data", "spec"):
            return v
    return d


def _spec(x):
    return x.spec() if hasattr(x, "spec") else create(x).spec()


# ---------------------------------------------------------------- pictures
def shot(view, size=(900, 1100), light="studio", samples=64, **more) -> dict:
    """'portrait', 'portrait:25' (25 degrees to the character's left), 'closeup:-15:10' (and 10 up) or 'portrait:side' -> a camera."""
    q = str(view).strip().lower().replace(" ", "_").split(":")
    words_ = {"body": "full", "full_body": "full", "fullbody": "full", "whole": "full", "bust": "portrait", "headshot": "portrait", "close_up": "closeup", "close-up": "closeup", "half_body": "upper_body", "torso": "upper_body", "hand": "hands", "foot": "feet", "shoes": "feet", "lips": "mouth", "macro": "cheek", "skin": "cheek"}
    name = words_.get(q[0], q[0])
    if name in ANGLES:  # just "side"
        q, name = ["full", name], "full"
    if name not in VIEWS:
        raise HumanoidError(f"There is no view '{q[0]}'. Views: {', '.join(VIEWS)}. Turn the camera with an angle: 'portrait:35', 'full:back'.")
    d = {"view": name, "size": tuple(size), "light": light, "samples": samples} | more
    try:
        if len(q) > 1 and q[1]:
            d["azimuth"] = float(ANGLES[q[1]] if q[1] in ANGLES else q[1])
        if len(q) > 2 and q[2]:
            d["elevation"] = float(q[2])
    except ValueError:
        raise HumanoidError(f"'{view}': after the colon comes an angle in degrees or one of {', '.join(ANGLES)}.") from None
    return d


def cells(images, columns=None):
    """Pictures with a transparent background in cells of the same size without gaps, as games cut them: (picture, {"cell": [w, h], "columns": c, "rows": r, "frames": n})"""
    from PIL import Image

    n, (w, h) = len(images), images[0].size
    c = columns or next((c for c in range(min(n, 8), 2, -1) if n % c == 0), min(n, 8))
    r = -(-n // c)
    out = Image.new("RGBA", (c * w, r * h))
    for i, im in enumerate(images):
        out.paste(im.convert("RGBA"), (i % c * w, i // c * h))
    return out, {"cell": [w, h], "columns": c, "rows": r, "frames": n}


def sheet(images, width=None, gap=6, labels=None):
    """Pictures side by side (rows of at most 4), all with the same height. `labels`: a line of text for each."""
    from PIL import Image

    h = min(i.height for i in images)
    ims = [i.convert("RGB").resize((max(1, round(i.width * h / i.height)), h), Image.LANCZOS) if i.height != h else i.convert("RGB") for i in images]
    if labels:
        from PIL import ImageDraw, ImageFont

        font = ImageFont.load_default(max(12, h // 42))
        for im, t in zip(ims, labels):
            d, at = ImageDraw.Draw(im), (h // 60, h // 70)
            while t and d.textlength(t, font=font) > im.width - 2 * at[0]:
                t = t[:-2]
            d.text(at, t, font=font, fill=(245, 245, 245), stroke_width=2, stroke_fill=(25, 25, 27))
    per = len(ims) if len(ims) <= 4 else 4 if len(ims) > 6 else 3
    rows = [ims[i:i + per] for i in range(0, len(ims), per)]
    W = max(sum(i.width for i in r) + gap * (len(r) - 1) for r in rows)
    out = Image.new("RGB", (W, h * len(rows) + gap * (len(rows) - 1)), (28, 29, 31))
    for y, r in enumerate(rows):
        x = 0
        for i in r:
            out.paste(i, (x, y * (h + gap)))
            x += i.width + gap
    if width and out.width > width:
        out = out.resize((width, round(out.height * width / out.width)), Image.LANCZOS)
    return out


def blender_ready():
    from . import render

    return bool(render.find_blender())


def picture(ch, out, views=("portrait",), tier=1, light="studio", size=(900, 1100), samples=64, engine="blender", progress=None, labels=False, transparent=False, **opts) -> dict:
    """Take pictures of a character and save them as one contact sheet (JPEG or PNG, by the ending of `out`).

    transparent: a PNG without a background, for portraits in dialogue boxes, icons and sprites; several views stand in cells of the same size.
    engine: "blender" = path traced, as good as it gets, half a minute and more; "quick" = drawn on the processor in a few seconds, tiers 2-5.
    opts go to Character.scene, for example texture_size=8192 for macro shots or features=("hair",)."""
    from PIL import Image

    t0 = time.perf_counter()
    tier = _tier(tier)
    if isinstance(ch, (str, dict, pathlib.Path)) or ch is None:
        ch = create(ch)
    views = opts.pop("view", None) or views  # picture(ch, out, view="full") says the same as views=["full"]
    views = [v for v in ([views] if isinstance(views, (str, dict)) else list(views)) if v] or ["portrait"]
    lights = [light] if isinstance(light, str) else list(light)
    for l in lights:
        if l not in LIGHTS:
            raise HumanoidError(f"There is no light '{l}'. Lights: {', '.join(LIGHTS)}.")
    shots = [dict(shot(v, size, lights[min(i, len(lights) - 1)], samples) if not isinstance(v, dict) else {"size": tuple(size), "light": lights[0], "samples": samples} | v) for i, v in enumerate(views)]
    say = progress or (lambda f, text: None)
    warn = []
    if transparent:
        shots = [s | {"transparent": True} for s in shots]
    if engine not in ("blender", "quick"):
        raise HumanoidError("engine is 'blender' (path traced) or 'quick' (seconds, no Blender needed).")
    if engine == "blender" and not blender_ready():
        engine = "quick"
        warn.append("Blender was not found, so this is a quick preview. Install Blender 5.1 or newer (or set HM_BLENDER) for real pictures.")
    if engine == "quick" and tier == 1:
        tier = 2
        warn.append("Quick previews use tier 2: the strands and lens eyes of tier 1 need Blender.")
    feats, tall = opts.pop("features", None), opts.pop("as_tall_as", 0)
    kw = dict(opts)
    if tier == 1 and "texture_size" not in kw and not any(s["view"] in ("cheek", "mouth", "eye", "eyes", "nose", "ear", "hands", "feet") for s in shots):
        kw["texture_size"] = 4096  # as good at this distance, a quarter of the memory
    if engine == "quick" and "texture_size" not in kw and tier < 4:
        kw["texture_size"] = 1024 if tier == 3 and all(s["view"] in FAR and s["size"][1] <= 1100 for s in shots) else 2048  # nobody sees more than that in these pictures
    if engine == "quick" and tier == 2 and "body_texture" not in kw and all(s["view"] in NEAR for s in shots):  # only the collar of the clothes is in such a picture
        far = {"face", "head", "closeup", "ear"} & {s["view"] for s in shots}
        kw |= {"body_texture": 1024 if far else 256, "cloth_scale": .5 if far else .125}
        feats = feats or ("skin", "eyes", "mouth", "fantasy", "outfit", "hair")
    say(.05, f"building tier {tier}")
    sc = _built(ch, tier, feats, kw) if engine == "quick" else _headroom(ch.scene(tier, **({"features": tuple(feats)} if feats else {}), **kw))
    tall = max(tall, sc.meta.get("top", 0) - .03)  # raised arms and weapons belong into the picture of the whole person
    if tall and "low" not in sc.anchors:  # next to others: one scale for all, so that one sees who is taller
        from . import quick

        top = np.asarray(sc.anchors["head_top"], float)
        for s in shots:
            if s["view"] == "full" and not {"target", "height_m"} & s.keys() and tall > top[1]:
                _, at, _, high = quick.camera({k: np.asarray(v, float) for k, v in sc.anchors.items()} | {"head_top": np.array([top[0], tall, top[2]])}, s)
                s |= {"target": [float(x) for x in at], "height_m": float(high)}
    crown = sc.meta.get("crown")
    if crown and sc.tier != 5 and any(s["view"] in ("portrait", "head", "hair") for s in shots):  # horns, a crown, a pointed hat: the frame grows by what stands on the head, not by its share of the whole portrait
        from . import quick

        A = {k: np.asarray(v, float) for k, v in sc.anchors.items()}
        more = float(A["head_top"][1] - crown[1])
        for s in shots:
            if s["view"] in ("portrait", "head", "hair") and not {"target", "height_m", "zoom", "shift"} & s.keys():
                _, at, _, high = quick.camera(A | {"head_top": np.array(crown)}, s)
                s |= {"target": [float(at[0]), float(at[1] + .46 * more), float(at[2])], "height_m": float(high + more)}
    t1 = time.perf_counter()
    p = pathlib.Path(out).expanduser()
    if not p.suffix:
        p = p / f"{file_name(ch.name)}.jpg"
    if transparent and p.suffix.lower() not in (".png", ".webp"):
        p = p.with_suffix(".png")  # a JPEG has no transparency
    p.parent.mkdir(parents=True, exist_ok=True)
    if engine == "quick":
        from . import quick

        say(.6, "drawing")
        ims = [Image.fromarray(quick.draw(sc, s)) for s in shots]
    else:
        from . import render

        tmp = pathlib.Path(render.temp_folder("look"))
        try:
            say(.5, "rendering in Blender")
            render.render_scene(sc, [dict(s, out=str(tmp / f"{i}.png")) for i, s in enumerate(shots)])
            ims = []
            for i in range(len(shots)):
                with Image.open(tmp / f"{i}.png") as im:
                    ims.append(im.convert("RGBA" if transparent else "RGB"))
        finally:
            render.drop(tmp)
    names = [str(v) if not isinstance(v, dict) else str(v.get("view")) for v in views]
    grid = {}
    if transparent and len(ims) > 1:
        im, grid = cells(ims)
    else:
        im = ims[0] if len(ims) == 1 else sheet(ims, labels=names if labels else None)
    im.save(p, **({"quality": 93, "subsampling": 0} if p.suffix.lower() in (".jpg", ".jpeg") else {}))
    say(1, "done")
    return {"file": str(p), "size": list(im.size), "views": [str(v) if not isinstance(v, dict) else v.get("view") for v in views], "engine": engine, "tier": tier, "tier_name": TIERS[tier], "light": light, "triangles": sc.triangles(),
            "hairs": int(sum(len(s.P) for s in sc.strands)), "seconds": {"build": round(t1 - t0, 1), "total": round(time.perf_counter() - t0, 1)}, "warnings": warn} | ({"sprites": grid} if grid else {})


FAR = ("full", "upper_body", "portrait", "legs", "hair")
NEAR = ("head", "face", "closeup", "eyes", "eye", "mouth", "nose", "cheek", "ear")
_scenes = []  # the last two people that were built for a picture: another view of them only has to be drawn


def _headroom(sc):
    """Tall hats, the big heads of low poly figures and raised arms belong into the picture of the whole person: the frame ends above them."""
    a, h = sc.anchors, sc.anchors["head_top"]
    P = [m.V for m in (sc.posed() if sc.pose is not None else sc).meshes if len(m.V)]  # as they stand, sit or kneel: in the rest pose the head of somebody who sits is far too high
    sc.meta["top"] = max((float(V[:, 1].max()) for V in P), default=0.0)
    near = [V[np.hypot(V[:, 0] - h[0], V[:, 2] - h[2]) < (.3 if sc.tier == 5 else .2)] for V in P]  # the hat, not the raised arms
    top = max((float(V[:, 1].max()) for V in near if len(V)), default=0.0)
    if top > h[1] + .05:
        sc.meta["crown"] = [float(x) for x in h]  # the head without the horns: picture() keeps the face of a portrait as big as it can
        sc.anchors = a | {"head_top": np.array([h[0], top - .03, h[2]])}
    return sc


def _built(ch, tier, feats, kw):
    key = json.dumps([tier, feats, kw, ch.name, ch.seed, ch.values], sort_keys=True, default=str)
    for x in list(_scenes):
        if x[0] == key:
            _scenes.remove(x)
            _scenes.append(x)
            return x[1]
    del _scenes[:-1]
    sc = _headroom(ch.scene(tier, **({"features": tuple(feats)} if feats else {}), **kw))
    _scenes.append((key, sc))
    return sc


def lineup(people, out, view="portrait:15", labels=None, tier=3, light="studio", size=None, engine="quick", progress=None, **opts) -> dict:
    """Several people, or several versions of one, in one picture: every one from the same side, with a line of text. For choosing."""
    from PIL import Image

    people = [create(p) if isinstance(p, (str, dict, pathlib.Path)) else p for p in people]
    n = len(people)
    size = tuple(size) if size else (560, 700) if n <= 2 else (460, 575) if n <= 6 else (360, 450)
    if shot(view)["view"] == "full" and len({p.name for p in people}) > 1:  # who is taller must be seen
        opts = {"as_tall_as": max(p.height_cm / 100 + (.16 if p.values["hat.item"] not in ("none", "auto") else .05) for p in people)} | opts
    say, tmp, ims, tri = progress or (lambda f, t: None), pathlib.Path(tempfile.mkdtemp(prefix="hm_lineup_")), [], []
    try:
        if engine == "quick" and _tier(tier) > 1 and n > 2:
            from . import crew

            rs = crew.pictures([{"who": p, "out": tmp / f"{i}.png", "views": [view], "tier": tier, "light": light, "size": list(size), "opts": opts} for i, p in enumerate(people)], say)
        else:
            rs = [picture(p, tmp / f"{i}.png", views=(view,), tier=tier, light=light, size=size, engine=engine, progress=lambda f, t, i=i, p=p: say((i + f * .98) / n, f"{p.name} ({i + 1} of {n}): {t}"), **opts) for i, p in enumerate(people)]
        for r in rs:
            tri.append(r["triangles"])
            with Image.open(r["file"]) as im:
                ims.append(im.convert("RGB"))
    finally:
        import shutil

        shutil.rmtree(tmp, ignore_errors=True)
    im = sheet(ims, labels=labels or [p.name for p in people])
    f = pathlib.Path(out).expanduser()
    f.parent.mkdir(parents=True, exist_ok=True)
    im.save(f, **({"quality": 92} if f.suffix.lower() in (".jpg", ".jpeg") else {}))
    say(1, "done")
    return {"file": str(f), "size": list(im.size), "people": [p.name for p in people], "triangles": tri, "tier": tier, "engine": engine}


def sprites(ch, motions=("idle", "walk", "run", "jump", "attack", "hurt", "death"), out=None, **more) -> dict:
    """One sprite sheet with several movements of one person for a 2D game: one scale, the feet on one line, cells of one size, a .json with all the numbers beside it. See hm/sprites.py, sheet()."""
    from . import sprites as s

    ch = create(ch) if isinstance(ch, (str, dict, pathlib.Path)) or ch is None else ch
    try:
        r = s.sheet(ch, motions, out, **more)
        r.pop("clips")
        return r
    except HumanoidError:
        raise
    except ValueError as e:  # no such movement
        raise HumanoidError(str(e)) from None


def versions(ch, changes, out=None, **more) -> dict:
    """One person in several moods, poses or outfits, one picture for each with the very same camera: dialogue portraits. versions(ch, ["neutral", "happy", {"label": "gala", "clothes": "red gown"}], folder)"""
    from . import sprites as s

    return s.same_frame(create(ch) if isinstance(ch, (str, dict, pathlib.Path)) or ch is None else ch, changes, out, **more)


def together(people, out=None, **more) -> dict:
    """Several people standing together in one picture, each as tall as they are: a family photo, a crew. together([anna, ben], "both.png", transparent=True)"""
    from . import sprites as s

    return s.group(people, out, **more)


def _figure(ch):
    """The low-poly figure of a character: its own proportions, so its own joints."""
    from .stylized import little

    return little(ch)


def film(ch, motion=None, out=None, says=None, mood=None, view=None, tier=3, light="studio", size=None, frames=8, progress=None, transparent=False, **opts) -> dict:
    """Watch an animation on this character, with clothes, hair and face: a film (.mp4 .webm .webp .gif), or `frames` moments side by side when `out` ends in .jpg or .png.

    motion: a clip, loosely named ("walk", "sword attack"; list: find(kind="motions")). says: words to speak meanwhile ("Hello there!"). mood: "happy", "angry" ...
    out: one file or several, for example ["walk.mp4", "walk.jpg"]. No Blender needed. opts go to Character.scene.
    transparent: a sprite sheet: the moments without a background in cells of the same size (.png), up to 64 of them; .webm and .webp become films without a background."""
    from PIL import Image

    from .motion import show

    t0 = time.perf_counter()
    if isinstance(ch, (str, dict, pathlib.Path)) or ch is None:
        ch = create(ch)
    tier = max(_tier(tier), 2)
    if light not in LIGHTS:
        raise HumanoidError(f"There is no light '{light}'. Lights: {', '.join(LIGHTS)}.")
    many = isinstance(motion, (list, tuple, dict)) or bool(re.search(r"[,;|]", str(motion or "")))
    if transparent and not says and (many or not view or shot(view)["view"] == "full") and isinstance(out, (str, pathlib.Path)) and pathlib.Path(out).suffix.lower() in (".png", ".jpg", ".jpeg"):  # a sprite sheet: the feet on one line, one scale
        from . import sprites as s

        try:
            r = s.sheet(ch, motion or "idle", pathlib.Path(out).with_suffix(".png"), view=view or "full:right", size=size, moments=None if many and frames == 8 else frames, tier=tier, light=light, mood=mood, progress=progress, **opts)
        except ValueError as e:
            raise HumanoidError(str(e)) from None
        p = r["clips"][0]
        return {"file": r["file"], "files": [r["file"]], "data": r["data"], "motion": p.name, "label": p.label, "seconds": round(p.seconds, 2), "loop": p.loop, "speed": p.speed, "events": p.events, "pictures": r["sprites"]["frames"], "tier": tier, "tier_name": TIERS[tier], "triangles": r["triangles"], "took": r["took"],
                "warnings": r["notes"], "sprites": r["sprites"]}
    if many:
        raise HumanoidError("One film shows one movement. Several of them fit into one sprite sheet: transparent=True and a .png, or api.sprites(ch, \"walk, run, jump\").")
    d = shot(view or ("portrait:20" if says and not motion else "full:30"), size or (540, 720), light) | ({"transparent": True} if transparent else {})
    say = progress or (lambda f, text: None)
    say(.05, f"building tier {tier}")
    if d["view"] in FAR:
        opts.setdefault("texture_size", 1024)
    sc = ch.scene(tier, posed=False, **opts)
    say(.35, "moving")
    try:
        p = show.play(_figure(ch) if tier == 5 else ch, sc, motion, says, mood)
    except ValueError as e:
        raise HumanoidError(str(e)) from None
    base = f"{file_name(ch.name)}_{p.name}{'_speaks' if says else ''}"
    files = []
    for f in [out] if out is None or isinstance(out, (str, pathlib.Path)) else list(out):
        f = pathlib.Path(f).expanduser() if f else home() / "pictures" / f"{base}.mp4"
        f = f if f.suffix else f / f"{base}.mp4"
        if transparent and f.suffix.lower() in (".jpg", ".jpeg", ".mp4", ".mov", ".gif"):  # these have no transparency
            f = f.with_suffix(".png" if f.suffix.lower() in (".jpg", ".jpeg") else ".webm")
        if f.suffix.lower() not in show.FILMS + (".jpg", ".jpeg", ".png"):
            raise HumanoidError(f"A film ends in {' '.join(show.FILMS)}, a row of moments in .jpg or .png, not in '{f.suffix}'.")
        files.append(f)
    warn, moving = [], any(f.suffix.lower() in show.FILMS for f in files)
    n, grid = max(2, min(int(frames), 64 if transparent else 24)), {}
    moments = [int(round(x)) for x in np.linspace(0, len(p) if p.loop else len(p) - 1, n, endpoint=not p.loop)]
    step = 2 if len(p) > 75 else 1  # 15 pictures a second are enough to judge a long one
    ks = list(range(0, len(p), step)) if moving else moments
    ims = list(show.pictures(sc, p, d, d["size"], ks, light=light, limit=1024 if d["view"] in FAR else 2048, progress=lambda x: say(.4 + .55 * x, "drawing")))
    done = []
    for f in files:
        if f.suffix.lower() in show.FILMS:
            g = show.write(ims, f, p.fps / step, max(1, math.ceil(3 / max(p.seconds, .1))) if p.loop else 1)
            if g != f:
                warn.append(f"ffmpeg was not found, so this is {g.suffix} instead of {f.suffix}.")
        else:
            at = [min(k // step, len(ims) - 1) for k in moments] if moving else range(n)
            f.parent.mkdir(parents=True, exist_ok=True)
            if transparent:
                im, grid = cells([Image.fromarray(ims[i]) for i in at])
                im.save(f)
                grid["frames_per_second"] = round(n / p.seconds if p.loop else (n - 1) / p.seconds, 2) if p.seconds > 0 else 1
            else:
                sheet([Image.fromarray(ims[i]) for i in at], labels=[f"{ks[i] / p.fps:.2f} s" for i in at]).save(f, **({"quality": 92} if f.suffix.lower() in (".jpg", ".jpeg") else {}))
            g = f
        done.append(str(g))
    say(1, "done")
    return {"file": done[0], "files": done, "motion": p.name, "label": p.label, "seconds": round(p.seconds, 2), "loop": p.loop, "speed": p.speed, "events": p.events, "pictures": len(ims), "tier": tier, "tier_name": TIERS[tier], "triangles": sc.triangles(), "took": round(time.perf_counter() - t0, 1), "warnings": warn} | ({"sprites": grid} if grid else {})


def _tier(t):
    names = {v: k for k, v in TIERS.items()} | {"cutscene": 1, "film": 1, "movie": 1, "hero": 2, "high": 2, "npc": 3, "semi realistic": 3, "semirealistic": 3, "vr": 4, "mobile": 4, "lowpoly": 5, "low-poly": 5, "stylized": 5, "stylised": 5}
    if isinstance(t, str) and not t.strip().isdigit():
        k = t.strip().lower().replace("_", " ")
        if k not in names:
            raise HumanoidError(f"There is no tier '{t}'. Tiers: " + ", ".join(f"{i} {n}" for i, n in TIERS.items()) + ".")
        return names[k]
    if int(t) not in TIERS:
        raise HumanoidError("Tiers go from 1 (cinematic) to 5 (low poly).")
    return int(t)


# ---------------------------------------------------------------- files for games
ENGINE_FORMATS = {None: ("glb",), "unity": ("fbx",), "unreal": ("fbx",), "godot": ("glb",), "vrm": ("vrm",), "three": ("glb",), "babylon": ("glb",), "roblox": ("fbx",), "blender": ("blend",)}
ENGINE_TIERS = {None: (2,), "unity": (2, 3, 4), "unreal": (2, 3, 4), "godot": (2, 3, 4), "vrm": (3,), "three": (3,), "babylon": (3,), "roblox": (4,), "blender": (1,)}
ENGINE_WORDS = {"unity3d": "unity", "ue": "unreal", "ue5": "unreal", "ue4": "unreal", "unreal engine": "unreal", "godot4": "godot", "threejs": "three", "three.js": "three", "web": "three", "babylonjs": "babylon", "babylon.js": "babylon", "vrchat": "unity", "": None, "none": None, "generic": None}


def export(ch, folder, engine=None, tiers=None, formats=None, progress=None, **options) -> dict:
    """Write game files. engine: unity unreal godot vrm three babylon roblox blender (sets bone names, rest pose and formats; everything can be overridden).

    tiers: 1-5, one file each (LODs). formats: glb vrm fbx blend abc usdz obj. More options: hm.export.HELP. Returns files, triangles, textures and warnings."""
    from . import export as ex

    if isinstance(ch, (str, dict, pathlib.Path)) or ch is None:
        ch = create(ch)
    e = engine.strip().lower() if isinstance(engine, str) else engine
    e = ENGINE_WORDS.get(e, e)
    if e not in ex.ENGINES:
        raise HumanoidError(f"There is no engine '{engine}'. Engines: {', '.join(k for k in ex.ENGINES if k)}. Leave it out for a plain glb.")
    warn = []
    tiers = tiers if tiers not in (None, (), []) else ENGINE_TIERS.get(e, (2,))
    tiers = tuple(_tier(t) for t in ([tiers] if isinstance(tiers, (int, str)) else tiers))
    formats = formats if formats not in (None, (), [], "") else ENGINE_FORMATS.get(e, ("glb",))
    formats = tuple(f.strip().lower().lstrip(".") for f in (re.split(r"[ ,]+", formats) if isinstance(formats, str) else formats))
    formats = tuple({"gltf": "glb", "alembic": "abc", "usd": "usdz"}.get(f, f) for f in formats)
    if any(f in ("fbx", "blend", "abc", *ex.OTHER) for f in formats) and not blender_ready():
        lost = [f for f in formats if f in ("fbx", "blend", "abc", *ex.OTHER)]
        formats = tuple(f for f in formats if f not in lost) or ("glb",)
        warn.append(f"{', '.join(lost)} needs Blender 5.1 or newer, which was not found. Wrote {', '.join(formats)} instead.")
    if folder in (None, ""):
        folder = home() / "exports" / file_name(ch.name)
    if progress:
        progress(.05, f"building tiers {', '.join(map(str, tiers))}")
    try:
        r = ex.export(ch, pathlib.Path(folder).expanduser(), tiers=tiers, formats=formats, engine=e, progress=progress, **options)
    except ValueError as err:
        raise HumanoidError(str(err)) from None
    r["folder"] = str(pathlib.Path(folder).expanduser().resolve())
    r["warnings"] = warn + list(r.get("warnings", ()))
    if progress:
        progress(1, "done")
    return r


def __getattr__(name):
    if name == "Character":
        from .character import Character

        return Character
    raise AttributeError(name)


__all__ = ["film", "lineup", "create", "change", "describe", "find", "control", "randomize", "mix", "child", "crowd", "picture", "export", "save", "saved", "read", "presets", "kinds", "worn", "HumanoidError", "VIEWS", "LIGHTS", "TIERS"]
_ = copy  # kept for callers that copy specs
