"""Who made what, under which licence: for the whole package and for one character.

    credits.everything()        every bundled thing made by somebody else, with title, author, licence and address
    credits.for_character(ch)   only what this character uses
    credits.text(entries)       the same as readable text; the exporter puts it next to the exported files

Everything here may be used in commercial games. CC-BY material asks for one thing: name the author, for example by putting
the text of `text(for_character(ch))` in the credits of the game. CC0 and self-made material asks for nothing.
"""
from __future__ import annotations

import functools
import json
import pathlib

DATA = pathlib.Path(__file__).resolve().parents[1] / "data"
APACHE = "https://www.apache.org/licenses/LICENSE-2.0"

BASE = [  # in every character
    dict(part="Body, head, teeth and their range of shapes", title="GNM v4.0", author="Google LLC", licence="Apache-2.0", url="https://github.com/google/GNM",
         changes="Joined into one mesh with new eyes, eyelids, texture layout, levels of detail, skin weights and sculpted controls"),
    dict(part="Muscle and age shapes of the body, base mesh that clothes are fitted from", title="MakeHuman base mesh and targets", author="The MakeHuman team", licence="CC0-1.0", url="https://github.com/makehumancommunity/makehuman",
         changes="Shape differences carried over to another mesh"),
    dict(part="Which body belongs to which height and weight", title="ANSUR II survey", author="US Army Natick Soldier Research, Development and Engineering Center", licence="Public release", url="https://www.openlab.psu.edu/ansur2/",
         changes="Only averages (regressions) of the measurements are used, no person's data is included"),
]
LIGHTS = [  # only in pictures rendered with this program
    ("brown_photostudio_02", "Brown Photostudio 02", "Sergej Majboroda"), ("ferndale_studio_12", "Ferndale Studio 12", "Dimitrios Savva, Greg Zaal"), ("forest_slope", "Forest Slope", "Andreas Mischok"),
    ("monochrome_studio_02", "Monochrome Studio 02", "Grzegorz Wronkowski"), ("overcast_soil_puresky", "Overcast Soil (Pure Sky)", "Jarod Guest, Sergej Majboroda"), ("shanghai_bund", "Shanghai Bund", "Greg Zaal"),
    ("spruit_sunrise", "Spruit Sunrise", "Greg Zaal"), ("studio_small_09", "Studio Small 09", "Sergej Majboroda"),
]
OWN = ("own work", "self-made", "humanoid maker")


def _entry(part, d):
    return dict(part=part, title=str(d.get("title") or ""), author=str(d.get("author") or ""), licence=str(d.get("licence") or d.get("license") or ""), url=str(d.get("url") or ""), changes=str(d.get("changes") or ""))


def own(e):
    return e["author"].lower() in ("humanoid maker", "") and not e["url"] or e["licence"].lower() in OWN or e["title"].lower() in OWN


def _item(i):
    from .outfit import library

    return _entry(f"Clothing: {i['label']}", i) if i else None


@functools.lru_cache(maxsize=1)
def _fabrics():
    from .outfit import fabric

    return {k: _entry(f"Fabric: {d.get('label', k)}", d["source"]) for k, d in fabric.table().items() if d.get("source")}


def _files():
    """Records that lie next to the data: data/<area>/SOURCES.json."""
    for p in sorted(DATA.glob("*/SOURCES.json")):
        if p.parent.name == "outfit":  # every garment carries its own record
            continue
        for d in json.loads(p.read_text("utf8")):
            yield p.parent.name, d


def everything():
    from .outfit import library

    out = list(BASE)
    out += [_entry(d.get("part") or f"{area.capitalize()}", d) for area, d in _files()]
    out += [_item(library.item(i).info) for i in library.catalogue()]
    out += list(_fabrics().values())
    out += [dict(part="Light for pictures", title=t, author=a, licence="CC0-1.0", url=f"https://polyhaven.com/a/{s}", changes="") for s, t, a in LIGHTS if any((DATA / "hdri").glob(s + "*"))]
    return [e for e in out if not own(e)]


def for_character(ch, tier=None, animations=()):
    """animations: ids of motion clips that go into the same file."""
    from .outfit import wear

    out, F = list(BASE), _fabrics()
    if animations:
        from . import motion

        out += [_entry("Animations", d) for d in motion.sources(list(animations))]
    for it, st in wear.chosen(ch):
        out.append(_item(it.info))
        for f in [st["fabric"]] if st.get("fabric") else [r.get("fabric") for r in it.regions]:
            if f in F:
                out.append(F[f])
    for area, d in _files():
        used = d.get("used_by")  # {control: [values]} for things that only some characters have
        if used and any(ch.values.get(k) in v for k, v in used.items()):
            out.append(_entry(d.get("part") or area.capitalize(), d))
    seen, keep = set(), []
    for e in out:
        k = (e["title"], e["author"], e["part"])
        if k not in seen and not own(e):
            seen.add(k)
            keep.append(e)
    return keep


def needs_credit(e):
    return e["licence"].upper().replace(" ", "-").startswith("CC-BY")


def line(e):
    return f'"{e["title"]}" by {e["author"]} ({e["licence"]})' + (f', {e["url"]}' if e["url"] else "") + (f'. Changed: {e["changes"]}' if e["changes"] else "") + f'. Used for: {e["part"]}'


def text(entries):
    """Two lists: who has to be named, and who deserves thanks."""
    by, free = [e for e in entries if needs_credit(e)], [e for e in entries if not needs_credit(e)]
    out = ["This character was made with Humanoid Maker.", ""]
    if by:
        out += ["Please name these authors in the credits of your game (their CC-BY licence asks for it):", ""] + sorted({"- " + line(e) for e in by}) + [""]
    if free:
        out += ["Also used, free to use without naming anybody" + (" (the Apache licence text has to stay with the model files)" if any("apache" in e["licence"].lower() for e in free) else "") + ":", ""] + sorted({"- " + line(e) for e in free}) + [""]
    if any("apache" in e["licence"].lower() for e in entries):
        out += [f"Apache License 2.0: {APACHE}", ""]
    return "\n".join(out)


def problems(entries=None):
    """Records with something missing, or a licence that would not allow use in a game."""
    ok = ("cc0", "cc-by-3", "cc-by-4", "cc-by", "cc by", "apache", "mit", "bsd", "public", "ofl")
    bad = []
    for e in entries if entries is not None else everything():
        l = e["licence"].lower()
        if not l.startswith(ok) or "nc" in l.replace("license", "").replace("licence", "").split("-") or "nd" in l.split("-") or "sa" in l.split("-"):
            bad.append((e["part"], "licence", e["licence"]))
        elif needs_credit(e) and not (e["author"] and e["title"]):
            bad.append((e["part"], "author or title missing", e["author"]))
    return bad
