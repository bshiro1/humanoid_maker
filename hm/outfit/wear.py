"""Decides what a character wears: the chosen look, then everything set by hand."""
from __future__ import annotations

import copy

from . import library, looks, sleeves

PRINT = ("print", "print_text", "print_image", "print_place", "print_size", "print_color", "print_color2", "print_style", "print_font")
STYLE = ("color", "color2", "color3", "fabric", "pattern", "pattern_color", "pattern_color2", "pattern_size", "fit", "fade", "torn", "dirt", *PRINT)
MARKS = ("fade", "creases", "pilling", "patches", "torn", "frayed", "stains", "dirt", "mud", "dust", "blood", "burnt", "wet", "snow")  # outfit.* of the same name
KEEP_CLEAN = ("stains", "dirt", "mud", "dust", "blood", "snow")  # what <piece>.dirt below 0 takes away
KEEP_WHOLE = ("torn", "frayed", "patches", "burnt")  # what <piece>.torn below 0 takes away
OPEN_SHOES = {"sandals", "sandal", "slippers", "beach", "summer", "heels", "elegant", "pumps", "ballet", "flats", "romantic"}  # tags of shoes worn without socks
UNDER = {  # an open or sleeveless layer over an outfit that had a closed sweater there: what goes below it (him, her, colour)
    "waistcoat": ("dress_shirt", "dress_shirt", "#f1f1ee"), "sweater_vest": ("dress_shirt", "dress_shirt", "#f1f1ee"), "waistcoat_open": ("shirt_henley_grey", "tshirt_tight", ""), "vest_leather": ("tshirt_white", "tshirt_tight", ""),
    "vest_puffer": ("longsleeve", "longsleeve", ""), "cardigan": ("tshirt_white", "tshirt_tight", ""), "flannel_shirt": ("tshirt_white", "tshirt_tight", ""), "": ("tshirt_white", "tshirt_tight", "")}  # "": the sweater was taken off
BASE = {"underwear_bottom": ("trunks", "briefs"), "underwear_top": ("", "bandeau")}  # what is always there: (male, female)


def look_id(ch):
    """The look, with "auto" turned into a real one that suits the character and never changes for the same seed."""
    v = ch.values["outfit.look"]
    T = looks.table()
    if v != "auto":
        return v if v in T else "underwear"
    who, age = "male" if ch.sex > .5 else "female", ch.values["identity.age"]
    fit = [k for k, d in T.items() if "everyday" in d["tags"] and "eyewear" not in d["wear"] and d["for"] in ("any", who) and d.get("ages", (0, 999))[0] <= age <= d.get("ages", (0, 999))[1]]
    if age >= 62:  # half of all grandfathers dress like one
        fit += [k for k in fit if "old" in T[k]["tags"]] * (len(fit) // 2)
    return fit[int(ch.rng("look").integers(len(fit)))] if fit else "underwear"


def sheer(pick):
    """True when one can look through this garment, so underwear has to stay under it."""
    from . import fabric

    if pick.get("lined"):
        return False
    T, info = fabric.table(), library.item(pick["item"]).info
    used = [pick["fabric"]] if pick.get("fabric") else [r.get("fabric") for r in info.get("regions", ())]
    return bool(info.get("see_through")) or "alpha" in info.get("maps", {}) or any(T.get(f, {}).get("alpha", 1) < .97 for f in used if f)


def _lined(slot, pick, v):
    """A dress that is made of lace by a control has a lining, like the ones in the shops. Cloth that is worn for being open (fishnet and mesh tops, jackets, veils) has none."""
    from . import fabric

    f, info = pick.get("fabric"), library.item(pick["item"]).info
    if not f or not fabric.see_through(f) or info.get("see_through") or "alpha" in info.get("maps", {}) or v.get("outfit.lining", "auto") == "off":
        return False
    return slot in ("one_piece", "bottom") or slot == "top" and f not in ("fishnet", "athletic_mesh", "open_knit", "bubble")


def chosen(ch):
    """[(item, style)] of everything worn. style holds the painter's and the tailor's options and the slot."""
    v, have = ch.values, library.catalogue()
    look = looks.table()[look_id(ch)]["wear"]
    picks, by_hand = {}, set()
    for slot, (_, _, pre, _) in library.SLOTS.items():
        w = v.get(pre + ".item", "auto")
        base = look.get(slot, {})
        if w == "auto":
            if not base.get("item"):
                continue
            pick = dict(base)
        elif w == "none" or w not in have:
            by_hand.add(slot)
            continue
        else:
            by_hand.add(slot)
            pick = (dict(base) if base.get("item") == w else {}) | {"item": w}
        for k in STYLE:
            x = v.get(f"{pre}.{k}")
            if x not in (None, "", "auto") and not (k in pick and x in (0, "ink", "chest", "left_leg")):  # untouched controls leave the look alone
                pick[k] = x
        picks[slot] = pick
    if "mid" in by_hand and "top" not in by_hand and look.get("mid", {}).get("item") and not {"top", "one_piece", "armor"} & set(picks):
        him, her, hue = UNDER.get(picks.get("mid", {}).get("item", ""), ("", "", ""))
        x = him if ch.sex > .5 else her
        if x in have:
            picks["top"] = {"item": x} | ({"color": hue} if hue else {}) | {k: v[f"top.{k}"] for k in STYLE if v.get(f"top.{k}") not in (None, "", 0, "auto", "ink", "chest", "left_leg")}
    if picks.get("one_piece", {}).get("item") == "overalls_denim" and picks.get("mid", {}).get("item") == "flannel_shirt":  # a checked shirt goes under dungarees: the closed one, as an open one would hang over the bib
        m = picks.pop("mid")
        picks["top"] = m | {"item": "dress_shirt", "color": m.get("color") or "#a33a32", "pattern": m.get("pattern") or "plaid", "pattern_color": m.get("pattern_color") or "#1f1b1c"}
        if "mid" in by_hand and "one_piece" in by_hand:
            by_hand.add("top")
    # a tutu that somebody asked for brings the leotard it is worn over
    suit = library.item(picks["bottom"]["item"]).info.get("with", {}).get("one_piece") if "bottom" in picks and "bottom" in by_hand else None
    if suit in have and not by_hand & {"top", "one_piece"}:
        old, c = look.get("one_piece", {}), picks["bottom"].get("color2") or picks["bottom"].get("color")
        picks.pop("top", None)
        picks["one_piece"] = dict(old) if old.get("item") == suit else {"item": suit} | ({"color": c} if c else {})
    # a dress replaces top and trousers unless those were asked for by name
    elif "one_piece" in picks:
        full = "one_piece" in by_hand
        for s in ("top", "bottom"):
            if s in picks and (full and s not in by_hand):
                picks.pop(s)
        if not full and by_hand & {"top", "bottom"} & set(picks):
            picks.pop("one_piece")
    if any(s in picks and library.item(picks[s]["item"]).feet for s in ("armor", "one_piece", "bottom")):  # it has boots of its own
        picks.pop("shoes", None), picks.pop("socks", None)
        by_hand |= {"shoes", "socks"}
    if v.get("hooves.style", "none") not in (None, "", "none") and "shoes" not in by_hand:  # hooves that somebody set by hand: the shoes of the outfit go
        picks.pop("shoes", None), picks.pop("socks", None)
        by_hand |= {"shoes", "socks"}
    if "socks" in picks and "socks" not in by_hand and "shoes" in by_hand and "shoes" in picks and _open(library.item(picks["shoes"]["item"]), have):  # sandals that somebody named, over the socks of the outfit
        picks.pop("socks")
        by_hand.add("socks")
    for slot, p in picks.items():
        if _lined(slot, p, v):
            p["lined"] = True
    male = ch.sex > .5
    holes = lambda p: min(1, 1 + _num(p.get("torn"))) * max(_num(v.get("outfit.torn")), .2 * (_num(v.get("outfit.burnt")) > .25)) > .02 or _num(p.get("torn")) > .02
    dressed = lambda *s: any(x in picks and not sheer(picks[x]) and not holes(picks[x]) for x in s)
    if "underwear_bottom" not in picks and (v.get("underwear.item", "auto") == "auto" or not dressed("bottom", "one_piece")):  # "none" only counts under real clothes
        i = BASE["underwear_bottom"][0 if male else 1]
        if i in have:
            picks["underwear_bottom"] = {"item": i} | _lining(picks, "one_piece", "bottom") | {k: v[f"underwear.{k}"] for k in STYLE if v.get(f"underwear.{k}") not in (None, "", 0, "auto")}
    if "underwear_top" not in picks and not male and not dressed("top", "one_piece"):
        i = BASE["underwear_top"][1]
        if i in have:
            picks["underwear_top"] = {"item": i} | _lining(picks, "one_piece", "top", "armor", "bottom") | {k: v[f"undertop.{k}"] for k in STYLE if v.get(f"undertop.{k}") not in (None, "", 0, "auto")}
    _socks(picks, by_hand, v)
    _hood(picks)
    mine = lambda slot, it: it.other_hand() if slot in ("held", "held_left") and it.slot != slot and it.info.get("hand") else it
    out = [_styled(mine(slot, _make_way(library.item(p["item"]), picks)), slot, p, v) for slot, p in picks.items()]
    tuck, wide = v.get("outfit.tuck", "auto"), any(p["item"] in sleeves.WIDE for p in picks.values())
    for it, st in out:  # a tucked top lies under the waistband
        if st["slot"] == "top" and "bottom" in picks and (tuck == "in" or tuck == "auto" and (picks["top"].get("tuck") or it.info.get("tuck"))):
            st["layer"] = 18
        if st["slot"] == "top" and "one_piece" in picks and tuck != "out":  # under dungarees and strap dresses
            st["layer"] = 22
        if (st["slot"] == "watch" or st["slot"] == "bracelet" and wide) and not picks[st["slot"]].get("layer"):  # inside the sleeve, not over it
            st["layer"] = 28
        boots = v.get("outfit.boots", "auto")
        if st["slot"] == "shoes" and it.info.get("shaft") and (boots == "over" or boots != "under" and not ("bottom" in picks and library.item(picks["bottom"]["item"]).leg > .43)):  # never over skirts and wide legs
            st["layer"] = 26
    for x in v.get("outfit.extra", ()) or ():
        if isinstance(x, dict) and x.get("item") in have and all(x["item"] != p["item"] for p in picks.values()):  # "a tuxedo with a bow tie": the outfit has it already
            it = library.item(x["item"])
            it, st = _styled(it, it.slot, x, v)
            out.append((it, st | {"layer": it.layer + 1}))
    for x in v.get("outfit.prints", ()) or ():
        to = _carrier(out, x) if isinstance(x, dict) else None
        if to is not None:
            to["prints"] = [*to.get("prints", ()), *filter(None, [_print(x, "")])]
    return out


def _hood(picks):
    """A hood over a hoodie, coat or cloak is the hood of that one: its colour and its cloth, unless the hood was given its own."""
    h = picks.get("head")
    if not h or h["item"] != "hood_monk" or h.get("color") or h.get("fabric"):
        return
    for s in ("back", "outer", "mid", "top"):
        p = picks.get(s)
        d = p and library.item(p["item"]).info
        if d and (s in ("back", "outer") and d.get("moves") == "cloth" or "hood" in p["item"]):
            r = next(iter(d.get("regions", ())), {})
            c = p.get("color") or next(iter(d.get("colors") or ()), "") or r.get("color", "")
            if c:
                h |= {"color": c, "fabric": p.get("fabric") or r.get("fabric") or ""}
            return


def _lining(picks, *slots):
    """What is always worn underneath takes the colour of the dress or top: in a cut-out, a slit or behind lace it looks like its lining and not like forgotten underwear."""
    p = next((picks[s] for s in slots if s in picks), None)
    c = p and (p.get("color") or next(iter(library.item(p["item"]).info.get("colors", ())), ""))
    return {"color": c} if c else {}


def _make_way(it, picks):
    """Dungarees that come with a T-shirt lose it when a top is worn, a suit loses its tie to another one, a robe its rope to a belt, a sword its belt to a robe with a sash."""
    worn = {p["item"] for p in picks.values()} | set(picks)
    off = {r for what, names in it.info.get("gives_way", {}).items() if what in worn for r in names}
    return it.without(off) if off else it


def _num(x, default=0.0):
    try:
        return float(x if x not in (None, "") else default)
    except (TypeError, ValueError):
        return default


def _styled(it, slot, p, v):
    """(item, style): the painter's and the tailor's options of one piece."""
    T = lambda k: "" if p.get(k) in (None, "auto") else str(p[k])
    st = {"slot": slot, "colors": [T("color"), T("color2"), T("color3")], "fabric": T("fabric"), "pattern": "" if T("pattern") == "solid" else (T("pattern") or ("" if T("fabric") else it.info.get("pattern", ""))), "pattern_colors": [T("pattern_color") or it.info.get("pattern_color", "") or (T("color2") if T("pattern") in ("half_half", "quartered") else ""), T("pattern_color2")],
          "pattern_size": 2.0 ** _num(p.get("pattern_size")), "fit": _num(p.get("fit")) or _num(it.info.get("fit")), "layer": _num(p.get("layer"), it.layer), "lined": bool(p.get("lined"))}
    if it.info.get("pattern") and st["pattern"] and not T("pattern") and not st["colors"][0]:  # the pattern it is made with lies on the cloth it is made of, not on the ground of the pattern book
        st["colors"][0] = next((r["color"] for r in it.info.get("regions", ()) if r.get("dye", 1) == 1 and r.get("color")), "")
    if it.info.get("printed") and (T("pattern") or T("color") and it.info.get("plain_when_dyed")):  # flowers or stripes that are part of the photograph go when plain cloth or another pattern is wanted
        st["flat"] = [n for n in it.info["printed"] if not st["colors"][n - 1]]
        if not (T("pattern") or T("color2") or T("color3")):
            st["plain"] = True
        for n in st["flat"]:
            st["colors"][n - 1] = st["colors"][0] or it.info["colors"][0]
    clean, whole = 1 + min(_num(p.get("dirt")), 0), 1 + min(_num(p.get("torn")), 0)
    for k in MARKS:
        x = _num(v.get(f"outfit.{k}")) * (clean if k in KEEP_CLEAN else whole if k in KEEP_WHOLE else 1)
        x = _num(p.get(k), x) if k == "creases" and p.get(k) is not None else max(x, _num(p.get(k))) if k != "creases" else x
        st[k] = round(max(min(x, 1.0), -1.0), 4)
    if slot in ("underwear_bottom", "underwear_top"):  # always stays whole
        st |= {"torn": 0.0, "burnt": 0.0, "frayed": 0.0}
    st["seed"] = int(_num(v.get("outfit.marks")))
    if st["stains"] and v.get("outfit.stain_color"):
        st["stain_color"] = v["outfit.stain_color"]
    one = _print(p, "print_")
    if one:
        st["prints"] = [one]
    if it.moves == "cloth" and not it.info.get("see_through") and (st["torn"] > .02 or st["frayed"] > .3 or st["burnt"] > .25 or _clear(st["fabric"]) and not p.get("lined")):
        it = copy.copy(it)  # there are holes in it now: what lies below must stay
        it.info = it.info | {"see_through": True}
    return it, st


def _clear(f):
    from . import fabric

    return bool(f) and fabric.see_through(f)


def _print(p, pre):
    """The print of a piece (pre "print_") or of a line of outfit.prints (pre "") as prints.py wants it, or None."""
    g = lambda k: "" if p.get(pre + k) in (None, "auto", "none") else p[pre + k]
    art, text, image = p.get("print") or "", str(g("text")), str(g("image"))
    art = "" if art in ("none", "auto") else art
    if not art:
        art = "image" if image else ("number" if text.strip().isdigit() and len(text.strip()) < 4 else "text") if text.strip() else ""
    if not art:
        return None
    size = _num(g("size"), 0 if pre else 1)
    return {"art": art, "text": text or None, "image": image, "place": str(g("place")), "size": 2.0 ** size if pre else min(max(size, .1), 4), "colors": [str(g(k)) for k in ("color", "color2", "color3")],
            "style": str(g("style")) or "ink", "font": str(g("font"))} | ({} if pre else {k: _num(p.get(k)) for k in ("x", "y", "angle")})


UPPER = ("outer", "mid", "one_piece", "top", "underwear_top")


def _carrier(out, x):
    """The style of the piece that a line of outfit.prints belongs to, or None."""
    want = x.get("slot") or "auto"
    by = {st["slot"]: st for it, st in out if it.moves == "cloth"}
    names = {d[2]: s for s, d in library.SLOTS.items()}
    if want != "auto":
        s = names.get(want, want)
        return by.get(s) or (by.get("one_piece") if s in ("top", "bottom") else None)
    return next((by[s] for s in UPPER if s in by), None)


def _open(it, have):
    """Shoes one wears without socks"""
    return _num(it.info.get("heel")) > .035 or bool(OPEN_SHOES & set(have[it.id].get("tags", ()))) or bool(it.info.get("see_through")) or any(w in it.id for w in ("sandal", "flip", "flats", "slipper", "clog", "espadrille", "heels"))


def _socks(picks, by_hand, v):
    """Closed shoes that somebody chose by hand get socks, unless socks.item says otherwise."""
    have = library.catalogue()
    if "shoes" not in by_hand or "shoes" not in picks or {"socks", "legwear"} & (set(picks) | by_hand):
        return
    it = library.item(picks["shoes"]["item"])
    if _open(it, have):
        return
    legs = "bottom" in picks and library.item(picks["bottom"]["item"]).leg > 0
    s = "socks_crew" if it.info.get("shaft") or legs else "socks_ankle"
    if s in have:
        smart = any(w in it.id for w in ("oxford", "derby", "brogue", "loafer", "monk", "chelsea"))
        picks["socks"] = {"item": s} | {k: v[f"socks.{k}"] for k in STYLE if v.get(f"socks.{k}") not in (None, "", 0, "auto")}
        picks["socks"].setdefault("color", "#1b1c20" if smart or it.info.get("shaft") else "#eceae4")


# ---------------------------------------------------------------- nothing may silently do nothing
def remarks(ch):
    """[(level, control, message)]: wishes about cloth that cannot show on what is worn, and why."""
    from . import fabric, pattern, prints, state

    v, out, L = ch.values, [], library.SLOTS
    on = chosen(ch)
    name = lambda it: it.info.get("label", it.id)
    own = next((it for it, _ in on if it.feet), None)
    if own and v.get("shoes.item") not in (None, "auto", "none"):
        out.append(("info", "shoes.item", f"{name(own)} has feet of its own, so no other shoes are worn."))
    soft = [it for it, st in on if it.moves == "cloth" and _main(it, st)["shader"] == "cloth" and st["slot"] not in ("underwear_bottom", "underwear_top")]
    for k in ("pilling", "frayed"):
        if _num(v.get(f"outfit.{k}")) > 0 and not soft:
            out.append(("warning", f"outfit.{k}", f"Nothing that is worn is soft cloth, so {state.STATES[k][0].lower()} does not show."))
    for it, st in on:
        pre = L[st["slot"]][2]
        if _num(v.get(f"{pre}.torn")) > 0 and it.moves != "cloth":
            out.append(("warning", f"{pre}.torn", f"{name(it)} is rigid and cannot tear."))
        for p in st.get("prints", ()):
            if not prints.usable(it):
                out.append(("warning", f"{pre}.print", f"{name(it)} cannot carry a print."))
            if p["art"] == "image":
                import pathlib

                if not p["image"]:
                    out.append(("warning", f"{pre}.print", f"An own picture needs its path: {pre}.print_image."))
                elif not pathlib.Path(p["image"]).is_file():
                    out.append(("warning", f"{pre}.print_image", f"There is no picture at {p['image']}, so nothing is printed."))
            elif p["art"] not in prints.ARTS and p["art"] not in ("text", "number"):
                out.append(("warning", f"{pre}.print", f"There is no print called '{p['art']}'."))
        if st["pattern"] and st["pattern"] not in pattern.DESIGNS:
            out.append(("warning", f"{pre}.pattern", f"There is no pattern called '{st['pattern']}'."))
        if st["fabric"] and st["fabric"] not in fabric.table():
            out.append(("warning", f"{pre}.fabric", f"There is no material called '{st['fabric']}'."))
    worn = {L[st["slot"]][2] for _, st in on}
    for _, _, pre, rich in L.values():
        asked = [k for k in PRINT if v.get(f"{pre}.{k}") not in (None, "", 0, "auto", "ink", "chest", "left_leg")]
        if asked and pre not in worn:
            out.append(("warning", f"{pre}.{asked[0]}", f"{pre}.{asked[0]} has no effect: nothing is worn there. Choose {pre}.item, or print on {', '.join(sorted(worn & {'top', 'dress', 'layer', 'jacket', 'bottom'})) or 'nothing'}."))
        elif asked and not {"print", "print_text", "print_image"} & set(asked):
            out.append(("warning", f"{pre}.{asked[0]}", f"{pre}.{asked[0]} shows only with a print: set {pre}.print or {pre}.print_text."))
        if pre == "top" and asked and {"layer", "jacket"} & worn:
            out.append(("info", f"{pre}.{asked[0]}", "Something is worn over the top and may cover the print."))
    for x in v.get("outfit.prints", ()) or ():
        if not isinstance(x, dict) or _print(x, "") is None:
            out.append(("warning", "outfit.prints", "A print needs one of: print, text, image."))
        elif _carrier(on, x) is None:
            out.append(("warning", "outfit.prints", f"Nothing is worn at '{x.get('slot', 'auto')}' that can carry a print."))
    if v.get("outfit.stain_color") and not _num(v.get("outfit.stains")):
        out.append(("warning", "outfit.stain_color", "outfit.stain_color shows only with outfit.stains above 0."))
    return out


SAID = {  # words in a description -> (condition, strength)
    r"ripped|torn|tattered|distressed|ragged|holey|shredded": ("torn", .6), r"patched|mended": ("patches", .5), r"frayed|raw.hem(?:med)?": ("frayed", .7), r"stained|spotted with (?:coffee|grease|oil|sweat)|sweat.stained": ("stains", .6),
    r"muddy(?! (?:pale |deep |light |dark )?(?:pinks?|rose|mauve|blues?|lilac|lavender|teal|sage|coral|peach|purple|violet|browns?|greens?|greys?|grays?|blondes?|blonds?|beige|yellows?|orange|gold|navy)\b)|mud.covered|covered in mud": ("mud", .5), r"dusty(?! (?:pale |deep |light |dark )?(?:pinks?|rose|mauve|blues?|lilac|lavender|teal|sage|coral|peach|purple|violet|browns?|greens?|greys?|grays?|blondes?|blonds?|beige|yellows?|orange|gold|navy)\b)|dust.covered|covered in dust|sandy(?! (?:pale |deep |light |dark )?(?:pinks?|rose|mauve|blues?|lilac|lavender|teal|sage|coral|peach|purple|violet|browns?|greens?|greys?|grays?|blondes?|blonds?|beige|yellows?|orange|gold|navy)\b)": ("dust", .6), r"bloody|blood.?stained|bloodied|blood.soaked|covered in blood": ("blood", .55), r"burnt|burned|scorched|charred|singed": ("burnt", .5),
    r"snowy|snow.covered|covered (?:in|with) snow": ("snow", .6), r"creased|crumpled|wrinkled|rumpled": ("creases", .7), r"(?:freshly |well |neatly )?(?:ironed|pressed)": ("creases", -1.0), r"pilled|linty": ("pilling", .7), r"dirty|grimy|filthy|sooty": ("dirt", .5), r"wet|soaked|drenched": ("wet", .7), r"faded|worn.out|washed.out|threadbare": ("fade", .6),
}


def said(text, pre=None):
    """Controls for what a sentence about clothes says of their condition and their prints. pre: the piece it is about ("top", "bottom" ...), else the
    condition goes to the whole outfit and a print to the top. said("ripped jeans", "bottom") -> {"bottom.torn": .6}; said('black tee with a wolf print') -> {"top.print": "wolf"}"""
    import re

    from .. import registry
    from . import prints

    out, low = {}, " " + str(text).lower() + " "
    rich = {d[2] for d in library.SLOTS.values() if d[3] >= 3}
    for words, (k, x) in SAID.items():
        if re.search(rf"\b(?:{words})\b", low) and not re.search(rf"\b(?:not|no|never|without) (?:{words})\b", low):
            out[f"{pre}.{k}" if k in ("fade", "torn", "dirt") and f"{pre}.{k}" in registry.params() else f"outfit.{k}"] = x
    to = pre if pre in rich else "top"
    m = re.search(r"\b(?:number|no\.|#) ?(\d{1,3})\b", low)
    q = re.search(r"(?:words?|text|slogan|says|saying|reads|reading|lettering|printed with|name)\s*[:]?\s*[\"\u201c\u2018']([^\"\u201d\u2019']{1,60})[\"\u201d\u2019']", str(text), re.I)
    if q:
        out[f"{to}.print_text"] = q.group(1)
    elif m:
        out |= {f"{to}.print": "number", f"{to}.print_text": m.group(1)}
    arms = re.search(rf"\b(?:with|bearing|showing|displaying|carrying|sporting|and|of|featuring) (?:an? |the |his |her |their |one |two |three |big |large )*((?:[a-z-]+ ){{0,3}}?)({'|'.join(prints.EMBLEMS)})\b", low) if re.search(r"\b(?:tabards?|surcoats?|livery)\b", low) else None
    if arms and f"{to}.print" not in out:  # "a white tabard with a red cross"
        out[f"{to}.print"] = next(v for k, v in prints.EMBLEMS.items() if re.fullmatch(k, arms.group(2)))
        from ..words import _colours

        ink = _colours(arms.group(1))[0]
        if ink:
            out[f"{to}.print_color"] = ink[0][1]
        return out
    g = re.search(r"\b(?:an? |the )?((?:[a-z-]+ ){1,3})(?:print|graphic|logo|motif|emblem|picture|design)\b", low) or re.search(r"\b(?:print|graphic|logo|picture|image|drawing) (?:of|with) (?:an? |the )?((?:[a-z-]+ ?){1,3})", low)
    if g and f"{to}.print" not in out:
        told, best = set(re.findall(r"[a-z]+", g.group(1))), (0, None)
        for k, a in prints.ARTS.items():
            own = set(k.split("_")) | set(re.findall(r"[a-z]+", a["label"].lower()))
            n = 3 * (told & set(k.split("_")) != set()) + 2 * len(told & own) + len(told & {w for x in a["words"] for w in x.split()}) - .1 * len(own)
            if "heraldry" in a["words"] and not re.search(r"\b(?:arms|herald\w*|crests?|blazon|tabards?|surcoats?|knights?|crusaders?|templars?|shields?)\b", low):
                n -= 1.6  # the wolf of a T-shirt and not the one of a coat of arms
            best = max(best, (n, k), key=lambda t: t[0])
        if best[0] > 1.5:
            out[f"{to}.print"] = best[1]
    if any(k.startswith(f"{to}.print") for k in out):
        if re.search(r"\bback\b", low) and to != "bottom":
            out[f"{to}.print_place"] = "back"
        elif re.search(r"\bsleeve\b", low) and to != "bottom":
            out[f"{to}.print_place"] = "left_sleeve"
        elif re.search(r"\b(?:small|left chest|pocket)\b", low) and to != "bottom":
            out[f"{to}.print_place"] = "left_chest"
        for w, k in (("embroider", "embroidered"), ("cracked", "cracked"), ("vintage", "cracked"), ("foil", "foil"), ("glitter", "glitter"), ("puff", "puff")):
            if w in low:
                out[f"{to}.print_style"] = k
                break
    return out


def _main(it, st):
    from . import paint

    return paint.region_cloth(it, 0, st)[0]


def lift(ch):
    """Metres the shoes raise a person, and how much higher the heel is than the toes."""
    s = h = 0.0
    for it, st in chosen(ch):
        if st["slot"] == "shoes":
            s, h = float(it.info.get("sole", 0)), float(it.info.get("heel", 0))
    return s, h
