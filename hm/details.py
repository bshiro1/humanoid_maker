"""Coloured details of garments: "black sneakers with white soles", "a navy coat with gold buttons", "give him red laces".

Many garments have such parts as regions with a dye of their own (library.Item.info["regions"], dye 2 and 3 are the controls color2 and color3). Which garment
somebody wears is only known when the whole sentence has been read. So take() cuts the words out of the sentence and leaves a note with a "detail",
and settle(), called by api.create and api.change, gives the colour to the garment that has such a part, or says that it has none."""
import re

from . import registry

_UPPER = ("jacket", "layer", "top", "dress", "bottom")
KINDS = (  # words, the name in a note, the regions of the garments, the slots that may have it
    (r"(?:outer ?)?soles?", "soles", ("rubber", "plastic", "burlap", "wood"), ("shoes",)),
    (r"(?:shoe|boot)?[ -]?laces|shoestrings", "laces", ("twill", "cord"), ("shoes",)),
    (r"buttons?", "buttons", ("buttons",), _UPPER),
    (r"buckles?|clasps?", "buckles", ("steel", "brass", "polished_gold", "silver", "black_metal"), ("shoes", "belt", "back", "dress")),
    (r"cuffs", "cuffs", ("cuff",), ("gloves", "socks", "tights", "top", "layer", "jacket", "dress")),
    (r"collar", "collar", ("collar",), ("top", "layer", "jacket")),
    (r"sleeves", "sleeves", ("sleeve", "arms", "limb"), ("jacket", "layer", "top", "dress")),
    (r"zips?|zippers?", "zip", ("zip", "zipper"), _UPPER),
    (r"straps?", "straps", ("webbing", "pack_webbing", "strap"), ("back", "shoes", "dress", "top")),
    (r"draw ?strings?|draw ?cords?", "strings", ("cord",), ("layer", "jacket", "bottom", "dress")),
    (r"(?:hat ?band|band|ribbon)", "band", ("satin", "rib_fine", "leather", "leather_worn"), ("hat",)),
    (r"stitching|seams", "stitching", (), _UPPER + ("shoes",)),
)
LINING = (r"lining", "lining", ("lining", "satin", "facing"), ("back", "jacket", "shoes", "layer"))  # sentences read it as the second colour of the garment, wishes come here
NAMES = {"shoes": {"rubber": "soles", "plastic": "soles", "burlap": "soles", "wood": "soles", "twill": "laces", "cord": "laces", "steel": "eyelets", "brass": "buckles", "silver": "buckles", "polished_gold": "buckles", "black_metal": "eyelets"},
         "back": {"satin": "lining", "brass": "clasp", "polished_gold": "clasp"}}  # library slot -> what an AI calls the regions; api.worn
_ALL = "|".join(f"(?:{k[0]})" for k in KINDS + (LINING,))
_PART = re.compile(rf"(?i)(?<![\w-])(?P<part>{_ALL})(?![\w-])")
_METAL = {"brass": "#a98942", "steel": "#7d858d", "chrome": "#9ea3a8", "metal": "#8f9498", "metallic": "#8f9498", "gunmetal": "#4a4e54", "pearl": "#e6e1d6", "wooden": "#7a5230", "wood": "#7a5230", "horn": "#4a382a"}
_PLAIN = frozenset("shiny polished bright contrasting big small little large thick thin chunky rubber platform leather metal ornate matching simple round decorative long short wide narrow heavy fine worn dull matte glossy neon two three four many tiny brand new fresh".split())
_LEAD = re.compile(r"(?i)[\s,]*(?:\b(?:with|and|having|has|plus|featuring|that has|that have|which has|which have)\s*)?$")
_VERB = r"(?:please\s+)?(?:(?:give|get|put|add|use|want|make)\s+(?:(?:him|her|them|it|the \w+)\s+)?|(?:change|swap|switch)\s+(?:to\s+)?)?"
_AFTER = re.compile(r"(?i)^\s*(?:(?:of|on) (?:the |his |her |their )?(?P<what>[\w-]+(?: [\w-]+)?)\s+)?(?:should be |to be |are |is |in |to |into )?(?P<hue>(?:[a-z]+[ -]){0,2}[a-z]+|#[0-9a-f]{3,6})\s*(?=$|[,.;!]|\band\b|\bplease\b)")


def _kind(word):
    return next(k for k in KINDS + (LINING,) if re.fullmatch(rf"(?i){k[0]}", word))


def _hue(words):
    """(name, "#rrggbb") when the words are one colour and nothing else that matters, or None"""
    from .words import _colours

    w = [x for x in words.lower().split() if x not in _PLAIN or registry.named_color(x)]
    if not w:
        return None
    if len(w) == 1 and w[0] in _METAL:
        return w[0], _METAL[w[0]]
    got, rest = _colours(" ".join(w))
    return got[0] if len(got) == 1 and not rest.strip() else None


def take(text, wish=False, slot=None):
    """("black sneakers with white soles") -> ("black sneakers", [note]). slot: the garment slot when it is known already ({"shoes": "..."})"""
    from .words import _head_noun

    text, notes, at = str(text), [], 0
    while m := _PART.search(text, at):
        at = m.end()
        kind = _kind(m["part"])
        if kind is LINING and not wish:
            continue
        before, hue, start, end = text[:m.start()], None, m.start(), m.end()
        words = list(re.finditer(r"#?[\w'-]+", before))
        for n in range(1, 5):  # the longest run of words in front that is one colour
            if n > len(words) or re.search(r"[,.;:]", before[words[-n].start():]) or words[-n][0].lower() in ("with", "and", "a", "an", "the", "his", "her", "their", "has", "having", "in", "of"):
                break
            if h := _hue(before[words[-n].start():]):
                hue, start = h, words[-n].start()
        what = None
        if hue and wish and (a := re.match(r"(?i)\s+(?:on|of) (?:the |his |her |their )([\w-]+)", text[end:])):  # "gold buttons on the coat"
            what, end = a[1], end + a.end()
        if not hue and wish and (a := _AFTER.match(text[end:])) and (h := _hue(a["hue"])):  # "make the laces red"
            hue, what, end = h, a["what"], end + a.end()
        if not hue:
            continue
        lead = re.sub(r"(?i)\s*\b(?:a|an|the|some|his|her|their|its)\s*$", " ", text[:start])
        if wish:
            lead = re.sub(rf"(?i)(?:^|(?<=[\s,;.])){_VERB}$", "", re.sub(r"(?i)\b(?:make|turn|paint|dye|colou?r|change|set)\s*$", "", lead))
        cut = _LEAD.search(lead).start()
        where = _head_noun(what)[1] if what else slot
        if where is None and not wish:
            near = re.split(r"(?i)[,.;]|\b(?:and|wearing|wears|in|with)\b", lead[:cut])[-1]
            where = _head_noun(near)[1] if near.strip() else None
        if where not in kind[3] and (len(kind[3]) == 1 or where is None):
            where = kind[3][0] if len(kind[3]) == 1 else None
        if kind[1] == "band" and (where != "hat" or not (slot == "hat" or what or _head_noun(lead[:cut].split(",")[-1])[1] == "hat")):  # a red ribbon in the hair, a wedding band
            continue
        if where and where not in kind[3] or kind[1] in ("cuffs", "straps", "collar") and where in (None, "dress") and not (wish and what):  # gold cuffs are jewellery, a white collar belongs to a shirt
            if not (kind[1] == "cuffs" and hue[0] not in ("gold", "golden", "silver", "bronze", "copper") and where):
                continue
        notes.append({"level": "info", "param": f"{where or kind[3][0]}.color2", "message": f"{hue[0]} {kind[1]}", "detail": [kind[1], hue[0], hue[1], where]})
        text = (text[:cut] + " " + text[end:]).strip()
        at = max(cut, 0)
    if notes:
        text = re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", text)).strip(" ,;")
        text = re.sub(r"(?i)^(?:(?:and|please|then|also)\b\s*)+|\s*\b(?:and|please)$", "", text).strip(" ,;") if wish else text
    return text, notes


def clean(value, notes, slot_of):
    """take() for whatever stands behind {"clothes": ...}: words, a list, one entry per garment"""
    if isinstance(value, str):
        text, got = take(value)
        notes.extend(got)
        return text
    if isinstance(value, (list, tuple)):
        return [clean(x, notes, slot_of) if isinstance(x, str) else x for x in value]
    if isinstance(value, dict):
        out = {}
        for k, v in value.items():
            if isinstance(v, str):
                v, got = take(v, slot=slot_of(k))
                notes.extend(got)
            out[k] = v
        return out
    return value


def settle(ch):
    """Gives the colours of the details to the garments this person came to wear."""
    todo = [m for m in ch.notes if "detail" in m]
    if not todo:
        return ch
    from .outfit import library, wear

    worn = [(library.SLOTS[it.slot][2], it) for it, st in wear.chosen(ch)]
    for m in todo:
        name, word, hue, slot = m.pop("detail")
        kind = next(k for k in KINDS + (LINING,) if k[1] == name)
        its = [(p, it) for p in ([slot] if slot and any(q == slot for q, _ in worn) else kind[3]) for q, it in worn if q == p]
        for p, it in its:
            if name == "buttons" and word in (*_METAL, "silver", "gold", "golden", "bronze", "copper") and any(r.get("name") == "hardware" and not r.get("dye") for r in it.info.get("regions") or ()):
                m["level"], m["param"], m["message"] = "info", f"{p}.item", f"'{word} buttons': those of {it.info.get('label', it.id)} are metal and keep the colour they have."
                break
            dye = next((r["dye"] for want in kind[2] for r in it.info.get("regions") or () if r.get("name") == want and (r.get("dye") or 0) > 1), None)
            if dye and f"{p}.color{dye}" in registry.params():
                key, label = f"{p}.color{dye}", it.info.get("label", it.id)
                also = [q for q in dict.fromkeys(NAMES.get(it.slot, {}).get(r.get("name")) for r in it.info["regions"] if r.get("dye") == dye) if q and q not in (name, "eyelets")]
                m["param"] = key
                if name == "laces" and "soles" in also:  # red laces must not make red soles
                    m["level"], m["message"] = "warning", f"'{word} laces' was left out: on {label} ({p}.item={it.id}) the laces and the soles share one colour, {key}. Shoes with laces of their own: boots_combat, shoes_derby, shoes_brogue, shoes_oxford, shoes_deck."
                    break
                ch.values[key] = hue
                m["message"] = f"{word} {name}: {key} of {label}" + (f", which colours the {' and '.join(also)} as well." if also else ".")
                break
        else:
            m["level"] = "info" if name in ("zip", "buckles") and word in (*_METAL, "silver", "gold", "golden", "bronze", "copper") else "warning"
            m["param"] = f"{its[0][0]}.item" if its else m["param"]
            m["message"] = f"'{word} {name}' was left out: " + (f"{its[0][1].info.get('label', its[0][1].id)} ({its[0][0]}.item={its[0][1].id}) has no {name} with a colour of {'its' if name in ('collar', 'zip', 'band', 'stitching', 'lining') else 'their'} own." if its else "nothing that is worn has such a part.")
    return ch
