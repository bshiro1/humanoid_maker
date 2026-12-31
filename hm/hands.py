"""What somebody holds, read out of a sentence before all other words: "a knight with a sword and a shield", "leaning on a cane", "a lantern in his left hand".

take(text) -> (the text without it, {"held.item": "sword_long", "held_left.item": "shield_round"}, notes).
What the wardrobe has no thing for (a wand, a trumpet) stays in the text: hm/aside.py and hm/words.py answer that. How a thing sits in the hand and what the arm does with it: hm/outfit/hold.py.
"""
from __future__ import annotations

import functools
import re

# words -> item. "~": there is no such thing, this one stands in for it and a note says so. The first that fits counts.
THINGS = (
    (r"(?:magic|magical|crystal|enchanted|arcane|glowing|mage'?s|sorcerer'?s|sorceress'?s?|warlock'?s) (?:\w+ )?staff", "staff_magic"), (r"(?:bo |quarter ?|walking |wizard'?s |druid'?s |shepherd'?s |pilgrim'?s |monk'?s )?staff|shepherd'?s crook", "staff_wood"),
    (r"walking (?:cane|stick)|(?:hooked |crook )?cane|walking-stick|stick", "cane"), (r"crutch(?:es)?", "crutch"),
    (r"katana|samurai sword|ninja sword|ninjat[oō]|wakizashi|odachi|nodachi", "sword_katana"), (r"short[ -]?sword|gladius", "sword_short"), (r"~cutlass|~sab(?:re|er)|~scimitar|~falchion|~machete", "sword_short"),
    (r"(?:long|broad|great|bastard |arming |two-handed |knight'?s )?[ -]?sword|claymore|excalibur", "sword_long"), (r"~rapier|~foil|~[eé]p[eé]e", "sword_long"),
    (r"dagger|dirk|knife|combat knife|hunting knife|throwing knife", "dagger"), (r"(?:battle|war|viking|great|bearded|double)?[ -]?axe", "axe_battle"), (r"~hatchet|~tomahawk|~halberd|~pole ?axe", "axe_battle"),
    (r"mace|morning ?star", "mace"), (r"~flail|~club|~cudgel", "mace"), (r"spear|lance|pike|javelin", "spear"), (r"~trident|~glaive|~naginata", "spear"),
    (r"(?:kite|heater|knight'?s?|crusader'?s?|templar|heraldic) shield", "shield_knight"), (r"(?:round |viking |wooden )?shield|buckler", "shield_round"),
    (r"(?:long|hunting |recurve |elven |wooden )?[ -]?bow(?: and (?:an? )?(?:arrows?|quiver))?(?! ?tie)", "bow_long"),
    (r"(?:flaming |burning )?torch", "torch"), (r"(?:oil |storm |hurricane |paper )?lantern|oil lamp|storm lamp", "lantern"), (r"(?:spell|prayer |hymn |note)?[ -]?book|tome|grimoire|bible|journal|ledger", "book"),
    (r"briefcase|attach[eé] case", "briefcase"), (r"suitcase|travel case|valise", "suitcase"), (r"wrench|spanner", "wrench"), (r"hammer|mallet", "hammer"), (r"~sledge ?hammer|~war ?hammer", "hammer"),
    (r"(?:assault |sniper |hunting |battle )?rifle|carbine", "rifle"), (r"~shotgun|~musket|~(?:sub)?machine ?gun|~blunderbuss", "rifle"), (r"pistol|handgun|hand gun|side ?arm|gun", "pistol"), (r"~revolver|~blaster|~flintlock(?: pistol)?|~six[ -]shooter|~ray ?gun", "pistol"),
    (r"clip ?board", "clipboard"), (r"broom(?:stick)?|besom", "broom"), (r"fishing (?:rod|pole)", "fishing_rod"), (r"(?:flower |wedding |bridal )?bouquet|bunch of (?:\w+ )?(?:flowers|roses|tulips|daisies|wildflowers)", "bouquet"), (r"flowers|roses", "bouquet"),
    (r"(?:picnic |wicker |shopping |flower )?basket", "basket"), (r"(?:paper |take ?away |to-go |coffee )cup|(?:cup|mug) of (?:coffee|tea|cocoa|hot chocolate|chai|latte)|coffee|latte|cappuccino", "cup_coffee"), (r"(?:smart|cell|mobile|i)?[ -]?phone", "phone"),
)
ROUND_OR_KNIGHT = re.compile(r"(?i)\b(?:knight|paladin|crusader|templar|cavalier|squire|heraldic)\w*\b")
AT_BELT = {"sword_long": ("belt.item", "belt_sword"), "sword_short": ("belt.item", "belt_sword"), "sword_katana": ("belt.item", "belt_katana"), "pistol": ("belt.item", "belt_gun"), "bow_long": ("back.item", "quiver")}
BLADE = ("sword_long", "sword_short")  # "a golden sword": the blade, not the guard
_HUE = r"(?:(?:dark|light|bright|deep|pale) )?(?:red|crimson|scarlet|blue|navy|teal|turquoise|green|olive|yellow|gold|golden|orange|purple|violet|pink|black|white|gr[ae]y|silver|bronze|copper|brown|beige|tan|khaki|cream)"
_ADJ = (rf"(?:{_HUE}|long|short|old|ancient|big|large|small|little|tiny|huge|giant|massive|tall|heavy|light|rust(?:y|ed)|shiny|polished|worn|battered|wood(?:en)?|oak(?:en)?|gnarled|twist(?:ed|y)|knott(?:ed|y)|carved|crooked|curved|simple|plain|metal(?:lic)?|steel|iron|brass|leather(?:-bound)?|wicker|woven|paper|plastic|magic(?:al)?|"
        r"enchanted|mystic(?:al)?|arcane|glowing|burning|lit|unlit|flaming|blazing|ornate|elegant|fancy|fine|sharp|deadly|broken|double-(?:headed|bladed|edged)|two-handed|one-handed|single|open|closed|thick|thin|slender|sturdy|trusty|traditional|japanese|viking|medieval|roman|antique|vintage|modern|steaming|hot|fresh|beautiful|colou?rful|"
        r"full|empty|walking|hiking|matching|sleek|smart|expensive|cheap|bloody|blood-?stained|jewell?ed|spiked|round|hunting|battle|war|her|his|their|silver-tipped|gold-tipped|glass|brand new|new|dusty|nice|pretty|cute|cool|lovely|mighty|powerful|legendary|dangerous|loaded|military|automatic|semi-automatic|futuristic|sci-?fi)")
_HOLD = (r"(?:with|holding|holds?|carrying|carries|carry|wielding|wields?|gripping|grips|clutching|clutches|brandishing|brandishes|bearing|bears|grasping|grasps|armed with|equipped with|has|having|lugging|leaning (?:\w+ly |a little )?(?:up)?on|leans (?:\w+ly )?on|leaning with|supported by|supporting (?:him|her)self (?:on|with)|"
         r"(?:walking|walks|standing|stands|limping|limps|hobbling|hobbles)(?: along| around)? (?:with|on)|using|uses|on(?= crutches)|(?:give|hand|giving|buy|get) (?:him|her|them|it)|put|add|let (?:him|her|them) (?:hold|carry|wield|have)|(?:make|have) (?:him|her|them) (?:hold|carry|wield)|should (?:hold|carry|wield|have))")
_DO = r"(?:aiming|firing|shooting|pointing|drawing|swinging|swings|raising|lifting|drinking(?: from)?|sipping(?: from)?|(?:talking|speaking|calling|texting|typing) on|looking at|checking|staring at|scrolling (?:through|on)|hammering with|fighting with|striking with|attacking with|slashing with|training with)"
_ART = r"(?:(?:both |only )?(?:an?|the|his|her|their|its|one|another|a pair of|some|two|twin|dual|matching)\s+)?"
_IN = (r"(?:(?:\s+(?:held|raised|resting|ready|clutched|gripped|firmly|tightly|high|up|down|out))*\s+(?:in|on|with|under|over)\s+(?:(?:his|her|their|its|the|one|each|both|either|a|every)\s+)?(?:(?P<side>left|right|other|free|off|main|empty)[ -]?)?(?P<hand>hands?|fists?|arms?|palms?|elbow)\b"
       r"|\s+(?:in|on)\s+(?:his|her|their|its|the)\s+(?P<side2>left|right|other)\b(?!\s+[a-z]+(?<!and)(?<!with)))?")
_OFF = r"(?=\s+(?:worn |hanging |hung |tucked |stuck )?(?:(?:at|on|in|from|through|across|over|down|by)\s+(?:his|her|their|its|the|a|one)\s+(?:[a-z]+ )?(?:belt|hips?|waist|side|back|shoulders?|scabbard|sheath|holster|thigh|leg|boot|sash|neck|chest|wall|table|floor|ground)\b|slung|strapped|sheathed|holstered))"
_END = r"(?=\s*(?:$|[,.;:!?)]|(?:and|with|in|on|of|that|which|who|at|by|over|under|while|for|or|but|from|to|is|he|she|they|wearing|standing|sitting|walking|running|looking|posing|ready|against|as|plus|like|because|instead|too|also|please|now|again|held|raised|resting)\b|&))"
_OF = r"(?:\s+of\s+(?:(?:the|fresh|wild|hot|black|" + _HUE + r")\s+)*(?!age\b)[a-z]+)?"
_CRYSTAL = rf"(?:\s+(?:topped |tipped |crowned |set )?(?:with|holding|and)\s+(?:an?\s+|its\s+|the\s+)?((?:{_ADJ}\s+)*)(?:crystal|orb|gem|gemstone|jewel|stone)s?(?:\s+(?:on|at|in)\s+(?:the |its )?(?:top|tip|end|head))?)"


_LEAD = rf"(?P<lead>(?:,?\s*(?:and|&|plus|while|who|that|is|he|she|they|also|always|proudly|casually|quietly)\s+)*\b{_HOLD}\s+|^\s*|[,;&]\s*(?:and\s+)?|\band\s+|\bplus\s+)"


@functools.lru_cache(maxsize=1)
def _rules():
    out = []
    for rx, item in THINGS:
        alt = rx.replace("~", "")
        n = rf"(?P<adj>(?:{_ADJ}(?:,\s*|\s+))*?)(?P<thing>(?:{alt})(?:e?s)?)"
        c = lambda x: re.compile("(?i)" + x)
        out.append((c(rf"\b(?:{alt})"), {"no": c(rf"\b(?:(?:no|without(?: an?| his| her| the)?|not holding(?: an?)?|minus the|take away (?:his|her|the)|remove (?:his|her|the)|drop (?:his|her|the)|lose the)\s+(?:{_ADJ}\s+)*(?:{alt})(?:e?s)?{_IN}{_END}|(?:put|lay|set)\s+(?:his|her|the)\s+(?:{alt})(?:e?s)?\s+(?:away|down)\b)"),
                                       "off": c(rf"{_LEAD}(?:(?:sheathed|holstered)\s+)?(?P<art>{_ART}){n}{_OFF}"), "do": c(rf"\b{_DO}\s+{_ART}{n}{_OF}{_IN}{_END}"),
                                       "hold": c(rf"{_LEAD}(?P<art>{_ART}){n}{_OF}(?P<gem>{_CRYSTAL + '?' if 'staff' in item else ''}){_IN}{_END}")}, item, "~" not in rx))
    return out


_PICTURE = re.compile(r"(?i)(?:(?!\b(?:and (?:an?|his|her|the)|with|wearing|in)\b)[^,.;]){0,40}\b(?:logo|print(?:ed)?|tattoo(?:ed)?s?|emblem|design|motif|pattern|patch|badge|pendant|earrings?|necklace|embroider\w*|symbol|sticker|shaped)\b|\s+on (?:it|them|the (?:front|chest|sleeve)|(?:his|her) (?:shirt|chest|t-?shirt|hat|cap))\b")
_PICTURED = re.compile(r"(?i)\b(?:tattoos?|tattooed|inked|print(?:ed)?|emblem|logo|picture|image|drawing|design|patch|badge|pendant|necklace|earrings?|shaped)\b(?:\s+[a-z]+){0,3}\s*$")
_GARB = re.compile(r"(?i)\b(?:dress|gown|hat|hair|shirt|blouse|skirt|shoes?|headband|ribbon|cap|ponytail|bun|braids?|curls|top|collar|bonnet|bob|pigtails|updo|suit|heels|bag|crown|scarf|bikini|apron|kimono)\b(?:\s+[a-z]+)?\s*$")


def _not_held(text, m, item):
    """A sword on a T-shirt, a dress with a bow, a stick that is no walking stick"""
    lead, thing, a, b = m.group("lead").lower(), m.group("thing").lower(), text[:m.start()], text[m.end():]
    if _PICTURE.match(b) or _PICTURED.search(a):
        return True
    weak = not re.search(r"hold|carr|wield|grip|clutch|brandish|bear|grasp|armed|equipped|give|hand|lug", lead) and not m.group("hand") and not m.group("side2")
    if item == "bow_long" and weak and thing.strip() in ("bow", "bows") or thing in ("flowers", "roses"):
        return weak and (thing != "bow" or bool(_GARB.search(a)))
    return thing in ("stick", "sticks") and not re.search(r"lean|walk|support|hobbl|limp", lead)


_FIRST = re.compile(r"(?i)\b(?:in|with)\s+(?:his|her|their|its|the|one)\s+(left|right|other)\s+hand,?\s*(?:(?:he|she|they|is|there is|holding|holds|carries|carrying|has)\s*)*(?=(?:an?|the|his|her|their)\s)")  # "in her left hand she holds a torch"
_NOTHING = re.compile(r"(?i)[,\s]*\b(?:(?:with|and)\s+)?(?:nothing in (?:his|her|their|the|both) hands|empty[- ]handed|empty hands|(?:his|her|their) hands (?:are )?empty|not holding anything|holding nothing)\b")


def _tidy(a, b, held):
    """The words before and after a thing that went"""
    if (m := re.match(r"(?i)\s*(?:and|&)\s+", b)) and held:
        b = b[m.end():]
        b = b if re.match(r"(?i)(?:[a-z]+ing|with|dressed|in|has|is|who|that)\b", b) else "with " + b
    return re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", f"{a.rstrip()} {b.lstrip()}")).strip(" ,;&")


def take(text, whole=True, has=None):
    """whole: a whole person is described, not a change. has: the values of the person that is changed"""
    src, got, params, notes = str(text), [], {}, []
    if len(src) > 4000 or not re.search(r"(?i)[a-z]{3}", src):
        return text, {}, []
    text = _FIRST.sub(lambda m: f"holding #{m.group(1).lower()[0]} ", src)
    text = re.sub(r"(?i)holding #([lro]) ((?:an?|the|his|her|their)\s+(?:[a-z'-]+\s+){0,4}?[a-z'-]+)(?=\s*(?:$|[,.;]|and\b|with\b))", lambda m: f"holding {m.group(2)} in the {dict(l='left', r='right', o='other')[m.group(1)]} hand", text).replace("#", "")
    if (m := _NOTHING.search(text)):
        params |= {"held.item": "none", "held_left.item": "none"}
        text = _tidy(text[:m.start()], text[m.end():], True)
    from .outfit import library

    have = library.catalogue()
    rules = [r for r in _rules() if r[2] in have and r[0].search(text)]
    for _ in range(16 if rules else 0):
        best = None
        for _any, kinds, item, sure in rules:
            for kind, rx in kinds.items():
                m = rx.search(text)
                at = m and (m.start() if kind == "no" else m.start("thing"))
                if m and (best is None or at < best[0]):
                    best = (at, kind, m, item, sure)
        if best is None:
            break
        at, kind, m, item, sure = best
        if kind == "no":
            params[f"{have[item]['slot']}.item"] = "none"
            text = _tidy(text[:m.start()], text[m.end():], False)
            continue
        if kind == "off" and item in AT_BELT and not _PICTURED.search(text[:m.start()]):  # "a sword at his belt", "a bow on his back"
            end = re.compile(r"(?i)\s+(?:worn |hanging |hung |tucked |stuck |slung |strapped |sheathed |holstered )*(?:(?:at|on|in|from|through|across|over|down|by|to)\s+(?:his|her|their|its|the|a|one)\s+(?:[a-z]+ )?(?:belt|hips?|waist|side|back|shoulders?|scabbard|sheath|holster|thigh|leg|boot|sash|neck|chest)\b)?").match(text, m.end())
            params.setdefault(*AT_BELT[item])
            text = _tidy(text[:m.start()], text[end.end() if end else m.end():], True)
            continue
        if kind == "off" or kind == "hold" and _not_held(text, m, item):
            text = text[:at + 1] + "\u2060" + text[at + 1:]  # stays as it is
            continue
        side = m.groupdict().get("side") or m.groupdict().get("side2")
        art, thing = (m.groupdict().get("art") or "").lower(), m.group("thing")
        both = bool(re.search(r"\b(?:both|pair|two|twin|dual)\b", art) or re.search(r"(?i)\b(?:each|both|every)\s+(?:hands?|fists?)", m.group(0))) and item not in ("crutch", "rifle", "spear", "staff_wood", "staff_magic", "broom", "fishing_rod", "cane")
        if item == "crutch" and thing.lower().endswith("es") and not re.search(r"(?i)\bone\b", art):
            both = True
        if item == "shield_round" and ROUND_OR_KNIGHT.search(src) and not re.search(r"(?i)round|viking|buckler|wooden", thing + (m.group("adj") or "")):
            item = "shield_knight"
        if item == "staff_wood" and m.groupdict().get("gem"):
            item = "staff_magic"
        got.append((item, side and side.lower(), both, m.group("adj") or "", m.groupdict().get("gem") or "", thing, sure))
        if kind == "do":  # the pose says the rest: "aiming a rifle"
            text = text[:at + 1] + "\u2060" + text[at + 1:m.end("thing")] + (text[m.end():] if side else text[m.end("thing"):])
            continue
        text = _tidy(text[:m.start()], text[m.end():], bool(re.search(r"[a-z]", m.group("lead"), re.I)) and not re.match(r"(?i)[,;&\s]*(?:and|plus)\s*$", m.group("lead")))
    text = text.replace("\u2060", "")
    if not got and not params or whole and not re.search(r"(?i)[a-z]{2}", text):  # "a sword" is nobody
        return src, {}, []
    from .words import _colours

    hands, order = {}, sorted(got, key=lambda g: g[1] not in ("left", "right"))
    full = [s for s in ("held", "held_left") if has and has.get(f"{s}.item") not in (None, "auto", "none")] if re.search(r"(?i)\b(?:other|free) hand|\b(?:too|also|as well)\b", src) else []
    for item, side, both, adj, gem, thing, sure in order:
        own = have[item]["slot"]
        slot = {"left": "held_left", "right": "held"}.get(side) or (own if own not in hands and own not in full else "held_left" if own == "held" else "held")
        for s in ("held", "held_left") if both else (slot,):
            if s in hands or any(x[0] == "rifle" for x in hands.values()) or item == "rifle" and hands:
                notes.append({"level": "info", "param": f"{s}.item", "message": f"'{thing}' was left out: both hands are full."})
                continue
            hands[s] = (item, adj, gem)
            params[f"{s}.item"] = item
            if (hue := _colours(adj)[0]):
                params[f"{s}.color3" if item in BLADE else f"{s}.color"] = hue[0][1]
            if gem and item == "staff_magic" and (hue := _colours(gem)[0]):
                params[f"{s}.color2"] = hue[0][1]
        if not sure:
            notes.append({"level": "info", "param": f"{slot}.item", "message": f"There is no {thing.lower()} in the wardrobe: '{have[item]['label']}' stands in for it."})
    return text, params, notes


def brings(params):
    """Something without a grip for either hand was named as well (an umbrella, a guitar, a bag)"""
    from . import lexicon as lx

    said = params.get("clothes") or params.get("wear") or ()
    return any(lx.SLOT_WORDS.get(w) == "held" for t in ([said] if isinstance(said, str) else said) if isinstance(t, str) for w in re.findall(r"[a-z]+", t.lower())[-1:])
