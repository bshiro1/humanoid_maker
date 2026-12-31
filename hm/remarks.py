"""How an AI writes: the remarks around the things it wants. "goggles pushed up on her forehead", "a three-week beard with ice in it", "the gaffer: 58, Scottish",
"Anna's younger sister", "the same uniform as the captain", "helmet off", {"npc_type": "nurse"}. Everything here turns into words that hm/words.py knows,
into controls, or into a note that names the next step. General rules only: a new sentence belongs into a table, not into a branch of its own.

    hear(text, params, notes, name)   a description         keys(flat, notes)        invented JSON keys
    wish(text, params, notes, has)    a change to somebody  value(key, text)         the text behind a JSON key"""
import functools
import re

from . import sayings

G = (r"(?:(?:over|rain|trench ?|pea|lab |frock )?coats?|jackets?|parkas?|anoraks?|hood(?:ie|y)s?|sweaters?|jumpers?|pullovers?|cardigans?|(?:t-?|sweat)?shirts?|tees?|blouses?|tops?|vests?|waistcoats?|trousers|pants|jeans|shorts|leggings|breeches|dungarees"
     r"|overalls?|coveralls?|(?:jump)?suits?|tuxedos?|uniforms?|dress(?:es)?|gowns?|skirts?|robes?|aprons?|capes?|cloaks?|ponchos?|shawls?|scar(?:f|ves)|ties?|belts?|gloves?|mittens?|hats?|caps?|beanies?|helmets?|berets?|fedoras?|masks?|visors?|goggles"
     r"|(?:sun)?glasses|shades|spectacles|monocles?|headphones?|headsets?|boots?|shoes?|sandals?|sneakers?|trainers?|slippers|socks|stockings|tights|kimonos?|jerseys?|kilts?|tunics?|turbans?|headscar(?:f|ves)|bandanas?|costumes?|outfits?|clothes)")
HUE = r"(?:(?:dark|light|bright|deep|pale|neon|pastel|royal|navy|sky|electric) )?(?:red|crimson|scarlet|maroon|burgundy|blue|navy|teal|turquoise|cyan|green|olive|yellow|gold|golden|orange|purple|violet|pink|black|white|gr[ae]y|silver|brown|beige|tan|khaki|cream)"
OWN = r"(?:(?:the|his|her|their|its|a|an|some) )?"
END = r"(?=\s*(?:$|[,.;:!?)]|(?:and|but|with|while|who|so)\b))"
_LABELS = frozenset("""age ages hair eyes eye skin face nose lips mouth beard build body height weight clothes clothing outfit wears wearing role job occupation profession class name sex gender species race ethnicity origin nationality mood
    expression pose personality backstory background story bio makeup make-up accessories accessory hat shoes boots top bottom jacket coat dress scars scar tattoos tattoo marks features feature details detail style setting era notes note appearance
    look looks description voice likes dislikes quirk quirks weapon weapons props prop held extras hairstyle jewelry jewellery equipment gear abilities skills motivation goal type npc character colors colours color colour wearing dressed glasses
    footwear headwear legs torso feet head hands gloves physique complexion ancestry heritage theme game emotion posture stance brows eyebrows chin jaw cheeks ears""".split())


def _say(notes, message, level="info", param="description"):
    if not any(n["message"] == message for n in notes):
        notes.append({"level": level, "param": param, "message": message})


def _spans(text, rx, new):
    return re.sub(rx, new, text, flags=re.I)


# ---------------------------------------------------------------- the garment and what is said about it
_STATE = (  # behind a garment: how it is worn at this moment. A garment is worn in one way, so this is left out and said
    r"(?:tied|knotted|draped|slung|thrown|hung)(?: loosely| casually)? (?:over|around|round|across|about) " + OWN + r"(?:shoulders?|waist|hips|neck)", r"(?:all )?(?:fogged|steamed|misted|iced)(?: up| over)?", r"(?:pulled|drawn|tipped|tugged|worn|sitting) (?:low|down|deep)(?: (?:over|into|on|in) " + OWN + r"(?:eyes|face|forehead|brow|ears))?",
    r"(?:hitched|hiked|tucked|bunched|gathered) up(?: (?:to|at|around) " + OWN + r"[a-z]+)?", r"(?:even |also )?indoors", r"(?:at all times|all the time|even at night|as always)", r"full of [a-z]+(?: [a-z]+)?",
    r"with (?:one|a|the) (?:strap|suspender|brace|shoulder strap)s? (?:undone|hanging(?: down)?|down|loose|off|unbuckled|open)", r"with (?:lots of |many |big |deep |several )?pockets", r"over (?:one|his|her|their) shoulders?",
    r"(?:flapping|blowing|billowing|fluttering|waving)(?: in the (?:wind|breeze))?", r"with the sleeves (?:cut|torn|ripped) off")
_WORN_SO = re.compile(rf"(?i)\b({G}),? (?:{'|'.join(_STATE)}){END}")
_ON_NECK = re.compile(rf"(?i)\b(headphones?|headset|earphones|goggles|mask|helmet|sunglasses|glasses|visor)(?: (?:hanging|worn|resting|slung|pushed|pulled))?(?: down| loosely)? (?:a?round|on|at) (?:his|her|their|the) neck\b")
_ON_HEAD = re.compile(rf"(?i),?\s*(?:\b(?:with|and|has|wears|wearing) )*(?:(?:an?|his|her|their|the|some) )?((?:(?!with |and |has |wears |wearing |in |whose |his |her |their )[a-z-]+ ){{0,2}}(?:goggles|(?:sun)?glasses|shades|spectacles|mask|visor))(?: (?:is|are))? (?:pushed|resting|perched|sitting|propped|worn|parked|up)(?: up)?(?: (?:high|back))? (?:on|onto|over|to|in) (?:top of )?(?:his|her|their|the) (?:forehead|head|hair|helmet|cap|hat|brow)\b")
_TOO_BIG = re.compile(rf"(?i)\b((?:[a-z-]+ ){{0,3}}?{G}),? (?:(?:that|which) (?:is|are|was|were|looks?|hangs?) )?(?:(?:far|much|way|a bit|slightly|several sizes|a size|two sizes|three sizes|a few sizes|sizes) )?too (big|large|wide|long|loose|baggy|small|tight|short|narrow)(?: (?:for|on) (?:him|her|them))?\b")
_BEST_DAYS = re.compile(rf"(?i)\b({G}),? (?:that|which) (?:(?:was|were) once (?:good|elegant|expensive|smart|fine|white|nice)|(?:has|have) seen better days|used to be [a-z]+)\b")
_TRIM = re.compile(rf"(?i)\b(with|w/) ({HUE}) (?:facings|details|detailing|accents|highlights|edging|edges|trimming|lapels|borders?|seams)\b")
_NAMED = re.compile(rf"(?i)\b((?:[a-z-]+ ){{0,2}}{G}) with (?:(?:the |his |her |a |an )?(?:name|names|word|words|letters|text|lettering|initials|slogan)(?: tag)? )?(?-i:['\"]([^'\"]{{1,24}})['\"]|([A-Z][A-Z0-9]{{1,9}}))(?: (?:stitched|embroidered|printed|written|painted|sewn|stenciled|on))+(?: (?:it|them|the (?:chest|back|front|sleeve)))?\b")
_HOOD = re.compile(r"(?i)\b(parka|jacket|coat|anorak|raincoat|hoodie|cloak|cape|robe)( (?:with|and) (?:an? |the )?(?:[a-z-]+ ){0,3}hood)\b(?! (?:up|on|over|pulled|drawn|covering|hiding))")
_TEAM = re.compile(rf"(?i)\b((?:{HUE} )?(?:[a-z-]+ )?{G}) (?:in|with) (?:(?:the|his|her|their) )?(?:club|team|school|company|house|family|national|corporate)(?:'s)? colou?rs?(?:\s*(?:\(|: ?|- ?)([^),.;]*)\)?)?")
_ALL_IN = re.compile(rf"(?i)\b(?:(?:is |are )?(?:dressed|clothed|clad|wearing) )?(?:all|entirely|completely|totally|fully|only|head[- ]to[- ]toe) in ({HUE})\b(?:,? (?:except(?: for)?|apart from|but for|besides|save for) (?:(?:his|her|the|their|a|an) )?([^,.;]+))?")
_MADE = re.compile(rf"(?i)\b(?:perfectly |neatly |freshly )?(?:spotless|pristine|immaculate|crisp|freshly (?:ironed|pressed|washed)|starched|well[- ]pressed|brand[- ]new|sharp|cheap|expensive|plain|simple|ordinary|standard|usual|regular|typical|proper|decent|matching|good|nice|fancy)(?=,? (?:(?!and\b|with\b)[a-z-]+ ){{0,3}}{G}\b)")
_THINGS = (  # what a thing is called here
    (r"\btricornes?\b", "tricorn"), (r"\blab ?coats?\b", "lab coat"), (r"\b(?:track ?suit|track|jogging|sweat|training|gym) (?:bottoms?|pants|trousers)\b", "joggers"), (r"\b((?:[a-z]+ )?)twin[- ]?set\b", r"\1sweater, \1cardigan"),
    (r"\b(?:wooden|silver|golden|gold|iron|brass|metal|simple|small|big|large|pectoral|jewelled)(?: (?:pectoral|orthodox|catholic))? (?:cross|crucifix)(?: (?:necklace|pendant|on a chain))?(?: (?:around|round|on) (?:his|her|the) (?:neck|chest))?(?! (?:over|on (?:his|her) (?:back|shield|tabard|apron|cape)))\b", "pendant necklace"),
    (r"\bcrucifix\b|\brosary\b", "pendant necklace"), (r"\b(?:roller|inline|in-line)[- ]?(?:skates|blades)\b|\brollerblades\b", "figure skates"), (r"\bcrown (?:made )?(?:of|from) ice\b|\b(?:ice|icy|frozen) crown\b", "pale blue crown"),
    (r"\b(?:on|with) figure skates\b", ", figure skates"), (r"\bwithout (?:any |all )?(?:insignia|markings|badges|logos?|patches|name tag)\b", ""), (r"\b(?:home[- ]?made|improvised|makeshift|diy|self[- ]made|cheap)(?: super ?hero)? costume(?: made (?:of|from))?\s*[,:]?", "outfit of"),
    (r"\boutfit of\s*(?=$|[.;])", ""), (r"(?:in an? |with an? )?\boutfit of ", "wearing "), (r"\bsnow ?mobile suit\b|\bsnow ?suit\b", "ski suit"),
)
_RAGS = re.compile(r"(?i),?\s*(?:\b(?:with|and|has|wears) )*(?:(?:rags|cloth|cloths|foot ?wraps|foot ?cloths|bandages|wraps|newspaper) (?:(?:tied |wrapped |wound )?(?:around|on|round) (?:his|her|the|their) feet)?|(?:his|her|their) feet (?:are )?wrapped in [a-z]+)\s*instead of (?:shoes|boots)\b|,?\s*\b(?:rags|cloth|wraps) (?:tied |wrapped |wound )?(?:around|round) (?:his|her|the|their) feet\b")
_CLUB = re.compile(r"(?i)\b(?:club|team|training|warm-?up|national team|school|gym|cheap|old|shiny|matching) (tracksuit|track suit|jogging suit)\b")


_SMALL = r"(?:gloves|boots|shoes|heels|sandals|belt|hat|cap|cape|cloak|scarf|socks|mask|helmet|bow ?tie|tie)"
_PAIR = re.compile(rf"(?i)\b({HUE}) ((?:[a-z]+ )?{_SMALL}) (?:and|&|\+) ({_SMALL})\b(?! (?:with|of|in|made))")  # "yellow gloves and boots": both are yellow
_LENS = re.compile(rf"(?i)\b(mask|goggles|glasses|visor|helmet|spectacles) with (?:(?:an? |the )?(?:{HUE}|glowing|round|big|large|small|dark|white|opaque|mirrored|cracked) )+(?:lens(?:es)?|eye ?holes|eye ?pieces|eyes|glass|visor|face ?plate)\b")


_SHIRT = r"(?:dress shirt|t-?shirt|shirt|blouse|top|polo(?: shirt)?|tee|jersey|jumper|sweater|turtleneck|henley|undershirt)"
_WAIST = r"(?:trousers|pants|jeans|skirt|shorts|leggings|kilt|chinos|slacks|waistband|belt)"


def _tuck(text, params):
    """"a white shirt tucked into his jeans", "tuck her blouse in", "untucked" -> outfit.tuck"""
    def said(m):
        no = re.search(r"(?i)\b(?:not|untucked|hanging|untuck)\b", m.group(0))
        params["outfit.tuck"] = "out" if no else "in"
        where = (m.groupdict().get("where") or "").strip()
        return (m.groupdict().get("what") or "") + (f", {where}" if where and not re.search(r"(?i)waistband|belt$", where) else "")

    text = re.sub(rf"(?i)\b(?:un)?tuck (?:in )?(?:(?:his|her|the|their) )?(?:[a-z-]+ ){{0,2}}?{_SHIRT}(?: in\b(?!to)|(?: in)? ?(?:in)?to (?:(?:his|her|the|their) )?(?:[a-z-]+ ){{0,2}}?{_WAIST})?", said, text)
    text = re.sub(rf"(?i)\b(?P<what>{_SHIRT}),?(?: (?:is|are|should be|must be|worn))?(?: (?:neatly|loosely|half|properly|not))? tucked (?:in\b(?!to)|(?:in)?to (?:(?:his|her|the|their|an?) )?(?P<where>(?:[a-z-]+ ){{0,3}}?{_WAIST}))", said, text)
    return re.sub(rf"(?i)\b(?P<what>{_SHIRT}),?(?: (?:is|should be|worn))? (?:untucked|hanging out(?: of (?:his|her|the|their) {_WAIST})?)\b", said, text)


_NOT_BUT = re.compile(rf"(?i),?\s*\b(?:(?:wearing|wears|dressed in|in|with) )?not (?:in |wearing )?(?:an? |the |his |her |their )?((?:[a-z'-]+ ){{0,3}}?(?:{G}|habit)),? but (?:rather |instead |just |only |simply )?(?:in |wearing |wears )?(?=[a-z])")
_AGE_OF = r"(?:18th[- ]century|17th[- ]century|baroque|rococo)"
_THAT_TIME = (  # "georgian" is a country and a time
    (re.compile(r"(?i)\bgeorgian (?=(?:era|england|london|society|gentlem[ae]n|lad(?:y|ies)|noble\w*|lord|duke|duchess|aristocrats?|court\w*|coat|gown|dress|fashion|clothes|clothing|style|wig|servant|maid|footman|butler|outfit|costume|attire|townhouse)\b)"), "18th century "),
    (re.compile(r"(?i)\bcolonial marines?\b"), "space marine"),
)


_COURT_GOWN = re.compile(rf"(?i),?\s*\b(?:(?:and|in|wearing|wears|with|has|dressed in) )*(?:an? |the |her |his )?(?:[a-z]+ )??((?:{HUE} )?)(?:marie[- ]antoinette(?:[- ]style)?|{_AGE_OF}) ((?:{HUE} )?)(?:(?:ball|court|style|silk|satin|evening|party|wide|huge) )*(?:gown|dress)\b")


_UNIFORM = re.compile(r"(?i),?\s*\b(?:(?:and|in|wearing|wears|with|has|dressed in) )*(?:an? |the |his |her |their )?((?:(?!(?:and|with|in|an?|wearing|police|nurse|school|academy|maid|football|baseball|sports?)\b)[\w'-]+ ){0,4}?)"
                      r"(military|army|armed forces|combat|battle|soldier'?s?|infantry|officer'?s?|navy|naval|marines?|air ?force|cavalry|dress|parade|ceremonial)(?: (dress|parade|service|combat|officer'?s?|field|battle|ceremonial))? (?:uniform|fatigues|battledress)\b")
_SPOILT = re.compile(r"(?i)\b(?:dirty|muddy|dusty|bloody|blood[- ]?(?:stained|soaked)|filthy|stained|burnt|scorched|wet|soaked|snow[- ]covered)\b")


def _uniform(text, params, notes):
    """"a dark blue military dress uniform with medals", "a WW2 army uniform": the outfit of a soldier or an officer of that time, in that colour"""
    m = _UNIFORM.search(text)
    if (m is None or m.group(2).lower() == "navy") and (p := re.search(r"(?i)\b(?<!airline )(?<!test )(?<!fighter )(?<!jet )(pilot(?: (?:in|wearing|with))(?: (?:an?|his|her|the))?(?: [a-z]+)? uniform)\b", text)):
        return text[:p.start()] + "airline " + re.sub(r"(?i)\bnavy uniform", "navy blue uniform", text[p.start():])
    if not m or "outfit.look" in params or re.search(r"(?i)\b(?:ragged|tattered|torn|threadbare|worn[- ]?out|shabby|patched)\b", m.group(1)) or re.fullmatch(r"(?i)navy", m.group(2)) and re.search(r"(?i)\b(?:police|pilot|guard|flight|school|maid|hotel|staff)", text):
        return text.replace(m.group(0), re.sub(r"(?i)\bnavy uniform", "navy blue uniform", m.group(0))) if m else text
    from . import roles

    adj, kind, more, rest = m.group(1).strip(), m.group(2).lower(), (m.group(3) or "").lower(), text[:m.start()] + " " + text[m.end():]
    era = roles.era_in(adj)[0] or roles.era_in(rest)[0]
    era = None if era in ("military", "modern") else era
    hue = (re.search(rf"(?i)\b{HUE}\b", adj) or [""])[0]
    field = re.search(r"(?i)olive|green|khaki|tan|sand|desert|camo|woodland|digital|tactical", adj)
    fine = re.match(r"dress|parade|ceremonial|officer", kind) or re.match(r"dress|parade|ceremonial|officer|service", more) or re.search(
        r"(?i)\b(?:medals?|epaulett?es?|gold(?:en)? (?:buttons|braid|trim)|general|colonel|major|admiral|lieutenant|commander|commandant|marshal|officer|dictator)\b", rest)
    first = re.search(r"(?i)\b(?:general|marshal|admiral)\b", rest)
    role = "naval_officer" if kind in ("navy", "naval") or re.search(r"(?i)\badmiral\b|\b(?:navy|naval) (?:officer|captain|commander|lieutenant|ensign)\b", rest) else "general" if first or re.search(r"(?i)\bmedals?\b", rest) else "army_officer" if fine or kind.startswith("air") or (hue or re.search(r"(?i)\bdark\b", adj)) and not field and not era else "soldier"
    man = not re.search(r"(?i)\b(?:wom[ae]n|female|she|her|lady|girl)\b", text)
    if era in ("georgian", "pirate") and re.search(r"(?i)blue", hue):
        look = "continental_soldier"
    elif re.search(r"(?i)\b(?:dictator|tyrant|despot|warlord)\b", rest) and role != "soldier":
        look = "dictator"
    else:
        look = roles.look(role, era, man, 0) or roles.look("soldier", era, man, 0)
    if not look:
        return text
    params["outfit.look"] = look
    c = registry_color(hue) if hue else "#23262c" if re.search(r"(?i)\bdark\b", adj) else "#1f2c4d" if kind.startswith("air") else None
    if c and look in ("army_officer", "general", "naval_officer", "dictator", "redcoat", "continental_soldier", "ww2_infantry", "union_soldier", "napoleonic_soldier"):
        params["jacket.color"] = c
        if look in ("army_officer", "general", "dictator") or look == "naval_officer" and hue:
            params |= {"bottom.color": c, "hat.color": c}
    _say(notes, f"'{re.sub(r'(?i)^(?:(?:in|wearing|wears|with|and|dressed in|an?|the|his|her) )+', '', m.group(0).strip(' ,'))}' became outfit.look={look}" + (f", jacket.color={c}" if "jacket.color" in params else "") + ". find(\"military\", kind=\"clothes\") lists more of them.")
    spoilt = " and ".join(dict.fromkeys(x.lower() for x in _SPOILT.findall(adj)))
    return rest + (f", {spoilt} clothes" if spoilt else "")


def _garments(text, params, notes):
    text = _uniform(_tuck(text, params), params, notes)
    for rx, new in _THAT_TIME:
        text = rx.sub(new, text)
    if m := _COURT_GOWN.search(text):
        params["outfit.look"] = "lady_1700"
        if hue := registry_color(m.group(1) or m.group(2)) if (m.group(1) or m.group(2)).strip() else None:
            params |= {"top.color": hue, "bottom.color": hue}
        _say(notes, f"'{re.sub(r'(?i)^(?:in|wearing|wears|with|and) ', '', m.group(0).strip(' ,'))}' became outfit.look=lady_1700: skirt, bodice and corset, each with a colour of its own (bottom.color, top.color, belt.color).")
        text = text[:m.start()] + " " + text[m.end():]
    text = _NOT_BUT.sub(lambda m: (_say(notes, f"'not {m.group(1)}' was left out."), ", wearing ")[1], text)
    def worn(m):
        what = m.group(0)[len(m.group(1)):].strip(" ,")
        _say(notes, f"'{what}' was left out: garments are worn in one way.")
        return m.group(1)

    def neck(m):
        if m.group(1).lower().startswith(("headphone", "headset", "earphone")):
            _say(notes, f"The {m.group(1).lower()} can only sit on the head, not around the neck: hat.item=none takes it off.")
            return m.group(1)
        _say(notes, f"'{m.group(0)}': it can only be worn on the face, so it was left off.")
        return ""

    def head(m):
        thing = m.group(1).split()[-1].lower()
        if thing == "goggles":
            params["glasses.item"] = "goggles_forehead"
            return " "
        _say(notes, f"'{m.group(1).strip()}' can only be worn over the eyes, so it was left off and the face stays free. \"add {thing}\" puts it on.")
        params["mask.item" if thing == "mask" else "glasses.item"] = "none"
        return " "

    def named(m):
        word = m.group(2) or m.group(3)
        if re.search(r"(?i)(?:helmet|hat|cap|boots?|shoes?|gloves?|glasses|belt|tie)$", m.group(1)):
            _say(notes, f"'{word}' was left out: words can be printed on tops, jackets, dresses and trousers only (top.print_text).")
            return m.group(1)
        return f'{m.group(1)} that says "{word}"'

    def team(m):
        hues = re.sub(r"\s*(?:/|&|\+|,|-)\s*", " and ", (m.group(2) or "").strip())
        if not hues:
            _say(notes, "'club colours': name the colours, for example \"navy and gold polo shirt\".")
        return f"{hues} {m.group(1)}".strip()

    def all_in(m):
        rest = f", {m.group(2)}" if m.group(2) else ""
        return f", all in {m.group(1)}{rest}"

    text = _CLUB.sub(r"\1", text)
    text = re.sub(r"(?i)\b(ragged|tattered|torn|threadbare|worn[- ]?out|shabby|patched) (?:(?:army|military|old|grey|gray|brown|soldier's) )*uniform\b(?! (?:jacket|coat|trousers))", r"\1 field jacket, \1 wool trousers", text)
    if (m := re.search(rf"(?i)\b((?:{HUE} )?)(domino mask|eye mask|bandit mask|mask)\b(?! (?:of|off|down))", text)) and not m.group(1) and (m.group(2).lower() != "mask" or re.search(r"(?i)\b(?:cape|vigilante|(?:super ?)?hero(?:ine)?|thief|burglar|bandit|highwayman|swashbuckler)\b", text)) and not re.search(r"(?i)\b(?:medical|surgical|gas|plague|dust|ski|sleep|carnival|venetian|masquerade|white|red|golden|silver) mask\b", text):
        params.setdefault("mask.color", "#17171a")  # the mask as it was made is pink
    if (m := re.search(rf"(?i)\b((?:{HUE} )?)(?:cassock|soutane)\b", text)) and (not m.group(1) or "black" in m.group(1).lower()):
        params |= {"dress.color": "#17171a", "dress.color2": "#1f1f23"}  # no golden edges on it
    if re.search(r"(?i)\b(?:pot|beer|big|fat|round|large|huge)[- ]bell(?:y|ied)\b|\bpaunch\b", text) and not re.search(r"(?i)\bpregnan|\blabou?r\b", text):  # a lean occupation hides it
        params.setdefault("belly.abs", 0.0)
        params.setdefault("waist.width", .35)
        if not re.search(r"(?i)\b(?:slim|thin|skinny|lean|slender|emaciated|fat|obese|chubby|plump|heavy|stout|overweight|portly|burly|muscular|athletic|bmi|kilos?|pounds|lbs?|\d+ ?kg)\b", re.sub(r"(?i)\bfat bell", "", text)):
            params.setdefault("body.bmi", 28.0)
    if m := re.search(r"(?i)\bnubian(?= (?:archer|warrior|soldier|guard|mercenary|scout|king|queen|prince|princess)\b)", text):
        params.setdefault("ethnicity", "nubian")
        text = text[:m.start()] + "egyptian" + text[m.end():]
    text = re.sub(r"(?i)\b(?:expedition|polar|arctic|antarctic|extreme[- ]cold(?:[- ]weather)?) (?=(?:parka|jacket|coat|anorak|boots|gloves|mittens|gear)\b)", "", text)
    if re.search(r"(?i)\bgeisha\b|\bmaiko\b", text):  # the white face belongs to her make-up
        text = re.sub(r"(?i),?\s*(?:\b(?:with|and|has|wears) )*(?:a |her )?(?:white (?:painted )?face(?: ?(?:paint|powder|make-?up))?|(?:face|skin) (?:painted|powdered) white|white (?:make-?up|powder))\b", " ", text)
        if not re.search(r"(?i)\b(?:no|without|bare|natural) (?:any )?(?:make-?up|face)\b", text):
            params.setdefault("face_paint.design", "geisha")  # "red lips" alone would take her make-up away
    if re.search(r"(?i)\b(?:bow ?tie|neck ?tie|tie)\b", text) and re.search(r"(?i)\b(?:waistcoat|vest|suspenders|braces)\b", text) and not re.search(r"(?i)\b(?:shirt|blouse|top|suit|tuxedo|tux|uniform|dress|turtleneck|roll ?neck|polo|t-?shirt|sweater|jumper)\b", text):
        text = text.rstrip(" .;") + ", white dress shirt"  # a tie needs a collar
    if m := re.search(r"(?i),?\s*(?:\b(?:with|and|a|an|the|his|her) )*\b(?:mempo|menpo|(?:samurai|oni|demon|war|armou?red|iron|steel) (?:face )?mask)\b", text):
        what = re.sub(r"(?i)^(?:[ ,]|(?:with|and|a|an|the|his|her) )+", "", m.group(0))
        _say(notes, f"'{what}': there is no armour mask in the wardrobe, so it was left off. All masks: find(\"mask\", kind=\"clothes\").", "warning", "mask.item")
        text = text[:m.start()] + text[m.end():]
    if re.search(r"(?i)\b(?:egypt|egyptian|pharaoh|nubian)\b", text):
        text = re.sub(r"(?i)\b(?:wide|broad|beaded|jewelled|usekh|wesekh)(?: (?:gold|golden|beaded))? collar\b(?: necklace)?", "gold necklace", text)
    if re.search(r"(?i)\b(?:super ?)?hero(?:ine)?\b", text) and not re.search(r"(?i)\b(?:war hero|business|three[- ]piece|pin ?striped?|tweed|velvet|tailored|slim|sharp|elegant|tuxedo|tie)\b", text):
        text = re.sub(r"(?i)(?<!jump)(?<!body)(?<!cat)(?<!space )(?<!swim)(?<!hero )(?<!armou?red )\bsuit\b(?! of)".replace("(?<!armou?red )", "(?<!armored )(?<!armoured )"), "superhero suit", text)
    if re.search(r"(?i)\b(?:fire|flames?|lava|magma|ember|volcanic|burning)\b", text):
        text = re.sub(r"(?i)\bglowing cracks\b", "glowing orange cracks", text)
    text = _PAIR.sub(r"\1 \2, \1 \3", text)
    if m := _LENS.search(text):
        _say(notes, f"'{m.group(0)[len(m.group(1)):].strip()}' was left out: masks, glasses and helmets have one kind of lens or visor.")
        text = text[:m.end(1)] + text[m.end():]
    if m := _RAGS.search(text):
        params |= {"shoes.item": "none", "socks.item": "none"}
        _say(notes, f"'{m.group(0).strip(' ,')}': there are no foot wraps, so the feet are bare.")
        text = text[:m.start()] + text[m.end():]
    for rx, new in _THINGS:
        text = re.sub(rx, new, text, flags=re.I)
    cook, doctor = re.search(r"(?i)\b(?:chef|cook|baker|kitchen)\b", text), re.search(r"(?i)\b(?:surgeon|surgical|doctor|nurse|midwife|operating|anaesthetist|anesthesiologist|dentist)\b", text)
    text = re.sub(r"(?i)\b(?:tall |white )*toque(?: blanche)?\b", "chef hat" if cook else "beanie", text)
    if cook:
        text = re.sub(r"(?i)\b((?:white |black |grey |gray )?)(?:double[- ]breasted )(?:jacket|coat)\b", r"\1chef jacket", text)
    if doctor and not re.search(r"(?i)\bpatient\b", text):
        text = re.sub(r"(?i)\b(?:(?:in|wearing) )?(?:an? )?(?:full |sterile |green |blue )*(?:(?:surgical|operating|theatre|theater|sterile|medical|surgeon's) )?gown\b(?! (?:patient|for))", "wearing a surgical gown", text)
    if re.search(r"(?i)\b(?:soccer|football(?! helmet)|striker|goal ?keeper|goalie|midfielder|winger|defender|centre back|center back)\b", text) and not re.search(r"(?i)\b(?:american football|quarterback|basketball|hockey|baseball|nfl)\b", text):
        text = re.sub(r"(?i)\b(?:(?:home|away|replica|club|team|football|soccer|keeper|goal ?keeper) )*(?:jersey|football shirt|soccer shirt|replica shirt|(?:home|away|third) kit)\b", "football shirt", text)
    text = re.sub(rf"(?i)\b({G})(?: with)?(?: the| an?)? (?:number|no\.?|nr\.?|#) ?(\d{{1,2}})\b", r"\1 with the number \2", text)
    text = re.sub(r"(?i)(^|[,.;]) *(?:(?:full|dark|clean|proper) )?uniform(?=\s*(?:$|[,.;]))", r" in uniform", text)
    text = _ON_HEAD.sub(head, text)
    text = _ON_NECK.sub(neck, text)
    text = _NAMED.sub(named, text)
    text = _HOOD.sub(r"\1", text)
    text = _TEAM.sub(team, text)
    text = _TOO_BIG.sub(lambda m: re.sub(r"(?i)^((?:in |wearing |with |an? |the |his |her )*)", lambda q: re.sub(r"(?i)\ban $", "a ", q.group(1)) + ("oversized " if m.group(2).lower() in ("big", "large", "wide", "long", "loose", "baggy") else "tight "), m.group(1), count=1), text)
    text = _spans(text, rf"\b(?:(?:far|much|way) )?too[- ](big|large|wide|baggy|loose|small|tight|short)(?= (?:[a-z-]+ ){{0,3}}{G}\b)", lambda m: "oversized" if m.group(1).lower() in ("big", "large", "wide", "baggy", "loose") else "tight")

    def better(m):
        params.setdefault("outfit.fade", .45)
        params.setdefault("outfit.dirt", .12)
        return m.group(1)

    text = _BEST_DAYS.sub(better, text)
    for _ in range(2):
        text = _WORN_SO.sub(worn, text)
    text = _TRIM.sub(r"with \2 trim", text)
    text = _ALL_IN.sub(all_in, text)
    text = _MADE.sub(lambda m: m.group(0) if re.match(r"(?i)\s*(?:clothes|clothing|outfits?|attire|garments|garb)\b", m.string[m.end():]) else "", text)  # "in cheap clothes" is understood later
    return text


# ---------------------------------------------------------------- hair, beard, face
def _weeks(m):
    n = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "few": 3, "several": 4}.get(m.group(1).lower(), None) or int(m.group(1)) if not m.group(1).lower() in ("a few",) else 3
    days = n * {"d": 1, "w": 7, "m": 30, "y": 365}[m.group(2)[0].lower()]
    kind = "stubble" if days < 6 else "heavy stubble" if days < 13 else "short beard" if days < 45 else "full beard" if days < 300 else "long beard"
    return f"{m.group(3) or ''}{kind}"


_LOCKS = r"(?:his|her|the|their) (?:hair|braids?|plaits?|curls|bun|locks|ponytail|pigtails|updo|left ear|right ear|ear)\b"
_IN_HAIR = r"(?:straw|hay|(?:a |an? [a-z]+ )?feathers?|leaves|a leaf|twigs?|sawdust|confetti|seaweed|snow|ice|icicles|frost|snowflakes|crumbs|food|dust|flour|sand|shells|small bones|bones|barnacles|bits of [a-z]+|pieces of [a-z]+)"
_HEAD = (  # what the hair and the beard are called or how they are described -> words that the tables have
    (r"\b(a|an|one|two|three|four|five|six|several|few|\d{1,2})[- ](days?|weeks?|months?|years?)(?:'s?|s)?(?:[- ]old)?(?:[- ](?:worth|growth) of)? ((?:[a-z-]+ ){0,2}?)(?:beard|stubble)(?: growth)?\b", _weeks),
    (r"\b(?:false|fake|glued[- ]on|ceremonial|postiche) beard\b", "goatee"), (r"\b(?:curled|curly)(?:,? (?:and )?(?:oiled|perfumed|braided))? beard\b", "curly full beard"), (r"\b(?:oiled|perfumed|greased|waxed)(?:,? (?:and )?(?:curled|curly))? beard\b", "neat full beard"),
    (r"\b(?:frost(?:y|ed)?|snow(?:y)?|ice|icy|bone|cotton|milk)[- ]?white\b(?= (?:[a-z-]+ ){0,3}(?:hair|beard|moustache|mustache|eyebrows|brows|braids?|curls)\b)", "white"), (r"\bfrosty(?= (?:hair|beard|moustache|mustache|eyebrows))", "white"),
    (r"\bpomp(?:adour)?(?: hair(?:cut|do|style)?)?\b", "pompadour"), (r"\bchon-?mage\b|\bsamurai (?:bun|knot|top ?knot)\b", "top knot"), (r"\b(?:ducktail|duck'?s? ?(?:ass|arse|tail)|d\.a\.) (?:hair(?:cut|do|style)?|haircut)\b", "slicked back hair"),
    (r"\b(?:tight |fresh |old[- ]fashioned |home )?perm(?:ed (?:hair|curls)|s)?\b(?! (?:tan|press))", lambda m: m[0] if re.search(r"(?i)\bshort\b", m.string) else "curly fro hair"),
    (r"\b(?:white |grey |gray |long |short |curled |full[- ]bottomed )*(?:powdered (?:white |grey |gray )?(?:wig|hair|peruke)|periwig|peruke)\b(?: with (?:a )?(?:queue|ribbon|bow|curls))?", "white hair in a low ponytail"), (r"\bvictory rolls\b", "big curls"), (r"\bhair (?:is )?(?:set|rolled|done|styled) in (?:tight |soft |neat |perfect )?(curls|waves)\b", lambda m: "big curls" if m.group(1).lower() == "curls" else "wavy bob"),
    (r"\b((?:top ?knot|bun|braids?|plaits?|ponytail|updo|chignon|pigtails)) (?:is |are )?(?:half )?(?:coming|falling|working itself|worked) (?:loose|undone|apart|down|out)\b", r"messy \1"), (r"\bmessy bed[- ]?hair\b|\bbed[- ]?head hair\b|\bbed ?hair\b", "bedhead"),
    (r"\b(?:pastel|unicorn|cotton candy|candy)(?:[- ]colou?red)? hair\b", "pastel pink hair"), (r"\b(?:side|deep side|left|right)[- ]part(?:ing|ed)?\b(?! hair)", "side part hair"), (r"\bcent(?:er|re)[- ]?part(?:ing)?\b(?! hair)", "middle part hair"),
    (r"\bhair (?:is )?(?:neatly |freshly |carefully |well )?combed\b(?! (?:back|over|forward|to))|\b(?:neatly|freshly|well)[- ]combed(?: hair)?\b", "neat side part hair"),
    (r"\bhair (?:is )?(?:stuck|plastered|sticking|clinging|glued) (?:to|on|across|over) (?:her|his|their|the) (?:sweaty |wet )?(?:face|forehead|head|neck|cheeks|skin|temples)\b|\bhair (?:matted|damp|wet|dripping|soaked) (?:with|from) sweat\b", "wet hair"),
    (r"\bhair (?:cut |cropped |chopped )(very short|short|long)(?: like an? (?:boy|man|soldier)(?:'s)?)?\b", lambda m: ("very short hair" if "like" in m.group(0).lower() or "very" in m.group(1).lower() else f"{m.group(1)} hair")),
    (r"\bhair like (?:a )?(?:flames?|fire)(?: ?\([^)]*\))?|\b(?:flaming|flame[- ]like|flame[- ]colou?red|fiery|burning) (?:red |orange )?hair\b|\bhair (?:of|made of|like living) (?:fire|flames?)\b", "flaming orange hair"),
    (r"\b(?:elaborate|intricate|complicated|formal) (?=updo\b(?! with))", ""), (r"\b(?:elaborate|elegant|intricate|complicated|formal) updo with (?:hair )?(?:ornaments|pins|sticks|jewels|decorations|combs|flowers)\b", "elegant updo"), (r"\b(?:hair ?pins|hair ornaments|hair sticks|kanzashi)\b", ""),
    (r"\b(?:hair|locks) (?:tucked |kept |hidden )?(?:in|under) an? (?:hair ?)?net\b|\bhair ?net\b", "white surgical cap"),
    (rf"\b(?:(?:one|the left|the right|left|right|half(?: of)?|one half of) )?(?:side )?(?:(?:his|her|the|their) )?head half[- ]shaved\b|\bhalf[- ]shaved(?: head)?(?= (?:{HUE} )?hair\b)|\bhalf[- ]shaved head\b", "undercut"),
    (r"\b(?:hair )?(?:buzzed|shaved|clipped|shorn) (?:short |close )?(?:on|at|to) (?:one|the one|the left|the right|both|the) (?:side|sides)\b", lambda m: "one side shaved" if re.search(r"(?i)\b(?:long|waist|shoulder|braids?|ponytail|curls|flowing)\b", m.string) else "undercut"),
    (r"\bfreshly shaved\b", "clean shaven"), (r"\b(?:walrus|bushy|big|thick) (?:moustache|mustache|'?tache)\b", "bushy moustache"), (r"\bdreads? with beads\b", "dreadlocks"),
)
_HIDES = re.compile(r"(?i)\b((?:[a-z-]+ ){0,2}(?:hat|cap|helmet|beanie|hood|turban|bandana|headscarf|scarf)) (?:almost |half |partly |barely |mostly |completely )?(?:hides?|hiding|covers?|covering|over(?! (?:(?:his|her|their|the|a) )?(?:[a-z]+ )?head\b)|conceal(?:s|ing))(?: most of)? (?:his |her |their |the |a )?(?=(?:[a-z-]+ ){1,5}?(?:hair|head|curls|braids?|bun|bob|baldness)\b)")


def _hair(text, params, notes):
    m = _HIDES.search(text)
    if m:  # "a mechanic whose cap hides ginger hair": the cap and the hair
        lead, _, hat = m.group(1).rpartition("whose ") if "whose " in m.group(1) else ("", "", m.group(1))
        text = re.sub(r"(?i)[,;]? ?(?:whose|with|his|her|their|a|an|the|and) *$", "", text[:m.start()] + lead).rstrip() + ", " + re.sub(r"(?i)^(?:whose|with|his|her|their|the|a|an) ", "", hat) + ", " + text[m.end():]

    pre, put = r"(?i),?\s*(?:\b(?:with|and|has|wears|wearing|she has|he has) )*", r" (?:(?:stuck|woven|tucked|braided|pinned|tangled|worn|tied) )?(?:in|into|through|behind|on|around|round) "
    text = re.sub(rf"{pre}(?:(?:fresh|wild|small|little|tiny|some|a few|many) )*((?:{HUE} )?)(?:(?:wild|spring|summer) ?)?(?:flowers|blossoms|roses|daisies){put}{_LOCKS}", r", \1flower crown", text)
    text = re.sub(rf"{pre}(?:(?:an?|one|single|the|big|large|small|little|fresh) )*((?:{HUE} )?)(?:flower|rose|hibiscus|daisy|lily|orchid|blossom|poppy|carnation|camellia|sunflower){put}{_LOCKS}", r", \1hair flower", text)
    text = re.sub(rf"{pre}(?:(?:an?|the|big|large|small|little|silk|satin|velvet) )*((?:{HUE} )?)(?:(?:silk|satin|velvet) )?(?:ribbons?|bows?){put}{_LOCKS}", r", \1hair ribbon", text)

    def things(m):
        _say(notes, f"'{m.group(0).strip(' ,')}': nothing can be put into the hair or the beard here, so it was left out. In a game it is a small prop on the head.")
        return m.group(1) or " "

    text = re.sub(rf"(?i)\b((?:hair|beard|braids?|moustache|mustache|locks|curls)) (?:with|and|full of) {_IN_HAIR}(?: (?:in|on|stuck in|woven into|tangled in) (?:it|them))?(?:{END})", things, text)
    text = re.sub(rf"(?i)(),?\s*(?:\b(?:with|and|has) )?\b{_IN_HAIR} (?:stuck |woven |tangled |caught )?(?:in|into) (?:his|her|the|their) (?:hair|beard|braids?|moustache|mustache)\b", things, text)
    for rx, new in _HEAD:
        text = re.sub(rx, new, text, flags=re.I)
    if "flaming orange hair" in text:  # red at the roots, yellow at the tips
        params |= {k: v for k, v in {"hair.dye_color": "#e8601a", "hair.dye": 1.0, "hair.ombre": .75, "hair.tip_color": "#ffc62e", "hair.root_length": .35, "hair.root_color": "#a81408"}.items() if k not in params}
        text = text.replace("flaming orange hair", "orange hair")
    return text


_WHERE = r"(?:(?:his|her|their|the|both|its) )?(?:hands?|fingers?|fingertips|face|cheeks?|forehead|nose|arms?|forearms?|chin|neck|knuckles|skin)"
_FACE = (  # (words, what stays in the sentence, controls, note)
    (r"(?:\b(?:with|has|and|wearing|wears) )*\b(?:an? |the )?(?:crown|circlet|ring) of (?:small |black |sharp )?horns\b", "", {"horns.style": "crown"}, None),
    (r"(?<=clown)(.{0,60}?),? (?:with|and|has|in) (?:an? |his |her )?(?:(?:chalk|pure|all|stark|powdered)[- ])?white(?:[- ](?:painted|powdered))? (?:face|skin|make-?up)\b(?! (?:paint|mask))|\bwhite[- ]faced (?=clown|mime|jester|geisha|pierrot)", r"\1", {}, None),
    (r"(?<=mime|isha|ster|rrot)(.{0,60}?),? (?:with|and|has|in) (?:an? |his |her )?(?:(?:chalk|pure|all|stark|powdered)[- ])?white(?:[- ](?:painted|powdered))? (?:face|skin|make-?up)\b(?! (?:paint|mask))", r"\1", {}, None),
    (r"\b(?:(?:chalk|ghost(?:ly)?|pure|all|stark|bone|deathly)[- ])?white face\b(?! (?:paint|mask|mark))|(?:\b(?:chalk|ghost(?:ly)?)[- ])?\bwhite[- ]faced\b", "very pale skin", {}, "A white face became very pale skin. A painted one: face_paint.design=mime or geisha."),
    (rf"\b(?:with |has )?(?:an? )?(?:very |bright |beet )?red[- ](?:faced?|in the face)\b|\b(?:ruddy|flushed|florid|beetroot)(?:[- ]faced| face| complexion| cheeks)?\b", "", {"skin.redness": .45, "skin.blush": .5}, None),
    (r"\b(?:rosy|red|pink|apple|ruddy|flushed)[- ]cheek(?:s|ed)\b", "", {"skin.blush": .8}, None),
    (rf"\bfrost[- ]?bit(?:ten|e)(?: (?:on )?{_WHERE}(?: and {_WHERE})?)?", "", {"skin.redness": .5, "skin.blush": .7, "skin.blotchy": .6, "lips.dry": .6}, "Frostbite became red, blotchy skin (skin.redness, skin.blotchy) and dry lips. Dark dead skin is not there."),
    (r"\b(?:cracked|chapped|split|dry|parched)(?:,? (?:and )?(?:cracked|chapped|bleeding|dry))? lips\b|\blips (?:are |is )?(?:cracked|chapped|dry)(?: and (?:cracked|chapped|dry))?\b", "", {"lips.dry": .9, "lips.lines": .5}, None),
    (rf"(?<!glowing )\b(?:black|dark|blackened|visible|bulging|blue)(?:,? (?:and )?[a-z]+)? veins(?: (?:on|across|under|all over|over|in|running (?:across|down|over)) {_WHERE})?\b|\bveins (?:are |turned |gone )?(?:black|dark|visible|showing)\b", "", {"marks.veins": 1.0}, None),
    (r"\b(?:drinker|drunkard|boozer|alcoholic)'?s'? (?:red )?nose\b|\bred(?:,? (?:swollen|bulbous|veiny))? nose\b|\bnose (?:is )?red\b", "", {"marks.rosacea": .5, "marks.capillaries": .6}, None),
    (r"\bskin (?:is |has |turned |gone |turning )*blue (?:from|with|in) (?:the )?cold\b|\bblue (?:with|from) (?:the )?cold\b", "bluish skin", {}, None),
    (rf"\b(?:(?:with|and|has|some|a bit of) )*(?:smears? of |smudges? of |traces of )?(soot|ash|coal dust|coal|charcoal)(?: stains?| smears?| smudges?| spots?)? (?:all )?(?:on|over|under|across) {_WHERE}(?:(?:,| and|, and) {_WHERE})*", "", {"marks.dirt": .7}, None),
    (rf"\b(?:(?:with|and|has|some|a bit of) )*(?:smears? of |smudges? of |traces of )?(engine oil|motor oil|oil|grease|ink|graphite)(?: stains?| smears?| smudges?| spots?)? (?:all )?(?:on|over|under|across) {_WHERE}(?:(?:,| and|, and) {_WHERE})*", "", {"marks.dirt": .45}, "'{0}' became dirt on the skin (marks.dirt)."),
    (r"\b(?:with |has |and )*(?:mud|dirt|clay|muck) (?:up to|to|up over) (?:his |her |the |their )?(?:elbows|knees|waist|ankles|neck|chin|thighs|shoulders)\b", "", {"marks.mud": .3, "outfit.mud": .5}, "Mud lies on all of the skin and the clothes (marks.mud, outfit.mud), not only up to one height."),
    (r"\b(?:in|having|going into) labou?r\b(?! (?:camp|party|union))", "", {"expression.mood": "pain"}, None), (r"\b(?:fat|flabby|chubby|big|thick|meaty|strong) arms\b", "", {"arms.size": .5}, None),
    (r"\b(?:gold(?:en)? )?kintsugi(?: (?:lines?|cracks?|seams|pattern|repairs?))?(?: (?:across|on|over|all over) (?:the|his|her|their) (?:face|cheeks?|skin))?|\bgold(?:en)? cracks (?:across|on|over|in) (?:the|his|her|their) (?:face|skin|cheeks?)\b", "", {"fantasy.glow": "cracks", "fantasy.glow_color": "#d9a441"}, "The gold lines became golden cracks (fantasy.glow=cracks, fantasy.glow_color); they run over all of the skin and shine a little."),
    (r"\b(?:lips?|mouth) (?:is |are )?scarred\b|\bscarred (?:lips?|mouth)\b", "scar on the lip", {}, None), (r"\blightning(?:[- ]shaped| bolt)? scar\b", "scar", {}, None),
    (r"\bkohl[- ]?(?:rimmed|lined|ringed|painted|darkened)? eyes\b|\beyes (?:are )?(?:lined|rimmed|ringed|painted|darkened|outlined) (?:with|in) (?:black )?kohl\b|\bkohl (?:a?round|on) (?:the|his|her|their) eyes\b", "", {"eyeliner.style": "kohl"}, None),
    (r"\b(?:sun|wind|weather)[- ](?:leathered|cured|dried|hardened|baked|beaten|burnished|creased)(?: (?:skin|face|and tanned))?\b|\bleathery(?: tanned| brown)? (?:skin|face)\b", "weathered tanned skin", {}, None),
    (r"\bsun[- ](?:browned|bronzed|darkened|tanned)(?: (?:skin|face))?\b", "tanned skin", {}, None),
    (rf"\bsunburn(?:t|ed)[- ](?:{_WHERE[:-1]}|shoulders|ears|back|scalp|chest))(?:(?:,| and) (?:nose|neck|arms|shoulders|ears|face|chest|cheeks))*\b", "sunburnt skin", {}, "Sunburn lies on face, neck, shoulders and arms together (marks.sunburn)."),
)
_EYE_GONE = re.compile(r"(?i),?\s*(?:\b(?:with|has|and|is) )*(?:(?:an?|his|her|the|one) )*(?:(?:missing|lost)(?: (?:his|her|the|an?|one))?(?: (left|right))? eye|(?:one )?(left|right)? ?eye (?:is )?(?:missing|gone|lost))\b(?:\s*\((?:eye ?)?patch\)|,? (?:covered (?:by|with|under)|with|behind|under|hidden (?:by|under)|and wears) an? (?:[a-z]+ )?(?:eye ?)?patch\b)?(?:, eye ?patch\b)?")
_ONLY_EYES = re.compile(rf"(?i),?\s*\b(?:(?:with|and) )?only (?:(?:his|her|the|their) )?((?:{HUE} )?)eyes (?:are |is )?(?:visible|showing|seen|free|to be seen|can be seen|uncovered|exposed)\b")


def registry_color(word):
    from . import registry

    return registry.named_color(word.strip().lower())


_FINGERS = re.compile(r"(?i),?\s*(?:\b(?:with|has|and|is) )*(?:missing (?:one|two|three|four|several|some|a few|a|an?|his|her)?(?: (?:left|right|little|ring|index))? ?(?:fingers?|toes?|ears?|thumb)|(?:one|two|three|four|several) (?:fingers?|toes?) (?:missing|gone))(?: (?:on|of) (?:one|his|her|the|both)(?: (?:left|right))? (?:hands?|foot|feet))?\b")
_CAST = re.compile(r"(?i),?\s*(?:\b(?:with|has|and|his|her|one|an?|the) )*(?:broken )?(leg|arm|foot|wrist|ankle|hand|neck) (?:is )?in (?:an? )?(?:plaster |white )?(cast|plaster|sling|splint|brace)\b|,?\s*(?:\b(?:with|has|and) )*an? (?:plaster cast|arm sling|neck brace|leg cast|arm cast|splint)(?: (?:on|around) (?:his|her|the)(?: (?:left|right|broken))? (?:leg|arm|wrist|ankle|foot|neck))?\b")
_PELT = re.compile(r"(?i)\b(?:an? |the |his |her )?(leopard|cheetah|jaguar|lion|tiger|bear|wolf|panther|zebra|sheep|goat|deer)[- ]?(?:skin|hide|pelt|fur)\b(?! (?:tone|pattern|print|colou?r|coat|jacket|boots|hat|cape|cloak|skirt|bikini|dress|rug|vest))(?=\s*(?:$|[,.;]|(?:over|around|across|on|draped|slung|and|with|as)\b))(?: (?:draped |slung |tied )?(?:over|around|across|on|as) (?:a |an |(?:his|her|one|the|their) )?(?:shoulders?|cape|cloak|back|body))?")


_SNAP = re.compile(r"(?i)(?P<pre>(?:\b(?:with|and|his|her|the|its|whose|has) )*\b(?P<c>left|right|one|both) (?:of (?:his|her|the|its) )?)?(?P<lead>\b(?:horns?|antlers?|tusks?)\b(?:(?! (?:and|with) )[^.;]){0,30}?),? (?:(?:and|with|but|of which) )*(?:the |his |her |its )?(?:(?P<a>left|right|one|both|two)(?: of them)?)?(?: one| horn| tusk)? ?(?:is |are |was )?(?:broken|snapped|chipped)(?: off)?\b(?! (?:horn|tusk|antler))"
                   r"|\b(?:break|snap|chip|saw|cut|knock)(?: off)? (?:(?:the |his |her |its )?(?P<b>left|right|one|both)(?: of (?:his|her|the|its))?|his|her|the|its|an?) (?P<what>horns?|antlers?|tusks?)(?: off)?\b")
_UNBROKEN = re.compile(r"(?i)\b(?:give (?:him|her|them|it) |make (?:his|her|the|its) |with |has )?(?:whole|unbroken|intact|complete|undamaged) (horns|tusks|antlers)\b|\b(?:repair|fix|mend|restore|regrow) (?:his|her|the|its) (?:broken |left |right )*(horns?|tusks?|antlers?)\b|\bmake (?:his|her|the|its) (?:broken |left |right )*(horns?|tusks?|antlers?) (?:whole|complete|intact)(?: again)?\b")


def _snap(text, params):
    """Horns, the left one broken; one horn broken off; snap off his right horn; give him whole horns"""
    if m := _SNAP.search(text):
        side, thing = (m.group("a") or m.group("b") or m.group("c") or "").lower(), (m.group("what") or m.group("lead")).lower()
        params["fantasy.broken_tusk" if thing.startswith("tusk") else "horns.broken"] = side if side in ("left", "right") else "both" if side in ("both", "two") or not side and re.match(r"\w+s\b", thing) else "right"
        text = text[:m.start()] + ("" if m.group("pre") else m.group("lead") or "") + text[m.end():]
    elif m := _UNBROKEN.search(text):
        params["fantasy.broken_tusk" if next(x for x in m.groups() if x).lower().startswith("tusk") else "horns.broken"] = "none"
        text = text[:m.start()] + text[m.end():]
    return text


def _face(text, params, notes):
    text = _snap(text, params)
    def eye(m):
        side = (m.group(1) or m.group(2) or "left").lower()
        if re.search(r"(?i)\beye ?patch\b", text.replace(m.group(0), " ")) is None:
            return f", {side} eye patch"
        return " "

    def eyes(m):
        medic = re.search(r"(?i)\b(?:surgeon|surgical|doctor|nurse|scrubs|dentist)\b", text)
        params["mask.item"] = "mask_medical_flat" if medic else "balaclava"
        return f", {m.group(1).strip()} eyes" if m.group(1).strip() else " "

    def pelt(m):
        params["back.item"] = "cape_fur"
        _say(notes, f"'{m.group(0).strip()}' became a fur cape (back.item=cape_fur).")
        return " "

    text = _PELT.sub(pelt, text) if not re.search(r"(?i)\b(?:folk|beast|furry|anthro)", text) else text
    text = _EYE_GONE.sub(eye, text)
    text = _ONLY_EYES.sub(eyes, text)
    if m := _FINGERS.search(text):
        _say(notes, f"'{m.group(0).strip(' ,')}': every hand, foot and head here is complete, so it was left out. An artificial hand is there: \"a metal left hand\".", "warning")
        text = text[:m.start()] + text[m.end():]
    if m := _CAST.search(text):
        _say(notes, f"'{m.group(0).strip(' ,')}': there are no casts, slings or splints here. Put one on as a prop in your game.", "warning")
        text = text[:m.start()] + text[m.end():]
    m = re.search(rf"(?i)\b(?:with )?(?:an? |his |her |the )?(?:face (?:is )?(?:painted )?|painted )(?:in )?(?:half )?({HUE})(?: ?/ ?| and | half |, )(?:half )?({HUE})(?: face(?: paint)?| on (?:his|her|the) face)?(?=\s*(?:$|[,.;]|and\b|with\b))", text)
    if m and (a := registry_color(m.group(1))) and (b := registry_color(m.group(2))):  # the face of a football fan
        params |= {"face_paint.design": "flag", "face_paint.color": a, "face_paint.color2": b}
        text = text[:m.start()] + " " + text[m.end():]
    for rx, new, controls, note in _FACE:
        if m := re.search(rx, text, re.I):
            if note:
                _say(notes, note.format(re.sub(r"(?i)^(?:with|and|has) ", "", m.group(0).strip(" ,"))))
            for k, v in controls.items():
                params.setdefault(k, v)
            text = text[:m.start()] + (m.expand(new) if new.startswith("\\") else new) + text[m.end():]
    return text


# ---------------------------------------------------------------- the whole person
_LIFE = (
    (r"\b(?:in|wearing|wears) (?:an? |the )?(?:simple |plain |elegant |fine |old |long )?(victorian|edwardian|regency|renaissance|tudor|elizabethan)(?:[- ](?:style|era|age))? (?:dress|gown|outfit|clothes|costume|attire|garb|clothing)\b", lambda m: f"from the {'renaissance' if m.group(1).lower() in ('tudor', 'elizabethan') else m.group(1)} era"),
    (r"(?-i:\b(?:ER|ICU|OR|A&E)\b) (?=(?:doctor|nurse|surgeon|physician|medic|resident|staff|head nurse)\b)", ""),
    (r"\bvisible (?=(?:seams?|panel lines|joints|circuits|wires|scars|tattoos|muscles|veins|ribs)\b)", ""),
    (r"\b(?:phoenician|carthaginian)\b", "Lebanese"), (r"\b(?:babylonian|mesopotamian|chaldean)\b", "Iraqi"), (r"\b(?:byzantine|minoan|mycenaean)\b", "Greek"), (r"\b(?:hittite|trojan)\b(?! horse)", "Turkish"), (r"\betruscan\b", "Italian"), (r"\b(?:parthian|sassanid|scythian)\b", "Iranian"), (r"\bkushite\b", "Sudanese"), (r"\baksumite\b", "Ethiopian"),
    (r"\bsiamese\b(?! (?:cat|twin))", "Thai"), (r"\byugoslav(?:ian)?\b", "Serbian"), (r"\b(?:saxon|frankish|visigoth)\b", "German"), (r"\bpictish\b|\bpict (?=warrior|woman|man|chief)", "Scottish "), (r"\b(?:gaulish|gallic)\b|\bgaul (?=warrior|woman|man|chief)", "French "), (r"\bnorman (?=knight|lord|lady|archer|warrior|soldier|nobleman|noblewoman|baron)", "French "), (r"\bhun (?=warrior|rider|horseman|archer|chief|leader|raider)", "Mongolian "),
    (r"\bphoenicia\b", "Lebanon"), (r"\b(?:babylon|babylonia|mesopotamia|sumer)\b", "Iraq"), (r"\bbyzantium\b", "Greece"), (r"\bcarthage\b", "Tunisia"), (r"\bnubia\b", "Sudan"),
    (r"\bmichelin[- ]star(?:red)?\b|\b(?:one|two|three)[- ]star(?=(?: [a-z]+)? (?:chef|cook))", ""), (r"\bdefen[cs]e (?=attorney|lawyer|counsel)", ""),
    (r"\b(?:fire|ice|water|earth|lightning|thunder|wind|storm|shadow|light|nature|stone|plant|psychic|electric) (?=(?:super ?)?(?:hero|heroine|villain|villainess)\b)", ""),
    (r"\b((?:one |his |her |a |left |right |the )*)(robot|robotic|cybernetic|cyborg|mechanical|artificial) eye(?: is)? glowing (HUE)\b".replace("HUE", HUE), r"\1glowing \3 \2 eye"),
    (r"\b(an?|the|old|young|female|male|woman|lady|former|retired|famous|crashed|stranded) (?:aviator|aviatrix|airman|airwoman|flyer|flier)\b(?! (?:sun)?(?:glasses|shades|goggles|jacket|cap|hat|helmet|frames|style))", r"\1 pilot"),
    (r"(?<![\d.,'])\b(1[89]|[2-9]\d) ?(?-i:([FM])|(?<=\d)([fm]))(?=\s*(?:$|[,.;:/|)]))", lambda m: f"{m.group(1)} years old, {'female' if (m.group(2) or m.group(3)) in 'Ff' else 'male'}"),
    (r"(?:^|(?<=[,;|/] )|(?<=[,;|/(]))(?-i:([FM]))[ ,/]{0,2}(1[89]|[2-9]\d)(?=\s*(?:$|[,.;:/|)]))", lambda m: f"{m.group(2)} years old, {'female' if m.group(1) == 'F' else 'male'}"),
    (r"\blike (?:an?|your|the|every(?:body|one)'?s) (?:[a-z]+ ){0,3}?(uncle|grandpa|grandfather|dad|father|brother|aunt|auntie|grandma|grandmother|mum|mom|mother|sister)\b(?! of)", lambda m: ("man" if m.group(1).lower() in ("uncle", "grandpa", "grandfather", "dad", "father", "brother") else "woman")),
    (r"\b(?:still|as always|always) (?=(?:big|strong|muscular|handsome|beautiful|slim|fit|broad|tall|huge|athletic)\b)", ""),
    (r"(?:^|(?<=[,;.] ))(massive|hulking|colossal|mountainous|gigantic)(?=\s*(?:$|[,;.]))", "huge muscular build"), (r"\b(massive|hulking|colossal|mountain of an?) (?=(?:man|woman|guy|warrior|brute|fighter|bouncer|bodyguard|soldier|orc|male|female)\b)", "huge muscular "),
    (r"\bbuilt like a (?:tank|fridge|refrigerator|house|bull|mountain|wardrobe|barn door|brick house|truck)\b", "huge muscular build"), (r"\bice[ -]?br(?:ea|a)ker\b", "ship"),
    (r"\b(?:hands|arms) (?:covered|smeared) (?:in|with) (?:oil|grease|soot)\b", "dirty hands"), (r"\bholzbein\b", "Holzbein, a wooden leg,"),
)
_SEEMS = (  # "like he slept in his clothes": what one sees of it
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:slept|been sleeping|sleeps) in (?:his|her|their|the|those) (?:clothes|suit|uniform|coat|car)", {"hair.messiness": .7, "outfit.creases": 1.0, "outfit.fade": .3, "outfit.dirt": .15, "marks.dark_circles": .4}, "wrinkled clothes, messy hair, dark circles"),
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:got(?:ten)? out of bed|woken? up|rolled out of bed|fallen out of bed)", {"hair.messiness": .75, "mood": "sleepy"}, "messy hair, sleepy"),
    (r"(?:has |had |have |'s )?(?:not|n'?t|never) slept (?:in|for) [a-z]+(?: [a-z]+)?", {"marks.dark_circles": .8, "under_eyes.bags": .5, "mood": "tired"}, "tired, dark circles"),
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:been (?:in|through) an? (?:fight|brawl)|lost a fight|been beaten(?: up)?|been mugged)", {"bruises": ["left eye", "jaw"], "hair.messiness": .6, "outfit.dirt": .3}, "bruises, messy hair, dirt"),
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:been through (?:hell|a war|the wars)|survived an? [a-z]+|crawled out of [a-z ]+?)", {"marks.dirt": .5, "outfit.torn": .4, "outfit.dirt": .6, "mood": "tired"}, "dirt, torn clothes, tired"),
    (r"(?:has |had |have |'s |'d )?(?:just )?seen a ghost", {"mood": "afraid", "skin.blush": -.4}, "afraid and pale"),
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:been )?(?:working|worked|labou?r(?:ed|ing)|running|ran|training|trained)(?: hard)?(?: (?:all day|for hours|a double shift|a marathon|all night))?", {"marks.sweat": .5, "marks.dirt": .2, "outfit.dirt": .25, "mood": "tired"}, "sweat, some dirt, tired"),
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:come|came|walked|been|stood) (?:in from |out of |in |through )?(?:the )?rain", {"hair.wetness": .9, "marks.wet": .5}, "wet hair and skin"),
    (r"(?:has |had |have |'s |'d )?(?:not|n'?t|never) (?:eaten|had a (?:decent |proper )?meal) (?:in|for) [a-z]+(?: [a-z]+)?", {"build": "very thin", "cheeks.hollow": .6}, "very thin, hollow cheeks"),
    (r"(?:has |had |have |'s |'d )?(?:just )?(?:won the lottery|won)", {"mood": "happy"}, "happy"), (r"(?:has |had |have |'s |'d )?(?:just )?(?:been crying|cried)(?: (?:all night|for hours))?", {"eyes.redness": .6, "mood": "sad", "eyes.tear_tracks": .3}, "red eyes, sad"),
)
_LOOKS_LIKE = re.compile(r"(?i)[,;]?\s*(?:\b(?:who|that|and|make|makes|making|let) )*(?:\b(?:he|she|they|him|her|them) )?(?:(?:always |a bit |slightly )?(?:look(?:s|ing)?|seem(?:s|ing)?|appear(?:s|ing)?)(?: (?:a bit|just|always))? )?(?:like|as if|as though) (?:he|she|they)(?= |'|\u2019)")
_PRINTS = re.compile(r"(?i),?\s*(?:\b(?:as|with|and|on|for|in|a|an|the|please) )*\b(?:sprite[- ]?sheets?|sprites?|turn-?arounds?|turn ?tables?|character sheets?|reference sheets?|model sheets?|transparent (?:background|png|bg)|(?:png|image) with alpha|alpha channel|no background|isolated on (?:white|transparent)|360 ?(?:degree)?s? view)\b")


def _person(text, params, notes):
    if m := re.search(r"(?i)\b(\d|one|two|three|four|five|six|seven|eight|nine)(?: and a half|\.5)? months?(?:'s)? (?=pregnant\b)", text):
        k = "zero one two three four five six seven eight nine".split()
        params["belly.pregnant"] = round(min(1.0, (int(m.group(1)) if m.group(1).isdigit() else k.index(m.group(1).lower())) / 9), 2)
        text = text[:m.start()] + text[m.end():]
    if m := _PRINTS.search(text):
        what = m.group(0).strip(" ,").lower()
        clear = re.search(r"transparent|alpha|no background|isolated", what)
        _say(notes, "A picture without a background: view_humanoid with \"transparent\": true (Python: picture(ch, \"x.png\", transparent=True)). A sprite sheet of a movement: animate_humanoid with \"motion\" and \"transparent\": true." if clear else
             "Frames of a movement in cells of the same size, without a background: animate_humanoid with \"motion\" and \"transparent\": true. All sides: view_humanoid with \"views\": [\"full:0\", \"full:90\", \"full:180\"] and \"transparent\": true." if re.search("sprite", what) else
             "One picture shows several sides when you ask for several views: view_humanoid with \"views\": [\"full:0\", \"full:45\", \"full:90\", \"full:180\"]. Frames of a movement: animate_humanoid with \"motion\".", "info" if re.search(r"[a-z]{3}", _PRINTS.sub(" ", text)) else "warning")
        text = _PRINTS.sub(" ", text)
        if clear and re.search(r"(?i)sprite|turn|sheet", m.string):
            _say(notes, "One picture shows several sides when you ask for several views: view_humanoid with \"views\": [\"full:0\", \"full:45\", \"full:90\", \"full:180\"]. Frames of a movement: animate_humanoid with \"motion\".", "warning")
    if m := _LOOKS_LIKE.search(text):
        for rx, controls, said in _SEEMS:
            if n := re.match(rf"(?i)\s*{rx}", text[m.end():]):
                for k, v in controls.items():
                    params.setdefault(k, v)
                _say(notes, f"'{(m.group(0) + n.group(0)).strip(' ,')}' became: {said}.")
                text = text[:m.start()] + " " + text[m.end() + n.end():]
                break
    for rx, new in _LIFE:
        text = re.sub(rx, new, text, flags=re.I)
    if re.search(r"(?i)\b(?:an?tar(?:c)?ti(?:c|ca)|arctic|polar|south pole|north pole|ice station|snow storm|blizzard|glacier)\b", text):  # a scientist in the snow wears no laboratory
        text = re.sub(r"(?i)\b(?:scientists?|researchers?|glaciologist|climatologist|meteorologist|biologist|geologist|station crew)\b", "polar researcher", text, count=1)
    return text


def _labels(text):
    """"the gaffer: 58, Scottish" is no key with a value"""
    def off(m):
        return m.group(0) if m.group(1).lower().strip("*_") in _LABELS else f"{m.group(1)}, "

    return re.sub(r"([A-Za-z][\w'\u2019*-]*)\s*:[ \t]+(?=\S)", off, text) if text.count(":") < 3 else text


# ---------------------------------------------------------------- family, and clothes like somebody else's
_WHO = r"(?P<who>(?:[A-Z][\w.\u2019'-]*?)(?: (?:von |van |de |of |the )?[A-Z][\w.\u2019'-]*?){0,3})"
_KIN = r"(?P<kin>twin(?: (?:sister|brother))?|(?:younger |older |elder |little |big |kid |baby |half[- ]?)?(?:sister|brother|sibling)|mother|father|mum|mom|dad|son|daughter|cousin|niece|nephew|aunt|uncle|grandmother|grandfather|grandson|granddaughter)"
_OF_KIN = (re.compile(rf"\b{_WHO}['\u2019]s (?:identical |fraternal |much |slightly )?{_KIN}\b(?!-in-law)"), re.compile(rf"\b(?:the |an? )?(?:identical |much |slightly )?{_KIN} (?:of|to) {_WHO}(?=\s*(?:$|[,.;:(]|(?:who|with|and|but|in|is)\b))"))
_ALIKE = re.compile(rf"(?:(?:,? ?\b(?:who|that|and|with|has|have) )*\b(?:looks?|looking|is|are)?(?: (?:just|exactly|very much|a lot|a bit|almost))?(?: like| similar to| identical to)|\bsame face as|\bresembl(?:es|ing)|\bthe spitting image of) (?:the )?{_WHO}(?=\s*(?:$|[,.;:(]|(?:who|with|and|but|in|is)\b))")
_SAME = re.compile(r"(?i)(?:,? ?\b(?:who|that|and|with|in|wears?|wearing|dressed in|has|have) )*(?:the |an? )?(?:same|identical|matching) (?P<what>outfit|uniform|clothes|clothing|costume|armou?r|dress|suit|gear|kit|robes?) (?:as|like|to) (?:(?:the|an?|our) )?(?P<who>[\w.'\u2019-]+(?: (?-i:[A-Z])[\w.'\u2019-]+){0,3})|,? ?\b(?:who is )?dressed (?:exactly |just )?like (?P<who2>(?-i:[A-Z])[\w.'\u2019-]+(?: (?-i:[A-Z])[\w.'\u2019-]+){0,3})")
_NOBODY = re.compile(r"(?i)\b(?:his|her|their|my|the captain's|the hero's) (?P<kin>twin(?: (?:sister|brother))?|(?:younger|older|elder|little|big|kid) (?:sister|brother))\b")
_WOMEN = ("sister", "mother", "mum", "mom", "daughter", "niece", "aunt", "grandmother", "granddaughter")
_MEN = ("brother", "father", "dad", "son", "nephew", "uncle", "grandfather", "grandson")
_OLDER = {"mother": 27, "father": 29, "mum": 27, "mom": 27, "dad": 29, "aunt": 25, "uncle": 25, "grandmother": 52, "grandfather": 54, "older": 4, "elder": 4, "big": 4, "younger": -4, "little": -4, "kid": -5, "baby": -6, "son": -28, "daughter": -28, "niece": -26, "nephew": -26, "grandson": -52, "granddaughter": -52}


def _saved(who, me=None):
    """A saved person by the whole name or by a part of it that only one has -> Character or None"""
    from . import api

    w = re.sub(r"['\u2019]s$", "", who).strip(" .").lower()
    if len(w) < 3:
        return None
    people = [p for p in api.saved() if str(p["name"]).lower() != str(me or "").lower()]
    hit = [p for p in people if str(p["name"]).lower() == w] or [p for p in people if set(re.findall(r"[\w'-]+", w)) <= set(re.findall(r"[\w'-]+", str(p["name"]).lower()))]
    if not hit:
        return None
    try:
        return api.create(api.read(hit[0]["file"]))
    except Exception:  # noqa: BLE001 - a broken file of somebody else is no reason to stop
        return None


@functools.lru_cache(maxsize=1)
def _looks():
    """The controls that make the likeness of a family, and those of the clothes"""
    from . import people, registry

    own = {k for g in ("beard", "makeup", "outfit", "tattoos", "scars", "pose") for k in people._in(g)}
    out = ("expression.", "marks.", "bruise.", "wrinkles.", "low_poly.", "cyber.", "fantasy.", "hair.", "body.", "belly.", "blood.")
    keep = ("hair.color", "hair.melanin", "hair.redness", "hair.texture", "hair.curl", "body.height")
    return [k for k in registry.params() if k in keep or k not in own and not k.startswith(out) and k not in ("identity.sex", "identity.age")], list(people._in("outfit"))


def _family(text, params, notes, name):
    from . import people, registry

    def clothes(m):
        who = m.group("who") or m.group("who2")
        ch = _saved(who, name)
        what = (m.group("what") or "clothes").lower()
        if ch is None:
            from . import roles

            job = roles.find(who.lower())[0]
            if job and job.role:
                return f", {who.lower()} {what if what not in ('clothes', 'clothing', 'gear') else 'uniform'}"
            _say(notes, f"'{who}' is nobody who was saved here, so the clothes are not copied. Save {who} first (create_humanoid with that name), then write \"the same {what} as {who}\".", "warning", "clothes")
            return " "
        v = registry.compact(ch.values)
        got = {k: v[k] for k in _looks()[1] if k in v}
        if v.get("outfit.look", "auto") in ("auto", "") and not any(k.endswith(".item") for k in got):  # chance chose the clothes: name them
            from . import api

            got |= {w["control"]: w["item"] for w in api.worn(ch) if str(w.get("control", "")).endswith(".item") and w["item"] in registry.params()[w["control"]].choice_ids}
        params.update(got)
        _say(notes, f"The clothes were copied from {ch.name}.", param="clothes")
        return " "

    text = _SAME.sub(clothes, text)
    m, kin = None, None
    for rx in _OF_KIN:
        if m := rx.search(text):
            kin = m.group("kin").lower()
            break
    likely = _ALIKE.search(text)
    who = m.group("who") if m else likely.group("who") if likely else None
    if m and likely and likely.start() > m.start():
        text = text[:likely.start()] + text[likely.end():]
    if not who:
        if n := _NOBODY.search(text):
            _say(notes, f"'{n.group(0)}': say whose, by the name of a saved person. \"Anna's {n.group('kin').lower()}\" gets the face of the family of Anna.", "warning")
            text = text[:n.start()] + ("a woman" if n.group("kin").lower().split()[-1] in _WOMEN else "a man" if n.group("kin").lower().split()[-1] in _MEN else "a person") + text[n.end():]
        return text
    ch = _saved(who, name)
    if ch is None:
        if m:
            _say(notes, f"'{who}' is nobody who was saved here, so there is no family likeness. Save {who} first, then make this person again.", "warning")
            sex = " woman" if kin.split()[-1] in _WOMEN else " man" if kin.split()[-1] in _MEN else " person"
            text = text[:m.start()] + sex + text[m.end():]
        return text
    word = (kin or "brother").split()[-1]
    years = next((v for k, v in _OLDER.items() if kin and k in kin.split()), 0)
    own = float(ch["identity.age"])
    sex = 0.0 if kin and word in _WOMEN else 1.0 if kin and word in _MEN else None
    if m:
        text = text[:m.start()] + (" woman" if sex == 0 else " man" if sex == 1 else " person") + text[m.end():]
    else:
        text = text[:likely.start()] + text[likely.end():]
        q = re.search(r"(?i)\b(?:the |an? )?(?:younger |older |elder )?(brother|sister|cousin|son|daughter) of\b", text)
        text = text.replace(q.group(0), " ") if q else text
    text = re.sub(r"(?i),?\s*\b(?:who |that |and )?(?:(?:she|he|they) )?(?:(?:looks?|looking) (?:a lot |just |exactly |very much |a bit )?like (?:her|him|them)|(?:with |has |have )?(?:the |an? )?(?:same|identical) face)\b", "", text)
    twin = "twin" in (kin or "") or not kin and not re.search(r"(?i)brother|sister|cousin", m.string if m else "")
    try:
        d = people.mix(ch, ch, 0) if twin else people.sibling(ch, seed=len(text) * 7919 % 99991, sex=sex, age=min(max(own + years, 18), 95))
    except Exception:  # noqa: BLE001
        return text
    v = registry.resolve(d)[0]
    base = registry.resolve({"params": {}, "seed": 0})[0]
    share = ("identity.african", "identity.asian", "identity.european", "identity.middle_eastern", "identity.south_asian", "identity.latin")  # a 0 counts too: chance would add a part
    params.update({k: v[k] for k in _looks()[0] if (k in share or v.get(k) != base.get(k)) and not (k == "body.height" and sex is not None and abs(sex - float(ch["identity.sex"])) > .5)})
    hue = r"(?:blond\w*|red|ginger|auburn|brunette|black|brown|gr[ae]y|white|silver|platinum|dark|light|copper|chestnut|pink|blue|green|purple|dyed|bleached)"
    said = lambda what: re.search(rf"(?i)\b{hue}\b(?:,? [a-z-]+){{0,3}}? (?:{what})\b|\b(?:{what})\b[^,.;]{{0,12}}\b{hue}\b", text)
    drop = (("hair.",) if said("hair|plaits?|braids?|bun|bob|curls|ponytail|pigtails|mane|locks|afro|dreadlocks") else ()) + (("eyes.color", "eyes.right", "eyes.central") if said("eyes?") else ())
    for k in [k for k in params if drop and k.startswith(drop) and k in _looks()[0]]:  # what is said here wins
        params.pop(k)
    if not re.search(r"(?i)\b\d\d\b|\byears? old\b|\bold\b|\byoung\b|\bteen|\bforties|\bfifties|\bthirties|\btwenties", text):
        params["identity.age"] = min(max(own + years, 18), 95)
    _say(notes, f"The face takes after {ch.name}, who is saved here{'' if twin else ' (another person of the same family)'}.", param="identity.face_seed")
    return text


# ---------------------------------------------------------------- how AIs write for all kinds of games: romance, heist, space opera, court intrigue, sports, wuxia, wrestling, haunted hotels ...
_PLACE_ROLE = re.compile(r"\b(village|town|city|harbou?r|port|dockside|castle|palace|temple|forest|mountain|desert|island|seaside|countryside|small[- ]town|neighbou?rhood|local|supermarket|airport|railway|theat(?:re|er)|circus|wasteland|back[- ]?alley|market|hotel|hospital|museum|school|university|college|starship|space ?station|monastery|abbey|mansion|motel|diner|casino|nightclub|royal|imperial|court|bank|corner) (?=([a-z-]+)(?: ([a-z-]+))?)")
_SHOPS = tuple((re.compile(f"(?:{rx})$", re.I), role) for rx, role in (
    (r"bakery|patisserie|(?:pastry|cake) shop", "baker"), (r"caf[eé]|coffee ?(?:shop|house|bar)|tea ?(?:room|house|shop)", "barista"), (r"bar|pub|nightclub|speakeasy", "bartender"), (r"tavern|inn|alehouse", "tavern keeper"), (r"book ?(?:shop|store)|library", "librarian"),
    (r"flower (?:shop|stall|stand)", "florist"), (r"garage|workshop|body shop|junkyard", "mechanic"), (r"farm|ranch|vineyard|orchard", "farmer"), (r"forge|smithy", "blacksmith"), (r"butcher'?s?(?: shop)?", "butcher"), (r"fish ?(?:market|stall|shop)", "fishmonger"), (r"tailor'?s?(?: shop)?", "tailor"),
    (r"salon|barber ?shop|beauty parlou?r", "hairdresser"), (r"tattoo (?:parlou?r|studio|shop)", "tattoo artist"), (r"restaurant|diner|bistro|(?:ramen|noodle) (?:shop|stand|bar)|food truck|trattoria|pizzeria", "cook"), (r"casino", "croupier"),
    (r"shop|store|grocery(?: store)?|kiosk|market stall|(?:antique|pawn|toy|corner|souvenir) ?shop", "shopkeeper")))
_RUNS = re.compile(r"(?:,? ?\b(?:who|and|she|he|they|that|now))*\s*\b(?:runs|owns|manages|keeps|operates|took over|works (?:at|in|behind the counter (?:at|of|in))) (?:(?:an?|the|her|his|their|own|family|family'?s|father'?s|mother'?s|small|little|tiny|cosy|cozy|local|old|corner|village|quiet|busy|popular|struggling|famous|best|only|cat|late-night|run-down|dusty|charming|seaside|harbou?r|neighbou?rhood) )*"
                   r"(bakery|patisserie|(?:pastry|cake|coffee|tea|book|flower|body|fish|tattoo|barber|ramen|noodle|antique|pawn|toy|corner|souvenir|butcher'?s?|tailor'?s?) ?(?:shop|house|bar|store|stall|stand|market|studio|parlou?r)|tea ?room|caf[eé]|bar|pub|nightclub|speakeasy|tavern|inn|alehouse|library|garage|workshop|junkyard|farm|ranch|vineyard|orchard|forge|smithy|salon|beauty parlou?r|restaurant|diner|bistro|food truck|trattoria|pizzeria|casino|shop|store|grocery|kiosk|market stall)\b(?: (?:on|at|in|near|by|of|down) (?:the |a )?[A-Za-z' ]{2,24}?(?=[,.;:]|$))?\s*(:?)", re.I)
_LIKE_TITLES = r"Earl|Duke|Baron|Mason|Hunter|Archer|Butler|Cook|Carter|Page|Abbot|Dean|Marshall?|Judge|Knight|Taylor|Cooper|Smith|Baker|Miller|Fisher|Shepherd|Gardner|Parker|Porter|Potter|Weaver|Major|Bishop|Prince|King"
_LIKE_THINGS = r"Tank|Bull|Rocky|Buck|Angel|Rose|Lily|Ivy|Violet|Ruby|Amber|Jade|Scarlett|Pearl|Olive|Hazel|Ginger|Sandy|Rusty|Dusty|Sunny|Stormy|Crystal|Raven|Robin|Wolf|Fox|Bear|Hawk|Falcon|Viper|Cobra|Tiger|Blade|Razor|Spike|Axe|Stone|Steele|Rocket|Dutch|Red|Brown|Black|White|Green|Gr[ae]y"
_CALLED = re.compile(rf"^((?:The |An? |the |an? )?(?:[A-Za-z'-]+ ){{0,3}}[A-Za-z'-]+) ({_LIKE_TITLES}|{_LIKE_THINGS})(?=\s*(?:[,:(]|$))")
_SPORT = {"swim": "swimmer", "swimming": "swimmer", "wrestling": "wrestler", "boxing": "boxer", "cheer": "cheerleader", "cheerleading": "cheerleader", "running": "runner", "skating": "figure skater", "figure skating": "figure skater", "gymnastics": "gymnast", "cycling": "cyclist", "surfing": "surfer", "ski": "skier", "skiing": "skier", "climbing": "climber", "dance": "dancer", "fencing": "fencer", "racing": "racing driver", "rowing": "rower"}
_SPORTS = r"basketball|football|soccer|rugby|ice hockey|hockey|volleyball|baseball|cricket|handball|tennis|lacrosse|golf|badminton|" + "|".join(sorted(_SPORT, key=len, reverse=True))
_TIED = r"(?:tied|pulled|pinned|swept|scraped|twisted|wound|gathered|put|drawn|combed|coiled|knotted|bound|slicked|styled|held|done|worn)"
_UPDO = r"(?:bun|braids?|plaits?|ponytail|pony tail|chignon|top ?knot|knot|updo|twist|pigtails|dreadlocks|crown braid)"
_FLOWER = r"gardenia|rose|lily|orchid|hibiscus|flower|blossom|daisy|camellia|magnolia|plumeria|sunflower|carnation|peony|poppy|lotus|dahlia|marigold|tulip|chrysanthemum"
_IN_MOUTH = r"(?:cigarettes?|cigars?|cigarillo|toothpicks?|lollipops?|chewing gum|bubble ?gum|gum|blade of grass|stalk of wheat|matchstick|joint|smoking pipe|corn ?cob pipe|pencil|flower|rose)"
_GENRES = (
    # who somebody is
    (r"^(?:the )?((?:[a-z-]+ ){0,2}[a-z-]+): ((?-i:[A-Z][a-z]+)(?: (?-i:[A-Z][a-z'-]+)){0,2}), (?=\d\d\b)", r"\2, \1, ", None, None),
    (r"\b(?:the |an? )?ghost of (?:an? |the )?(?=[a-z]+)", "ghost ", {"expression.mood": "sad"}, None), (r"\bheel (?=(?:manager|wrestler|champion)\b)", "", None, None), (r"\binside (?=(?:man|woman)\b)", "", None, None), (r"\b(?:the )?muscle of the (?:crew|gang|team|group|family)\b", "muscular bodyguard", None, None),
    (r"\b(\d+ ?(?:kg|kilos?|kilograms|pounds|lbs?)) of (?:pure |solid |raw |hard )*muscles?\b", r"\1, very muscular", None, None), (r"\bstep(?:mother|sister|daughter)\b|\bgodmother\b", "woman", None, None), (r"\bstep(?:father|brother|son)\b", "man", None, None), (r"\b(?:ruling|rules|governing|leading|leads|running (?:things|it all)) with an iron (?:fist|hand)\b", "", {"expression.mood": "stern"}, None),
    (r"\b(?:parisian|parisienne|breton|corsican|proven[cç]al)\b(?! (?:top|shirt|stripes?))", "French", None, None), (r"\b(?:venetian|milanese|florentine|neapolitan|sicilian|sardinian|tuscan)\b(?! mask)", "Italian", None, None), (r"\bviennese\b", "Austrian", None, None), (r"\b(?:bavarian|prussian|berliner)\b", "German", None, None), (r"\b(?:andalusian|catalan|basque|castilian)\b", "Spanish", None, None), (r"\b(?:texan|new yorker|californian)\b", "American", None, None), (r"\b(?:cantonese|shanghainese|manchu)\b", "Chinese", None, None), (r"\blondoner\b", "English", None, None),
    (r"\blittle red riding hood(?: as)?\b", "", None, None), (r"\bhalf (?:of )?(?:his|her|the) (?:jaw|face) (?:is )?(?:missing|gone|torn off|rotted away|hanging off)\b", "rotting flesh", None, None),
    (r"\b(?:the |an? )?(?:king|queen|emperor|empress|duke|duchess|pharaoh|sultan|prince|princess|baron|count|tsar|czar)'s (?!(?:guards?|crown|robes?|clothes|outfit|gown|cloak|daughter|son|sister|brother|mother|father|wife|widow|hand|champion|speech|head|eyes|hair)\b)(?=(?:[a-z-]+ ){0,2}[a-z-]+)", "a medieval ", None, None),
    (r"\bat (?:the )?(?:royal |imperial |french )?(?:court (?:of|in)|palace of|court at) versailles\b", "from France, 18th century,", None, None), (r"\b(?:at|of|in|from) (?:the )?(?:(?:royal|imperial|king'?s|queen'?s) )?court(?: of (?-i:[A-Z][\w']+)(?: (?-i:[A-Z][\w']+))?)?(?=\s*(?:[,.;:]|$))", "", None, None),
    (rf"\b({_SPORTS}) (?:team )?(?:captain|champion|legend|star|hero|heroine|hopeful|prodigy|diva|ace|pro|rookie|veteran)\b", lambda m: _SPORT.get(m.group(1).lower(), m.group(1) + " player"), None, None),
    (rf"\bcaptain of (?:the|an?|his|her) (?:[a-z]+ )?({_SPORTS}) team\b", lambda m: _SPORT.get(m.group(1).lower(), m.group(1) + " player"), None, None),
    (r"\b(raider|bandit|gang|biker|outlaw|thief|assassin|mercenary|smuggler|street|wasteland|junkyard|scrap|punk|rebel|pirate|warrior|hacker|biker gang|scavenger) (?:queen|princess|empress)\b", r"\1 woman", None, None),
    (r"\b(raider|bandit|gang|biker|outlaw|thief|assassin|mercenary|smuggler|street|wasteland|junkyard|scrap|punk|rebel|hacker|scavenger) (?:king|prince|emperor|lord|baron)\b", r"\1 man", None, None),
    (r"\b((?:imperial |royal |young |runaway )*(?:princess|queen|girl|woman|lady|duchess|noblewoman|heiress))\b,? (?:in disguise as|disguised as|dressed (?:up )?as|passing (?:for|as)|pretending to be|posing as) (?:an? )?(?:young )?(?:boy|man|lad|male [a-z]+)\b", "young woman", None, "'{0}' stays a woman; the clothes are the ones you name."),
    (r"\b(?:night|hotel|hall|bell|luggage) porter\b|\bbell(?:hop|boy|man)\b(?! uniform)|\blift ?boy\b|\bhotel (?:doorman|page)\b", "hotel receptionist", None, None),
    (rf"\b((?:faded |old |worn |shabby )?(?:{HUE} )?)(?:bellhop|bell ?boy|porter|doorman|lift ?boy|usher)(?:'s)? (?:uniform|livery|outfit|jacket)\b", r"black wool trousers, black derby shoes, \1uniform jacket", None, "There is no {0}: a uniform jacket with dark trousers stands in for it."),
    (r"\bmaknae\b", "Korean pop idol", None, None), (r"\b(?:idol group|boy ?band|girl ?group|girl ?band) (?=(?:korean )*pop idol)", "", None, None), (r"\b(?:leader|member|singer|star|frontman|face|rapper|dancer|visual) (?:of|in) (?:the|an?) boy ?(?:band|group)\b", "male pop idol", None, None), (r"\b(?:leader|member|singer|star|face|rapper|dancer|visual) (?:of|in) (?:the|an?) girl ?(?:band|group)\b", "female pop idol", None, None),
    (r"\bmutant (?=(?:man|woman|hunter|warrior|fighter|girl|boy)\b)", "", None, None), (r"\b(?:witcher)[- ]like\b", "", None, None),
    (r"\b(?:surprisingly|oddly|strangely|unexpectedly|deceptively|remarkably|totally|utterly|absolutely|thoroughly|genuinely|incredibly|insanely|unusually|permanently|perpetually|eternally|secretly) (?=[a-z])", "", None, None),
    (r"\b(?:burnt|burned|sun-?burnt|sunburned) neck\b", "sunburnt skin", None, None), (r"\b(?:tiny|small|little|thin|old|frail) and bent\b", "tiny, hunched", None, None), (r"\bbent (?:over |double )?(?:by|with|from) (?:old )?(?:age|years|work)\b|(?<=, )bent(?=,|$)|\bbent (?:back|posture)\b", "hunched", None, None),
    # hair
    (rf"\b(?:gr[ae]y|silver|white)[- ](?:streaked|flecked|peppered|tinged|threaded|shot),? ((?:[a-z-]+ ){{0,2}})(hair|braids?|curls|locks|dreadlocks|bob|mane)\b", r"\1\2 with a few grey strands", None, None), (r"\b(?:gr[ae]y|silver|white)[- ](?:streaked|flecked|peppered) (beard|moustache|mustache|stubble|goatee)\b", r"salt and pepper \1", None, None),
    (r"\b(hair|curls|locks|braids?|bob) (?:streaked|flecked|peppered|shot(?: through)?|threaded|laced) with (?:gr[ae]y|silver|white)\b", r"\1 with a few grey strands", None, None),
    (r"\b(dreadlocks|dreads|locs|box braids|cornrows|twists|curls|afro|mohawk) (?:tied|pulled|held|bound|gathered) (?:back|up|together)(?: (?:with|by|in) (?:an? )?(?:[a-z]+ ){0,2}(?:rag|cloth|strip|string|cord|bandana|band|ribbon|scrunchie|strap|tie))?\b", r"\1", None, None),
    (r"\b(?:braided crown|braid crown|crown of braids|crown braids?|halo braid|milkmaid braids?|heidi braids?)\b|\bbraids? (?:wrapped|wound|pinned|coiled) (?:a?round|on) (?:top of )?(?:her|his|the) head\b", "crown braid", None, None),
    (rf"\b{_TIED}(?: (?:back|up|away|together|high|low))*(?: (?:loosely|neatly|tightly|messily|hastily|simply|elegantly))? (?:in|into) (?=(?:an? )?(?:[a-z-]+ ){{0,3}}{_UPDO}\b)", "in ", None, None),
    (r"\bhair (?:is )?(?:pinned|gathered|tucked|hidden|pushed|stuffed|bound|swept|piled)(?: up)? (?:under|underneath|beneath|into|inside|in|by) (?=(?:an? |the |her |his )?(?:[a-z' -]+ ){0,3}(?:crown|tiara|veil|cap|hat|hood|scarf|headscarf|turban|beanie|helmet|bonnet|wimple)\b)", "hair in a low bun, ", None, None),
    (r"\b(?:wild|untamed|crazy) (?=(?:[a-z]+ ){0,2}(?:hair|curls|mane)\b)", "messy ", None, None), (r"\btwin[- ]?tails\b", "pigtails", None, None), (r"\bteased (?=(?:[a-z]+ ){0,2}hair\b)", "voluminous ", None, None), (r"\bsoft (?=(?:[a-z]+ ){0,3}(?:hair|bob|curls|waves|locks)\b)", "", None, None),
    (r"\bpastel (?=(?:lavender|lilac|mint|peach)\b)", "", None, None), (r"\b(?:finger|marcel) waves\b|\bvictory rolls\b", "wavy bob", None, None), (r"\bhigh[- ]top fade\b|\bhi[- ]top fade\b", "high top hair", None, None), (r"\bhigh coiled updo\b|\bcoiled updo\b", "chignon", None, None),
    (rf"\b({HUE}) (?:and|/) ({HUE}) (?:split|half[- ]and[- ]half|half)[- ]?dyed hair\b", r"split dyed \1 and \2 hair", None, None), (rf"\b(box braids|braids|locs|dreadlocks|ponytail|pigtails|bob|curls|mohawk|twists|undercut|cornrows|bun) with (?=(?:[a-z]+ ){{1,2}}(?:tips|ends|roots|streaks|highlights)\b)", r"\1 hair with ", None, None),
    (r"\b(\w+) curls\b(?=[,.;])", r"\1 curly hair", None, None), (r"\b(?:rag )?curlers in (?:his|her|the) hair\b|\bhair (?:in|full of) (?:curlers|rollers)\b", "grey curly hair", None, "There are no curlers: curly hair stands in for them."),
    (r"\b((?:hair|braids?|curls|locks|dreadlocks|bob|mane|ponytail|bun|afro)),? (?:with|and|has|showing) (?:only )?(?:an? )?(?:few|couple of|handful of) (?:fine |first |stray |thin )?(?:gr[ae]y|silver|white)(?:ing)? (?:strands?|hairs?|streaks?|threads?|wisps)\b", r"\1", {"hair.grey": .2}, None),
    (r"\bshaved sides (?:with|and) (?=(?:an? )?(?:[a-z]+ ){0,3}mohawk\b)", "", None, None), (r"\bslick (?=(?:[a-z-]+ ){0,2}bob\b)", "sleek ", None, None),
    # faces, looks, moods
    (r"\b(?:little |small |glitter |glittery |tiny )*(star|heart)s?(?:[- ]shaped)?(?: stickers?| gems?| decals?)? (?:under|around|below|beneath|on) (?:his|her|the|one|both) (?:eyes?|cheeks?)\b", lambda m: "" if not _SAID.update(design=m.group(1).lower()) else "", None, "'{0}' became face paint (face_paint.design)."),
    (r"\b((?:kind|friendly|warm|tired|old|blue|brown|green|grey|gray|dark) )?(?:wrinkled|crinkled|crinkly|crinkling) eyes\b", r"\1eyes, crow's feet", None, None), (r"\bstubborn chin\b", "strong chin", None, None), (r"\bheavy kohl\b|(?<=, )kohl(?=,|$)", "", {"eyeliner.style": "kohl"}, None),
    (r"\b(?:graceful|elegant|model|catwalk) pose\b", "", {"pose.name": "contrapposto"}, None), (r"\b(?:heroic|superhero) pose\b", "", {"pose.name": "hero"}, None), (r"\bsubdermal (?=horns)", "small ", None, None),
    (r"\bfull[- ]arm ((?:[a-z]+ )?)tattoos\b|\b((?:[a-z]+ )?)tattoo sleeves\b", lambda m: f"{m.group(1) or m.group(2) or ''}tattoos on both arms", None, None), (r"\b((?:sleeve )?tattoos?) of (?:botanical|floral|flower|plant|leaf|vine)s?(?: (?:drawings?|illustrations?|patterns?|designs?|motifs?|sketches))?\b", lambda m: ("rose tattoos on both arms" if "sleeve" in m.group(1).lower() else "rose " + m.group(1)), None, "The tattoo roses stand for flowers and plants."),
    (r"\b(?:(?:calm|quiet|cold|dark),? )?(?:piercing|penetrating|intense|burning|blazing|fierce|fiery|smouldering|smoldering|unblinking) (?:gaze|stare|glare|look|eyes)\b(?! (?:blue|green|colou?r))", "", {"expression.mood": "focused"}, None),
    (r"\b(?:(?:cold|hard|icy|dark),? )?(?:icy|frosty|glacial|cold|steely|stony|hard|ruthless|merciless|pitiless|cruel|heartless|calculating|unforgiving|withering) (?:gaze|stare|glare|look|glance|eyes)\b", "", {"expression.mood": "stern"}, None),
    (r"\b(?:dead|blank|vacant|empty|hollow|lifeless|glassy|thousand[- ]yard) (?:stare|gaze|look)\b", "", {"expression.mood": "neutral", "eyes.opening": -.15}, None), (r"\b(?:shifty|sly|scheming|sneaky|darting|untrusting|distrustful) (?:eyes|look|gaze|glance)\b", "", {"expression.mood": "suspicious"}, None),
    (r"\b(?:twinkling|sparkling|merry|laughing|smiling|warm-hearted) eyes\b", "", {"expression.mood": "friendly"}, None), (r"\broll(?:ing|s) (?:his |her |their )?eyes\b", "", {"expression.mood": "annoyed"}, None),
    (r"\b(?:slight|faint|small|subtle|thin) (?=(?:knowing|wry|crooked|sly|mysterious|cruel|cold|sad|shy|smug|warm|friendly|gentle|mocking|bitter) (?:smile|smirk|grin)\b)", "", {"expression.strength": .4}, None),
    (r"\b(?:barely (?:there|visible)|ghost of an?|hint of an?|trace of an?|suggestion of an?|faint) (?=(?:[a-z]+ )?(?:smile|smirk|grin)\b)", "slight ", None, None), (r"\b(?:wistful|bittersweet|rueful|melancholic|nostalgic) (?:little |slight |half )?smile\b", "", {"expression.mood": "thoughtful", "expression.mouthSmileLeft": .35, "expression.mouthSmileRight": .35}, None),
    (r"\b(?:with )?(?:no|without(?: any)?|zero) (?:facial )?expression(?: (?:at all|whatsoever|on (?:his|her) face))?\b|\b(?:deadpan|poker ?face(?:d)?|stone[- ]faced)\b", "neutral expression", None, None),
    (r"\b(?:commanding|imposing|authoritative|regal|dignified|magnetic|confident) (?:presence|bearing|aura|air)\b", "", {"expression.mood": "determined"}, None), (r"\b(?:menacing|intimidating|threatening|sinister|ominous) (?:presence|bearing|aura|air)\b", "", {"expression.mood": "stern"}, None),
    (r"\bjowly\b|\bheavy jowls\b|\bsagging jowls\b", "", {"cheeks.jowls": .65}, None), (r"\bflattened nose\b|\bsquashed nose\b", "flat broken nose", None, None), (r"\bcracked lips\b", "dry lips", None, None), (r"\bcruel lips\b", "lips", None, None),
    (r"\bweasell?y\b|\bweasel[- ]faced\b", "thin pointed face", None, None), (r"\b(?:half )?skull (?:face ?paint|painted (?:on|over|across) (?:his|her|the) face)\b|\bface ?paint(?:ed)? (?:like|as|of) an? skull\b", "", {"face_paint.design": "skull"}, None),
    (r"\bhair (?:up |held |clipped |tied |gathered )*(?:in|with) an? (?:big |large |tortoiseshell )?claw clip\b", "hair in a french twist", None, None), (r",? *(?:\b(?:with|and) )?(?:an? )?(?:[a-z]+ )?widow'?s peak(?: hairline)?\b", "", {"hair.widows_peak": .7}, None),
    (rf"\b(?:two[- ]toned? hair,? |(?<=hair, )|(?<=hair ))half (blonde?|platinum|ginger|{HUE})(?: and|,)? half (blonde?|platinum|ginger|{HUE})\b(?! (?:man|woman|person|elf|orc))", r"split dyed \1 and \2 hair", None, None), (rf"\bhalf (blonde?|platinum|ginger|{HUE})(?: and|,)? half (blonde?|platinum|ginger|{HUE}) hair\b", r"split dyed \1 and \2 hair", None, None),
    (r",? *\b(?:with|and) (?:(?:the|neatly|closely|tightly|both|his|her) )*(?:shaved|buzzed|clipped|undercut) (?:sides?|temples)\b(?! and)", "", {"hair.fade": "undercut"}, None), (r",? *\b(?:with|and) (?:(?:the|neatly|closely|tightly|both|his|her) )*(?:faded|tapered) (?:sides?|temples)\b(?! and)", "", {"hair.fade": "mid"}, None),
    (r"\b(\w+) claw (?:scars?|marks?) (?:across|on|over|down) (?:his|her|the|one) (?:face|cheek|eye)\b", "scar on the cheek, scar on the eyebrow", None, None), (r"\bclaw (?:scars?|marks?)\b", "scars", None, None),
    (r"\bmossy (?=green)", "olive ", None, None), (r"\bleafy (?=green)", "leaf ", None, None), (r"\b(?:inky|sooty|coal|pitch|raven) (?=black\b)", "", None, None), (r"\bmilky (?=white\b)", "", None, None), (r"\bcoppery (?=red\b)", "copper ", None, None), (r"\bfreckles like [a-z]+\b", "freckles", None, None),
    # clothes
    (r"\b(changshan)\b", "kimono", None, "!There is no {0} in the wardrobe: a kimono, the nearest cut, stands in for it."),
    (r"(?<!tattoo of a )(?<!tattooed )\b(?:(?:heavy|big|large|small|simple|wooden|ornate|pectoral) )*(gold|golden|silver)? ?(?:cross|crucifix)(?: (?:necklace|pendant|chain))?(?: (?:on a chain|a?round (?:his|her|the) neck|on (?:his|her) chest))?(?=\s*(?:[,.;]|$|and\b))(?! (?:tattoo|earrings?))", lambda m: "silver chain" if (m.group(1) or "").lower() == "silver" else "gold chain", None, "!There is no {0} in the wardrobe: a plain chain stands in for it."),
    (r"\b(harbou?r|dock|port|dockside) (woman|man|girl|lad|lass)\b", r"dock worker, \2", None, None), (r"\b(factory|mill) (woman|man|girl|lad|lass)\b", r"factory worker, \2", None, None), (r"\bmarket (woman|man|wife)\b", r"market seller, \1", None, None),
    (rf"(?<!long )(?<!short )(?<!curly )(?<!length )(?<!wavy )\bmessy (?=(?:{HUE} )?hair\b)", "tousled ", None, None),
    (r"\bjewell?ed (?=crown)", "golden ", None, None), (r"\b(gown|dress|robes?|cape|cloak|doublet|tunic|jacket|coat|corset|uniform) (?:richly |heavily |finely )?embroidered (?:with|in) (?=(?:gold|silver|red|white|black|blue|green)\b)(\w+)(?: threads?| embroidery| patterns?)?\b", r"\1 with \2 trim", None, None),
    (r"\b(gown|dress|robes?|cape|cloak) with (?:an? )?(?:(?:high|stiff|stand(?:ing)?[- ]?up|mandarin|dramatic|big|large|wide|tall) )+collar\b", r"\1", None, None), (r"\btuxedo shirt\b", "dress shirt", None, None), (r"\blayers? of (?=shawls?|scarves)", "", None, None), (r"\bheld (?:up|together) (?:with|by) (?:an? |old |some )*(?:rope|string|cord|tape|safety pins?|suspenders)\b|\bmade (?:out )?(?:of|from) (?:scrap|junk|old|spare)(?: [a-z]+)?\b", "", None, None),
    (r"\b(camera|binoculars|stethoscope|headphones|goggles|whistle|lanyard|medals?|necklace|pendant|scarf) (?:hanging )?(?:a?round|on|from) (?:his|her|the) neck\b", r"\1", None, None), (r"\b(newspaper|books?|umbrella|folder|box|flashlight|torch|lantern|notebook|clipboard|map|briefcase|bouquet) (?:tucked )?(?:under (?:his|her|one) arm|in (?:his|her|one) hands?)\b", r"\1", None, None),
    (r"\b(?:hugging|clutching|carrying|holding) (?:an? |her |his |the )?(?:[a-z]+ )?(?:books?|notebook|diary)\b", "", {"pose.name": "read"}, "'{0}' became the pose read, which shows an open book."), (r",?\s*(?:with )?(?:an? )?(?:[a-z]+ )?pocket square\b", "", None, "!'{0}': there are no pocket squares."), (r"\b(?:[a-z]+ )?towel (?:a?round|over|on) (?:his|her|the) (?:neck|shoulders?)\b", "", None, "!{0}: there are no towels in the wardrobe."),
    (r"\b(?:in|wearing) an? victorian (?:dress|gown)\b", "", {"outfit.look": "victorian_dress_her"}, None), (r"\bvictorian dress\b", "victorian gown", None, None), (r",? *\b(?:with |and )?(?:an? )?(?:blonde? )?(?:money piece|face[- ]framing highlights)\b", "", {"hair.streaks": .4, "hair.streak_style": "face"}, None), (r",? *\b(?:with |and )?frosted tips\b", "", {"hair.ombre": .35, "hair.tip_color": "#e6cf9a"}, None), (r"\bjewelled\b", "jeweled", None, None), (r"(?<![\w-])(?:tall|high) (?=(?:[a-z]+ ){0,2}boots\b)", "knee-high ", None, None), (r"\bdress uniform\b", "uniform", None, None), (rf"\b(uniform[^,.;]{{0,20}}) with (?:an? )?({HUE}) collar\b", r"\1 with \2 trim", None, None),
    (r"\b(?:an? )?chest (?:full of|covered (?:in|with)|heavy with) medals\b|\brows? of medals\b", "medals", None, None), (r",? with (?:leather |suede )?elbow patches\b|,? with (?:the |his |her )?collar turned up\b|,? straining at the (?:buttons|seams)\b|,? pulled low(?: over (?:his|her) (?:eyes|face|brow))?\b|,? on a chain(?= *(?:,|$))|,? with a (?:high )?(?:slit|side slit|thigh slit)\b", "", None, None),
    (r"\b(shirt|blouse|robes?|jacket|vest|tunic|kimono) (?:worn )?(?:half[- ])?(?:open|unbuttoned|undone) (?:at|to|over|across|down to) (?:the|his|her) (?:chest|waist|navel|collar|neck|belly)\b", r"\1", None, None),
    (r"\b(?:championship|title|winner'?s|wrestling|champion'?s?) belt\b", "gold western belt", None, "There is no championship belt: a belt with a big buckle stands in for it."), (r"\b(?:floral |quilted |flowery )?house ?coat\b", "floral bathrobe", None, None),
    (r"\b(?:ripped |torn |black |white |red )*fishnets? (?:sleeves|arm ?warmers)\b", "", None, "!There are no separate sleeves: {0} was left out."), (r"\bfishnets\b(?! (?:tights|stockings|gloves|top|shirt))", "fishnet tights", None, None),
    (r"\b(?:big |football |leather |spiked |metal |worn |one )*(?:shoulder|knee|elbow|shin|wrist) (?:pads?|guards?)(?: with [a-z]+)?\b", "", None, "!{0}: there are no single pads or guards in the wardrobe. armor.item has leather and plate armour."),
    (r"\b(?:name|id) ?(?:tag|badge|card)s?\b", "", None, "!{0}: there are no badges. Print on a garment instead: top.print_text."), (r"\bquarterstaff\b", "wooden staff", None, None), (r"\bwalking stick\b", "walking cane", None, None), (r"\b(basket|cane|umbrella) (?:on|over|in) (?:his|her) (?:arm|hand|elbow)\b", r"\1", None, None),
    (rf"(?<![\w-])(?:an? |the )?((?:{HUE} )?)(?:single |big |fresh |silk )?(?:{_FLOWER}) (?:tucked |pinned |worn |stuck |braided )?(?:in|into|behind) (?:his|her|the|one) (?:hair|ear|braid|bun|updo)\b", r"\1hair flower", None, None),
    (r"\b((?:[a-z-]+ ){0,4})hair (?:is |worn |that is )?half[- ]?(?:tied|pulled|pinned|gathered|put|way)? ?-?(?:tied |pulled )?(?:up|back)\b", r"\1half-up hair", None, None),
    (r"\b((?:[a-z-]+ ){0,4})hair (?:down |falling |reaching |cut )?to (?:the |his |her )?(shoulders?|chin|jaw)\b", lambda m: f"{'shoulder' if m.group(2)[0] == 's' else 'chin'}-length {re.sub('(?i)^long |(?<= )long ', '', m.group(1))}hair", None, None),
    (r"\b(dirt|soot|mud|flour|oil|grease|grime|ash|blood) (?:smudges |smears |streaks )?on (?:his|her|the|their) (?:cheeks?|nose|forehead|chin)\b", r"\1 on the face", None, None),
    (rf"\blong ((?:{HUE} )?)skirt\b", r"\1long full skirt", None, None),
    (r",?\s*\b(?:playing|strumming|plucking|tuning|holding) (?:an? |the |his |her )?(?:[a-z]+ )?(lute|harp|lyre|flute|violin|fiddle|drum|drums|piano|accordion|banjo|trumpet|saxophone|cello)\b", "", None, "!There is no {1} here: held.item has an electric guitar, other instruments come from your game."),
    (r",?\s*\b(?:shading|shielding) (?:his|her|the) eyes(?: with (?:one|an?|his|her|the) (?:[a-z]+ )?hand)?(?: (?:from|against) the sun)?\b", "", {"pose.name": "salute"}, "Of all poses the salute has the hand at the brow, so it stands in for {0}."),
    (r"\baxe (?:slung |resting )?(?:over|on|across) (?:the|his|her) shoulders?\b", "axe", None, None), (r"\b(singing|screaming|shouting|speaking|yelling|roaring) into (?:an? |the |his |her )(?:[a-z]+ )?mic(?:rophone)?\b", r"\1, microphone", None, None),
    (r"\b(?:crossbow|cricket bat|baseball bat|magic wand|wand|fan in (?:his|her) hand|gourd at (?:his|her) belt)\b(?: (?:slung |strapped |tucked |hanging )?(?:on|over|across|at|in|under|from) (?:the |his |her )(?:back|shoulders?|belt|hands?|hips?|arm))?", "", None, "!{0}: things for the hand come from your game; the exported files have attachment points on hands, belt and back."),
    (rf",?\s*\b(?:(?:with|and|an?|the|his|her|unlit|half-smoked|lit|burning|smoking|chewing|on|holding|biting|sucking) )*{_IN_MOUTH} (?:(?:is |hanging |dangling |tucked |clamped |stuck )*(?:in|between|at|behind|from) (?:the |his |her )?(?:corner of )?(?:his |her |the )?(?:mouth|lips|teeth|ear|fingers))\b|,?\s*\b(?:chewing|sucking|smoking|puffing)(?: on)? (?:an? |the |his |her |some )?(?:[a-z]+ )?{_IN_MOUTH}\b|(?<=,)\s*(?:an? )?(?:cigars?|cigarettes?)(?=\s*(?:,|$))", "", None, "!{0}: nothing is held in the mouth, behind the ear or between the fingers here. Attach it in your game to the points head or grip_right."),
    (r",?\s*\b(?:polishing|wiping|drying|cleaning|rinsing|filling|pouring|serving) (?:an? |the |some )?(?:[a-z]+ )?(?:glass|mugs?|tumbler|beers?|drinks?|cocktails?|whisk\w+)(?: of [a-z]+)?\b", "", None, "'{0}' is something for a motion of your game and was left out."),
    (r",?\s*\b(?:making|giving|showing|flashing|throwing) (?:an? |the )?(?:peace|victory|v) ?-?sign\b", ", waving", None, "There is no peace sign among the poses: a wave stands in for it."),
)
_SAID = {}
_BARE_FACE = re.compile(r"(?i)\b(?:sharp|strong|square|chisell?ed|angular|defined|soft|weak|narrow|cut)(?: and [a-z]+)? jaw(?:line)?\b|\b(?:boy|lad|schoolboy|teenager|teen)\b(?! ?(?:band|group|scout))|\b1[89][ -]year[ -]old\b")
_BEARDED = re.compile(r"(?i)beard|stubble|moustache|mustache|goatee|whisker|sideburn|shav|five o'?clock|soul patch|mutton")
_CLERGY = re.compile(r"(?i)\b(?:cardinal|bishop|archbishop|pope|(?<!high )priest|abbot|vicar|reverend)\b(?!s)")


_STRANDS = re.compile(r"(?i),? *(?:\b(?:with|and|has|having) )?(?:\b(?:some|a few|subtle|bold|chunky|dyed|faded|fading|thin|thick) )*\b(?P<c>(?:(?:dark|light|bright|deep|pale|neon|pastel|electric|hot|icy|ice|platinum|honey|baby|royal) )?[a-z]+)(?:[- ](?:colou?red|dyed|dipped|tinted))? (?P<w>tips|ends|streaks|highlights|lowlights|roots)\b(?: (?:in|through|on|of|at|throughout) (?:his|her|their|the) (?:hair|ends|front|bangs|fringe|temples|curls|braids|locs))?")
_HEAD_OF_HAIR = re.compile(r"(?i)\b(?:hair\w*|bob|braids?|locs|dreadlocks|ponytail|pigtails|curls|mohawk|twists|undercut|cornrows|bun|mullet|shag|pixie|afro|waves|quiff|fringe|bangs|blonde?|brunette|redhead)\b")


def _strands(text, params):
    """"blond hair with pink tips", "a black bob with blue highlights": the colours of single strands, which no other rule looks for in a sentence"""
    from . import words

    for m in list(_STRANDS.finditer(text))[::-1]:
        c, what = m.group("c").lower(), m.group("w").lower()
        if not _HEAD_OF_HAIR.search(text[:m.start()]) and not re.search(r"(?i)hair|curls|braids|locs", m.group(0)):
            continue
        near = re.split(r"[,;.]", text[:m.start()])[-1]
        worn = [x.end() for x in re.finditer(r"(?i)\b(?:jacket|coat|dress|shirt|armou?r|suit|robe|cape|cloak|uniform|boots|vest|hoodie|gown|tunic|scarf|bodysuit|leotard)\b", near)]
        if worn and worn[-1] > max([x.end() for x in _HEAD_OF_HAIR.finditer(near)], default=0) and not re.search(r"(?i)hair|curls|braids|locs", m.group(0)):
            continue  # a black jacket with red highlights
        hue = words._strand_hue(c) if c not in ("dark", "light") else {"dark": "#2a1d16", "light": "#d8b47a"}[c]
        if not hue:
            continue
        if what in ("streaks", "highlights", "lowlights") and re.search(r"(?i)\b(?:chunky|thick|bold)\b", m.group(0)):
            params.setdefault("hair.streak_style", "chunky")
        for k, v in ({"hair.ombre": .55, "hair.tip_color": hue} if what in ("tips", "ends") else {"hair.root_length": .4, "hair.root_color": hue, "hair.root_natural": False} if what == "roots" else {"hair.streaks": .4, "hair.streak_color": hue}).items():
            params.setdefault(k, v)
        text = text[:m.start()] + text[m.end():]
    return text


def _genres(text, params, notes):
    """Titles, places and turns of phrase of all kinds of stories -> plain words. The rules are general; add a line when a sentence of a new kind of game comes out wrong."""
    from . import roles

    def shop(m):
        job = next((r for rx, r in _SHOPS if rx.match(m.group(1))), None)
        rest = text[:m.start()] + " " + text[m.end():]
        has = roles.find(rest)[0].role
        return (f", {job}," if job and has in (None, "civilian", "mother", "father", "grandmother", "grandfather", "widow") else " ") + " "

    def place(m):
        known, a = roles.names(), roles._name
        near, wide = m.group(2), f"{m.group(2)} {m.group(3) or ''}".strip()
        if a(f"{m.group(1)} {near}") in known or a(f"{m.group(1)} {wide}") in known:
            return m.group(0)
        return "" if a(near) in known or a(wide) in known else m.group(0)

    if m := _CALLED.match(text):  # "Old trucker Earl", "Bouncer Tank": a name and no nobleman, no garment
        title, before = re.fullmatch(_LIKE_TITLES, m.group(2)), m.group(1).split()[-1]
        if (before[:1].islower() or not title and len(m.group(1).split()) <= 2) and roles.find(m.group(1))[0].role:
            text = m.group(1) + text[m.end():]
    text = re.sub(r"(?i)(?:\b(?:the|an?) )?(?:\bproud )?\b(?:owner|proprietor|proprietress) of (?=(?:an?|the|her|his) )", "who runs ", text)
    text = re.sub(r"(?i),? *\b(?:(?:proud|a|an|the|and|local) )*((?:[^\W\d_][\w']* )?[^\W\d_][\w']*) (?:owner|proprietor|proprietress)\b( of (?=\d\d\b))?", lambda m: m.group(0) if roles._name(m.group(0).strip(" ,")) in roles.names() or not (w := next((x for x in (m.group(1), m.group(1).split()[-1]) if any(rx.match(x) for rx, _ in _SHOPS)), None)) else f"{'' if w == m.group(1) else ' ' + m.group(1).split()[0]}, who runs the {w}{', ' if m.group(2) else ''}", text)
    text = _RUNS.sub(shop, text)
    text = _PLACE_ROLE.sub(place, text)
    if m := re.search(r"\b[Vv]eteran (?=((?:[a-z-]+ ){0,2}[a-z-]+))", text):  # a veteran wrestler was in no war
        if (r := roles.find(m.group(1))[0].role) and r not in ("soldier", "war_veteran", "civilian"):
            text = text[:m.start()] + text[m.end():]
    land = re.search(r"\b(?!(?:English|Spanish|French) (?:teacher|lesson))[A-Z][a-z]+(?:ese|ish|ian|ean|can)\b|\bfrom [A-Z]", text)
    if not land and (m := re.search(r"(?i)\bk-?(?:pop|drama)\b|\bmaknae\b", text)):
        text = text[:m.start()] + "Korean " + text[m.start():]
    elif not land and (m := re.search(r"(?i)\bj-?(?:pop|rock)\b|\bvisual kei\b", text)):
        text = text[:m.start()] + "Japanese " + text[m.start():]
    if _BARE_FACE.search(text) and not _BEARDED.search(text) and not {"beard", "beard.style", "facial_hair"} & set(params or {}) and re.search(r"(?i)\b(?:he|his|man|male|boy|lad|guy|son|brother|prince|mr|heir|jaw|jawline)\b", text):  # what is described must be seen, and a boy has no full beard by chance
        params["beard.style"] = "none"
    if _CLERGY.search(text):
        text, n_ = re.subn(r"(?i)\b(?:(?:and|with|an?) )?(?:[a-z]+ )?(?:skull ?cap|zucchetto|mitre|miter|biretta)\b", "", text)
        if n_:
            _say(notes, "There is no skullcap and no mitre in the wardrobe, so the head stays bare.")
        text = re.sub(r"(?i)\brobes?\b", "cassock", text)
    if re.search(r"(?i)\b(?:luchador|lucha libre)\b", text):
        text = re.sub(r"(?i)\b(?:wrestling |full[- ]head |lucha )?mask\b", "balaclava", text)
    text = _strands(text, params)
    if re.search(r"(?i)\b(?:19[2-6]\d(?:s)?|twenties|thirties|forties|fifties|noir)\b", text):  # the day dress of 1947 is no gown
        text = re.sub(r"(?i)(?<!evening )(?<!wedding )(?<!ball )(?<!night )(?<!dressing )(?<!hospital )(?<!bridal )\bgown\b", "evening gown", text)
    _SAID.clear()
    for rx, new, controls, note in _GENRES:
        for m in list(re.finditer(rx, text, re.I))[::-1]:
            said = re.sub(r"(?i)^(?:with|and|has|an?|the) ", "", m.group(0).strip(" ,"))
            if note:
                _say(notes, note.lstrip("!").format(f"'{said}'", *(g or "" for g in m.groups())), "warning" if note[0] == "!" else "info")
            for k, v in (controls or {}).items():
                params.setdefault(k, v)
            text = text[:m.start()] + (new(m) if callable(new) else m.expand(new) if "\\" in new else new) + text[m.end():]
    if "design" in _SAID:
        params.setdefault("face_paint.design", _SAID.pop("design"))
    return re.sub(r"\s+([,.;:])", r"\1", re.sub(r"(?:,\s*){2,}", ", ", text)).strip(" ,") if text else text


# ---------------------------------------------------------------- the ways in
def _clean(text):
    text = re.sub(r"\(\s*\)", " ", text)
    text = re.sub(r"\s*,(?:\s*(?:and|with)?\s*,)+", ",", re.sub(r"[ \t]{2,}", " ", text))
    return re.sub(r"\s+([,.;])", r"\1", text).strip(" ,;")


def hear(text, params, notes, name=None):
    """A description of a person -> the sentence without remarks; controls that are certain go into params, what was left out into notes"""
    if re.search(r"(?i)\b(?:katana|samurai sword)s?\b", text) and not re.search(r"(?i)\b(?:no|without(?: a| his| her)?) (?:katana|samurai sword)", text):
        params.setdefault("belt.item", "belt_katana")  # a kimono brings no belt, but the sword stays
    elif re.search(r"(?i)\b(?:katana|samurai sword)\b", text):
        params.setdefault("belt.item", "none")
    was = str(text)
    text = sayings.before(was.replace("\u2019", "'").replace("\u2018", "'"), params, notes)
    text = _family(_labels(_genres(text, params, notes)), params, notes, name)
    text = _person(text, params, notes)
    text = _garments(text, params, notes)
    text = _face(_hair(text, params, notes), params, notes)
    bare = re.search(r"(?i)\b(?:no shirt|shirtless|bare[- ]chest(?:ed)?|without (?:a )?shirt)\b", text) and not re.search(r"(?i)\b(?:wo)?m[ae]n\b|\b(?:fe)?male\b|\bgirl\b|\blady\b|\bmother\b|\bqueen\b|\b(?:amazon|witch|nymph|dryad|mermaid|valkyrie|nun|maid|nurse|bride|ballerina|geisha)\b|(?<!l)ess\b", text)
    if text == was and not (bare and not any(rx.search(was) for rx in _HIM)):
        return was
    text = _clean(text)
    he, she = (rx.search(was) for rx in _HIM)
    if bool(he) != bool(she) and not any(rx.search(text) for rx in _HIM):  # "ink on his fingers" is gone, that it is a man is not
        text += ". He." if he else ". She."
    elif not he and not she and bare:
        text += ". He."
    return text if re.search(r"[A-Za-z]{2}", text) else "a person"


_WORN = rf"(?:[a-z-]+ ){{0,3}}?(?:{G}|hood|veil|wig|beard|moustache|mustache|stubble|make-?up|necklace|chain|earrings?|ring|bracelets?|watch|jewell?e?ry|badge|crown|wreath|armou?r|backpack|bag|eye ?patch|stethoscope)"
_OFF = (  # ways to take something off -> "take off the ..."
    (rf"\btake (the|his|her|their|that|this) ({_WORN}) off\b", r"take off the \2"),
    (rf"\b(?:he|she|they)(?:'s| has| have)? (?:just )?(?:takes?|took|taken|pulls?|pulled|removes?|removed) (?:off )?(?:the |his |her |their )?({_WORN})(?: off)?\b", r"take off the \1"),
    (rf"\b(?:he|she|they)(?:'s| has| have)? (?:just )?(?:shaved?|shaves|trimmed|cut)(?: off)? (?:the |his |her |their )((?:[a-z-]+ ){{0,2}}(?:beard|moustache|mustache|stubble|goatee|sideburns))(?: off)?\b", r"take off the \1"),
    (rf"\bshave (?:off )?(?:the |his |her |their )?((?:[a-z-]+ ){{0,2}}(?:beard|moustache|mustache|stubble|goatee|sideburns))(?: off)?\b", r"take off the \1"),
    (rf"(?:^|(?<=[,.;] )|(?<=\band )|(?<=\bbut ))(?:now |the |his |her |their |with (?:the |his |her |their )?)*({_WORN}) (?:is |are |comes |should come |goes )?off(?: now| please)?(?=\s*(?:$|[,.;!]|and\b))", r"take off the \1"),
    (r"(?:^|(?<=[,.;] )|(?<=\band ))(?:(?:the|his|her|their|with|pull|push|put|lower|raise|lift|open) )*(mask|face mask|visor|veil|goggles|hood|scarf|balaclava|bandana)(?: (?:is |are )?(?:pulled |pushed |put |pushed back |lowered |raised |lifted ?)?(?:down|up|back|open)(?: (?:on|onto|over|under|around|to) (?:the |his |her |their )?(?:forehead|head|chin|neck))?)(?: now| please)?(?=\s*(?:$|[,.;!]|and\b))",
     lambda m: "add a hood" if m.group(1).lower() == "hood" and re.search(r"(?i)\bup\b", m.group(0)) else f"take off the {m.group(1)}"),
    (r"\b(?:the |his |her |their )?(goggles|glasses|sunglasses|mask|visor) (?:back )?(?:over|on|in front of) (?:his|her|their|the) (?:eyes|face|nose|mouth)\b(?: now| again)?", r"add \1"),
    (rf"\b(?:he|she|they)(?:'s| is| are) (?:now |also )?(?:wearing|in) ((?:an? |some |his |her )?(?:[a-z-]+ ){{0,4}}?{G})(?: (?:underneath|under(?: (?:it|that|the [a-z]+))?|below|beneath(?: it)?))?\b", r"add \1"),
    (rf"\b((?:[a-z-]+ ){{0,3}}?{G}) (?:underneath|below|beneath)(?: it)?(?=\s*(?:$|[,.;]))", r"\1"),
)
_ONES = re.compile(rf"(?i)\b((?:swap|replace|exchange|trade|switch|change) (?:out )?(?:the |his |her |their )?((?:[a-z-]+ ){{0,2}}?)({G})s? (?:for|with|to|by|into) (?:an? |some |the )?(?:[a-z-]+ ){{0,4}}?)ones?\b")
_CANNOT = re.compile(rf"(?i)[,;]?\s*(?:\b(?:and|make|the|his|her|their|with|please) )*({G}) (?:should be|must be|needs to be|has to be|is|a bit|slightly|more|to be|worn)?\s*((?:(?:a bit |much |slightly |fully |half |more )?(?:open|unbuttoned|buttoned(?: up)?|closed|zipped(?: up)?|unzipped|shorter|longer|undone)(?:,? and |, )?)+)(?=\s*(?:$|[,.;!]))")
_EVERYWHERE = re.compile(r"(?i)(?:,|\band\b|\bwith\b|\s)+(?:some |lots of |more )?(flour|mud|blood|dust|dirt|paint|snow|ash|soot|sweat|oil|grease|sand|water|ketchup|sauce|chocolate) (?:everywhere|all over(?: (?:the place|him|her|them|himself|herself|his clothes|her clothes))?)\b")
_MOODY = re.compile(r"(?i)\b(?:a (?:bit|little|lot)|much|slightly|even|far) more (tired|angry|sad|happy|scared|afraid|worried|friendly|serious|nervous|confident|relaxed|bored|sleepy|drunk|proud|surprised|suspicious|determined|exhausted|annoyed|cheerful|stern|evil|smug)\b")
_HIM = re.compile(r"(?i)\b(?:he|him|his|himself)\b"), re.compile(r"(?i)\b(?:she|her|hers|herself)\b")


_WHOLE = r"(?i)^\s*(?:please |now |can you |could you )*(?:%s)[\s.!?]*$"
_ELSEWHERE = tuple((re.compile(_WHOLE % rx), say) for rx, say in (  # a whole wish that is no change of the person -> where it belongs
    (r"(?:export|save|download|convert|send)(?: (?:him|her|them|it|this|the (?:character|person|model)))?(?: (?:as|to|into|for|in) .+)?", "Files for a game are another step: export_humanoid, in Python api.export(person, folder, engine=\"unity\"). Engines: unity, unreal, godot, roblox, vrm, three, babylon, blender. Formats: glb, fbx, vrm, blend, abc."),
    (r"(?:zoom|pan)\b.*|(?:move|rotate|turn|spin|tilt|orbit) (?:the )?(?:camera|view)\b.*|(?:rotate|turn|spin) (?:him|her|them|it)(?: (?:(?:a bit |slightly )?(?:to|towards) (?:the |his |her )?(?:left|right|side|back|front|camera|viewer)|around|round|sideways|away|left|right|(?:by )?\d+ ?(?:degrees?|deg|°)?))?|(?:show|view|see|look at)(?: me)? (?:him|her|them|it|the (?:face|back|side|person|character))(?: from .+| closer| up close)?|close-? ?up(?: (?:of|on) .+)?", "That is the picture, not the person: view_humanoid, in Python api.picture(person, \"a.png\", views=(\"face\", \"full:90\", \"full:180\")). The number is the side one looks from: 90 is the side, 180 the back."),
    (r"(?:undo|revert|go back|roll back|take (?:that|it) back)\b.*", "There is no undo word: every change makes a new person, so go on from the one before, or name what should be different: \"blue shirt again\" is \"blue shirt\"."),
    (r"(?:give|add)(?: (?:him|her|them|it))? (?:an? )?(?:[a-z]+ )?(?:voice|sound|speech)|(?:make|let) (?:him|her|them|it) (?:talk|speak|sing|say .+)", "There is no sound here, a voice comes from your game. The lips can move to English text: animate_humanoid."),
    (r"(?:make )?(?:him|her|them|it) (?:invisible|see-?through|disappear)", "Nobody can be invisible here: hide the mesh or fade its material in your engine."),
    (r"(?:make |let )?(?:him|her|them|it) (?:fly|hover|levitate|float)(?: .+)?", "There is no flying pose or motion: move the figure through the air in your engine. The nearest pose is pose.name=jump."),
))
_LIMB = re.compile(r"(?i)\b(?:remove|cut off|chop off|take off|amputate|take away|lose) (?:his |her |the |their |one |an? )?((?:left |right )?(?:arm|leg|hand|foot|ear|eye|finger|head)s?)\b")
_STAR = re.compile(r"(?:\b(?:make|making) (?:him|her|them|it) )?\b(?:look(?:s|ing)? )?(?:a bit |exactly |just |very much )?like (?P<who>[A-Z][a-z]+(?: (?:de |von |van |the )?[A-Z][\w'-]+)+)")
_CHILD = re.compile(r"(?i)\b(?:an? |the )?(?:(?:small|little|young) )?(?:child|kid|toddler|baby|infant|minor|schoolchild)\b(?: of (?:[1-9]|1[0-7])\b)?|\b(?:[1-9]|1[0-7])[- ]years?[- ]old\b|\baged? (?:to |of )?(?:[1-9]|1[0-7])\b(?! (?:years|percent|%|up))")


def wish(text, params, notes, has=None):
    """A change in words: taking off and putting on, "one", "him" -> the ways that words.edit_to_params knows"""
    was = str(text)
    text = sayings.wish(was.replace("\u2019", "'").replace("\u2018", "'"), params, notes, has)
    if not text.strip(" ,.!"):
        return ""
    for rx, say in _ELSEWHERE:
        if rx.match(text):
            _say(notes, say, "warning", "changes")
            return ""
    if m := _LIMB.search(text):
        part = m.group(1).lower()
        _say(notes, f"Every body here is complete, so the {part} stays. " + (f"An artificial one is there: \"a metal {part}\". " if re.search(r"(?:arm|leg|hand|eye)$", part) else "") + "To hide it, scale its bone to 0 in your engine.", "warning", "changes")
        text = text[:m.start()] + text[m.end():]
        if not text.strip(" ,.!"):
            return ""
    if (m := _STAR.search(text)) and _saved(m.group("who")) is None:
        _say(notes, f"'{m.group('who')}': likenesses of real people and known characters are not made. Describe what you see instead, for example \"square jaw, straight nose, short brown hair\".", "warning", "changes")
        text = text[:m.start()] + text[m.end():]
        if not text.strip(" ,.!"):
            return ""
    if m := _CHILD.search(text):
        params["identity.age"] = 18.0
        _say(notes, f"'{m.group(0).strip()}': everybody here is an adult, 18 is the youngest. The age was set to 18.", "warning", "identity.age")
        text = re.sub(r"(?i)^\s*(?:make|turn) (?:him|her|them|it)(?: into)?\s*$", "", text[:m.start()]) + text[m.end():]
        if not text.strip(" ,.!"):
            return ""
    doing = {"run": "running", "walk": "walking", "dance": "dancing", "jump": "jumping", "wave": "waving", "sit": "sitting", "sit down": "sitting", "kneel": "kneeling", "crouch": "crouching", "stand": "standing", "lie down": "lying on the back", "point": "pointing", "cheer": "cheering", "pray": "praying", "bow": "bowing", "fight": "fighting"}
    text = re.sub(rf"(?i)^\s*(?:animate|make|show|let|have) (?:him|her|them|it) ({'|'.join(sorted(doing, key=len, reverse=True))}|[a-z]+ing)\b", lambda m: doing.get(m.group(1).lower(), m.group(1)), text)
    him, her = _HIM[0].search(text), _HIM[1].search(text)
    if has is not None and bool(him) != bool(her) and not re.search(r"(?i)\b(?:man|woman|male|female|boy|girl|lady)\b", text) and abs(float(has.get("identity.sex", 0) or 0) - (1 if him else 0)) > .8:
        params["identity.sex"] = 1.0 if him else 0.0
        _say(notes, f"'{(him or her).group(0)}': this person was a {'woman' if him else 'man'} and is a {'man' if him else 'woman'} now. identity.sex={0 if him else 1} takes that back.", param="identity.sex")
    if (m := re.search(r"(?i)\bsame (guy|man|dude|bloke|lad|woman|girl|lady)\b", text)) and has is not None and "identity.sex" not in params:
        sex = 1.0 if m.group(1).lower() in ("guy", "man", "dude", "bloke", "lad") else 0.0
        if abs(float(has.get("identity.sex", 0) or 0) - sex) > .8:
            params["identity.sex"] = sex
    if m := re.search(r"(?i),?\s*\b(?:(?:with|on|a|the|his|her|make|change|put|it|to|jersey|shirt|squad|back|player|kit|new) )*(?:number|no\.|nr\.?|#) ?(\d{1,2})(?: (?:on|to|for) (?:the |his |her |their )?(?:back|shirt|jersey|chest|front|kit|top))?(?=\s*(?:$|[,.;!]))", text):
        params |= {"top.print": "number", "top.print_text": m.group(1)}  # "jersey number 10"
        if re.search(r"(?i)\bback\b", m.group(0)):
            params["top.print_place"] = "back"
        text = text[:m.start()] + " " + text[m.end():]
    text = re.sub(r"(?i)\b(?:clean|tidy|smarten|spruce) (?:him|her|them) up(?: (?:a bit|a little))?(?: for (?:the |his |her |an? )?[a-z]+)?", "clean her up", text)
    if has is not None and has.get("outfit.look") == "samurai":
        text = re.sub(r"(?i)\b(?:the |his |her |a )?(?:samurai )?helmet\b(?! off)", "kabuto", text)
    if has is not None and (has.get("outfit.look") == "samurai" or str(has.get("armor.item")) not in ("auto", "none", "None")):
        text = re.sub(r"(?i)\b(?:the |his |her |a )?(?:face ?|half )mask\b(?! off)", "samurai mask", text)
    text = _labels(text)
    text = re.sub(r"(?i)^\s*(?:the )?same (?:guy|man|woman|girl|person|character|one|lady|dude)(?: again)?,? (?:but|just|only|now|with|and)\s+", "", text)
    text = _person(text, params, notes)
    text = _EVERYWHERE.sub(lambda m: f", covered in {m.group(1).lower()}", text)
    for rx, new in _OFF:
        text = re.sub(rx, new, text, flags=re.I)
    text = _tuck(_ONES.sub(lambda m: m.group(1) + m.group(3), text), params)
    if "outfit.tuck" in params and not text.strip(" ,.!"):
        return ""
    if has is not None and has.get("hat.item") == "hood_monk" and re.search(r"(?i)\btake off the (?:[a-z-]+ ){0,3}?(?:coat|jacket|parka|hoodie|anorak|raincoat)\b", text):
        params["hat.item"] = "none"  # the hood goes with it
    if m := _CANNOT.search(text):
        _say(notes, f"'{m.group(0).strip(' ,')}': a garment cannot be opened, closed or shortened. Another cut is another garment: find(\"{m.group(1).lower()}\", kind=\"clothes\").", "warning", "clothes")
        text = text[:m.start()] + text[m.end():]
    text = _MOODY.sub(lambda m: f"look {m.group(1)}", text)
    text = _garments(text, params, notes)
    text = _face(_hair(text, params, notes), params, notes)
    text = re.sub(r"(?i)\s+(?:now|please|again|instead|then)(?=\s*(?:$|[,.;!]))", "", text)
    return _clean(text) if text != was else was


# ---------------------------------------------------------------- JSON
_SAME_KEY = {"npc type": "role", "npc": "role", "npc role": "role", "unit type": "role", "unit": "role", "character role": "role", "job title": "role", "npc class": "role", "function": "role", "age range": "age", "age group": "age", "apparent age": "age", "approximate age": "age",
             "state": "mood", "status": "mood", "current state": "mood", "mental state": "mood", "emotional state": "mood", "default emotion": "mood", "nation": "ethnicity", "home country": "ethnicity", "birthplace": "ethnicity", "born in": "ethnicity", "from": "ethnicity",
             "hair accessory": "hat", "hair accessories": "hat", "headgear": "hat", "headpiece": "hat", "colors": "outfit color", "colours": "outfit color", "palette": "outfit color", "color palette": "outfit color", "colour palette": "outfit color", "color scheme": "outfit color",
             "kit": "clothes", "strip": "clothes", "attire style": "clothes", "wears": "clothes", "distinguishing features": "description", "distinctive features": "description", "features": "description", "visual description": "description", "visual": "description", "visuals": "description"}
_PITCH = re.compile(r"(?i)^\s*(?:goal ?keeper|goalie|keeper|(?:cent(?:er|re)|left|right|full|wing)?[- ]?(?:back|half|mid|forward|winger|midfielder|defender)|striker|defender|winger|midfielder|forward|sweeper|libero|number 10|cb|lb|rb|st|gk|cm|cdm|cam|lw|rw)\s*$")
_NUMBER = ("jersey number", "shirt number", "squad number", "kit number", "player number", "back number")


def keys(flat, notes, relative=False, inside=False):
    """{"npc_type": "nurse", "scrubs_color": "maroon", "position": "centre back"}: keys that nobody has, but everybody understands"""
    from . import registry, words

    P, out = registry.params(), {}
    flat = sayings.flat_keys(flat, P, notes) if not inside else flat
    plain = lambda k: re.sub(r"[_\s.-]+", " ", str(k)).strip().lower()
    known = lambda k, v: k in P or words.meaning(k, v)[0] is not None
    pitch = any(plain(k) in ("position", "playing position", "field position") and isinstance(v, str) and _PITCH.match(v) for k, v in flat.items())
    for k, v in flat.items():
        if k in P or k.startswith("_"):
            out[k] = v
            continue
        q = plain(k)
        if q in _NUMBER and str(v).strip().lstrip("#").isdigit():
            out |= {"top.print": "number", "top.print_text": str(v).strip().lstrip("#")}
        elif pitch and q in ("position", "playing position", "field position"):
            out.setdefault("role", "goalkeeper" if re.search(r"(?i)goal|keeper|gk", v) else "footballer")
        elif known(k, v) and q not in ("state",):
            out[k] = v
        elif q in _SAME_KEY and v not in (None, "", [], {}):
            new = _SAME_KEY[q]
            if isinstance(v, (list, tuple)) and new in ("outfit color", "description"):
                v = (" and " if new == "outfit color" else ", ").join(map(str, v))
            if q in ("hair accessory", "hair accessories") and isinstance(v, str) and "hair" not in v.lower():
                v = f"hair {v}" if re.search(r"(?i)\b(?:band|clip|pin|ribbon|bow)\b", v) and len(v.split()) == 1 else re.sub(r"(?i)\b(?:big|large|small|cute) (?=bow|ribbon)", "", v).replace("bow", "hair ribbon")
            if q in ("kit", "strip") and isinstance(v, str) and pitch:
                v = re.sub(r"(?i)\b(?:home|away|third) kit\b", "football shirt", v)
                v = re.sub(r"(?i)\bstripes(?= football shirt$)", "striped", re.sub(r"(?i)^(football shirt) (.+)$", r"\2 \1", v))
            if q in ("kit", "strip") and isinstance(v, str) and pitch and re.search(r"(?i)\bstrip(?:ed|es)\b", v):  # the shirt of the role takes the colours, the stripes are said as controls
                hues = words._colours(v)[0]
                out |= {"top.pattern": "stripes"} | ({"top.pattern_color": hues[1][1]} if len(hues) > 1 else {})
            if new in out or new in flat:
                new = new if new == "description" and new not in out else None
            if new:
                out[new] = v
                notes.append({"level": "info", "param": k, "message": f"'{k}' was read as '{new}'."})
            else:
                out[k] = v
        elif (m := re.fullmatch(r"(.+?) colou?r", q)) and isinstance(v, str) and re.search(rf"(?i)(?:^| )(?:{G}|scrubs|hijab|belt|bow ?tie|armou?r)$", m.group(1)):
            c = out.get("clothes", flat.get("clothes"))
            c = [c] if isinstance(c, (str, dict)) and c else list(c or [])
            if not any(isinstance(x, dict) for x in c):
                out["clothes"] = [*c, f"{v} {m.group(1)}"]
            else:
                out[k] = v
        else:
            out[k] = v
    if pitch and "clothes" in out and "role" in out and isinstance(out["clothes"], str) and "shirt" not in out["clothes"]:
        out["clothes"] += " football shirt"
    for k in [] if inside else [k for k in out if plain(k) in ("clothes", "clothing", "outfit", "attire", "wearing", "costume", "dress") and isinstance(out[k], str) and re.search(r"(?i)\b(?:19)?[2-9]0'?s\b|\b(?:victorian|medieval|edwardian|roman|futuristic|retro)\b", out[k])]:
        if "description" not in out and not any(plain(x) in ("role", "job", "occupation", "era", "theme", "setting") for x in out):  # the time decides the cut: only a sentence knows that
            out["description"] = f"wearing a {re.sub(r'(?i)^(?:an? |the )', '', out.pop(k))}"
    return {k: value(k, v) if isinstance(v, str) else v for k, v in out.items()}


def value(key, text):
    """The text behind one key: {"beard": "three-week beard with ice in it"}"""
    q = re.sub(r"[_\s-]+", " ", str(key).split(".")[-1]).strip().lower()
    if q in ("beard", "facial hair", "moustache", "mustache", "hair", "hairstyle", "hair style", "hair description") and len(text) > 5:
        t = _clean(_hair(text.replace("\u2019", "'"), {}, []))
        t = re.sub(r"(?i),? \b(?:with|and|full of) " + _IN_HAIR + r"(?: (?:in|on|stuck in) (?:it|them))?$", "", t)
        return t or text
    return text
