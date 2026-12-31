"""How AIs write when they describe people for a game: general rules that run before all others.

clean(text)                      the very first step: lists with bars ("NPC_014 | M | 62 | hat:none"), picture tags ("1girl, solo")
before(text, params, notes)      a person; remarks.hear calls it first
wish(text, params, notes, has)   a change; remarks.wish calls it first
age_of(text, role, name, seed)   how old somebody is whose age nobody said: "granny who sells jam", "pigtails and braces"
era_of(text)                     the time that things belong to: gambeson and mail, stetson and duster
They only rewrite the text into words that the tables know, or set a control and say so. Add a line to RULES when a new kind of sentence
comes out wrong, and the sentence to tests/requests/found.txt.
"""
import re
import zlib

HUE = (r"(?:(?:dark|light|bright|deep|pale|neon|pastel|electric|hot|icy|ice|blood|royal|forest|sky|navy|jet|snow|ash|sea|midnight)[- ])?(?:red|crimson|scarlet|ruby|burgundy|maroon|blue|navy|teal|turquoise|cyan|green|emerald|olive|lime|yellow|mustard|orange|amber|purple|violet|lilac|magenta|pink|rose|"
       r"white|ivory|cream|black|gr[ae]y|silver|gold|golden|brown|copper|bronze|beige|tan|sand|sandy|blonde?|platinum|ginger|auburn|salt[- ]and[- ]pepper)")
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fourty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_ONES = {w: i for i, w in enumerate("zero one two three four five six seven eight nine ten eleven twelve".split())}
_AGE = rf"(?:(?:{'|'.join(_TENS)})(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|eighteen|nineteen|1[89]|[2-9]\d)"
_NO_UNIT = r"(?!\s*(?:cm|kg|kilos?|%|percent|pounds?|lbs?|inch(?:es)?|feet|foot|ft|m\b|miles|hours?|minutes?|days?|weeks?|months?))(?!\s+(?!years?\b|yrs?\b)[a-z]+s\b)"
_ART = r"(?:robotic|robot|mechanical|cybernetic|bionic|metal|prosthetic|artificial|cyber|machine|steel|iron|chrome|brass|golden|gold)"
_ON_HEAD = r"(?:helmet|helm|hat|cap|hood|mask|visor|goggles|glasses|sunglasses|headset|crown|veil|scarf|gloves|jacket|coat|cloak|cape|shoes|boots|shirt|backpack)"


def number(w):
    """"sixty-one" -> 61"""
    w = str(w).lower().replace("-", " ").split()
    if w[0].isdigit():
        return int(w[0])
    return {"eighteen": 18, "nineteen": 19}.get(w[0]) or _TENS.get(w[0], 0) + _ONES.get(w[-1] if len(w) > 1 else "zero", 0) or _ONES.get(w[0], 0)


# ---------------------------------------------------------------- the very first step
_META = {"age": "{} years old", "role": "{}", "job": "{}", "class": "{}", "occupation": "{}", "profession": "{}", "name": "named {}", "sex": "{}", "gender": "{}", "mood": "{}", "expression": "{}", "height": "{} tall", "weight": "{}", "build": "{} build", "origin": "{}", "ethnicity": "{}", "race": "{}", "species": "{}", "pose": "{}", "outfit": "{}", "clothes": "{}"}
_GAME = r"(?:farm(?:ing)?|life|dating|city|train|truck|flight|space|medieval|fantasy|horror|stealth|racing|survival|cozy|cosy|cooking|pirate|western|zombie|war|open[- ]world|top[- ]down|side[- ]scrolling|indie|mobile|vr|2d|3d)"
_KIND = r"(?:sim(?:ulator)?|rpg|jrpg|crpg|mmo|mmorpg|fps|moba|visual novel|vn|rogue-?like|platformer|metroidvania|shooter|fighter|beat 'em up|brawler|game)"
_ONLY_KIND = r"(?:sim(?:ulator)?|rpg|jrpg|crpg|mmo|mmorpg|fps|moba|visual novel|vn|rogue-?like|platformer|metroidvania|game)"  # "a fighter, 30" is a person
_WHO = r"(?:npc|character|char|protagonist|main character|side character|supporting character|love interest|quest[- ]giver|vendor npc|enemy type|mini ?boss|final boss|boss|playable character|party member|companion)"


_ORDER = re.compile(r"(?i)^\s*(?:(?:please|can you|could you|i need you to|i want you to|hey|hi|hello|ok|okay)[, ]+)*(?:make|create|generate|build|design|give|write|produce|imagine|i need|i want|i['\u2019]d like|i would like|i['\u2019]m looking for|i am looking for)(?: me| us)? (?:an? |the |one |some )?(?:(?:new|simple|quick|realistic|detailed|good|cool|random|background) )*"
                    r"(?:(female|male|woman|man) )?(?:npc|character|person|human|humanoid|avatar|villager|model|hero|heroine|protagonist|antagonist|side character|main character)(?: (?:for|in) (?:my|our|an?|the|this) [^:.,;\n]{2,60}?)?\s*[:\u2013-]\s+(?=\S)")
_LABEL = re.compile(r"(?im)(^|[;\n])([ \t]*(?:[-*+\u2022][ \t]+|\d{1,2}[.)][ \t]+)?)([a-z][a-z /&'-]{1,30}?)[ \t]*:[ \t]+(?=\S)")
_SILENT = frozenset("body_type physique figure frame role class job occupation profession archetype vocation trade work position character type look looks appearance physical_appearance physical_description description overview summary visuals visual_description body features distinguishing_features distinguishing_marks "
                    "notable_features special_features identifying_marks distinctive_features marks personality personality_traits traits temperament demeanor demeanour mood other notes extras details misc additional_details".split())


def _label(m):
    """The label of a line of a character sheet is taken off when it says nothing itself: Role: blacksmith -> blacksmith"""
    k = re.sub(r"[ /&-]+", "_", m[3].strip().lower())
    if k in ("character_name", "full_name", "npc_name", "npc", "display_name", "alias") or k == "character" and re.match(r"[A-Z][\w'-]+(?: [A-Z][\w'-]+){0,2}[ \t]*(?:$|[;\n])", m.string[m.end():]):
        return f"{m[1]}{m[2]}Name: "
    if k in ("hairstyle", "hair_style", "haircut"):
        return f"{m[1]}{m[2]}Hair: "
    if k in ("race", "species", "race_species", "ancestry", "heritage", "ethnicity", "nationality", "origin"):
        rest = m.string[m.end():].split("\n")[0].split(";")[0]
        return m[0] if re.match(r"(?i)human\b\s*(?:$|[^\s(])", rest) else f"{m[1]}{m[2]}"
    return f"{m[1]}{m[2]}" if k in _SILENT else m[0]


def clean(text):
    """"NPC_014 | M | 62 | portly | mustache:handlebar | hat:none" -> "man, 62, portly, handlebar mustache, no hat\""""
    text = str(text)
    if re.search(r"(?m)\*\*|__|`|^\s{0,3}#{1,4} ", text):  # a character sheet in Markdown: "**Age:** 27"
        text = re.sub(r"(?m)^\s{0,3}(?:[-*+\u2022]\s+)?(?:\*\*|__)([^*_:\n]{2,40}?)\s*:?\s*(?:\*\*|__)[ \t]*[:\u2013-]?[ \t]*(?=\S)", lambda m: f"- {m[1]}: " if ":" in m[0] or re.search(r"[\u2013-]\s*$", m[0]) else f"{m[1]} ", text)
        text = re.sub(r"\*\*|__|`", "", text)
    if len(re.findall(_LABEL, text)) > 1:  # "Name: Otis Pike / Role: gas station attendant / Look: beer belly, trucker cap"
        text = re.sub(r"(?im)^\s*#{1,4}\s*(?:the )?(?:npc|character|name|profile|character (?:sheet|profile|name))\s*[:\u2013-]\s*", "- Name: ", text)
        text = re.sub(_LABEL, _label, text)
    if re.search(r"\s[|\u00a6\u2022\u00b7]\s", text):
        text = re.sub(r"\s*[|\u00a6\u2022\u00b7]\s*", ", ", text)
        text = re.sub(r"(?:(?<=^)|(?<=, ))([MmFf])(?=,|\s*$)", lambda m: "man" if m[1] in "Mm" else "woman", text)
    text = re.sub(r"(?i)^\s*(?:npc|char(?:acter)?|enemy|unit|actor|mob|boss|hero|player|model|person)[ _#-]*\d{1,5}\s*[,:;.-]+\s*", "", text)

    def pair(m):
        k, v = m[1].lower(), m[2].strip()
        if k in _META:
            return _META[k].format(v)
        return f"no {k}" if re.fullmatch(r"(?i)none|no|false|n/?a|without", v) else f"{v} {k}"

    text = re.sub(r"(?i)(?:(?<=^)|(?<=, )|(?<=,)|(?<=; ))([a-z]{3,12}):([a-z0-9#][\w' -]*?)(?=\s*(?:[,;]|$))", pair, text)
    if re.search(r"(?i)\b[1-4]\+?(?:girl|boy|woman|man)s?\b", text):  # tags of picture makers
        text = re.sub(r"(?i)\b1(girl|boy|woman|man)\b", lambda m: {"girl": "young woman", "boy": "young man"}.get(m[1].lower(), m[1]), text)
        text = re.sub(r"(?i),?\s*\b(?:solo|masterpiece|best quality|absurdres|looking at viewer|simple background|highres|ultra[- ]detailed)\b", "", text)
    text = re.sub(rf"(?i)^\s*(?:an? |the |my |our )?(?:(?:(?:[a-z'-]+ ){{0,2}}?{_GAME}[ -]{_KIND}|{_KIND} (?={_WHO})|{_ONLY_KIND})(?: {_WHO})?|{_KIND} {_WHO})\s*[:,\u2013-]\s*(?=\S)", "", text)
    text = re.sub(rf"(?i)^\s*(?:an? |the |my |our )?(?:(?:new|main|best friend|rival|random|background|generic) )*{_WHO}\s*[:,\u2013-]\s*(?=\S)", "", text)
    text = re.sub(r"\s*\(?\b(?:18|21) ?\+\)?(?=\s|,|$)", "", text)  # "teenage skater (18+)"
    text = re.sub(r"(?i)^\s*(?:(?:please|can you|could you) )*(?:generate|create|make|build|design|draw|render|produce|sculpt|imagine|give me|show me|i need|i want|i['\u2019]d like|i would like)(?: me| us)? (?=(?:an?|one) (?!(?:[a-z-]+ ){0,4}(?:npc|character|person|human|humanoid|avatar|villager|model|hero|heroine|protagonist|antagonist)\b))", "", text)
    text = re.sub(_ORDER, lambda m: {"f": "a woman, ", "w": "a woman, ", "m": "a man, "}[m[1][0].lower()] if m[1] else "", text)
    text = re.sub(r"(?i)^\s*(?:the |our |my )?(?:player|hero|heroine|protagonist|main character|party)(?:['\u2019]?s['\u2019]?)? (?:(?:old|young|wise|trusted|best|childhood|loyal) )*(?:mentor|friend|rival|companion|ally|guide|sidekick|teacher|master|nemesis|partner|helper)\s*[:,\u2013-]\s*(?=\S)", "", text)
    for rx, new in _FIRST:
        text = re.sub(rx, new, text, flags=re.I)
    return re.sub(r"^[\s,;]+", "", text) if re.search(r"[A-Za-z]{2}", text) else text


_REVOLT = r"(?:resistance|rebellion|revolution|uprising|revolt|insurgency|insurgents|rebels|rebel (?:group|army|cell|faction|alliance|movement|fighters)|freedom fighters)"


def _of_group(m):
    """"the leader of a cult" -> "cult leader": the way round in which the roles know it"""
    from . import roles

    head, kind, group, names = m[1].lower(), m[2].lower(), m[3].lower(), roles.names()
    if re.search(r"biker|motorcycle", kind):
        return "biker gang member"
    for g in (kind + group, group):
        for h in (head, "leader", "boss", "chief", "member") if head != "member" else ("member",):
            if f"{g} {h}" in names:
                return f"{g} {h}"
    return m[0]


_STATE = r"(?:torn|ripped|tattered|ragged|frayed|shredded|dirty|filthy|muddy|mud[- ]covered|dusty|stained|blood[- ]?(?:stained|soaked|spattered|splattered)|bloody|bloodied|grimy|greasy|sooty|burnt|burned|singed|scorched|wet|soaked|damp|worn|worn[- ]out|faded|patched|threadbare|shabby|crumpled|wrinkled|creased|rumpled)"
_UNIFORM = r"(?:uniform|outfit|costume|attire|garb|clothing)"
_AGE_WORDS = r"(?:(?:twenty|thirty|forty|fifty|sixty|seventy|eighty|ninety)(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|1[89]|[2-9]\d)"


def _uniform(m):
    """"a nurse in a torn uniform": her own uniform, torn. Without a role the uniform stays a garment of its own"""
    from . import roles

    if re.search(r"(?i)\b(?:soldiers?|prisoners?|veterans?|deserters?|war|army|military|infantry\w*|troopers?|refugees?|survivors?|beggars?|homeless|tramp)\b", m.string):
        return m[0]  # hm/remarks.py puts a field jacket and wool trousers together
    who = roles.find(re.sub(r"(?i)\buniform\b", "", m.string))
    who = who[0] if isinstance(who, tuple) else who
    return f"{m[1]}clothes" if who and who.role and who.role not in ("soldier", "confederate_soldier", "union_soldier") else m[0]


_CLOTH_NOUN = r"(?:(?:plate |chain |leather )?(?:armou?r|mail)|helmet|shield|breastplate|coat|jacket|shirt|blouse|trousers|pants|jeans|skirt|dress|cloak|cape|robes?|boots|shoes|hat|apron|gown|sweater|hoodie|vest|tunic)"
_STATE_2 = _STATE[:-1] + r"|dented|rusty|rusted|battered|scratched|scuffed|cracked|damaged|polished|spotless|clean|brand new)"


_FIRST = (  # read before hands.take takes the halberd out of the sentence
    (rf"\b(?:(?:and|but) )?(his|her|their|the|whose) ({_CLOTH_NOUN}) (?:is|are|was|were|looks?) (?:(?:all|very|badly|heavily|slightly|quite) )?({_STATE_2}(?:(?:, and |, | and ){_STATE_2})+)\b", r"\1 \3 \2"),
    (r"\b(?:gas|petrol|filling|service)[- ]station (?:attendant|worker|owner|employee)\b", "mechanic"), (r"\b(?:gas|petrol|filling|service)[- ]station (?=clerk|cashier)", ""),
    (r"\b(his|her|their|the|whose) ((?:[a-z-]+ ){0,3}?hair) (?:is|was) (?:(?:always|usually|often|mostly) )?(?=(?:(?:neatly|loosely|tightly|kept|worn) )*(?:tied|pulled|slicked|combed|swept|braided|pinned|brushed|gathered)\b)", lambda m: f"{'with' if m[1].lower() == 'whose' else m[1]} {m[2]} "),
    (r"\bhair (?:is|was) (?:(?:always|usually|often|mostly) )?(?:kept|worn) (?=(?:loose|short|long|down|up|in)\b)", "hair "), (r"\b((?:pulled|tied|slicked|combed|brushed|gathered|swept) (?:back|up)) (?:tightly|loosely|neatly|severely|hastily|roughly)\b", r"\1"),
    (r"\bhuman \(([a-z -]+)\)", r"\1"), (r"\brequirements?\s*:\s*", ""), (r"\bplate[- ]carriers?\b", "tactical vest"), (r"\bhard[- ]?hats?\b", "safety helmet"),
    (r"\b((?:(?:desert|woodland|jungle|urban|winter|snow|arctic|digital|green|brown|tan|grey|gray) )?)(?:camouflaged?|camo|multi-?cam) (?:(?:combat|battle|army|military) )?(?:uniform|fatigues|bdus?|gear|clothes|clothing)\b", lambda m: f"{m[1]}camouflage field jacket, {m[1]}camouflage cargo pants"), (r"\bmulti-?cam\b", "camouflage"), (r"\b(?:variant|version) of (?:an? |the )?(?=[a-z])", ""),
    (r"\b(s?he)['\u2019]s (?=an? |the |about |around |in (?:his|her) |\d)", r"\1 is "), (r"\b(?:still|always|usually|often) (?=(?:wears|wearing|carries|carrying|has|dressed|holds|holding)\b)", ""),
    (r"\b(?:his|her|an?|the) (?:(?:old|rusty|ancient|trusty|family|long|curved) )*blade (?=(?:strapped |slung |sheathed )?(?:on|across|over|at) (?:his|her|the) (?:back|hip|belt|side)\b)", "a sword "),
    (rf"(^|[,;:(] ?|\b(?:man|woman|guy|lady|gentleman|male|female|person|fellow|chap|bloke|he is|she is|he's|she's|is|are|was|aged?) )(?:somewhere |maybe |perhaps |probably )?(?:around|roughly|approximately|approx\.?|circa|ca\.|nearly|almost|just (?:over|under|past|turned)|close to) ({_AGE_WORDS})\b(?! ?(?:cm|kg|kilos?|%|percent|lbs?|pounds?|stone|inch(?:es)?|feet|foot|ft|met(?:er|re)s?|m|years?|yrs?|yo|y/o|[-/\u2013'\"]|of|different|other|people|men|women))", r"\1about \2 years old"),
    (rf"\b((?:his|her|their|the|whose) )?{_UNIFORM} (?:is|are|was|were|looks?|has been|have been) (?=(?:(?:all|completely|badly|heavily|slightly|very|half|partly|a bit) )*{_STATE}\b)", lambda m: f"{m[1] or 'the '}clothes are "),
    (rf"\b((?:{_STATE}(?:,? and |, | ))+){_UNIFORM}\b(?! (?:jacket|coat|trousers|shirt|cap|hat))", _uniform),
    (r"\b(?:(?:small|fresh|deep|bleeding|nasty|bloody) )*(?:cut|gash) (?:above|over|on|through|across|by) (?:his|her|the|their|one) (?:(?:left|right) )?(?:eye)?brows?\b|\bsplit (?:eye)?brows?\b", "fresh cut on the forehead"),
    (r",? ?\b(?:(?:who|and) (?:was|were|is|had been) (?:(?!when\b)[a-z' -]){0,40}?)?\bwhen (?:the |an? |it |everything )?(?:(?!when\b)[a-z' -]){0,30}?(?:began|started|broke out|hit|happened|fell|struck|ended|came|arrived|attacked|exploded|crashed|collapsed)\b", ""),
    (r"\bfor (?:my|our|an?|the) (?:upcoming |new |indie |little |small )*(survival|horror|survival[- ]horror) (?=game|rpg|project|shooter)", "for my horror "),
    (rf"\b(?:(?:the|an?) )?(?:leader|head|commander|member|hero|heroine|fighter|founder|chief|boss|captain|face) (?:of|in) (?:the |an? )?(?:[a-z]+ )?{_REVOLT}\b", "rebel"),
    (r"\b(?:the )?(?:head|chief|director) of security\b", "security guard"), (r"\bstreet crew\b", "street gang"), (r"\b(?:leader|head|member|elder|mother) of (?:the |an? )?coven\b", "witch"),
    (r"\b(leader|head|boss|chief) of (?:the |an? )?(?:crime|criminal|mafia) (?:family|syndicate|organi[sz]ation|ring|empire)\b", "mafia boss"), (r"\bmember of (?:the |an? )?(?:crime|criminal|mafia) (?:family|syndicate|organi[sz]ation|ring|empire)\b", "mafia member"),
    (r"\b(leader|boss|head|chief|king|queen|member|lieutenant|founder|elder|lord) of (?:the |an? |his |her |their |some )?((?:(?:small|secret|local|dangerous|violent|religious|doomsday|death|street|biker|motorcycle|drug|mountain|desert|northern|rival) )*)(gang|cult|sect|tribe|clan|cartel|mafia|mob|syndicate)\b", _of_group),
    (r"\bmountain rescue(?: (?:team|crew|squad|unit))?(?: (?:member|worker|leader|volunteer))?\b", "mountain rescuer"),
    (r"\b(?:search[- ]and[- ])?rescue (?:(?:team|crew|squad|unit)(?: (?:member|worker|leader|volunteer|medic))?|worker|volunteer)\b|\bsearch[- ]and[- ]rescue\b(?! (?:diver|pilot|swimmer|dog))", "paramedic"),
    (r"\bspecial (?:forces|ops|operations) (?:(?:squad|team|unit|platoon) )?(?:leader|commander|captain|member|sergeant)\b", "special forces soldier"),
    (r"\bconstruction (?:crew |site |team |gang )?(?=foreman|forewoman|supervisor|manager|boss)", ""),
    (r"\b((?:soldier|marine|infantryman|rebel|guerr?illa|militiaman|insurgent|hunter|commando|paratrooper|trooper|legionnaire|mercenary)\b[^.;]{0,40}?\b(?:with|holding|carrying|and) (?:an? |his |her )?)gun\b", r"\1rifle"),
    (r"\b(?:(?:british|english) )?(?:the )?(?:queen|king)'?s guard(?:sman)?\b|\b(?:royal |palace )?guard(?:sman)? (?:at|of|from|outside|in front of) (?:the )?buckingham(?: palace)?\b|\bbuckingham palace guard\b", lambda m: m[0] if re.search(r"(?i)\b(?:medieval|knight|castle|sword|spear|halberd|armou?r|plate|mail|fantasy|elf|elven|dwar\w+|orc)\b", m.string) else "grenadier guard"),
    (r"\b(?:(?:mob|hired|masked|lone|mysterious) )?gunm[ae]n\b(?! (?:coat|jacket))", "gangster with a pistol"),
    (r"\b(?:(?:holding|carrying|with|and) )?(?:an? )?(?:(?:bunch|bouquet|armful|handful) of )?(?:(?:white|red|pink|yellow|black|dried|wild|fresh) )?(?:roses|lilies|tulips|daisies|wild ?flowers)\b(?! (?:in|on|print|pattern|tattoos?|garden|behind|all|embroidered|woven|crown|dress|for|shop))(?<!of roses)", "with a bouquet"),
    (r"\bhalf[- ]skeleton ((?!and\b|with\b)[a-z]+)\b", r"\1, half of the face a skull"), (r"\bhalf (?:a )?skeleton\b(?=\s*(?:$|[,;.]))", "half of the face a skull"),
)


# ---------------------------------------------------------------- a person
_NEVER = r"(?:never|rarely|seldom|hardly ever|almost never|doesn'?t|does not|won'?t|refuses to|(?:has )?forg(?:o|e)t(?:ten)? how to)"
_CRYING = r"(?:(?:all |much |too much |a lot of |long )*(?:crying|weeping|sobbing|tears|grief))"
_ARM_WOUND = r"(?:bandaged|wounded|injured|hurt|bitten|bleeding|cut)"
# (words, what stays in the sentence, controls, note). A note that begins with ! is a warning; {0} is what was said
RULES = (
    # ---- mood
    (rf",?\s*\b(?:(?:who|that|he|she|they|and) )*{_NEVER} (?:ever )?(?:smiles?|smiling|smiled|laughs?|laughing|grins?|grinning)\b(?: at all)?", ", stern", None, None),
    (rf",?\s*\b(?:(?:who|that|he|she|they|and) )*{_NEVER} (?:ever )?(?:cries|cry|crying|frowns?|frowning|weeps?|screams?|shouts?|yells?)\b", "", None, None),
    (rf",?\s*\b(?:(?:who|that|he|she|they|and) )*(?:never|hardly ever|rarely|barely|hardly) (?:sleeps?|slept|gets? any sleep|goes to bed)\b", ", exhausted, dark circles under the eyes", None, None),
    (r"\bunsmiling\b|\bwithout (?:even )?(?:an?|any) (?:hint of a |trace of a )?smile\b|\bpoker[- ]?face(?:d)?\b|\bstone[- ]faced\b|\bdead ?pan\b", "stern", None, None),
    (r"\b(?:crazy|insane|maniacal|deranged|unhinged|manic|crazed|lunatic)(?:[- ]looking)? (?=(?:(?:old|young|homeless|bearded|hairy|naked|thin|fat|tall|dirty|half[- ]naked) )*(?:man|woman|guy|lady|girl|bloke|person|fellow|hermit|cultist|prophet|clown|killer|eyes?|stare|look|expression|face)\b)|(?:(?<=^)|(?<=[,;.(] )|(?<=[,;.(]))(?:(?:totally|completely|a bit|slightly) )?(?:crazy|insane|deranged|unhinged|maniacal|lunatic)(?=\s*(?:$|[,;.)]))",
     "", {"expression.mood": "crazy"}, None),
    (r"\b(?:empty|vacant|forced|fake|painted[- ]on) (smile|eyes|stare|look|gaze)\b", lambda m: {"smile": "slight smile"}.get(m[1].lower(), "thousand yard stare"), None, None),
    (r"\b(?:looks|looking|staring|glaring|stares|glares|sneers) down (?:on|at) (?:you|people|everyone|everybody|others|him|her|them|the player)\b|\blooks down (?:his|her) nose\b", "arrogant", None, None),
    (r"\b(?:the )?(?:bubbly|perky|chirpy|upbeat|bouncy|peppy|jolly|jovial|merry)\b", "cheerful", None, None),
    (r"\b(?:cold|icy|aloof|frosty|distant)(?= (?:student|president|queen|princess|heiress|ceo|boss|beauty|woman|man|lady|girl)\b)", "aloof", None, None),
    (r"\bdignified\b|\bstately\b|\bregal(?:ly)?\b(?! (?:crown|robes?|gown|dress|cape))", "proud", None, None),
    (r"\b(?:a )?(?:big |huge |wide |little |slight )?(?:creepy|sinister|unsettling|eerie|wicked|evil|disturbing) (?:smile|grin)\b", "evil grin", None, None),
    (r"\b(?:is |was )?smil(?:ing|es) (?:just )?(?:a little(?: bit)?|a bit|softly|slightly|gently|faintly|warmly|kindly|subtly)\b|\b(?:with )?(?:an? )?(?:soft|gentle|faint|small|slight|subtle|little|warm|kind|knowing) smile\b", "slight smile", None, None),
    (r"\b(?:carried |tucked |held |slung )?(?:under|over|in|on) (?:his|her|their|the|one) (?:other )?(?:left |right )?(?:arm|shoulder|hand|hands|lap)\b(?<=" + r"[a-z])(?=\s*(?:$|[,;.]))(?<!\bup)", "", "prop", None),
    # ---- eyes
    (rf"\b(?:red|blood ?shot|puffy|swollen)[- ](?:rimmed[- ])?(?:eyed|eyes?) (?:from|after|with|because of) {_CRYING}\b|\beyes (?:are |is |still |all )*(?:red|puffy|swollen|bloodshot)(?: and (?:red|puffy|swollen))? (?:from|after|with|because of) {_CRYING}\b|\b(?:cried|crying|wept)[- ]out eyes\b", "sad",
     {"eyes.redness": .75, "eyes.corner_redness": .7, "eyes.wetness": .3, "eyes.lid_shadow": .5}, None),
    (rf"\b({HUE}) (?:colou?red )?(?:contact lens(?:es)?|contacts|lenses|contact-lenses)\b", r"\1 eyes", None, None),
    (rf"\b(?:coloured |colored )?(?:contact lens(?:es)?|contacts) in ({HUE})\b", r"\1 eyes", None, None),
    # ---- hair
    (r"\bstraw[- ](?:colou?red|blonde?|yellow|like)\b|\bstraw(?=[- ](?:hair|curls|locks|braids?|plaits?|mop|fringe|bob)\b)|\b(?:wheat|corn|hay)[- ]colou?red\b", "sandy blond", None, None),
    (r"\b(?:an? )?(?:(?:wild|unruly|big|great|thick|huge) )*(?:mop|shock|tangle|thatch|mess|riot|tumble) of (?=(?:(?!and\b|with\b)[a-z-]+ ){0,3}(?:hair|curls|locks|dreads|waves)\b)", "messy ", None, None),
    (rf"\bbuzzed(?:[- ](?:short|down))? (?=(?:{HUE} )?(?:hair|head)\b)", "buzz cut ", None, None), (r"\bhair (?:is |was )?(?:buzzed|clippered|shorn)(?: short| off| down)?\b(?! (?:on|at) (?:one|the|his|her|both|either)\b)", "buzz cut hair", None, None),
    (r"\b(?:with )?(?:his |her )?(?:hair (?:worn |tied |braided |plaited )?in )?(?:an? )?(?:(?:long|manchu|qing|braided|traditional|black|thin) )*queue\b(?: (?:(?:worn |hanging |falling |trailing |hangs )?(?:down|over|on) (?:his|the) (?:back|shoulder)|hair(?:style|cut|do)?|braid))?(?! (?:of|for|at|outside|in front))", "", {"hair.style": "single_braid"}, None),
    (rf"\b({HUE}|greying|graying|grizzled) (braid|plait)\b", lambda m: f"{m[1]} hair in a single braid", None, None),
    (r",?\s*(?:\b(?:with|and|has|in) )*(?:an? )?\b(?:middle|centre|center|central)[- ]?part(?:ing|ed)?\b(?: hair)?|\b(?:hair )?(?:is |worn )?parted (?:neatly )?(?:in|down) the (?:middle|centre|center)\b", ", hair parted", {"hair.part": "center"}, None),
    (r"(?:\bwith |\bhas |\bhis |\bher )*(?:\ban? )?\b(?:impeccable|perfect|excellent|immaculate|good|great|straight|upright|erect|military|rigid|stiff|regal|proud|flawless|soldierly) (?:posture|bearing|carriage)\b", "", {"pose.slouch": -.3, "back.hunch": 0}, None),
    (r"\b(?:(?:is|are|with|has) )?(?:missing|lost|lacking|without|no) (?:(?:an?|the|his|her|their|one|two|three|left|right|little|index|middle|ring|half) )*(?:pinky|pinkie|fingers?|thumbs?|toes?)\b|\b(?:pinky|pinkie|finger|thumb)s? (?:is |are )?(?:missing|cut off|gone|chopped off)\b|\b(?:three|four)[- ]fingered\b|\b(?:with|has) (?:only )?(?:nine|eight|seven|six|four|three) fingers\b(?! up)", "", None, "!{0}: every hand has five fingers here. An artificial hand is there: cyber.arms=left or hands."),
    (rf"\b(?:big|huge|voluminous|massive|wild|teased|poofy|80s|eighties)(?:,| and)? (?:(?:{HUE}|curly) )?(?:permed|crimped|perm) (?:({HUE}) )?hair\b", lambda m: f"{m[1] + ' ' if m[1] else ''}hair in big curls", None, None),
    (r"\b(?:an? )?(?:big|huge|voluminous|massive|wild|80s|eighties) (?:80s )?perm\b(?! hair)", "big curls", None, None),
    (r"\brainbow[- ]strip(?:ed|es?|ey)\b|\bstrip(?:ed|es) in (?:all )?(?:the )?(?:rainbow colou?rs|colou?rs of the rainbow)\b|\brainbow colou?red stripes\b", "retro stripes", None, "{0}: retro stripes in several colours stand in for them (pattern=retro_stripes); tie_dye has every colour."),
    (r"\b(?:oozing |pus[- ]filled |swollen |painful )*(?:boils|pustules|buboes|sores)\b", "", {"marks.acne": .9}, None),
    (r"\b(?:an? )?(?:chrome|metal|steel|iron|silver|cybernetic|bionic|mechanical|robotic|prosthetic|artificial) (?:lower )?jaw(?:bone|line)?\b", "", {"face_plate.style": "jaw"}, None),
    (r"\b(?:who )?(?:has(?:n'?t| not| never)?|have(?:n'?t| not)?|never) (?:ever )?(?:seen|saw|sees) (?:the )?(?:sun|sunlight|daylight)(?: (?:in|for) (?:(?:many|several|ten|twenty|a few|the last) )?(?:years|months|decades|ages|weeks))?\b", ", very pale skin", None, None),
    (r"\b(?:smeared |stained |spattered )?(?:with )?(?:engine |motor )?oil (?:stains?|smears?|spots?)(?: on (?:his|her|the|their) (?:hands|face|arms|clothes))?\b|\b(?:engine |motor )?oil on (?:his |her |the |their )?(?:hands|face|arms)\b", "covered in grease", None, None),
    (r"\b5 ?o'?clock shadow\b", "stubble", None, None), (r"\bcombed forwards?\b(?! hair)", "", {"hair.forward": .6}, None), (r"\bfat neck\b", "thick neck", None, None), (r"\btal (?=(?:and )?(?:thin|slim|old|young|man|woman|women|guy|girl))", "tall ", None, None),
    (r"\bbare[- ]legged\b|\bbare legs\b", "", None, None),
    (rf"\b((?:(?:bold|dark|bright|deep|classic|matte|glossy) )*{HUE}) lip\b(?! ?(?:gloss|stick|liner|balm|ring|piercing))", r"\1 lipstick", None, None),
    (r",? ?(?:half undone,? ?)?(?:(?:the |its |his |her )?(?:sleeves|arms) )?(?:tied|knotted|wrapped) (?:around|round|about|at) (?:his|her|their|the) (?:waist|hips)\b", "", None, "!{0}: clothes are worn the usual way here and cannot be tied round the waist."),
    (rf"\b{HUE} (?=([a-z]+)\b(?! ?tie))", lambda m: "" if _only_prop(m[1]) else m[0], None, None),
    (r"\b(?:in|wearing|dressed in|dressed for) (?:a |full |formal )?white[- ]tie\b(?: (?:dress|attire|outfit|clothes))?", lambda m: "in a ball gown" if re.search(r"(?i)\b(?:she|her|woman|lady|girl|female|princess|duchess|countess)\b", m.string) else "in a tailcoat", None, None),
    (r"\b(?:going|on (?:his|her|the) way) to a job interview\b", "at a job interview", None, None),
    (r"\bin (?:the|a) (?:boxing |wrestling )?ring\b", "", None, None),
    (r"\b(?:diving |swim |swimming |rubber )?(?:fins|flippers)\b", lambda m: "diving fins" if re.search(r"(?i)\b(?:diver|diving|scuba|snorkel\w*|frogman|swimmer|lifeguard)\b", m.string) else m[0], None, None),
    (r"\b(?:ice )?hockey (?:goalie|goaltender|goalkeeper|player|star|defen[cs]eman|forward|enforcer)\b(?![^.]*\bjersey\b)", "hockey player in a hockey jersey and black joggers", None, None),
    (r"\bdrag queen\b", lambda m: "male cabaret singer, clean shaven" + ("" if re.search(r"(?i)\b(?:gown|dress|corset|catsuit)\b", m.string) else ", sequin evening gown") + ("" if re.search(r"(?i)\b(?:heels|boots|shoes|platforms)\b", m.string) else ", high heels") + ("" if re.search(r"(?i)make[- ]?up|lipstick|eyeshadow", m.string) else ", dramatic makeup"), None, None),
    (rf"\b(?:huge|big|giant|enormous|massive|towering) ({HUE} )?wig\b", lambda m: f"big {m[1] or ''}curls", None, None),
    (r"(\bmummy\b[^.;]{0,20}?),? (?:with |in |wrapped in )?(?:(?:old|dirty|torn|linen|ancient|rotten|rotting) )*(?:bandages|wrappings)\b", r"\1", None, None),
    (r"\btie[- ]?dyed?[- ](?=(?:[a-z]+ )?(?:t-?shirt|tee|shirt|top|dress|skirt|leggings|hoodie|sweater|pants|trousers|scarf|shorts)s?\b)", "tiedye ", None, None),
    (r"\b(?:straw )?boater(?: hat)?\b", "straw hat", None, None), (r"\bbarber ?shop(?: quartet)?(?: singer| member)?\b(?! (?:owner|chair|pole))", "victorian gentleman", None, None),
    (r"\b(?:silk |satin |boxing |boxer'?s? |fight )?robe\b(?! of)", lambda m: "bathrobe" if re.search(r"(?i)\b(?:boxer|boxing|prize ?fighter|kick ?boxer|swimmer|spa|sauna|hotel)\b", m.string) else m[0], None, None),
    (r"\bmagical girl\b(?: transformation)?(?: (?:outfit|costume|dress))?", lambda m: "young woman in a pink frilly dress and white long gloves" if not re.search(r"(?i)\b(?:dress|skirt|gown)\b", m.string.replace(m[0], "")) else "young woman", None, None),
    (rf"(?:,|\bwith|\band) (?:(?:lots of|many) )?(?:{HUE} )?frills\b(?=\s*(?:[,.;]|$))", "", None, None),
    (r"\b(?:head|top)[- ]to[- ]toe[- ](?=[a-z])|,? (?:from )?head to (?:toe|foot)\b", "", None, None),
    (r"\bbad (boy|guy|girl)\b", lambda m: "young woman" if m[1].lower() == "girl" else "young man", {"expression.mood": "confident"}, None),
    (rf"\b(?:black |dark |long |heavy )*mourning (?:dress|gown)s?\b", "black victorian dress", None, None),
    (r"\b(?:an? )?(?:eye)?brow slits?\b|\b(?:an? )?slits? (?:shaved |cut )?(?:in|into|through) (?:his|her|the|one|an?) (?:left |right |one )?(?:eye)?brows?\b", "", {"brows.slits": 1}, None),
    (r"\bwise\b(?:,| and| but)?(?! (?:old )?(?:wo)?m[ae]n\b| guy| ones?\b| crack| elder)", "", {"expression.mood": "thoughtful"}, None),
    (r",?\s*\b(?:who (?:is )?)?conduct(?:s|ing) (?:an?|the|his|her) (?:[a-z]+ ){0,2}(?:orchestra|choir|symphony|band|ensemble|philharmonic)\b", ", orchestra conductor", None, None),
    (r"\b(?:corpo(?:rate)? exec|exec)\b", "corporate executive", None, None), (r"(?<=[.,;] )(?:slick|smooth)(?=\s*(?:[.,;]|$))", "smug", None, None),
    (r"\b(?:at|to|for|from) (?:an? |the |his |her )?(?:costume|fancy[- ]dress|halloween|masquerade|house|office|garden|dinner|birthday|cocktail|tea) party\b", lambda m: m[0] if re.search(r"cocktail|garden|masquerade", m[0], re.I) else "", None, None),
    (r"\bat (?:his|her|the|their) (?:own )?graduation(?: ceremony| day)?\b", ", graduate in a graduation gown and mortarboard", None, None),
    (r"\bdrunk(?:en)? (?=(?:(?:old|young|fat|sad|happy|angry) )*(?:man|woman|guy|lady|girl|bloke|person|fellow|sailor|pirate|dwarf|soldier|knight|monk|priest|poet|cowboy|farmer|noble(?:man)?|king|wizard|student|tourist|uncle|clown|santa)\b)", "", {"expression.mood": "drunk"}, None),
    (r"\b((?:long|waist[- ]length|shoulder[- ]length|flowing) (?:(?!and\b|with\b)[a-z]+ ){0,2}hair),? (?:which is |that is |but |is |and )?(?:shaved|buzzed|shorn|clipped|clippered|cropped|shaven) (?:short |close )?(?:on|at|to) (?:the |both |his |her |its )?sides?\b", r"\1 one side shaved", None, None), (r"\bside[- ]?cut\b|\bone side (?:of (?:his|her|the) (?:head|hair) )?(?:is )?(?:shaved|buzzed)\b|\b(?:shaved|buzzed|shorn|clippered) on one side\b|\bone[- ]side[- ]shaved\b", lambda m: "one side shaved" if re.search(r"(?i)\b(?:long|waist|shoulder|braids?|ponytail|curls|bob|flowing|on the other)\b", m.string) else "undercut", None, "{0}: the sides of a cut are always alike here, so both are short (hair.fade)."),
    (r"\b(?:gr[ae]y(?:ing)?|silver|white|grizzled) side-?burns\b", "grey temples, sideburns", None, None), (rf"\b{HUE} side-?burns\b", "sideburns", None, None),
    (rf"(?<!\bfew )(?<!\bsome )(?<!\bfirst )(?<!\bodd )\b(?:an? )?(?:single |bold |thick |broad )?({HUE}) (streak|stripe|strand|lock)s? (?:in|through|on|across) (?:(?:his|her|their|the) )?(?:otherwise )?((?:(?!hair\b)[a-z-]+ ){{0,3}})(hair|bangs|fringe|curls|beard)\b", lambda m: f"{m[3]}{m[4]} with {m[1]} streaks", None, None),
    (rf"\b(?:split|half)[- ]?(?:and[- ]half[- ])?(?:dye|dyed) (?:hair )?(?:in )?({HUE}) (?:and|&|/) ({HUE})(?: hair)?\b|\bhalf ({HUE}),? (?:and )?half ({HUE}) hair\b", lambda m: f"{m[1] or m[3]} hair", "split", None),
    # ---- what hangs open, is off, or is said twice
    (rf"(?:(?<=^)|(?<=[,;.])|\bwith\b|\bbut\b)\s*(?:(?:the|his|her|their|with) )*({_ON_HEAD}) (?:is |are |already |still )*(?:off|removed|taken off|put away|in (?:his|her) bag)(?=\s*(?:$|[,;.]|and\b))", r" no \1", None, None),
    (r"\b(dress|gown|blouse|top|bodysuit|sweater|t-?shirt) with (?:very |extra )?(long|short|puffed|puffy|puff|wide|bell|flared|billowing|no|lace|sheer|transparent) sleeves\b", lambda m: ("sleeveless " if m[2].lower() == "no" else f"{m[2]} sleeved ") + m[1], "sleeves", None),
    (rf"\b((?:{HUE} |pin ?striped? |tweed |wool |velvet |checked |plaid )*)(?:three|3)[- ]?piece ((?:[a-z-]+ ){{0,2}})suit\b", lambda m: f"{m[1] or m[2]}waistcoat, {m[1]}{m[2]}suit", None, None),
    (r"\b(?:transparent|clear|see[- ]through|translucent)(?: plastic| vinyl| pvc)? (raincoat|poncho|umbrella|coat|jacket)\b", r"white transparent \1", None, None),
    # ---- clothes that have another name here
    (r"\b(rusted|rusty|battered|dented|scratched|polished|gilded|full|shining|gleaming|blackened|steel|heavy|ornate|tarnished|shiny|dark|black|golden) plate\b(?! (?:armou?r|mail|of|with|carrier|full|legs))", r"\1 plate armor", None, None),
    (r"\bblood ?stained\b", "bloody", None, None), (r"\bhorizon[- ]blue\b", "pale blue", None, None),
    (r"\b(?:lots|loads|tons|plenty|heaps) of (?=(?:[a-z]+ )?(?:rings|bracelets|bangles|necklaces|earrings|piercings|tattoos|freckles|scars|jewell?e?ry)\b)|\ba lot of (?=(?:[a-z]+ )?(?:rings|bracelets|bangles|necklaces|earrings|piercings|tattoos|freckles|scars|jewell?e?ry)\b)", "many ", None, None),
    (rf"(?:(?<=^)|(?<=[,;.] ))all ({HUE})(?=\s*(?:$|[,;.]))", r"dressed all in \1", None, None),
    (r"\b(?:an? )?(?:(?:big|heavy|thick|wolf|bear|grey|white|black|brown) )*fur (?:collar|mantle|ruff)\b(?=\s*(?:$|[,;.]|and\b))(?<!with a fur collar)(?<!with fur collar)", "fur cape", None, None),
    (rf"\b((?:{HUE} )?)(?:samue|jinbei)\b", lambda m: f"{m[1]}haori, {m[1]}loose trousers", None, "{0}: a short wrapped jacket and loose trousers stand in for it."),
    (r",?\s*(?:\b(?:with|and|in) )*(?:(?:khaki|wool|wrapped|muddy|grey|brown) )*puttees\b", "", None, "!{0}: there are none in the wardrobe. Boots or knee socks are the closest (socks.item=socks_knee)."),
    (rf"\b((?:{HUE} )?)(?:plain |simple |long |cotton )*prairie dress\b", lambda m: f"{m[1] or 'pale blue '}victorian dress", None, "{0}: a long dress with long sleeves and a high collar stands in for it (dress.item=dress_victorian)."),
    (r"\bhigh[- ]?tops?\b(?! (?:fade|sneakers|trainers|shoes|canvas|converse|chucks))", "high top sneakers", None, None), (r"\bballgowns?\b", "ball gown", None, None),
    (r",?\s*(?:\b(?:with|and) )*(?:an? )?(?:(?:iron|steel|bronze|silver|black|engraved|metal) )*gorget\b", "", None, "!{0}: there is none in the wardrobe. Plate armour has one of its own (armor.item=armor_plate)."),
    (r",?\s*(?:\b(?:is|and|all) )*(?:wrapped|covered|swathed) (?:from head to toe )?in (?:(?:dirty|bloody|old|white|filthy) )*(?:bandages|gauze)\b|\bbandaged all over\b", "", {"bracelet.item": "arm_bandage"}, "{0}: only the arm can be bandaged (bracelet.item=arm_bandage)."),
    (rf"\b({HUE})(?: and ({HUE}))? (?:(?:football|soccer|referee) )?(?:kit|strip)\b", lambda m: f"{m[1]} football shirt, {m[2] or m[1]} shorts, {m[1]} football socks", None, None),
    (r"\b(?:bare|naked) chest(?:ed)? under (?:an? |his |her )?((?:[a-z]+ ){0,3}(?:vest|waistcoat|jacket|coat|shirt|robe|cloak))\b", r"\1 over bare chest", None, None),
    (r"\bmetallic (?=(?:[a-z]+ ){0,2}(?:dress|gown|skirt|top|leggings|jacket|trousers|pants|blouse|shirt|leotard|suit|jumpsuit|bodysuit|shorts|coat|cape)\b)", "lame ", None, None),
    (r"\b(?:trimmed |lined |edged )?(?:with|and) (?:an? )?(?:white )?ermine(?: trim| collar| lining)?\b", "", None, None),
    (r"\bmesh (?=(?:long[- ]sleeved? |crop |tank )?(?:top|shirt|t-?shirt|tee|blouse|bodysuit|longsleeve|dress|sleeves)\b)", "fishnet ", None, None),
    (r"\bband (?=t-?shirt|tee\b)", "graphic ", None, None), (r"\b(taller|shorter|heavier|fatter|thinner|slimmer|older|younger) than (?:the |an? )?(?:average|most|usual|normal|others|other people|everyone else)(?: (?:man|woman|person|people|men|women))?\b", lambda m: {"taller": "tall", "shorter": "short", "heavier": "chubby", "fatter": "fat", "thinner": "thin", "slimmer": "slim", "older": "elderly", "younger": "young"}[m[1].lower()], None, None),
    (r"\b(?:with )?(?:much |a lot |far )?less hair than (?:he|she|they) (?:used to have|once had|had)\b", "thinning hair", None, None),
    (r"\bcrooked (?=(?:cop|sheriff|politician|lawyer|mayor|merchant|official|judge|guard|priest|banker|dealer|businessman|deputy|detective|king|senator)\b)", "", None, None),
    (r"\bwhite face paint skull\b|\bskull(?:[- ]like)? (?:face paint|paint on (?:his|her) face)\b|\bface painted (?:like|as) (?:an? )?skull\b", "skull face paint", None, None),
    (r",?\s*(?:\b(?:with|and|has) )*(?:(?:autumn|green|fallen|dead|dry|some|small|oak|ivy|golden|a few) )*(?:leaves|ivy|vines|twigs|leaf|moss) (?:(?:woven|tangled|braided|stuck|caught|growing) )?(?:in|into|through) (?:his|her|the|their) (?:hair|curls|braids?|locks)\b", ", green flower crown", None, "{0}: a wreath stands in for it (hat.item=flower_crown)."),
    (r"\b(?:bunad|(?:folk|national|traditional) (?:costume|dress|clothes|clothing|outfit|attire|garb|wear))\b", "nordic", None, None),
    (rf"\b((?:{HUE} )?)(?:long[- ]johns|union suit|long underwear|thermal underwear)\b", lambda m: f"{m[1]}long sleeve tshirt, {m[1]}leggings", None, "{0}: there is none in one piece, so a shirt with long sleeves and leggings stand in for it."),
    (rf"\b((?:{HUE} )?)(?:morning (?:suit|dress|coat))\b", lambda m: f"{m[1] or 'black '}tailcoat, grey waistcoat, grey pinstripe trousers, silver tie, white dress shirt", None, None),
    (rf"\b((?:{HUE} )?)cape (dress|gown)\b", lambda m: f"{m[1]}long evening {m[2]}, {m[1]}cape", None, None),
    (rf"(?:(?<=^)|(?<=[,;.] )|(?<=\bin )|(?<=\band )|(?<=wearing ))((?:{HUE} )?)(?:spandex|lycra|skin[- ]?tight (?:suit|costume))(?=\s*(?:$|[,;.]|and\b|with\b))", r"\1superhero suit", None, None),
    (r"\bneon (?=(?:jacket|windbreaker|t-?shirt|shirt|top|hoodie|leggings|shorts|trousers|pants|dress|skirt|vest|sneakers|trainers|shoes|coat|raincoat|beanie|cap|sweater|tracksuit|bodysuit)\b)", "neon green ", None, None), (r"\bneon (?=(?:leotard|leg ?warmers)\b)", "neon pink ", None, None),
    (r"\b(?:hachimaki|tenugui)\b", "white headband", None, None), (r"\b(?:head ?wrap|head-wrap)\b", "turban", None, None),
    (r"\b(?:leaf|leaves|leafy) (dress|gown|skirt|tunic|top)\b|\b(dress|gown|skirt|tunic|top) (?:made |woven |sewn )?(?:out )?of leaves\b", lambda m: f"green {m[1] or m[2]}", "leaves", None),
    (r",?\s*(?:\b(?:with|and|has) )*\bbraces (?:on|over) (?:his|her|their|the) teeth\b", ", dental braces", None, None),
    (r"\b(?:an? )?(?:badge|star) (?:of a sheriff|on (?:his|her) (?:chest|vest|shirt))\b|\b(?:tin|silver|gold|golden|brass|sheriff'?s?) star(?: badge)?\b(?! (?:earrings?|necklace|print|pattern))|\bstar badge\b", "", None, "!{0}: there is no badge in the wardrobe. The exported files have an attachment point on the chest for one of your game."),
    (r",?\s*(?:\b(?:with|and) )*(?:an? )?\bred cross(?: on (?:it|the front|(?:his|her|the) (?:arm|sleeve)))?\b(?= (?:arm ?band|on (?:his|her) (?:arm|sleeve)))|(?<=nurse )with (?:an? )?red cross\b", " with an armband of a medic", None, None),
    (r"\b((?:veil|apron|cap|dress|uniform|headscarf|bag|helmet) )with (?:an? )?(?:big |small |large )?red cross(?: on (?:it|the front))?\b", r"\1", {"bracelet.item": "armband_medic"}, "{0}: a red cross is worn as an armband here (bracelet.item=armband_medic)."),
    (r"\b(?:inverted|upside[- ]down|reversed|satanic) cross(?: (?:necklace|pendant|on a chain))?\b", "gothic necklace", None, "{0}: there is no such pendant, so a gothic necklace stands in for it."),
    (r"\bpadded (?=long coat|coat\b)", "", None, None),
    # ---- machines
    (rf"\b(?:whose|his|her|the|their|with (?:his|her|the|an?)) (left|right) (arm|leg|hand) (?:is|was|being)? ?(?:an? )?(?:fully |completely |all |made of )*{_ART}(?: (?:arm|leg|one|prosthesis))?,? (?:and|as is|but also)(?: so is)? (?:(?:his|her|the) )?(left|right) (arm|leg)(?: (?:is )?(?:too|as well|also))?\b", r"with a metal \1 \2 and a metal \3 \4", None, None),
    (rf"\b{_ART} (left|right) hand\b|\b(left|right) hand (?:is |made )?(?:of )?{_ART}\b(?! (?:gloves?|rings?|nails?))", lambda m: f"metal {m[1] or m[2]} arm", None, "{0}: one artificial hand alone is not there, so the whole arm on this side is a machine (cyber.arms). Long sleeves leave only the hand to be seen."),
    # ---- who somebody is
    (r"\bone[- ]eyed\b(?! (?:alien|monster|cyclops|giant|jack|ogre|creature|beast|cat|doll))", "with an eyepatch,", "patch", None),
    (r"\b(?:at|for|to|attending) (?:the|a|an|her|his) (?:[a-z]+ )?ball\b(?! (?:game|park|court|pit))", "ball", "ball", None),
    (r"\bdebutante\b", "young lady in a white ball gown and long white gloves", None, None),
    (r"(?:(?<=, )|(?<=\. ))(brass|copper|bronze|chrome|steel|gold|golden|silver|iron)(?: plated)?(?=\s*(?:$|[,;.]))", r"made of \1", "metal", None),
    (r"\b((?:white|dirty|sweaty|stained|string|gr[ae]y|black|mesh|net) )+vest\b", lambda m: m[0][:-4] + "tank top", "vest", None),
    (r"\bshell[- ]shocked\b|\bbattle[- ]weary\b|\bwar[- ]weary\b", "thousand yard stare,", None, None),
    (r"\bplague[- ](?:ridden|stricken|infected)\b", "sickly", None, None), (r"\bconsumptive\b|\btubercular\b", "sickly", None, None),
    (r"\b(?:(?:big|huge) )?forearms? like (?:hams|tree trunks|pistons)\b", "muscular arms", None, None), (r"\bbuilt like (?:a |an )?(?:brick (?:house|wall)|fridge|refrigerator|wardrobe|barn door|bull)\b", "burly", None, None),
    (r"\b(?:who |he |she )?(?:clearly |obviously )?(?:looks like (?:he|she) )?(?:lifts|works out|hits the gym)(?: (?:a lot|weights|every day|daily|regularly))?\b", "muscular", None, None),
    (r"\b(\d(?:\.\d)?|" + "|".join(k for k in _ONES if k not in ("zero", "one")) + r") ?(?:feet|foot|ft)(?: (?:tall|high))? of (?:(?:pure|solid|raw|sheer|angry) )*(?:muscles?|meat|rage|steel)\b", lambda m: f"{m[1] if m[1][0].isdigit() else _ONES[m[1].lower()]} ft tall, very muscular,", None, None),
    (r"\bpinball wizard\b|\barcade (?:wizard|king|champion)\b", "gamer", None, None), (r"\bkarate (?:hero|kid|champion|student|fighter)\b", "karate fighter", None, None),
    (r"\b(ottoman|prussian|austrian|russian|german|french|british|italian|polish|imperial|cavalry|infantry|artillery|soviet|confederate|union|wehrmacht|napoleonic|continental) officer\b", r"\1 army officer", None, None),
    (r"\b(?:dish ?washer|kitchen porter|scullion|scullery maid)\b(?! (?:machine|safe))", "canteen cook", None, None), (r"\b(?:sushi|ramen|teppanyaki|noodle) (?:master|chef|cook|man)\b", "japanese sushi chef", None, None),
    (r"\b(?:prairie|frontier|homesteader'?s?|pioneer|settler'?s?)(?: farmer'?s?)? (?:wife|woman|widow|mother|girl)\b|\b(?:farmer'?s wife|wife of a farmer) (?:on|of|from) the (?:prairie|frontier)\b", "pioneer woman", None, None),
    (r"\bold salt\b(?! (?:mine|cellar|shaker|lake))", "old sailor man", None, None), (r"\b(?:wild west |western )?outlaw (?:gang )?(?:leader|boss|captain)\b|\bleader of (?:an?|the) outlaw gang\b", "outlaw", None, None),
    (r"\b(?:camel|donkey|mule|cart|caravan|ox) (?:driver|herder|puller)\b", lambda m: "desert nomad" if re.match(r"(?i)camel|caravan", m[0]) else "peasant", None, None), (r"\bcannibal\b", "wastelander", None, None),
    (r"\b(?:opium (?:den )?(?:owner|dealer|boss)|owner of an opium den)\b", "chinese gangster", None, None), (r"\bkunoichi\b", "japanese female ninja", None, None), (r"\b(?:yakuza|yakusa)\b(?! film)", "japanese yakuza", None, None),
    (r"\b(?:student (?:council|body) president|class (?:rep|representative|president)|head (?:girl|boy)|prefect|school idol|student council (?:member|secretary|treasurer))\b", "class president", None, None),
    (r"\b(?:football |soccer |match )?(?:referee|linesman|umpire)\b(?=[^.]*\b(?:whistle|yellow card|red card|football|soccer|kit|pitch)\b)", "football referee, black polo shirt, black shorts, black football socks", None, None),
    (r"\bseeress\b|\bv[oö]lva\b|\b(?:female )?(?:oracle|soothsayer|prophetess)\b", "priestess", None, None), (r"\bvestal(?: virgin)?\b", "roman priestess", None, None), (r"\bretiarius\b", "", None, None), (r"\b(?:norse )?jarl\b", "viking jarl", None, None),
    (r"\bcover(?:ed|s|ing)?(?: (?:his|her|the))? (?:face|mouth and nose|nose and mouth)\b(?= (?:except|but|save))|\b(?:face|head) (?:is )?(?:fully |completely )?(?:covered|hidden|masked|wrapped)(?:(?: except| but| save)(?: for)? (?:the |his |her )?eyes?)?\b", "ninja mask", "masked", None),
    (r"\b(?:bandana|scarf|cloth|kerchief|neckerchief|shemagh) (?:pulled |tied |wrapped |worn )?(?:up )?(?:over|across|round|around|covering) (?:(?:his|her|the|their) )?(?:nose(?: and (?:the )?mouth)?|mouth(?: and (?:the )?nose)?|lower face|face)\b", "bandana mask", None, None),
    (r"\bshirt(?:less)? collar\b|\bwhite collar\b(?= *(?:$|[,;.]))", "", None, None),
    (r"\b(?:one|a single|only one) (?:[a-z]+ )?horn (?:is )?(?:broken|snapped|missing)\b", "broken left horn", None, None),
)
_FAMILY = (
    (re.compile(r"(?i)\bgreat[- ]?grand(?:ma|mother|pa|father|dad|mum|parents?)\b"), 86, 9, True), (re.compile(r"(?i)\byoung(?:ish)? grand(?:ma|mother|pa|father|dad)\b"), 50, 6, True),
    (re.compile(r"(?i)\b(?:grand(?:ma|mother|pa|father|dad|mum|mama|papa)|grannie|granny|gramps|nanna|nana|gran|babushka|abuela|abuelo|oma|opa)\b(?!'s)"), 67, 14, True),
    (re.compile(r"(?i)\b(?:aunt(?:ie|y)?|uncle)\b(?!'s)"), 44, 11, False), (re.compile(r"(?i)\b(?:dad|daddy|father|mom|mum|mommy|mummy|mother|step(?:mom|mum|dad|mother|father)|soccer mom|housewife)\b(?!'s| (?:superior|nature|teresa|goddess|of god|earth|christmas))"), 34, 16, False),
)
_NOVICE = re.compile(r"(?i)\b(?:apprentice|trainee|rookie|novice|fresh recruit|new recruit|cadet|fledgling|newbie|prodigy|side ?kick|tomboy|e-?girl|e-?boy|idol|squire|acolyte|initiate|page boy|errand boy|cabin boy|stable boy|freshman|teen(?:age)? \w+)\b")
_YOUNG = re.compile(r"(?i)\b(?:pig ?tails|twin ?tails|space buns|dental braces|braces on (?:his|her) teeth|perky|spunky|kawaii|skater|crop ?top|mini ?skirt|septum|eyebrow slit|fishnets?|(?:pastel|neon|bubblegum|hot) (?:pink|blue|green|purple) (?:hair|pigtails|bob|dreads)|split[- ]dye|school ?bag|high ?tops|backwards cap|gamer|cosplay|love interest|bad boy|college|campus)\b")
_NOT_YOUNG = re.compile(r"(?i)\b(?:gr[ae]y(?:ing)?|silver|white|salt[- ]and[- ]pepper|bald(?:ing)?|receding) (?:[a-z-]+ ){0,2}(?:hair|beard|bun|braids?|moustache|curls|ponytail|temples)\b|\b(?:wrinkl\w+|old|elderly|aged|mature|middle[- ]aged|veteran|retired|weathered|grizzled|laugh lines|crow'?s feet|ancient)\b")
_LIVED = re.compile(r"(?i)\b(?:laugh lines|crow'?s feet|(?:silver|gr[ae]y|white) (?:streaks?|strands?) in|smile lines|beer (?:gut|belly)|dad bod|receding hairline|greying|graying|going gr[ae]y)\b")


def age_of(text, role=None, name=None, seed=0):
    """(age, the word that says it) when no age was given, or None. The words of a family say more than an occupation: a granny who sells jam is no shopkeeper of forty."""
    from . import roles, words

    dice = lambda n: zlib.crc32(f"{seed}/life".encode()) % n
    old = roles.table().get(role, {}).get("age", (0, 0)) if role else (0, 0)
    w = next((x for x in str(name or "").lower().split() if x in ("old", "elderly", "ancient", "retired", "young")), None)
    if w and not (w != "young" and old[0] >= 60) and not (w == "young" and old[1] <= 30):  # "old prospector" is the name of an occupation and says how old he is
        return float(words._AGES[w] - (4 if w == "old" else 0) + dice(5)), w
    for rx, lo, span, always in _FAMILY:
        if (m := rx.search(text)) and (always or not role or role in roles.FAMILY or role == "civilian"):
            return float(lo + dice(span)), m[0]
    if (m := _NOVICE.search(text)) and (not role or old[1] > 30) and not _NOT_YOUNG.search(text):
        return float(19 + dice(6)), m[0]
    if not role and (m := _LIVED.search(text)):
        return float(43 + dice(12)), m[0]
    if (not role or role in ("cosplayer", "gamer", "punk", "goth")) and (m := _YOUNG.search(text)) and not _NOT_YOUNG.search(text) and not re.search(r"(?i)\bpunk\b(?=.*\bgran)", text):
        return float(20 + dice(8)), m[0]
    return None


_TIMES = (
    ("medieval", r"gambeson|chain ?mail|hauberk|mail (?:shirt|coif)|(?<=and )mail\b|tabard|surcoat|jerkin|arming sword|broad ?sword|long ?bow|crossbow|short ?sword|halberd|mace and shield"),
    ("western", r"stetson|six[- ]shooters?|spurs|lasso|tin star|ten[- ]gallon|winchester|wild west|old west|duster(?: coat)?(?=.*\b(?:revolvers?|hat|bandana|holsters?)\b)"),
    ("victorian", r"ulster(?: coat)?|crinoline|bustle|street urchin|gas ?lamps?|scotland yard|(?:bowler|top) hat(?=.*\b(?:waistcoat|cane|muffler|mutton|side ?burns|pocket watch)\b)"),
    ("roman", r"stola|toga|gladius|legion\b"), ("japan", r"hakama|shuriken|shogun|daimyo"),
)


def era_of(text):
    """"gambeson and mail, short sword": the time these things belong to, or None"""
    return next((k for k, rx in _TIMES if re.search(rf"(?i)\b(?:{rx})\b", text)), None)


_WAR = re.compile(r"(?i)\b(?:191[4-8]|ww ?1|wwi|world war (?:one|1|i)|first world war|great war|western front|verdun|the somme|ypres|gallipoli|brodie|puttees|stahlhelm|pickelhaube)\b")
_TOMMY = {"tommy": "British", "tommies": "British", "poilu": "French", "poilus": "French", "doughboy": "American", "doughboys": "American", "anzac": "Australian", "landser": "German"}


def _great_war(text, params, notes):
    """The soldiers of 1914 to 1918 have names of their own"""
    war = _WAR.search(text)
    m = re.search(r"(?i)\b(?:(?:british|french|american|australian|german) )?(poilus?|doughboys?|anzac|landser)\b", text) or re.search(r"(?i)\b(?:british |english )?(tommy|tommies)\b", text) if war or re.search(r"(?i)\b(?:british|english) tommy\b|\bpoilu|\bdoughboy|\banzac\b", text) else None
    if m:
        return text[:m.start()] + f"{_TOMMY[m[1].lower()]} great war soldier" + text[m.end():]
    if war:
        text = re.sub(r"(?i),?\s*\b(?:(?:in|of|during|from) )?(?:the )?(?:ww ?1|wwi|world war (?:one|1|i)|first world war|great war(?! soldier))\b", "", text) if re.search(r"(?i)\b(?:storm ?trooper|infantry\w*|rifleman|foot soldier|trooper|soldier|trench raider)\b", text) else text
        text = re.sub(r"(?i)\b(?:storm ?trooper|infantry ?(?:man|soldier)?|rifleman|foot soldier|trooper|soldier|trench raider)\b(?<!war soldier)", "great war soldier", text, count=1)
    return text


_AWHILE = r"(?<!\bnot )(?<!\bno )(?<!\bnever )(?<!\bthe )(?<!\bfor )(?<!\bthese )(?<!\bwithin )(?<!\bin )(?<!\bevery )(?<!\bhis )(?<!\bher )(?<!\btheir )"  # "for the past 20 years" is no age
_AT_WORK = r"(?!\s*(?:years?|yrs?)\s+(?:of (?!age)|ago|in\b|at\b|before|after|later|earlier|long|as\b|with\b|behind|since|working|service|experience|married))"


_WAR2 = re.compile(r"(?i),?\s*\b(?:(?:in|of|during|from|on|at) )?(?:the )?(?:ww ?2|wwii|world war (?:two|2|ii)|second world war|d[- ]day|normandy(?: landings?)?|stalingrad|eastern front|omaha beach)\b(?:[ ,]*(?:in )?19(?:39|4[0-5]))?|,?\s*\b(?:in )?19(?:39|4[0-5])\b")
_FIGHTER = re.compile(r"(?i)\b(?:soldier|infantry ?(?:man|soldier)?|rifleman|trooper|conscript|grunt|recruit|paratrooper)s?\b")


def _second_war(text, params):
    """"an american GI in world war two", "a wehrmacht soldier", "red army soldier, 1943": the outfits of 1939 to 1945 have names of their own"""
    t = re.sub(r"\bG\.I\.|\bGIs?\b", "soldier", text)  # the gi of a karate fighter is written small
    t = re.sub(r"(?i)\b(american|us|u\.s\.) gi\b", r"\1 soldier", t)
    army = re.search(r"(?i)\b(wehrmacht|red army)\b", t)
    if not (t != text or _WAR2.search(t) or army) or not (_FIGHTER.search(t) or army) or re.search(r"(?i)\b(?:great war|zombie|alien|space)\b", t):
        return text
    she = re.search(r"(?i)\b(?:she|her|woman|female|girl)\b", t)
    look = "ww2_field_grey" if re.search(r"(?i)\b(?:german|wehrmacht)\b", t) and not she else "ww2_eastern" if re.search(r"(?i)\b(?:soviet|russian|red army)\b", t) else "ww2_infantry"
    params.setdefault("outfit.look", look)
    t = re.sub(r"(?i)\bwehrmacht\b", "german", re.sub(r"(?i)\bred army\b", "russian", t))
    t = _WAR2.sub("", t)
    return t if _FIGHTER.search(t) else re.sub(r"(?i)\b(german|russian)\b", r"\1 soldier", t, count=1)


def _numbers(text, params, notes):
    """"gaunt, sixty, shaved head", "thirtyish", "older than fifty but younger than sixty" -> years"""
    years = lambda n: f"{max(int(round(n)), 18)} years old"
    text = re.sub(rf"(?i)\b(?:(?:a bit |slightly |well )?(?:older than|over|more than|above|past)|between) ({_AGE})(?: years?(?: old)?)?,? (?:but|and|yet) (?:(?:still )?(?:younger than|under|less than|below|not yet|not over) )?({_AGE})\b{_NO_UNIT}(?: years?(?: old)?)?", lambda m: years((number(m[1]) + number(m[2])) / 2), text)
    text = re.sub(rf"(?i){_AWHILE}\b(well |way |just |slightly |a bit |a little )?(?:older than|over|past|above|on the wrong side of) ({_AGE})\b{_NO_UNIT}{_AT_WORK}(?: years?(?: old| of age)?)?", lambda m: years(number(m[2]) + (8 if (m[1] or "").strip().lower() in ("well", "way") else 2 if m[1] else 4)), text)
    text = re.sub(rf"(?i){_AWHILE}\b(just |slightly |a bit |a little )?(?:younger than|under|below|not yet|not even|on the right side of) ({_AGE})\b{_NO_UNIT}{_AT_WORK}(?: years?(?: old| of age)?)?", lambda m: years(number(m[2]) - (1 if m[1] else 3)), text)
    text = re.sub(rf"(?i)\b({_AGE})[- ]?ish\b", lambda m: years(number(m[1])), text)
    if (m := re.search(rf"(?i)\b(?:for|over|past|last) (?:the (?:past|last) )?(?:(?:over|more than|almost|nearly|about|some) )?({_AGE}) (?:years|winters)\b|\b({_AGE}) (?:years|winters) (?:of (?:experience|service|hard work)|at sea|in the (?:army|navy|force|job|trade|business|mines|kitchen|fields?|police|legion))\b", text)) and not re.search(rf"(?i)\b(?:aged? |{_AGE}[- ]years?[- ]old|years old)|(?:^|[,(;:])\s*(?:1[89]|[2-9]\d)\s*(?=[,;).]|$|-year|y/?o\b)", text) and 5 < (n := number(m[1] or m[2])) < 60:
        text += f", {min(n + 21, 85)} years old"  # "has cooked here for over 40 years"
    words_ = _AGE.replace("|1[89]|[2-9]\\d", "")
    text = re.sub(rf"(?i)\b(man|woman|lady|gentleman|guy|fellow|person|male|female|widow|widower|beauty|spinster|bachelor|[a-z]+(?:er|or|ist|ess)) of ({words_})(?=\s*(?:[,;).]|$|with\b|in\b|and\b|who\b))", lambda m: f"{m[1]}, {years(number(m[2]))}", text)
    return re.sub(rf"(?i)((?:^|[,;(]|\bat|\bage(?:d)?)\s*)({words_})(?=\s*(?:[,;).]|$))", lambda m: f"{m[1]}{years(number(m[2]))}", text)


def _sewn(text, params, notes):
    """"one eye sewn shut", "left eye swollen shut\""""
    m = re.search(r"(?i),?\s*(?:\b(?:with|has|and|his|her|the|one) )*(?:\b(left|right) )?eye (?:is |was |has been )?(sewn|sewed|stitched|swollen|glued|permanently) (?:shut|closed|together)\b", text)
    if not m:
        return text
    side = (m[1] or "left").lower()
    params.setdefault(f"expression.eyeBlink{side.title()}", 1.0)
    said = re.sub(r"(?i)^(?:with|has|and|his|her|the) ", "", m[0].strip(" ,"))
    if m[2].lower() == "swollen":
        params.setdefault(f"bruise.eye_{side}", .8)
        return text[:m.start()] + text[m.end():]
    from .remarks import _say
    _say(notes, f"'{said}': the {side} eye is closed for good (expression.eyeBlink{side.title()}) and has a scar; stitches are not there.")
    return f"{text[:m.start()]}, scar over the {side} eye{text[m.end():]}"


_CROWD = re.compile(r"(?i)^\s*(?:the )?(?:two|three|four|five|six|a (?:pair|couple|group|band|gang|squad|team|bunch|crew|crowd) of|several|some)\s+((?:(?!and\b|with\b)[a-z-]+ ){0,3}?)(brothers|sisters|twins|men|women|guys|girls|boys|soldiers|guards|knights|thugs|villagers|pirates|bandits|friends|siblings|nurses|cops|monks|nuns|kids|workers|farmers|sailors|people)\b")
_ONE = {"brothers": "man", "sisters": "woman", "men": "man", "women": "woman", "guys": "man", "girls": "girl", "boys": "boy", "twins": "person", "friends": "person", "siblings": "person", "people": "person", "kids": "teenager"}


def _only_prop(word):
    """A thing for the hand that this program does not make and that is no garment: its colour means nothing ("a yellow card", "a red balloon")"""
    from . import lexicon as lx, words

    return word in words._PROPS and word not in ("bow", "net", "fan", "stick", "flower", "rose", "ball") and word not in lx.PATTERNS and not words._head_noun(word)[1]


def _one_of(text, notes):
    """"two brothers, one tall one short": one call makes one person"""
    n = re.match(r"(?is)^\s*(?:(?:the |these )?(?:two|three|four|five|six|\d) (?:[a-z]+ )?(?:npcs|characters|people|persons|humans)\s*[:,.-]\s*)?(?:1[.)]|a\)|first:)\s*(.+?)[\s;,.]*(?:2[.)]|b\)|second:)\s*(?=\S)", text) or re.match(r"(?is)^\s*(?:the |these )?(?:two|three|four|five|six|\d) (?:[a-z]+ )?(?:npcs|characters|people|persons|humans)\s*:\s*(an? .+?)(?:;|,? and (?=an? )|,(?= an? )|\n)", text)
    if n and not re.match(r"(?i)[a-z /'-]{2,30}:", n[1]):
        from .remarks import _say
        _say(notes, "These are several people: one call makes one person, this is the first of them. Call again for each of the others, or let random_humanoids make a group with a theme.", "warning")
        return n[1]
    m = _CROWD.match(text)
    if not m:
        return text
    from .remarks import _say
    one = _ONE.get(m[2].lower(), m[2].lower().rstrip("s"))
    _say(notes, f"'{m[0].strip()}': one call makes one person, this is the first. For the others call again with another name (\"Tom's brother\" has the face of Tom's family), or let random_humanoids make a group with a theme.", "warning")
    rest = re.sub(r"(?i)\bone ((?:[a-z-]+ ?){1,3}?),? (?:and )?(?:the other|one) (?:[a-z-]+ ?){1,3}(?=$|[,.;])", r"\1", text[m.end():])
    return f"{m[1]}{one}{rest}"


def _qualities(q):
    """"sheer black", "suede, tan", "dark green silk" -> the same without commas, or None when it says more than colour, cloth, pattern and cut"""
    from . import lexicon as lx, words

    t = re.sub(r"\s+", " ", re.sub(r"(?i),|\band\b|\binstead\b|\bplease\b|\bcolou?red\b|\bmade (?:out )?of\b", " ", q)).strip().lower()
    hues, left = words._colours(t)
    cloth = [w for w in sorted(lx.MATERIALS.keys() | lx.PATTERNS.keys(), key=len, reverse=True) if re.search(rf"\b{re.escape(w)}\b", left)]
    for w in cloth:
        left = re.sub(rf"\b{re.escape(w)}\b", " ", left)
    left = [w for w in left.split() if w not in words._MILD and w not in ("a", "an", "the", "in", "of", "more", "all", "completely", "very", "lighter", "darker", "brighter", "bright", "dark", "light", "pastel")]
    return t if t and not left and (hues or cloth) else None


def _controls(pre, q, P):
    """"dark green silk" on the jacket -> {"jacket.color": "#...", "jacket.fabric": "satin"}: the garment itself stays"""
    from . import lexicon as lx, words

    hues, left = words._colours(q)
    out = {}
    for table, name in ((lx.PATTERNS, "pattern"), (lx.MATERIALS, "fabric")):
        w = next((w for w in sorted(table, key=len, reverse=True) if re.search(rf"\b{re.escape(w)}\b", left)), None)
        if w and f"{pre}.{name}" in P and isinstance(table[w], str) and table[w] in P[f"{pre}.{name}"].choice_ids:
            out[f"{pre}.{name}"] = table[w]
            left = re.sub(rf"\b{re.escape(w)}\b", " ", left)
    if hues:
        out[f"{pre}.color"] = hues[0][1]
    if len(hues) > 1:
        out[f"{pre}.pattern_color" if f"{pre}.pattern" in out and f"{pre}.pattern_color" in P else f"{pre}.color2"] = hues[1][1]
    return {k: v for k, v in out.items() if k in P}


def _worn_now(has, pre):
    """Is something of this kind on, named or from the outfit?"""
    from .outfit import library, looks

    now = str((has or {}).get(f"{pre}.item", "auto"))
    slot = next((s for s, x in library.SLOTS.items() if x[2] == pre), None)
    return now not in ("auto", "none", "") or now == "auto" and slot in looks.table().get(str((has or {}).get("outfit.look")), {}).get("wear", {})


_GARMENT_COMMA = re.compile(r"(?i)\b((?:an? |the |his |her )?)((?:(?!in\b|with\b|and\b|wearing\b|an?\b|the\b)[a-z-]+ ){0,2})(dress|gown|skirt|blouse|shirt|t-?shirt|top|sweater|jumper|cardigan|hoodie|jacket|coat|cape|cloak|robe|trousers|pants|jeans|leggings|shorts|boots|shoes|sneakers|heels|gloves|hat|scarf|suit), ([a-z][a-z -]+?)(?=\s*(?:$|[,;.]))")


def _behind(text):
    """"a tulle skirt, pastel pink", "a fur coat, white fur": what a garment is like may stand behind the comma"""
    def put(m):
        q = m[4].strip()
        return f"{m[1]}{q} {''.join(w + ' ' for w in m[2].split() if w.lower() not in q.lower().split())}{m[3]}" if len(q.split()) > 1 and _qualities(q) else m[0]
    return _GARMENT_COMMA.sub(put, text)


_BANDAGED = (re.compile(rf"(?i)\b(?:(?:she|he|they)(?:'s| has| have| was| were| is| got| gets)*(?: just)? )?(?:got |been |get )?{_ARM_WOUND} (?:in|on|at) (?:the |his |her |one |their )?(?:(?:left|right|upper|lower) )*(arm|forearm|wrist|shoulder|elbow)\b|\b(?:with |has )?(?:his |her |one |an? )?(?:bandaged|wounded|injured|bleeding) (?:(?:left|right) )?(arm|forearm|wrist)\b|\b(?:with )?(?:(?:his|her|one) )?(?:(?:left|right) )?(?:arm|forearm|wrist) (?:is |all )?(?:bandaged|wrapped in bandages|in bandages)\b|\b(?:with )?(?:an? )?(?:bite|wound|cut|gash|bandage)s? (?:on|in|round|around) (?:his |her |the |one )?(?:(?:left|right) )?(arm|forearm|wrist)\b"),
             re.compile(r"(?i),?\s*(?:\b(?:he|she|they)(?:'s| is| has| got)* )?(?:and )?(?:(?:wounded|injured|hit|shot|cut|bleeding) (?:in|on|from) (?:the |his |her )?head(?:,? (?:with )?(?:an? )?(?:bloody )?bandages? (?:round|around|on) (?:it|his head|her head|the head))?|(?:with )?(?:an? )?(?:bloody |white )*bandages? (?:round|around|on|over) (?:the |his |her )?(?:head|forehead)|(?:with )?(?:an? )?(?:bandaged head|head bandage)|(?:with )?(?:his |her )?head (?:is )?(?:bandaged|wrapped in bandages|in bandages))\b"))


def _bandages(text, params, notes, wish_=False):
    """A wound on the arm is shown by a bandage, one on the head by a white band and some blood"""
    from .remarks import _say

    arm, head = _BANDAGED
    if m := arm.search(text):
        params["bracelet.item"] = "arm_bandage"
        if wish_ and not re.search(r"(?i)bandage", m[0]):
            params.setdefault("outfit.blood", .3)
        _say(notes, f"'{m[0].strip()}': the skin of the body has no open wounds, so a bandage on the arm shows it (bracelet.item=arm_bandage).")
        text = text[:m.start()] + text[m.end():]
    if m := head.search(text):
        params |= {"hat.item": "headband", "hat.color": "#e9e4d8"}
        params.setdefault("blood.head", .35)
        _say(notes, f"'{m[0].strip(' ,')}': there is no head bandage, so a white band round the head and some blood stand in for it (hat.item=headband, blood.head).")
        text = text[:m.start()] + text[m.end():]
    return text


_OCCASION = tuple((re.compile("(?i)" + rx), clothes) for rx, clothes in (  # where somebody is or what he does says what he wears, when no clothes, no job and no time are named
    (r"\b(?:on|at|to|along|by) (?:the|a) (?:[a-z]+ )?(?:beach|seaside|pool|poolside|swimming pool)\b|\bsunbathing\b", "beach clothes"),
    (r"\b(?:jogging|jogger|sprinting|running (?:in|through|along|around|on|a (?:race|marathon))|(?:for|on) (?:a|his|her) (?:morning |evening |daily |quick )?(?:run|jog)|go(?:es|ing) running)\b", "running clothes"),
    (r"\b(?:work(?:ing|s) out|exercising|lifting weights|(?:at|in|hitting) the gym|doing (?:yoga|pilates|push[- ]?ups|squats|sit[- ]?ups))\b", "gym clothes"),
    (r"\b(?:skiing|snowboarding|sledding|sledging)\b|\bon the (?:ski )?slopes\b", "ski clothes"),
    (r"\bin (?:the )?(?:middle of )?(?:the )?(?:deep |cold |fresh )?(?:winter|snow)\b|\bon an? (?:cold|snowy|freezing|frosty|icy|winter'?s?) (?:winter )?(?:day|morning|night|evening|afternoon)\b|\bice[- ]skating\b|\bbuilding a snowman\b|\bshovell?ing snow\b", "winter clothes"),
    (r"\bjob interview\b|\b(?:at|in) (?:the|an|his|her) office\b|\b(?:in|at) a business meeting\b", "office clothes"),
    (r"\b(?:hiking|trekking|backpacking|camping|on a hike|climbing a mountain)\b", "hiking clothes"),
    (r"\b(?:in|going to|ready for) bed\b|\bsleepwalking\b|\bjust (?:woke|woken|got) up\b", "pyjamas"),
    (r"\b(?:at|to) (?:a|the) (?:birthday |house |new year'?s? (?:eve )?)?party\b|\bclubbing\b|\bon a night out\b", "party clothes"),
    (r"\b(?:at|to) (?:a|the) (?:masked|masquerade|venetian) ball\b|\bat a masquerade\b", "a masquerade costume")))


def _occasion(text):
    """A woman on the beach, a man walking his dog in winter: the words for the right clothes are added."""
    hit = next(((m, clothes) for rx, clothes in _OCCASION if (m := rx.search(text))), None)
    if not hit or era_of(text) or re.search(r"(?i)\b1\d{3}s?\b|\b(?:medieval|ancient|victorian|edwardian|roman|viking|century|stone age|colonial|(?:twen|thir|for|fif|six)ties)\b", text) or re.search(r"(?i)\b(?:wear(?:s|ing)?|dressed|naked|nude|clad|clothes|clothing|outfit|uniform|costume)\b", text):
        return text
    from . import roles, words

    rest = (text[:hit[0].start()] + " " + text[hit[0].end():]).lower()
    if roles.find(text)[0].role or any(w in words._species_words() for w in re.findall(r"[a-z]+", rest)) or any(words._head_noun(w)[1] for w in re.findall(r"[a-z]{3,}", rest) if w not in ("dog", "watch", "ring", "back", "top", "bottom")):
        return text
    return f"{text.rstrip(' .')}, in {hit[1]}"


def before(text, params, notes):
    from .remarks import _say

    text = _occasion(text)
    text = _numbers(_second_war(_great_war(_one_of(text, notes), params, notes), params), params, notes)
    text = _bandages(_sewn(text, params, notes), params, notes)
    text = _behind(text)
    if re.search(r"(?i)\bpossessed\b", text) and re.search(rf"(?i)\b(?:{HUE}|glowing|milky) eyes?\b", text):  # his eyes are named: they are not white
        text = re.sub(r"(?i)\bpossessed\b", "sickly", text)
        params.setdefault("marks.veins", .7)
        params.setdefault("marks.dark_circles", 1.0)
    for rx, new, controls, note in RULES:
        for m in list(re.finditer(rx, text, re.I))[::-1]:
            said = re.sub(r"(?i)^(?:with|and|has|an?|the) ", "", m[0].strip(" ,"))
            put = new(m) if callable(new) else m.expand(new) if "\\" in new else new
            if controls == "patch" and re.search(r"(?i)\beye ?patch|\bblind\b|\bmilky\b", text) or controls == "metal" and not re.search(r"(?i)\b(?:robot|android|automaton|golem|mechanical|machine|construct)\b", text) \
                    or controls == "ball" and re.search(r"(?i)\b(?:gown|dress|suit|tuxedo|uniform|costume|tailcoat|frock)\b", text) \
                    or controls == "vest" and (not re.search(r"(?i)\b(?:muscular|muscles|gym|thug|sweat\w*|boxer|body ?builder|prison\w*|inmate|trucker|wrestler|brute|bouncer|weight ?lifter|sailor|docker|construction)\b", text) or re.search(r"(?i)\b(?:suit|shirt|tie|cowboy|western|sheriff|leather|waiter|bartender|butler)\b", text)):
                if controls != "ball":
                    continue
                put = ""
            elif controls == "ball":
                put = "in a ball gown" if not re.search(r"(?i)\b(?:he|his|him|man|gentleman|guy|male|prince|lord|duke|king|count|baron)\b", text) else "in a tailcoat"
            if controls in ("patch", "metal", "ball", "vest"):
                controls_ = {"left_eye": "blind"} if controls == "patch" else {}
            if controls == "metal":  # "a robot butler, brass": before the word that it belongs to
                rest = text[:m.start()].rstrip(" ,") + text[m.end():]
                text = re.sub(r"(?i)\b(robot|android|automaton|golem|mechanical|machine|construct)", rf"{m[1]} \1", rest, count=1)
                continue
            if controls == "prop":  # "a skateboard under his arm": only behind a thing that is not made here
                before_ = re.findall(r"[a-z]+", text[:m.start()].lower())[-1:]
                from . import words
                if not before_ or before_[0] not in words._PROPS:
                    continue
                controls_ = {}
            if controls is None and put == "nordic":
                if not re.search(r"(?i)\b(?:bunad|norwegian|swedish|danish|finnish|icelandic|scandinavian|nordic|swiss|slovak|czech|hungarian|polish|romanian|estonian|latvian|lithuanian)\b", text):
                    continue
                put = "white blouse, red waistcoat, long black skirt, white apron, white headscarf" if re.search(r"(?i)\b(?:she|her|woman|lady|girl|female|wife|mother|grandma)\b", text) else "white dress shirt, red waistcoat, black knee breeches, white knee socks, black shoes"
                _say(notes, f"'{said}': there is no costume of this land, so {put} stand in for it.")
            if controls == "split":  # half black, half white hair
                hue = _hue(m[2] or m[4])
                controls_ = {"hair.two_tone": 1.0, "hair.second_color": hue} if hue else {}
            elif controls == "sleeves":
                controls_ = {}
                put = re.sub(r"(?i)^(puffed|puff|billowing|bell|flared) sleeved", "puffy sleeved", put)
                m0 = re.search(r"(?i)((?:(?!(?:in|an?|the|with|wearing|and)\b)[a-z-]+ ){0,3})$", text[:m.start()])
                text = f"{text[:m0.start()]}{put.rsplit(' ', 1)[0]} {m0[1]}{put.rsplit(' ', 1)[1]}{text[m.end():]}"
                continue
            elif controls in ("prop", "patch", "ball", "metal", "vest"):
                pass
            elif controls == "leaves":
                controls_ = {f"{'dress' if (m[1] or m[2]).lower() in ('dress', 'gown') else 'bottom' if (m[1] or m[2]).lower() == 'skirt' else 'top'}.pattern": "leaves"}
            elif controls == "masked":
                controls_ = {}
                put = "ninja mask" if re.search(r"(?i)\bninja|kunoichi|assassin|shinobi\b", text) else "balaclava"
            else:
                controls_ = controls or {}
            for k, v in controls_.items():
                params.setdefault(k, v)
            if note:
                _say(notes, note.lstrip("!").format(f"'{said}'"), "warning" if note[0] == "!" else "info")
            text = text[:m.start()] + put + text[m.end():]
    from .poses import MOODS as faces
    if re.search(r"(?i)\bsing(?:ing|s)\b(?! (?:bird|bowl|voice))", text) and "singing" in faces:
        params.setdefault("expression.mood", "singing")
    if re.search(r"(?i)\byawn(?:ing|s)?\b", text) and "yawning" in faces:
        params.setdefault("expression.mood", "yawning")
        text = re.sub(r"(?i),?\s*\b(?:is |and |who )*yawn(?:ing|s)?\b", "", text)
    return re.sub(r"\s{2,}", " ", re.sub(r"(?:,\s*){2,}", ", ", text)).strip(" ,") or "a person"


# ---------------------------------------------------------------- JSON
_CLOTHES = frozenset("clothing clothes outfit attire wearing wears costume apparel wardrobe garments equipment gear".split())
_PLACES = {k: v for v, ks in {"shirt": "upper upper_body upperbody torso chest top body upper_clothes base", "trousers": "lower lower_body lowerbody legs bottom bottoms lower_clothes", "shoes": "feet footwear shoes foot", "hat": "head headwear headgear hat", "gloves": "hands handwear gloves",
                              "jacket": "outer outerwear over outer_layer jacket coat", "mask": "face mask", "glasses": "eyes eyewear glasses", "scarf": "neck neckwear", "belt": "waist belt", "backpack": "back backpack", "accessories": "accessory accessories extras extra other misc jewelry jewellery"}.items() for k in ks.split()}
_NOT_IN = frozenset("negative_prompt negative negatives avoid exclude excluded do_not_include dont_include without not_wearing must_not_have negative_tags forbidden".split())
_TEXTS = frozenset("traits physical_traits character_traits tags keywords attributes details extra_details bio backstory summary concept prompt text positive_prompt appearance_details additional_details features distinguishing_features distinctive_features notable_features physical_features special_features visual_description".split())  # words about somebody under another name
_PICTURE = re.compile(r"(?i)blur|quality|extra|deform|mutat|watermark|\btext\b|signature|ugly|cropped|jpeg|artifact|low[- ]?res|\bbad\b|anatomy|finger|limb|duplicate|disfigur|error|worst|saturat|noise|grain|nsfw|nud|naked|child|underage|cartoon|anime|3d|render|logo|frame|border|out of")
_GAME_KEYS = frozenset("""level lvl hp mp xp exp health max_health mana stamina armor_class ac alignment stats abilities ability skills spells inventory loot drops quest quests dialogue dialog lines hostile behavior behaviour ai ai_type
spawn spawn_point spawnpoint prefab script id uid uuid npc_id rarity price cost damage attack defense defence dps cooldown strength dexterity constitution intelligence wisdom charisma luck perception endurance agility faction_id""".split())  # what a game keeps about somebody
_NAME_KEYS = ("item", "type", "name", "garment", "kind", "style", "description", "piece", "value")


def _one_garment(v, place):
    """{"type": "hoodie", "color": "red", "material": "wool"} -> "red wool hoodie\""""
    if v is None or v is False or isinstance(v, str) and v.strip().lower() in ("", "none", "no", "nothing", "null", "n/a", "bare", "empty"):
        return {"shoes": "barefoot", "accessories": ""}.get(place, f"no {place}")
    if isinstance(v, dict):
        q = {re.sub(r"[\s-]+", "_", str(k)).lower(): x for k, x in v.items() if x not in (None, "", False)}
        noun = next((str(q[k]) for k in _NAME_KEYS if isinstance(q.get(k), str)), place)
        hue = q.get("color", q.get("colour", q.get("primary_color", "")))
        hue = " and ".join(map(str, hue)) if isinstance(hue, (list, tuple)) else str(hue)
        more = [str(q[k]) for k in ("condition", "state", "fit", "pattern", "material", "fabric") if isinstance(q.get(k), str) and q[k].lower() not in ("solid", "plain", "normal", "new")]
        return " ".join(x for x in (*more[:-1], hue, *more[-1:], noun) if x)
    if isinstance(v, (list, tuple)):
        return ", ".join(x for x in (_one_garment(x, place) for x in v) if x)
    return str(v)


def flat_keys(flat, P, notes):
    """The keys that other programs use: {"ageRange": ...}, {"clothing": {"upper": ..., "feet": ...}}, {"negative_prompt": "hat, blurry"}"""
    from .remarks import _say

    out, worn, more = {}, {}, []
    done, game, hues = set(), [], []
    from . import words
    for k, v in flat.items():
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(x, (int, float)) and not isinstance(x, bool) for x in v):  # {"age": [30, 40]}
            _say(notes, f"'{k}': from {v[0]:g} to {v[1]:g} was read as {sum(v) / 2:g}. One call makes one person; for a range give another seed and another number.", "info", str(k))
            v = sum(v) / 2
        if str(k).lower().endswith("hair.length") and isinstance(v, str) and re.search(r"[a-z]", v):  # {"hair": {"length": "short"}}: a cut of that length; {"hair": {"type": "box braids", "length": "waist"}}
            cut = next((x for x in flat if str(x).lower() in ("hair", "hairstyle") or str(x).lower().endswith(("hair.style", "hair.type", "hair.cut", "hair.hairstyle"))), None)
            far = f"{v} length" if re.fullmatch(r"(?i)(?:chin|ear|neck|shoulder|chest|waist|hip|knee|ankle|bra|jaw|collarbone|mid[- ]back)s?", v.strip()) else v
            if cut is None or isinstance(flat[cut], str) and far != v:  # "long" beside a cut is a value of hair.length itself
                out["hair"] = f"{far} {flat[cut] if cut is not None else ''}".strip()
                out.pop(cut, None) if cut != "hair" else None
                done.add(cut)
                continue
        if k in done:
            continue
        key = re.sub(r"[\s-]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(k))).lower()
        if key.split(".")[0] in _GAME_KEYS and k not in P and words.meaning(k, v)[0] is None:
            game.append(str(k))
            continue
        if isinstance(v, str):
            low = v.strip().lower()
            if key in ("type", "kind", "category"):  # {"type": "NPC"}, {"type": "guard"}
                if low not in ("npc", "pc", "character", "human", "humanoid", "person", "player", "enemy", "ally", "boss", "mob", "unit", "actor", "hero", "villain", "companion", "protagonist", "antagonist") and not {"occupation", "role", "job", "class", "profession"} & set(flat):
                    out["occupation"] = v
                continue
            if (key in ("hair", "hairstyle") or key.endswith(("hair.style", "hair.type", "hair.cut", ".hairstyle"))) and "description" not in key and low in ("short", "long", "medium", "medium length", "medium-length", "shoulder length", "shoulder-length", "very short", "very long"):
                out["hair"] = f"{low} hair"  # no name of a cut: the words know what is short on a man and on a woman
                continue
            if key in ("main_hand", "mainhand", "right_hand", "primary_weapon") and "weapon" not in flat and re.search(r"[a-z]{3}", low):
                out["weapon"] = v
                continue
            if key.split(".")[0] in ("palette", "color_palette", "colour_palette", "theme_colors", "colors", "colours") and key.split(".")[-1] in ("primary", "secondary", "accent", "main", "base", "tertiary", "highlight"):
                hues.append(v)
                continue
            if key in _PLACES and key not in ("eyes", "face", "body", "neck", "hands") and _garment(low):  # {"torso": "leather armor", "legs": "chainmail leggings", "feet": "iron boots", "head": "hood"}
                worn[key] = v
                continue
            if key in ("armor", "armour") and re.search(r"\b(?:iron|steel|metal|spiked)\b", low) and not re.search(r"sci|power|exo|space|mail|scale|cyber|leather", low):
                v = "plate armour"
        if k in P or str(k).startswith("_"):
            out[k] = v
            continue
        parts = [re.sub(r"[\s-]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", x)).lower() for x in str(k).split(".")]
        if parts[-1] in _CLOTHES and isinstance(v, dict) and sum(re.sub(r"[\s-]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(x))).lower() in _PLACES for x in v) * 2 > len(v):
            for a, b in v.items():
                worn[re.sub(r"[\s-]+", "_", re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(a))).lower()] = b
        elif len(parts) > 1 and parts[-2] in _CLOTHES and parts[-1] in _PLACES:
            worn[parts[-1]] = v
        elif len(parts) > 2 and parts[-3] in _CLOTHES and parts[-2] in _PLACES and isinstance(worn.get(parts[-2], {}), dict):
            worn.setdefault(parts[-2], {})[parts[-1]] = v
        elif parts[-1] in _NOT_IN and isinstance(v, (str, list, tuple)):
            all_ = [x.strip() for x in (v.split(",") if isinstance(v, str) else map(str, v)) if x.strip()]
            left = [re.sub(r"(?i)^(?:no|an?|any|the|without) ", "", x) for x in all_ if not _PICTURE.search(x)]
            if left:
                out["description"] = ", ".join([*([str(out.get("description", flat.get("description")))] if out.get("description", flat.get("description")) else []), *(f"no {x}" for x in left)])
            _say(notes, f"'{k}' was read as: " + (", ".join(f"no {x}" for x in left) or "nothing") + ("." if len(left) == len(all_) else ". Words about the quality of a picture do nothing here."), "info", str(k))
        elif parts[-1] in _TEXTS and v and isinstance(v, (str, list, tuple)):
            more += [v] if isinstance(v, str) else [str(x) for x in v if isinstance(x, (str, int, float))]
        elif parts[-1] in ("species", "race", "creature", "creature_type") and isinstance(v, str) and (m := re.fullmatch(rf"(?i)\s*({HUE})[- ]skinned (?:humanoid|alien|being|creature|person|human)\s*", v)):
            out[k] = f"{m[1]} alien"
        elif k == "description" and k in out:
            out[k] = f"{v}, {', '.join(re.findall(r'no [^,]+', str(out[k])))}" if str(v) not in str(out[k]) else out[k]
        else:
            new = ".".join(parts)
            out[new if re.search(r"[a-z][A-Z]", str(k)) and new not in flat else k] = v
    if more:
        out["description"] = ", ".join([str(out.get("description", flat.get("description", "")) or ""), *more]).strip(", ")
    if game:
        _say(notes, f"{', '.join(game)}: that belongs to your game and says nothing about the looks.", "info", game[0])
    if hues and not any("color_scheme" in str(x) or "colour_scheme" in str(x) for x in flat):
        out["color_scheme"] = hues
    if worn:
        said = [x for x in (_one_garment(b, _PLACES.get(a, "shirt")) for a, b in worn.items()) if x]
        had = out.pop("clothes", None)
        out["clothes"] = [*(had if isinstance(had, list) else [had] if had else []), *said]
    return out


def _hue(w):
    from . import words

    c = words._colours(str(w).replace("-", " "))[0]
    return c[0][1] if c else None


# ---------------------------------------------------------------- a change
_LOST = re.compile(rf"(?i)\b(?:he|she|they|it)(?:'s| has| have)? (?:just )?(?:lost|dropped|misplaced|forgotten|forgot|given away|thrown away|threw away|broken|broke) (?:his |her |their |the )({_ON_HEAD}|fez|tricorn|beret|turban|wig|earrings?|necklace|belt|tie|apron|sword|axe|spear|shield|staff|bag|ring|watch)\b|\b(?:his|her|their|the) ({_ON_HEAD}|fez|tricorn|beret|turban|sword|bag) (?:is gone|was stolen|fell off|has fallen off|got lost|is missing|blew away|burned|burnt)\b")
_FACES = {"smile": "smiling", "grin": "grinning", "frown": "frowning", "scowl": "scowling", "laugh": "laughing", "cry": "crying", "crie": "crying", "weep": "crying", "sob": "crying", "pout": "pouting", "smirk": "smirking", "sneer": "sneering", "snarl": "snarling", "scream": "screaming", "wink": "winking", "yawn": "yawning", "blush": "blushing", "wince": "in pain", "glare": "glaring", "stare": "staring"}
_HOW = {"creepily": "evil grin", "wickedly": "evil grin", "menacingly": "evil grin", "maniacally": "crazy grin", "sadly": "sad smile", "warmly": "friendly smile", "kindly": "friendly smile", "nervously": "nervous smile", "awkwardly": "nervous smile", "broadly": "big smile", "widely": "big smile", "slightly": "slight smile", "faintly": "slight smile", "softly": "slight smile", "smugly": "smug", "proudly": "proud smile", "shyly": "shy", "tiredly": "tired smile", "mysteriously": "slight smile"}
_MORE = {"taller": "taller", "shorter": "shorter", "smaller": "shorter", "older": "older", "younger": "younger", "heavier": "heavier", "lighter": "lighter", "thinner": "lighter", "slimmer": "lighter", "fatter": "heavier"}


_CLAUSE = re.compile(r"(?i)\s*(?:[.;!]+|,? and (?=(?:make|turn|give|add|put|change|remove|take|dye|paint|the|her|his|their) )|, (?=(?:and )?(?:make|turn|give|add|put|change|remove|take|dye|paint|the|her|his|their) ))\s*(?:and )?")
_TO_BE = re.compile(r"(?i)^\s*(?:(?:i want|i'd like|i would like|we need|have|make|turn|change|set|dye|paint|recolou?r|colou?r|switch|get)\s+)?(?:(?:the|her|his|their)\s+((?:[a-z-]+ ){0,2}?[a-z-]+)|(it|them|that|those|this|these))\s+(?:(?:should|must|has to|have to|needs to|ought to) be |to be |into |to |in |be |out of |of |an? )*(.+?)\s*$")
_CUT_IN = re.compile(r"(?i)^\s*(?:(?:give|put|dress) (?:her|him|them) (?:in )?)?(?:an? |the )?((?:much |a bit |a little |slightly )?(?:shorter|longer|tighter|looser|wider|slimmer|baggier)) ([a-z-]+) in (.+?)\s*$")
_PLURAL = ("bottom", "shoes", "gloves", "glasses", "socks", "earrings")
_SINGLE = ("dress", "armor", "jacket", "layer", "top", "back", "hat", "neckwear", "belt", "underwear")


def _to_be(text, params, notes, has):
    """"make the blouse sheer black", "make the jacket suede, tan", "make it olive": colour, cloth and pattern of one garment, said behind it"""
    from . import lexicon as lx, registry, words
    from .remarks import _say

    rest, found = [], False
    for part in _CLAUSE.split(text):
        if not part.strip():
            continue
        if (m := _CUT_IN.match(part)) and words._head_noun(m[2].lower())[1] and (q := _qualities(m[3])):  # "a shorter dress in blue denim"
            params[m[2].lower()] = f"{m[1].lower()}, {q}"
            found = True
            continue
        m = _TO_BE.match(part)
        q = _qualities(m[3]) if m else None
        if not q:
            rest.append(part.strip())
            continue
        if m[1]:
            noun = m[1].lower()
            slot = words._head_noun(words._norm(noun))[1]
            if not slot or re.search(r"(?i)\b(?:hair|beard|skin|eyes?|lips?|nails?|brows?|horns?|wings?|tail|tattoos?|make-?up|teeth|scales|fur)$", noun) or slot not in _PLURAL + _SINGLE:
                rest.append(part.strip())
                continue
            if _worn_now(has, slot) and (d := _controls(slot, q, registry.params())):
                params |= d
                found = True
                continue
            key = noun if words.meaning(noun, q)[0] else slot
        else:  # "it" is the garment that was named, or the one that covers most
            worn = [s for s in (_PLURAL if m[2].lower() in ("them", "those", "these") else _SINGLE) if has is not None and str(has.get(f"{s}.item", "auto")) not in ("auto", "none", "")]
            cloth = any(re.search(rf"\b{re.escape(w)}\b", q) for w in lx.MATERIALS.keys() | lx.PATTERNS.keys())
            if not worn and not cloth and m[2].lower() == "it" and has is not None and any(str(has.get(k, "auto")) not in ("auto", "") for k in ("hair.style", "hair.length")):
                params["hair"] = q
                _say(notes, "'it' was read as the hair. Say the name of the thing if you mean another one.", param="changes")
                found = True
                continue
            if not worn and not (cloth and has is not None):
                rest.append(part.strip())
                continue
            both = worn[:2] if m[2].lower() in ("them", "those", "these") else worn[:1]
            both = both or ["dress" if _in_one_piece(has) else "top"]
            for key in both:
                params |= _controls(key, q, registry.params()) or {key: q}
            _say(notes, f"'{m[2]}' was read as {' and '.join(f'{k}.item' for k in both)}. Say the name of the thing if you mean another one.", param="changes")
            found = True
            continue
        params[key] = q
        found = True
    return ", ".join(rest) if found else text


def words_slot(noun):
    from . import words

    return words._head_noun(words._norm(noun))[1]


def _in_one_piece(has):
    from .outfit import looks

    return str(has.get("dress.item", "auto")) not in ("auto", "none", "") or "one_piece" in looks.table().get(str(has.get("outfit.look")), {}).get("wear", {})


_SKIN_DEEP = r"(?:freckles|wrinkles|moles|scars?|dimples|stubble|blush|dirt|blood|sweat|bruises|crow'?s feet|laugh lines|make-?up|tattoos?|a tan|muscles?)"


def _garment(noun):
    from . import words

    return bool(words._head_noun(noun.strip().lower())[1])


def _version(m):
    """"the winter version of her", "a cyborg version of him", "an older version of him\""""
    from . import words

    w = re.sub(r"^(?:an?|the) ", "", m[1].lower()).strip()
    if re.search(r"\b(?:damaged|battle ?worn|destroyed|broken|beaten|ruined|wounded)\b", w):
        return "dirty, torn and bloody"
    if w in words._species_words() or w in ("cyborg", "robot", "zombie", "vampire", "ghost", "undead", "android"):
        return f"turn {m[2] or 'them'} into a {w}"
    return w if w in ("older", "younger", "taller", "shorter", "thinner", "fatter", "slimmer", "stronger", "female", "male") else f"in {w} clothes"


_HELD = r"(?:(?:long|short|great|cross)?bow|(?:long|short|great)?sword|axe|staff|spear|shield|gun|rifle|pistol|dagger|knife|hammer|mace|stick|cane|walking stick|lantern|torch|umbrella|guitar|book|broom|crutch|clipboard|phone|cup|bottle|wand)"
_WISHES = (  # what is only said about somebody who is there already: (pattern, replacement, note)
    (r"\bhard[- ]?hats?\b", lambda m, has: "safety helmet", None), (r"\bplate[- ]carriers?\b", lambda m, has: "tactical vest", None),
    (r"^\s*(?:undo|revert|reset|take back) (?:that|it|this|the last (?:change|one|step))(?:,| and|\.| but)+ (?:then |now )?(?=[a-z])", lambda m, has: "", "!{0}: there is no undo word. Every change makes a new person, so go on from the one before it."),
    (r"\bgive (?:him|her|them) (?:(?:his|her|their|some) )?hair(?: again| back)\b", lambda m, has: "short hair", None),
    (r"\b(?:the |her |his |their )?same ([a-z]+(?: [a-z]+)?),? (?:but )?in (?=[a-z])", lambda m, has: f"make the {m[1]} " if _garment(m[1]) else m[0], None),
    (r"\b(?:deeper|heavier|stronger) wrinkles\b", lambda m, has: "more wrinkles", None),
    (r"\b(?:make|get|have) (?:the |his |her |their )([a-z-]+(?: [a-z-]+)?) (?:look )?(ripped|torn|distressed|tattered|frayed|shredded)\b", lambda m, has: f"{m[2]} {m[1]}" if _garment(m[1]) else m[0], None),
    (r"\b(make|turn|get) (the|his|her|their) ([a-z-]+(?: [a-z-]+)?) ([a-z]+er)(?: and|,| but|, and) (?:also )?([a-z]+(?: [a-z]+)?)(?=\s*(?:[,.;!]|$))", lambda m, has: f"{m[1]} {m[2]} {m[3]} {m[4]}. {m[1]} {m[2]} {m[3]} {m[5]}" if _garment(m[3]) else m[0], None),
    (r"\b((?:an? |the )?(?:[a-z]+ ?)?[a-z]+) version(?: of (him|her|them|it|this))?\b(?! (?:control|number|\d))", lambda m, has: _version(m), None),
    (r"(?:\band |, ?)?\bcut (?:it|(?:the|his|her|their) hair)(?: off| short)? (?:to |at |just )*(?:about )?(chin|shoulder|ear|jaw|neck|collarbone)s?(?:[- ]length| level)?\b", lambda m, has: f". {m[1]} length hair", None),
    (r"\bshave (?:off )?(?:the |his )?(?:full )?beard(?: off)?,? (?:but |and )?(?:keep|leave|leaving|keeping) (?:just |only )?(?:the |his |a )?(moustache|mustache|goatee|sideburns|stubble)\b", lambda m, has: f"give him a {m[1]}" if m[1] not in ("stubble", "sideburns") else m[1], None),
    (r"\b(?:put |add |give (?:him|her|them) |wear )?(an? [a-z-]+(?: [a-z-]+){0,3}?) (?:under|underneath|beneath|below|over|on top of) (?:the|his|her|their) ([a-z-]+)\b", lambda m, has: f"add {m[1]}" if _garment(m[1]) and _garment(m[2]) else m[0], None),
    (r"\bbeaten[- ]up\b|\bbeaten (?:badly|half to death|black and blue)\b|\bbattered and bruised\b", lambda m, has: "black eye, bruises, split lip", None),
    (r"\b(?:make |get |give )?(?:the |his |her |their |him |her )?(?:outfit|clothes|clothing|look) (?:a bit |much |a little |look )*(?:more formal|smarter|more professional|more business[- ]?like)\b", lambda m, has: "in a suit and tie" if has is not None and has.get("identity.sex", 0) > .5 else "in a pinstripe trouser suit", None),
    (r"^\s*(?:(?:make|let) (?:him|her|them|it) )?(?:look )?(?:(?:a (?:bit|little) |much |far )?(?:less|not so) human|(?:(?:a (?:bit|little) )?more )?(?:inhuman|otherworldly|monstrous))(?:[- ]looking)?[\s.!]*$", lambda m, has: "", "!{0}: say which being it is, for example \"make her an elf\", \"make him an android\", \"a vampire\", \"an orc\", \"an alien\". All of them: find(\"species\")."),
    (r"\b(?:roll(?:ed)? up (?:the |his |her |their )?sleeves|(?:the |his |her |their )?sleeves (?:are |should be )?(?:rolled|pushed) up|roll (?:the |his |her |their )?sleeves up)\b", lambda m, has: "", "!{0}: sleeves cannot be rolled up here. A top with short sleeves does it: \"swap the shirt for a short sleeved shirt\"."),
    (r"\b(?:(?:just|has just|have just) )?(?:came|come|comes|coming|stepped|walked) (?:in )?(?:out of|from|in from) the (?:pouring |heavy )?rain\b", lambda m, has: "wet clothes, wet hair", None),
    (r"(\bless (?:heavy )?make-?up\b)(?:,| and|, and) (?:a )?more natural(?: look(?:ing)?)?\b", lambda m, has: m[1], None),
    (rf"(?:,| and|, and) (?:also )?add (?=(?:some |a few |more |light |heavy |faint )?{_SKIN_DEEP}\b)", lambda m, has: ", ", None),
)


def in_hands(text):
    """"replace the bow with two daggers" -> "holding two daggers": hm/hands.py reads a change before wish() does"""
    if not isinstance(text, str):
        return text
    text = re.sub(r"(?i)\bplate[- ]carriers?\b", "tactical vest", re.sub(r"(?i)\bhard[- ]?hats?\b", "safety helmet", text))
    return re.sub(rf"(?i)\b(?:replace|swap|exchange|trade|switch) (?:out )?(?:the |his |her |their )?{_HELD} (?:with|for|by|to) ", "holding ", text)


def wish(text, params, notes, has=None):
    from .remarks import _say

    text = re.sub(r"(?i)^\s*(?:(?:ok(?:ay)?|now|actually|hmm+|also|and|please|wait|but|then)\b[\s,.!:]*|(?:right|well|great|good|cool|nice|perfect|so|next|no|yes|yeah|yep|sorry|instead|thanks|thank you|alright|all right|love (?:it|her|him)|looks (?:good|great))\s*[,.!:;]+\s*)+(?=\S)", "", text)
    text = re.sub(r"(?i)^\s*(?:(?:the|keep (?:it|him|her|them|everything)|keep the) )?same,?(?: (?:person|character|guy|man|woman|one))?,? (?=(?:but|just|only|with|in)\b)(?:but |just |only )*", "", text)
    for rx, new, note in _WISHES:
        if m := re.search(rx, text, re.I):
            put = new(m, has)
            if note and put != m[0]:
                _say(notes, note.lstrip("!").format(f"'{m[0].strip(' ,')}'"), "warning" if note[0] == "!" else "info")
            text = text[:m.start()] + put + text[m.end():]
    text = _to_be(text, params, notes, has)
    if not text.strip(" ,.!"):
        return ""
    if (m := re.search(r"(?i)\b(?:make|get|let) (?:the|his|her|their) ([a-z-]+) ((?:much |a bit |a little |even )?(?:dirtier|dirty|cleaner|clean|muddier|muddy|wetter|wet|bloodier|bloody|torn|dustier|dusty|more worn|sweaty))(?=\s*(?:$|[,;.!]|and\b))", text)) and words_slot(m[1]) in ("dress", "armor", "jacket", "layer", "top", "bottom"):
        _say(notes, f"'{m[1]}': dirt, blood, water and wear are the same on everything that is worn, so all the clothes changed.", param="changes")
        text = f"{text[:m.start()]}make the clothes {m[2]}{text[m.end():]}"
    text = _LOST.sub(lambda m: f"take off the {m[1] or m[2]}", text)

    def face(m):
        verb, how = _FACES[m[1].lower()], (m[2] or "").lower()
        return _HOW.get(how) if verb in ("smiling", "grinning") and how in _HOW else verb

    text = re.sub(rf"(?i)\b(?:(?:make|let|have) (?:him|her|them|it) |(?:he|she|they)(?:'s| is| should| must| has to)? )(?:now |also |be |just )*({'|'.join(sorted(_FACES, key=len, reverse=True))})(?:e?s|ing)?(?: (creepily|wickedly|menacingly|maniacally|sadly|warmly|kindly|nervously|awkwardly|broadly|widely|slightly|faintly|softly|smugly|proudly|shyly|tiredly|mysteriously))?\b(?! (?:at|like|about|as if))", face, text)
    text = re.sub(r"(?i)\b(?:(?:a bit|a little|slightly) )?(taller|shorter|smaller|older|younger|heavier|lighter|thinner|slimmer|fatter) by (?:about |around |roughly )?(an?|\d+(?:\.\d+)?|two|three|four|five|ten|fifteen|twenty|thirty) ?(cm|centimet(?:er|re)s?|inch(?:es)?|years?|decade|kg|kilos?|pounds?|lbs?)\b",
                  lambda m: f"{10 if m[3].lower() == 'decade' else 1 if m[2].lower() in ('a', 'an') else m[2]} {'years' if m[3].lower() == 'decade' else m[3]} {_MORE[m[1].lower()]}", text)
    if m := re.search(r"(?i)\b(?:let|make) (?:his|her|their|the) (hair|beard) (?:grow(?: back| out| again)?|come back)\b,?(?: (?:to be|but|and|so (?:that )?it is))?((?:,? ?(?:very|quite|really|a bit|just|short|long|shoulder[- ]length|medium|to (?:the|his|her) \w+))*)", text):
        bald = has is not None and str(has.get("hair.style")) in ("bald", "shaved") and m[1].lower() == "hair"
        how = m[2].strip(" ,")
        text = f"{text[:m.start()]}{how + ' ' + m[1] if how else ('short ' if bald else 'longer ') + m[1]}{text[m.end():]}"
    text = re.sub(r"(?i)\b(?:give (?:him|her|them) |put |add |bring )?(?:some |a bit of |a little |more )?colou?r (?:in|into|to|on|back (?:in|into|to)) (?:his |her |their |the )?(?:cheeks|face)\b", "rosy cheeks", text)
    text = _bandages(text, params, notes, True)
    if has is not None and has.get("cyber.arms", "none") != "none" or has is not None and has.get("cyber.legs", "none") != "none":
        if (m := re.search(rf"(?i)\b(?:make |paint |turn )?(?:(?:the|his|her|their|both|two|all) )*(?:(?:metal|robot|robotic|cyber|mechanical|artificial|left|right) )*(?:arms?|legs?|limbs?|hands?|prosthes[ie]s)(?: (?:should be|are|is|in|to))? ({HUE})(?: (?:metal|colou?red|instead))?(?=\s*(?:$|[,;.!]))", text)) and (hue := _hue(m[1])):
            params["cyber.color"] = hue
            text = text[:m.start()] + text[m.end():]
    for rx, new, controls, note in RULES:  # what is said about a person is said in a wish in the same words
        if controls in ("split", "sleeves", "leaves", "masked", "prop", "patch", "ball", "metal", "vest") or new == "nordic" or not (m := re.search(rx, text, re.I)):
            continue
        for k, v in (controls or {}).items():
            params.setdefault(k, v)
        if note:
            _say(notes, note.lstrip("!").format(f"'{m[0].strip(' ,')}'"), "warning" if note[0] == "!" else "info")
        text = text[:m.start()] + (new(m) if callable(new) else m.expand(new) if "\\" in new else new) + text[m.end():]
    return re.sub(r"\s{2,}", " ", re.sub(r"(?:,\s*){2,}", ", ", text)).strip(" ,")


# ---------------------------------------------------------------- words that say nothing about the looks, and things that come from the game
BESIDE_A_ROLE = frozenset("team crew club street house main side common single master secret special".split())  # "a team medic": other words when they stand alone (a team jersey, a crew cut)
NATURE = frozenset("""group band unit platoon department division faction cell guild storm after before during fight match bout mending nets single job town street team pit crew bunker visible panel turned tyres tires made scrap bones mid operation shift costume sponsor sponsors fierce unlike rookie radiation did does done it impeccable immaculate posture bearing banquet feast ceremony parade funeral coronation gala reception ritual procession graduation tournament duel siege battle wake christening baptism inauguration premiere audition rehearsal interview meeting conference seminar lecture reunion celebration sim everywhere actually basically literally simply just maybe someones bad best friend rival love interest novel visual disgraced beloved feared hated respected disliked trusted wanted exiled banished cursed fallen former ex future famous jet trekking hiking wooden cranes koi cancer backwoods grid touchline sideline forest woods jungle desert beach dungeon tavern castle swamp cave ruins alley battlefield spaceship classroom library graveyard cemetery office night sunset sunrise dawn dusk moonlight background foreground crest look guy thats thing
unlucky lucky local regional foreign travelling traveling wandering roaming visiting undercover secret hidden forgotten lost longtime lifelong reluctant unwilling accidental amateur aspiring wannabe self proclaimed so called renowned acclaimed celebrated decorated highly skilled experienced seasoned
expert master adept capable efficient reliable trustworthy untrustworthy dishonest crooked shady sleazy greasy cheating lying gossiping talkative chatty nosy gullible superstitious pious devout atheist spiritual philosophical intellectual nerdy geeky bookish studious brainy genius
brave courageous fearless cowardly heroic villainous dangerous lethal deadly harmless peaceful pacifist violent aggressive passive obedient rebellious disobedient patriotic treacherous traitorous vengeful forgiving merciful merciless caring nurturing protective possessive obsessive passionate
romantic heartbroken lovesick single engaged pregnantly childless orphaned adopted homesick homely outgoing introverted extroverted introvert extrovert sociable antisocial eccentric weird strange odd peculiar normal average typical stereotypical cliche iconic memorable forgettable
dependable workaholic overworked underpaid unpaid jobless broke bankrupt indebted privileged spoiled spoilt pampered sheltered streetwise street savvy worldly cultured educated uneducated illiterate polite impolite rude vulgar foul mouthed blunt sarcastic dry humored humoured
fussy picky pedantic perfectionist messy organised organized disorganised disorganized punctual late early vegan vegetarian alcoholic sober recovering addicted hungover caffeinated solo duo trio squad crew team club league union guild clan faction house npc boss enemy ally
level tier rank rarity rare common uncommon legendary epic playable unlockable recruitable killable hostile friendly fire quest giver story arc main side chapter act prologue epilogue tutorial""".split()) - frozenset("messy greasy friendly dry early late lost master house main side common cursed crooked club team crew fire act romantic passionate normal average aggressive arrogant evil single street self secret best bad hidden dangerous violent level ex so called just".split()) | frozenset(["just", "actually", "sim", "everywhere"])
PROPS = frozenset("""toothpick fan lute harp lyre violin fiddle cello drum drums trumpet saxophone flute recorder accordion banjo tambourine bagpipes piano keyboard crowbar cleaver machete scythe sickle whisk ladle tongs net bowl tray tankard goblet chalice wineglass champagne wine whiskey whisky vodka rum ale soda milkshake
card cards dice coins purse wallet laptop computer notepad notebook pencil quill inkwell scroll map compass spyglass telescope magnifying hourglass apple bread cheese sausage chicken carcass fish bait bucket brush paintbrush roller sponge duster rag towel hose extinguisher poles pole paddle oar
racket bat puck ball dumbbell barbell kettlebell rope lasso whip leash cage trap snare grenades grenade bomb dynamite detonator flare remote joystick gamepad console handheld camera tripod drone stretcher syringe needle scalpel stake crucifix rosary censer candle lamp flashlight lighter matches
cigarette cigar vape hookah teapot kettle mug teddy doll puppet balloon balloons kite skateboard scooter bicycle bike wheelbarrow trolley cart drinks saw plank toolbox bolt screwdriver pliers chisel anvil bugle baton gavel sign placard banner flag poster parcel letter envelope newspaper magazine""".split())
