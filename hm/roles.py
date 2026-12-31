"""Who somebody is: "mafia boss", "medieval tavern keeper", "female SWAT officer from the future" -> a typical age, build, hair, mood and a whole outfit.

data/roles/roles.json: one entry per role. "names" (the first is the label), "men" / "women" (names that say the sex by themselves), "man" (how often it is a
man when nobody says), "age" [from, to], and what is typical: look, build, hair, beard, makeup, face, skin, mood, eyes, nose, scars, tattoos, pose, ethnicity
or a control id. A list holds alternatives, the seed picks one. ".him" / ".her" is only for him or her, "look@medieval" is worn in that time (data/roles/eras.json)
or by that people ("look@elf"). A new role needs nothing but a new line there. Whatever the user says about the person wins over all of it (hm/words.py).
"""
import functools
import json
import pathlib
import re
import zlib

DATA = pathlib.Path(__file__).parent.parent / "data" / "roles"
CLOTHES = "outfit|outfits|uniform|uniforms|costume|costumes|clothes|clothing|attire|garb|gear|getup|kit|cosplay|disguise|livery|regalia|robes|vestments"  # "in a police uniform": only what is worn
NOT_AFTER = "arm|arms|leg|legs|hand|hands|eye|eyes|limb|limbs|print|pattern|tattoo|tattoos|logo|emblem|poster|sticker|toy|doll|mask|makeup|make-up|paint|nails|hair|haircut|hairdo|hairstyle|cut|bun|buns|braid|braids|beard|moustache|mustache|stubble|goatee|fade|knot|tan|scar|scars|skin|complexion|grey|gray|blue|green|red|pink|music|song|movie|film|vibe|vibes"
THINGS = {"joggers", "boxers", "trainers", "runners", "skaters", "slippers", "bombers", "pumps", "aviators"}  # in the plural these are worn: "a man in joggers"
AGED = re.compile(r"\b(?:grey|gray|white|receding|horseshoe|balding)\b")
OWN = {"names", "men", "women", "man", "age", "label"}


@functools.lru_cache(maxsize=1)
def table():
    out = {}
    for f in sorted(DATA.glob("*.json")) if DATA.is_dir() else ():
        if f.name != "eras.json":
            out |= json.loads(f.read_text(encoding="utf8"))
    return out


@functools.lru_cache(maxsize=1)
def eras():
    f = DATA / "eras.json"
    return json.loads(f.read_text(encoding="utf8")) if f.is_file() else {}


def _name(s):
    return re.sub(r"[^a-z0-9]+", " ", s.lower()).strip()


@functools.lru_cache(maxsize=1)
def names():
    """{name: role}"""
    return {_name(n): k for k, d in table().items() for n in d["names"]}


@functools.lru_cache(maxsize=1)
def _sexed():
    out = {}
    for d in table().values():
        out |= {_name(n): 1.0 for n in d.get("men", ())} | {_name(n): 0.0 for n in d.get("women", ())}
    return out


def _alternatives(ws):
    """One pattern for many names, the longest first. A plural counts too."""
    rows = sorted({_name(w) for w in ws}, key=lambda w: (-len(w.split()), -len(w)))
    return "|".join(r"[\s-]+".join(re.escape(x) + ("(?:'?s'?)?" if i == len(w.split()) - 1 and not x.endswith("s") else "(?:'?s)?" if len(x) > 3 else "") for i, x in enumerate(w.split())) for w in rows)


@functools.lru_cache(maxsize=1)
def _role_rx():
    return re.compile(rf"(?i)(?<![\w-])(?:{_alternatives(names())})(?![\w-])")


@functools.lru_cache(maxsize=1)
def _era_rx():
    return re.compile(rf"(?i)(?<![\w-])(?:{_alternatives(n for d in eras().values() for n in d['names'])})(?![\w-])")


@functools.lru_cache(maxsize=1)
def _era_names():
    return {_name(n): k for k, d in eras().items() for n in d["names"]}


def _known(hit, have):
    """The name behind a match: "guards" -> "guard" """
    n = _name(hit.replace("'", ""))
    if n in have:
        return n
    w = n.split()
    for cut in (lambda x: x[:-1] if x.endswith("s") else x,):
        one = " ".join(w[:-1] + [cut(w[-1])])
        if one in have:
            return one
        every = " ".join(cut(x) for x in w)
        if every in have:
            return every
    return next((k for k in have if [x.rstrip("s") for x in k.split()] == [x.rstrip("s") for x in w]), None)


class Who:
    """What a text says about who somebody is"""

    def __init__(self, role=None, name=None, era=None, sex=None, only_clothes=False, title=False):
        self.role, self.name, self.era, self.sex, self.only_clothes, self.title = role, name, era, sex, only_clothes, title

    def __bool__(self):
        return bool(self.role or self.era)

    def words(self):
        """As one would write it into a spec: "1920s gangster" """
        era = eras()[self.era]["names"][0] if self.era and eras().get(self.era, {}).get("names") else ""
        return " ".join(x for x in (era, self.name or "") if x)


TITLES = {"dr": "Dr", "mr": "Mr", "mrs": "Mrs", "ms": "Ms", "lt": "Lt", "sgt": "Sgt", "cpt": "Captain", "capt": "Captain", "col": "Colonel", "gen": "General", "prof": "Prof", "cpl": "Corporal", "cmdr": "Commander", "maj": "Major", "adm": "Admiral", "sen": "Senator", "gov": "Governor", "rev": "Reverend", "det": "Detective", "insp": "Inspector", "st": "St", "fr": "Father"}
_DOTTED = re.compile(r"\b(" + "|".join(TITLES) + r")\.(?=\s*[A-Z])", re.I)
_BEFORE_NAME = {"private": "soldier", "dame": "noble", "don": "mafia_boss", "father": "priest", "brother": "monk", "sister": "nun", "sir": "knight", "lord": "noble", "lady": "noble", "count": "noble", "countess": "noble", "duke": "noble", "duchess": "noble", "baron": "noble", "baroness": "noble"}
_DECADE = re.compile(r"(?i)(?<!\bhis )(?<!\bher )(?<!\btheir )(?<!\bearly )(?<!\bmid )(?<!\blate )(?<!\bearly-)(?<!\bmid-)(?<!\blate-)(?<![\w-])(?:the |mid-|early |late )?(?:19)?([2-9])0'?s(?=\s+(?!(?:with|and|who|in|wearing|or|to)\b)[a-z])")
_DECADES = {"2": "twenties", "3": "thirties", "4": "forties", "5": "fifties", "6": "sixties", "7": "seventies", "8": "eighties", "9": "nineties"}
SURNAMES = frozenset("bowman thatcher chandler mercer draper porter steward forester fletcher scribe glover smith miller baker cook hunter bishop page potter carpenter butler fisher archer mason cooper knight king prince pope marshal painter gardener farmer tailor driver barber butcher priest judge squire monk singer hacker angel ranger sheriff shepherd warden sailor surfer rider noble brewer weaver tanner skinner fowler sawyer turner walker parker major constable cardinal abbot dean duke earl baron nurse cleaner diver skater boxer wrestler runner".split())


def _surname(lead):
    """Does the text before a word end in a first name or a title, so that the word is a surname?"""
    from . import lexicon, words

    w = re.search(r"([A-Z][\w'-]*)\.?\s+$", lead)
    return bool(w) and (w.group(1).lower() in words._TITLES - {"old", "young", "big", "little", "tiny", "tall", "fat", "mad", "crazy", "blind", "silent", "evil", "good", "dark", "red", "black", "white", "grey", "test", "the", "my", "hero", "npc"} or any(w.group(1).lower() in names for names in lexicon.NAMES))


def undot(text):
    """'Dr. Lena Fischer' is one name and not the end of a sentence"""
    return _DOTTED.sub(lambda m: TITLES[m.group(1).lower()], text)


def _garment(word):
    """Does the next word say that the role only describes a thing: 'pirate hat', 'cowboy boots'?"""
    from . import words

    n = words._norm(word)
    return bool(re.fullmatch(NOT_AFTER, n)) or words._ck(n) in words._slot_words() or n in ("sword", "swords", "hat", "boots", "armor", "armour")


def _spans(rx, text, have):
    out = []
    for m in rx.finditer(text):
        n = _known(m.group(0), have)
        if n is None:
            continue
        tail = text[m.end():]
        nxt = re.match(r"[\s-]+([A-Za-z][\w'-]*)", tail)
        out.append((m, n, nxt))
    return out


YEARS = ((1000, 1599, "medieval"), (1600, 1799, "georgian"), (1800, 1913, "victorian"), (1914, 1929, "twenties"), (1930, 1938, "thirties"), (1939, 1949, "forties"), (1950, 1959, "fifties"), (1960, 1969, "sixties"), (1970, 1979, "seventies"),
         (1980, 1989, "eighties"), (1990, 1999, "nineties"), (2000, 2039, "modern"), (2040, 2999, "scifi"))
_YEAR = re.compile(r"(?i)(?<!\bborn )(?<!\bborn in )(?<![\w.,#$-])(?:(?:set )?(in|from|of|around|circa|ca\.?|year|anno|the year|a\.?d\.?) )?(?:the )?(1\d\d\d|2\d\d\d)(?:'?s)?(?![\w.-]|,\d| ?(?:cm|mm|kg|m|km|g|k|px|x|%|years?|yrs?|polygons?|polys?|triangles?|tris|vert\w*|freckles|people|persons|men|women|humans|characters|dollars|euros?|pounds|coins|gold|calories|hours|times|steps|miles)\b)")


_NO_TIME = frozenset("army military war battlefield modern snow snowy winter wintry desert arctic castle space".split())  # names of an era that a year overrules


def era_in(text, taken=()):
    """(era, the text without it). Taken: parts of the text that belong to a role already"""
    m = _DECADE.search(text)
    if m and _DECADES[m.group(1)] in eras():
        nxt = re.match(r"\s+([A-Za-z][\w'-]*)", text[m.end():])
        if not nxt or not _garment(nxt.group(1)):
            return _DECADES[m.group(1)], _cut(text, m)
    best = None
    for m, n, nxt in _spans(_era_rx(), text, _era_names()):
        if nxt and _garment(nxt.group(1)) and not re.fullmatch(CLOTHES, nxt.group(1).lower()):
            continue
        k = _era_names()[n]
        if n in ("space", "castle", "army", "military", "war", "modern", "snow", "desert", "regency", "arctic", "winter") and nxt and nxt.group(1).lower() in ("grey", "gray", "haircut", "cut", "time", "paint", "crime", "opera"):
            continue
        if n in ("army", "military") and nxt and re.fullmatch(r"(?:uniform|fatigue|outfit|kit)s?|gear|dress|attire|equipment|garb|surplus", nxt.group(1).lower()):  # "a military uniform" is a garment, no place
            continue
        rank = (len(eras()[k]["him"]) > 0, len(n.split()), -m.start())
        if best is None or rank > best[0]:
            best = (rank, m, k)
    if best is None or best[1].group(0).lower() in _NO_TIME:  # "a street market in 1890", "Boston, 1912", "army 1965"
        for m in _YEAR.finditer(text):
            y = int(m.group(2))
            k = next((k for a, b, k in YEARS if a <= y <= b), None)
            if k in eras() and (y < 2000 or m.group(1)):
                return k, _cut(text, m)
    return (best[2], _cut(text, best[1])) if best else (None, text)


_WORK = r"(?:video ?)?(?:games?|rpgs?|jrpgs?|crpgs?|mmos?|mmorpgs?|shooters?|fps|mobas?|platformers?|roguelikes?|visual novel|movies?|films?|animation|cartoon|anime|comics?|manga|novels?|stor(?:y|ies)|tv show|tv series|series|cutscenes?|cinematics?|trailers?|levels?|scenes?|demos?|projects?|mods?|campaigns?|quests?|adventure)"
_GENRES = ((r"zombie|apocaly|undead|infected|outbreak|surviv|wasteland", "wasteland"), (r"cyberpunk|dystopi", "cyberpunk"), (r"steampunk", "steampunk"), (r"\bsci|space|alien|galact|star\b|robot|mecha?\b|futur", "scifi"), (r"western|cowboy", "western"), (r"pirate", "pirate"),
           (r"viking|norse", "viking"), (r"samurai|ninja|feudal", "japan"), (r"roman\b|gladiator", "roman"), (r"egypt", "egyptian"), (r"greek", "greek"), (r"victorian|gothic", "victorian"), (r"noir", "forties"), (r"world war|ww ?2|wwii", "forties"),
           (r"medieval|fantasy|rpg|dungeon|dragon|sword|magic|knight|\belf|elven|wizard|witch", "medieval"))


def frame(text):
    """"main character for a zombie game" -> ("main character", "wasteland"): what a project is about says where somebody lives and not what he is"""
    m = re.search(rf"(?i)\s*\b(?:to use )?(?:for|in|from|of|inside)\s+(?:an?|my|our|the|this|some|your)\s+((?:(?!(?:and|with|who|for|of|in)\b)[\w'-]+\s+){{0,5}}?)({_WORK})\b(?!\s+(?:stud|store|shop|dev|design|test|theat|star|direct|produc|crit|set|night|arcade|club|room|compan|poster|tee|shirt))", text)
    if not m:
        return text, None
    about = (m.group(1) + " " + m.group(2)).lower()
    era = next((k for rx, k in _GENRES if re.search(rx, about) and k in eras()), None)
    return re.sub(r"\s{2,}", " ", text[:m.start()] + " " + text[m.end():]).strip(" ,;:"), era


MAN_SHARE = {"half orc": .75, "orc": .92, "ogre": .95, "troll": .95, "giant": .92, "dwarf": .85, "goblin": .85, "gnome": .6, "halfling": .5, "lizard": .6, "dragonborn": .65, "wolf": .65, "zombie": .6, "ghoul": .7, "demon": .6, "vampire": .5, "angel": .4, "elf": .45,
             "tiefling": .45, "fairy": .1, "pixie": .1, "cat": .4, "fox": .4, "mermaid": 0, "merman": 1, "mer": .35, "alien": .5, "android": .4, "cyborg": .6, "robot": .5,
             "werewolf": .85, "werewolves": .85, "minotaur": 1, "satyr": 1, "faun": .7, "golem": .95, "gorgon": 0, "medusa": 0, "nymph": 0, "dryad": .05, "banshee": 0, "mummy": .8, "skeleton": .8, "lich": .95, "succubus": 0, "incubus": 1, "siren": 0, "harpy": .05, "valkyrie": 0, "gargoyle": .9, "mutant": .8, "demon lord": 1, "ogre lord": 1, "fallen angel": .6, "elemental": .6,
             "oni": .9, "yeti": .95, "snowman": 1, "bigfoot": .95, "sasquatch": .95, "ape": .95, "gorilla": .95, "bugbear": .95, "gnoll": .75, "treant": .9, "ent": .95, "leshy": 1, "djinn": .9, "jinn": .9, "genie": .85, "ifrit": .95, "demigod": .95, "titan": .9, "wendigo": .95, "kobold": .7, "draugr": .9, "bear": .9, "rat": .75, "frog": .8, "toad": .8, "shark": .85, "shadow": .8}


def being_sex(text, seed):
    """1 for a man, 0 for a woman, when somebody only asks for "an orc". None when no people is named"""
    k = next((k for k in sorted(MAN_SHARE, key=len, reverse=True) if re.search(rf"(?i)(?<![a-z]){k}(?:e?s|y|ves|olk|kin|folk|girl|boy|born|people|men|women)?(?![a-z])", str(text).replace("_", " "))), None)
    return None if k is None else 1.0 if zlib.crc32(f"{seed}/{k}/sex".encode()) % 1000 < 1000 * MAN_SHARE[k] else 0.0


def _cut(text, m):
    """The text without a match and without the little words that led to it"""
    a, b = text[:m.start()], text[m.end():]
    a = re.sub(r"(?i)\b(?:from|in|of|during|set in|out of)(?: the| an?| his| her)?(?: \w+ of the)?\s*$", "", a) if re.match(r"\s*(?:[,.;!?)]|$|with\b|who\b|and\b|wearing\b|in\b)", b) else a
    b = re.sub(r"(?i)^\s*(?:setting|world|era|period|times?|age|style|game|theme|universe|movie|film|story)\b", " ", b)
    return re.sub(r"\s{2,}", " ", a.rstrip() + " " + b.lstrip())


# words that say little when a closer one stands beside them: "a janissary soldier", "a gladiator fighter", "a boxer athlete"
GENERAL = {"soldier", "warrior", "fighter", "athlete", "worker", "performer", "entertainer", "dancer", "artist", "musician", "singer", "scientist", "officer", "guard", "trooper", "infantryman", "sportsman", "sportswoman", "player",
           "criminal", "villain", "hero", "heroine", "magic user", "scholar", "apprentice", "spellcaster", "adventurer", "traveller", "traveler", "noble", "employee", "professional", "specialist", "expert", "leader", "chief", "boss", "captain", "commander",
           "assistant", "teacher", "student", "cook", "hunter", "merchant", "peasant", "servant"}
WIDE = {"mage", "wizard", "priest", "monk"}  # less than a necromancer, more than a scholar
FAMILY = {"father", "housewife", "grandfather", "grandmother"}  # "a nurse and mother of two" is dressed as a nurse
_OF_THREE = re.compile(r"(?i)\b(fathers?|mothers?|dads?|mums?|moms?|parents?|grandfathers?|grandmothers?) (?:of|to) (?:\w+ )?(?:one|two|three|four|five|six|seven|eight|twins|triplets|\d+|many|several|young children|small children)\b(?: (?:small |young |little |grown[ -]?(?:up )?)?(?:children|kids|boys|girls|sons|daughters))?")
_WAS = r"(?i)[,;]?\s*\b(?:(?:and|but|who|that|which|he|she|they|now|currently|today)\s+)*(?:has |had )?(?:used to be|once was|was once|had been|been|was formerly|formerly|previously|worked as|works? as|working as|is working as)\s+(?:an?\s+|the\s+)?"
_PAST = re.compile(r"(?i)\b(?:used to be|once was|was once|had been|has been|was formerly|formerly|previously|worked as|back when \w+ was)\s+(?:an?\s+|the\s+)?(?:[a-z]+\s+){0,2}$")


def _level(n):
    return 2 if _name(n) in GENERAL else 1 if _name(n) in WIDE else 0


def find(text):
    """(Who, the rest of the text). The rest still says everything else: 'old king with a red beard' -> king, 'old with a red beard'"""
    if not table():
        return Who(), text
    text = _OF_THREE.sub(r"\1", undot(str(text)))
    hits = []
    for m, n, nxt in _spans(_role_rx(), text, names()):
        if m.group(0).lower() in THINGS:
            continue
        only = bool(nxt and re.fullmatch(CLOTHES, nxt.group(1).lower()))
        if nxt and not only and _garment(nxt.group(1)):
            continue
        if n in ("page", "medium", "vet", "smith", "model", "general", "major", "guard", "rider", "driver", "officer", "server", "operator", "attendant", "fighter", "page", "raider", "count", "groom", "muse", "bum", "tramp", "fool", "cook", "miller", "rocker", "saint", "medium", "teen") and nxt and not re.match(r"(?i)(?:with|who|in|of|from|at|on|and|wearing|for|or|is|has|by|to|about|aged)\b", nxt.group(1)) and not nxt.group(1)[0].isupper():
            continue  # "medium build", "general appearance", "model agency"
        if n == "medium" and re.match(r"(?i)\s*(?:with\b|$|[,.;])", text[m.end():]) is None:
            continue
        lead = text[:m.start()]
        if n in SURNAMES and m.group(0)[:1].isupper() and _surname(lead):  # Agent Smith, John Miller
            continue
        alike = bool(re.search(r"(?i)\blook(?:s|ing|ed)? (?:just |a bit |exactly )?like\s+(?:an?\s+|the\s+)?(?:[a-z]+\s+){0,2}$", lead))  # what somebody looks like counts when nothing says what they are
        if not alike and re.search(r"(?i)\b(?:like|as if|not|no|than|against|killed|hates?|loves?|fears?|son of|daughter of|friend of|wife of|husband of|married to|works? for|working for|servant of|enemy of|slave of|looks like)\s+(?:an?\s+|the\s+|his\s+|her\s+)*$", lead) and not re.search(r"(?i)\bdressed like\s+(?:an?\s+|the\s+)?$", lead):
            continue
        said = [x for x in re.split(r"[,.;:\n!?()]", lead)]
        title = bool(nxt and nxt.group(1)[0].isupper() and len(n.split()) == 1 and m.group(0)[:1].isupper() and _name(nxt.group(1)) not in names())
        dressed = bool(re.search(r"(?i)\b(?:dressed|disguised|posing|costumed)\s+(?:up\s+)?(?:as|like)\s+(?:an?\s+|the\s+)?$", lead))
        hits.append(((names()[_name(n)] != "civilian", not _PAST.search(lead), names()[_name(n)] not in FAMILY, not alike, not title, not (only or dressed), -len(said), len(n.split()), m.start()), m, n, only or dressed, title))
    for a, b in zip(hits[:-1], hits[1:]):  # the closer of two neighbours stays, the general one goes with it
        if a in hits and b in hits and re.fullmatch(r"[\s-]*", text[a[1].end():b[1].start()]) and names()[_name(a[2])] != names()[_name(b[2])] and _level(a[2]) != _level(b[2]) and not (a[4] or b[4]):
            lost = max(a, b, key=lambda h: _level(h[2]))
            hits.remove(lost)
            text = text[:lost[1].start()] + " " * len(lost[1].group(0)) + text[lost[1].end():]
    who, rest = Who(), text
    if hits:
        _, m, n, only, title = max(hits, key=lambda h: h[0])
        gone = [h for h in hits if h[1] is not m and _PAST.search(text[:h[1].start()])]  # what somebody used to be is a story, not a look
        for h in gone:
            a = re.sub(_WAS + r"(?:[a-z]+\s+){0,2}$", " ", text[:h[1].start()])
            text = a + " " * (h[1].start() - len(a) + len(h[1].group(0))) + text[h[1].end():]
        if title and _BEFORE_NAME.get(n) in table() and _BEFORE_NAME[n] != names()[n]:  # Father Thomas is a priest, "a father of two" is not
            n = table()[_BEFORE_NAME[n]]["names"][0].lower()
        who = Who(names()[_name(n)], _name(n), None, _sexed().get(_name(n), 1.0 if title and m.group(0).lower() in ("father", "brother") else None), only, title)
        rest = re.sub(r"(?i)\b(?:(?:who|that|he|she|they) )?look(?:s|ing|ed)? (?:just |a bit |exactly )?like\s+(?:an?\s+|the\s+)?((?:[a-z]+\s+){0,2})$", r" \1", re.sub(_WAS + r"((?:[a-z]+\s+){0,2})$", r" \1", text[:m.start()])) + " " + text[m.end():]
        if only:
            rest = re.sub(r"(?i)\b(?:(?:dressed|disguised|posing|costumed) (?:up )?(?:as|like)|wearing|in|with)\s+(?:an?\s+|the\s+|his\s+|her\s+|full\s+)*$", "", text[:m.start()]) + re.sub(rf"(?i)^\s*(?:{CLOTHES})\b", " ", text[m.end():])
    else:
        t = re.search(r"\b(" + "|".join(_BEFORE_NAME) + r")\s+(?=[A-Z][a-z]+)", text, re.I)  # Father Brennan, Lady Ashcombe
        if t and t.group(1)[0].isupper() and _BEFORE_NAME[t.group(1).lower()] in table():
            n = t.group(1).lower()
            who = Who(_BEFORE_NAME[n], n if n in names() else table()[_BEFORE_NAME[n]]["names"][0], None, 0.0 if n in ("sister", "lady", "countess", "duchess", "baroness", "dame") else None if n == "private" else 1.0, False, True)
            rest = text[:t.start()] + " " + text[t.end():]
    who.era, rest = era_in(rest)
    if who.role and who.era is None and who.name:  # "1920s gangster" and "medieval shopkeeper" say it before the word, "pirate captain" in the word itself
        who.era = _era_names().get(who.name.split()[0]) if len(who.name.split()) > 1 and who.name.split()[0] in _era_names() and any(k.startswith("look@" + _era_names()[who.name.split()[0]]) for k in table()[who.role]) else None
    return who, re.sub(r"\s{2,}", " ", re.sub(r"\s+([,.;])", r"\1", rest)).strip(" ,;")


def _one(v, seed, *key):
    """One of the alternatives, always the same for the same person"""
    if not isinstance(v, list):
        return v
    return v[zlib.crc32("/".join(map(str, (seed, *key))).encode()) % len(v)]


def likely_sex(role, seed):
    """1 for a man, 0 for a woman, when nobody says it"""
    return 1.0 if zlib.crc32(f"{seed}/{role}/sex".encode()) % 1000 < 1000 * table()[role]["man"] else 0.0


RACE_ERA = {"alien": "scifi", "android": "scifi", "cyborg": "scifi", "robot": "scifi", "zombie": None, "ghoul": None, "vampire": None, "catgirl": None}
KIN = {"vampire": "dark", "demon": "dark", "tiefling": "dark", "elf": "elves", "high_elf": "elves", "dark_elf": "elves", "orc": "wild", "half_orc": "wild", "troll": "wild", "goblin": "wild", "giant": "wild", "lizardfolk": "wild", "wolfkin": "wild", "catfolk": "wild", "robot": "machine", "android": "machine"}  # "look@dark" is worn by all of them
OF_NAME = {"tsar": "russian", "czar": "russian", "tsarina": "russian", "czarina": "russian", "kaiser": "german", "maharaja": "indian", "raja": "indian", "rajah": "indian", "maharani": "indian", "rani": "indian", "shah": "persian", "khan": "mongolian", "shogun": "japanese", "daimyo": "japanese"}  # words that also say where somebody is from
AGELESS = {"elf", "high_elf", "dark_elf", "fairy", "angel", "vampire", "android", "robot"}


def look(role, era=None, male=False, seed=0, race="none"):
    """The outfit of a role for a time and a people, or None"""
    d, sx = table().get(role, {}), "him" if male else "her"
    own = [x for x in (race, KIN.get(race)) if x] if race != "none" else []
    places = list(own)
    if era:  # the time that was asked for comes before the people: a vampire queen of today wears no medieval gown
        places = [era] + own + {"fantasy": ["medieval"], "medieval": ["fantasy"], "noir": ["forties"], "thirties": ["twenties"], "sixties": ["fifties"], "forties": ["noir"], "georgian": ["pirate"]}.get(era, [])
    elif race != "none" and RACE_ERA.get(race, "medieval"):
        places += [RACE_ERA.get(race, "medieval")]
    for p in places:
        for k in (f"look@{p}.{sx}", f"look@{p}"):
            if k in d:
                return _one(d[k], seed, role, "look", p)
    return _one(d.get(f"look.{sx}", d.get("look")), seed, role, "look")


def era_look(era, male=False, seed=0):
    """What an ordinary person of that time wears, or None"""
    ids = eras().get(era, {}).get("him" if male else "her") or None
    return _one(ids, seed, era, "look") if ids else None


def person(role, era=None, male=False, seed=0, race="none", age=None, african=0.0):
    """Everything typical of a role in plain words and control ids: {"outfit.look": ..., "identity.age": ..., "build": ..., "hair": ...}"""
    d, sx = table()[role], "him" if male else "her"
    out = {}
    own = age is None
    if own:
        lo, hi = d["age"]
        age = lo + zlib.crc32(f"{seed}/{role}/age".encode()) % (hi - lo + 1)
        if race not in AGELESS:
            out["identity.age"] = float(age)
    for k, v in d.items():
        if k in OWN or k.startswith("look"):
            continue
        base, _, who = k.rpartition(".")
        if who in ("him", "her"):
            if who != sx:
                continue
        else:
            base = k
            if f"{k}.{sx}" in d:
                continue
        if base == "beard" and not male:
            continue
        if base == "makeup" and male and who != "him" and k == "makeup" and v not in ("clown", "mime", "tribal") and not isinstance(v, list) and "egyptian" not in str(v):
            continue
        if race != "none" and base in ("ethnicity", "face", "skin", "body.height"):
            continue
        choices = v if isinstance(v, list) else [v]
        if base in ("hair", "beard") and age < 44:  # a young king has no grey hair
            choices = [c for c in choices if not AGED.search(c)] or [AGED.sub("", c).strip() for c in choices]
        if age < 23:  # a farm boy of 19 has neither the beard nor the belly nor the furrows of an old farmer
            if base == "beard":
                x_ = "clean shaven" if age < 21 else ""
                choices = [x_]
            elif base == "build":
                choices = [c for c in choices if c not in ("stocky", "burly", "heavyset", "portly", "fat", "chubby", "dad bod")] or ["lean"]
            elif base == "skin":
                choices = [re.sub(r"\s*\b(?:weathered|leathery|wrinkled)\b", "", c).strip() for c in choices]
        if base == "hair" and african > .5:  # tight curls do not fall straight: these styles leave the rest to the hair itself
            choices = [c for c in choices if re.search(r"buzz|shaved|fade|afro|twa|locs|cornrow|braid|knot|puff|high top|waves|bald|horseshoe|receding|bun|crew|mohawk|hawk", c)] or [""]
        x = _one(choices, seed, role, base)
        if base == "skin" and isinstance(x, str):
            x = re.sub(r"\btan\b", "tanned", x)  # what the work in the sun does to the skin, not the colour somebody was born with
        if x not in ("", None):
            out[base] = float(x) if re.fullmatch(r"\d*\.?\d+", str(x)) else x
    if "build" not in out and race == "none":  # a crowd of clerks with the same figure looks like a crowd of clones
        out["build"] = _one(["average", "average", "slim", "fit", "stocky" if male else "curvy"] + (["chubby"] if age > 34 else ["slim"]), seed, role, "figure")
    if "hair" not in out and not male and age > 60 and african < .5:
        out["hair"] = _one(["low bun", "bob", "short curls"], seed, role, "hair")
    return out


def entries():
    """For find(..., kind="roles"): (id, label, other names, what is typical)"""
    from .outfit import looks

    T = looks.table()
    for k, d in table().items():
        for_him, for_her = (T.get(look(k, None, m), {}).get("label", "") for m in (True, False))
        times = sorted({x[5:].split(".")[0] for x in d if x.startswith("look@")})
        yield k, d["label"], d["names"][1:], {"age": d["age"], "him": for_him, "her": for_her, "other times": times}
