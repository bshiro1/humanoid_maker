"""What people really type -> the plain English that hm/words.py reads: typing errors, slang, German and Spanish, and
everything that is said with "no", "not" and "without". Nothing here knows controls or garments; it only tidies the sentence.

    tidy("hombre viejo con barba blanca, sin sombrero") -> ("old man with white beard", {"hat": "none"}, [notes])
    plain("brwon swetter")                               -> ("brown sweater", [notes])          no "none", for single values

data/words/english.txt.gz (SCOWL, licences/SCOWL-wordlist.txt) says which words are English: only what is in no dictionary is
ever corrected, and only into a word that this program knows. Every reading that is not obvious is told in a note."""
import functools
import gzip
import pathlib
import re
import unicodedata

ROOT = pathlib.Path(__file__).resolve().parents[1]


def _say(notes, message, level="info"):
    if not any(n["message"] == message for n in notes):
        notes.append({"level": level, "param": "description", "message": message})


# ---------------------------------------------------------------- German and Spanish
def _pairs(text):
    out = {}
    for p in text.replace("\n", "|").split("|"):
        if "=" in p:
            ks, v = p.split("=")
            for k in ks.split(","):
                out[k.strip()] = v.strip()
    return out


DE = {  # f: small words, a: adjectives without ending, n: nouns and verbs
    "f": _pairs("""mit=with|und=and|oder=or|aber=but|ohne=without|kein,keine,keinen,keiner,keinem=no|nicht=not|ein,eine,einen,einem,einer,eines=a|der,die,das,den,dem,des=the|im=in the|am=on the|auf,an=on|aus=of|sehr=very|etwas=slightly|leicht=slightly|
sein,seine,seinen,seinem,seiner=his|ihr,ihre,ihren,ihrem,ihrer=her|er=he|sie=she|ist,sind=is|hat,haben=has|trägt,tragen,trage=wears|über=over|unter=under|von=of|vom=of|für=for|wie=like|zu=too|jahre,jahren,jährig,jährige,jähriger=years old|viele,vielen=many|mach,mache,machen=make|gib=give|nimm,entferne,entfern,weg mit=remove|mehr=more|weniger=less|ihm,ihn=him|anfang=early|mitte=mid|ende=late|zwanzig=twenty|dreißig=thirty|vierzig=forty|fünfzig=fifty|sechzig=sixty|siebzig=seventy|achtzig=eighty"""),
    "a": _pairs("""alt=old|älter=older|größer=bigger|kleiner=smaller|länger=longer|kürzer=shorter|breiter=wider|schmaler,schmäler=narrower|dünner=thinner|schlanker=slimmer|jünger=younger|dunkler=darker|heller=lighter|voller=fuller|jung=young|groß=big|klein=small|dick=big|dünn=thin|schlank=slim|kräftig=burly|muskulös=muscular|stark=strong|hübsch,schön=beautiful|hässlich=ugly|mittelalt=middle aged|bärtig=bearded|glatzköpfig=bald|kahl=bald|tätowiert=tattooed|vernarbt=scarred|blass,bleich=pale|gebräunt,braungebrannt=tanned|sommersprossig=freckled|faltig=wrinkled|müde=tired|traurig=sad|fröhlich,glücklich=happy|wütend,böse=angry|freundlich=friendly|ernst=serious|ängstlich=afraid|streng=stern|
rot=red|blau=blue|grün=green|gelb=yellow|schwarz=black|weiß=white|grau=grey|braun=brown|blond=blond|rosa=pink|lila=purple|orange=orange|türkis=turquoise|silbern=silver|golden=gold|bunt=colorful|dunkel=dark|hell=light|lang=long|kurz=short|lockig=curly|gelockt=curly|glatt=straight|wellig=wavy|schulterlang=shoulder length|zerzaust=messy|rothaarig=red haired|schwarzhaarig=black haired|dunkelhaarig=dark haired|grauhaarig=grey haired|blauäugig=blue eyed|breit=wide|schmal=narrow|rund=round|spitz=pointed|schief,krumm=crooked|gebrochen=broken|voll=full|buschig=bushy|gepflegt=neat|
dreckig,schmutzig=dirty|zerrissen,kaputt=torn|abgetragen=worn|elegant=elegant|kariert=checked|gestreift=striped|geblümt=floral|mittelalterlich=medieval|modern=modern|deutsch=german|türkisch=turkish|asiatisch=asian|afrikanisch=african|japanisch=japanese|chinesisch=chinese|arabisch=arab|indisch=indian|spanisch=spanish|italienisch=italian|russisch=russian|polnisch=polish|schwarzafrikanisch=african"""),
    "n": _pairs("""frau=woman|frauen=women|mann=man|männer=men|mädchen=girl|junge=boy|dame=lady|herr=gentleman|person=person|mensch=person|oma,großmutter=grandmother|opa,großvater=grandfather|typ,kerl=guy|teenager=teenager|student=student|studentin=female student|
haar,haare,haaren=hair|zopf=braid|zöpfe,zöpfen=braids|pferdeschwanz=ponytail|dutt=bun|glatze=bald head|locken=curls|pony=bangs|bart=beard|vollbart=full beard|schnurrbart,schnauzer,schnauzbart=moustache|spitzbart,ziegenbart=goatee|stoppeln,dreitagebart=stubble|auge,augen=eyes|nase=nose|lippe,lippen=lips|mund=mouth|kinn=chin|ohr,ohren=ears|gesicht=face|haut=skin|stirn=forehead|wange,wangen=cheek|zahn,zähne,zähnen=teeth|zahnlücke=gap teeth|sommersprossen=freckles|falten=wrinkles|narbe=scar|narben=scars|tattoo,tätowierung=tattoo|tattoos,tätowierungen=tattoos|bauch=belly|bierbauch=big belly|schulter,schultern=shoulders|arm=arm|arme,armen=arms|bein,beine,beinen=legs|hand=hand|hände,händen=hands|hals=neck|augenbrauen=eyebrows|wimpern=lashes|augenringe=dark circles|lippenstift=lipstick|fingernägel,nägel=nails|blut=blood|schminke=makeup|
brille=glasses|sonnenbrille=sunglasses|hut=hat|mütze=beanie|kappe=cap|helm=helmet|krone=crown|schal=scarf|kopftuch=headscarf|jacke=jacket|mantel=coat|weste=vest|hemd=shirt|bluse=blouse|pullover,pulli=sweater|kapuzenpulli=hoodie|unterhemd=tank top|kleid=dress|rock=skirt|hose=trousers|jeans=jeans|shorts=shorts|latzhose=dungarees|anzug=suit|krawatte=tie|fliege=bow tie|gürtel=belt|stiefel,stiefeln=boots|schuhe,schuh,schuhen=shoes|turnschuhe,turnschuhen=sneakers|sandalen=sandals|socken=socks|strumpfhose=tights|handschuhe,handschuhen=gloves|kette,halskette=necklace|ohrring,ohrringe,ohrringen=earrings|armband=bracelet|uhr=watch|rucksack=backpack|tasche=bag|schürze=apron|strickjacke=cardigan|irokese,iro=mohawk|piercing,piercings=piercings|ring,ringe=ring|schmuck=jewelry|gummistiefel=rubber boots|lederschürze=leather apron|kittel=lab coat|uniform=uniform|rüstung=armor|umhang=cape|regenmantel=raincoat|lederhose=leather shorts|lederhosen=leather shorts|dirndl=dirndl|schleier=veil|
polizist=policeman|polizistin=policewoman|soldat=soldier|soldatin=female soldier|arzt=doctor|ärztin=female doctor|krankenschwester=nurse|pfleger=male nurse|lehrer=male teacher|lehrerin=female teacher|bauer=male farmer|bäuerin=female farmer|koch=male cook|köchin=female cook|bäcker=baker|metzger=butcher|schmied=blacksmith|ritter=knight|könig=king|königin=queen|prinz=prince|prinzessin=princess|hexe=witch|zauberer=wizard|pirat=pirate|wikinger=viking|händler=merchant|wirt=innkeeper|jäger=hunter|fischer=fisherman|priester=priest|nonne=nun|mönch=monk|mechaniker=mechanic|feuerwehrmann=firefighter|bauarbeiter=construction worker|geschäftsmann=businessman|geschäftsfrau=businesswoman|kellner=waiter|kellnerin=waitress|verkäufer=male shopkeeper|verkäuferin=female shopkeeper|hausmeister=janitor|nachtwächter=night guard|wächter,wache=guard|dorfbewohner=villager|bettler=beggar|dieb=thief|zwerg=dwarf|elf,elfe=elf|ork=orc|vampir=vampire|geist=ghost|braut=bride|leder=leather|stroh=straw|wolle,woll=wool|pelz=fur|seide,seiden=silk|samt=velvet|jeansstoff=denim"""),
}
ES = {
    "f": _pairs("""con=with|y,e=and|o=or|pero=but|sin=without|no=not|un,una,unos,unas=a|el,la,los,las=the|en=on|muy=very|algo,poco=slightly|su,sus=his|él=he|ella=she|es,está,son=is|tiene,tienen=has|lleva,viste,usa,llevando,vestido con,vestida con=wears|muchos,muchas=many|quita,quitale,quítale,quitar,elimina=take off|pon,ponle,añade,agrega=add|haz,hazle,hazla,hazlo=make|más=more|menos=less|sobre=over|como=like|años,añitos=years old|unos=about|treinta=thirty|cuarenta=forty|cincuenta=fifty|sesenta=sixty|setenta=seventy|ochenta=eighty|del,de=of|al=to the"""),
    "a": _pairs("""viejo,anciano,mayor=old|joven=young|alto=tall|bajo,bajito=short|grande=big|pequeño=small|gordo=fat|gordito=chubby|flaco=skinny|delgado=slim|fuerte=strong|musculoso=muscular|guapo,bonito,lindo,hermoso,bello=beautiful|feo=ugly|calvo=bald|barbudo=bearded|pelirrojo=red haired|rubio=blond|moreno=dark haired|canoso=grey haired|pálido=pale|bronceado=tanned|cansado=tired|triste=sad|feliz,alegre=happy|enojado,enfadado,furioso=angry|amable=friendly|serio=serious|asustado=afraid|tatuado=tattooed|arrugado=wrinkled|
rojo=red|azul=blue|verde=green|amarillo=yellow|negro=black|blanco=white|gris=grey|marrón,café,castaño=brown|rosa,rosado=pink|morado,violeta=purple|naranja=orange|dorado=gold|plateado=silver|oscuro=dark|claro=light|largo=long|corto=short|rizado=curly|liso,lacio=straight|ondulado=wavy|desordenado,despeinado=messy|ancho=wide|estrecho=narrow|redondo=round|torcido=crooked|roto=torn|sucio=dirty|elegante=elegant|lleno=full|grueso=thick|fino=thin|mexicano=mexican|español=spanish|asiático=asian|africano=african|árabe=arab|indio=indian|japonés=japanese|chino=chinese|medieval=medieval"""),
    "n": _pairs("""mujer=woman|mujeres=women|hombre=man|hombres=men|chica,muchacha=girl|chico,muchacho=boy|señora=lady|señor=gentleman|persona=person|abuela=grandmother|abuelo=grandfather|tipo=guy|estudiante=student|
pelo,cabello,cabellos=hair|trenza=braid|trenzas=braids|coleta=ponytail|moño=bun|flequillo=bangs|rizos=curls|barba=beard|bigote=moustache|perilla=goatee|ojo,ojos=eyes|nariz=nose|labio,labios=lips|boca=mouth|barbilla=chin|oreja,orejas=ears|cara,rostro=face|piel=skin|frente=forehead|mejilla,mejillas=cheek|diente,dientes=teeth|peca,pecas=freckles|arrugas=wrinkles|cicatriz=scar|cicatrices=scars|tatuaje=tattoo|tatuajes=tattoos|barriga,panza=big belly|hombros=shoulders|brazo=arm|brazos=arms|pierna,piernas=legs|mano=hand|manos=hands|cuello=neck|cejas=eyebrows|pestañas=lashes|ojeras=dark circles|uñas=nails|maquillaje=makeup|sangre=blood|sonrisa=smile|
gafas,lentes,anteojos=glasses|sombrero=hat|gorra=cap|gorro=beanie|casco=helmet|corona=crown|bufanda=scarf|pañuelo=headscarf|chaqueta,cazadora=jacket|abrigo=coat|chaleco=vest|camisa=shirt|camiseta=t-shirt|blusa=blouse|suéter,jersey=sweater|sudadera=hoodie|vestido=dress|falda=skirt|pantalón,pantalones=trousers|vaqueros=jeans|traje=suit|corbata=tie|cinturón=belt|bota,botas=boots|zapato,zapatos=shoes|zapatillas,tenis=sneakers|sandalias=sandals|calcetines=socks|guantes=gloves|collar=necklace|pendientes,aretes=earrings|pulsera=bracelet|reloj=watch|mochila=backpack|bolso=bag|delantal=apron|uniforme=uniform|armadura=armor|capa=cape|velo=veil|
policía=police officer|soldado=soldier|médico,doctor=male doctor|médica,doctora=female doctor|enfermera=nurse|enfermero=male nurse|profesor,maestro=male teacher|profesora,maestra=female teacher|granjero,campesino=male farmer|granjera,campesina=female farmer|cocinero=male cook|cocinera=female cook|panadero=baker|herrero=blacksmith|caballero=knight|rey=king|reina=queen|príncipe=prince|princesa=princess|bruja=witch|mago=wizard|pirata=pirate|vikingo=viking|cazador=hunter|pescador=fisherman|sacerdote,cura=priest|monja=nun|mecánico=mechanic|bombero=firefighter|camarero=waiter|camarera=waitress|guardia=guard|guerrero=male warrior|guerrera=female warrior|ladrón=thief|vaquero=cowboy|vaquera=cowgirl|novia=bride|fantasma=ghost|vampiro=vampire|elfo,elfa=elf|enano=dwarf|orco=orc|zombi=zombie|paja=straw|goma=rubber|vikinga=viking|cuero=leather|lana=wool|seda=silk"""),
}
_WHO_DE = re.compile(r"(wo)?m[ae]n|girl|boy|lady|gentleman|guy|person|soldier|police|warrior|grand|female|male|student|farmer|guard")


def _folds(w):
    """A foreign word as it may be typed: with its marks, without them, and the German way (ae oe ue ss)."""
    w = w.lower()
    bare = "".join(c for c in unicodedata.normalize("NFD", w.replace("ß", "ss")) if not unicodedata.combining(c))
    two = w.replace("ß", "ss").replace("ä", "ae").replace("ö", "oe").replace("ü", "ue")
    return {w, bare, two}


@functools.lru_cache(None)
def _tongues():
    out = {}
    for name, t in (("German", DE), ("Spanish", ES)):
        d = {}
        for kind in "nfa":
            for k, v in t[kind].items():
                for f in _folds(k):
                    d.setdefault(f, (kind, v))
        out[name] = d
    return out


def _foreign(w, name):
    """(kind, English) of one German or Spanish word with any ending, or None."""
    d = _tongues()[name]
    ws = _folds(w) | {w.lower()}
    for f in ws:
        if f in d:
            return d[f]
    for f in ws:
        ends = ("eren", "er", "es", "en", "em", "e") if name == "German" else ("as", "os", "es", "a", "o", "s")
        for e in ends:
            if f.endswith(e) and len(f) - len(e) > 1:
                b = f[:-len(e)]
                hit = d.get(b) if name == "German" else d.get(b + "o") or d.get(b)
                if hit and hit[0] == "a":
                    return hit
    if name == "German":  # Lederjacke, Strohhut, dunkelblau, schwarzhaarig
        for f in ws:
            for i in range(3, len(f) - 2):
                a, b = f[:i], f[i:]
                x = d.get(a) or (d.get(a[:-1]) if a[-1] in "sn" and len(a) > 4 else None)
                y = d.get(b) or (_foreign(b, name) if len(b) > 3 and b[-1] in "ernsm" and a in ("dunkel", "hell") else None)
                if x and y and x[0] != "f" and y[0] != "f":
                    return (y[0], f"{x[1]} {y[1]}")
    return None


_MORE = {"bigger": "big", "smaller": "small", "longer": "long", "shorter": "short", "wider": "wide", "narrower": "narrow", "thinner": "thin", "slimmer": "slim", "younger": "young", "darker": "dark", "lighter": "light", "fuller": "full", "older": "old"}


def _translate(text, notes):
    words = re.findall(r"[^\W\d_]+", text)
    if not words or not any(_foreign(w, n) for w in words for n in ("German", "Spanish")):
        return text
    score = {}
    for name in ("German", "Spanish"):
        sure = {w.lower() for w in words if _foreign(w, name) and not _english(w)}
        score[name] = len(sure), len({w.lower() for w in words if _foreign(w, name)})
    name = max(score, key=lambda n: score[n])
    sure, all_ = score[name]
    if not sure or all_ < 2 and not any(len(w) > 4 and _foreign(w, name) and not _english(w) for w in words):  # Bart Simpson
        return text
    plain_english = len({w.lower() for w in words if _english(w) and not _foreign(w, name)})
    whole = all_ >= 2 and all_ > plain_english  # a German sentence, or one German word in an English one
    toks = re.findall(r"[^\W\d_]+|\d+|\s+|.", text)
    out = []  # [kind, English] or [None, text]
    for t in toks:
        hit = _foreign(t, name) if t.isalpha() and (whole or not _english(t)) else None
        if hit and not whole and (hit[0] != "n" or t.lower() in _names()):  # Victor Lang is no long Victor
            hit = None
        before = re.search(r"([^\W\d_]+)[. ]*$", "".join(toks[:len(out)]))
        if hit and t[0].isupper() and before and before.group(1)[0].isupper() and not _foreign(before.group(1), name) and not text.isupper():  # Lena Fischer is no fisherman
            hit = None
        out.append([hit[0], hit[1]] if hit else [None if not t.isspace() else " ", t])
    if name == "German":  # "junge Frau", but "ein Junge"
        for i, x in enumerate(out):
            if x[1] == "boy" and any(y[0] == "n" for y in out[i + 1:i + 3]) and out[i + 1][0] == " ":
                x[:] = ["a", "young"]
            if x[1] in _MORE and toks[i].lower().endswith("er") and i + 2 < len(out) and out[i + 1][0] == " " and out[i + 2][0] in ("a", "n"):  # "ein großer Mann" is no bigger man
                x[1] = _MORE[x[1]]
    if name == "Spanish":  # the noun comes first: vestido rojo, sombrero de paja
        i = 0
        while i < len(out):
            if out[i][0] == "n":
                j, adj, end = i + 1, [], i + 1
                while True:
                    k = j
                    while k < len(out) and out[k][0] == " ":
                        k += 1
                    if k < len(out) and out[k][0] == "a":
                        adj.append(out[k][1])
                        j = end = k + 1
                    elif k + 2 < len(out) and out[k][1] == "of" and out[k + 1][0] == " " and out[k + 2][0] == "n":
                        adj.insert(0, out[k + 2][1])
                        j = end = k + 3
                    else:
                        break
                if adj:
                    out[i:end] = [["n", " ".join([*reversed(adj), out[i][1]])]]
            i += 1
    s = "".join(x[1] for x in out)
    if name == "German":  # a "grosser Mann" is tall, a "dicker Mann" is fat
        s = re.sub(r"\bbig\b(?=(?:,? (?!with|and)\w+){0,2} (?:" + _WHO_DE.pattern + "))", lambda m: "tall", s) if not re.search(r"(?i)\bdick", text) else re.sub(
            r"\bbig\b(?=(?: \w+)? (?:" + _WHO_DE.pattern + "))", "fat", s)
        s = re.sub(r"\bsmall\b(?=(?: \w+)? (?:" + _WHO_DE.pattern + "))", "short", s)
    s = re.sub(r"\b(\d+) years old( old)?\b", r"\1 years old", s)
    s = re.sub(r"\bblond hair(?:ed)?\b|\b(\w+) haired hair\b", lambda m: f"{m.group(1) or 'blond'} hair", s)
    if s != text:
        _say(notes, f"Read as {name}: '{s.strip()}'.")
    return s


# ---------------------------------------------------------------- spelling
@functools.lru_cache(None)
def _dictionary():
    try:
        return frozenset(gzip.decompress((ROOT / "data/words/english.txt.gz").read_bytes()).decode().split())
    except OSError:
        return frozenset()


def _english(w):
    w = w.lower().replace("'", "")
    return w in _dictionary() or w in _own_words() or len(w) < 3 and w in ("a", "i", "an", "at", "as", "he", "in", "is", "it", "of", "on", "or", "to", "up", "no", "so", "by", "we", "be", "my", "me", "do", "go", "us")


@functools.lru_cache(None)
def _own_words():
    """word -> how often this program uses it: labels, tags, roles, everything the tables of hm/lexicon.py know."""
    from . import lexicon as lx, registry, roles, words

    out = {}

    def add(t, n=1):
        for x in re.findall(r"[a-z]{3,}", str(t).lower()):
            out[x] = out.get(x, 0) + n

    def walk(o, deep=0):
        if isinstance(o, str):
            add(o)
        elif isinstance(o, dict):
            for k, v in o.items():
                walk(k), walk(v, deep + 1)
        elif isinstance(o, (list, tuple, set, frozenset)) and deep < 5:
            for x in o:
                walk(x, deep + 1)

    for k in ("SHAPES", "PARTS", "BUILDS", "ANCESTRY", "MOODS", "POSES", "SKIN", "HAIR_COLORS", "HAIR_NAMES", "HAIR_MORE", "LENGTHS", "TEXTURES", "BEARDS", "LOOKS", "SLOT_WORDS", "CANON", "NEAR", "MATERIALS", "PATTERNS", "FITS", "ROLES", "SPECIES", "PLAIN", "ALIASES"):
        walk(getattr(lx, k, {}))
    for p in registry.params().values():
        add(p.label), walk(p.aliases)
    for kind in ("clothes", "outfits", "hairstyles", "hair_colors", "beards", "makeup", "moods", "poses", "patterns", "fabrics", "eye_colors", "skin_tones"):
        for e in words.entries(kind):
            add(e.label)
    for n in (*roles.names(), *lx.ANCESTRY):
        add(n, 2 if n in lx.ANCESTRY else 1)
    for k in words._PEOPLE:
        add(k)
    for w in "moustache mustache beard brown glasses sweater trousers shoulders muscular wrinkles freckles straight leather jacket weathered blonde blond eyebrows necklace woman women beautiful old young middle aged hairline receding wearing dressed character scar tattoo braces".split():
        add(w, 60)
    return {k: v for k, v in out.items() if (v > 1 or k in _dictionary() or len(k) > 5) and k not in ("none", "auto", "custom", "true", "false")}


@functools.lru_cache(None)
def _names():
    from . import lexicon as lx

    return frozenset(lx.NAMES[0]) | frozenset(lx.NAMES[1])


def _far(a, b, most):
    """How many typing errors lie between two words (a letter too much, too few, wrong, or two swapped)."""
    if abs(len(a) - len(b)) > most:
        return 9
    p2, p = None, list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        c = [i]
        for j, y in enumerate(b, 1):
            v = min(p[j] + 1, c[-1] + 1, p[j - 1] + (x != y))
            if i > 1 and j > 1 and x == b[j - 2] and a[i - 2] == y:
                v = min(v, p2[j - 2] + 1)
            c.append(v)
        if min(c) > most:
            return 9
        p2, p = p, c
    return p[-1]


@functools.lru_cache(4096)
def closest(w):
    """The word that was meant, or None: 'swetter' -> 'sweater'."""
    if len(w) < 4 or w in _SAY or _english(w) or w in _names():
        return None
    for e in ("s", "ed", "ish", "y", "ly", "less", "like", "ing"):
        if w.endswith(e) and len(w) - len(e) > 2 and _english(w[:-len(e)]):
            return None
    most = 1 if len(w) < 8 else 2
    best = None
    for k, n in _own_words().items():
        if k[0] != w[0] and (len(k) < 2 or k[:2] != w[1::-1]) or len(k) < 4:
            continue
        f = _far(w, k, most)
        it = iter(k)
        if f <= most:  # a letter that was left out is the commonest error: gren is green, not grey
            best = min(best or (9,), (f, not all(x in it for x in w), -n, k))
    return best and best[3]


def _spell(text, notes):
    fixed = {}
    start = re.match(r"\s*((?:[A-Z][\w'-]*\s*)+)", text)
    lead = start.end() if start and (len(start.group(1).split()) > 1 or re.match(r"\s*(?:,|is\b|has\b|was\b)", text[start.end():])) else 0

    def one(m):
        w = m.group(0)
        if m.start() < lead or w[0].isupper() and (m.start() > 0 and not text.isupper()) or m.start() and text[m.start() - 1] in "'#@_.":
            return w
        c = closest(w.lower())
        if c:
            fixed[w] = c
        return c or w

    out = re.sub(r"[A-Za-z]{4,}", one, text)
    if fixed:
        _say(notes, "Typing errors: " + ", ".join(f"'{a}' was read as '{b}'" for a, b in fixed.items()) + ".")
    return out


# ---------------------------------------------------------------- slang and loose phrases
_GUY = r"(?:man|men|guy|dude|bro|male|woman|women|girl|chick|lady|female|body|boy|kid|bloke|lad|fella|chap|black|white|asian|latino|latina|soldier|warrior|fighter|bodybuilder|athlete|hero)"
_WEAR = r"(?:jeans|trousers|pants|shorts|tights|stockings|fishnets|leggings|shirt|t-?shirt|tee|top|tank|dress|skirt|coat|jacket|hoodie|sweater|clothes|clothing|denim|cape|cloak|robe|vest|gown|uniform|suit)"
_MESS = {"blood": "bloody", "mud": "muddy", "dust": "dusty", "sweat": "sweaty", "rain": "wet", "snow": "snowy", "coffee": "stained", "wine": "stained", "ketchup": "stained"} | dict.fromkeys(("dirt", "paint", "oil", "grease", "soot"), "dirty")
SLANG = [(re.compile(a, re.I), b) for a, b in (
    (r"\bw/o\b", "without"), (r"\bw/(?=\s|\w)\s*", "with "), (r"(?<=[a-z]) '?n'? (?=[a-z])", " and "), (r"\b(?:and|&) (?:stuff|so on|all that)\b", " "),
    (r"\b(?:ripped|shredded)\b(?=(?: up)?(?: [a-z]+){0,2} " + _WEAR + r"\b)", "torn"), (r"\b(?:distressed|holey)\b(?=(?: [a-z]+){0,2} " + _WEAR + r"\b)", "torn"),
    (r"\b(?:buff|jacked|ripped|shredded|swole|swol|yoked|diesel|beefcake|muscle[- ]bound)\b(?=(?:,| \w+){0,1},? " + _GUY + r"\b|\s*(?:$|[,.;]| and\b| with\b))", "muscular"),
    (r"\b(?:chonky|chonk|tubby|podgy|pudgy|rotund|porky)\b", "chubby"), (r"\b(?:thicc|thick)(?= (?:girl|woman|lady|chick|babe)\b)", "curvy"), (r"\bthicc\b", "curvy"),
    (r"\b(?:anorexic|emaciated|skeletal|skin and bones|bag of bones|malnourished|starved)\b", "very skinny"), (r"\b(?:lanky as hell|beanpole|string bean)\b", "tall lanky"),
    (r"\b(?:beer|big|round|fat)[- ]bellied\b", "pot bellied"), (r"\b(?:beer|pot|donut|doughnut|beer[- ]keg|spare[- ]tyre|dad) ?(?:belly|gut|bod)\b|\b(?:beer )?paunch\b|(?<!catgut )\b(?:big |huge |beer )gut\b", "big belly"),
    (r"\b(spider|insect|insectoid|bug|ant|bee|wasp|hornet|moth|mantis|beetle|cockroach|slime)(?= (?:queen|king|empress|princess|prince|warrior|soldier|priestess|priest|witch|mage|assassin|guard|knight|hunter|lord|general|scout|worker|shaman|sorceress|druid|ranger|rogue|thief|bandit)\b)", r"\1 person"),
    (r"\b(?:jewels|bling|trinkets)\b(?! (?:of|in) (?:his|her|the))", "jewelry"), (r"\b(?:an? lot of|lots of|loads of|tons of|plenty of|so much|too much|way too much|a ton of|heaps of|dripping (?:in|with)|covered in|full of)\s+((?:\w+\s+){0,2}?)jewell?e?ry\b", r"heavy \1jewelry"),
    (r"\b(?:heavily )?tatted(?: up)?\b|\binked(?: up)?\b|\btatt(?:ed|oo'?d) up\b", "tattooed"), (r"\btatt?s\b", "tattoos"), (r"\btattoo sleeves?\b", "sleeve tattoo"),
    (r"\b(?:dude|bro|bloke|fella|geezer|chap)\b", "guy"), (r"\b(?:chick|babe|broad|bird)\b(?! ?(?:shoulder|chest|nose|face|jaw|build|on|cage|mask|tattoo|with wings))(?=\s*(?:$|[,.;]| with| in| who| wearing| w/))", "woman"),
    (r"\b(?:hot|sexy|smoking hot|drop[- ]dead gorgeous)\b(?=(?: \w+){0,2} " + _GUY + r"\b)", "attractive"),
    (r"\b(?:tons?|loads?|lots?|heaps?|a lot|too much|way too much) (?:of )?make[- ]?up\b|\bcaked in makeup\b", "heavy makeup"), (r"\ba ton of\b|\b(?:tons|loads|heaps) of\b", "lots of"),
    (r"\b(?:specs|spectacles)\b", "glasses"), (r"\bshades\b(?! of)", "sunglasses"), (r"\bkicks\b(?=\s*(?:$|[,.;]| and))", "sneakers"), (r"\b(?:trackies|trackie bottoms|sweats)\b", "joggers"), (r"\b(?:tash|stache|'stache)\b", "moustache"),
    (r"\b(?:gilet|body ?warmer)s?\b", "puffer vest"), (r"\b(?:an? )?((?:black|brown|leather|white|red|old|dark) )*(?:eye ?patch|patch) (?:over|on|covering|across|for) (?:his |her |the |their |one |its )?(left|right) eye\b", lambda m: f"a {m.group(1) or ''}{m.group(2)} eyepatch"),
    (r"\b(left|right) eye (?:is |was )?(?:covered|hidden) (?:by|with|under|behind) (?:an? )?(?:[a-z]+ )?(?:eye ?patch|patch)\b", r"a \1 eyepatch"),
    (r"\bcornrowed\b", "cornrows hair"), (r"\bbuzzed hair\b", "buzz cut"), (r"\bneckless\b", "necklace"), (r"(?<!some )(?<!any )(?<!what )(?<!of a )(?<!one )\bkind\b(?! of\b)(?=,? [a-z])", "friendly"), (r"\b(?:long|broad|great|short|arming|bastard)[ -]?swords?\b", "sword"), (r"\b(?:gf|girlfriend)\b", "woman"), (r"\b(?:bf|boyfriend)\b", "man"), (r"\b(girl|boy) next door\b", r"\1"), (r"\btall,? dark,? and handsome\b", "tall handsome"), (r",?\s*\b(?:al)?though\b", ","), (r"\bmany piercings\b", "face piercings"), (r"\bbold(?= (?:head|guy|man\b.*\bbeard))", "bald"), (r"\b(?:bald|bare) (?:crown|patch|spot)(?: (?:on|at) (?:the |his |her )?(?:top|back|crown)(?: of (?:his|her|the) head)?)?\b", "balding"),
    (r"(?:,? )?(?:thin |thinning |long |white |gr[ae]y )*\bhair around (?:a |his |the )balding\b", lambda m: ", " + re.sub(r"\bthin(?:ning)?\b", "", m.group(0).split(" around")[0]).strip(" ,") .replace("hair", "balding hair")),
    (r"\bzits\b", "acne"), (r"(?<!as )\bpissed(?: off)?\b", "angry"), (r"\bcheekbones (?:like knives|that could cut glass|to die for)\b", "very sharp high cheekbones"),
    (r"\b(?:very |so |dead |a bit |both )?(?:tired|exhausted|weary|sleepy|worn out|drained),? (?:and|but|yet) (?:very |quite |a bit |still |also )?(angry|furious|sad|annoyed|irritated|worried|anxious|nervous|afraid|scared|determined|bored|confused|suspicious|grumpy|calm|content|friendly|focused|stern|proud|frustrated|relieved|thoughtful|kind|smiling|sick|serious)\b", r"\1, dark circles"),
    (r"\b(angry|furious|sad|annoyed|irritated|worried|anxious|nervous|afraid|scared|determined|bored|confused|suspicious|grumpy|calm|content|friendly|focused|stern|proud|frustrated|relieved|thoughtful|kind|smiling|serious),? (?:and|but|yet) (?:very |quite |a bit |also )?(?:tired|exhausted|weary|sleepy|worn out|drained)\b(?! (?:eyes|face|look))", r"\1, dark circles"),
    (r"\b(robot|droid|mech|automaton)((?: (?:woman|man|soldier|guard|warrior|servant))?),? (?:(?:that|which|it) )?(?:(?:is|was|are|all|completely|partly) )*(?:(?:covered|caked|eaten|streaked) (?:in|with|by) rust|with (?:some |lots of |patches of |a lot of )?rust(?: (?:all over|(?:on|over|all over) (?:his|its|her|their|the) \w+))?)\b(?! (?:red|brown|orange|colou?red))", r"rusty \1\2"),
    (r"\bsnow[- ](?:covered|dusted|caked|flecked|sprinkled) (?!(?:[\w-]+ ){0,2}(?:clothes|coat|cloak|cape|jacket|hat|boots|hair|beard|shoulders|mountains?|forest|land\w*|village|town|street|field|ground|roof)\b)((?:[a-z-]+ ){0,3}?[a-z-]+)(?=\s*(?:$|[,.;]|with\b|in\b|who\b|and\b|wearing\b|holding\b))", lambda m: ("polar " if m.group(1).lower().endswith("explorer") else "") + m.group(1) + " covered in snow"),
    (r"\b(robot|android|golem|cyborg|droid|mech)((?: (?:woman|man|soldier|guard|warrior|servant))?) (?:with|made (?:out )?of|built of|of|covered in|clad in) (?:(?:shiny|polished|brushed|heavy|thick|rusty|worn|bare|solid|pure) )*(steel|iron|chrome|copper|brass|bronze|titanium|platinum|silver|gold|golden)(?: (?:armou?r )?(?:plates|plating|panels|body|shell|skin|casing))?\b(?! (?:eyes|hair|teeth|horns|sword|axe|chain|crown))", r"\3 \1\2"),
    (r"\b(?:barely|hardly|only|just|scarcely|a mere) (?=(?:\d{2,3} ?(?:cm|kg)|\d(?:\.\d+)? ?(?:m|feet|foot|ft)|(?:three|four|five) (?:feet|foot))\b)", ""),
    (r"\btired but (?:happy|content|satisfied)\b", "content, dark circles"), (r"\b(?:an? )?(?:spray|fake)[- ]?tan(?:ned)?\b", "tanned skin"),
    (r"\b(?:an?|some) (?:(?:nice|healthy|golden|natural|summer|good|faint) )*(?:(light|slight|soft)|(deep|dark|heavy|strong)) (?:(?:golden|natural|summer) )*(?:sun)?tan\b(?! (?:lines?|jacket|coat|suit|trousers|pants|shirt|dress|boots|shoes|hat|vest|skirt|shorts|sweater|hoodie|leather|skin))", lambda m: ("lightly" if m.group(1) else "deeply") + " tanned skin"),
    (r"\b(?:an?|some) (?:(?:nice|healthy|golden|natural|summer|good|faint) )*(?:sun[- ]?)?tan\b(?= *(?:$|[,.;]|(?:and|with|on|that|from|but|or)\b))", "tanned skin"), (r"\b(?:popping|bulging) veins\b|\bveins (?:popping|bulging)(?: out)?\b", "visible veins"), (r"\ball over (?:his|her|the|their) (?:face|body)\b", ""),
    (r"\b(blood|mud|dirt|dust|paint|oil|grease|soot|coffee|wine|sweat|rain|snow)[- ]?(?:stained|soaked|splattered|spattered|splashed|smeared|covered|drenched|caked|streaked)\s+(?=(?:[a-z-]+\s+){0,2}(?:" + _WEAR + r"|boots|shoes)\b)", lambda m: _MESS[m.group(1).lower()] + " "),
    (r"\b(?:,? ?(?:with|and|has) )?(?:some |lots of |a lot of |a bit of |fresh |dried )?(?<!less )(?<!more )(?<!no )(?<!any )(?<!the )(?<!much )(?<!remove )(?<!without )(blood|mud|dirt|dust|paint|oil|grease|soot|coffee|wine|ketchup)(?: ?stains?| ?splatters?| ?spots?| splashes)? (?:all )?(?:on|over) (his|her|their|the|its) ((?:" + _WEAR + r"|boots|shoes|apron|armou?r|overalls|dungarees|coveralls|blouse|scarf|gloves|hat|sleeves?|trainers|sneakers))\b", lambda m: f" with {m.group(2)} {_MESS[m.group(1).lower()]} {m.group(3)}"),
    (r"\b(?:the )?(left|right) side of (?:his|her|the|their) face\b", r"\1 cheek"), (r"\bcold (?=(?:blue|grey|gray|green) eyes)", "ice "), (r"\bice (?=gr(?:e|a|ee)[yn])", "pale "), (r"\b(glasses|spectacles) (?:on|with) (?:a|an) (?:[a-z]+ )?(?:chain|cord|string)\b", r"\1"), (r"\brasta(?:farian)? (?=(?:hat|beanie|cap|tam)\b)", "green and yellow striped "),
    (r"\b(?:has|have|had) been (?=(?:the|a|an) )", "is "), (r"\b(?:is |was )?(?:almost|nearly|quite) (?=(?:translucent|transparent|white|black|bald|see[- ]through))", ""), (r"\s*\b(?:of|at|in|for) (?:the |a )?(?:St\.? |Saint )?(?:[A-Z][\w']+ )*(?-i:[A-Z][\w']+) (?:hospital|hotel|school|museum|prison|club|station|factory|company|university|mall|bank)\b", ""),
    (r"\b(?:never stops smiling|always smiling|always smiles|can'?t stop smiling|smiles? all the time)\b", "smiling"), (r"\b(?:frizzy|crazy|wild) (?=(?:white|grey|gray) hair)", "messy frizzy "),
    (r"\b(?:swollen|puffy|fresh) black eye\b", "black eye"), (r"\bhook (?:for a )?hand\b", "hook hand"),
    (r"\b(?:short |neat )?(?:man|men|boy)'?s? hair ?(?:cut|style)\b|\bboyish (?:haircut|hair)\b", "pixie cut hair"), (r"\b(?:regular|normal|ordinary|standard) haircut\b", "short hair"),
    (r"(?i)\b(?:who |she |he |they |and )*(?:(?:is |are )?(?:sitting|standing|waiting|working|hanging out|walking|living|found) )?(?:in|at|inside|outside|behind|near) (?:an? |the |his |her |their )?(?:(?:old|small|dark|busy|seedy|fancy|cheap|abandoned|haunted|local|roadside|big|little) )*(?:diner|bar|pub|cafe|restaurant|kitchen|street|alley|park|forest|office|hospital|school|church|castle|village|city|town|club|casino|garage|warehouse|factory|station|mansion|house|basement|laboratory|lab|desert|jungle|dungeon|tavern|market|shop|store|hotel|motel|prison|graveyard|cemetery|ship|spaceship)\b(?! (?:clothes|outfit|uniform|worker|guard|owner|coat|keeper|girl|boy))", ""),
    (r"\b(?:drags|drag|dragging|carries|carry|carrying|swings|swinging|clutches|clutching|grips|gripping|brandishes|brandishing|wields|wielding|holds) (?=(?:a|an|his|her|their|the|two)\b)", ", holding "),
    (r"\b(holding (?:an? |his |her |the )?[a-z -]+?) (?:behind|beside|next to|in front of) (?:him|her|them)(?:self|selves)?\b", r"\1"),
    (r"\b(?:chewing|chewing on|smoking) (?:on )?(?:an? |his |her )?(?:straw|toothpick|gum|cigar|cigarette|pipe|joint)\b", ""), 
    (r"\b(?:is|are|was) (?:all )?(?:stained|soaked|covered|spattered|splattered|splashed|smeared|drenched) (?:with|in) (blood|mud|dirt|dust|oil|paint)\b", lambda m: ", " + {"blood": "bloody", "mud": "muddy", "dust": "dusty"}.get(m.group(1).lower(), "dirty") + " clothes"),
    (r"\bbeared\b", "beard"), (r"\b(she|he)'s got\b", r"\1 has"), (r"\bcovered (?:in|with) (?=tattoos)", ", "), (r"\b(?:it|this|that) is\b", " "),
    (r"\bheavy[- ]set\b", "heavyset"), (r"\bon the (?:heavy|big) side\b", "chubby"), (r"\bon the (?:short) side\b", "short"), (r"\bwell[- ]endowed\b|\bbusty\b", "large bust"),
)]
def _tuxedo(m):
    """A black tuxedo is the suit with satin lapels, another colour is a dinner jacket; hers is a black suit with a bow tie"""
    hue = (m[1] or "").lower()
    if re.search(r"(?i)\b(?:she|her|woman|lady|girl|female|actress|queen)\b", m.string):
        return f"{hue or 'black'} suit with bow tie"
    if hue in ("", "black"):
        return "black tuxedo"
    return "white tuxedo" if hue in ("white", "ivory", "cream") and "jacket" not in m[0].lower() else f"{hue} dinner jacket, black tuxedo trousers, white dress shirt, black bow tie, black oxford shoes"


_SAY = frozenset("rebar samue jinbei jarl hachimaki kunoichi longcoat gorget stetson touchline armlet armring stahlhelm puttees bunad oilskin yakuza seeress retiarius vestal bolo thobe stola wimple coif niqab burqa gele dhoti lungi lehenga sherwani salwar kameez hanfu hanbok hakama haori keffiyeh shemagh serape gambeson hennin chonky chonk tubby podgy pudgy rotund porky thicc tatted inked swole swol yoked anorexic specs shades trackies trackie tash stache zits geezer fella bloke airpods doublet hennaed cornrowed drow tengu yokai synth jinn vizier oni gyaru crypto grandad gramps".split())


_SPORTS = {"baseball": "baseball player", "softball": "baseball player", "american football": "american football player", "football": "footballer", "soccer": "footballer", "basketball": "basketball player", "volleyball": "volleyball player", "handball": "volleyball player", "rugby": "volleyball player",
           "hockey": "volleyball player", "cricket": "volleyball player", "tennis": "tennis player", "badminton": "tennis player", "golf": "golfer", "boxing": "boxer", "cycling": "cyclist", "running": "runner", "jogging": "runner", "skiing": "skier", "ski": "skier", "climbing": "climber", "wrestling": "wrestler",
           "cheerleading": "cheerleader", "ballet": "ballerina", "gymnastics": "gymnast", "racing": "racing driver", "horse riding": "horse rider", "equestrian": "horse rider"}
_SPORT = re.compile(rf"(?i)\b({'|'.join(sorted(_SPORTS, key=len, reverse=True))})(?: team| player'?s?)? (uniform|kit|outfit|strip|gear|clothes|clothing|attire)\b")
_OF = re.compile(r"\b(uniform|outfit|clothes|clothing|costume|gear|attire|garb|armou?r|robes?) (?:of|worn by) (?:an? |the )?([a-z]+(?: (?!with|and|in|who|on|from|that|but|or|at|of|is|has|for|to|made|under|over)[a-z]+)?)\b", re.I)


def worn(text):
    """'the uniform of a nurse' -> 'nurse uniform', 'some old rags' -> 'rags'"""
    text = _OF.sub(lambda m: f"{m.group(2)} {m.group(1)}", text)
    text = re.sub(r"(?i)\b(?:(?:very|super) )?(?:high|low|mid|natural|empire)[- ]?(?:waist(?:ed)?|rise|rising|cut)(?=,? (?:[a-z-]+ ){0,3}(?:jeans|trousers|pants|skirt|shorts|leggings|slacks|chinos)\b)", "", text)  # the waist of a pair of trousers sits where it sits
    text = _SPORT.sub(lambda m: f"{_SPORTS[m.group(1).lower()]} outfit", text)  # a football kit is what a footballer wears
    return re.sub(r"(?i)\b(?:(?:some|old|dirty|torn|tattered|ragged|filthy|shabby|poor|worn|simple) )+rags\b", "rags", text)


def _slang(text):
    text = worn(text)
    for rx, b in SLANG:
        text = rx.sub(b, text)
    return text


# ---------------------------------------------------------------- numbers of years that are no age
_NUM = r"(?:\d{1,3}|an?|a few|a couple of|several|many|some|(?:twen|thir|for|four|fif|six|seven|eigh|nine)ty(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve|(?:thir|four|fif|six|seven|eigh|nine)teen)"
_SPAN = re.compile(rf"(?i)\b(?:for|over|after|in|within|since|spent|with|has)\s+(?:(?:the )?(?:last|past|more than|over|about|around|almost|nearly|roughly|some)\s+)*{_NUM}\+?(?: (?:long|hard|odd))? (?:years|decades|months|weeks|days|summers|winters)\b(?! ?-?old\b)(?: (?:now|already|of (?:service|experience|hard work|work|marriage|war|training|smoking|drinking)|on (?:the )?(?:job|force|road|sea)|at sea|in (?:the )?(?:army|navy|business|job|trade|prison|jail|service)))?"
                   rf"|\b{_NUM}\+? years (?:of (?:service|experience|hard work|work|marriage|war|training|smoking|drinking)|on (?:the )?(?:job|force|road)|at sea|in (?:the )?(?:army|navy|business|job|trade|prison|jail|service)|ago|later|earlier|before)\b")
_LOOKS = re.compile(rf"(?i),?\s*(?:\b(?:but|and|who|she|he|that) )*\b(?:looks?|appears?|seems?|looking|passes for)\s+(?:about |around |at least |a good |maybe |almost |much |far |way |a lot |a bit |a little )*(?:({_NUM}) (?:years|decades) )?(younger|older)(?: than (?:she|he|they|it) (?:really |actually )?(?:is|are)| than (?:his|her|their) (?:age|years)| for (?:his|her|their) age)?\b")
_TENS = {"twenty": 20, "thirty": 30, "forty": 40, "fifty": 50, "sixty": 60, "seventy": 70, "eighty": 80, "ninety": 90}
_SEEMS = re.compile(rf"(?i),?\s*(?:\b(?:but|and|who|that|she|he|they) )*\b(?:looks?|appears?|seems?|looking|passes for)(?: to be| like)? (?:(?:about|around|maybe|roughly|barely|no older than|not a day over|perhaps|at most|only) )*(?:a )?(?P<n>eighteen|nineteen|1[89]|[2-9]\d|(?:{'|'.join(_TENS)})(?:[- ](?:one|two|three|four|five|six|seven|eight|nine))?)(?:[- ]?years?[- ]?old|[- ]?ish)?\b(?! ?(?:years? )?(?:older|younger|cm|kg|percent|%|pounds|lbs?|year))")
_NUMBERS = {"five": 5, "ten": 10, "fifteen": 15, "twenty": 20, "eight": 8, "three": 3, "two": 2, "six": 6, "seven": 7, "four": 4, "thirty": 30}


def _years(text, params, notes):
    text = _SPAN.sub(" ", text)
    text = re.sub(r"(?i)\b(?:not |no )(?:a day |much )?older than (\d\d)\b|\b(?:not yet|not quite|just under|a bit under|barely|slightly under) (\d\d)\b(?! ?(?:cm|kg|%))", lambda m: f"{max(18, int(m.group(1) or m.group(2)) - 2)} years old", text)
    text = re.sub(r"(?i)\b(?:not |no |at least |well |just |a bit )?(?:younger than|older than|over|past|above) (\d\d)\b(?! ?(?:cm|kg|%|lbs?|pounds|tall))", lambda m: f"{int(m.group(1)) - 5 if m.group(0).lower().startswith('younger') else int(m.group(1)) + 3} years old", text)
    m = _SEEMS.search(text)
    if m:  # "looks thirty but has centuries in his eyes"
        w = m.group("n").lower().replace("-", " ").split()
        params["_seen"] = int(w[0]) if w[0].isdigit() else {"eighteen": 18, "nineteen": 19}.get(w[0]) or _TENS[w[0]] + (" one two three four five six seven eight nine".split(" ").index(w[1]) if len(w) > 1 else 0)
        text = text[:m.start()] + " ," + text[m.end():]
    m = _LOOKS.search(text)
    if m:
        t = (m.group(1) or "").lower()
        n = int(t) if t.isdigit() else _NUMBERS.get(t, 8)
        text = text[:m.start()] + text[m.end():]
        params["_older"] = -n if m.group(2).lower() == "younger" else n
    return text


def looks_age(age, older, notes):
    """'mid 40s, looks ten years younger': the control for the age is the age one sees. Nobody ever looks younger than an adult."""
    new = age + older if older > 0 or age >= 30 else age
    new = max(min(new, 95), 24 if older < 0 and age >= 30 else 18)
    _say(notes, f"identity.age is the age one sees: {age:.0f}, but looks {'younger' if older < 0 else 'older'}, became {new:.0f}." if new != age else f"{age:.0f} and looking younger stays {age:.0f}: everybody here is an adult and looks like one.")
    return new


# ---------------------------------------------------------------- eyes of two colours
_IRIS = r"((?:(?:light|dark|bright|pale|ice|deep|piercing|glowing|milky) )?(?:blue|brown|green|gr[ae]y|hazel|amber|red|violet|purple|black|white|yellow|gold(?:en)?|silver|pink|blind))"


def _two_eyes(text, params):
    m = re.search(r"\bone[- ]eyed\b", text, re.I)
    if m and "patch" not in text.lower():
        params["left_eye"] = "blind"
    if m:
        text = text[:m.start()] + text[m.end():]
    for rx in (rf"\bone {_IRIS}(?: eye)?(?:,| and|, and)? (?:the other |one |another )(?:is )?{_IRIS}(?: eye)?\b", rf"\b(?:his |her |the )?(?:left|one) eye (?:is )?{_IRIS}(?:,| and|,? but|, and)? (?:his |her |the )?(?:right|other)(?: one| eye)?(?: is)? {_IRIS}\b",
               rf"\bheterochromia\b[ :,(-]*{_IRIS} (?:and|/|&) {_IRIS}(?: eyes?)?\)?"):
        m = re.search(rx, text, re.I)
        if m:
            a, b = m.group(1).lower(), m.group(2).lower()
            params["eyes"], params["right_eye"] = f"{a} eyes", b
            if a == "blind":
                params["eyes"], params["right_eye"] = f"{b} eyes", None
                params["left_eye"] = "blind"
            return text[:m.start()] + " " + text[m.end():], True
    return text, False


# ---------------------------------------------------------------- no, not, without
_NEVER = re.compile(r"(?i)\bno[- ](?:nonsense|longer|more than|less than|one|older|younger|idea|matter|doubt|name)\b|\bnot (?:only|just|quite|more than|less than|older|younger|specified|sure|human|a (?:day|year))\b|\bno make[- ]?up (?:make[- ]?up|look)\b|\bno-show\b")
_WITHOUT = re.compile(r"(?i)(?:\b(?:but|and|with|she|he|they|who|that)\s+)*(?:\b(?:is |are |was )?(?:never|not|isn'?t|aren'?t|does(?:n'?t| not)|do(?:n'?t| not)|has(?:n'?t| not)|have(?:n'?t| not)|won'?t|refuses to)\s+(?:ever\s+|even\s+)?(?:have|has|wear|wears|wearing|having|own|use|got|carry|like)\s+(?:an?\s+|any\s+|her\s+|his\s+|the\s+|much\s+)?"
                      r"|\b(?:without|sans|minus|lacks|lacking)\s+(?:an?\s+|any\s+|her\s+|his\s+|the\s+)?|\b(?:has |have |wears |wearing |and |with |having )?(?:absolutely |definitely )?no\s+)([a-z][a-z' -]*?)(?=\s*(?:$|[,.;:!?()\n]|\bbut\b|\bwith\b|\band (?!(?:no )?(?:hat|shoes|socks|glasses|makeup|beard|jewel|tattoo|scar|helmet|gloves|belt|tie)\w*)|\bin\b|\bon\b|\bjust\b|\bonly\b|\bwho\b|\bunder\b|\bat\b))")
_NOT_BUT = re.compile(r"(?i)\b(?:is |are |was )?(?:not|isn'?t|aren'?t)\s+([a-z][a-z -]{1,28}?),?\s+but(?: rather)?\s+")
_NOT = re.compile(r"(?i)(?:\b(?:but|and|she|he|they|who|is|are|was|he'?s|she'?s)\s+)*\b(?:not|isn'?t|aren'?t|neither|nor)\s+(?:(?:too|very|so|that|particularly|really|especially|exactly|at all|overly|remotely|an?|the)\s+)*([a-z-]+(?: (?:and|or|nor) (?!not\b)[a-z-]+(?=\s*(?:$|[,.;])))?(?: (?:man|woman|person|guy|girl|hair|eyes|skin|clothes|nose))?)")
_AVERAGE = {"tall": ("height", "average"), "short": ("height", "average"), "fat": ("build", "average build"), "heavy": ("build", "average build"), "thin": ("build", "average build"), "skinny": ("build", "average build"), "slim": ("build", "average build"), "overweight": ("build", "average build"), "muscular": ("build", "average build"),
            "smiling": ("mood", "serious"), "happy": ("mood", "serious"), "friendly": ("mood", "stern"), "sad": ("mood", "neutral"), "angry": ("mood", "neutral"), "young": ("age", "middle aged"), "bald": None, "old": None, "beautiful": None, "pretty": None, "attractive": None}
_KEYS = {"beard": "beard", "facial hair": "beard", "moustache": "beard", "mustache": "beard", "stubble": "beard", "goatee": "beard", "makeup": "makeup", "make-up": "makeup", "make up": "makeup", "tattoo": "tattoos", "scar": "scars", "freckle": "freckles", "wrinkle": "wrinkles", "eyebrow": "eyebrows", "brow": "eyebrows",
         "helmet": "hat", "headgear": "hat", "helm": "hat", "headwear": "hat", "hood": None, "tie": "neckwear", "necktie": "neckwear", "jewelry": ("necklace", "earrings", "bracelet", "ring", "piercing"), "jewellery": ("necklace", "earrings", "bracelet", "ring", "piercing"), "weapon": "held", "nail polish": "nails", "bag": "back", "accessory": ("necklace", "earrings", "bracelet", "ring", "glasses", "belt"),
         "smile": ("mood",), "accessories": ("necklace", "earrings", "bracelet", "ring", "glasses", "belt"), "socks": "socks", "sock": "socks", "hair": "bald", "mood": None, "expression": None}
_BARE_ALREADY = re.compile(r"(?i)^(?:shoes?|shirts?|tops?|teeth|clothes|sleeves?|pants|trousers|underwear)$")  # hm/words.py reads these itself: "no shoes"


def _slot(x):
    from . import registry, words

    x = x.strip().lower()
    for k in (x, x.removesuffix("s"), x.split()[-1], x.split()[-1].removesuffix("s")):
        if k in _KEYS:
            return _KEYS[k]
    noun, slot = words._head_noun(words._norm(x))
    return slot if noun and slot and f"{slot}.item" in registry.params() else None


def _no(text, params, notes):
    keep = []
    text = _NEVER.sub(lambda m: keep.append(m.group(0)) or f"\x01{len(keep) - 1}\x02", text)
    text = _NOT_BUT.sub(" ", text)
    text = re.sub(r"(?i)\bneither ([a-z -]+?) nor ([a-z -]+?)(?=\s*(?:$|[,.;]))", r"not \1, not \2", text)

    def without(m):
        left = []
        for x in re.split(r"(?i)\s*(?:,|\bor\b|\band\b|\bnor\b|&)\s*(?:no )?", m.group(1)):
            x = x.strip()
            if not x:
                continue
            k = None if _BARE_ALREADY.match(x) else _slot(x)
            if k == "bald":
                left.append("bald")
            elif k:
                for one in (k if isinstance(k, tuple) else (k,)):
                    params[one] = "serious" if one == "mood" else "none"
            else:
                left.append(f"no {x}")
        return " , " + ", ".join(left) + " "

    text = _WITHOUT.sub(without, text)

    def isnt(m):
        for x in re.split(r"(?i) (?:and|or|nor) ", m.group(1).lower()):
            x = x.split()[0] if x.split() else ""
            hit = _AVERAGE.get(x)
            if hit:
                params.setdefault(*hit)
            _say(notes, f"'not {m.group(1)}' became {hit[0]}: {hit[1]}." if hit else f"'not {m.group(1)}' was only left out. Say what it is instead, if it matters.", "info" if hit or x in _AVERAGE else "warning")
        return " , "

    text = _NOT.sub(isnt, text)
    return re.sub("\x01(\\d+)\x02", lambda m: keep[int(m.group(1))], text)


# ---------------------------------------------------------------- "her eyes are milky" -> "milky eyes"
_PART = r"(skin|hair|eyes|lips|nose|face|teeth|beard|moustache|mustache|eyebrows|brows|ears|cheeks|chin|jaw|hands|nails|shoulders|legs|arms|neck|lashes|cheekbones|build)"
_IS = re.compile(rf"(?i)\b(?:his|her|their|the|its|with|and|whose) ((?:[a-z-]+ ){{0,3}}?){_PART} (?:is|are|was|were|looks?) (?!not\b|on\b|in\b|tied\b|pinned\b|pulled\b|up\b|down\b|worn\b)([a-z][a-z' -]*?)(?=\s*(?:$|[,.;]|\band (?:hangs?|falls?|flows?|has|have|he|she|they|his|her|their|the|is|are|wears?)\b|\bbut\b|\bwith\b))")


def _turn_round(text):
    def f(m):
        adj, part, what = m.group(1), m.group(2), m.group(3)
        if len(what.split()) > 6:
            return m.group(0)
        whats = [x for x in re.split(r"\s+and\s+", what)]
        return ", " + " ".join([whats[0], adj.strip(), part]).replace("  ", " ") + "".join(f", {x} {part}" for x in whats[1:]) + " "

    return _IS.sub(f, text)


_FRAMES = re.compile(r"(?i)\b(?:and |, )?(?:hangs?|falls?|falling|hanging|flows?) (?:down )?(?:in(?:to)?|over|across|on|past|to|around) (?:his|her|their|the) (?:face|eyes|shoulders?|back|forehead)\b")


def _framed(text):
    m = _FRAMES.search(text)
    if not m:
        return text
    return text[:m.start()] + (" , hair in the face" if re.search(r"face|eyes|forehead", m.group(0)) and not re.search(r"(?i)\bfringe|bangs\b", text) else "") + text[m.end():]


# ---------------------------------------------------------------- where somebody comes from when nobody says it
_HINTS = (("european", r"golden (?:[a-z-]+ ){0,2}(?:hair|curls|locks|braids?|mane)|(?:very |deathly |ghostly )?pale(?! (?:blue|green|pink|yellow|gr[ae]y|gold|purple|violet|red|orange|brown|lilac))|fair[- ]skin(?:ned)?|fair skin|snow[- ]white skin|blonde?|ginger|red ?head(?:ed)?|auburn|strawberry|natural red|red[- ]hair(?:ed)?|(?:red|copper|flaming|fiery) (?:[a-z]+ ){0,2}(?:hair|braids?|curls|ponytail|bob|bun|locks|beard|updo|mane|plaits?|moustache)|freckle\w*|porcelain|rosy|(?:sun[- ]?)?tanned|sun[- ]?(?:burnt|burned|kissed)|(?:blue|green|gr[ae]y|hazel)[- ]eye[sd]?|knight|viking|celtic|victorian|edwardian|medieval|tudor|regency|1[5-8]\d\d(?:s|')?|highlander|gladiator"),
          ("african", r"afro|dread(?:lock)?s?|locs|cornrows|bantu|box braids|dark brown skin|ebony|very dark skin"), ("east asian", r"monolid|kimono|katana|hanbok|qipao|cheongsam|kitsune|samurai|ninja|geisha"), ("middle eastern", r"hijab|keffiyeh|kaftan|thobe|d?jinn|genie"), ("south asian", r"sari|bindi|kurta|turban"))
_WORLD = (("european", 34), ("african", 15), ("east asian", 15), ("latino", 13), ("south asian", 12), ("middle eastern", 11))


_WEST = (("european", 66), ("african american", 14), ("latino", 9), ("east asian", 5), ("south asian", 3), ("middle eastern", 3))  # people called Emma or Oliver


_TALES = (("european", 74), ("african", 9), ("east asian", 6), ("latino", 4), ("south asian", 4), ("middle eastern", 3))  # elves and dwarves come from northern tales
_OF_TALES = re.compile(r"\b(?:half-?)?(?:el(?:f|ves|ven)|dwar(?:f|ves|ven)|halflings?|hobbits?|gnomes?|fair(?:y|ies)|pixies?|necromancers?|warlocks?|wizards?|witch(?:es)?|sorcer(?:ers?|ess)|paladins?|druids?|bards?|vampires?|werewol(?:f|ves)|nymphs?|dryads?)\b")


def likely_origin(text, seed, name=None, west=False):
    """(ancestry, why) for a person whose words name none. An even mix of everybody would give all of them the same undecided face."""
    from . import lexicon as lx, origins

    from . import words

    first = [x for x in re.sub(r"[^a-z ]", "", str(name or "").lower()).split() if x not in words._TITLES and x not in ("sister", "brother", "father", "mother", "uncle", "aunt", "granny", "commander", "officer", "nurse", "agent")][:1]
    t = str(text).lower()
    m = re.search(r"\b((?:blue|green|gr[ae]y|hazel)[a-z, ]{0,14} eyes?)\b", t)
    if m:
        return "european", f"'{m.group(1)}'"
    for name, rx in _HINTS:
        m = re.search(rf"\b(?:{rx})\b", t)
        if m:
            return name, f"'{m.group(0)}'"
    n = (int(seed or 0) * 2654435761 >> 7) % 100
    west = west or bool(first) and first[0] in lx.NAMES[0] | lx.NAMES[1] or bool(origins.WEST.search(t))
    for name, share in _TALES if not west and _OF_TALES.search(t) else _WEST if west else _WORLD:
        if n < share:
            return name, "chance"
        n -= share
    return "european", "chance"


_BRACES = re.compile(r"(?i)\b(?:(?:dental|metal|tooth|teeth) )?braces\b(?! (?:on|over|and) (?:his |her )?(?:trousers|shirt))")


# ---------------------------------------------------------------- phrases with one certain meaning
_HUE = r"((?:(?:dark|light|bright|deep|pale|neon|pastel) )?(?:red|crimson|scarlet|blue|navy|green|yellow|orange|purple|violet|pink|white|black|gr[ae]y|silver|gold|golden|brown|burgundy|turquoise|teal))"
_LIFE = re.compile(r"\b(?:who |she |he |they |and |has |have |had )*(?:died|was born|was killed|was murdered|killed (?:herself|himself)|lives|lived|living(?! (?:statue|shadow|skeleton|tree|dead|corpse|armou?r|doll)s?\b)|grew up|works|worked|working|studies|studied|dreams|owns|runs)\b(?! (?:as|like)\b)[^,.;\n]*", re.I)


_SOCCER = re.compile(r"(?i)\b(?:shorts|football boots|cleats|goal(?:s|keeper|ie)?|strikers?|midfield\w*|winger|pitch|premier league|la liga|bundesliga|serie a|champions league|fifa|uefa|world cup|soccer|nigerian?|ghana(?:ian)?|senegal(?:ese)?|cameroon(?:ian)?|moroccan?|egyptian?|brazil(?:ian)?|argentin\w+|"
                     r"colombian?|mexican?|uruguay(?:an)?|chile(?:an)?|english|england|british|scottish|welsh|irish|german|french|spanish|italian|portuguese|dutch|belgian|swedish|danish|norwegian|polish|croatian|serbian|turkish|greek|russian|ukrainian|japanese|korean|iranian|saudi|australian)\b")
_GRIDIRON = re.compile(r"(?i)\b(?:american football|quarterback|line ?backer|touchdown|super ?bowl|nfl|shoulder pads|end zone|college football|helmet|gridiron|running back|wide receiver)\b")


def _is_garment(word):
    from . import words

    return word.lower() in ("uniform", "outfit", "costume", "armor", "armour", "suit", "livery") or bool(words._head_noun(words._norm(word))[1])


_LEVELS = (("chibi", 5, r"chibi|super[- ]deformed"), ("blocky", 5, r"blocky|voxel(?:i[sz]ed)?"), ("toy", 5, r"toy[- ]like|toy figure|(?:vinyl|plastic) toy"),
           ("", 5, r"(?:very |super |ultra |really )?low[- ]?poly(?:gon(?:al)?)?|cartoon(?:y|ish|[- ]style)?(?! (?:print|t-?shirt|shirt|tee|sweater|hoodie|socks|character))|(?:cartoon |toon )styled?|toon|styli[sz]ed|cel[- ]?shaded|(?:anime|manga|comic(?: book)?|pixar|disney|dreamworks|ghibli)[- ](?:styled?|like|look|inspired)"),
           ("", 4, r"(?:medium|mid|middle)[- ]?poly(?:gon)?"), ("", 0, r"semi[- ]?realistic|(?:cut ?scene|cinematic|film|movie|aaa|triple a)[- ](?:quality|grade|ready|level)|(?:hyper|photo|ultra|super)[- ]?real(?:istic|ism)?|game[- ]ready|cinematic"))


def _level(text, params, notes, quality=True):
    """"low poly chibi pirate": how it is built and drawn is chosen when somebody looks or exports, the design by low_poly.style"""
    said, tier = [], 0
    for style, n, rx in _LEVELS if quality else [x for x in _LEVELS if x[1]]:
        while m := re.search(rf"(?i)\b(?:{rx})\b(?:[- ](?:style|look|design))?", text):
            text = text[:m.start()] + " " + text[m.end():]
            tier = tier or n
            if n:
                said.append(m.group(0).strip())
            if style and "low_poly.style" not in params:
                params["low_poly.style"] = style
    if tier:
        notes.append({"level": "info", "param": "tier", "tier": tier, "message": f"'{' '.join(reversed(said))}' is a level, not a part of the person: everybody exists at all five. Look with tier={tier}, export with tiers=[{tier}]." + (" The controls low_poly.* (style, eye_size, head_size, outline ...) change the design." if tier == 5 else "")})
    return text


_GIANT = re.compile(r"(?i)\b(?:giant|gigantic|enormous|colossal|humongous|ginormous)\s+((?:[a-z'-]+\s+){0,3}?[a-z'-]+)(?=\s*(?:$|[,.;:!]|\b(?:and|with|on|in|over|under|who|that)\b))")
_BODY = frozenset("nose ears ear eyes eye mouth lips chin jaw forehead head belly stomach gut hands hand feet foot muscles arms legs shoulders chest hair bun afro mohawk ponytail braid braids beard moustache mustache eyebrows brows smile grin teeth nostrils cheeks neck".split())
_VERY = re.compile(r"(?i)\b(?:super|extremely|insanely|incredibly|ridiculously|unbelievably|extraordinarily|exceptionally|crazy|mega|ultra|uber|absurdly|really really|very very|remarkably)[- ](?=(?:tall|short|fat|thin|skinny|slim|muscular|strong|old|big|large|heavy|long|curly|buff|chubby|pale|dark|wide|narrow|hairy|handsome|beautiful|pretty|ugly|cute|small|lean|wrinkled|wrinkly|obese)\b)")


def _sizes(text):
    """"giant round glasses" are big glasses and no giant; "super tall" is very tall"""
    from . import words

    def big(m):
        n = words._norm(m.group(1))
        return ("huge " if n.split()[-1:] and n.split()[-1] in _BODY else "big " if words._head_noun(n)[1] else m.group(0)[:-len(m.group(1))]) + m.group(1)

    return _GIANT.sub(big, _VERY.sub("very ", text))


_MEANT = tuple((re.compile(a, re.I), b) for a, b in (
    (r"\b(?:white |a )?nurse'?s? cap\b", "white surgical cap"),
    (r"\b(?:pyjama|pajamas?|pj'?s)\b(?! (?:top|trousers|pants|bottoms?|shirt))", "pyjamas"),
    (r"\bknickerbockers?\b|\bplus[- ]fours\b|\bsmall ?clothes\b|\bknee[- ]breeches\b", "breeches"), (r"\b(?:short|knee[- ]length|knee) (?:trousers|pants)\b", "shorts"),
    (r"\b((?:[a-z]+[ -])*?)(?:hair|strands|wisps) (?:left )?(?:around|round|circling|framing|fringing) (?:an? |his |her |the )?(?:shiny |big |large )?bald (?:crown|head|patch|spot|top|pate|skull)\b", lambda m: re.sub(r"(?i)\b(?:long|short|thin|sparse)\b ?", "", m.group(1)) + "hair, balding"),
    (r"\bblu(?:e|ish)[- ](?:white|pale|gr[ae]y)(?:,? (?:and |but )?(?:almost |nearly |half )?(?:translucent|transparent|see[- ]through|cold|lifeless|dead|waxy))+ (skin|complexion)\b", r"bluish white \1")))


# ---------------------------------------------------------------- prose, as an AI or a novel writes it
_ONE = ("one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten", "eleven")
_TEN = ("twenty", "thirty", "forty", "fifty", "sixty", "seventy", "eighty", "ninety")
_NN = rf"(?:(?:{'|'.join(_TEN)})(?:[- ](?:{'|'.join(_ONE[:9])}))?|eighteen|nineteen|1[89]|[2-9]\d)"
_NO_UNIT = r"(?! ?(?:cm|kg|kilos?|%|percent|pounds?|lbs?|stones?|inch(?:es)?|feet|foot|ft|miles|hours?|minutes?|days?|weeks?|months?|years? (?:ago|of|later|in|at|as)|per ?cent|times|people|men|women|children|kids|heads|corners)\b)"


def _value(s):
    s = s.lower().replace("-", " ").split()
    return int(s[0]) if s[0].isdigit() else {"eighteen": 18, "nineteen": 19}.get(s[0]) or 10 * (_TEN.index(s[0]) + 2) + (_ONE.index(s[1]) + 1 if len(s) > 1 else 0)


def _metres(m):
    """"two metres tall", "one metre eighty tall" -> 200 cm, 180 cm"""
    s = (m.group(2) or "").lower().replace("-", " ").split()
    try:
        cm = 0 if not s else int(s[0]) * (10 if len(s[0]) == 1 else 1) if s[0].isdigit() else 10 * (_TEN.index(s[0]) + 2) + (_ONE.index(s[1]) + 1 if len(s) > 1 else 0) if s[0] in _TEN else {"ten": 10, "five": 5}[s[0]]
    except (ValueError, KeyError, IndexError):
        return m.group(0)
    return f"{(100 if m.group(1).lower() == 'one' else 200) + cm} cm"


def _feet(m):
    n = lambda s: 0 if not s else int(s) if s.isdigit() else _ONE.index(s.lower()) + 1
    return f"{n(m.group(1))}'{n(m.group(2))}\" tall"


_HUE_R = "(?:" + _HUE[1:]  # the same without a number
_ADJ_R = r"(?:(?:small|little|big|large|huge|long|silk|satin|velvet|lace|pretty|cute|thin|wide|single|fresh|wild|tropical) )*"
_AGED = lambda add=0: lambda m: f"{max(_value(m.group(1)) + add, 18)} years old"
_PROSE = tuple((re.compile(a, re.I), b) for a, b in (
    # sitting on the ground and with the elbows on the knees are poses of their own, whatever else the sentence says about the place
    (r"\b(?:sitting|seated|sits|sat)(?: down)?(?: with (?:his|her|their) legs crossed|,? cross[- ]?legged)? (?:on|in) the (?:ground|floor|grass|sand|carpet|rug|snow)(?:,? cross[- ]?legged|,? (?:with (?:his|her|their) )?legs crossed)?\b", lambda m: "who is cross-legged" if re.search("cross|legs", m.group(0), re.I) else m.group(0)),
    (r"\b(?:(?:sitting|seated|sits|sat)(?: down)?(?: (?:on|in) (?:a|an|the|his|her|their) (?:[a-z]+ )?[a-z]+)?,? (?:and )?(?:with )?(?:(?:his|her|their|both) )?(?:elbows|forearms|arms|hands) (?:resting |propped |leaning )?on (?:his|her|their) knees|(?:sitting (?:and )?)?leaning (?:forward )?(?:with (?:his|her|their) (?:elbows|forearms) )?on (?:his|her|their) knees)(?: (?:on|in) (?:a|an|the|his|her|their) (?:[a-z]+ )?(?:bench|chair|stool|sofa|couch|bed|step|steps|stairs|crate|box|log|rock))?\b", "sitting and leaning forward"),
    (r"\b((?:who|and|he|she|they),? )who is (?=cross-legged)", r"\1is "),
    (r"\b(scars?|holes?|patch(?:es)?|rips?|tears?|tattoos?|mud|dirt|dust|blood|scratch(?:es)?|scrapes?|bandages?|plasters?|bruises?|pads?|cuts?|stains?|hands) on (?:his|her|their|both|both his|both her) knees\b", r"\1 on the knees"),
    (r"\bhair (?:is|was) ((?:[a-z-]+,? ){0,2}[a-z-]+) and ((?:dark |light |bright |jet |snow )?[a-z-]+)(?=\s*(?:[.,;:]|$))", r"hair is \1 \2"),
    (rf"^\s*at (?:the age of )?({_NN}),", lambda m: _AGED()(m) + ","), (r"^\s*(?:meet|this is|introducing|here is|here comes|say hello to) (?=[A-Za-z])", ""),
    (rf"\b(?:he|she|they)(?: is| are|'s|\u2019s)(?: about| around| roughly| almost| only| just| already| still)* ({_NN})\b(?=\s*(?:$|[,.;:!?)]|(?:and|with|but|who|has|or)\b))", _AGED()),
    (rf"\b((?-i:(?!It\b|This\b|That\b|There\b|He\b|She\b|They\b|Age\b)[A-Z][a-z]+))(?: is| was|'s|\u2019s)(?: about| around| roughly| almost| only| just| already| still| now)* ({_NN})\b(?=\s*(?:$|[,.;:!?)]|(?:and|with|but|who|has|or)\b))", lambda m: f"{m.group(1)}, {_value(m.group(2))} years old"),
    (rf"^\s*((?-i:[A-Z])[\w' .-]{{1,30}}), ({_NN}): ", r"\1, \2, "),
    (r",? ?(?:\b(?:and|to|all|which|that) )*\b(?:complet(?:e|es|ing)|round(?:s|ing)? off|finish(?:es|ing)?(?: off)?) (?:the|his|her|their|this) (?:[a-z]+ )?(?:look|outfit|appearance|ensemble|picture|style)\b", ""),
    (r"\b(he|she|they|who|and|but) (?:always |often |usually |just )?(?:seems?|feels?|appears?)(?: to be)? (?=[a-z])", r"\1 looks "),
    (rf"\b(?:he |she |they |who )?(?:is |was |are )?now ({_NN})\b{_NO_UNIT}(?: years? old)?", _AGED()),
    (rf"\b(?:(?:he |she |they |who )?(?:has |have |had |is )?(?:just |only |recently |freshly |barely )?(?:turned|turning)) ({_NN})\b{_NO_UNIT}(?: years? old)?", _AGED()),
    (rf"\b(?:he |she |who )?(?:is |was )?(?:pushing|approaching|nearing|closing in on|just shy of|not quite|just under) ({_NN})\b{_NO_UNIT}(?: years? old)?", _AGED(-1)),
    (rf"\b(?:he |she |who )?(?:is |was )?(?:just |well |a little |slightly )?(?:past|on the wrong side of) ({_NN})\b{_NO_UNIT}(?: years? old)?", _AGED(2)),
    (rf"\b(?:he |she |who )?(?:is |was )?barely ({_NN})\b{_NO_UNIT}(?: years? old)?", _AGED()),
    (rf"\b({'|'.join(_TEN)}|[2-9]0)[- ]?something(?: years? old|[- ]year[- ]old)?\b", _AGED(5)),
    (r"\b([2-9]\d)[- ]?ish\b", _AGED()),
    (rf"\bof (?:about|around|roughly|maybe|perhaps|some) ({_NN})\b{_NO_UNIT}(?: years?\b(?: old| of age)?)?", _AGED()),
    (r"\b(?:well|deep|far) into (his|her|their) (?=(?:twen|thir|for|fif|six|seven|eigh|nine)t?ies\b)", r"in \1 late "),
    (r"\bin (his|her|their) early (?:to|or) (mid|late)\b", r"in \1 \2"), (r"\bin (?:his|her|their|the) prime(?: of life)?\b", "aged 34"),
    (r"\b(?:fresh|straight|just|right) out of (?:college|university|uni|art school|med(?:ical)? school|the academy)\b", "aged 23"),
    (r"\b(?:stands|standing|stood)(?: at)? (?=(?:about |around |almost |over |nearly |barely |roughly )?(?:\d|(?:four|five|six|seven)[- ](?:foot|feet|ft)))", ""), (r"\b(?:weighs|weighing)(?: in at| about| around| almost| over| nearly| roughly)* (?=\d)", ""), (r"\bbarely (?=1[45]\d ?cm)", ""),
    (rf"\b(four|five|six|seven)[- ](?:foot|feet|ft)[- ,]*(?:and )?({'|'.join(_ONE)}|1[01]|\d)\b(?:[- ]inch(?:es)?)?(?:[- ]tall)?", _feet),
    (r"\b(four|five|six|seven)[- ](?:foot|feet|ft)()[- ]tall\b", _feet),
    (r"\b(?:he |she |who )?(?:towers? |towering |looms? |looming )(?:over|above) (?:everybody|everyone|most|others|all|people|the others|other people|the rest|the crowd)(?: else| people| men| women)*\b", "very tall"),
    (r"\b(?:he |she |who )?(?:is |stands )?(?:a |half a |two )?heads? (shorter|smaller|taller) than (?:most|everybody|everyone|others?|average|all|the others?|the rest|the average)(?: else| people| other| men| man| women| woman| of them)*\b", lambda m: "tall" if m.group(1).lower() == "taller" else "short"),
    (r"\bbuilt like an? (?:tank|bull|ox|fridge|refrigerator|brick (?:wall|house)|truck|wardrobe|bear|mountain|gorilla|barn door)\b", "very muscular, broad shoulders"), (r"\b(?:rail|rake|reed|stick|pencil|whip|wafer)[- ]thin\b|\bthin as a (?:rail|rake|reed|stick|twig|pencil|beanpole)\b", "very skinny"),
    (r"\b(?:upper )?arms (?:like|as thick as|the size of) (?:an? )?(?:tree ?trunks?|trees|hams?|logs?|tree stumps?|pythons?|anacondas?|oak (?:trees?|branches|logs))\b", "muscular arms"), (r"\b(legs|thighs|calves) (?:like|as thick as|the size of) (?:tree ?trunks?|trees|hams|logs|oaks?|pillars)\b", r"thick \1"),
    (r"\b(hands|fists|feet) (?:like|as big as|the size of) (?:shovels|spades|hams|bear paws|paddles|dinner plates|plates|baseball gloves|boats|mallets|sledgehammers)\b", r"big \1"), (r"\blegs (?:that go on forever|for days)\b|\bendless legs\b", "long legs"),
    (r"\bhair,? (?:which |that )?(?:is |was |are |has been |hangs? |falls? )?(?:always |usually |often |loosely |tightly |neatly |hastily |carefully )*(?:tied|pulled|pinned|swept|gathered|twisted|put|worn|styled|done|piled|coiled|drawn|scraped)(?: up| back| high| together| tightly| loosely| neatly)* (?:in|into|to|as) (?=(?:an? |two |three )?(?:[a-z]+ ){0,2}(?:buns?|ponytails?|pony tails?|pigtails|braids?|plaits?|top ?knots?|knot|chignon|twist|updo|bob|dreadlocks|cornrows)\b)", "hair in "),
    (r"\bhair (?:which |that )?(?:is |was )?(?:neatly |carefully |sharply )?part(?:ed|ing) (?:on|at|to|down|in) (?:the |one |his |her )?(?:(?:left|right|far)[- ]?(?:hand )?)?(side|middle|cent(?:er|re))\b", lambda m: "hair, " + ("side part" if m.group(1).lower() == "side" else "middle part")),
    (r"\b(?:with |wearing |has )?(?:(?:the|his|her|their|its|a) )?hood(?: is| pulled| drawn| worn| put)?(?: up| over (?:his|her|their|the) (?:head|face|eyes)| low| down over (?:his|her|their|the) (?:face|eyes|brow))+\b", "with a hood"), (r"\bhood(?:s)? up\b", "with a hood"), (r"\bdemoness\b|\bshe[- ]?(?:devil|demon)\b", "demon woman"), (r"\bdragon demon\b", "demon with scaly skin"),
    (r"\brobots? repair ?(man|woman)\b", lambda m: f"{'male' if m.group(1).lower() == 'man' else 'female'} mechanic"), (r"\brobots? (?:repairer|mechanic|technician|repair (?:person|technician|worker))\b", "mechanic"),
    (r"\bex[- ]?con(?:vict)?\b", "tough person"), (r"\b(?:former|erstwhile|one[- ]time|ex)[- ](?=[a-z])", ""), (r"\ba (?:bear|mountain|bull|ox|giant|beast|tank|tree|mammoth) of a (man|woman|fellow|guy)\b", r"a huge muscular \1"),
    (r"\bsnake[- ]oil (?:salesman|seller|merchant)\b", "salesman"),
    (r"\bhalf[- ]([a-z]+(?: (?:american|african|asian|european))?),? (?:and |& |but )?half[- ]([a-z]+)\b", r"half \1 half \2"), (r"\bhenna(?:ed|[- ]dyed|[- ]colou?red|[- ]red)?(?= (?:[a-z-]+ ){0,2}hair\b)", "dark red"),
    (r"\b((?:[a-z]+[- ]){0,2}hair),? (?:is )?(?:dyed|colou?red|tinted|treated) (?:with|by) henna\b", r"dark red \1"), (r"\b(?:dark red|red|auburn|reddish) (dark red (?:[a-z]+[- ]){0,2}hair)\b", r"\1"),
    (r"\b(?:drawn|painted|pencill?ed)[- ](?:on|in) (?=(?:thin |arched |dark |black )*(?:eye)?brows\b)", ""), (r"\b(?:(?:heavily|thickly|white) )?powdered (?:white )?(?=(?:face|cheeks)\b)", "pale "),
    (r"\beyes,? (?:which are |that are )?set (?=(?:very |too |rather |quite )?(?:close|wide|far|deep)\b)", "eyes "),
    (r"\b(?:only |just )?(?:a )?(?:few|couple of|some|handful of)(?: (?:last|remaining|thin|stray|lonely|sparse))* (?:wisps|tufts|threads)(?: of)? (?=(?:[a-z-]+ ){0,2}hair\b)", "balding "),
    (r"\bhair (?:peeking |sticking |poking |spilling |tucked |hidden |half-hidden )?(?:out )?(?:from )?(?:under|beneath|below|underneath) (?=(?:an?|his|her|the|their) (?:[a-z-]+ ){0,3}(?:hat|cap|beanie|helmet|hood|bonnet|headscarf|scarf|bandana|turban|crown|veil|beret)\b)", "hair, wearing "),
    (r"\b(?:short|cropped|close[- ]cropped|very short) natural hair\b", "short natural afro hair"), (r"\b(?:closely|close|tightly|tight)[- ]cropped (?=(?:[\w-]+ ){0,3}(?:hair|afro|curls))", "very short cropped "), (r"\b(?:an? |some )?(?:smudges?|smears?|streaks?|traces?|spots?|stains?|dabs?) of (grease|oil|soot|dirt|mud|ash|coal|engine oil|motor oil) (?=(?:on|across|over) )", r"\1 "),
    (r"\b(?:grease|oil|engine oil|motor oil|soot|coal|coal dust|ash) (?:on|across|over|all over) (?:his|her|the|their) (?:face|cheeks?|nose|forehead|chin|hands?|arms?|forearms?|fingers|skin)(?: and (?:hands?|arms?|forearms?|face|cheeks?|clothes))?\b", "sooty skin"),
    (r"(?<=[a-z]) (?:with|and) (?:an? |his |her )?((?:[a-z]+ )?(?:tool|gun|utility|duty|sword|weapon|ammo|cartridge|western) belt)\b", r", \1"),
    (r"\bcomb[- ]?overs?\b(?! hair)", "combover hair"), (r"\b(one|two) met(?:er|re)s?(?: (?:and )?([a-z]+(?:[- ][a-z]+)?|\d{1,2})(?= tall\b))?(?= (?:tall|high)\b|\s*[,.;]|\s*$)", lambda m: _metres(m)),
    (r"\b(in|from|of|during) the (early |mid |late |early-|mid-|late-)?([2-9])0'?s\b", r"\1 the \g<2>19\g<3>0s"), (r"\b(?:an? )?(?:walking (?:stick|cane|frame)|crutch(?:es)?|zimmer frame)\b", "a cane"),
    (r"\b((?:piercing|very|striking|bright|clear) )?(?:light|pale) eyes\b", r"\1pale blue eyes"), (r"\bhappi (?:coat|jacket)\b|\bhanten\b", "haori"), (r"\bon the run\b", ""), (r"\bsun(?:burnt|burned) (?=(?:neck|nose|shoulders|arms|forearms|cheeks|back|ears)\b)", "sunburnt skin "),
    (r"\b(?:glowing |cybernetic |neural |metal |visible |small |blue |red |green )*(?:implants?|neural ports?|cyber(?:netic)? plates?)(?: (?:on|in|at|along|over|around|behind) (?:his|her|the|their|one|both) (?:left |right )?(?:temples?|head|skull|face|neck|cheeks?|ears?|forehead))?\b(?! (?:arm|leg|hand|eye))", "glowing blue circuits on the face"), (r"\bsun[- ]?(?:browned|bronzed|burnished|baked)\b", "tanned"),
    (r"\b(?:(checked|checkered|plaid|flannel|lumberjack|denim|striped) )?shirt (?:worn |left )?(?:open|unbuttoned) over (?:an? |his |her )?((?:white|gr[ae]y|black|dirty|plain) )?(?:vest|undershirt|singlet)\b", lambda m: f"{'denim jacket' if m.group(1) == 'denim' else (m.group(1) or 'plaid') + ' flannel shirt'}, {m.group(2) or 'white '}tank top"),
    (r"\b(?:(?:left|right|one|an?|his|her) )?(?:swollen|puffy)(?:[- ]shut)? ((?:left |right )?)eye\b(?!s)", r"black \1eye"), (r"\bwarts?\b", "mole"),
    (r"\bbare arms\b(?! (?:crossed|folded))", "sleeveless top"),
    (r"\b(flour|chalk|sawdust|plaster|powdered sugar|paint|clay) (?:on|across|over|all over) (?:his|her|their|the) (apron|overalls|smock|coveralls|dungarees)\b(?! and)", r"\2, covered in \1"),
    (r"\b(flour|chalk|sawdust|plaster|powdered sugar) (?:on|across|over|all over) (?:his|her|their|the) (?:face|hands|arms|cheeks?|nose|forehead|apron|clothes)(?: and (?:his |her )?(?:face|hands|arms|apron|clothes))?\b", r"covered in \1"),
    (r"\b(sunglasses|glasses|goggles|shades) (?:pushed |pulled |propped |perched |worn |resting |sitting )?(?:up )?(?:on|onto|in|over) (?:top of )?(?:his|her|the|their) (?:head|hair|forehead)\b", r"\1"),
    (r"\b(?:half|one side|the side|a side|one half|part)(?: of)?(?: (?:his|her|the|their))? (?:head|hair|skull) (?:is |was )?(?:shaved|shaven|buzzed)\b|\bhalf[- ]shaved head\b|\bhead half[- ]shaved\b", "side shaved hair"),
    (r"\bhair (?:is )?(?:falling|slipping|coming|spilling) (?:out of|from|loose from) (?:his|her|a|the|their) ((?:[a-z]+ )?(?:bun|braid|ponytail|chignon|updo|plait))\b", r"messy \1"), (r"\bhair (?:is )?(?:coming|falling) (?:undone|loose|down|apart)\b", "messy hair"),
    (r"\b(baker|pastry chef|chef|cook)\b([^.;]*?), (?:a |his |her )?(?:tall |big |white |puffy )+hat\b", r"\1\2, chef hat"), (r"\b(?:teenage|teen)[- ]looking\b", "youthful"), (r"\bbobbed ((?:[a-z]+ )*)hair\b", r"\1bob hair"),
    (r"\b((?:[a-z]+ ){0,2}(?:cap|hat|beanie|helmet|jacket|coat|shirt|t-?shirt|sweater|hoodie|trousers|pants|jeans|suit|uniform|dress|boots|shoes|clothes)) (?:that (?:is|are) |which (?:is|are) )?(?:(?:several|two|three|a few) sizes |much |far |way )?too (?:big|large|loose|wide|long)(?: for (?:him|her|them|his size))?\b", r"oversized \1"),
    (r"\b((?:blue|black|red|white|green) )?woad(?: (?:paint|markings|stripes|patterns|tattoos))?(?: on (?:(?:his|her|the|their) )?(?:face|body|skin|arms|cheeks))?\b", lambda m: f"{m.group(1) or 'blue '}war paint"), (r"\b(?:night|day|late|early)[- ]shift (?=[a-z])", ""), (r"\bwaxed (?=(?:[a-z]+ )?m(?:o)?ustache\b)", "handlebar "),
    (r"\bafro[- ](caribbean|american)\b", lambda m: "african american" if m.group(1).lower() == "american" else "caribbean"), (r"\bafro[- ](latin[oax]?|brazilian|cuban|colombian|dominican|mexican|peruvian|venezuelan)\b", lambda m: "black " + ("latino" if m.group(1).lower() in ("latin", "latinx") else m.group(1))), (r"(?-i:\bRoma\b)(?= [a-z])", "Romani"), (r"\bsami (?=(?:reindeer|herder|hunter|woman|man|girl|people|shaman|fisher|joik|person)\w*\b)", "sami, "),
    (r"^(\s*(?:an?|the|one|two|my) (?:(?!hair|with|has|have)[a-z-]+ ){0,3})pix(?:ie|y)(?:es)?\b(?![- ]?(?:cut|crop|hair\w*|bob|style|fringe|bangs|do\b))", r"\1fairy"), (r"^\s*pixie(?=\s*(?:$|,|\bwith (?!an? pixie)))", "fairy"),
    (r"\b(?:the |a |an |his |her )?(?:powdered|judge'?s|barrister'?s|court|periwig|full[- ]bottomed) (?:white )?wig\b|\bperiwig\b", "white curly hair"), (r"\b(?:(?:wearing|wears|in|with) )(?:an? )?((?:(?!(?:an?|the|with|wearing|in|and|his|her)\b)[a-z-]+ ){1,3})wig\b", r"with \1hair"), (r"\b((?:(?!(?:an?|the|with|wearing|in|and|his|her)\b)[a-z-]+ ){1,3})wig\b", r"\1hair"), (r",? ?\b(?:wearing |wears |in |with )(?:an? )?wig\b", ""),
    (r"\b((?!has|had|is|was|have|are)[a-z]+) (?:gone|turned|went) (?:bad|wrong|evil|rogue|sinister|to the dark side)\b", r"evil \1"), (r"\b((?!has|had|is|was|have|are)[a-z]+) (?:gone|turned|went) (?:mad|crazy|insane|nuts)\b", r"crazy \1"),
    (r"\b((?:(?!(?:an?|the|his|her|in|and|with|wearing)\b)[a-z-]+ ){0,2}?)(?:overalls|coveralls?|jumpsuit|boiler ?suit|flight ?suit|racing suit|dungarees)(?: worn| half)?,? (?:tied|knotted|rolled(?: down)?|pulled down|folded down|down|open)(?: and tied)? (?:around|at|to|over|about) (?:the|his|her|their) (?:waist|hips)\b", r"\1cargo trousers"), (r"\b(?:sweater|jumper|hoodie|jacket|flannel|shirt|plaid shirt|flannel shirt|cardigan|sweatshirt) (?:tied|knotted) (?:around|about) (?:the|his|her|their) (?:waist|hips|shoulders)\b", ""),
    (r"\b((?:[a-z]+ ){0,2})beard,?(?: (?:that|which))?(?: (?:hangs?|falls?|reach(?:es|ing)?|hanging|falling|flow(?:s|ing)|goes|going))?(?: down| all the way)?(?: down)? (?:to|over|past|on) (?:his|the|her) (chest|breast|belly|waist|belt|stomach|navel|knees|feet)\b", lambda m: f"{'long' if m.group(2).lower() in ('chest', 'breast') else 'very long wizard'} {re.sub(r'(?i)long |big ', '', m.group(1))}beard"),
    (r"\b(?:tiny|petite) (?=(?:and|but|yet) [a-z])|(?:^|(?<=[,;.] ))(?:tiny|very small|minuscule)(?=\s*(?:[,;.]|$))", "very short "), (r"\b(?:little|small|short) (?=(?:and|but|yet) (?:very )?(?:strong|muscular|tough|wiry|fierce|fat|round|chubby|old|frail|thin|slim|skinny|quick|fast|agile|fit|athletic|plump|stocky|sturdy|feisty|cute|delicate|lean)\b)|(?:^|(?<=[,;.] ))small(?=\s*(?:[,;.]|$))", "short "),
    (r"\b(?:(?:in|wearing) )?(?:an? |his |her |their )?((?:(?:dark|light|plain|simple|neat|crisp|clean|blue|navy|gr[ae]y|black|white|brown|green|khaki|beige|tan|red|olive|orange|yellow|purple|silver) )+)uniform\b(?! (?:of|trousers|jacket|shirt|dress|hat|cap))(?:,? (?:with|and) (?:an? |his |her )?(?:(?:gold|silver|shiny|metal|name) )?(?:badges?|name ?tags?|patch(?:es)?))?", lambda m: m.group(0) if _job(m.string) else f"wearing {m.group(1)}security guard uniform"),
    (r"\b(afro|dreadlocks|locs|braids|cornrows|mohawk|buzz ?cut|crew ?cut|twists|bantu knots)(?: hair)? with (?:an? )?(?:side |middle |cent(?:er|re) |shaved[- ]in )?part(?:ing)?\b", r"\1"),
    (r"\b((?:very )?(?:huge|big|large|enormous|giant|small|tiny|little|long|broad|wide|massive|pointed|pointy|hairy|strong|muscular|slender|delicate)) (nose|ears|eyes|hands|feet|lips|mouth|chin|arms|legs|shoulders|teeth|fingers)(?:,| and| &) (nose|ears|eyes|hands|feet|lips|mouth|chin|arms|legs|shoulders|teeth|fingers)\b(?! (?:hair|paint|ring|of))", r"\1 \2, \1 \3"),
    (r"\b(tattoos? on (?:(?:his|her|their|the|one|both) )?(?:left |right )?[a-z]+) and (?:an? )?((?!tattoo)[a-z]+(?: [a-z]+)?) on (?=(?:his|her|their|the|one|both) (?:left |right )?(?:arm|forearm|neck|chest|back|hand|hands|elbow|leg|shoulder|face|cheek|calf|thigh|wrist|ankle|knuckles|fingers|throat)s?\b)", r"\1, \2 tattoo on "),
    (r",?\s*\b(?:but |and |yet )?(?:(?:he|she|they) )?(?:with |has |have |having |carries |carry )?(?:centuries|ages|millennia|(?:an )?eternity|(?:hundreds|thousands) of years|a thousand years|generations|decades|a lifetime|lifetimes)(?: of [a-z]+)? in (?:his|her|their|its|the) (?:eyes|gaze|look)\b", ", thoughtful look"),
    (r"\bdark (?:circles|rings|shadows) (?:under|beneath|below|around) (?:them|it|those)\b", "dark circles under the eyes"),
    (r"\b(?:no|without|shave(?: off)?(?: the| his)?|remove(?: the| his)?) side ?(?:burns|whiskers|boards)\b", "shaved sideburns"),
    (rf"\b(?:with |has |wears |wearing )?((?:an? |some |the )?{_ADJ_R}(?:{_HUE_R} )?{_ADJ_R})(?:hair )?(?:ribbons?|bows?) (?:tied )?(?:in|on|through|around|into) (?:her|his|their|the) ((?:[a-z-]+ ){{0,3}}?)hair\b", lambda m: f"with {m.group(2)}hair, {m.group(1) or 'a '}hairribbon" if m.group(2).strip() else f"{m.group(1) or 'a '}hairribbon"),
    (rf"\b(ponytail|pigtails|braids?|plaits?|bun|hair|bunches|topknot)(?: that (?:is|are))? (?:tied|held|fixed|fastened|bound|gathered)?(?: up| back| together)*(?:,? ?(?:with|by|in|and)) ((?:an? |the )?{_ADJ_R}(?:{_HUE_R} )?{_ADJ_R})(?:hair )?(?:ribbons?|bows?|scrunchies?|hair ties?)\b", r"\1, \2hairribbon"),
    (rf"\b(?:with |has |wears |wearing )?((?:an? |the |one )?{_ADJ_R}(?:{_HUE_R} )?{_ADJ_R})(?:flower|rose|hibiscus|lily|daisy|orchid|blossom|sunflower|poppy|camellia)(?: tucked| stuck| worn)? (?:in|behind|over|into) (?:her|his|their|the|one) (?:left |right )?((?:[a-z-]+ ){{0,3}}?)(hair|ears?)\b", lambda m: (f"with {m.group(2)}hair, " if m.group(2).strip() and m.group(3) == "hair" else "") + f"{m.group(1) or 'a '}hairflower"),
    (rf"\b(?:with |has |wears |wearing )?(?:some |many |a few )?((?:{_HUE_R} )?)(?:flowers|roses|daisies|blossoms|wild ?flowers) (?:woven |braided |tucked )?(?:in|into|through) (?:her|his|their|the) ((?:[a-z-]+ ){{0,3}}?)hair\b", lambda m: (f"with {m.group(2)}hair, " if m.group(2).strip() else "") + f"a {m.group(1)}flowercrown"),
    (r"\b(?:flower|floral|daisy|rose)[- ](?:crown|wreath|garland|circlet|headband|tiara)\b|\b(?:crown|wreath|garland|circlet) of (?:(?:wild ?)?flowers|roses|daisies|blossoms)\b", "flowercrown"),
    (r"\bhair (?:ribbon|bow)\b", "hairribbon"), (r"\bhair flower\b", "hairflower"), (r"(?<!shield )(?<!shield-)(?<!temple )(?<!iron )\b(?:(fair) )?maiden\b(?! name)", "young woman"),
    (r"\b(?:an? |one )?hundred(?:(?:[- ]and)?[- ][a-z]+(?:-[a-z]+)?)?[- ]years?[- ]olds?\b", "95 years old"),
    (r"\b(?:scraped|grazed|skinned|scabbed|scabby|scuffed|bruised|bloody)(?: up)? (?:elbows?|knees?|shins?|forearms?)(?:(?:,| and|, and) (?:elbows?|knees?|shins?|forearms?|legs|arms|hands?|knuckles))*|\b(?:scrapes|grazes|scabs|scratches|bruises|cuts) on (?:(?:both|the|his|her|their) )*(?:elbows?|knees?|shins?|forearms?|arms?|legs?)(?: and (?:the |his |her |their )?(?:elbows?|knees?|shins?|arms?|legs?))?", "bruises on the body"),
    (r"\b(?:fresh |deep |small |some |a few |thin |bloody )*(?:scratch(?:es)?|cuts?|scrapes?|graz(?:e|es)|gash(?:es)?) (?:on|across|over|along) (?:the |his |her |their |one |both )*(?:left |right )?(cheeks?|forehead|brow|eyebrow|nose|chin|jaw|lip|face)\b", lambda m: f"fresh scar on the {m.group(1).rstrip('s') if m.group(1).lower() != 'face' else 'cheek'}"),
    (r"(?<!long )(?<!short )(?<!shaved )(?<!shaven )(?<!trimmed )(?<!neat )(?<!full )(?<!thick )(?<!bushy )(?<!big )(?<!huge )(?<!large )(?<!grey )(?<!gray )(?<!white )(?<!impressive )(?<!magnificent )(?<!wild )(?<!heavy )(?<!curly )(?<!red )(?<!ginger )(?<!black )(?<!brown )(?<!blond )(?<!dark )(?<!wide )(?<!cropped )(?<!high )(?<!normal )\bside ?(?:burns|whiskers|boards)\b(?! beard| \d|:)", "full sideburns"),
    (r"\b(?:(?:bushy|thick|big|huge|large|impressive|magnificent|wild|heavy|curly|gr[ae]y|white|red|ginger|black|brown|blond|dark) )+side ?(?:burns|whiskers|boards)\b(?! beard)", lambda m: " ".join(w for w in m.group(0).lower().split()[:-1] if w in ("grey", "gray", "white", "red", "ginger", "black", "brown", "blond", "dark")) + " mutton chops beard"), (r"\bmutton ?chops?(?: (?:side ?burns|side ?whiskers|whiskers))?\b(?! beard)", "mutton chops beard"),
    (r"\b(?:(?:some|several|many|two|three|four|a pair of|small|sharp|steel|silver|throwing) )*(?:knives|daggers|dirks|shurikens|throwing stars|grenades) (?:on|in|at|along|around|tucked (?:in|into|under)|hanging from|strapped to) (?:his|her|their|the|a) (?:leather )?belt\b", "leather belt"),
    (r"\b(?:his |her |their |the )?(?:hair |head )?(?:is )?(?:buzzed|clipped|cropped|shorn|shaved) (?:(?:off|short|close) )?(?:on|at) (?:only )?(?:one|the left|the right) side\b(?:(?:,)? (?:and |but )?(?:left )?long(?:er)? on the other(?: side)?)?", "half shaved hair"),
    (r"\b(?:(?:seamless|smooth|glossy|shiny|matte|polished|clean|flawless) )*(?:(white|black|gr[ae]y|silver|cream|ivory|pink|blue|red|green|yellow|orange|gold|golden|beige) )?(?:plastic|polymer|silicone|porcelain|ceramic|synthetic|composite) (?:skin(?: (?:panels|plates))?|body panels|body|casing|exterior|panels|plates)\b(?! (?:mask|doll))", lambda m: m.group(0) if re.search(r"(?i)porcelain skin$", m.group(0)) and not re.search(r"(?i)robot|android|gynoid|cyborg|synthetic|doll|automaton|machine", m.string) else f"{ {'white': '#f1f2f2', 'cream': '#efe6d2', 'ivory': '#efe9da', 'black': '#1b1c1e'}.get((m.group(1) or 'white').lower(), m.group(1))} skin"),
    (r"\b(?:american )?football player\b", lambda m: "soccer player" if _SOCCER.search(m.string) and not _GRIDIRON.search(m.string) else m.group(0)),
    (r"\b(quiver(?: (?:of|with|full of) arrows)?|back ?pack|rucksack|satchel|cape|cloak)(?: and (?:an? )?(bow|sword))? (?:slung |worn |strapped |hanging |hung )?(?:on|over|across|around|down) (?:his|her|the|their|one) (?:back|shoulders?)\b", lambda m: m.group(1) + (f" and {m.group(2)}" if m.group(2) else "")),
    (r"\b([a-z]+) with (?:an? |some |fine |thin |broad |ornate |rich )*" + _HUE + r" (?:trim(?:s|mings?)?|piping|accents?|details?|detailing|edges|edging|highlights|embroidery|epaulett?es|braid(?:ing)?|embellishments?|ornaments?)\b", lambda m: f"{m.group(2)}-trimmed {m.group(1)}" if _is_garment(m.group(1)) else m.group(0)),
    (r"\b(wiry|sinewy|stringy|thin|skinny|frail|stout|round|chubby|fat|plump|portly|tubby|stocky|muscular|strong|tough|slim|slender|bent|stooped|wizened|bony|scrawny) (little|small|tiny|short) (?=(?:old |bald |grey |bearded |wrinkled )*(?:man|woman|fellow|lady|guy|gentleman|person|chap|bloke|monk|priest|sailor|farmer|thief)\b)", r"\2 \1 "),
    (r"\b(?:the |a )?wolf of wall street(?: type| guy| style)?\b", "rich stockbroker"), (r"\bteam captain\b|\bcaptain of (?:the|a|his|her|their) (?:national |local )?(?:football|soccer) team\b", "football player"), (r"\b(?:as )?(?:broad|round|wide|big) as a (?:barrel|barn door|house|wardrobe)\b|\bbuilt like a (?:barrel|barn door|wardrobe|brick wall|brick house|tank|bull|ox)\b", "stocky"),
    (r"\bshort (?=(?:[a-z]+ )?(?:brown|black|gr[ae]y|white|blue|navy|green|red|beige|khaki|tan|cream|leather|denim|linen|tweed|striped|checked) (?:trousers|pants)\b)((?:[a-z]+ )*?)(?:trousers|pants)\b", r"\1shorts"), (r"\bmaid(?:'s)? (?:dress|costume|clothes)\b", "maid uniform"),
    (r"\bmud[- ](?:caked|encrusted|crusted|splattered|spattered|stained|smeared|covered|splashed|streaked)\b", "muddy"), (r"\b(?:very )?tiny (?=(?:old |wiry |thin |bald |fat |round |gr[ae]y |stooped |bent |frail |skinny )*(?:man|woman|fellow|lady|guy|gentleman|person|chap|bloke)\b)", "very short "),
    (r"\b(?:little|small|diminutive|undersized|slight) (?=(?:old |wiry |thin |bald |fat |round |gr[ae]y |stooped |bent |frail |skinny |bearded |stout |plump |chubby |sinewy |stringy |muscular |portly |tubby |stocky |strong |tough |slim |slender |wizened |bony |scrawny |wrinkled )*(?:man|woman|fellow|lady|guy|gentleman|person|chap|bloke)\b)", "short "),
    (r"\bhigh[- ]neck(?:ed)? (?:top|sweater|jumper|pullover|shirt)\b", "turtleneck"), (r"\b(?:pig|sheep|cattle|chicken|cow|goat|dairy|poultry|mushroom|potato|corn|wheat|cotton|sugar|vegetable|fruit|apple|turkey|egg) farmer\b", "farmer"),
    (r"\b(bat|bird|angel|butterfly|dragon|raven|insect|fairy|feather|leather)[- ]winged (demon|devil|angel|man|woman|person|girl|boy|elf|fairy|creature|warrior|knight|vampire|orc|goblin)\b", r"\2 with \1 wings"), (r"\b(?:plague|infected|rotting) (?=zombies?\b|ghouls?\b)", ""), (r"\bhooded ((?:[a-z-]+ ){0,2}(?:cloak|cape|coat|poncho|mantle))\b", r"\1 with a hood"), (r"\bon (?:his|her|their) graduation(?: day)?\b", "in a graduation gown"), (r"\bcorset(?= (?:worn |tied |laced )?over\b)", "waist corset"),
    (r"\ba (?:shock|head|crop|crown) of (?=(?:[a-z-]+ ){0,3}hair\b)", ""), (r"\ba mop of (?=(?:[a-z-]+ ){0,3}hair\b)", "messy "), (r"\ba mane of (?=(?:[a-z-]+ ){0,3}hair\b)", "voluminous "), (r"\b(?:sharp|sleek|neat|severe|strict|smart|swingy) (?=(?:[a-z-]+ )?bob\b)", ""),
    (r"\b(?:grease|oil|coffee|food|wine|ketchup|sauce|gravy|tea|beer|flour|sweat|nicotine|soup|egg|mustard|ink)[- ](?:stained|spotted|splattered|spattered|smeared|streaked|splashed)\b", "stained"), (r"\b(?:dirt|dust|soot|coal|ash|grime|smoke)[- ](?:stained|spotted|splattered|spattered|smeared|streaked|covered|caked|encrusted)\b", "dirty"),
    (r"\b(?:greasy|oily|oil-smeared|sooty)(?= (?:[a-z-]+ ){0,3}(?:overalls?|boiler ?suits?|coveralls?|jumpsuits?|aprons?|shirts?|t-?shirts?|jackets?|trousers|pants|jeans|gloves|clothes|uniform|coat|cap|boots|vest|tank top|hoodie|rag)\b)", "dirty"),
    (r"\b(?:thick|heavy|bold|chunky|big|dark)[- ](?:(black|brown|red|blue|white|green|gr[ae]y|gold|silver)[- ])?(?:rimmed|framed) (?=(?:reading |square |round )?(?:glasses|spectacles|specs)\b)", lambda m: f"classic {m.group(1) or 'black'} "),
    (r"\bglasses with (?:a )?(?:thick|heavy|bold|chunky|big)(?: (black|brown|red|blue|white|green|gr[ae]y|gold|silver))? (?:frames?|rims?)\b", lambda m: f"classic {m.group(1) or 'black'} glasses"),
    (r"\b(?:(?:he|she|they|who) )?(?:looks? |looking )?(?:like |as if |as though |that )?(?:he |she |they )?(?:has|have|had)(?:n't|n\u2019t| not|nt|n t) (?:slept|had (?:any |much |enough )?sleep)(?: (?:properly|well|much|at all))?(?: (?:in|for) (?:(?:a|an|several|many|two|three|some|few) )*(?:days|weeks|nights|years|months|week|month|while|long time))?\b", "exhausted, dark circles under the eyes"),
    (r"\b(?:(?:he|she|they|who) )?(?:looks? |looking )?(?:like |as if |as though |that )?(?:he |she |they )?(?:has|have|had)(?:n't|n\u2019t| not|nt|n t) eaten(?: (?:properly|well|much|at all))?(?: (?:in|for) (?:(?:a|an|several|many|two|three|some|few) )*(?:days|weeks|years|months|week|month|while|long time))?\b", "gaunt"),
    (r"\b(?:(?:heavy|sagging|drooping|big|thick|soft) )*jowls\b", "saggy cheeks"), (r"\bears (?:that |which )?(?:stick|sticking|stand|standing|poke|poking)s? out\b", "protruding ears"), (r"\b(?:bad|poor|terrible|slumped|slouching|stooped) posture\b|\bslouch(?:ing|ed)\b(?! (?:hat|beanie|socks|boots))", "hunched back"),
    (r"\b(clothes|clothing|outfit|suit|shirt|jacket|coat|sweater|t-?shirt|trousers|pants|jeans|uniform|hoodie) (?:that (?:is|are) |which (?:is|are) |is |are )?(?:(?:a|one|two|three|several|a few|\d) sizes? )?too (big|large|wide|loose|small|tight|short)(?: (?:for|on) (?:him|her|them))?\b", lambda m: ("tight " if m.group(2).lower() in ("small", "tight", "short") else "baggy ") + m.group(1)),
    (r"\b(his|her|their|the) ((?:(?!(?:and|but|with|who|that|which|is|are)\b)[a-z-]+ ){0,3}[a-z-]+) (?:is|are) (?:all |completely |badly |slightly |very |always )?(torn|dirty|stained|bloody|wet|soaked|ripped|ragged|tattered|muddy|dusty|burnt|filthy|wrinkled|creased|untucked|messy|greasy)\b(?!,? (?:and|but)\b)", r"\1 \3 \2"),
    (r"\b(?:(?:an? |the )?((?:midnight |dark |light |deep |royal |pale )?(?:black|white|ivory|cream|blue|navy|burgundy|red|crimson|wine|green|emerald|purple|gold|silver|pink|gr[ae]y|velvet))[ ,]+)?(?:(?:classic|sharp|elegant|fitted|slim|tailored|perfect) )*(?:tuxedo|tux|dinner (?:jacket|suit)|smoking)\b(?! (?:shirt|trousers|pants|jacket|jackets))", lambda m: _tuxedo(m)), (r"\bthick, (?=(?:[a-z-]+ ){0,2}(?:hair|beard|eyebrows|brows|lashes|eyelashes|curls)\b)", "thick "),
    (r"(?:(?<=^)|(?<=[,;.] )|(?<=[,;.]))((?:(?:very )?(?:dark|light|ash|strawberry|platinum|dirty|golden|sandy|honey|pale|bright|warm|cool) )+(?:blonde?|brunette|redhead|ginger))(?=\s*(?:$|[,;.]))", r"\1 hair"),  # "a woman, 30, dark blond, blue eyes"
    (r",? ?\bin (?:his |her |their )?full (?:combat |battle |work |working )?(?:gear|kit|equipment|costume|regalia|attire|outfit|dress uniform|uniform)\b", lambda m: "" if _job(m.string) else m.group(0)),
    (r"\bheavily (?=pregnant)", ""), (r"\b(?:wide|broad) (?=toothy )", ""), (r"\balmost (?=(?:white|gr[ae]y|black|blue|transparent|translucent|colou?rless)\b)", ""), (r"\bmissing front (?=t(?:oo|ee)th\b)", "missing "), (r"\bbraces on (?:his|her|the|their) teeth\b", "braces"),
    (r"\b(?:a (?:string|strand|row) of )?pearls\b(?! (?:necklace|earrings|on|in))", "pearl necklace"), (r"\bdirt under (?:his|her|the|their) (?:finger ?)?nails\b", "dirty fingernails"), (r"\b(?:bandanna|bandana|kerchief|neckerchief|scarf|shawl) (?:tied |knotted |slung |wrapped |worn )?(?:around|round|about) (?:his|her|the|their) neck\b|\b(?:neckerchief|neck bandana|neckcloth)\b", "neck scarf"),
    (r"\b(?:all |completely |entirely |only |(?:he|she) wears |wearing |wears |in )*(black|white|gr[ae]y|red|blue|green|brown|beige|pink|purple) (?:clothes|clothing|garments|attire)\b(?! (?:with|and) [a-z]+ (?:stripes|dots))", r"dressed all in \1"), (r"\beverything (?:is |he wears is |she wears is )?(?:in )?(?=(?:black|white|gr[ae]y|red|blue|green|brown|beige|pink|purple)\b)", "dressed all in "),
    (r"\b(?:huge|massive|enormous|giant|gigantic|large|wide|broad|mighty|impressive) (?=(?:[a-z-]+ ){0,2}beard\b)", "big "), (r"\btowering\b(?! (?:over|above))", "very tall"), (r"\b(?:liver|age)[- ]spotted\b", "liver spots on the"), (r"\bsleep[- ]deprived\b", "exhausted, dark circles under the eyes,"),
    (r"\b(he|she|they|who|and) (?:always |often |usually |just )?(smiles|grins|frowns|scowls|laughs|cries|weeps|sobs|pouts|smirks|sneers|snarls|screams)\b(?: (?:warmly|kindly|softly|gently|politely|sadly|bitterly|slightly|brightly|broadly|quietly|loudly|nervously|shyly))?", lambda m: f"{m.group(1)} is " + {"smiles": "smiling", "grins": "grinning", "frowns": "frowning", "scowls": "scowling", "laughs": "laughing", "cries": "crying", "weeps": "crying", "sobs": "crying", "pouts": "pouting", "smirks": "smirking", "sneers": "sneering", "snarls": "snarling", "screams": "screaming"}[m.group(2).lower()]),
    (r"\b(?:standing |waiting |lurking |sitting |staring |stands |waits |sits )?(?:quietly |alone |motionless )?at the (?:far |other |very )?end of (?:the|a) (?:[a-z]+ )?(?:corridor|hallway|hall|street|road|bar|line|queue|alley|tunnel|table|room|bed)\b", ""),
    (r"\bblood[- ](?:soaked|stained|spattered|splattered|smeared|covered|drenched|streaked|caked|splashed)\b", "bloody"), (r"\b(?:unnaturally|abnormally|impossibly|inhumanly|unusually|disturbingly|eerily|strangely) (?=(?:wide|big|large|long|thin|pale|tall|small|white|black|dark|sharp)\b)", "very "), (r"\bbloated\b(?! (?:belly|stomach|face))", "puffy face"),
    (r"\b(?:role|occupation|job|profession|expression|mood|appearance|looks?|description|personality|gender|sex|species|clothing|clothes|outfit|wears|accessories) ?: ?", ""), (r"\b(?:tiny|slim|skinny|little) (?=(?:[a-z-]+ ){0,2}beard\b)", "small "),
    (r"\b(?:threadbare|moth[- ]eaten|worn[- ]out|worn[- ]through|hand-me-down|much[- ]worn|well[- ]worn)(?= [a-z])", "worn"), (r"\bthree[- ]?piece suit\b", "suit, waistcoat"), (r"\btailored (?=(?:[a-z-]+ ){0,3}suit\b)", "")))


def _hair_line(m):
    """"Hair: black, tied back" -> "black hair, tied back hair": every part of the line is about the hair."""
    return ", ".join(p if re.search(r"(?i)\b(?:hair|bald|beard|moustache|mustache|stubble|goatee|bangs|fringe|bun|ponytail|braids?|plaits?|bob|pigtails|dreadlocks|mohawk|afro|mullet|cut|fade|curls|locks|parting|part|temples|sides|shaved|none)\b", p) and i else f"{p} hair" if not re.search(r"(?i)\b(?:hair|bald|shaved|none|no)\b", p) else p
                     for i, p in enumerate(x.strip() for x in m.group(2).split(",")) if p)


_STORY = re.compile(r"(?is)(?:^|(?<=[\n.;!?*_-])|(?<=[.;!?*_-] ))\s*(?:[*_#-]+ ?)?(back ?story|background|bio(?:graphy)?|history|story|likes|dislikes|hobb(?:y|ies)|usual order|order|dialogue|lines?|catch ?phrase|quotes?|motivation|goals?|secrets?|voice|function in the game|gameplay|behaviou?r|favou?rite [a-z]+)[*_]*\s?:[*_]*\s.*?(?=\n|$|(?:[.;!?] ?[*_-]*(?:[A-Z][a-z]+|[A-Z][a-z]+ [a-z]+)[*_]*:))")


_BEINGS = "zombie|skeleton|vampire|robot|android|cyborg|alien|mermaid|orc|goblin|elf|ghost|demon|devil|angel|fairy|werewolf|troll|ogre|dwarf|gnome|gargoyle|minotaur|mummy"  # the words that make a being of somebody (words._species_words); "a dragon robe" is left to the wardrobe
_ON_IT = r"t-?shirt|tee|shirt|hoodie|sweater|sweatshirt|jumper|top|tank top|jacket|backpack|bag|cap|beanie|socks|pyjamas|pajamas|shorts|leggings|trousers|pants|dress|skirt|gown|cape|cloak|mask|necklace|earrings?|ear cuff|ring|pendant|badge|pin|slippers|scarf|tie|apron|mug|keychain|helmet"
_PRINTED = re.compile(rf"(?i)\b((?:in|wearing|wears|wear|wore|with|has|have|and|under|over|his|her|their|him|them|put|add|give|to|into|for|on|gets?|got)(?: (?:a|an|the|his|her|their|some|two))?(?: (?!(?:{_BEINGS})\b)[a-z-]+){{0,2}}) ({_BEINGS})(?:s|'s)?(?:[- ](?:print|printed|patterned|themed|motif|shaped|face|head|logo))?[- ](?=((?:[a-z-]+ )?(?:{_ON_IT}))\b)")
_PICTURE = re.compile(rf"(?i),? (?:with|showing|that shows|of) (?:a |an |the |some )?(?:[a-z-]+ )?({_BEINGS})s? (?:printed |painted |drawn |embroidered )?on (?:it|them|the (?:front|back|chest))\b")
_FACED = re.compile(rf"(?i)\b(scared|afraid|terrified|frightened|running(?: away)?|runs(?: away)?|fleeing|flees|escaping|hiding|hides|fighting|fights|chased|hunted|attacked|surrounded|bitten|haunted|pursued|stalked|hunting|hunts|killing|kills|slaying|slays|hates|fears|battling|battles|shooting|shoots|survived|surviving|survives) (?:(?:of|from|by|against|off) )?(?:(?:a|an|the|some|many|giant|hungry|angry|two|three|hordes? of|packs? of|an army of) )*({_BEINGS})s?\b(?! (?:hunter|slayer|woman|man|girl|boy|warrior|king|queen|apocalypse|outbreak|attack|invasion|movie))")


def _no_being(text, notes, wish=False):
    """A creature on a T-shirt, or one that somebody runs from, is not the person: "a man in a zombie t-shirt", "scared of zombies"."""
    if wish:  # "a zombie t-shirt" alone, for somebody who is there already
        text = re.sub(r"(?i)^\s*(?=(?:an? |the |some )?(?:" + _BEINGS + r")\b)", "with ", text)
    for m in list(_PRINTED.finditer(text)):
        what, thing = m.group(2).lower(), m.group(3)
        motif = {"robot": "robot", "devil": "devil", "alien": "alien", "skeleton": "skull"}.get(what)
        if motif and re.search(r"(?i)(?:shirt|tee|hoodie|sweater|jumper|top|jacket)$", thing):  # these exist as prints
            text = text.replace(m.group(0) + thing, f"{m.group(1)} {thing} with a {motif} print", 1)
            continue
        cut = "long fitted " if what == "mermaid" and re.search(r"(?i)dress|gown|skirt", thing) else "black " if what == "vampire" and re.search(r"(?i)cape|cloak", thing) else ""
        text = text.replace(m.group(0), f"{m.group(1)} {cut}", 1)
        if not cut and not thing.lower().startswith("skull"):
            _say(notes, f"'{what} {thing}': read as a plain {thing}, not as a {what}. Pictures on tops are the control top.print (find(\"print\") lists them), your own is top.print_image. If the person is meant to be a {what}, set species.")
    if (m := _PICTURE.search(text)):
        text = text[:m.start()] + text[m.end():]
        _say(notes, f"The picture of a {m.group(1).lower()} was left out: pictures on tops are the control top.print (find(\"print\") lists them), your own is top.print_image.")
    keep = lambda m: m.group(1) if re.match(r"(?i)scared|afraid|terrified|frightened|run|flee|fight", m.group(1)) else ""
    text = re.sub(r"^with ", "", _FACED.sub(keep, text)) if wish else _FACED.sub(keep, text)
    return re.sub(r"(?i)\bGerman shepherds?(?: dogs?)?\b", "dog", text)


def _on_skin(text):
    """"a shirtless biker in a leather jacket": the open garments that are named stay, on the bare skin. {"jacket"}"""
    from . import words

    names, w, got = words._slot_words(), words._tokens(words._norm(text)), {"layer"} if re.search(r"(?i)\bflannel|\bopen (?:[a-z]+ )?shirt", text) else set()
    i = len(w)
    while i > 0:
        n = next((n for n in (3, 2, 1) if i >= n and " ".join(w[i - n:i]) in names), 0)
        if n:
            got.add(names[" ".join(w[i - n:i])])
        i -= n or 1
    return got


_NOTHING_UNDER = re.compile(r"(?i),? ?\b(?:with |and |but )?(?:no|without an?|nothing|bare chest(?:ed)?|bare skin)(?: (?:shirt|blouse|t-?shirt|top|undershirt))?(?: (?:on|worn|visible|at all))? (?:under(?:neath)?|beneath|below)\b(?: (?:it|(?:the|his|her|their) (?:(?:open|suit|leather|denim) )?(?:suit|jacket|blazer|coat|vest|waistcoat)))?(?! (?:an?|the|his|her|their)\b)")
_YOUNG = "one two three four five six seven eight nine ten eleven twelve thirteen fourteen fifteen sixteen seventeen".split()
_CHILD = re.compile(rf"(?i)\b(?:aged? |is )?(?<!ty-)(?<!ty )(?<!hundred and )(?:[1-9]|1[0-7]|{'|'.join(_YOUNG)})[- ]?(?:(?:years?|yrs?)[- ]olds?\b(?! (?:scars?|wounds?|injur\w*|tattoos?|coat|jacket|boots?|shoes|jeans|sweater|shirt|hat|uniform|suit|dress|wh?isk\w*|wine|car|house|armou?r|sword))|(?:years?|yrs?) of age\b|y/?o\b)|\baged? (?:[1-9]|1[0-7]|{'|'.join(_YOUNG)})\b(?! ?(?:to|-|and|or|[a-z]+ty|cm|kg|\d))")
_NAME_AGE = re.compile(r"^(\s*[A-Z][\w'\u2019.]+(?:[ -][A-Z][\w'\u2019.]+){0,3})\s*[-\u2013\u2014|/]+\s*(\d{2})\s*[-\u2013\u2014|/,]+\s*")  # "Lucien Abara - 27 - jazz trumpeter"


def _prose(text, params, notes=()):
    """Turns of phrase -> the plain words that everything after this knows. "Backstory: ..." is not looked at."""
    for m in list(_STORY.finditer(text)):
        text = text.replace(m.group(0), " ", 1)
        _say(notes, f"'{m.group(1).strip()}' says nothing about the looks and was left out.")
    text = re.sub(r"[ \t]*[,.;]?[ \t]*\n\s*(?=[-*\u2022#>]+\s|[*_]*[A-Z][A-Za-z ]{2,20}[*_]*\s?:)(?:[-*\u2022#>]+\s*)?", ". ", text.strip())  # a list with bullets or labels: every line is a sentence
    text = re.sub(r"(?i)(?<![a-z])[*_]*(hair(?: ?style)?|hair ?colou?r)[*_]*\s?:[*_]*\s*([^.;\n]*)", _hair_line, text)
    text = re.sub(r"([^.;:\n]+): (?=[a-zA-Z])", lambda m: m.group(1) + (", " if len(m.group(1).split()) > 3 else ": "), text)  # "a man with freckles: tall, thin" is no label
    for _ in range(3):  # "with thick, dark hair", "a short, black dress": the first adjective belongs to the thing as well
        text = _LONG_WAVY[1].sub(r"\1 ", _LONG_WAVY[0].sub(r"\1 ", _WISPY.sub(r"\1 ", _COMMA.sub(_joined, text))))
    text = _no_being(text, notes)
    text = _NAME_AGE.sub(r"\1, \2, ", text)
    if m := _CHILD.search(text):  # "an 8 year old street urchin"
        _say(notes, f"'{m.group(0).strip()}': everybody here is an adult, so 18 was taken. Children are not made.")
        text = text[:m.start()] + "18 years old " + text[m.end():]
    if m := _NOTHING_UNDER.search(text):  # a cream suit and no shirt under it
        params |= {"top.item": "none"} if re.search(r"(?i)\b(?:sweater|cardigan|hoodie|waistcoat|vest)\b", text) else {"top.item": "none", "layer.item": "none"}
        text = text[:m.start()] + text[m.end():]
    of = re.search(r"(?i)\b(?:(he|his|him|himself)|she|her|hers|herself)\b", text)
    for rx, new in _PROSE:
        text = rx.sub(new, text)
    if of and not re.search(r"(?i)\b(?:he|his|him|himself|she|her|hers|herself)\b", text):  # "She is 52" became "52 years old"
        text += ". He." if of.group(1) else ". She."
    known = r"(?i)\b(?:tall|short|height|giant|giantess|towering|average|\d{3} ?cm|\d['\u2019]\d*|\d[.,]\d+ ?m|dwarf|gnome|goblin|halfling|hobbit|elf|fairy|orc|troll|ogre)\b"
    if not re.search(known, text):  # these two builds speak of the height as well
        if re.search(r"(?i)\bpetite (?!nose|lips|mouth|hands|feet|ears|breasts?|bust)", text + " "):
            params["body.height"] = 156
        elif re.search(r"(?i)\b(?:lanky|gangly|gangling)\b", text):
            params["body.height"] = 188 if not re.search(r"(?i)\b(?:woman|girl|lady|female|she|her)\b", text) else 178
    return text


def _job(text):
    from . import roles

    return roles.find(text)[0].role


_AROUND = re.compile(r"(?i)\b(hair|strands|wisps|locks|curls) (?:left )?(?:around|round|circling|framing|fringing) (?:an? |his |her |the )?(?:shiny |big |large )?bald(?:ing)? (?:crown|head|patch|spot|top|pate|skull)\b")
_TEXTURE = "wispy|curly|wavy|silky|frizzy|flowing|unruly|matted|stringy|tangled|coarse|bushy|spiky|choppy|layered|sleek|tousled|shaggy|thinning|dyed|bleached|straight"
_HAIRS = r"(?:hair|beard|eyebrows|brows|moustache|mustache|curls|locks|bangs|fringe)"
_LONG_WAVY = (re.compile(rf"(?i)\b({_TEXTURE}), (?=(?:[a-z-]+ ){{0,3}}{_HAIRS}\b)"), re.compile(rf"(?i)(?<!very )\b(short|long|thick|thin|fine|medium-length|shoulder-length), (?=(?:{_TEXTURE}) (?:[a-z-]+ ){{0,3}}{_HAIRS}\b)"))
_THIN_TOP = re.compile(r"(?i)\b(?:is |going |getting )*(?:thin|thinning|sparse)(?: hair)? (?:on|at) (?:the )?(?:top|crown)\b(?: of (?:his|her|the) head)?")
_NOUN = r"""(?:hair|beard|moustache|mustache|sideburns|eyebrows|brows|eyelashes|lashes|lips|nose|neck|face|fingers|hands|arms|legs|eyes|ears|chin|jaw|cheekbones|skin|wrinkles|scars?|nails|fingernails|braids?|ponytail|curls|locks|coat|jacket|dress|skirt|gown|robe|cloak
    |cape|scarf|sweater|jumper|pullover|cardigan|hoodie|shirt|t-?shirt|blouse|top|vest|waistcoat|trousers|pants|jeans|shorts|leggings|tights|stockings|socks|boots|shoes|sneakers|heels|sandals|gloves|hat|cap|beanie|tie|belt|suit|uniform|apron|overalls|jumpsuit
    |glasses|sunglasses|necklace|chain|ring|earrings|bracelet|backpack|bag|veil|nightgown|pyjamas|pajamas|kimono|raincoat|overcoat)""".replace("\n", "").replace(" ", "")
_ADJ = "thin|thick|short|long|slim|skinny|tall|big|large|small|tiny|little|huge|heavy|wide|broad|massive|old|young|strong|fat|chubby|pretty|beautiful|ugly|cute|elegant|delicate|round|straight|fine|full|light|dark|pale|narrow|chunky|bulky|simple|plain"
_HAIRY = "spiky|choppy|layered|sleek|slick|unkempt|tousled|shaggy|dry|sparse|thinning|dyed|bleached|wispy|curly|wavy|silky|frizzy|flowing|unruly|messy|matted|stringy|tangled|glossy|shiny|coarse|bushy|greasy|woolly|woollen|knitted|baggy|tight|loose|worn|torn|dirty|clean|soft|shabby"
_NOT_THERE = r"(?!(?:a|an|the|with|and|who|whose|that|which|in|on|at|of|his|her|their|he|she|they|has|have|had|is|are|but|wears|wearing|man|woman|men|women|guy|lady|girl|boy|person|gentleman|male|female|grandma|grandpa|grandmother|grandfather)\b)"
_COMMA = re.compile(rf"(?i)\b(with|has|have|had|his|her|their|and|of|an?|the|wears|wearing|wore|in|sporting) ((?:very |rather |quite |really |extremely )?(?:{_ADJ}|{_HAIRY})(?: (?:{_ADJ}|{_HAIRY}))*), (?=(?:{_NOT_THERE}[a-z-]+,? ){{0,3}}{_NOUN}\b)")
_OF_BODY = re.compile(r"(?i)\b(?:tall|slim|skinny|fat|chubby|young|old|strong)$")
_ON_HEAD = re.compile(r"(?i)(?:[a-z-]+,? ){0,3}(?:hair|beard|moustache|mustache|sideburns|eyebrows|brows|eyelashes|lashes|eyes|lips|skin|braids?|ponytail|curls|locks)\b")


def _joined(m):
    """"thin and tall, messy red hair": the hair is not tall"""
    if m.group(1).lower() == "and" and re.search(r"(?i)(?:^|[.;:,!?]|\b(?:is|was|are|be|being|very|quite|rather|both|woman|man|person|guy|girl|boy))\s*[a-z-]+\s*$", m.string[:m.start()]):  # "Tall and heavy, powdered face"
        return m.group(0)
    return m.group(0) if _OF_BODY.search(m.group(2)) and _ON_HEAD.match(m.string[m.end():]) else f"{m.group(1)} {m.group(2)} "


_WISPY = re.compile(rf"(?i)(?:^|(?<=[.;:!?] ))((?:{_ADJ})), (?=(?:wispy|curly|wavy|straight|silky|frizzy|flowing|unruly|messy|matted|stringy|tangled|glossy|shiny|coarse|bushy) (?:{_NOT_THERE}[a-z-]+ ){{0,2}}(?:hair|beard|eyebrows|brows|moustache|mustache|curls|locks)\b)")
_ON_TOP = re.compile(r"(?i),?\s*(?:\b(?:and|but|is|was|he is|he's|though|going|almost|nearly|mostly|completely|quite) )*\bbald(?:ing)? (?:on|at) (?:the )?(?:top|crown)(?: of (?:his|her|the) head)?\b(?: with (?=[^,.;]*\bhair\b))?")


def _bald_top(text, params):
    """Hair around a bald crown keeps its own length and colour: what is missing is said by `hair.loss`."""
    if _THIN_TOP.search(text):
        text, params["hair.loss"] = _THIN_TOP.sub(" ", text), "crown"
    if re.search(r"(?i)\bflat ?top\b(?! (?:table|hat|desk))", text):
        text, params["hair.style"] = re.sub(r"(?i)\b(?:an? |the )?flat ?top(?: (?:hair ?cut|hair ?style|hair|cut))?\b", " ", text), "flat_top"
    new = _ON_TOP.sub(", ", _AROUND.sub(r"\1", text))
    if new != text:
        params["hair.loss"] = "horseshoe"
        if not re.search(r"(?i)\b(?:hair|haired|strands|wisps|locks|curls|ponytail|braids?|dreadlocks)\b", new):
            params["hair.style"] = "horseshoe"
    return new


def _certain(text, params, notes):
    text = _sizes(_level(text, params, notes))
    for rx, new in _MEANT:
        text = rx.sub(new, text)
    if re.search(r"(?i)\bpirates?\b", text):  # "big hat": a pirate's
        text = re.sub(r"(?i)\b((?:an?|his|her|the|big|huge|large|black|feathered|captain'?s|and|with) )hat\b", r"\1tricorn", text)

    def take(rx, f):
        nonlocal text
        m = re.search(rx, text, re.I)
        if m:
            f(m)
            text = text[:m.start()] + " " + text[m.end():]

    def life(m):  # "died on her wedding day in 1890" says nothing about clothes; the place does say where somebody is from
        place = re.search(r"\b(?:in|from|near|of) ((?:the )?[A-Z][\w'-]+(?: [A-Z][\w'-]+)*)", m.group(0))
        _say(notes, f"'{m.group(0).strip()}' is no part of the looks and was left out.")
        return f" from {place.group(1)}" if place else " "

    def bare(m):
        params["outfit"] = "none"
        _say(notes, "Underwear is always worn and the body below is a neutral mannequin: outfit=none is the base body for clothes of your own.")

    def henna(m):
        params["tattoos"] = ["mandala on the left hand", "mandala on the right hand"]
        _say(notes, "There is no henna: two mandala tattoos on the hands stand in for it (tattoo1.color changes their colour).")

    def off(m):
        params["hat"] = "none"
        _say(notes, f"'{m.group(0).strip(' ,')}': headgear cannot be carried, so the head is bare.", "warning")

    text = _LIFE.sub(life, text)
    take(r"\b(?:and |is |goes |walks |she is |he is )*(?:bare ?foot(?:ed)?|bare feet|with bare feet)\b", lambda m: params.update(shoes="none", socks="none"))
    whole = text
    take(r"\b(?:and |is |goes |she is |he is )*(?:shirt ?less|topless|without (?:a |his |her )?shirt|(?:with (?:an? |his |her )?)?bare[- ]chest(?:ed)?)\b(?! (?:on|under|beneath|below|visible|showing)\b)", lambda m: params.update({"top.item": "none"} | {f"{s}.item": "none" for s in ("layer", "jacket") if s not in _on_skin(whole)}))
    take(r"(?:(?<=[,;.])|(?<=\bwith\b)|(?<=\band\b)|(?<=\bhas\b)|^)\s*((?:[a-z-]+ ){1,3})(?:finger)?nails(?: polish| varnish)?\b", lambda m: params.update(nails=m.group(1).strip()))
    take(rf"\b(?:painted )?{_HUE} nail (?:polish|varnish)\b", lambda m: params.update(nails=m.group(1)))
    m = re.search(rf"\b(cape|cloak|coat|jacket)( with (?:an? )?{_HUE} (?:lining|inside))\b", text, re.I)
    if m:
        params[("back" if m.group(1).lower() in ("cape", "cloak") else "jacket") + ".color2"] = m.group(3)
        text = text[:m.start(2)] + text[m.end(2):]
    take(r"\b(?:with |and )*(?:his |her |the )?(?:rolled|pushed)[- ]up slee?ves?\b|\b(?:with |and )*sleeves (?:rolled|pushed) up\b", lambda m: _say(notes, "Sleeves cannot be rolled up. Shirts with short sleeves: find(\"short sleeves\", kind=\"clothes\").", "warning"))
    take(r"\b(?:with |and |has |covered in |full of )*(?:(?:some|a few|big|many|fresh|old|dark|faded|lots of|small) )*bruis(?:es?|ing|ed) (?:(?:(?:all )?(?:on|over|across|down)) )?(?:(?:the|his|her|their|both|whole) )*(?:body|arms?|legs?|knees?|elbows?|shins?|thighs?|forearms?|ribs|back|shoulders?|chest|torso)(?:(?:,| and|, and) (?:(?:the|his|her|their) )?(?:body|arms?|legs?|knees?|elbows?|shins?|thighs?|forearms?|ribs|back|shoulders?|chest|torso))*\b", lambda m: params.update({"bruise.body": .7}))
    take(r"\bhenna(?: tattoos?| paintings?| patterns?)?(?: (?:on|all over) (?:both )?(?:her |his |the )?(?:hands|arms|feet|hands and feet))?\b", henna)
    take(r"\b(?:with )?(?:a )?(?:mad|crazy|maniacal|psycho|insane|deranged|manic) (?:grin|smile|laugh|look|expression)\b", lambda m: params.update(mood="crazy"))
    take(r"\b(?:with |and )*(?:gr[ae]y(?:ing|ed)?|silver(?:ing|y)?|white|frosted|salt and pepper) (?:hair )?(?:at (?:the |his |her )?|on (?:the |his |her )?)?(?:temples|sideburns)\b|\btemples (?:touched with |streaked with |going |turning )(?:gr[ae]y|silver|white)\b", lambda m: params.update(_temples=True))
    take(r"\b(?:(?:completely |fully |totally |half[- ])?(?:naked|unclothed|undressed|nude(?= (?:man|woman|person|male|female|body|figure|guy|lady|model|mannequin)\b|\s*(?:[,.;]|$)))|in the nude|(?:without(?: any)?|with no|wearing no|has no|no) (?:clothes|clothing|outfit)(?: on)?|(?:base|basic|blank) (?:body|mesh))\b", bare)
    take(r"\b(?:black|dark|mascara|inky) tears\b[^,.;]*", lambda m: params.update({"eyeliner.style": "smudged", "eyeliner.smudge": .9, "mascara.amount": 1.0, "makeup.wear": .95, "eyes.tears": .9, "eyes.tear_tracks": .8, "mood": "crying"}))
    take(r"\b(?:with |and |her |his )*(?:(?:runny|running|smeared|smudged|ruined) (?:mascara|eyeliner)|(?:mascara|eyeliner) (?:is |has |that )*(?:run|running|ran|runs|streaming|dripping|smeared|smudged|streaks|streaked|stains))\b[^,.;]*", lambda m: params.update({"eyeliner.style": "smudged", "eyeliner.smudge": .9, "mascara.amount": 1.0, "makeup.wear": .95, "eyes.tear_tracks": .5}))
    take(r"\btears (?:run|roll|stream|running|rolling|streaming)\b[^,.;]*", lambda m: params.update({"eyes.tears": .8, "mood": "crying"}))
    take(r",?\s*\b(?:his |her |the |a )?(?:helmet|helm|hat|cap) (?:tucked )?(?:under|in|on|at) (?:his |her |the |one |an )?(?:arms?|hands?|lap|side|belt)\b", off)
    take(r"\bblu(?:e|ish)[- ](?:tinged |tinted )?(?:white|pale|gr[ae]y) (skin|complexion)\b|\b(?:pale|light) blue skin\b|\bbluish skin\b", lambda m: params.update(skin="#bccbd9"))
    if re.search(r"(?i)\bbride\b|\bwedding\b", text):
        text = re.sub(r"(?i)\b(?<!black )(?<!white )(?<!red )veil\b", "white veil", text)
    return text


# ---------------------------------------------------------------- the whole
def plain(text, notes=None):  # not the word "not": see tidy
    """Only the language: translated, spelled right, without slang."""
    notes = [] if notes is None else notes
    text = str(text).replace("\u2019", "'").replace("\u2018", "'")
    text = _slang(_spell(_translate(text, notes), notes))
    return re.sub(r"[ \t]{2,}", " ", text), notes


@functools.lru_cache(maxsize=1)
def _state_words():
    from . import dressed

    w = [re.escape(x).replace("\\ ", "[ -]") for d in (dressed.STATES, dressed.FITS) for ws in d for x in ws.split(",")]
    return "(?:" + "|".join(sorted(w, key=len, reverse=True)) + ")"


def _states(s):
    """"torn, muddy clothes" -> "torn and muddy clothes": the comma would make two things of it"""
    S = _state_words()
    return re.sub(rf"(?i)\b({S})((?:, (?:and )?{S})+) (?=(?:(?:old|black|white|grey|brown|dark|blue|red|green|work|winter|everyday) )?(?:clothes|clothing|outfit|garments|rags|uniform)\b)", lambda m: m.group(1) + re.sub(r", (?:and )?", " and ", m.group(2)) + " ", s)


def tidy(text):
    """-> (sentence for hm/words.py, params that are already certain, notes)"""
    params, notes = {}, []
    s, _ = plain(text, notes)
    s = _states(s)
    s = _years(s, params, notes)
    s, _ = _two_eyes(s, params)
    s = _turn_round(s)
    s = _certain(s, params, notes)
    s = _framed(s)
    s = _no(s, params, notes)
    if not re.search(r"(?i)\b(?:suspenders|trousers held)\b", s) and not re.search(r"(?i)\b(?:leather|red|black|brown|striped) braces\b", s):
        s, n = _BRACES.subn(" ", s)
        if n:
            params["teeth.braces"] = "both"
    s = re.sub(r"\s*,(?:\s*,)+", ",", re.sub(r"\s{2,}", " ", s))
    return re.sub(r"\s+([,.;])", r"\1", s).strip(" ,;"), params, notes
