"""Random people described in eighteen ways of writing, as other AIs and game designers write them; every fact is looked up in the values

    .venv/Scripts/python.exe tests/test_prose.py [people per kind] [first seed]      about 20 seconds
"""
import collections
import pathlib
import random
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import api  # noqa: E402
from hm.outfit import looks  # noqa: E402

LT = looks.table()


def in_look(v, slot):
    """What nobody named comes with the outfit of the job."""
    return slot in LT.get(v["outfit.look"], {}).get("wear", {})


def short_people(R):
    """Age, sex, build, height, hair, beard, glasses, two garments and a mood"""
    B = {"thin": (0, 22), "slim": (0, 22.6), "skinny": (0, 20), "fat": (28, 99), "chubby": (26, 99), "heavyset": (27, 99), "stocky": (25, 99), "overweight": (27, 99), "plump": (26, 99), "lean": (0, 23.5)}
    H = {"tall": (180, 230), "very tall": (190, 230), "short": (0, 168), "very short": (0, 160)}
    HC = {"black": "black", "brown": "brown", "blond": "blond", "red": "red", "grey": "grey", "white": "white", "auburn": "auburn", "dark brown": "dark_brown"}
    HT = ["short", "long", "curly", "straight", "wavy", "messy", "thick", "thin", "shoulder-length", "neat short", "long wavy", "thick curly"]
    BD = {"a full beard": "", "a moustache": "", "a goatee": "goatee", "stubble": "stubble", "a short beard": "", "a long beard": "long"}
    TP = {"a red t-shirt": ("top", "tshirt"), "a green hoodie": ("layer", "hoodie"), "a white shirt": ("top", "shirt"), "a thick blue sweater": ("layer", "sweater"), "a black leather jacket": ("jacket", "leather"), "a yellow raincoat": ("jacket", ""), "a pink cardigan": ("layer", "cardigan"), "a long grey coat": ("jacket", "coat"), "a checkered shirt": ("layer", "")}
    BT = {"blue jeans": "jeans", "black trousers": "", "khaki shorts": "shorts", "skinny jeans": "jean", "grey sweatpants": ""}
    M = {"happy": "happy", "angry": "angry", "sad": "sad", "tired": "tired", "bored": "bored", "nervous": "", "grumpy": ""}
    S = {"man": 1, "woman": 0, "guy": 1, "lady": 0, "cashier": None, "farmer": None, "teacher": None, "mechanic": None, "nurse": None, "customer": None}
    art = lambda x: ("an " if x[0] in "aeiou18" and not x.startswith("1") or x[:2] in ("18", "8") else "a ") + x
    def one():
        s = R.choice(list(S)); sex = S[s] if S[s] is not None else R.choice([0, 1]); he, his = ("He", "his") if sex else ("She", "her")
        a, b, h, hc, ht, m = R.randint(19, 79), R.choice(list(B)), R.choice(list(H)), R.choice(list(HC)), R.choice(HT), R.choice(list(M)); bd = R.choice(list(BD)) if sex else ""; t, bt = R.choice(list(TP)), R.choice(list(BT)); g = R.random() < .4
        n = R.choice(["Tom", "Bob", "Jack"]) if sex else R.choice(["Anna", "Mary", "Sue"]); hair = f"{ht} {hc} hair"; W = " and ".join([x for x in (bd, "glasses" if g else "") if x]); w1 = f", {W}" if W else ""; w2 = f" with {W}" if W else ""
        T = [f"{art(h)}, {b} {s} of {a} with {hair}{w1}, wearing {t} and {bt}. {he} looks {m}.", f"{n}, {a}, {b}, {h}, {hair}{w1}, {t}, {bt}, {m}", f"{he} is {a} years old, {h} and {b}. {his.capitalize()} hair is {ht} and {hc}. {he} wears {t}, {bt}{' and ' + W if W else ''}. {he} is {m}.",
             f"{a}-year-old {s}; {b} build; {h}; {hair}{w1.replace(', ', '; ')}; {t} over {bt}; {m} face; {he.lower()}", f"Meet {n}, {art(m)} {b} {s}. {he} is {a}, {h}, has {hair}{' and ' + W if W else ''} and wears {t} with {bt}.", f"{n}. Age: {a}. Hair: {ht}, {hc}. Build: {b}. Height: {h}. Clothes: {t}, {bt}{', glasses' if g else ''}. {'Beard: ' + bd + '. ' if bd else ''}Mood: {m}.",
             f"{art(b)} {s} in {t} and {bt}, {hair}, aged {a}, {h}, {m} expression{w2}, {he.lower()}", f"The {s} is {b} and {h}, about {a}, with {hair}{w1}. {his.capitalize()} clothes: {t}, {bt}. {he} seems {m}.", f"{art(m)}, {h} {s}, {a}, {b}, in {t}, {bt}; {he.lower()} has {hair}{w1}", f"{art(str(a))} year old {s} who is {b} and {h}. {hair.capitalize()}{w1}. Wearing {t} and {bt}. {he} feels {m}.",
             f"{n} ({a}) is {art(b)}, {h} {s} with {ht}, {hc} hair{w1}. {he} is dressed in {t} and {bt} and looks {m}.", f"{{n}}, {art(s)} in {his} {['twenties', 'twenties', 'twenties', 'thirties', 'forties', 'fifties', 'sixties', 'seventies'][a // 10]}: {b}, {h}, {hair}{w1}. {t.capitalize()}, {bt}. {m.capitalize()}.".replace("{n}", n)]
        i = R.randrange(len(T)); return i, T[i], dict(sex=sex, a=a, b=b, h=h, hc=hc, bd=bd, t=t, bt=bt, m=m, g=g)

    def check(ch, f, i, chk):
        v = ch.values
        chk("sex", (v["identity.sex"] > .5) == bool(f["sex"]))
        chk("age", abs(v["identity.age"] - f["a"]) < (1 if i != 11 else 11))
        chk("build " + f["b"], B[f["b"]][0] <= v["body.bmi"] <= B[f["b"]][1])
        chk("height " + f["h"], H[f["h"]][0] <= ch.height_cm <= H[f["h"]][1])
        chk("hair " + f["hc"], HC[f["hc"]] in str(v["hair.color"]))
        chk("mood " + f["m"], (M[f["m"]] or "") in v["expression.mood"] and v["expression.mood"] != "neutral")
        if f["bd"]:
            chk(f["bd"], v["beard.style"] not in ("none", "auto") and BD[f["bd"]] in v["beard.style"])
        chk("glasses", (v["glasses.item"] not in ("none", "auto")) == f["g"] or in_look(v, "eyewear"))
        for k, D in (("t", TP), ("bt", BT)):
            sl, w = D[f[k]] if k == "t" else ("bottom", D[f[k]])
            chk(f[k], v[sl + ".item"] not in ("none", "auto") and w in v[sl + ".item"])
    return one, check


def long_people(R):
    """Eyes, skin, nose, shoes and extras with adjectives as well"""
    num = lambda k, lo, hi: (lambda v: lo <= float(v[k]) <= hi)
    has = lambda slot, w="": (lambda v: w in str(v[slot + ".item"]) and v[slot + ".item"] not in ("none", "auto"))
    EY = {c: (lambda c: lambda v: c in v["eyes.color"])(c) for c in ("blue", "green", "brown", "grey", "hazel")}
    SK = {"pale skin": lambda v: v["skin.tone"] in ("fair", "very_fair", "porcelain", "light", "pale"), "dark brown skin": lambda v: v["skin.tone"] not in ("auto", "fair", "light"), "tanned skin": lambda v: v["skin.tone"] != "auto" or v["skin.sun"] > 0, "freckles": num("freckles.amount", .1, 2), "deep wrinkles": num("wrinkles.amount", .2, 2), "rosy cheeks": lambda v: v["skin.blush"] > 0 or v["marks.capillaries"] > 0 or v["blush.amount"] > 0}
    NO = {"a big nose": num("nose.size", .2, 2), "a small nose": num("nose.size", -2, -.2), "a long, thin nose": num("nose.length", .1, 2), "full lips": num("lips.fullness", .2, 2), "thin lips": num("lips.fullness", -2, -.2), "bushy eyebrows": lambda v: v["brows.style"] != "auto" or v["brows.thickness"] > .1, "a double chin": lambda v: any(v[k] > .2 for k in v if "double" in k or k in ("chin.fat", "neck.fat")), "big ears": num("ears.size", .2, 2), "a strong jaw": lambda v: v["jaw.definition"] > .1 or v["jaw.width"] > .1, "high cheekbones": lambda v: any(isinstance(v[k], (int, float)) and v[k] > .1 for k in v if "cheekbone" in k or k == "cheeks.bones")}
    SH = {"old brown boots": has("shoes", "boot"), "white sneakers": has("shoes", "sneaker"), "shiny black shoes": has("shoes"), "worn-out sneakers": has("shoes", "sneaker"), "pink flip-flops": has("shoes"), "heavy work boots": has("shoes", "boot"), "black high heels": has("shoes", "heel"), "brown leather sandals": has("shoes", "sandal"), "bare feet": lambda v: v["shoes.item"] == "none"}
    EX = {"a thick wool scarf": has("neckwear", "scarf"), "a thin gold necklace": has("necklace"), "a huge straw hat": has("hat"), "a slim leather belt": has("belt"), "big hoop earrings": has("earrings", "hoop"), "a small backpack": has("back"), "a silver watch": has("watch"), "a red baseball cap": has("hat", "cap"), "thick black glasses": has("glasses"), "dark sunglasses": has("glasses", "sun"), "a woolly hat": has("hat", "beanie"), "a skinny black tie": has("neckwear", "tie"), "a wedding ring": lambda v: any("ring" in k and k.endswith(".item") and v[k] not in ("none", "auto") for k in v), "leather gloves": has("gloves"), "a nose ring": lambda v: any("nose" in str(v[k]) or "nostril" in str(v[k]) or "septum" in str(v[k]) for k in v if k.endswith(".item")), "a tattoo on the neck": lambda v: v["tattoo1.design"] != "none"}
    CL = {"a tight white t-shirt": has("top", "tshirt"), "a long, dark green coat": has("jacket", "coat"), "a baggy grey hoodie": has("layer", "hoodie"), "a short red dress": has("dress", "dress"), "a dirty yellow raincoat": has("jacket"), "a thick knitted sweater": has("layer", "sweater"), "an old denim jacket": has("jacket", "denim"), "a neat blue suit": lambda v: "suit" in v["dress.item"] or "suit" in v["outfit.look"], "a black turtleneck": has("top"), "a brown leather jacket": has("jacket", "leather"), "a checkered flannel shirt": has("layer", "flannel"), "a Hawaiian shirt": has("top")}
    B = {"thin": (0, 22), "slim": (0, 22.6), "chubby": (26, 99), "muscular": (0, 99), "stocky": (25, 99), "plump": (26, 99), "lanky": (0, 22), "petite": (0, 22.5), "broad-shouldered": (0, 99), "frail": (0, 22), "burly": (25, 99)}
    HR = {"long, wavy, chestnut hair": "chestnut", "short, spiky, blond hair": "blond", "thinning grey hair": "grey", "a messy ginger bun": "", "curly black hair": "black", "platinum blonde hair": "platinum", "thick, dark hair": "", "silver hair": "", "a neat side part": "", "bright pink hair": "pink", "a bald head": "", "cornrows": "", "a brown ponytail": "brown"}
    def one():
        sex = R.choice([0, 1]); s = R.choice([["woman", "lady", "waitress", "grandmother", "businesswoman"], ["man", "guy", "waiter", "grandfather", "businessman"]][sex]); he, his = (("She", "her"), ("He", "his"))[sex]; n = R.choice([["Anna", "Mary", "Sue"], ["Tom", "Bob", "Jack"]][sex])
        f = {}; pick = lambda D, k: (lambda x: (f.__setitem__(x, D[x]), x)[1])(R.choice(list(D)))
        a = R.randint(62, 85) if s.startswith("grand") else R.randint(20, 60); f["age"] = lambda v: abs(v["identity.age"] - a) < 1; f["sex"] = lambda v: (v["identity.sex"] > .5) == bool(sex)
        b = R.choice(list(B)); f["build " + b] = num("body.bmi", *B[b]); h = R.choice(list(HR)); f["hair " + h] = (lambda c: lambda v: c in v["hair.color"])(HR[h])
        if h in ("a bald head",): f["hair " + h] = lambda v: v["hair.style"] in ("bald", "shaved")
        e = R.choice(list(EY)); f["eyes " + e] = EY[e]; sk, no, c, sh, x1 = pick(SK, 0), pick(NO, 0), pick(CL, 0), pick(SH, 0), pick(EX, 0); x2 = R.choice([x for x in EX if x.split()[-1] != x1.split()[-1] and not {"hat", "cap"} <= {x.split()[-1], x1.split()[-1]} and not {"tie", "scarf"} <= {x.split()[-1], x1.split()[-1]} and not {"glasses", "sunglasses"} <= {x.split()[-1], x1.split()[-1]}]); f[x2] = EX[x2]
        A = "An" if b[0] in "aeiou" else "A"
        T = [f"{A} {b} {s} of {a} with {h}, {e} eyes and {no}. {he} has {sk}. {he} wears {c}, {sh}, {x1} and {x2}.",
             f"{n} is {a}, {b}, with {sk} and {h}. {his.capitalize()} eyes are {e} and {he.lower()} has {no}. Dressed in {c} with {x1}, {x2} and {sh}.",
             f"{n}, {a}: {b} {s}, {h}, {e} eyes, {no}, {sk}, {c}, {sh}, {x1}, {x2}",
             f"{a}-year-old {s}, {b}. {h.capitalize()}, {e} eyes, {no}, {sk}. Outfit: {c}, {sh}. Accessories: {x1}, {x2}.",
             f"Picture {'an' if str(a)[0] == '8' else 'a'} {a}-year-old {s} with {h} and {sk}: {b}, {e}-eyed, {no}. {he} is wearing {c} and {sh}; {x1} and {x2} complete the look.",
             f"In {c}, {sh} and {x1}, this {b} {s} ({a}) looks at you with {e} eyes. {he} has {h}, {no}, {sk} and {x2}."]
        i = R.randrange(len(T)); return i, T[i], f

    def check(ch, f, i, chk):
        for k, t in f.items():
            chk(k, t(ch.values) or "necklace" in k and in_look(ch.values, "necklace"))
    return one, check


def run(kind, n, seed):
    one, check = kind(random.Random(seed))
    bad, count = collections.defaultdict(list), [0]
    for _ in range(n):
        i, text, f = one()

        def chk(name, ok):
            count[0] += 1
            if not ok:
                bad[name].append(text)
        check(api.create(text), f, i, chk)
    wrong = sum(map(len, bad.values()))
    for k, x in sorted(bad.items(), key=lambda q: -len(q[1])):
        print(f"      {k}: {len(x)} of them, for example '{x[0][:230]}'")
    print(f"{'ok  ' if wrong <= .015 * count[0] else 'FAIL'} {kind.__name__}: {n} people, {count[0]} facts, {wrong} wrong")
    return wrong <= .015 * count[0]


if __name__ == "__main__":
    a = [int(x) for x in sys.argv[1:]]
    sys.exit(0 if all([run(k, a[0] if a else 120, a[1] if len(a) > 1 else 7) for k in (short_people, long_people)]) else 1)
