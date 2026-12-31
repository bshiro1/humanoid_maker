"""Does a plain request give the right person? Hundreds of requests as an AI types them, every role for both sexes, ages, body phrases, garments and edits.
Run: python tests/test_requests.py [part of a test's name] [-v]     The lists are in tests/requests/*.txt, one request per line: add a line whenever something came out wrong."""
import colorsys
import json
import pathlib
import re
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import api, lexicon, registry, roles, words  # noqa: E402

sys.stdout.reconfigure(encoding="utf-8")
VERBOSE = "-v" in sys.argv


def _lines(name):
    return [x.rstrip("\n") for x in open(ROOT / "tests/requests" / f"{name}.txt", encoding="utf-8") if x.strip() and not x.startswith("#")]


def _fail(bad, n, what, allowed=0):
    print(f"   {n} {what}, {len(bad)} wrong")
    assert len(bad) <= allowed, "\n      " + "\n      ".join(bad[:40])


def test_outfits():
    bad, L = [], _lines("outfits")
    for line in L:
        text, _, want = line.rpartition(" | ")
        c = api.create(text)
        on = {x["item"] for x in api.worn(c)}
        w = want.split()
        one = [x for x in w if x[0] not in "+-" and not x.startswith("fit")]
        wrong = [x for x in w if x[0] == "-" and x[1:] in on or x[0] == "+" and not c[f"outfit.{x[1:]}"] > .2
                 or x in ("fit>0", "fit<0") and not any(c[f"{s}.fit"] * (1 if x == "fit>0" else -1) > .3 for s in ("top", "bottom", "dress"))]
        warned = [n["message"][:120] for n in c.notes if n["level"] != "info" and "Not understood" in n["message"]]
        if wrong or warned or one and not on & set(one):
            bad.append(f"{text}: wanted {want}, wears {' '.join(sorted(on))} {warned}")
    _fail(bad, len(L), "whole outfits in words")


def test_people():
    bad, L = [], _lines("people")
    for line in L:
        text, _, want = line.rpartition(" | ")
        want = dict(x.partition("=")[::2] for x in want.split())
        q = json.loads(text) if text.startswith("{") else text
        try:
            c = api.create({"params": q} if isinstance(q, dict) and "params" not in q else q)
        except Exception as e:
            bad.append(f"{text}: {type(e).__name__} {str(e)[:200]}")
            continue
        got = {"race": c["fantasy.race"], "sex": "m" if c["identity.sex"] > .5 else "f"}
        if isinstance(q, str) and "role" in want:
            got["role"] = roles.find(roles.frame(q)[0])[0].role
        warned = [n["message"] for n in c.notes if n["level"] != "info"]
        d = {k: (got.get(k), v) for k, v in want.items() if k != "warns" and got.get(k) != v}
        if d or bool(warned) and "warns" not in want:
            bad.append(f"{text}: {d or ''} {[m[:120] for m in warned] if 'warns' not in want else ''}")
    _fail(bad, len(L), "requests")


def test_characters():
    """'a croupier', 'a chimney sweep', 'a quest giver': every type of character is known"""
    bad, L = [], [x.strip() for line in _lines("characters") for x in line.split(";")]
    for x in L:
        try:
            d = words.describe_to_spec(("an " if x[0] in "aeiou" else "a ") + x)
        except Exception as e:
            bad.append(f"{x}: {type(e).__name__} {str(e)[:120]}")
            continue
        w = [n["message"][:140] for n in d["_notes"] if "Not understood" in n["message"] or "Nothing is known" in n["message"] or "Typing errors" in n["message"]]
        if w:
            bad.append(f"{x}: {w}")
    _fail(bad, len(L), "types of characters")


def test_prompts():
    """Requests as they are written for pictures: '..., cinematic lighting, 8k, waving at the camera'"""
    bad, L = [], _lines("prompts")
    for line in L:
        text, _, want = line.rpartition(" |")
        c = api.create(text)
        said = " ".join(n["message"] for n in c.notes)
        got = {"pose": c["pose.name"], "race": c["fantasy.race"], "sex": "m" if c["identity.sex"] > .5 else "f"}
        if "role=" in want:
            q = words.aside.take(text)[0]
            got["role"] = roles.find(roles.frame(q)[0])[0].role
        wrong = []
        for x in want.split():
            k, op, v = re.fullmatch(r"([\w.]+)(=|>)(\S+)", x).groups()
            ok = c["identity.age" if k == "age" else k] > float(v) if op == ">" else bool(set(v.split("/")) & {i["item"] for i in api.worn(c)}) if k == "wears" else f"motion {v}" in said if k == "motion" else got[k] == v
            if not ok:
                wrong.append(f"{x} (got {got.get(k)})")
        warned = [n["message"][:140] for n in c.notes if n["level"] != "info"]
        if wrong or warned:
            bad.append(f"{text}: {wrong or ''} {warned or ''}")
    _fail(bad, len(L), "requests written for pictures")


def _colour(h):
    """The plain word for a colour '#rrggbb'"""
    r, g, b = (int(h[i:i + 2], 16) / 255 for i in (1, 3, 5))
    H, L, S = colorsys.rgb_to_hls(r, g, b)
    if L > .68 and S < .3:
        return "white"
    if L < .19:
        return "black"
    if S < .11:
        return "grey"
    H *= 360
    return next((n for n, a in (("red", 15), ("brown", 36), ("yellow", 58), ("green", 170), ("blue", 250), ("purple", 335)) if H < a), "red")


def test_beings():
    """'a white tiger man', 'a red dragonborn woman', 'a robot painted red'"""
    bad, L = [], _lines("beings")
    for line in L:
        text, want, may = (x.strip() for x in line.split("|"))
        c = api.create(text)
        h = c["fantasy.skin_color"] or c["skin.color"]
        got = {"race": c["fantasy.race"], "skin": c["fantasy.skin"], "sex": "m" if c["identity.sex"] > .5 else "f", "colour": _colour(h) if str(h).startswith("#") else ""}
        wrong = [f"{x} (got {got[x.split('=')[0]]} {h})" for x in want.split() if got[x.split("=")[0]] != x.split("=")[1]]
        warned = [n["message"][:140] for n in c.notes if n["level"] == "warning" and not (may and may in n["message"].lower())]
        if wrong or warned:
            bad.append(f"{text}: {wrong or ''} {warned or ''}")
    _fail(bad, len(L), "beings and their colours")


def test_ways_to_change():
    c = api.create("a woman, 30")
    for d in (api.change(c, {"nose.size": .4}), api.change(c, params={"nose.size": .4}), api.change(c, {"params": {"nose_size": .4}}), api.change(c, nose_size=.4)):
        assert d.values["nose.size"] == .4
    for d in (api.change(c, "make her older"), api.change(c, {"change": "make her older"}), api.change(c, ["make her older"])):
        assert d.values["identity.age"] > 30, d.values["identity.age"]


def test_found():
    """Sentences that were once misread, see requests/found.txt"""
    bad, L = [], _lines("found")
    for line in L:
        text, _, want = line.rpartition(" |")
        text, _, wish = text.partition(" >> ")
        c = api.create({"params": json.loads(text)} if text.startswith("{") else text)
        if wish:
            c = api.change(c, **json.loads(wish)) if wish.startswith("{") else api.change(c, wish)
        on, wrong = {i["item"] for i in api.worn(c)}, []
        for x in want.split():
            if x == "warns":
                continue
            k, op, v = re.fullmatch(r"(-?[\w.]+)([=<>])(\S*)", x).groups()  # "shoes.fabric=": nothing was chosen
            if k.strip("-") == "wears":
                ok, got = bool(on & set(v.split("/"))) == (k == "wears"), " ".join(sorted(on))
            else:
                got = roles.find(roles.frame(text)[0])[0].role if k == "role" else c[k]
                ok = got > float(v) if op == ">" else got < float(v) if op == "<" else any(abs(got - float(a)) < .02 if isinstance(got, (int, float)) and not isinstance(got, bool) else str(got) == a for a in v.split("/"))
            if not ok:
                wrong.append(f"{x} (got {got})")
        warned = [n["message"][:140] for n in c.notes if n["level"] != "info"] if "warns" not in want.split() else []
        if wrong or warned:
            bad.append(f"{line.rpartition(' |')[0]}: {'; '.join(wrong)} {warned or ''}")
    _fail(bad, len(L), "sentences that were once misread")


KEPT = """a 30 year old woman with short red hair and green eyes in a blue dress | identity.sex identity.age hair.color eyes.color dress.color
an old man with a long white beard and a brown leather jacket | identity.sex hair.color jacket.item jacket.color
a tall knight in plate armour with a red cape | wears=armor_plate wears=cape_red/cape_travel identity.sex
a white tiger man in a black suit | fantasy.race fantasy.skin skin.color identity.sex
a red demon with golden eyes | fantasy.race skin.color eyes.color
a nurse with a blond ponytail | hair.style hair.color
a girl in a yellow raincoat and red boots | identity.sex jacket.color shoes.color
a muscular Black man with dreadlocks, sunglasses and a white tank top | hair.style glasses.item top.color identity.african
a chubby baker with a moustache and a white apron | beard.style
a sad widow in black, 60 | identity.sex identity.age
a punk with a green mohawk | hair.style hair.color hair.dye_color
an elf woman with long silver hair and a green cloak | fantasy.race identity.sex hair.color back.color
a boxer with red gloves and a black eye | gloves.color
a woman with a scar over her left eye and a nose ring | identity.sex piercing.item"""


def test_other_seeds():
    """What was named stays whatever the seed, women have no beards, and another seed is another person"""
    from hm.hair import facial

    bad, L = [], KEPT.split("\n")
    for line in L:
        text, _, ids = line.partition(" | ")
        people = [api.create(text, seed=s) for s in (1, 7, 34, 402, 5150, 86420)]
        for k in ids.split():
            if k.startswith("wears="):
                bad += [f"{text}, seed {c.seed}: {k}" for c in people if not set(k[6:].split("/")) & {i["item"] for i in api.worn(c)}]
                continue
            got = {_colour(c[k]) if str(c[k]).startswith("#") else str(c[k]) for c in people}
            if len(got) > 1 or got & {"", "None"}:
                bad.append(f"{text}: {k} is {got}")
        for c in people:
            if c["identity.sex"] < .5 and not c["fantasy.race"] == "dwarf" and facial.beard(c) is not None and c["beard.style"] == "auto":
                bad.append(f"{text}, seed {c.seed}: a woman with a beard")
        noses = {round(float(c.values["nose.size"]) + c.sex, 3) for c in people}
        faces = {tuple(round(float(c.values[k]), 2) for k in ("identity.african", "identity.asian", "identity.european")) + (c["hair.style"], c["outfit.look"], c.seed) for c in people}
        if len(faces) < len(people):
            bad.append(f"{text}: only {len(faces)} different people of {len(people)} ({len(noses)} noses)")
    _fail(bad, len(L) * 6, "people of other seeds")


def test_every_role():
    T, bad, n = roles.table(), [], 0
    for k, d in T.items():
        for male in (True, False):
            n += 1
            for seed in range(3):
                p = roles.person(k, None, male, seed)
                look = roles.look(k, None, male, seed)
                if not look:
                    bad.append(f"{k}: nothing to wear for {'him' if male else 'her'}")
                if "identity.age" in p and not d["age"][0] <= p["identity.age"] <= d["age"][1]:
                    bad.append(f"{k}: age {p['identity.age']}")
        said = d["names"][0]
        c = api.create({"name": k, "params": {"role": said, "sex": "male" if d["man"] >= .5 else "female"}})
        w = [m["message"][:140] for m in c.notes if m["level"] != "info"]
        mine = {x for key, v in d.items() if key.startswith("look") for x in ([v] if isinstance(v, str) else v)}
        if w or c["outfit.look"] not in mine:
            bad.append(f"{k}: wears {c['outfit.look']}, {w}")
    _fail(bad, n, "roles (his and hers)")


def test_every_name():
    bad, n = [], 0
    for name, k in roles.names().items():
        n += 1
        who = roles.find(f"a {name}")[0].role or roles.find(name)[0].role
        if who != k:
            bad.append(f"{name}: read as {who}, belongs to {k}")
    _fail(bad, n, "names of roles", 40)


def test_ages():
    bad = []
    for text, lo, hi in (("medieval king, 60", 60, 60), ("60, king", 60, 60), ("25, female, blonde", 25, 25), ("a sixty-year-old woman", 60, 60), ("a woman in her sixties", 60, 69), ("man, late 40s", 46, 49), ("a 34yo cop", 34, 34), ("female police officer, black, 34", 34, 34), ("middle-aged teacher", 40, 58), ("nurse aged 52", 52, 52), ("teenage hacker", 18, 19),
                         ("a man of 45", 45, 45), ("woman (72)", 72, 72), ("octogenarian gardener", 80, 89), ("12 year old boy", 18, 18), ("a child", 18, 18), ("soldier 25 years", 25, 25), ("twenty-five year old elf ranger", 25, 25), ("wizard aged ninety", 90, 90), ("she is thirty-two, a pilot", 32, 32), ("a team of 20 soldiers", 18, 60), ("300 year old vampire", 18, 90),
                         ({"species": "dwarf", "age": 140}, 18, 110), ({"age": "41"}, 41, 41), ({"age": "old"}, 60, 90)):
        c = api.create({"params": text} if isinstance(text, dict) else text)
        if not lo <= round(c["identity.age"]) <= hi:
            bad.append(f"{text}: {c['identity.age']}")
    _fail(bad, 25, "ages")


def test_body():
    bad, L = [], _lines("body")
    same = lambda a, b: abs(a - b) <= .2 * max(1, abs(b) / 5) if isinstance(a, (int, float)) and isinstance(b, (int, float)) and not isinstance(b, bool) else str(a).lower() == str(b).lower()
    for line in L:
        text, _, want = line.partition(" | ")
        want = json.loads(want)
        text = f"a 30 year old woman {text}" if text.startswith("covered") else f"a 30 year old woman with {text}"
        got = words.describe_to_spec(text)["params"]
        c = api.create(text)
        d = {k: (got.get(k), v) for k, v in want.items() if not same(got.get(k), v) and not same(c.values.get(k), v)}
        if d:
            bad.append(f"{text}: {d}")
    _fail(bad, len(L), "phrases about the body")


def test_edits():
    bad, L, made = [], _lines("edits"), {}
    for line in L:
        who, wish, want = (x.strip() for x in line.split(" | "))
        a = made.setdefault(who, None) or api.create(who, seed=3)
        made[who] = a
        b = api.change(a, wish)
        for w in want.split():
            k, sign, v = re.fullmatch(r"([a-z_.0-9]+)([=+-])(.*)", w).groups()
            x, y = a[k], b[k]
            if not ({"+": lambda: y > x, "-": lambda: y < x, "=": lambda: str(y) == (v or str(x))}[sign]()):
                bad.append(f"{who} | {wish}: {k} was {x}, is {y}")
        if [m for m in b.notes if m["level"] != "info"]:
            bad.append(f"{wish}: {[m['message'][:120] for m in b.notes if m['level'] != 'info']}")
    _fail(bad, len(L), "edits")


def test_edits_of_clothes():
    bad, L = [], _lines("outfit_edits")
    who = {"w": api.create("Mia, a woman of 30 with long brown hair", seed=3), "m": api.create("Tom, a man of 40, short hair", seed=3), "k": api.create("a knight", seed=3), "p": api.create("a policeman", seed=3)}
    for line in L:
        k, wish, want = (x.strip() for x in line.split(" | "))
        a, w = who[k], want.split()
        b = api.change(a, wish)
        on = {x["item"] for x in api.worn(b)}
        one = [x for x in w if re.fullmatch(r"[a-z_0-9]+", x)]
        wrong = [x for x in w if x[0] == "-" and x[1:] in on or x[0] == "+" and not b[f"outfit.{x[1:]}"] > .2 or "=" in x and str(b[x.split("=")[0]]) != x.split("=")[1]
                 or x in ("fit>0", "fit<0") and not any(b[f"{s}.fit"] * (1 if x == "fit>0" else -1) > .3 for s in ("top", "bottom", "dress"))]
        person = [c for c in b.values if c.split(".")[0] in ("identity", "body", "nose", "eyes", "skin") and b[c] != a[c]]
        warned = [n["message"][:120] for n in b.notes if n["level"] != "info"]
        if wrong or warned or person or one and not on & set(one):
            bad.append(f"{k} | {wish}: wanted {want}, wears {' '.join(sorted(on))} {warned} {person}")
    _fail(bad, len(L), "wishes about clothes")


def test_garments():
    from hm.outfit import looks

    P, T, bad, L = registry.params(), looks.table(), [], _lines("garments")
    base = {k: p.default for k, p in P.items()}
    for line in L:
        text, want = line.split("|")
        him, text = text.startswith("m:"), text.removeprefix("m:")
        V = words.Values(dict(base) | {"identity.sex": float(him)}, registry.Notes(), "clothes")
        got = words._clothes(text, V)
        items, look, want = [v for k, v in got.items() if k.endswith(".item") and v not in ("auto", "none")], got.get("outfit.look"), want.split()
        inside = look in T and any(x.get("item") in want for x in T[look]["wear"].values())
        if not (len(items) == 1 and items[0] in want or want == ["SET"] and (len(items) > 1 or look in T) or want == ["NONE"] or inside and not items):
            bad.append(f"{text}: {items or look}, wanted {' or '.join(want)}")
    _fail(bad, len(L), "garments")


def test_yes_and_nothing():
    """{"beard": true}, {"scars": null}, {"hat": "none"} ...: every plain word survives what an AI puts there when it is not sure"""
    bad, n = [], 0
    for name in sorted(words.MACROS):
        for v in (True, False, None, "", "none", "yes", "random", "default"):
            n += 1
            try:
                api.create({"params": {name: v}})
            except Exception as e:
                if type(e).__name__ != "HumanoidError":
                    bad.append(f"{name}={v!r}: {type(e).__name__} {str(e)[:120]}")
    for k in ("hair.style", "beard.style", "top.item", "eyes.color", "skin.tone", "nose.size", "hat.item", "makeup.look", "horns.style", "identity.age"):
        for v in (None, "", "none", "random"):
            n += 1
            try:
                api.create({"params": {k: v}})
            except Exception as e:
                if type(e).__name__ != "HumanoidError":
                    bad.append(f"{k}={v!r}: {type(e).__name__} {str(e)[:120]}")
    _fail(bad, n, "careless values")


if __name__ == "__main__":
    import time

    only, failed = [a for a in sys.argv[1:] if not a.startswith("-")], 0
    for k, f in list(globals().items()):
        if k.startswith("test_") and (not only or any(o in k for o in only)):
            t0 = time.time()
            try:
                f()
                print(f"ok      {k[5:]} ({time.time() - t0:.1f} s)", flush=True)
            except Exception as e:
                failed += 1
                print(f"FAILED  {k[5:]} ({time.time() - t0:.1f} s): {type(e).__name__} {str(e)[:6000]}", flush=True)
    print(f"{failed} failed" if failed else "all passed")
    sys.exit(bool(failed))
