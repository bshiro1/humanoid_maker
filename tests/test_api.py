"""Tests of hm/api.py: make, change, save, search; nothing may silently do nothing; the examples, the guide for AIs, and requests as people write them.

    .venv/Scripts/python.exe tests/test_api.py [name ...] [--pictures]      a name is a part of a test's name; about two minutes
"""
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import tempfile
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
TMP = pathlib.Path(tempfile.mkdtemp(prefix="hm_api_"))
os.environ["HM_HOME"] = str(TMP)
from hm import api, needs, registry  # noqa: E402

P = registry.params()
D = registry.defaults()
SLOTS = [k[:-5] for k in P if k.endswith(".item")]


def resolve(params, **k):
    return registry.resolve({"params": params}, **k)


def bad(notes, levels=("error", "warning")):
    return [m["message"] for m in notes if m["level"] in levels]


def refuses(f, *words, **k):
    try:
        f(**k)
    except api.HumanoidError as e:
        assert all(w in str(e) for w in words), str(e)
        return
    raise AssertionError(f"no error that names {words}")


# ---------------------------------------------------------------- making and changing
def test_all_ways_to_say_it():
    a = api.create("tall old fisherman with a grey beard")
    assert a["identity.sex"] == 1 and a["identity.age"] > 60 and a["body.height"] > 180 and a["beard.color"] == "grey", registry.compact(a.values)
    b = api.create({"name": "Ruby", "params": {"age": 27, "hair": "long red"}})
    c = api.create('{"name": "Ruby", "params": {"age": 27, "hair": "long red"}}')
    f = api.save(b)
    for x in (c, api.create(f), api.create(str(f)), api.create("Ruby"), api.create(b)):
        assert x.name == "Ruby" and x.values == b.values and x.seed == b.seed
    assert api.create({"name": "Ruby"}, age=40)["identity.age"] == 40
    preset = next(iter(api.presets()))
    assert api.create(preset).values != D
    assert api.create({"name": "Anna"}).seed != api.create({"name": "Berta"}).seed


def test_units_and_limits():
    v, _ = resolve({"height": "6'1", "weight": "82 kg", "age": "late fifties"})
    assert abs(v["body.height"] - 185.4) < .6 and 22 < v["body.bmi"] < 26 and 56 <= v["identity.age"] <= 59, (v["body.height"], v["body.bmi"], v["identity.age"])
    v, n = resolve({"age": 12})
    assert v["identity.age"] >= 18 and n, "nobody is younger than 18"
    v, n = resolve({"nose.width": 250, "body.height": "9 m"})
    assert v["nose.width"] == P["nose.width"].max and len(n) >= 2


def test_steps():
    a = api.create({"name": "Step", "params": {"sex": "female", "age": 30, "height": 170, "nose.width": .1, "hair": "long brown", "hat": "beanie"}})
    for what, value, control, lo, hi in (("nose.width", "+0.2", "nose.width", .29, .31), ("height", "+5 cm", "body.height", 174.9, 175.1), ("age", "10 years older", "identity.age", 39.9, 40.1), ("nose", "a bit wider", "nose.width", .15, .4), ("hair", "shorter", "hair.length", -1, a["hair.length"] - .1),
                                         ("body.height", "-2 in", "body.height", 164.5, 165.5)):
        b = api.change(a, **{what: value})
        assert lo <= b[control] <= hi, (what, value, b[control])
        assert not [k for k in P if k != control and a[k] != b[k] and a[k] != "auto" and k.split(".")[0] != control.split(".")[0]], f"{what} changed more than it should"  # an automatic outfit is written down, so that the older person keeps the clothes
    assert api.change(a, hat="none")["hat.item"] == "none"
    b = api.change(a, "red hair, wider nose, take off the hat")
    assert b["hair.color"] == "red" and b["nose.width"] > .1 and b["hat.item"] == "none"


def test_save_and_load():
    a = api.create({"name": "Söhne & Co: 1/2", "params": {"age": 61, "ethnicity": "half irish half greek", "hair": "grey braid", "tattoos": ["rose on the right forearm"], "lipstick.liner_color": "#aa2244", "clothes": ["black hoodie", "blue jeans"]}})
    f = api.save(a)
    b = api.create(f)
    assert b.values == a.values and b.name == a.name and b.seed == a.seed and json.loads(pathlib.Path(f).read_text(encoding="utf8"))["humanoid"] == 1
    assert any(r["name"] == a.name for r in api.saved()), api.saved()
    assert not bad(b.notes), b.notes


def test_facts():
    d = api.describe(api.create({"name": "Facts", "params": {"sex": "male", "age": 50, "height": 180, "build": "stocky", "clothes": ["white t-shirt", "blue jeans"]}}))
    f = d["facts"]
    assert f["sex"] == "man" and f["age"] == 50 and abs(f["height_cm"] - 180) < 1 and 70 < f["weight_kg"] < 120 and 80 < f["measurements_cm"]["waist"] < 130, f
    assert {w["slot"] for w in f["wearing"]} >= {"top", "bottom"} and d["summary"]


def test_facts_of_special_people():
    """Somebody who cannot see the person has to hear that he is an orc with one machine arm."""
    f = lambda text: api.describe(api.create(text, name="Facts", seed=3), measure=False)
    d = f("an orc warrior with war paint and torn, muddy clothes")
    x = d["facts"]
    assert x["being"] == "orc" and " orc " in f" {d['summary']}" and "tusks" in x["special"] and "War" in x["face_paint"] and "torn" in x["clothes_are"] and "muddy" in x["clothes_are"], d
    assert "ancestry" not in d["summary"], d["summary"]
    d = f("a tiger woman")
    assert d["facts"]["being"] == "tiger" and "fur" in d["facts"]["special"] and "tiger woman" in d["summary"], d
    d = f("a cyborg woman with a metal left arm, a gold tooth and glowing blue circuits")
    s = "; ".join(d["facts"]["special"])
    assert "machine left arm" in s and "gold" in s and "circuit" in s, d
    d = f("a woman with smoky eyes, red lipstick, black nails, freckles and wet hair")
    x = d["facts"]
    assert "being" not in x and "smoky" in x["makeup"] and "red lipstick" in x["makeup"] and "black" in x["nails"] and "freckles" in x["marks"] and x["hair"]["state"] == "wet", d
    assert f("a robot")["summary"].startswith("Facts: robot, "), f("a robot")["summary"]
    d = f("an ordinary man in jeans")
    assert not {"being", "special", "face_paint", "makeup", "clothes_are"} & set(d["facts"]), d


def test_errors_help():
    refuses(api.control, "nose.width", id="nose.widht")
    refuses(api.create, spec="C:/nowhere/nobody.json")
    refuses(api.find, "hairstyles", query="x", kind="nonsense")
    _, n = resolve({"nose.widht": .3})
    assert "nose.width" in str(n) and bad(n), n
    _, n = resolve({"jacket": "space tuxedo of glass"})
    assert bad(n), n


def test_search():
    K = api.kinds()
    n = 0
    for kind, count in K.items():
        rows = api.find("", kind=kind, limit=5000)
        assert rows or not count, kind
        for r in rows:
            s = r.get("set")
            if isinstance(s, dict) and kind not in ("controls", "presets"):
                v, notes = resolve(s)
                assert not bad(notes, ("error",)), (kind, r["id"], notes)
                n += 1
    assert n > 1000, n
    assert api.find("red evening dress", kind="clothes")[0]["set"] and api.control("hair.style")["options"]


# ---------------------------------------------------------------- nothing may silently do nothing
def other(p):
    """A value that is not the one it has anyway"""
    if p.kind == "color":
        return "#c03050"
    if p.kind == "choice":
        return next(c for c in p.choice_ids if c not in (p.default, "auto", "none"))
    if p.kind == "toggle":
        return not p.default
    return "abc" if p.kind == "text" else p.max if p.default != p.max else p.min


def off(p, on):
    if p.kind == "choice":
        return "none" if "none" in p.choice_ids else next(c for c in p.choice_ids if c not in (on, "auto", "custom", p.default))
    return (not on) if p.kind == "toggle" else 0


def test_details_switch_on_their_main_control():
    count = 0
    for ds, main, on in needs.rules():
        for d in ds:
            if P[d].kind == "toggle" and P[d].default:  # to switch it off needs nothing else
                continue
            v, n = resolve({d: other(P[d])})
            if main.endswith(".*"):
                assert v[on[0]] != D[on[0]], (d, main)
                continue
            assert not needs._is_off(v, main, P) and v[main] != D[main], (d, main, v[main])
            assert any(main in m["message"] or main == m.get("param") for m in n), (d, main, n)
            no = off(P[main], on)
            v, n = resolve({d: other(P[d]), main: no})
            assert v[main] == no, f"{main}={no} was asked for, {d} made it {v[main]}"
            count += 1
    assert count > 100, count


def test_a_colour_in_an_empty_slot():
    for s in SLOTS:
        if f"{s}.color" not in P or s in ("underwear", "undertop"):  # those are under the clothes; a note says so
            continue
        ch = api.create({"name": "Slot", "params": {f"{s}.color": "#c03050"}})
        if set(P[f"{s}.item"].choice_ids) <= {"auto", "none"}:  # the wardrobe has nothing for this place yet: that is said
            assert any(m["param"] == f"{s}.item" and m["level"] == "warning" for m in ch.notes), s
            continue
        assert any(w["control"] == f"{s}.item" or w["slot"].startswith(s) for w in api.worn(ch)), (s, ch[f"{s}.item"])
        v, _ = resolve({f"{s}.color": "#c03050", f"{s}.item": "none"})
        assert v[f"{s}.item"] == "none", s


def test_no_colour_is_forgotten():
    known = {d for ds, _, _ in needs.rules() for d in ds} | needs.ALONE
    lost = [k for k, p in P.items() if p.kind == "color" and k not in known and k.split(".")[0] not in SLOTS]
    assert not lost, f"add these to TABLE or ALONE in hm/needs.py: {lost}"


# ---------------------------------------------------------------- people
def test_random_people():
    a, b = api.randomize(seed=5), api.randomize(seed=5)
    assert a["params"] == b["params"] and a["params"] != api.randomize(seed=6)["params"]
    c = api.crowd(5, "medieval village", seed=2, sex="female")
    assert len({s["name"] for s in c}) == 5 and all(api.create(s)["identity.sex"] == 0 for s in c)
    x, y = api.create(a), api.create(api.randomize(seed=8))
    k = api.create(api.child(x, y, seed=1))
    assert k["identity.age"] >= 18
    m = api.create(api.mix(x, y, .5))
    assert abs(m["nose.width"] - (x["nose.width"] + y["nose.width"]) / 2) < .2
    refuses(api.crowd, n=2, theme="qwertzuiop")


# ---------------------------------------------------------------- examples, guide, requests
def test_examples():
    files = sorted((ROOT / "examples").glob("*.json"))
    assert len(files) >= 25
    for f in files:
        ch = api.create(f)
        assert not bad(ch.notes), (f.name, bad(ch.notes))
        assert json.loads(f.read_text(encoding="utf8"))["about"]


def test_guide_for_ais():
    from hm import cli, mcp

    text = (ROOT / "docs/AI_GUIDE.md").read_text(encoding="utf8")
    assert len(text.splitlines()) <= 250
    blocks = [json.loads(b) for b in re.findall(r"```json\n(.*?)```", text, re.S)]
    assert len(blocks) >= 8
    wrong = []
    for b in blocks:
        if "tool" in b:
            schema = mcp.TOOLS[b["tool"]]["inputSchema"]["properties"]
            wrong += [f"{b['tool']}: {k}" for k in b["arguments"] if k not in schema]
            parts = b["arguments"].get("variants", [])
        else:
            parts = [b["params"]]
        for x in parts:
            wrong += bad(resolve(x)[1])
    args = {a for t in mcp.TOOLS.values() for a in t["inputSchema"]["properties"]} - set(P)
    pairs = [p for line in text.splitlines() if line.startswith("|") for p in re.findall(r"`(\"[a-z_.]+\": [^`]+)`", line) if p.split('"')[1] not in args - {"clothes", "hair"}]
    assert len(pairs) >= 55, len(pairs)
    for p in pairs:
        wrong += [f"{p} -> {m}" for m in bad(resolve(json.loads("{" + p + "}"))[1])]
    for i in set(re.findall(r"`([a-z_]+\.[a-z_0-9]+)`", text)) - {"nodes.md"}:
        if i not in P and not i.endswith((".md", ".json", ".txt", ".bat", ".sh")):
            wrong.append(f"no control {i}")
    names = set(re.findall(r"`((?:create|edit|view|find|explain|export|random|mix|saved|job)_[a-z]+)`", text))
    wrong += [f"no tool {n}" for n in names if n not in mcp.TOOLS]
    for doc in ("README.md", "AGENTS.md", "docs/AI_GUIDE.md"):
        for c in re.findall(r"humanoid\.(?:bat|sh) ([a-z]+)", (ROOT / doc).read_text(encoding="utf8")):
            wrong += [] if callable(getattr(cli, c, None)) or c in ("list", "mcp", "studio") else [f"{doc}: no command {c}"]
        for link in re.findall(r"\]\(([^)#]+)\)", (ROOT / doc).read_text(encoding="utf8")):
            wrong += [] if link.startswith("http") or ((ROOT / doc).parent / link).exists() else [f"{doc}: no file {link}"]
    assert not wrong, "\n".join(wrong)


def test_requests_as_people_write_them():
    """tests/fresh_eyes.json: requests written without looking at the vocabulary, each with what has to come out. Under 2 % may be misread."""
    rows = json.loads((ROOT / "tests/fresh_eyes.json").read_text(encoding="utf8"))
    n, miss = 0, []
    base = {}
    for r in rows:
        if "changes" in r:
            b = base.setdefault(r["from"], api.create({"name": "Probe", "description": r["from"]}))
            c = r["changes"]
            ch = api.change(b, **c) if isinstance(c, dict) else api.change(b, c)
        else:
            ch = api.create({k: r[k] for k in ("name", "description", "params") if k in r})
        got = {w["slot"] for w in api.worn(ch)} if r.get("wears") else set()
        for k, want in r["want"].items():
            n += 1
            x = ch[k] if k in P else None
            if not (abs(x - want) <= .12 * max(1, (P[k].max - P[k].min) / 2) if isinstance(want, (int, float)) and not isinstance(want, bool) and x is not None else x == want):
                miss.append(f"{r.get('name') or r.get('changes')}: {k} is {x}, not {want}")
        for s in r.get("wears", []):
            n += 1
            if s not in got:
                miss.append(f"{r.get('name') or r.get('changes')}: nothing worn as {s}")
    print(f"   {len(rows)} requests, {n} facts, {len(miss)} misread ({100 * len(miss) / n:.1f} %)")
    for m in miss[:20]:
        print("     ", m[:200])
    assert len(miss) < .02 * n


def test_clothes_go_together():
    """One garment is named, the rest has to make sense: nobody loses the trousers, nobody wears two ties, no sneakers with a suit."""
    slots = lambda c: {x["slot"]: x["label"] for x in api.worn(c)}
    for i in range(16):
        for sex in ("female", "male"):
            for what in ({"top": "blue t-shirt"}, {"bottom": "black jeans"}, {"jacket": "black"}, {"shoes": "white sneakers"}):
                w = slots(api.create({"name": f"Dressed {i}", "params": {"sex": sex} | what}))
                assert "one_piece" in w or "bottom" in w and {"top", "mid"} & set(w), (i, sex, what, w)
    make = lambda sex="male", **p: api.create({"name": "Clothes", "params": {"sex": sex} | p})
    c = make(suit="navy", tie="red", shirt="white", shoes="brown leather")
    assert "neckwear" not in slots(c) and "top" not in slots(c) and "suit" in slots(c)["one_piece"].lower(), slots(c)
    assert c["dress.color3"] == registry.named_color("red"), c["dress.color3"]
    c = make(clothes="black suit over a white t-shirt")
    assert "one_piece" not in slots(c) and {"outer", "top", "bottom"} <= set(slots(c)), slots(c)
    c = make(armor="plate armor")
    assert "sneaker" not in str(slots(c)).lower() and "head" not in slots(c), slots(c)
    c = make(clothes="all black")
    black = registry.named_color("black")
    assert black in (c["top.color"], c["layer.color"]) and c["bottom.color"] == c["shoes.color"] == black, slots(c)
    for text in ("green clothes", "dark clothes", "colourful clothes"):
        c = make(outfit=text)
        assert "one_piece" not in slots(c) and (c["top.color"] or c["layer.color"]) and c["bottom.color"], (text, slots(c))
    assert "bottom" in slots(make("female", clothes="red tracksuit")) and registry.named_color("red") in [make("female", clothes="red tracksuit")[k] for k in ("layer.color", "jacket.color")]
    c = make("female", outfit="mma fighter")
    assert {"sports_bra", "rash_guard"} & {x["item"] for x in api.worn(c)}, slots(c)
    c = api.create({"name": "Black", "description": "a mysterious woman in black with red lips"})
    assert c["identity.african"] == 0 or "chance decided" in str(c.notes), c.notes  # "in black" says nothing about her ancestry
    assert registry.named_color("black") in (c["top.color"], c["dress.color"], c["layer.color"]), c.values


# ---------------------------------------------------------------- the command line and pictures
def run(*args, code=0):
    r = subprocess.run([sys.executable, "-P", "-m", "hm", *args], capture_output=True, text=True, encoding="utf8", cwd=TMP, env=os.environ | {"PYTHONPATH": str(ROOT), "PYTHONIOENCODING": "utf8"}, stdin=subprocess.DEVNULL, timeout=120)
    assert r.returncode == code, (args, r.returncode, r.stdout[-600:], r.stderr[-900:])
    return r.stdout


def test_grey_temples_fit_everybody():
    """One man turns grey at 30, another at 50: "grey temples" is the same look on both."""
    from hm.hair import options

    for age in (35, 48, 63):
        for n in ("Victor", "Ada", "Tom", "Ruth"):
            ch = api.create(f"{age} year old with black hair and grey temples", name=n)
            assert .1 < options.grey_share(ch, ch["hair.grey"]) < .2, (age, n, ch["hair.grey"])
            assert api.create(ch.spec())["hair.grey"] == ch["hair.grey"]


def test_a_change_is_drawn():
    """What is kept between two pictures never shows: a person changed after a picture looks exactly like one made that way."""
    import numpy as np
    from PIL import Image

    def shot(ch, n, view="full"):
        api.picture(ch, TMP / f"{n}.png", view=view, tier=4, size=(220, 330))
        return np.asarray(Image.open(TMP / f"{n}.png").convert("RGB"), int)

    a = api.create({"name": "Redd", "params": {"clothes": "red t-shirt, blue jeans", "hair": "short brown hair"}})
    first = {x: shot(a, f"first_{x}", x) for x in ("full", "face")}
    for i, words in enumerate(("make the t-shirt green", "dirtier clothes", "blond hair", "a big scar on the left cheek")):
        b, view = api.change(a, words), "face" if "scar" in words else "full"
        new, fresh = shot(b, f"b{i}", view), shot(api.create(b.spec()), f"c{i}", view)
        assert np.abs(new - first[view]).max() > 8, words
        assert (np.abs(new - fresh).max(2) > 2).sum() < 10, (words, int((np.abs(new - fresh).max(2) > 2).sum()))


def test_low_poly_moves():
    """The low-poly figure has short legs and a big head: its bones must sit in those, or every animation tears it apart."""
    import numpy as np
    from hm.export import validate

    for style in ("chibi", "adventure"):
        ch = api.create({"name": f"Low {style}", "params": {"low_poly.style": style, "clothes": "t-shirt, jeans, sneakers"}})
        r = api.export(ch, TMP / style, tiers=[5], formats=["glb"], animations="walk")
        assert r["ok"] and not any("apart" in w for w in r["warnings"]), r["warnings"]
        g = validate.Glb(next((TMP / style).glob("*.glb")))
        js, W = g.js, g.nodes()
        joints = js["skins"][0]["joints"]
        P, _, p = g.skinned(next(i for i, x in enumerate(js["nodes"]) if "mesh" in x))[0]
        J, w = g.accessor(p["attributes"]["JOINTS_0"], True), g.accessor(p["attributes"]["WEIGHTS_0"], True)
        top = J[np.arange(len(J)), w.argmax(1)]
        for bone in ("head", "left_hand", "right_hand", "left_knee", "left_foot"):
            k = next(i for i, j in enumerate(joints) if js["nodes"][j]["name"] == bone)
            m, at = P[top == k], W[joints[k]][:3, 3]
            assert len(m) and (at > m.min(0) - .06).all() and (at < m.max(0) + .06).all(), (style, bone, at, m.min(0), m.max(0))


def test_sprites():
    """Several movements in one sheet: one scale, the feet on one line, nothing cut off at the edge of a cell"""
    import numpy as np
    from PIL import Image

    with tempfile.TemporaryDirectory() as t:
        r = api.sprites("a knight", "walk, jump", pathlib.Path(t) / "k.png", tall=96, tier=5, moments=4)
        S, a = r["sprites"], np.asarray(Image.open(r["file"]))[..., 3] > 40
        assert set(S["clips"]) == {"walk", "jump_start", "jump_air", "jump_land"} and S["frames"] == 4 * len(S["clips"]), S
        (w, h), n = S["cell"], S["columns"]
        for k, c in S["clips"].items():
            for i in range(c["first"], c["first"] + c["frames"]):
                p = a[i // n * h:(i // n + 1) * h, i % n * w:(i % n + 1) * w]
                assert p.any() and not (p[0].any() or p[-1].any() or p[:, 0].any() or p[:, -1].any()), (k, i)
                assert k != "walk" or abs(int(np.nonzero(p.any(1))[0].max()) - S["ground_y"]) <= 3, (k, i, S["ground_y"])


def test_words_under_any_name():
    """{"about": "a woman, 56"} was taken for a label and gave a person of 28 without a word"""
    for k in ("description", "text", "prompt", "describe", "about", "summary", "person", "appearance", "params", "humanoid"):
        ch = api.create({k: "a woman, 56, grey hair", "seed": 3})
        assert ch.values["identity.age"] == 56 and ch.values["identity.sex"] < .5, (k, ch.values["identity.age"])
    assert api.create({"about": "a woman, 56", "params": {"identity.age": 30}}).values["identity.age"] == 30


def test_cut_out():
    """Pictures for the game itself: a portrait without a background, and a sprite sheet with cells of the same size"""
    import numpy as np
    from PIL import Image

    ch = api.create({"name": "Cut", "params": {"hair": "long red", "glasses": "round", "clothes": "green sweater, jeans"}})
    r = api.picture(ch, TMP / "cut.jpg", ["portrait:20"], tier=4, size=(240, 300), engine="quick", transparent=True)
    assert r["file"].endswith("cut.png"), r["file"]  # a JPEG has no transparency
    a = np.asarray(Image.open(r["file"]))
    assert a.shape == (300, 240, 4) and a[0, 0, 3] == 0 and a[-1, 120, 3] == 255 and .2 < (a[..., 3] > 127).mean() < .9
    edge = (a[..., 3] > 20) & (a[..., 3] < 235)
    assert edge.sum() > 200 and a[edge][:, :3].mean() > 25, "the edge must have the colours of the person and not those of a dark background"
    r = api.film(ch, "walk", TMP / "walk.png", tier=5, size=(96, 128), frames=6, transparent=True)
    a, g = np.asarray(Image.open(r["file"])), r["sprites"]
    assert g["cell"] == [96, 128] and g["frames"] == 6 and a.shape == (128 * g["rows"], 96 * g["columns"], 4), (g, a.shape)
    cells = [a[i // g["columns"] * 128:][:128, i % g["columns"] * 96:][:, :96, 3] for i in range(6)]
    assert all((c > 127).mean() > .05 and not c[0].any() and not c[:, 0].any() and not c[:, -1].any() for c in cells), "somebody touches the edge of a cell"
    assert (cells[0] != cells[1]).any()


def test_command_line():
    d = json.loads(run("make", "young woman, red curly hair, freckles", "--name", "Cli", "--fast", "--json"))
    assert pathlib.Path(d["file"]).exists() and api.create(d["file"])["hair.color"] == "red", d
    run("make", "Cli", "--set", "nose=wider", "--fast")
    assert api.create("Cli")["nose.width"] > 0
    run("make", "--set", "flubber=3", "--name", "Bad", "--fast", "--strict", code=1)
    assert json.loads(run("find", "red dress", "--kind", "clothes", "--json"))
    assert "nose.width" in run("info", "nose.width")
    assert "humanoid-maker" in run("doctor")


def test_pictures():
    import numpy as np
    from PIL import Image

    a = api.create({"name": "Pic", "params": {"sex": "female", "age": 30, "hair": "red bob", "clothes": ["black hoodie", "blue jeans"]}})
    t = time.time()
    r = api.picture(a, TMP / "pic.jpg", ["portrait:20", "full"], tier=4, size=(300, 360), engine="quick", labels=True)
    im = np.asarray(Image.open(r["file"]).convert("RGB"), float)
    assert im.shape[1] >= 600 and im.std() > 15, (im.shape, im.std())
    b = api.lineup([a, api.change(a, hair="long black")], TMP / "two.jpg", labels=["red", "black"], tier=4, size=(240, 300))
    im = np.asarray(Image.open(b["file"]).convert("RGB"), float)
    assert abs(im[:, :240].mean() - im[:, -240:].mean()) > .5
    print(f"   {time.time() - t:.0f} s for two pictures of two people")


def main():
    names = [a for a in sys.argv[1:] if not a.startswith("-")]
    tests = [(k, f) for k, f in globals().items() if k.startswith("test_") and (any(n in k for n in names) if names else k != "test_pictures" or "--pictures" in sys.argv)]
    failed = 0
    for k, f in tests:
        t = time.time()
        try:
            f()
            print(f"ok      {k[5:]} ({time.time() - t:.1f} s)", flush=True)
        except Exception as e:
            failed += 1
            last = traceback.extract_tb(e.__traceback__)[-1]
            print(f"FAILED  {k[5:]} ({time.time() - t:.1f} s): {type(e).__name__} {str(e)[:900]}\n        {last.filename}:{last.lineno}", flush=True)
    shutil.rmtree(TMP, ignore_errors=True)
    print("all passed" if not failed else f"{failed} failed")
    return failed


if __name__ == "__main__":
    sys.exit(1 if main() else 0)
