"""The command line: python -m hm <command> (or humanoid <command>).

    humanoid make tall old fisherman, grey beard, yellow raincoat
    humanoid look Fisherman --views portrait:25 full
    humanoid export Fisherman --engine unity -o C:/game/Assets/Fisherman
    humanoid find red dress --kind clothes

A person is given as a .json file, as JSON text, as the name of a preset or of a saved person, or in plain words.
--json prints one JSON object for programs. Exit codes: 0 done, 1 it could not be done (the message says why), 2 wrong command line.
"""
from __future__ import annotations

import argparse
import json
import os
import pathlib
import sys

EPILOG = "A person is a .json file, JSON text, a preset, a saved name, or plain words. Every command understands --json. More: README.md and docs/AI_GUIDE.md"


def _value(t):
    """'0.3' -> 0.3, 'true' -> True, '[1,2]' -> list, everything else stays text"""
    try:
        return json.loads(t)
    except ValueError:
        return t


def _pairs(rows, what="--set"):
    out = {}
    for r in rows or ():
        k, eq, v = r.partition("=")
        if not eq or not k.strip():
            raise SystemExit(f"{what} needs name=value, for example {what} nose.width=0.3 (got '{r}').")
        out[k.strip()] = _value(v.strip())
    return out


def _who(a):
    """The person the command is about: words of the command line, and --set on top"""
    from . import api

    text = " ".join(a.who).strip()
    if text == "-":
        text = sys.stdin.read()
    ch = api.create(text or None, **_pairs(getattr(a, "set", None)))
    if a.command != "make" and any("was read as a name" in m["message"] for m in ch.notes):  # a slip of the pen must not export a stranger
        from .mcp import unknown

        raise api.HumanoidError(unknown(text).replace("Make one with create_humanoid.", "Make one with: humanoid make \"tall old fisherman, grey beard\"."))
    if getattr(a, "name", None):
        ch.name = a.name
    if getattr(a, "seed", None) is not None and not hasattr(a, "n"):
        ch = api.create(ch.spec() | {"seed": a.seed})
    return ch


def _notes(notes):
    order = {"error": 0, "warning": 1, "info": 2}
    return sorted([dict(m) for m in notes], key=lambda m: order.get(m["level"], 3))


def _facts(f, indent="  "):
    """describe() for people"""
    x = f["facts"]
    out = [f"{f['name']}: {(x.get('being', '') + ' ' + x['sex']).strip()}, {x['age']}" + (f", {x['ancestry']}" if x["ancestry"] != "does not show" else "")]
    size = f"{x['height_cm']:.0f} cm ({x['height_ft']})" + (f", {x['weight_kg']} kg ({x['weight_lb']} lb)" if "weight_kg" in x else "") + f", BMI {x['bmi']}"
    m = x.get("measurements_cm") or {}
    if m:
        size += "; " + ", ".join(f"{k.replace('_', ' ')} {v:.0f}" for k, v in m.items() if k in ("chest", "waist", "hips")) + " cm"
    out.append(size)
    hair = x["hair"]
    look = [f"skin {x['skin']}", f"eyes {x['eyes']}", f"hair {hair['style']}, {hair['colour']}"]
    look += [f"{k.replace('_', ' ')} {x[k]}" for k in ("beard", "makeup", "face_paint", "nails") if k in x]
    out.append("; ".join(look))
    if x.get("special"):
        out.append("special: " + "; ".join(x["special"]))
    if x.get("wearing"):
        out.append("wears " + ", ".join(f"{w['label']} ({w['colour']})" if w.get("colour") and w["colour"] != "as made" else w["label"] for w in x["wearing"]) + (f" ({x['clothes_are']})" if x.get("clothes_are") else ""))
    for k, v in x.items():
        if k in ("marks", "tattoos", "mood", "pose", "scars") and v:
            out.append(f"{k}: {', '.join(map(str, v)) if isinstance(v, (list, tuple)) else v}")
    return ("\n" + indent).join(out)


def _say_notes(notes, all_=False):
    for m in _notes(notes):
        if m["level"] != "info" or all_:
            print(f"  {m['level']}: {m['message']}")


def _out(a, data, text):
    if a.json:
        print(json.dumps(data, ensure_ascii=False, indent=1, default=str))
    else:
        text()


def _progress(a):
    if a.json or not sys.stderr.isatty():
        return None
    return lambda f, t: print(f"\r  {f * 100:3.0f}%  {t:<44}", end="" if f < 1 else "\n", file=sys.stderr, flush=True)


# ---------------------------------------------------------------- commands
def make(a):
    from . import api

    ch = _who(a)
    d = api.describe(ch, measure=not a.fast)
    f = api.save(ch, a.out)

    def text():
        print(_facts(d))
        _say_notes(ch.notes, a.verbose)
        print(f"  saved {f}\n  next: humanoid look \"{ch.name}\"    humanoid export \"{ch.name}\" --engine unity")

    _out(a, {"file": f, "spec": ch.spec()} | d | {"notes": _notes(ch.notes)}, text)
    return 1 if a.strict and any(m["level"] != "info" for m in ch.notes) else 0


def look(a):
    from . import api

    ch = _who(a)
    w, _, h = a.size.lower().partition("x")
    if not (w.isdigit() and h.isdigit()):
        raise SystemExit("--size needs WIDTHxHEIGHT, for example 900x1100.")
    out = a.out or api.home() / "pictures" / f"{api.file_name(ch.name)}.jpg"
    r = api.picture(ch, out, views=a.views, tier=a.tier, light=a.light, size=(int(w), int(h)), samples=a.samples, engine="quick" if a.quick else "blender", progress=_progress(a), transparent=a.transparent)

    def text():
        _say_notes(ch.notes)
        for m in r["warnings"]:
            print(f"  warning: {m}")
        print(f"{r['file']}\n  tier {r['tier']} ({r['tier_name']}), {r['triangles']:,} triangles" + (f", {r['hairs']:,} hairs" if r["hairs"] else "") + f", {r['engine']}, {r['seconds']['total']:.0f} s")

    _out(a, r | {"notes": _notes(ch.notes)}, text)
    return 0


def film(a):
    from . import api

    ch = _who(a)
    w, _, h = a.size.lower().partition("x")
    if not (w.isdigit() and h.isdigit()):
        raise SystemExit("--size needs WIDTHxHEIGHT, for example 540x720.")
    r = api.film(ch, a.motion, a.out, says=a.says, mood=a.mood, view=a.view, tier=a.tier, light=a.light, size=(int(w), int(h)), frames=a.moments, progress=_progress(a), transparent=a.transparent)

    def text():
        _say_notes(ch.notes)
        for m in r["warnings"]:
            print(f"  warning: {m}")
        print("\n".join(r["files"]) + f"\n  {r['label']} ({r['motion']}), {r['seconds']} s{', a loop' if r['loop'] else ''}" + (f", {r['speed']} m/s" if r["speed"] else "") + f", tier {r['tier']}, {r['took']:.0f} s")

    _out(a, r | {"notes": _notes(ch.notes)}, text)
    return 0


def export(a):
    from . import api

    ch = _who(a)
    opts = _pairs(a.opt, "--opt")
    if a.animations:
        opts["animations"] = "all" if a.animations == ["all"] else tuple(t for x in a.animations for t in str(x).replace(",", " ").split())
    tiers = [t for x in a.tiers or () for t in str(x).replace(",", " ").split()]
    formats = [t for x in a.formats or () for t in str(x).replace(",", " ").split()]
    r = api.export(ch, a.out, engine=a.engine, tiers=tiers or None, formats=formats or None, progress=_progress(a), **opts)

    def text():
        _say_notes(ch.notes)
        for m in r["warnings"]:
            print(f"  warning: {m if isinstance(m, str) else m.get('message', m)}")
        print(r["folder"])
        for f in r.get("files", ()):
            t = f.get("triangles")
            print(f"  {pathlib.Path(f['file']).name:<40} {f.get('bytes', 0) / 2**20:7.1f} MB" + (f"  {t:>9,} triangles" if isinstance(t, int) else ""))

    _out(a, r | {"notes": _notes(ch.notes)}, text)
    return 0


def random(a):
    from . import api

    wishes = _pairs(a.wish, "--wish")
    like = " ".join(a.who).strip() or None
    specs = api.crowd(a.n, theme=a.theme, seed=a.seed, **wishes) if a.theme else api.alike(a.n, like, a.seed, **wishes) if like and a.n > 1 else [api.randomize(None if a.seed is None else a.seed + i, like=like, **wishes) for i in range(a.n)]
    folder = pathlib.Path(a.out).expanduser() if a.out else api.home() / "characters"
    rows = []
    for s in specs:
        ch = api.create(s)
        rows.append({"name": ch.name, "file": api.save(ch, folder / f"{api.file_name(ch.name)}.json"), "facts": api.describe(ch, measure=False)["facts"]})

    def text():
        for r in rows:
            x = r["facts"]
            print(f"{r['name']}: {(x.get('being', '') + ' ' + x['sex']).strip()}, {x['age']}, {x['ancestry']}, {x['height_cm']:.0f} cm, BMI {x['bmi']}\n  {r['file']}")

    _out(a, {"people": rows}, text)
    return 0


def mix(a):
    from . import api

    x, y = api.create(a.first), api.create(a.second)
    for text, ch in ((a.first, x), (a.second, y)):  # a slip of the pen must not mix in a stranger
        if any("was read as a name" in m["message"] for m in ch.notes):
            from .mcp import unknown

            raise api.HumanoidError(unknown(text).replace("Make one with create_humanoid.", "Describe the person instead, for example \"tall old fisherman, grey beard\"."))
    s = api.child(x, y, a.seed or 0) if a.child else api.mix(x, y, a.amount)
    ch = api.create(s)
    if a.name:
        ch.name = a.name
    d = api.describe(ch, measure=False)
    f = api.save(ch, a.out)

    def text():
        print(_facts(d))
        print(f"  saved {f}")

    _out(a, {"file": f, "spec": ch.spec()} | d, text)
    return 0


def _row(r):
    if "min" in r:
        ends = f"{r['min']:g} {r.get('minus') or 'least'} .. {r['max']:g} {r.get('plus') or 'most'}"
        return f"{r['id']:<28} {r['label']:<30} {ends}"
    if r.get("section"):
        fit = r.get("matching_options") or [o["id"] if isinstance(o, dict) else o for o in r.get("options", ())][:6]
        return f"{r['id']:<28} {r['label']:<30} {r['kind']}" + (f": {', '.join(map(str, fit))}" if fit else "")
    return f"{r['id']:<28} {r['label']:<34} " + (f"[{r['slot']}] " if r.get("slot") else "") + ", ".join(r.get("tags", ())[:5]) + "   " + " ".join(f"{k}={v}" for k, v in r.get("set", {}).items())


def find(a):
    from . import api

    q = " ".join(a.words)
    more = {k: getattr(a, k) for k in ("slot", "section", "tag", "sex") if getattr(a, k)}
    kind = a.kind
    r = api.find(q, kind=kind or "controls", limit=a.n, **more)
    also = [] if kind or more or not q else api.find(q, kind="clothes", limit=4)
    also = [x for x in also if x.get("score", 0) >= .75]

    def text():
        for x in r:
            print(_row(x))
        if also:
            print("clothes:")
            for x in also:
                print("  " + _row(x))
        if not r and not also:
            print(f"Nothing found for '{q}'. Kinds to search in: {', '.join(api.kinds())}.")

    _out(a, {"query": q, "kind": kind or "controls", "results": r} | ({"clothes": also} if also else {}), text)
    return 0 if r or also else 1


def info(a):
    from . import api, registry

    q = " ".join(a.who).strip()
    try:
        c = api.control(q)
    except api.HumanoidError:
        c = None
    if c is None:
        ch = _who(a)
        d = api.describe(ch)
        _out(a, {"spec": ch.spec()} | d | {"notes": _notes(ch.notes)}, lambda: (print(_facts(d)), print("  " + "  ".join(f"{k}={v}" for k, v in registry.compact(ch.values).items())), _say_notes(ch.notes, True)))
        return 0

    def text():
        print(f"{c['id']}  ({c['kind']}, {c['section']} / {c['group']})\n  {c['label']}" + (f". {c['tip']}" if c.get("tip") else ""))
        if "min" in c:
            print(f"  from {c['min']:g} ({c.get('minus') or 'least'}) to {c['max']:g} ({c.get('plus') or 'most'}), default {c['default']:g} {c.get('unit', '')}")
        for o in c.get("options", ()):
            print(f"  {o['id']:<28} {o['label']}" + (f"   ({', '.join(o['tags'])})" if o.get("tags") else ""))
        if c.get("aliases"):
            print(f"  also called: {', '.join(c['aliases'])}")
        if c.get("related"):
            print(f"  next to it: {', '.join(c['related'][:12])}")

    _out(a, c, text)
    return 0


def list_(a):
    from . import api

    if not a.kind:
        k = api.kinds()
        _out(a, {"kinds": k, "saved": api.saved()}, lambda: [print(f"{n:<18} {c}") for n, c in k.items()] + [print("\nsaved people: " + (", ".join(s["name"] for s in api.saved()) or "none yet")), print("humanoid list clothes --slot hat    humanoid find red dress --kind clothes")])
        return 0
    if a.kind in ("saved", "people", "characters"):
        s = api.saved()
        _out(a, {"saved": s}, lambda: [print(f"{x['name']:<28} {x['changed']}  {x['file']}") for x in s])
        return 0
    r = api.find("", kind=a.kind, limit=a.n or 5000, **({"slot": a.slot} if a.slot else {}))
    _out(a, {"kind": a.kind, "results": r}, lambda: [print(_row(x)) for x in r])
    return 0


def studio(a):
    from .api import HumanoidError

    try:
        from . import studio as st
    except ImportError as e:
        raise HumanoidError(f"The studio is not part of this copy ({e}). Everything else works: humanoid look, humanoid export.") from None
    run = next((getattr(st, n) for n in ("main", "run", "serve", "start") if callable(getattr(st, n, None))), None)
    if run is None:
        import importlib

        for name in ("__main__", "server", "app"):
            try:
                m = importlib.import_module(f"{st.__name__}.{name}")
            except ImportError:
                continue
            run = next((getattr(m, n) for n in ("main", "run", "serve", "start") if callable(getattr(m, n, None))), None)
            if run:
                break
    if run is None:
        raise HumanoidError("The studio cannot be started: hm/studio has no main().")
    argv = (["--port", str(a.port)] if a.port else []) + (["--no-browser"] if a.no_browser else [])
    try:
        r = run(argv)
    except TypeError:
        r = run(**({"port": a.port} if a.port else {}))
    return int(r or 0)


def mcp(a):
    from .mcp import main as run

    return int(run() or 0)


def doctor(a):
    from . import api

    rows = []

    def check(name, ok, says, without=""):
        rows.append({"part": name, "ok": ok, "says": says} | ({"without_it": without} if without and not ok else {}))

    check("python", sys.version_info >= (3, 11), f"{sys.version.split()[0]} at {sys.executable}", "Python 3.11 or newer is needed.")
    import importlib

    for m, pip, why in (("numpy", "numpy", "nothing works"), ("scipy", "scipy", "nothing works"), ("numba", "numba", "nothing works"), ("PIL", "pillow", "no pictures and no textures"), ("cv2", "opencv-python-headless", "no textures")):
        try:
            v = importlib.import_module(m)
            check(pip, True, getattr(v, "__version__", "found"))
        except ImportError as e:
            check(pip, False, str(e), f"{why}. Install it: {sys.executable} -m pip install {pip}")
    base = api.ROOT / "data" / "base"
    n = len(list(base.glob("*.npz"))) if base.is_dir() else 0
    check("body data", n > 0, f"{n} files in {base}", "The folder data/base is missing: copy the whole project folder again.")
    try:
        k = api.kinds()
        check("library", k["controls"] > 100, f"{k['controls']} controls, {k['clothes']} clothes, {k['hairstyles']} hairstyles, {k['makeup']} make-up looks, {k['presets']} presets")
    except Exception as e:  # noqa: BLE001 - a doctor reports, it does not crash
        check("library", False, f"{type(e).__name__}: {e}", "The controls could not be read.")
    from . import render

    b = render.find_blender()
    check("blender", bool(b), str(b or "not found"), "Quick pictures, glb and vrm still work. Path traced pictures (tier 1), fbx, blend and abc need Blender 5.1 or newer from blender.org, or HM_BLENDER=<path of the program>.")
    try:
        from . import room

        f = room.free()
        g = f.get("graphics")
        check("graphics card", g is not None, f"NVIDIA, {g:.1f} GB free" if g is not None else "no NVIDIA card found", "Blender then renders on the processor: slower, same pictures.")
        check("memory", f["memory"] > 4, f"{f['memory']:.1f} GB free", "Tier 1 needs about 6 GB. Close something, or use tiers 2 to 5.")
        check("disk", f["disk"] > 2, f"{f['disk']:.1f} GB free for temporary files", "Pictures and exports need up to 2 GB while they are made.")
    except Exception as e:  # noqa: BLE001
        check("room", False, f"{type(e).__name__}: {e}")
    try:
        d = api.home()
        t = d / ".write_test"
        t.write_text("x")
        t.unlink()
        check("your folder", True, str(d))
    except OSError as e:
        check("your folder", False, str(e), "Set HM_HOME to a folder that can be written.")
    root = api.ROOT
    import os

    site = root / ".venv" / "Lib" / "site-packages"
    moved = site.is_dir() and not str(sys.executable).startswith(str(root / ".venv"))  # started by humanoid.bat after the folder was moved
    server = {"command": str(sys.executable), "args": ["-P", "-m", "hm", "mcp"], "env": {"PYTHONPATH": os.pathsep.join([str(root)] + ([str(site)] if moved else []))}}
    bad = [r for r in rows if not r["ok"]]
    vital = [r for r in bad if r["part"] in ("python", "numpy", "scipy", "numba", "pillow", "opencv-python-headless", "body data", "library")]

    def text():
        for r in rows:
            print(f"{'ok     ' if r['ok'] else 'MISSING'} {r['part']:<24} {r['says']}")
            if r.get("without_it"):
                print(f"{'':<33}{r['without_it']}")
        print("\nEverything is there." if not bad else "\nIt cannot run yet." if vital else "\nReady, with the limits named above.")
        print("MCP server for an AI:\n" + json.dumps({"mcpServers": {"humanoid-maker": server}}, indent=1))

    _out(a, {"ok": not vital, "checks": rows, "mcp": {"mcpServers": {"humanoid-maker": server}}}, text)
    return 1 if vital else 0


# ---------------------------------------------------------------- the parser
class _Parser(argparse.ArgumentParser):
    def error(self, message):
        import difflib

        m = message
        if "invalid choice" in message and self.prog.count(" ") == 0:
            typed = message.split("'")[1] if "'" in message else ""
            near = difflib.get_close_matches(typed, COMMANDS, 2, .4)
            m = f"There is no command '{typed}'." + (f" Did you mean {' or '.join(near)}?" if near else "") + f" Commands: {', '.join(COMMANDS)}."
        print(f"{self.prog}: {m}\nHelp: {self.prog} --help", file=sys.stderr)
        raise SystemExit(2)


def _parser():
    p = _Parser(prog="humanoid", description="Realistic humans for games: make, look, export.", epilog=EPILOG, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", metavar="command", parser_class=_Parser)

    def cmd(name, fn, text, who=False, example=""):
        c = sub.add_parser(name, help=text, description=text, epilog=f"Example: {example}" if example else None)
        c.set_defaults(fn=fn)
        c.add_argument("--json", action="store_true", help="print one JSON object")
        if who:
            c.add_argument("who", nargs="*", help="a .json file, JSON text, a preset, a saved name or plain words ('-' reads from the input)")
            c.add_argument("--set", action="append", metavar="NAME=VALUE", help="change a control, for example nose.width=0.3 or hair=\"short red\" (can be repeated)")
        return c

    c = cmd("make", make, "Make a person, save the spec and print the facts", True, "humanoid make tall old fisherman, grey beard, yellow raincoat")
    c.add_argument("-o", "--out", help="file or folder for the spec (otherwise my_humanoids/characters)")
    c.add_argument("--name")
    c.add_argument("--seed", type=int)
    c.add_argument("--fast", action="store_true", help="without weight and tape measurements")
    c.add_argument("--strict", action="store_true", help="exit code 1 when there is any warning: something was not understood or could not be done")
    c.add_argument("-v", "--verbose", action="store_true", help="also show how plain words were read")
    c = cmd("look", look, "Take pictures of a person", True, "humanoid look Fisherman --views portrait:25 full --light dramatic")
    c.add_argument("--transparent", action="store_true", help="a .png without a background, for dialogue boxes and icons")
    c.add_argument("-o", "--out", help="picture file, .jpg or .png")
    c.add_argument("--views", nargs="+", default=["portrait:20", "full:20"], help="full upper_body portrait head face closeup eyes eye mouth nose cheek ear hair hands feet legs, each with :angle, for example portrait:35 or full:back")
    c.add_argument("--tier", default=2, help="1 cinematic, 2 realistic, 3 semi-realistic, 4 medium, 5 low poly")
    c.add_argument("--light", default="studio", help="studio beauty dramatic outdoor overcast forest night_city flat")
    c.add_argument("--size", default="900x1100", help="of one view")
    c.add_argument("--samples", type=int, default=64)
    c.add_argument("--quick", action="store_true", help="preview without Blender, in seconds")
    c = cmd("film", film, "Watch a person move or speak: a film, or moments side by side", True, "humanoid film Fisherman --motion walk -o walk.mp4")
    c.add_argument("-m", "--motion", help="a clip: idle walk jog sword_slash sit_down wave ... (humanoid list motions)")
    c.add_argument("--says", help="words to speak, for example \"Hello there!\"")
    c.add_argument("--mood", help="happy angry sad scared ...")
    c.add_argument("-o", "--out", nargs="+", help=".mp4 .webm .webp .gif, or .jpg .png for a row of moments; several files are possible")
    c.add_argument("--view", help="full:30, full:side, portrait:20, face:15 ...")
    c.add_argument("--tier", default=3, help="2 realistic, 3 semi-realistic, 4 medium, 5 low poly")
    c.add_argument("--light", default="studio", help="studio beauty dramatic outdoor overcast forest night_city flat")
    c.add_argument("--size", default="540x720")
    c.add_argument("--moments", type=int, default=8, help="pictures in a row of moments")
    c.add_argument("--transparent", action="store_true", help="a sprite sheet: the moments without a background in cells of the same size (.png)")
    c = cmd("export", export, "Write files for a game engine", True, "humanoid export Fisherman --engine unity -o C:/game/Assets/Fisherman")
    c.add_argument("-o", "--out", help="folder")
    c.add_argument("--engine", help="unity unreal godot vrm three babylon roblox blender; leave out for a plain glb")
    c.add_argument("--tiers", nargs="+", help="1 to 5, one file for each, for example 2 3 4")
    c.add_argument("--formats", nargs="+", help="glb vrm fbx blend abc usdz obj")
    c.add_argument("--animations", nargs="+", help="motion clips to put into the files: idle walk jog ..., starter (the 21 most games need) or all")
    c.add_argument("--opt", action="append", metavar="NAME=VALUE", help="more options: rest_pose=t naming=unity lods=nodes max_texture=1024 texture_format=webp morphs=false face_texture=4096 merge=none (every garment a mesh of its own) says=\"Halt! | Who goes there?\" ...")
    c = cmd("random", random, "New people out of the blue", False, "humanoid random -n 5 --theme medieval --seed 7")
    c.add_argument("who", nargs="*", help="make them like this person")
    c.add_argument("-n", type=int, default=1, help="how many")
    c.add_argument("--seed", type=int)
    c.add_argument("--theme", help="for a crowd that belongs together, a place, a time or both: \"medieval village\", \"street market in 1890\", \"harbour 1700\", \"army 1965\", hospital, \"space crew\"")
    c.add_argument("--wish", action="append", metavar="NAME=VALUE", help="what must be true for all, for example age=60")
    c.add_argument("-o", "--out", help="folder")
    c = cmd("mix", mix, "A person between two people, or their child", False, "humanoid mix Anna Ben --amount 0.3")
    c.add_argument("first")
    c.add_argument("second")
    c.add_argument("--amount", type=float, default=.5, help="0 = the first, 1 = the second")
    c.add_argument("--child", action="store_true", help="a grown-up child of the two")
    c.add_argument("--seed", type=int)
    c.add_argument("--name")
    c.add_argument("-o", "--out")
    c = cmd("find", find, "Search controls, clothes, hairstyles, make-up, poses ...", False, "humanoid find red dress --kind clothes")
    c.add_argument("words", nargs="*")
    c.add_argument("--kind", help="controls clothes outfits hairstyles beards brows lashes makeup facepaint tattoos poses moods presets motions fabrics patterns ...")
    c.add_argument("--slot", help="for clothes: top bottom dress jacket shoes hat ...")
    c.add_argument("--section", help="for controls: Body Face Eyes Skin Makeup Hair Clothes Marks ...")
    c.add_argument("--tag")
    c.add_argument("--sex", help="clothes made for women or men")
    c.add_argument("-n", type=int, default=12, help="how many results")
    cmd("info", info, "Everything about one control, or the facts about a person", True, "humanoid info hair.style")
    c = cmd("list", list_, "What there is", False, "humanoid list hairstyles")
    c.add_argument("kind", nargs="?")
    c.add_argument("--slot")
    c.add_argument("-n", type=int)
    c = cmd("studio", studio, "Open the studio with all sliders in the browser")
    c.add_argument("--port", type=int)
    c.add_argument("--no-browser", action="store_true")
    cmd("mcp", mcp, "Start the MCP server for AIs (talks over standard input and output)")
    cmd("doctor", doctor, "Check what is installed and what works without the rest")
    return p


COMMANDS = ["make", "look", "film", "export", "random", "mix", "find", "info", "list", "studio", "mcp", "doctor"]


def main(argv=None):
    for s in (sys.stdout, sys.stderr):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    argv = list(sys.argv[1:] if argv is None else argv)
    p = _parser()
    if not argv:
        p.print_help()
        return 0
    a = p.parse_args(argv)
    if not getattr(a, "fn", None):
        p.print_help()
        return 2
    from .api import HumanoidError

    try:
        return a.fn(a)
    except SystemExit as e:
        if isinstance(e.code, str):
            print(f"humanoid {a.command}: {e.code}", file=sys.stderr)
            return 2
        raise
    except (HumanoidError, FileNotFoundError, PermissionError) as e:
        if a.json:
            print(json.dumps({"error": str(e)}, ensure_ascii=False))
        else:
            print(f"humanoid {a.command}: {e}", file=sys.stderr)
        return 1
    except BrokenPipeError:
        os._exit(0)
    except KeyboardInterrupt:
        print("stopped", file=sys.stderr)
        return 130
    except Exception as e:  # noqa: BLE001 - the last line of defence: one plain sentence, details on request
        if os.environ.get("HM_DEBUG"):
            raise
        print(json.dumps({"error": f"{type(e).__name__}: {e}"}) if a.json else f"humanoid {a.command}: {type(e).__name__}: {e}\nThis is a mistake in the program. HM_DEBUG=1 shows where.", file=sys.stdout if a.json else sys.stderr)
        return 1
