"""The MCP server: an AI makes, sees, changes and exports humanoids. Standard library only, over standard input and output (python -m hm mcp).

Two processes. This one talks to the AI, stays small and answers at once. Everything heavy (building, drawing, Blender, files) happens in a second
process that keeps its memory warm: it starts when it is first needed, starts again when it died and goes away after a quiet quarter of an hour.
A call that takes longer than WAIT seconds answers with a job number; job_status waits for the rest. Calling the same thing again joins the running job.

Speaks the protocol with the initialize handshake (2024-11-05 to 2025-11-25) and the one without (2026-07-28).
"""
from __future__ import annotations

import base64
import gc
import difflib
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import threading
import time
import traceback

ROOT = pathlib.Path(__file__).resolve().parents[1]
INFO = {"name": "humanoid-maker", "title": "Humanoid Maker", "version": "1.0.0"}
HANDSHAKE = ("2025-11-25", "2025-06-18", "2025-03-26", "2024-11-05")  # newest first
STATELESS = ("2026-07-28",)
WAIT = float(os.environ.get("HM_MCP_WAIT", 40))  # most clients give up after 60 seconds
IDLE = float(os.environ.get("HM_MCP_IDLE", 900))
PICTURE_BYTES, PICTURE_SIDE = 700_000, 1500  # as base64 under 1 MB, and no larger than a model looks at

GUIDE = """Humanoid Maker creates realistic adult humans for games, from film close-ups (tier 1) down to stylised low poly (tier 5), and writes files for Unity, Unreal, Godot, VRM, three.js, Roblox and Blender.
Work in a loop: create_humanoid from words -> read "problems" and look at the picture -> edit_humanoid -> view_humanoid (face, closeup, full, back) -> export_humanoid.
- Say it in plain words first ("hair": "long wavy red", "build": "stocky", "clothes": ["black hoodie", "blue jeans"]); refine with sliders ("nose.width": 0.3; most go from -1 to 1, 0.3 is clearly visible, 1 is extreme).
- find_options finds the right control, garment, hairstyle, make-up, tattoo, pose or mood; explain_control lists every option of a control.
- Every humanoid is saved under its name. Another name or seed is another face.
- A slow job (film quality pictures, exports) returns a job number: call job_status, it waits for you.
Details and recipes: resource humanoid://guide."""


# ---------------------------------------------------------------- the tools as an AI sees them
def _o(props, need=()):
    return {"type": "object", "properties": props} | ({"required": list(need)} if need else {})


NAME = {"type": "string", "description": "Name of the saved humanoid"}
VIEWS = {"type": "array", "items": {"type": "string"}, "description": "full, upper_body, portrait, head, face, closeup, eyes, eye, mouth, nose, cheek, ear, hair, hands, feet, legs; turn with degrees or a word: \"portrait:35\", \"full:side\", \"full:back\""}
LIGHT = {"type": "string", "enum": ["studio", "beauty", "dramatic", "outdoor", "overcast", "forest", "night_city", "flat"]}
PARAMS = {"type": "object", "description": "What the person is like, in plain words or exact controls, for example {\"age\": 62, \"height\": \"6'1\", \"ethnicity\": \"half japanese half irish\", \"build\": \"stocky\", \"skin\": \"tan, freckles\", \"eyes\": \"green\", \"nose\": \"wide, crooked\", \"nose.width\": 0.4, "
          "\"hair\": \"long wavy red\", \"beard\": \"short grey\", \"makeup\": \"smoky eyes, red lips\", \"clothes\": [\"black leather jacket\", \"white t-shirt\", \"blue jeans\", \"boots\"], \"scars\": [\"left cheek\"], \"tattoos\": [\"rose on right forearm\"], \"mood\": \"angry\", \"pose\": \"arms crossed\"}"}

TOOLS = {
    "create_humanoid": dict(
        title="Create a humanoid", heavy=True,
        description="Make a realistic adult human for a game from plain words and/or controls, save it under a name and get facts and a preview picture. Whatever you leave out is chosen to fit. "
                    "\"problems\" in the answer lists everything that was not understood, with the closest matches. Change it afterwards with edit_humanoid.",
        inputSchema=_o({"name": {"type": "string", "description": "Short unique name; it also decides which face the person gets"},
                        "description": {"type": "string", "description": "The person in words: \"tall old fisherman, weathered face, grey beard, yellow raincoat, rubber boots\""},
                        "params": PARAMS,
                        "preset": {"type": "string", "description": "Start from a ready-made person (find_options kind=\"presets\")"},
                        "seed": {"type": "integer", "description": "Same wishes, another face"},
                        "picture": {"type": "boolean", "description": "false = facts only, faster", "default": True}}),
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}),
    "edit_humanoid": dict(
        title="Change a humanoid", heavy=True,
        description="Change a saved humanoid; everything you do not name stays. Same words and controls as create_humanoid, also steps: {\"nose.width\": \"+0.2\", \"hair\": \"shorter\", \"height\": \"+5 cm\"}. "
                    "\"none\" takes things off: {\"hat\": \"none\"}. Returns what changed and a picture of that part.",
        inputSchema=_o({"name": NAME, "changes": PARAMS | {"type": ["object", "string"], "description": "Controls and words to change, or one sentence: \"wider nose, red hair, take off the hat\""},
                        "undo": {"type": "boolean", "description": "Go back to the version before the last change"},
                        "save_as": {"type": "string", "description": "Keep the original and save the result under this new name"},
                        "views": VIEWS, "picture": {"type": "boolean", "default": True}}, ["name"]),
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}),
    "view_humanoid": dict(
        title="Look at a humanoid", heavy=True,
        description="Take pictures of a humanoid: one image with all views side by side, plus the path of the file. quality \"preview\" takes seconds; \"film\" is path traced (Blender) with real hair strands and takes one to a few minutes: "
                    "use it to judge skin, eyes and hair up close. With \"variants\" the same view shows several changes next to each other without saving them. Several names with commas give one picture of up to 12 people side by side, or together.",
        inputSchema=_o({"name": {"type": "string", "description": "Name of the saved humanoid, or several with commas for a line-up: \"Frank, Evelyn, Walter\""}, "views": VIEWS | {"default": ["portrait:20", "full:20"]}, "light": LIGHT | {"default": "studio"},
                        "quality": {"type": "string", "enum": ["preview", "film"], "default": "preview"},
                        "tier": {"type": "integer", "minimum": 1, "maximum": 5, "description": "Show this quality level: 1 cinematic, 2 PC and console hero, 3 NPC, 4 phones and standalone VR, 5 low poly"},
                        "variants": {"type": "array", "items": {"type": "object"}, "maxItems": 12, "description": "Changes to compare, for example [{\"hair\": \"bob\"}, {\"hair\": \"ponytail\"}]. With transparent or size: a file for each, all with one camera (moods and outfits of a visual novel)"},
                        "together": {"type": "boolean", "default": False, "description": "Several names: standing together in one picture (family, crew)"},
                        "transparent": {"type": "boolean", "default": False, "description": "A PNG without a background: portraits for dialogue boxes, icons. Several views stand in cells of the same size"},
                        "size": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2, "description": "Width and height of each view in pixels, for a large file on disk"}}, ["name"]),
        annotations={"readOnlyHint": True, "openWorldHint": False}),
    "animate_humanoid": dict(
        title="Watch an animation", heavy=True,
        description="See a humanoid move or speak, dressed, with hair and face: one picture with moments side by side, and a film file if you want one. 121 clips fit themselves to every body (find_options kind=\"motions\" lists them): "
                    "idle, walk, jog, sprint, crouch_walk, jump_start, sword_slash, pistol_aim, sit_down, wave, dance ... \"says\" moves the lips to any words. The same clips go into game files: export_humanoid with animations.",
        inputSchema=_o({"name": NAME, "motion": {"type": "string", "description": "A clip, loosely named: \"walk\", \"sword attack\", \"sitting\"; for a sprite sheet several, \"idle, walk, jump\""},
                        "says": {"type": "string", "description": "Words to speak: \"Halt! Who goes there?\""},
                        "mood": {"type": "string", "description": "happy, angry, sad, scared ... (find_options kind=\"moods\")"},
                        "view": {"type": "string", "description": "One camera, for example \"full:30\", \"full:side\", \"face:15\". Default: the whole body, or the head when somebody only speaks"},
                        "moments": {"type": "integer", "minimum": 2, "maximum": 64, "description": "Moments in the picture, default 8; sprite sheet: per movement"},
                        "film": {"type": "boolean", "default": False, "description": "Also write an .mp4, for the person you work for"},
                        "transparent": {"type": "boolean", "default": False, "description": "A sprite sheet for 2D games: PNG and a JSON (Phaser, PixiJS), all movements in one scale, the feet on one line. Looks right; view \"full:left\" or \"full:front\" changes that"},
                        "person_px": {"type": "integer", "minimum": 24, "maximum": 1024, "description": "Sprite sheet: pixels of the standing person, default 256"},
                        "size": {"type": "array", "items": {"type": "integer"}, "minItems": 2, "maxItems": 2, "description": "Width and height of one moment in pixels"},
                        "tier": {"type": "integer", "minimum": 2, "maximum": 5}, "light": LIGHT}, ["name"]),
        annotations={"readOnlyHint": True, "openWorldHint": False}),
    "find_options": dict(
        title="Search controls, clothes and styles", heavy=False,
        description="Search 1200 controls and everything that can be chosen: roles (\"tavern keeper\", with a whole outfit), clothes, outfits, hairstyles, beards, make-up looks, face paint, tattoos, poses, moods, fabrics, patterns, presets. "
                    "Each hit has \"set\": put that into params or changes. Empty query with a kind lists all of it.",
        inputSchema=_o({"query": {"type": "string", "description": "Plain words: \"red evening dress\", \"droopy eyelids\", \"viking\""},
                        "kind": {"type": "string", "description": "all (default), controls, roles, eras, clothes, outfits, hairstyles, hair_colors, beards, brows, lashes, makeup, facepaint, tattoos, eye_colors, skin_tones, poses, moods, fabrics, patterns, presets, motions"},
                        "slot": {"type": "string", "description": "For clothes: top, bottom, dress, jacket, shoes, hat, glasses, gloves, neckwear, socks ..."},
                        "limit": {"type": "integer", "default": 10},
                        "pictures": {"type": "boolean", "description": "Also return small pictures of the hits, where they exist"}}),
        annotations={"readOnlyHint": True, "openWorldHint": False}),
    "explain_control": dict(
        title="Explain a control", heavy=False,
        description="Everything about one control: range, what both ends look like, or every option with its label. Takes ids (\"nose.width\", \"top.item\", \"hair.style\") and plain names (\"eyebrow thickness\").",
        inputSchema=_o({"control": {"type": "string"}}, ["control"]),
        annotations={"readOnlyHint": True, "openWorldHint": False}),
    "export_humanoid": dict(
        title="Export game files", heavy=True,
        description="Write files for a game engine: rigged and skinned, with facial expressions (52 ARKit shapes), textures, levels of detail and attachment points. Returns every file with its size, triangle counts and warnings.",
        inputSchema=_o({"name": NAME, "engine": {"type": "string", "enum": ["unity", "unreal", "godot", "three", "babylon", "roblox", "vrm", "blender", "generic"], "description": "Sets formats, bone names and scale"},
                        "folder": {"type": "string", "description": "Absolute path, for example the Assets folder of the game. Without it: my_humanoids/exports"},
                        "tiers": {"type": "array", "items": {"type": "integer", "minimum": 1, "maximum": 5}, "description": "Quality levels to write: 1 cinematic 260k+ triangles, 2 hero 100k+, 3 NPC 35k, 4 mobile and VR 12k, 5 low poly 2k. Default: what suits the engine"},
                        "formats": {"type": "array", "items": {"type": "string", "enum": ["glb", "vrm", "fbx", "blend", "abc", "usdz", "obj"]}},
                        "animations": {"type": "array", "items": {"type": "string"}, "description": "Motion clips to put into the files: [\"idle\", \"walk\", \"jog\"], [\"starter\"] (the 21 most games need) or [\"all\"]. See them first with animate_humanoid"},
                        "options": {"type": "object", "description": "Rare extras: rest_pose a or t, naming, lods files or nodes, max_texture 1024, texture_format png jpeg webp, morphs false, hair_alpha mask or blend, vrm_meta {...}, face_texture 4096 (more than max_texture, for close-ups), merge none (every garment a mesh of its own, for games that take a hat or a jacket off), says \"Halt! | Who goes there?\" (speaking clips say_1, say_2)"}}, ["name"]),
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}),
    "random_humanoids": dict(
        title="Random people", heavy=True,
        description="Believable people out of the blue, all different, each saved under its own name: for crowds, NPCs, enemies, ideas.",
        inputSchema=_o({"count": {"type": "integer", "minimum": 1, "maximum": 50, "default": 4},
                        "theme": {"type": "string", "description": "What they have in common, a place, a time or both: \"medieval village\", \"street market in 1890\", \"harbour 1700\", \"army 1965\", \"hospital\", \"space crew\", \"fantasy tavern\"; or a sentence: \"10 zombies in office clothes\", \"a wedding: bride, groom, a priest\". Default: a city street of today"},
                        "like": {"type": "string", "description": "A troop: different people of one kind in the same clothes. A saved name, or words: \"castle guard, chain mail, red cape\""},
                        "wishes": {"type": "object", "description": "True for all of them, same words as params: {\"age\": \"old\", \"sex\": \"female\"}"},
                        "seed": {"type": "integer", "description": "Same seed, same people"},
                        "picture": {"type": "boolean", "description": "A line-up of the faces (up to 8), some seconds each"}}),
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": False, "openWorldHint": False}),
    "mix_humanoids": dict(
        title="Mix two people", heavy=True,
        description="A new person between two others (amount 0 = first, 1 = second), or their grown-up child, brother or sister (child: true, another seed is another sibling).",
        inputSchema=_o({"first": {"type": "string"}, "second": {"type": "string"}, "name": {"type": "string", "description": "Name of the new person"}, "amount": {"type": "number", "minimum": 0, "maximum": 1, "default": 0.5},
                        "child": {"type": "boolean"}, "seed": {"type": "integer"}, "picture": {"type": "boolean", "default": True}}, ["first", "second"]),
        annotations={"readOnlyHint": False, "destructiveHint": False, "idempotentHint": True, "openWorldHint": False}),
    "saved_humanoids": dict(
        title="Saved humanoids", heavy=False,
        description="list everything saved (and the presets), get one with all its values, or copy, rename or delete one.",
        inputSchema=_o({"action": {"type": "string", "enum": ["list", "get", "copy", "rename", "delete"], "default": "list"}, "name": NAME, "new_name": {"type": "string"}}),
        annotations={"readOnlyHint": False, "destructiveHint": True, "openWorldHint": False}),
    "job_status": dict(
        title="Wait for a slow job", heavy=False,
        description="Wait for a job that was still running and get its result, picture included. Without a job number: a list of all jobs.",
        inputSchema=_o({"job": {"type": "string"}, "wait": {"type": "number", "description": "Seconds to wait at most", "default": 40}, "cancel": {"type": "boolean", "description": "Stop it instead"}}),
        annotations={"readOnlyHint": True, "openWorldHint": False}),
}


class Trouble(Exception):
    """Something the AI can fix. The text says how."""


def dump(d):
    return json.dumps(d, ensure_ascii=False, separators=(",", ":"), default=str)


def _bool(v, default=False):
    return default if v is None else v.strip().lower() in ("1", "true", "yes", "on", "y") if isinstance(v, str) else bool(v)


def tidy(tool, args):
    """Forgiving about how the arguments are written: other names, lists as text, JSON as text, controls next to 'params'."""
    if isinstance(args, str):
        try:
            args = json.loads(args)
        except ValueError:
            args = {"description": args} if tool == "create_humanoid" else {"query": args} if tool == "find_options" else {"control": args} if tool == "explain_control" else {"job": args} if tool == "job_status" else {"name": args}
    a = {k: v for k, v in (args or {}).items() if v is not None}
    props = TOOLS[tool]["inputSchema"]["properties"]
    other = {"name": ("humanoid", "character", "character_name", "humanoid_name", "person", "who", "id"), "control": ("id", "name", "param", "query"), "query": ("search", "text", "q", "words"), "job": ("job_id", "id", "jobId"), "changes": ("params", "edits", "edit", "change", "description", "values", "updates"),
             "params": ("controls", "values", "traits", "attributes", "sliders", "spec"), "description": ("prompt", "text", "about"), "folder": ("path", "out", "output", "directory", "destination", "output_folder"), "first": ("a", "mother", "person_a", "parent1"), "second": ("b", "father", "person_b", "parent2"),
             "views": ("view", "camera", "angles", "shots"), "count": ("n", "number", "amount"), "engine": ("target", "platform"), "formats": ("format",), "motion": ("animation", "clip", "action", "anim"), "says": ("speech", "say", "speak", "line", "text"), "view": ("views", "camera"), "moments": ("frames",), "film": ("video", "mp4"), "animations": ("motions", "clips", "motion"), "tiers": ("tier", "lods", "levels"), "new_name": ("to", "newName"), "variants": ("compare",)}
    for k, names in other.items():
        if k in props and k not in a:
            hit = next((n for n in names if n in a and n not in props), None)
            if hit:
                a[k] = a.pop(hit)
    for k, v in list(a.items()):
        t = props.get(k, {}).get("type")
        if isinstance(v, str) and v.strip()[:1] in ("{", "[") and t not in ("string",):
            try:
                a[k] = v = json.loads(v)
            except ValueError:
                pass
        if t == "array" and not isinstance(v, list):
            a[k] = [x for x in str(v).replace(",", " ").split()] if isinstance(v, str) else [v]
        elif t == "boolean":
            a[k] = _bool(v)
        elif t == "integer" and not isinstance(v, int):
            try:
                a[k] = int(float(v))
            except (TypeError, ValueError):
                if k != "seed":
                    raise Trouble(f"{k} must be a whole number, not {v!r}.") from None
    if tool in ("create_humanoid", "edit_humanoid", "random_humanoids"):  # controls that were not wrapped up
        box = {"create_humanoid": "params", "edit_humanoid": "changes", "random_humanoids": "wishes"}[tool]
        loose = {k: a.pop(k) for k in list(a) if k not in props}
        if loose:
            now = a.get(box) or {}
            a[box] = (now if isinstance(now, dict) else {"description": now}) | loose
    missing = [k for k in TOOLS[tool]["inputSchema"].get("required", ()) if a.get(k) in (None, "")]
    if missing:
        raise Trouble(f"{tool} needs {' and '.join(missing)}. " + ("Saved humanoids: " + (", ".join(saved_names()[:20]) or "none yet, make one with create_humanoid") + "." if "name" in missing or "first" in missing else f"Arguments: {', '.join(props)}."))
    return a


def sane(tool, a):
    """What is seen to be wrong without building anybody"""
    from . import api

    size = a.get("size")
    if size not in (None, "", []):
        n = [int(x) for x in re.findall(r"-?\d+", " ".join(map(str, size)) if isinstance(size, (list, tuple)) else str(size))]
        n = n * 2 if len(n) == 1 else n
        if len(n) != 2 or min(n) < 16 or max(n) > 8192:
            raise Trouble(f"size is width and height in pixels, each 16 to 8192, for example [800, 1000], not {size!r}.")
        a["size"] = n
    if tool == "edit_humanoid" and not isinstance(a.get("changes") or "", (dict, str)):
        raise Trouble(f"changes is words or controls, for example \"wider nose, short red hair\" or {{\"nose.width\": \"+0.2\"}}, not {a['changes']!r}.")
    for t in [a["tier"]] if a.get("tier") not in (None, "") else []:
        api._tier(t)
    if tool != "export_humanoid":
        return
    from . import export as ex
    from . import motion

    e = a.get("engine")
    e = e.strip().lower() if isinstance(e, str) else e
    if api.ENGINE_WORDS.get(e, e) not in ex.ENGINES:
        raise Trouble(f"There is no engine '{e}'. Engines: {', '.join(k for k in ex.ENGINES if k)}. Leave it out for a plain glb.")
    for t in a.get("tiers") or ():
        api._tier(t)
    odd = [f for f in a.get("formats") or () if {"gltf": "glb", "alembic": "abc", "usd": "usdz"}.get(k := str(f).strip().lower().lstrip("."), k) not in ex.FORMATS]
    if odd:
        raise Trouble(f"There is no format {', '.join(map(str, odd))}. Formats: glb (every engine), fbx, vrm, blend, abc (hair as strands), usdz (Apple devices, film programs), obj (a still figure).")
    if isinstance(a.get("options"), dict):
        try:
            ex.options(**a["options"])
        except ValueError as err:
            raise Trouble(str(err)) from None
    for c in a.get("animations") or ():
        if str(c) != "all":
            try:
                motion.find(str(c))
            except ValueError as err:
                raise Trouble(str(err)) from None
    if a.get("folder"):
        p = pathlib.Path(str(a["folder"])).expanduser()
        top = next((q for q in (p, *p.parents) if q.exists()), None)
        if top is None or not top.is_dir():
            raise Trouble((f"{top} is a file, not a folder." if top else f"There is no drive {p.anchor or p}.") + f" Name another folder, or leave it out: then the files go to {api.home() / 'exports'}.")


def strangers(tool, a):
    """Takes out the arguments this tool does not have and says so: "transparent" for a picture must not vanish without a word"""
    props = TOOLS[tool]["inputSchema"]["properties"]
    odd = [k for k in a if k not in props]
    for k in odd:
        a.pop(k)
    return f"{tool} has no argument {' and no argument '.join(repr(k) for k in odd)}, so that had no effect. It knows: {', '.join(props)}." if odd else ""


def several(name):
    """"Frank, Evelyn, Walter" -> three names, unless somebody is really called like that"""
    many = [x.strip() for x in re.split(r"[,;\n]+", str(name)) if x.strip()]
    return many if len(many) > 1 and locate(name) is None else [str(name).strip()]


def saved_names():
    from . import api

    return [s["name"] for s in api.saved()]


# ---------------------------------------------------------------- the light tools
_OF_PICTURES = re.compile(r"(?i)\b(?:transparen\w+|alpha channel|(?:no|without(?: a)?|white|plain|remove(?: the)?) background|background colou?r|sprite ?sheets?|sprites?|turn-?arounds?|resolution|camera angle|lighting|render settings|screenshots?|png)\b")


def find_options(a):
    from . import api

    kind = a.get("kind") or "all"
    q = str(a.get("query") or "")
    if not q and kind == "all" and not a.get("slot"):
        return {"kinds": api.kinds(), "next": "Give a query in plain words, or a kind to list all of it."}, None
    more = {k: a[k] for k in ("slot", "section", "tag", "sex") if a.get(k)}
    whole = not q.strip() and not a.get("limit") and not a.get("pictures")  # no words: the whole list, short
    limit = max(1, min(int(a.get("limit") or 10), 200))
    try:
        hits = api.find(q, kind=kind, limit=100000 if whole else limit, **more)
    except ValueError as e:
        raise Trouble(str(e)) from None
    if whole and hits:
        return _whole_list(kind, hits), None
    out, pics = [], []
    for h in hits:
        r = {"id": h["id"], "label": h.get("label")}
        if "min" in h:
            r["range"] = f"{h['min']:g} {h.get('minus') or 'least'} .. {h['max']:g} {h.get('plus') or 'most'}"
        for k in ("kind", "slot", "tags", "made_for", "matching_options", "wears", "tip"):
            if h.get(k) and not (k == "kind" and kind not in ("all", "controls")):
                r[k] = h[k]
        if h.get("motion"):  # nothing a person has: it is played
            r["use"] = {"tool": "animate_humanoid", "motion": h["motion"]}
        else:
            r["set"] = h.get("set")
        out.append(r)
        if h.get("picture"):
            pics.append((h["picture"], str(h["id"])))
    d = {"results": out}
    if kind == "all" and _OF_PICTURES.search(q):
        d = {"results": [], "next": "That belongs to a picture and not to a person. view_humanoid has views (camera and angle), light, quality, tier, size and transparent (a PNG without a background); animate_humanoid with transparent makes a sprite sheet."}
    elif not out:
        d = {"results": [], "next": f"Nothing fits '{q}'. Try other words, or one of these kinds: {', '.join(api.kinds())}."}
    return d, (thumbs(pics) if a.get("pictures") and pics else None)


def _whole_list(kind, hits):
    """Everything of one kind in few words: names with labels, or names alone, sorted by place, where that would be a book"""
    d = {"kind": kind, "count": len(hits)}
    all_ = {str(h["id"]): h.get("label") or "" for h in hits}
    if sum(map(len, all_.values())) + sum(map(len, all_)) < 9000:
        d["all"] = all_
    else:
        by = {}
        for h in hits:
            by.setdefault(str(h.get("slot") or h.get("section") or "all"), []).append(str(h["id"]))
        d["all"] = {k: " ".join(v) for k, v in by.items()}
    if hits[0].get("motion"):
        d["use"] = {"see": {"tool": "animate_humanoid", "motion": hits[0]["id"]}, "into the game files": {"tool": "export_humanoid", "animations": [h["id"] for h in hits[:2]]}}
    elif hits[0].get("set"):
        d["set"] = "SLOT.item = name" if hits[0].get("slot") else hits[0]["set"]
    d["next"] = "With a query you get the few that fit, with their tags and with what to set."
    return d


def thumbs(pics, cell=220):
    """Small pictures with their names, as one JPEG"""
    import io

    from PIL import Image, ImageDraw, ImageFont

    pics = pics[:24]
    n = min(6, max(3, round(len(pics) ** .5 * 1.3)), len(pics))
    W, H = n * cell, -(-len(pics) // n) * (cell + 22)
    im = Image.new("RGB", (W, H), (28, 29, 31))
    dr, font = ImageDraw.Draw(im), ImageFont.load_default(14)
    for i, (f, label) in enumerate(pics):
        x, y = i % n * cell, i // n * (cell + 22)
        try:
            with Image.open(f) as t:
                t = t.convert("RGB")
                t.thumbnail((cell - 6, cell - 6))
                im.paste(t, (x + (cell - t.width) // 2, y + 3))
        except OSError:
            continue
        dr.text((x + 6, y + cell), label[:30], fill=(235, 235, 235), font=font)
    b = io.BytesIO()
    im.save(b, "JPEG", quality=85)
    return base64.b64encode(b.getvalue()).decode()


def explain_control(a):
    from . import api

    d = api.control(a["control"])
    if d.get("options"):
        d["options"] = [{k: v for k, v in o.items() if k != "picture"} for o in d["options"]]
    return d, None


def saved_humanoids(a):
    from . import api

    act = str(a.get("action") or ("get" if a.get("name") else "list")).lower()
    folder = api.home() / "characters"
    if act == "list":
        S = api.saved()  # newest first; a long cast must not flood the reader
        older = [s["name"] for s in S[40:]]
        return {"saved": [{"name": s["name"], "changed": s["changed"]} for s in S[:40]], "count": len(S)} | ({"older": older[:150] + ([f"and {len(older) - 150} more in the folder"] if len(older) > 150 else [])} if older else {}) | {
            "folder": str(folder), "next": f"action get shows one with all its values. {len(api.presets())} ready-made people besides these: find_options(kind=\"presets\")."}, None
    n = a.get("name")
    if not n:
        raise Trouble(f"{act} needs the name of a saved humanoid: {', '.join(saved_names()[:30]) or 'nothing is saved yet'}.")
    f = locate(n)
    if f is None:
        raise Trouble(unknown(n))
    if act == "get":
        return {"name": f.stem, "file": str(f), "spec": json.loads(f.read_text(encoding="utf8"))}, None
    if act == "delete":
        d = folder / "deleted"
        d.mkdir(exist_ok=True)
        os.replace(f, d / f.name)
        return {"deleted": f.stem, "kept_in": str(d / f.name)}, None
    if act in ("copy", "rename"):
        new = a.get("new_name")
        if not new:
            raise Trouble(f"{act} needs new_name.")
        s = json.loads(f.read_text(encoding="utf8")) | {"name": str(new)}
        t = folder / f"{api.file_name(new)}.json"
        if t.exists() and t != f:
            raise Trouble(f"There is already a humanoid called {new}. Choose another name or delete that one first.")
        t.write_text(json.dumps(s, indent=1, ensure_ascii=False), encoding="utf8")
        if act == "rename" and t != f:
            f.unlink()
        return {"name": str(new), "file": str(t)}, None
    raise Trouble("action is list, get, copy, rename or delete.")


LIGHT_TOOLS = {"find_options": find_options, "explain_control": explain_control, "saved_humanoids": saved_humanoids}


def locate(name):
    """The file of a saved humanoid, upper and lower case do not matter"""
    from . import api

    f = api.home() / "characters" / f"{api.file_name(name)}.json"
    if f.is_file():
        return f
    n = api.file_name(name).lower()
    return next((p for p in f.parent.glob("*.json") if p.stem.lower() == n), None)


def unknown(name):
    s = saved_names()
    near = difflib.get_close_matches(str(name), s, 3, .5)
    return f"There is no saved humanoid called '{name}'." + (f" Did you mean {' or '.join(near)}?" if near else f" Saved: {', '.join(s[:20])}." if s else " Nothing is saved yet.") + " Make one with create_humanoid."


# ---------------------------------------------------------------- the heavy tools (second process)
_people = {}  # name -> (spec as text, Character): keeps what is expensive for the next change


def load(name):
    from . import api

    f = locate(name)
    if f is None:
        k = api.registry.find_preset(name)
        if not k:
            raise Trouble(unknown(name))
        return api.create({"preset": k, "name": api.presets()[k].get("name", k)})
    s = json.loads(f.read_text(encoding="utf8"))
    s.setdefault("name", f.stem)
    t = json.dumps(s, sort_keys=True)
    old = _people.get(f.stem)
    if old and old[0] == t:
        return old[1]
    ch = api.create(s)
    remember(f.stem, t, ch)
    return ch


def remember(stem, text, ch):
    _people.pop(stem, None)
    _people[stem] = text, ch
    while len(_people) > 3:
        _people.pop(next(iter(_people)))


def store(ch, change=True):
    """Save, and keep the older version for undo. Returns (file, was there an older version?)"""
    from . import api

    f = api.home() / "characters" / f"{api.file_name(ch.name)}.json"
    old = f.read_text(encoding="utf8") if f.is_file() else None
    s = ch.spec()
    if old and change and json.loads(old) != s:
        h = f.parent / "history" / f"{f.stem}.jsonl"
        h.parent.mkdir(exist_ok=True)
        lines = h.read_text(encoding="utf8").splitlines()[-29:] if h.is_file() else []
        h.write_text("\n".join([*lines, json.dumps(json.loads(old), ensure_ascii=False)]) + "\n", encoding="utf8")
    p = api.save(ch)
    remember(f.stem, json.dumps(json.loads(f.read_text(encoding="utf8")), sort_keys=True), ch)
    return p, old is not None


def facts(ch):
    from . import api

    d = api.describe(ch)
    f = d["facts"]
    on = {}
    for w in f["wearing"]:
        k, t = w["control"].split(".")[0], f"{w['item']} ({w['label']}" + (f", {w['colour']}" if w["colour"] != "as made" else "") + (f", {w['pattern']}" if w.get("pattern") else "") + "".join(f", {k}: {w[k]}" for k in ("state", "print") if w.get(k)) + ")"
        on[k] = f"{on[k]}; {t}" if k in on else t
    f["wearing"] = on
    out = {"name": ch.name, "summary": d["summary"], "facts": f}
    c = d["changed"]
    out["params"] = c if len(c) <= 70 else dict(list(c.items())[:70]) | {"...": f"{len(c) - 70} more, see saved_humanoids(action=\"get\")"}
    said = [m["message"] for m in ch.notes if m["level"] == "info"]
    bad = [m["message"] for m in ch.notes if m["level"] != "info"]
    return out | ({"problems": bad} if bad else {}) | ({"understood": said} if said else {})


def _picture(ch, views, a, say, tier=None, light="studio", film=False, size=None, label="", transparent=False):
    from . import api

    far = all(str(v).split(":")[0] in ("full", "upper_body", "portrait", "legs", "side", "back", "front") for v in views)
    if tier is None:
        tier = 1 if film else 3 if far else 2
    film = film or tier == 1
    if film and not api.blender_ready():
        film, tier = False, max(tier, 2)
    size = tuple(size) if size else (640, 800) if len(views) > 1 else (800, 1000)
    f = api.home() / "pictures" / f"{api.file_name(ch.name)}{label}_{'_'.join(api.file_name(str(v).replace(':', '')) for v in views[:3])}_{light}_t{tier}{'_film' if film else ''}{'_cut.png' if transparent else '.jpg'}"
    r = api.picture(ch, f, views=views, tier=tier, light=light, size=size, engine="blender" if film else "quick", progress=say, labels=len(views) > 1, transparent=transparent)
    p = {"file": r["file"], "shows": ("from left to right: " if len(views) <= 4 and len(views) > 1 else "") + ", ".join(r["views"]), "quality": "film (path traced)" if film else "preview", "tier": f"{r['tier']} {r['tier_name']}", "triangles": r["triangles"]}
    if r.get("hairs"):
        p["hair_strands"] = r["hairs"]
    if transparent:
        p["background"] = "none: the file is a PNG with transparency; you see it on grey"
    if r.get("sprites"):
        p["sprites"] = r["sprites"]
    if r["warnings"]:
        p["warnings"] = r["warnings"]
    return p, r["file"]


def do_create(a, say, part):
    from . import api, words

    params, text, level = a.get("params") or {}, a.get("description"), None
    if isinstance(params, str):
        text, params = ", ".join(x for x in (text, params) if x), {}
    if isinstance(params, list):
        text, params = ", ".join([*([text] if text else []), *map(str, params)]), {}
    params = dict(params)
    if isinstance(params.get("params"), dict):  # a whole spec was handed over
        a = {k: params[k] for k in ("name", "seed", "preset") if k in params} | a
        params = {k: v for k, v in params.items() if k not in ("name", "seed", "preset", "params")} | params["params"]
    spec = {"params": params}
    if text:
        s = words.describe_to_spec(str(text), str(a["name"]) if a.get("name") else None, None if a.get("seed") in (None, "") else api._seed(a["seed"]))
        level = next((m["tier"] for m in s["_notes"] if m.get("param") == "tier" and m.get("tier")), None)
        spec = {"name": s["name"], "seed": s["seed"], "params": s["params"] | params, "_notes": s["_notes"]}
        if params:  # said twice: the words of the description give way
            known = {w: k for k in params for w in (api.registry.locate(k), words.topic(k)) if w}
            spec["params"] = {k: v for k, v in s["params"].items() if api.registry.locate(k) not in known and words.topic(k) not in known} | params
    if a.get("preset"):
        spec["preset"] = a["preset"]
    name = str(a.get("name") or params.pop("name", None) or spec.get("name") or "").strip()
    if a.get("seed") is not None:
        spec["seed"] = a["seed"]
    elif a.get("name"):
        spec.pop("seed", None)
    if not a.get("name"):  # never overwrite somebody nobody asked for
        base = name or ("Preset" if a.get("preset") else "Humanoid")
        name, n = base, 2
        while locate(name):
            name, n = f"{base} {n}", n + 1
    spec["name"] = name
    say(.05, "reading the description")
    if params and not text and not a.get("preset"):  # words decide it themselves
        said = {k for k in params} | {k for x in params.values() if isinstance(x, dict) for k in x}
        if not {w for k in said for w in (api.registry.locate(k), words.topic(k), k)} & {"ethnicity", "species", "role", "description", "era"} and not any(k.startswith("identity.") and k.split(".")[1] in ("african", "asian", "european", "middle_eastern", "south_asian", "latin") or k in ("ancestry", "race", "heritage", "nationality", "origin") for k in said):
            from . import hear, origins

            o, why = origins.of_name(name) if a.get("name") else None, name
            if not o:
                o, why = hear.likely_origin(json.dumps(params), sum(map(ord, name)) * 7919 + int(spec.get("seed") or 0))
            spec["params"] = {**spec["params"], "ethnicity": o}
            spec["_notes"] = [*spec.get("_notes", []), {"level": "info", "param": "ethnicity", "message": f"Nothing says where this person comes from, so {why} decided: {o}. Set ethnicity if that is wrong."}]
    ch = api.create(spec)
    file, existed = store(ch)
    d = facts(ch) | {"file": file}
    if existed:
        d["replaced"] = f"There was already a {name}; edit_humanoid with undo brings the old version back."
    d["next"] = f"edit_humanoid(name=\"{name}\", changes={{...}}) to change it, view_humanoid for other views, export_humanoid for game files."
    if not _bool(a.get("picture"), True):
        return d, None
    part(d)
    p, f = _picture(ch, a.get("views") or ["portrait:20", "full:20"], a, say, tier=level)
    return {**d, "picture": p}, f


SEE = (("nails.", "hands"), ("hands.", "hands"), ("gloves.", "hands"), ("rings.", "hands"), ("feet.", "feet:35"), ("shoes.", "feet:35"), ("socks.", "feet:35"), ("eyes.", "face"), ("eyelids.", "face"), ("lashes.", "face"), ("eyeliner.", "face"), ("eyeshadow.", "face"), ("teeth.", "mouth"))


def where_to_look(ids):
    """The views that show what changed"""
    from . import registry

    P, out = registry.params(), []
    for k in ids:
        v = next((v for s, v in SEE if k.startswith(s)), None)
        if v is None:
            s = P[k].section if k in P else "Body"
            v = "portrait:20" if s in ("Face", "Eyes", "Makeup", "Hair", "Skin") or k.startswith(("hat.", "glasses.", "earrings.", "expression.", "neckwear.")) else "full:20"
        if v not in out:
            out.append(v)
    if "portrait:20" in out and "face" in out:
        out.remove("face")
    return (out or ["portrait:20", "full:20"])[:3]


def do_edit(a, say, part):
    from . import api, words

    ch = load(a["name"])
    old = dict(ch.values)
    if _bool(a.get("undo")) or isinstance(a.get("changes"), str) and re.fullmatch(r"(?i)\W*(?:please )?(?:undo|revert|go back|take (?:it|that) back)(?: (?:that|this|it|one step|the last (?:one|change|step|edit)))?\W*", a["changes"]):
        h = api.home() / "characters" / "history" / f"{api.file_name(ch.name)}.jsonl"
        lines = h.read_text(encoding="utf8").splitlines() if h.is_file() else []
        if not lines:
            raise Trouble(f"There is no older version of {ch.name}.")
        new = api.create(json.loads(lines[-1]))
        new._cache = {}
        h.write_text("".join(l + "\n" for l in lines[:-1]), encoding="utf8")
        file, _ = store(new, change=False)
    else:
        c = a.get("changes")
        if not c:
            raise Trouble("Say what to change, for example changes={\"nose.width\": \"+0.2\", \"hair\": \"short red\"} or changes=\"wider nose, short red hair\".")
        notes = []
        if isinstance(c, (str, list)):
            c, notes = words.edit_to_params(c if isinstance(c, str) else ", ".join(map(str, c)), old)
        c = dict(c)
        name = c.pop("name", None)
        new = api.change(ch, params=c, name=a.get("save_as") or name or ch.name)
        new.notes = api.registry.Notes(list(notes) + list(new.notes))
        file, _ = store(new)
    P = api.registry.params()
    diff = {k: [old[k], v] for k, v in new.values.items() if v != old[k]}
    d = {"name": new.name, "changed": {k: f"{x if x != '' else 'automatic'} -> {y if y != '' else 'automatic'}" for k, (x, y) in list(diff.items())[:60]}} | {k: v for k, v in facts(new).items() if k in ("summary", "problems", "understood")} | {"file": file}
    if not diff:
        d.setdefault("problems", []).append("Nothing changed: the humanoid already was like that, or the words were not understood. find_options helps to find the right control.")
        if not a.get("views"):
            return d, None
    if not _bool(a.get("picture"), True):
        return d, None
    part(d)
    ids = [k for k in diff if k in P]
    p, f = _picture(new, a.get("views") or where_to_look(ids), a, say)
    return {**d, "picture": p}, f


def _line(names, a, say):
    from . import api

    people = [load(x) for x in names[:12]]
    if _bool(a.get("together")):
        r = api.together(people, None, view=str((a.get("views") or ["full:8"])[0]), size=tuple(a["size"]) if a.get("size") else None, tier=max(2, api._tier(a["tier"])) if a.get("tier") else 3, light=a.get("light") or "studio", transparent=_bool(a.get("transparent")), progress=say)
        return {"people": [api.describe(p, measure=False)["summary"] for p in people], "picture": {"file": r["file"], "size": r["size"], "shows": f"{len(people)} people together, in the order of the names from left to right, each as tall as they are"}}, r["file"]
    view, tier = str((a.get("views") or ["full:20"])[0]), a.get("tier")
    api.shot(view)
    tier = max(2, api._tier(tier)) if tier not in (None, "") else 3
    f = api.home() / "pictures" / f"{'_'.join(api.file_name(p.name) for p in people)[:80]}_{api.file_name(view.replace(':', ''))}_t{tier}.jpg"
    r = api.lineup(people, f, view=view, labels=[p.name for p in people], tier=tier, light=a.get("light") or "studio", progress=say)
    return {"people": [api.describe(p, measure=False)["summary"] for p in people], "picture": {"file": r["file"], "shows": f"{view} of {len(people)} people with their names, row by row", "tier": f"{tier} {api.TIERS[tier]}"}} | ({"problems": [f"One picture holds 12 people, {len(names) - 12} were left out."]} if len(names) > 12 else {}), r["file"]


def do_view(a, say, part):
    from . import api

    many = [x.strip() for x in re.split(r"[,;\n]+", str(a["name"])) if x.strip()]
    if len(many) > 1 and locate(a["name"]) is None:  # "Frank, Evelyn, Walter": all of them in one picture
        return _line(many, a, say)
    ch = load(a["name"])
    views = a.get("views") or ["portrait:20", "full:20"]
    light, film = a.get("light") or "studio", str(a.get("quality") or "preview").lower() in ("film", "final", "high", "cinematic", "blender", "best")
    tier = a.get("tier")
    tier = None if tier in (None, "") else api._tier(tier)
    for v in views:
        api.shot(v)
    if a.get("variants") and (_bool(a.get("transparent")) or a.get("size")):  # dialogue portraits: a file for each, the same camera for all
        r = api.versions(ch, a["variants"][:12], None, view=str(views[0]), size=a.get("size"), tier=tier, light=light, engine="blender" if film else "quick", transparent=_bool(a.get("transparent")), progress=say)
        return {"name": ch.name, "picture": {"file": r["file"], "shows": f"all {len(r['files'])} side by side, for you to look at", "tier": f"{r['tier']} {api.TIERS[r['tier']]}"}, "files": r["files"], "size": r["size"],
                "next": "Every file has the same frame, so a game can change them without a jump. Nothing was saved to the person."} | ({"problems": r["problems"]} if r["problems"] else {}), r["file"]
    if a.get("variants"):
        V = [v if isinstance(v, dict) else {"description": str(v)} for v in a["variants"]][:8]
        people, labels, notes = [], [], []
        for i, v in enumerate(V):
            x = api.change(ch, params=v)
            notes += [f"variant {i + 1}: {m['message']}" for m in x.notes if m["level"] != "info"]
            people.append(x)
            labels.append(f"{i + 1}  " + ", ".join(f"{k} {y}" for k, y in v.items())[:60])
        f = api.home() / "pictures" / f"{api.file_name(ch.name)}_variants.jpg"
        r = api.lineup(people, f, view=views[0], labels=labels, tier=tier or (2 if str(views[0]).split(":")[0] not in ("full", "portrait", "upper_body", "legs") else 3), light=light, engine="blender" if film else "quick", progress=say)
        return {"name": ch.name, "picture": {"file": r["file"], "shows": f"{views[0]} of {len(V)} variants, numbered from left to right, row by row"}, "variants": {str(i + 1): v for i, v in enumerate(V)}, "next": "Nothing was saved. edit_humanoid with the changes of the one you like."} | ({"problems": notes} if notes else {}), r["file"]
    p, f = _picture(ch, views, a, say, tier=tier, light=light, film=film, size=a.get("size"), transparent=_bool(a.get("transparent")))
    return {"name": ch.name, "summary": api.describe(ch, measure=False)["summary"], "picture": p}, f


def do_export(a, say, part):
    from . import api

    many = several(a["name"])
    if len(many) > 1:  # a folder for each
        rows = []
        for i, x in enumerate(many):
            d, _ = do_export(a | {"name": x} | ({"folder": str(pathlib.Path(a["folder"]) / api.file_name(x))} if a.get("folder") else {}), lambda f, t, i=i, x=x: say((i + f) / len(many), f"{x}: {t}"), part)
            rows.append({k: d[k] for k in ("name", "folder", "tiers", "warnings") if k in d} | {"files": [f["file"] for f in d["files"]], "mb": round(sum(f.get("mb", 0) for f in d["files"]), 1)})
        return {"people": rows} | {k: d[k] for k in ("engine", "next") if k in d}, None
    ch = load(a["name"])
    e = a.get("engine")
    r = api.export(ch, a.get("folder"), engine=None if e in (None, "", "generic") else e, tiers=a.get("tiers"), formats=a.get("formats"), progress=say, **({"animations": tuple(a["animations"]) if a["animations"] != ["all"] else "all"} if a.get("animations") else {}), **(a.get("options") or {}))
    keep = {k: v for k, v in r.items() if k in ("folder", "engine", "seconds", "tiers", "attachments", "expressions", "height_m", "credits", "next", "import")}
    if isinstance(keep.get("tiers"), dict):  # every part and every picture of it stands in the .humanoid.json; here only what one decides with
        for t, x in keep["tiers"].items():
            s = [max(y["size"]) for y in (x.get("textures") or {}).values() if y.get("size")]
            keep["tiers"][t] = f"{x.get('name')}: {x.get('total') or 0:,} triangles, {x.get('surfaces')} surfaces, {x.get('blend_shapes')} face shapes" + (f", {len(s)} pictures up to {max(s)} px" if s else "")
    files = []
    for f in r.get("files", ()):
        if not isinstance(f, dict):
            files.append({"file": pathlib.Path(str(f)).name})
            continue
        own = [pathlib.Path(x) for x in f.get("textures") or ()]
        files.append({"file": pathlib.Path(f["file"]).name} | ({"mb": round(f["bytes"] / 1e6, 1)} if f.get("bytes") else {}) | ({"triangles": f["triangles"]} if f.get("triangles") else {}) | ({"bones": f["bones"]} if isinstance(f.get("bones"), int) else {})
                     | ({"textures": f"{len(own)} pictures in {own[0].parent.name}"} if own else {}))
    warn = [w if isinstance(w, str) else w.get("message", str(w)) for w in r.get("warnings", ())]
    model = next((f["file"] for f in files if f["file"].endswith((".glb", ".vrm", ".fbx", ".usdz", ".obj"))), "")
    path, more = f"{pathlib.Path(r.get('folder') or '.').name}/{model}", " All of it: resource humanoid://engines, docs/ENGINES.md."
    tips = {"unity": "Copy the whole folder into Assets. With the package engines/unity/com.humanoidmaker.importer it becomes a prefab with skin, hair, levels of detail and the script Humanoid (SetMood, Say, LookAt); without it, it is a plain fbx with a Humanoid rig." + more,
            "unreal": "Run engines/unreal/humanoid_maker_import.py in the Python console of the editor: it makes the materials and the skeletal mesh with its LODs. By hand: import the fbx files as Skeletal Mesh, with morph targets." + more,
            "godot": "Copy the whole folder into the project. With the addon engines/godot/addons/humanoid_maker the glb opens as a finished scene with a node Humanoid (play, set_mood, say, look_at_target)." + more,
            "vrm": "Load it with UniVRM, three-vrm or any VRM program.",
            "three": f"Copy engines/web/humanoid.js and engines/web/vendor beside your page: const h = await loadHumanoid('{path}'); scene.add(h.object); h.play('walk'); h.lookAt(camera); h.say('Hello'); every frame h.update(dt). A bare GLTFLoader shows it too, but with plain skin, no blinking, no moods and no speech. A game to copy from: examples/web_village." + more,
            "babylon": "engines/web/babylon.html shows how to load it, with moods and blinking." + more, "roblox": "Import the fbx with the 3D Importer (rig type Custom); engines/roblox/HumanoidMaker.luau turns head and eyes." + more}
    return {"name": ch.name} | keep | {"files": files[:60]} | ({"warnings": warn} if warn else {}) | ({"next": tips[e]} if e in tips and "next" not in keep else {}), None


def do_random(a, say, part):
    from . import api

    said = api._how_many(a["theme"])[0] if isinstance(a.get("theme"), str) else 0  # "10 zombies in office clothes"
    n = max(1, min(int(a.get("count") or said or 4), 50))
    wishes, like = a.get("wishes") or {}, a.get("like")
    if isinstance(like, str) and locate(like):
        like = load(like).spec()
    seed = a.get("seed")
    say(.05, f"inventing {n} people")
    theme, read_as, bad = a.get("theme"), None, []
    if theme:
        from . import people as P

        try:
            read_as, sure = P.read_theme(theme, wishes.get("era"))
            if not sure:
                bad = [f"Only a word of the theme '{theme}' is known: read as '{read_as}'. Ready themes: {', '.join(P.themes())}. Or name a place and a time, for example \"street market in 1890\", \"harbour 1700\", \"army 1965\"."]
        except (ValueError, KeyError):
            pass  # api.crowd says what there is
    if like and not a.get("theme"):
        try:
            S = api.alike(n, like, seed, **wishes)
        except api.HumanoidError as e:
            try:  # "city people of today" is no kind of person but a theme
                S, like = api.crowd(n, theme=like if isinstance(like, str) else None, seed=int(seed or time.time()) % 2**31, **wishes), None
            except api.HumanoidError:
                raise e from None
    elif a.get("theme") or n > 1 and not like:
        S = api.crowd(n, theme=a.get("theme"), seed=int(seed or time.time()) % 2**31, **wishes)
    else:
        S = [api.randomize(None if seed is None else int(seed) + i, like=like, **wishes) for i in range(n)]
    made, rows = [], []
    for s in S:
        base, k = str(s.get("name") or "Person"), 2
        name = base
        while locate(name):
            name, k = f"{base} {k}", k + 1
        ch = api.create({**s, "name": name})
        store(ch)
        made.append(ch)
        rows.append({"name": name, "summary": api.describe(ch, measure=False)["summary"]})
    bad += [m["message"] for m in api.create(like).notes if m["level"] != "info"] if isinstance(like, str) and not a.get("theme") else []
    d = {"people": rows} | ({"theme_read_as": read_as} if read_as and read_as != theme else {}) | ({"problems": bad} if bad else {}) | {"folder": str(api.home() / "characters"), "next": "view_humanoid, edit_humanoid and export_humanoid take these names."}
    if not _bool(a.get("picture"), n <= 4):
        return d, None
    part(d)
    r = api.lineup(made[:8], api.home() / "pictures" / "lineup.jpg", view="portrait:15", labels=[p.name for p in made[:8]], tier=3, progress=say)
    return {**d, "picture": {"file": r["file"], "shows": "portraits with names, from left to right, row by row"}}, r["file"]


def do_mix(a, say, part):
    from . import api

    x, y = load(a["first"]), load(a["second"])
    s = api.child(x, y, int(a.get("seed") or 0)) if _bool(a.get("child")) else api.mix(x, y, float(a.get("amount", .5)))
    base = str(a.get("name") or s.get("name") or f"{x.name} {y.name}")
    name, k = base, 2
    while not a.get("name") and locate(name):
        name, k = f"{base} {k}", k + 1
    ch = api.create({**s, "name": name})
    file, _ = store(ch)
    d = facts(ch) | {"file": file}
    if not _bool(a.get("picture"), True):
        return d, None
    part(d)
    r = api.lineup([x, ch, y], api.home() / "pictures" / f"{api.file_name(name)}_mix.jpg", view="portrait:15", labels=[x.name, name, y.name], tier=3, progress=say)
    return {**d, "picture": {"file": r["file"], "shows": f"from left to right: {x.name}, {name}, {y.name}"}}, r["file"]


def do_animate(a, say, part):
    from . import api

    ch = load(a["name"])
    says, motion = str(a.get("says") or "").strip() or None, a.get("motion") or None
    at = str(a.get("view") if not isinstance(a.get("view"), list) else a["view"][0]) if a.get("view") else ""
    if _bool(a.get("transparent")) and not says and not _bool(a.get("film")) and (not at or api.shot(at)["view"] == "full"):  # a sprite sheet
        r = api.sprites(ch, motion or "idle", None, view=at or "full:right", size=a.get("size"), tall=int(a.get("person_px") or 256), moments=a.get("moments"), tier=a.get("tier"), light=a.get("light") or "studio", mood=a.get("mood") or None, progress=say)
        return {"name": ch.name, "picture": {"file": r["file"], "size": r["size"], "shows": "one movement after the other, row by row; the file is a PNG with transparency, you see it on grey", "tier": f"{r['tier']} {r['tier_name']}"}, "data": r["data"], "sprites": r["sprites"],
                "next": "data is a JSON that Phaser (load.aseprite), PixiJS (Spritesheet) and others read as it is; under humanoid it has the same numbers as sprites here. feet = the point between the feet in every cell: put it on the ground. moves_px = how far the game should move the figure during that movement."} | ({"notes": r["notes"]} if r["notes"] else {}), r["file"]
    view = a.get("view") or ("portrait:20" if says and not motion else "full:30")
    view = str(view[0] if isinstance(view, list) else view)
    near, clear = str(view).split(":")[0] not in ("full", "upper_body", "portrait", "legs", "side", "back", "front"), _bool(a.get("transparent"))
    f = api.home() / "pictures" / f"{api.file_name(ch.name)}_{api.file_name(str(motion or ('speaks' if says else 'idle')))}{'_sprites.png' if clear else '.jpg'}"
    film = _bool(a.get("film"))
    r = api.film(ch, motion, [f, f.with_suffix(".webm" if clear else ".mp4")] if film else f, transparent=clear, size=tuple(a["size"]) if a.get("size") else (320, 420) if clear else None, says=says, mood=a.get("mood") or None, view=view, tier=a.get("tier") or (2 if near else 3), light=a.get("light") or "studio", frames=int(a.get("moments") or 8), progress=say)
    d = {"name": ch.name} | {k: r[k] for k in ("motion", "label", "seconds", "loop")} | ({"speed_m_per_s": r["speed"]} if r["speed"] else {}) | ({"events": r["events"]} if r["events"] else {})
    d["picture"] = {"file": r["files"][0], "shows": f"{view}, from left to right, row by row, with the time of each moment", "tier": f"{r['tier']} {r['tier_name']}"}
    if r.get("sprites"):
        d["picture"] |= {"shows": f"{view}, from left to right, row by row", "sprites": r["sprites"], "background": "none: the file is a PNG with transparency; you see it on grey"}
    if film:
        d["film"] = r["files"][1]
    if r["warnings"]:
        d["warnings"] = r["warnings"]
    return d | {"next": f"export_humanoid(name=\"{ch.name}\", animations=[\"{r['motion']}\", ...]) puts clips into the game files." + (" The spoken sentence is no clip and is not in them: the game moves the mouth with the 15 visemes, their weights stand in <name>.humanoid.json under expressions, visemes." if says else "")}, r["files"][0]


_FILM = ("film", "final", "high", "cinematic", "blender", "best")


def usual(tool, a):
    """Roughly how many seconds a job takes on a computer with nothing else to do: for the answer "still running"."""
    def picture(views, tier, film):
        n = max(1, len(views) if isinstance(views, (list, tuple)) else 1)
        t = str(tier or "").strip()
        near = any(str(v).split(":")[0] in ("face", "closeup", "eyes", "eye", "mouth", "nose", "cheek", "ear", "head", "hair", "hands", "feet") for v in (views if isinstance(views, (list, tuple)) else [views]))
        return 60 + 35 * n if film or t == "1" else {"2": 24, "3": 13, "4": 9, "5": 3}.get(t, 24 if near else 13) + n

    views, tier, film = a.get("views") or ["portrait", "full"], a.get("tier"), str(a.get("quality") or "").lower() in _FILM
    look = _bool(a.get("picture"), True)
    if tool == "view_humanoid":
        n = len(several(a.get("name") or ""))
        if n > 1:
            return 8 + min(n, 12) * {"2": 30, "4": 10, "5": 5}.get(str(tier or "").strip(), 16)
        return 8 + 5 * len(a["variants"]) if a.get("variants") else picture(views, tier, film)
    if tool in ("create_humanoid", "edit_humanoid"):
        return 2 + (picture(views, tier, False) if look else 0)
    if tool == "random_humanoids":
        n = int(a.get("count") or 4)
        return 2 + .1 * n + (12 + 5 * min(n, 8) if _bool(a.get("picture"), n <= 4) else 0)
    if tool == "mix_humanoids":
        return 2 + (25 if look else 0)
    if tool == "animate_humanoid":
        return 35 + (40 if _bool(a.get("film")) else 0)
    tiers = a.get("tiers") or [2]
    return 5 + len(several(a.get("name") or "")) * sum({"1": 230, "2": 100, "3": 35, "4": 18, "5": 7}.get(str(t), 60) for t in (tiers if isinstance(tiers, (list, tuple)) else [tiers])) + 25 * sum(f in ("fbx", "blend", "abc", "usdz", "obj") for f in a.get("formats") or ()) + 8 * bool(a.get("animations"))


HEAVY_TOOLS = {"create_humanoid": do_create, "edit_humanoid": do_edit, "view_humanoid": do_view, "animate_humanoid": do_animate, "export_humanoid": do_export, "random_humanoids": do_random, "mix_humanoids": do_mix}


def small_jpeg(path):
    """The picture as base64 JPEG that every client accepts"""
    import io

    from PIL import Image

    p = pathlib.Path(path)
    with Image.open(p) as im:
        if im.mode == "RGBA":  # cut out: on grey
            back = Image.new("RGBA", im.size, (112, 116, 122, 255))
            back.alpha_composite(im)
            im = back
        im = im.convert("RGB")
        if p.suffix.lower() in (".jpg", ".jpeg") and max(im.size) <= PICTURE_SIDE and p.stat().st_size <= PICTURE_BYTES:
            return base64.b64encode(p.read_bytes()).decode()
        im.thumbnail((PICTURE_SIDE, PICTURE_SIDE), Image.LANCZOS)
        for q in (90, 84, 76, 66, 50):
            b = io.BytesIO()
            im.save(b, "JPEG", quality=q)
            if b.tell() <= PICTURE_BYTES:
                break
        return base64.b64encode(b.getvalue()).decode()


def _own_pipes():
    """Keep standard input and output for the protocol: whatever a library or a child process prints goes to standard error, and nobody else reads our input."""
    out, inp = os.fdopen(os.dup(1), "wb"), os.fdopen(os.dup(0), "rb")
    os.dup2(2, 1)
    n = os.open(os.devnull, os.O_RDONLY)
    os.dup2(n, 0)
    sys.stdout = sys.stderr
    for s in (sys.stderr,):
        try:
            s.reconfigure(encoding="utf-8", errors="replace")
        except (AttributeError, ValueError):
            pass
    return inp, out


def _own_memory():
    """GB that this process holds"""
    if sys.platform == "win32":
        import ctypes

        class C(ctypes.Structure):
            _fields_ = [("cb", ctypes.c_uint32), ("faults", ctypes.c_uint32)] + [(k, ctypes.c_size_t) for k in ("peak", "ram", "a", "b", "c", "d", "page", "most")]

        c = C()
        c.cb = ctypes.sizeof(C)
        get = ctypes.WinDLL("psapi").GetProcessMemoryInfo
        get.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_uint32]
        return c.page / 2**30 if get(-1, ctypes.byref(c), c.cb) else 0.0
    try:
        return int(open("/proc/self/statm").read().split()[1]) * os.sysconf("SC_PAGE_SIZE") / 2**30
    except (OSError, ValueError):
        return 0.0


def _slim(most=2.5):
    """People of the last jobs are kept for the next change, but a program that waits in the background must not hold the memory of the computer: above this only the last one stays, then nobody"""
    for keep in (1, 0):
        if _own_memory() < most:
            return
        while len(_people) > keep:
            _people.pop(next(iter(_people)))
        gc.collect()


def worker():
    """The second process: reads {"id", "tool", "args"} lines, one job at a time."""
    inp, out = _own_pipes()
    lock, jobs, dropped = threading.Lock(), queue.Queue(), set()

    def send(m):
        with lock:
            out.write((json.dumps(m, ensure_ascii=False, default=str) + "\n").encode())
            out.flush()

    def read():
        for line in inp:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            if "drop" in m:
                dropped.add(m["drop"])
            else:
                jobs.put(m)
        os._exit(0)

    threading.Thread(target=read, daemon=True).start()
    from .api import HumanoidError

    while True:
        m = jobs.get()
        i = m["id"]
        if i in dropped:
            continue
        try:
            if m["tool"] == "warm":  # somebody will soon want a picture
                from . import model, quick  # noqa: F401

                model.base()
                continue
            from . import room

            say = lambda f, t, i=i: send({"id": i, "progress": round(float(f), 3), "text": t})
            say(.01, "starting")
            if room.memory() < 2.5:
                say(.02, "waiting for free memory")
                room.wait(2.5, seconds=60)
            d, f = HEAVY_TOOLS[m["tool"]](m["args"], say, lambda d, i=i: send({"id": i, "partial": d}))
            send({"id": i, "data": d, "image": small_jpeg(f) if f else None})
        except (HumanoidError, Trouble) as e:
            send({"id": i, "error": str(e)})
        except MemoryError:
            _people.clear()
            send({"id": i, "error": "There was not enough free memory. Close other programs, or use a higher tier number (3 to 5 need far less than 1)."})
        except Exception as e:  # noqa: BLE001 - one bad job must not end the others
            traceback.print_exc()
            send({"id": i, "error": f"{type(e).__name__}: {e}. This is a mistake in the program, not in your request; other views, tiers or values may work."})
        _slim()


# ---------------------------------------------------------------- jobs, seen from the first process
class Job:
    def __init__(self, id, tool, args, key):
        self.id, self.tool, self.args, self.key = id, tool, args, key
        self.t, self.begun, self.end = time.time(), None, None
        self.progress, self.text, self.partial, self.data, self.image, self.error = 0.0, "waiting", None, None, None, None
        self.seen = False
        self.changed = threading.Condition()

    @property
    def done(self):
        return self.end is not None

    def finish(self, data=None, image=None, error=None):
        with self.changed:
            if not self.done:
                self.data, self.image, self.error, self.end = data, image, error, time.time()
            self.changed.notify_all()

    def row(self):
        return {"job": self.id, "tool": self.tool, "about": str(self.args.get("name") or self.args.get("description") or "")[:40], "status": ("failed" if self.error else "finished") if self.done else "running", "seconds": round((self.end or time.time()) - self.t), "doing": self.text if not self.done else None}


class Work:
    """The second process and its queue"""

    def __init__(self):
        self.lock, self.proc, self.jobs, self.n, self.last = threading.RLock(), None, {}, 0, time.time()
        self.pace = 1.4  # how much slower than usual this computer is just now, learned from the jobs that are done
        threading.Thread(target=self._tidy, daemon=True).start()

    def _start(self):
        if self.proc and self.proc.poll() is None:
            return
        env = os.environ | {"PYTHONPATH": os.pathsep.join(x for x in (str(ROOT), os.environ.get("PYTHONPATH")) if x), "PYTHONIOENCODING": "utf-8"}
        flags = 0x08000000 | 0x4000 if sys.platform == "win32" else 0  # no window, and the person at the computer goes first
        self.proc = subprocess.Popen([sys.executable, "-P", "-c", "from hm import mcp; mcp.worker()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=str(ROOT), creationflags=flags)
        threading.Thread(target=self._read, args=(self.proc,), daemon=True).start()

    def _write(self, m):
        self.proc.stdin.write((json.dumps(m, ensure_ascii=False) + "\n").encode())
        self.proc.stdin.flush()

    def _post(self, m):
        self._start()
        try:
            self._write(m)
        except OSError:  # it died a moment ago
            self.proc = None
            self._start()
            self._write(m)

    def occupied(self, a):
        """The second process has something else to do for a while, and nothing about this very person"""
        jobs = [x for x in list(self.jobs.values()) if not x.done]
        names = {str(x.args.get(k)).strip().lower() for x in jobs for k in ("name", "first", "second", "save_as") if x.args.get(k)}
        return bool(jobs) and bool(a.get("name")) and not {str(a[k]).strip().lower() for k in ("name", "save_as") if a.get(k)} & names and all(x.args.get("name") or x.tool != "create_humanoid" for x in jobs)

    def warm(self):
        with self.lock:
            if not (self.proc and self.proc.poll() is None):
                self.last = time.time()
                try:
                    self._post({"id": "warm", "tool": "warm"})
                except OSError:
                    pass

    def submit(self, tool, args):
        stamp = 0
        for k in ("name", "first", "second"):
            f = locate(args[k]) if args.get(k) else None
            stamp += f.stat().st_mtime_ns if f else 0
        key = tool + dump([args, stamp])
        with self.lock:
            self.last = time.time()
            for j in self.jobs.values():
                if j.key == key and (not j.done or not j.seen and not j.error and time.time() - j.end < 600):
                    return j
            self.n += 1
            j = self.jobs[f"job-{self.n}"] = Job(f"job-{self.n}", tool, args, key)
            for old in [k for k, x in self.jobs.items() if x.done][:-40]:
                del self.jobs[old]
            self._post({"id": j.id, "tool": tool, "args": args})
            return j

    def check(self, tool, a):
        """Nobody of that name, no such engine, format or clip: said at once, not after minutes in the queue"""
        from . import api

        sane(tool, a)
        need = [a[k] for k in (("first", "second") if tool == "mix_humanoids" else ("name",)) if a.get(k)] if tool in ("edit_humanoid", "view_humanoid", "animate_humanoid", "export_humanoid", "mix_humanoids") else []
        jobs = [x for x in list(self.jobs.values()) if not x.done]
        if any(x.tool == "random_humanoids" or x.tool in ("create_humanoid", "mix_humanoids") and not x.args.get("name") for x in jobs):
            return  # somebody whose name nobody knows yet is on the way
        soon = {api.file_name(x.args[k]).lower() for x in jobs for k in ("name", "save_as") if x.args.get(k)}
        for n in need:
            for x in several(n) if tool in ("view_humanoid", "export_humanoid") else [n]:
                if locate(x) is None and api.file_name(x).lower() not in soon and not api.registry.find_preset(x):
                    raise Trouble(unknown(x))

    def left(self, j):
        """Seconds until this job is done, roughly, with those that come before it"""
        def one(x):
            t = time.time() - x.begun if x.begun else 0
            all_ = usual(x.tool, x.args) * self.pace
            if x.progress >= .1 and t > 5:  # it says itself how far it is: take the longer of the two
                return max(all_ - t, t * (1 - x.progress) / x.progress, 4)
            return max(all_ - t, all_ * .15, 4)

        return sum(one(x) for x in list(self.jobs.values()) if not x.done and x.t <= j.t)

    def cancel(self, j):
        with self.lock:
            running = next((x for x in self.jobs.values() if not x.done), None)
            j.finish(error="Stopped on request.")
            if running is j and self.proc:  # the only sure way to stop it; the others start again
                self.proc.kill()
                self.proc.wait(10)
                self.proc = None
                for x in self.jobs.values():
                    if not x.done:
                        self._post({"id": x.id, "tool": x.tool, "args": x.args})
            elif self.proc:
                self._write({"drop": j.id})

    def _read(self, proc):
        for line in proc.stdout:
            try:
                m = json.loads(line)
            except ValueError:
                continue
            j = self.jobs.get(m.get("id"))
            self.last = time.time()
            if j is None:
                continue
            if "data" in m or "error" in m:
                if "data" in m and j.begun:
                    if usual(j.tool, j.args) >= 8:  # a change without a picture takes .1 s: it drove the pace down to .3, and every long job had "about 5 seconds left"
                        self.pace = .5 * self.pace + .5 * min(max((time.time() - j.begun) / max(usual(j.tool, j.args), 1), .3), 6)
                j.finish(m.get("data"), m.get("image"), m.get("error"))
            else:
                with j.changed:
                    j.begun = j.begun or time.time()
                    if "partial" in m:
                        j.partial = m["partial"]
                    else:
                        j.progress, j.text = max(j.progress, m["progress"]), m["text"]
                    j.changed.notify_all()
        proc.wait()
        with self.lock:
            if self.proc is proc:
                self.proc = None
                for j in self.jobs.values():
                    if not j.done:
                        j.finish(error="The building process stopped in the middle of this (most often: the computer ran out of memory). It starts again by itself: try once more, or use a higher tier number, which needs less memory.")

    def _tidy(self):
        while True:
            time.sleep(min(30, IDLE / 4))
            with self.lock:
                if self.proc and time.time() - self.last > IDLE and all(j.done for j in self.jobs.values()):
                    try:
                        self.proc.stdin.close()
                    except OSError:
                        pass
                    self.proc = None

    def stop(self):
        with self.lock:
            if self.proc:
                self.proc.kill()
                self.proc = None


# ---------------------------------------------------------------- the server
class Server:
    def __init__(self, inp, out):
        self.inp, self.out, self.lock = inp, out, threading.Lock()
        self.work, self.busy, self.cancelled, self.quick = Work(), {}, set(), threading.Lock()

    def send(self, m):
        with self.lock:
            try:
                self.out.write((json.dumps(m, ensure_ascii=False, default=str) + "\n").encode("utf8", "replace"))
                self.out.flush()
            except (OSError, ValueError):  # the client is gone
                self.work.stop()
                os._exit(0)

    def run(self):
        for line in self.inp:
            line = line.strip()
            if not line:
                continue
            try:
                m = json.loads(line)
            except ValueError as e:
                self.send({"jsonrpc": "2.0", "id": None, "error": {"code": -32700, "message": f"Not JSON: {e}"}})
                continue
            for x in m if isinstance(m, list) else [m]:
                if isinstance(x, dict):
                    self.take(x)
        end = time.time() + 5  # let quick answers out, then go
        while self.busy and time.time() < end and not all(self.busy.values()):
            time.sleep(.02)
        self.work.stop()

    def take(self, m):
        i, method, p = m.get("id"), m.get("method"), m.get("params")
        p = p if isinstance(p, dict) else {}
        if method is None:  # an answer to something we never asked
            return
        if i is None:
            if method == "notifications/cancelled":
                self.cancelled.add(str(p.get("requestId")))  # the work goes on: the next try picks it up
            return
        meta = p.get("_meta") if isinstance(p.get("_meta"), dict) else {}
        wants = meta.get("io.modelcontextprotocol/protocolVersion")
        if method == "tools/call":
            self.busy[str(i)] = False
            threading.Thread(target=self.call, args=(i, p, meta, bool(wants)), daemon=True).start()
            return
        try:
            if wants and wants not in STATELESS + HANDSHAKE:
                raise Refuse(-32022, f"Protocol version {wants} is not supported.", {"supported": list(STATELESS), "requested": wants})
            r = self.answer(method, p)
            self.send({"jsonrpc": "2.0", "id": i, "result": self.dress(r, wants, method)})
        except Refuse as e:
            self.send({"jsonrpc": "2.0", "id": i, "error": {"code": e.code, "message": str(e)} | ({"data": e.data} if e.data else {})})
        except Exception as e:  # noqa: BLE001
            traceback.print_exc()
            self.send({"jsonrpc": "2.0", "id": i, "error": {"code": -32603, "message": f"{type(e).__name__}: {e}"}})

    @staticmethod
    def dress(r, wants, method=""):
        """The protocol without handshake wants to know with every answer who speaks."""
        if not wants:
            return r
        r = {**r, "resultType": "complete", "_meta": {"io.modelcontextprotocol/serverInfo": INFO}}
        if method.endswith("/list") or method in ("server/discover", "resources/read"):
            r |= {"cacheScope": "private", "ttlMs": 0}
        return r

    def answer(self, method, p):
        can = {"tools": {"listChanged": False}, "resources": {"listChanged": False, "subscribe": False}, "prompts": {"listChanged": False}}
        if method == "initialize":
            v = p.get("protocolVersion")
            return {"protocolVersion": v if v in HANDSHAKE + STATELESS else HANDSHAKE[0], "capabilities": can, "serverInfo": INFO, "instructions": GUIDE}
        if method == "server/discover":
            return {"supportedVersions": list(STATELESS), "capabilities": can, "instructions": GUIDE}
        if method in ("ping", "logging/setLevel"):
            return {}
        if method == "tools/list":
            return {"tools": [{"name": n} | {k: t[k] for k in ("title", "description", "inputSchema", "annotations")} for n, t in TOOLS.items()]}
        if method == "resources/list":
            from . import api

            r = [{"uri": "humanoid://guide", "name": "guide", "title": "Guide for AIs", "description": "How to make good characters: the loop, recipes, engines", "mimeType": "text/markdown"},
                 {"uri": "humanoid://engines", "name": "engines", "title": "Into the game engine", "description": "Godot, Unity, Unreal, three.js, Babylon.js, Roblox, VRM, Blender: import, materials, speech, looks, motion, levels of detail", "mimeType": "text/markdown"},
                 {"uri": "humanoid://skill", "name": "skill", "title": "Skill file", "description": "A SKILL.md with the right paths of this computer, for the skills folder of a game project", "mimeType": "text/markdown"},
                 {"uri": "humanoid://schema", "name": "schema", "title": "JSON Schema of a character", "description": "Every control with its range", "mimeType": "application/schema+json"}]
            return {"resources": r + [{"uri": f"humanoid://characters/{pathlib.Path(s['file']).stem}", "name": s["name"], "description": f"Saved {s['changed']}", "mimeType": "application/json"} for s in api.saved()[:100]]}
        if method == "resources/templates/list":
            return {"resourceTemplates": [{"uriTemplate": "humanoid://characters/{name}", "name": "character", "description": "The spec of a saved humanoid", "mimeType": "application/json"}, {"uriTemplate": "humanoid://controls/{id}", "name": "control", "description": "One control with all its options", "mimeType": "application/json"}]}
        if method == "resources/read":
            return {"contents": [self.resource(str(p.get("uri", "")))]}
        if method == "prompts/list":
            return {"prompts": [{"name": "make_character", "title": "Make a character", "description": "Build a character step by step, check it in pictures and export it", "arguments": [{"name": "description", "description": "Who it is", "required": True}, {"name": "engine", "description": "unity, unreal, godot ...", "required": False}]}]}
        if method == "prompts/get":
            if p.get("name") != "make_character":
                raise Refuse(-32602, f"Unknown prompt: {p.get('name')}")
            x = p.get("arguments") or {}
            t = (f"Make this character with the humanoid-maker tools: {x.get('description', '')}\nCreate it from words, look at the picture and at \"problems\", correct what does not fit with edit_humanoid (face first, then hair, then clothes), check face, closeup and full:back with view_humanoid"
                 + (f", then export it for {x['engine']}." if x.get("engine") else ", then ask me which engine to export it for."))
            return {"description": "Make a character", "messages": [{"role": "user", "content": {"type": "text", "text": t}}]}
        raise Refuse(-32601, f"Method not found: {method}")

    def resource(self, uri):
        from . import api

        kind, _, rest = uri.removeprefix("humanoid://").partition("/")
        if uri.startswith("humanoid://"):
            if kind == "guide":
                f = ROOT / "docs" / "AI_GUIDE.md"
                return {"uri": uri, "mimeType": "text/markdown", "text": f.read_text(encoding="utf8") if f.is_file() else GUIDE}
            if kind == "engines" and (f := ROOT / "docs" / "ENGINES.md").is_file():
                return {"uri": uri, "mimeType": "text/markdown", "text": f.read_text(encoding="utf8")}
            if kind == "skill" and (f := ROOT / "docs" / "skill" / "humanoid-maker" / "SKILL.md").is_file():
                return {"uri": uri, "mimeType": "text/markdown", "text": f.read_text(encoding="utf8").replace("C:/path/to/humanoid-maker", ROOT.as_posix()).replace(" (put the real path here and in the commands below)", "")}
            if kind == "schema":
                from . import registry

                return {"uri": uri, "mimeType": "application/schema+json", "text": dump(registry.schema(short=True))}
            if kind == "characters" and rest and locate(rest):
                return {"uri": uri, "mimeType": "application/json", "text": locate(rest).read_text(encoding="utf8")}
            if kind == "controls" and rest:
                try:
                    return {"uri": uri, "mimeType": "application/json", "text": dump(api.control(rest))}
                except api.HumanoidError as e:
                    raise Refuse(-32602, str(e), {"uri": uri}) from None
        raise Refuse(-32602, f"Unknown resource: {uri}. There are humanoid://guide, humanoid://engines, humanoid://skill, humanoid://schema, humanoid://characters/<name> and humanoid://controls/<id>.", {"uri": uri})

    # ---- tools/call
    def call(self, i, p, meta, wants):
        name, token = str(p.get("name")), meta.get("progressToken")
        try:
            if name not in TOOLS:
                near = difflib.get_close_matches(name, TOOLS, 1, .3)
                raise Trouble(f"Unknown tool: {name}." + (f" Did you mean {near[0]}?" if near else "") + f" Tools: {', '.join(TOOLS)}.")
            a = tidy(name, p.get("arguments"))
            odd = strangers(name, a)
            if name == "job_status":
                r = self.status(a, i, token)
            elif name in ("create_humanoid", "edit_humanoid") and not _bool(a.get("picture"), True) and self.work.occupied(a):  # only words and numbers: no need to stand in the queue
                with self.quick:
                    d, _ = HEAVY_TOOLS[name](a, lambda f, t: None, lambda d: None)
                r = self.pack(d)
            elif TOOLS[name]["heavy"]:
                self.busy[str(i)] = True
                self.work.check(name, a)
                r = self.wait(self.work.submit(name, a), i, token, WAIT)
            else:
                if name == "find_options":
                    self.work.warm()
                d, im = LIGHT_TOOLS[name](a)
                r = self.pack(d, im)
            if odd:
                d = json.loads(r["content"][0]["text"])
                r["content"][0]["text"] = dump(d | {"problems": [*d.get("problems", ()), odd]})
        except Exception as e:  # noqa: BLE001
            from .api import HumanoidError

            if isinstance(e, (Trouble, HumanoidError)):
                r = self.pack({"error": str(e)}, None, True)
            else:
                traceback.print_exc()
                r = self.pack({"error": f"{type(e).__name__}: {e}. This is a mistake in the program, not in your request."}, None, True)
        if str(i) not in self.cancelled:
            self.send({"jsonrpc": "2.0", "id": i, "result": self.dress(r, wants)})
        self.busy.pop(str(i), None)

    @staticmethod
    def pack(d, image=None, bad=False):
        c = [{"type": "text", "text": dump(d)}]
        if image:
            c.append({"type": "image", "data": image, "mimeType": "image/jpeg"})
        return {"content": c, "isError": bad}

    def status(self, a, i, token):
        j = self.work.jobs.get(str(a.get("job") or ""))
        if j is None:
            rows = [x.row() for x in self.work.jobs.values()]
            if a.get("job"):
                raise Trouble(f"There is no job '{a['job']}'" + (f". Jobs: {', '.join(r['job'] for r in rows)}." if rows else ": nothing was started since the server came up. Call the tool again."))
            return self.pack({"jobs": rows or "none"})
        if a.get("cancel"):
            self.work.cancel(j)
            return self.pack(j.row())
        return self.wait(j, i, token, max(0, min(float(a.get("wait", WAIT)), WAIT + 10)))

    def wait(self, j, i, token, seconds):
        """Wait for a job and tell the client how far it is. Not finished in time: an answer that says how to go on."""
        end, shown, last = time.time() + seconds, 0.0, 0.0
        while not j.done and time.time() < end and str(i) not in self.cancelled:
            with j.changed:
                j.changed.wait(min(1.0, max(end - time.time(), .01)))
            if token is not None and not j.done and (j.progress > shown or time.time() - last > 5):
                shown, last = max(j.progress, shown + .001), time.time()
                self.send({"jsonrpc": "2.0", "method": "notifications/progress", "params": {"progressToken": token, "progress": round(shown, 4), "total": 1, "message": f"{j.text} ({time.time() - j.t:.0f} s)"}})
        if j.done:
            j.seen = True
            return self.pack({"error": j.error}, None, True) if j.error else self.pack(j.data, j.image)
        before = sum(not x.done and x.t < j.t for x in list(self.work.jobs.values()))
        d = {"status": "running", "job": j.id, "seconds": round(time.time() - j.t), "doing": j.text if not before else f"waiting for {before} earlier job(s)", "progress": f"{j.progress * 100:.0f}%", "seconds_left": f"about {max(5, 5 * round(self.work.left(j) / 5))}",
             "next": f"Nothing went wrong, this work takes a while. Call job_status with {{\"job\": \"{j.id}\"}}: it waits up to {WAIT:.0f} s and returns the finished result" + (" with the picture" if j.tool != "export_humanoid" else "") + ". Do not send the same request again. "
                     "Meanwhile these answer at once: find_options, explain_control, saved_humanoids, and create_humanoid or edit_humanoid with picture=false for other people."}
        return self.pack({**(j.partial or {}), **d})


class Refuse(Exception):
    def __init__(self, code, text, data=None):
        super().__init__(text)
        self.code, self.data = code, data


def main():
    if sys.stdin is None or sys.stdin.isatty():
        print("This is the MCP server for AIs. It is started by the AI program, not by hand. Settings for that program: humanoid doctor", file=sys.stderr)
    inp, out = _own_pipes()
    s = Server(inp, out)
    try:
        s.run()
    except KeyboardInterrupt:
        s.work.stop()
    sys.stderr.flush()
    os._exit(0)


if __name__ == "__main__":
    main()
