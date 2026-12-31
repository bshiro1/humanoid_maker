"""The studio server: standard library only, reachable from this computer only.

    python -m hm studio            (or start_studio.bat / .command / .sh)

Every address needs the token that is in the link the studio prints. Requests from other sites are refused (Host, Origin and
Sec-Fetch-Site are checked). Long jobs (Blender pictures, exports) run in a process of their own, see hm/studio/job.py."""
from __future__ import annotations

import argparse
import functools
import http.client
import http.server
import json
import mimetypes
import os
import pathlib
import re
import secrets
import socket
import struct
import subprocess
import sys
import threading
import time
import traceback
import urllib.parse
import webbrowser

from .. import api, registry

HERE = pathlib.Path(__file__).resolve().parent
WEB = HERE / "web"
PORT = 8765
TYPES = {".mp4": "video/mp4", ".webp": "image/webp", ".js": "text/javascript; charset=utf-8", ".css": "text/css; charset=utf-8", ".html": "text/html; charset=utf-8", ".txt": "text/plain; charset=utf-8", ".svg": "image/svg+xml", ".jpg": "image/jpeg", ".png": "image/png", ".ico": "image/x-icon"}
POLICY = "default-src 'self'; script-src 'self'; style-src 'self' 'unsafe-inline'; img-src 'self' blob: data:; connect-src 'self'; frame-ancestors 'none'; base-uri 'none'; form-action 'none'"


SHOWN = (".jpg", ".png", ".mp4", ".webp")  # what the page shows from the folder with pictures


class Problem(Exception):
    """Something to tell the person at the page, in plain words."""

    def __init__(self, text, code=400):
        super().__init__(text)
        self.code = code


# ---------------------------------------------------------------- long jobs
class Jobs:
    """Film pictures and exports, one after the other, each in its own process so that it can be stopped at any moment."""

    def __init__(self):
        self.lock, self.all, self.n, self.wake = threading.Lock(), {}, 0, threading.Condition()
        threading.Thread(target=self._loop, name="studio-jobs", daemon=True).start()

    def add(self, kind, title, data):
        with self.lock:
            self.n += 1
            j = {"id": self.n, "kind": kind, "title": title, "state": "waiting", "progress": 0.0, "text": "waiting", "made": time.time(), "result": None, "error": None, "_data": data, "_proc": None}
            self.all[j["id"]] = j
            for k in sorted(self.all)[:-40]:
                if self.all[k]["state"] in ("done", "failed", "stopped"):
                    del self.all[k]
        with self.wake:
            self.wake.notify_all()
        return self.show(j)

    @staticmethod
    def show(j):
        d = {k: v for k, v in j.items() if k[0] != "_"}
        d["seconds"] = round((j.get("ended") or time.time()) - j["begun"], 1) if j.get("begun") else 0
        if j["state"] == "running" and d["seconds"] > 25 and j["progress"] < .1:
            from .. import room

            if room.memory() < 4:
                d["text"] = "waiting: the computer is busy with other programs"
        return d

    def list(self):
        with self.lock:
            return [self.show(j) for j in self.all.values()]

    def cancel(self, i):
        with self.lock:
            j = self.all.get(int(i))
            if j is None:
                raise Problem("This job is not known any more.", 404)
            if j["state"] == "waiting":
                j["state"], j["text"] = "stopped", "stopped"
            elif j["state"] == "running":
                j["state"], j["text"] = "stopped", "stopped"
                _kill(j["_proc"])
            return self.show(j)

    def stop(self):
        for j in list(self.all.values()):
            if j["state"] in ("waiting", "running"):
                self.cancel(j["id"])

    def _loop(self):
        while True:
            with self.lock:
                j = next((j for j in self.all.values() if j["state"] == "waiting"), None)
            if j is None:
                with self.wake:
                    self.wake.wait(2)
                continue
            try:
                self._run(j)
            except Exception as e:
                traceback.print_exc()
                j["state"], j["error"] = "failed", str(e)

    def _run(self, j):
        flags = {"creationflags": 0x08000000 | 0x00004000} if sys.platform == "win32" else {"start_new_session": True}  # no window, below normal priority
        env = dict(os.environ, PYTHONPATH=str(registry.ROOT) + os.pathsep + os.environ.get("PYTHONPATH", ""), PYTHONIOENCODING="utf-8")
        with self.lock:
            if j["state"] != "waiting":
                return
            p = j["_proc"] = subprocess.Popen([sys.executable, "-m", "hm.studio.job"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, cwd=str(registry.ROOT), env=env, text=True, encoding="utf-8", errors="replace", **flags)
            j["state"], j["begun"] = "running", time.time()
        tail = []
        t = threading.Thread(target=lambda: tail.extend(p.stderr.readlines()[-30:]), daemon=True)
        t.start()
        try:
            p.stdin.write(json.dumps(j["_data"]))
            p.stdin.close()
        except OSError:
            pass
        for line in p.stdout:
            if not line.startswith("@@"):
                continue
            d = json.loads(line[2:])
            with self.lock:
                if "progress" in d:
                    j["progress"], j["text"] = d["progress"], d["text"]
                j["result"] = d.get("result", j["result"])
                j["error"] = d.get("error", j["error"])
        p.wait()
        t.join(2)
        with self.lock:
            j["ended"] = time.time()
            if j["state"] == "running":
                if j["result"] is not None and not j["error"]:
                    j["state"], j["progress"], j["text"] = "done", 1.0, "done"
                else:
                    j["state"] = "failed"
                    j["error"] = j["error"] or "It stopped without an answer. " + " ".join(x.strip() for x in tail[-3:])[-400:]


def _kill(p):
    if p is None or p.poll() is not None:
        return
    try:
        if sys.platform == "win32":
            subprocess.run(["taskkill", "/PID", str(p.pid), "/T", "/F"], capture_output=True, creationflags=0x08000000, timeout=20)
        else:
            import signal

            os.killpg(p.pid, signal.SIGKILL)
    except Exception:
        p.kill()


# ---------------------------------------------------------------- the application
class Studio:
    def __init__(self, spec=None, tier=2, fresh=False):
        from .live import Session

        self.token = secrets.token_urlsafe(18)
        self.memory = api.home() / ".studio" / "session.json"
        self.session = Session(tier=tier)
        self.jobs = Jobs()
        self.note = None
        self._dirty = threading.Event()
        self.folders = set()  # folders this studio wrote to: only these may be opened
        if spec is not None:
            self.session.replace(whole(api.read(spec)), "Open")
            self.session.past.clear()
        else:
            self._remember(fresh)
        threading.Thread(target=self._keep, name="studio-autosave", daemon=True).start()

    # ---- nothing gets lost
    def _remember(self, fresh=False):
        s = self.session
        try:
            js = {} if fresh else json.loads(self.memory.read_text(encoding="utf8"))
        except (OSError, ValueError):
            js = {}
        try:
            if js.get("now"):
                s.replace(js["now"], "Start")
                s.past.clear()
                for label, spec in js.get("past", [])[-40:]:
                    vals, _ = registry.resolve(spec)
                    s.past.append((label, spec.get("name") or "Humanoid", int(spec.get("seed") or 0), vals))
                s.now = ("Start",) + s.now[1:]
                self.note = "Your last character is back."
                return
        except Exception:
            traceback.print_exc()
        s.replace(first(), "Start")
        s.past.clear()

    def _keep(self):
        while True:
            self._dirty.wait()
            time.sleep(.6)
            self._dirty.clear()
            try:
                self.write_memory()
            except Exception:
                traceback.print_exc()

    def write_memory(self):
        s = self.session
        with s.lock:
            now, past = s.person.spec(), list(s.past[-40:])
        spec = lambda st: {"humanoid": 1, "name": st[1], "seed": st[2], "params": registry.compact(st[3])}
        self.memory.parent.mkdir(parents=True, exist_ok=True)
        t = self.memory.with_suffix(f".{os.getpid()}.tmp")
        t.write_text(json.dumps({"now": now, "past": [[st[0], spec(st)] for st in past]}, ensure_ascii=False), encoding="utf8")
        os.replace(t, self.memory)

    # ---- what the page needs to know
    def state(self, **more):
        s = self.session
        with s.lock:
            p = s.person
            return {"name": p.name, "seed": p.seed, "values": dict(p.values), "rev": s.rev, "tier": s.tier, "steps": s.steps()} | more

    def start(self):
        from . import lights, regions

        note, self.note = self.note, None
        return self.state(sections=registry.SECTIONS, tiers=[{"id": k, "name": v} for k, v in api.TIERS.items()], lights=[{"id": k, "label": v} for k, v in lights.LABELS.items()], regions=regions.table(), blender=_blender(), people=has("hm.people"), motion=has("hm.motion"), note=note, home=str(api.home()),
                          slots=slots())

    # ---- what the page can do
    def op_undo(self, d):
        label = self.session.undo()
        return self.state(said=f"Undone: {label}" if label else "Nothing left to undo")

    def op_redo(self, d):
        label = self.session.redo()
        return self.state(said=f"Done again: {label}" if label else "Nothing left to redo")

    def op_set(self, d):
        """Several values at once as one step: {"params": {...}, "label": "Smoky eyes"}"""
        diff, notes = self.session.change(d.get("params") or {}, d.get("name"), d.get("seed"))
        self.session.commit(d.get("label") or "Change")
        self._dirty.set()
        return self.state(changed=list(diff), notes=notes)

    def op_open(self, d):
        """{"spec": anything api.read understands, "label"}"""
        spec = whole(api.read(d.get("spec")))
        notes = self.session.replace(spec, d.get("label") or f"Open {spec.get('name') or 'character'}")
        self._dirty.set()
        return self.state(notes=notes)

    def op_new(self, d):
        return self.op_open({"spec": {"name": "Humanoid", "seed": secrets.randbelow(100000), "params": {}}, "label": "New character"})

    def op_tier(self, d):
        self.session.set_tier(api._tier(d.get("tier", 2)))
        return self.state()

    def op_save(self, d):
        p = self.session.person
        if d.get("name"):
            self.session.change({}, name=str(d["name"])[:60])
            self.session.commit("Name")
            p = self.session.person
        f = pathlib.Path(api.save(p))
        self.folders.add(str(f.parent))
        self._dirty.set()
        return self.state(file=str(f), said=f"Saved as {f.name}")

    def op_delete(self, d):
        """Saved characters are moved aside, never destroyed."""
        f = api.home() / "characters" / (api.file_name(d.get("name", "")) + ".json")
        if not f.is_file():
            raise Problem("This character is not there any more.", 404)
        bin_ = api.home() / ".studio" / "deleted"
        bin_.mkdir(parents=True, exist_ok=True)
        os.replace(f, bin_ / f"{f.stem}_{int(time.time())}.json")
        return {"said": f"{f.stem} was moved to {bin_}"}

    def op_random(self, d):
        """{"section": None or "Face", "locked": [ids], "seed"}"""
        p = self.session.person
        seed = int(d.get("seed") or secrets.randbelow(10 ** 6))
        locked, sec = set(d.get("locked") or ()), d.get("section")
        P = registry.params()
        if not has("hm.people"):
            if sec:
                raise Problem("Random sections need hm/people.py, which is still being made. \"New face\" works already.")
            return self.op_set({"params": {} if "identity.face_seed" in locked else {"identity.face_seed": 0}, "seed": seed, "label": "New face"}) | {"said": "A new face. Full random people arrive with hm/people.py."}
        spec = api.randomize(seed=seed)
        vals, _ = registry.resolve(spec)
        keep = {k for k, q in P.items() if k in locked or q.section in ("Pose", "Output") or (sec and q.section != sec)}
        new = {k: (p.values[k] if k in keep else v) for k, v in vals.items()}
        s = self.session
        with s.news:
            s.replace({"name": p.name if sec else spec.get("name") or p.name, "seed": p.seed if sec and sec not in ("Face", "Identity") else int(spec.get("seed") or seed), "params": registry.compact(new)}, f"Random {sec.lower() if sec else 'person'}")
        self._dirty.set()
        return self.state()

    def _other(self, d, key):
        s = d.get(key)
        return self.session.person.spec() if s in (None, "", "now") else api.create(whole(api.read(s))).spec()

    def op_mix(self, d):
        spec = api.mix(self._other(d, "a"), self._other(d, "b"), float(d.get("amount", .5)))
        return self.op_open({"spec": spec, "label": "Mix"})

    def op_child(self, d):
        spec = api.child(self._other(d, "mother"), self._other(d, "father"), int(d.get("seed") or secrets.randbelow(10 ** 6)))
        return self.op_open({"spec": spec, "label": "Child"})

    def op_near(self, d):
        """The camera is close to the face (or not): finer pictures are worth it."""
        self.session.near = bool(d.get("on"))
        return {}

    def op_describe(self, d):
        return api.describe(self.session.person)

    def op_spec(self, d):
        return self.session.person.spec()

    def op_read(self, d):
        """Words or JSON -> a new person, or changes to this one ({"onto": true})."""
        spec = whole(api.read(d.get("text", "")))
        if d.get("onto"):
            return self.op_set({"params": spec.get("params") or {}, "label": str(d.get("text"))[:40]})
        return self.op_open({"spec": spec, "label": str(d.get("text"))[:40]})

    def op_find(self, d):
        q = str(d.get("query", ""))[:200]
        found, meant = [h["id"] for h in api.find(q, "controls", limit=60)], []
        if len(q.split()) > 1:
            try:  # "make her older" means the age
                P = registry.params()
                meant = [k for k in api.read(q).get("params") or {} if k in P]
                meant = [k for k in meant if k != "identity.sex"] or meant
            except Exception:
                pass
        out = {"controls": meant + [k for k in found if k not in meant], "meant": meant}
        if d.get("things", True) and len(q) > 1:
            rows = []
            for k in ("clothes", "outfits", "hairstyles", "beards", "makeup", "facepaint", "tattoos", "poses", "moods", "eyes", "skin_tones", "hair_colors", "presets"):
                try:
                    rows += [{"kind": k, "id": h["id"], "label": h["label"], "set": h["set"], "score": h.get("score", 0)} for h in api.find(q, k, limit=4)]
                except Exception:
                    continue
            out["things"] = sorted(rows, key=lambda r: -r["score"])[:14]
        return out

    def op_thumbs(self, d):
        """Which options have a picture: {control: [values]}"""
        from .. import words

        out, done = {}, {}
        for p in registry.params().values():
            if p.kind != "choice":
                continue
            key = p.id if p.id.endswith(".item") else p.choices  # twenty kinds of clothes share one list of fabrics
            if key not in done:
                done[key] = [c[0] for c in p.choices if c[0] != "" and picture_of(p.id, c[0])]
            if len(done[key]) > 1:
                out[p.id] = done[key]
        made = [k for k in api.presets() if picture_of("preset", k)]
        if made:
            out["preset"] = made
        return out

    def op_library(self, d):
        """Everything that can be opened: saved characters and presets, and pictures that were made."""
        pics = sorted((f for f in (api.home() / "pictures").glob("*") if f.suffix in SHOWN), key=lambda f: -f.stat().st_mtime)[:60]
        pre = [{"id": k, "label": s.get("label") or s.get("name") or k, "tags": s.get("tags", []), "about": s.get("about", "")} for k, s in api.presets().items()]
        return {"saved": api.saved()[:300], "presets": pre, "pictures": [{"name": f.name, "changed": int(f.stat().st_mtime)} for f in pics]}

    def op_picture(self, d):
        s = self.session.person
        folder = api.home() / "pictures"
        folder.mkdir(parents=True, exist_ok=True)
        stem = f"{api.file_name(s.name)}_{time.strftime('%Y%m%d_%H%M%S')}"
        self.folders.add(str(folder))
        view = d.get("view") or "portrait"
        api.shot(view if isinstance(view, str) else view.get("view", "portrait"))
        tier = api._tier(d.get("tier", 1))
        return self.jobs.add("picture", f"{s.name}: {d.get('title') or 'film picture'}", {"kind": "picture", "spec": s.spec(), "out": str(folder / f"{stem}.jpg"), "views": [view], "tier": tier, "light": d.get("light", "studio"), "size": [int(min(max(x, 200), 2400)) for x in d.get("size", (900, 1100))],
                                                                                    "samples": int(min(max(d.get("samples", 64), 8), 512)), "engine": "quick" if d.get("engine") == "quick" else "blender", "look": d.get("look")})

    def op_motions(self, d):
        """The animations, in groups"""
        from .. import motion

        out = {}
        for k, m in motion.catalogue().items():
            out.setdefault(m["group"], []).append([k, m["label"], round(m["seconds"], 1), m["loop"]])
        return {"groups": list(out.items())}

    def op_film(self, d):
        """A film of an animation or of somebody who speaks"""
        from .. import motion

        s = self.session.person
        says = " ".join(str(d.get("says") or "").split())[:300] or None
        try:
            clip = motion.find(d["motion"]) if d.get("motion") else None
        except ValueError as e:
            raise Problem(str(e)) from None
        view = d.get("view") or "full:30"
        api.shot(view)
        folder = api.home() / "pictures"
        folder.mkdir(parents=True, exist_ok=True)
        self.folders.add(str(folder))
        stem = f"{api.file_name(s.name)}_{clip or 'speaks'}_{time.strftime('%Y%m%d_%H%M%S')}"
        what = motion.catalogue()[clip]["label"].lower() if clip else "speaking"
        return self.jobs.add("film", f"{s.name}: {what}", {"kind": "film", "spec": s.spec(), "motion": clip, "says": says, "mood": d.get("mood") or None, "view": view, "tier": max(api._tier(d.get("tier", 3)), 2), "light": d.get("light", "studio"), "size": [int(min(max(x, 160), 1080)) for x in d.get("size", (720, 960))], "out": str(folder / f"{stem}.mp4")})

    def op_export(self, d):
        s = self.session.person
        folder = str(d.get("folder") or "").strip() or str(api.home() / "exports" / api.file_name(s.name))
        f = pathlib.Path(folder).expanduser()
        if not f.is_absolute():
            raise Problem("Please give a complete folder, for example C:\\MyGame\\Assets\\" + api.file_name(s.name) + ".")
        self.folders.add(str(f.resolve()))
        return self.jobs.add("export", f"{s.name}: export" + (f" for {d['engine']}" if d.get("engine") else ""), {"kind": "export", "spec": s.spec(), "folder": str(f), "engine": d.get("engine") or None, "tiers": d.get("tiers") or None, "formats": d.get("formats") or None, "options": d.get("options") or {}})

    def op_reveal(self, d):
        """Opens a folder this studio has written to."""
        p = pathlib.Path(str(d.get("path", ""))).resolve()
        p = p if p.is_dir() else p.parent
        if not any(p == pathlib.Path(f).resolve() or pathlib.Path(f).resolve() in p.parents for f in self.folders | {str(api.home())}) or not p.is_dir():
            raise Problem("Only folders with files from this studio can be opened.", 403)
        if sys.platform == "win32":
            os.startfile(p)  # noqa: S606
        else:
            subprocess.Popen(["open" if sys.platform == "darwin" else "xdg-open", str(p)])
        return {"said": "Folder opened"}

    def op_cancel(self, d):
        return self.jobs.cancel(d.get("id", 0))


@functools.lru_cache(maxsize=1)
def _alike():
    """Controls that share one list of options (the colours of hair and brows) share the pictures too."""
    by = {}
    for p in registry.params().values():
        if p.kind == "choice":
            by.setdefault(p.choices, []).append(p.id)
    return {k: v for v in by.values() for k in v}


def picture_of(pid, value):
    """Path of the small picture of an option, or None."""
    from .. import words

    t = words.thumbnail(pid, value)
    if not t and pid == "preset":
        f = registry.ROOT / "data" / "presets" / "thumbs" / f"{value}.jpg"  # made by tools/build_presets.py
        return str(f) if f.is_file() else None
    if t or pid.endswith(".item"):
        return t
    for q in [pid.rpartition(".")[2], *_alike().get(pid, ())]:
        f = registry.ROOT / "data" / "thumbs" / q / f"{value}.jpg"
        if f.is_file():
            return str(f)
    return None


def has(name):
    import importlib.util

    try:
        return importlib.util.find_spec(name) is not None
    except (ImportError, ValueError):
        return False


@functools.lru_cache(maxsize=1)
def _blender():
    try:
        return bool(api.blender_ready())
    except Exception:
        return False


def slots():
    try:
        from ..outfit import library

        return [{"slot": k, "prefix": v[2]} for k, v in library.SLOTS.items()]
    except Exception:
        return []


GREETING = "nadia_karim"  # a preset


def whole(spec):
    """A preset by name comes as {"preset": name}: its own name and seed belong to it."""
    p = api.presets().get(spec.get("preset")) if isinstance(spec, dict) and spec.get("preset") else None
    if not p:
        return spec
    return {"name": p.get("name") or p.get("label"), "seed": p.get("seed", 0)} | {k: v for k, v in spec.items() if k != "preset"} | {"params": dict(p.get("params") or {}) | dict(spec.get("params") or {})}


def first():
    """Who greets a new user."""
    try:
        return api.presets()[GREETING]
    except Exception:  # a copy without presets
        pass
    P = registry.params()
    want = {"identity.sex": 0.0, "identity.age": 26, "identity.european": 1.0, "identity.attractive": .7, "hair.style": "lob"}
    ok = {k: v for k, v in want.items() if k in P and (not P[k].choices or v in P[k].choice_ids)}
    return {"name": "Mara", "seed": 303, "params": ok}


@functools.lru_cache(maxsize=1)
def controls():
    """All controls for the page. Lists that repeat (fabrics, patterns) are written once."""
    lists, at, rows = [], {}, []
    for p in registry.params().values():
        d = p.describe()
        d.pop("choices", None)
        d["affects"] = list(p.affects)
        if p.choices:
            if p.choices not in at:
                at[p.choices] = len(lists)
                lists.append([[c[0], c[1], list(c[2]) if len(c) > 2 else []] for c in p.choices])
            d["list"] = at[p.choices]
        d.pop("item", None)
        rows.append(d)
    return json.dumps({"params": rows, "lists": lists, "words": {k: v for k, v in getattr(registry, "WORDS", {}).items()}}, ensure_ascii=False).encode()


# ---------------------------------------------------------------- requests
class Handler(http.server.BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "Studio", ""
    app: Studio = None

    def log_message(self, *a):
        pass

    def answer(self, body=b"", kind="application/json", code=200, head=None, cache=False):
        if not isinstance(body, bytes):
            body = json.dumps(body, ensure_ascii=False, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", kind)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "private, max-age=31536000, immutable" if cache is True else f"private, max-age={cache}" if cache else "no-store")
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header("Cross-Origin-Resource-Policy", "same-origin")
        self.send_header("Referrer-Policy", "no-referrer")
        if kind.startswith("text/html"):
            self.send_header("Content-Security-Policy", POLICY)
        for k, v in (head or {}).items():
            self.send_header(k, v)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(body)

    def allowed(self, query):
        """The right computer, the right site, the right token."""
        port = self.server.server_address[1]
        hosts = {f"127.0.0.1:{port}", f"localhost:{port}"}
        if self.headers.get("Host", "").lower() not in hosts:
            raise Problem("This studio only answers on this computer.", 403)
        o = self.headers.get("Origin")
        if o is not None and o.lower() not in {"http://" + h for h in hosts}:
            raise Problem("Requests from other sites are not allowed.", 403)
        link = self.command == "GET" and self.path.startswith("/?") and self.headers.get("Sec-Fetch-Mode") == "navigate" and self.headers.get("Sec-Fetch-Dest") == "document"
        if self.headers.get("Sec-Fetch-Site", "none") not in ("same-origin", "none") and not link:  # a click on the complete link may come from anywhere
            raise Problem("Requests from other sites are not allowed.", 403)
        t = self.headers.get("X-Studio") or (query.get("t") or [""])[0]
        return secrets.compare_digest(t.encode(), self.app.token.encode())

    def do_GET(self):
        self.serve(self.get)

    do_HEAD = do_GET

    def do_POST(self):
        self.serve(self.post)

    def serve(self, fn):
        try:
            u = urllib.parse.urlsplit(self.path)
            q = urllib.parse.parse_qs(u.query)
            path = urllib.parse.unquote(u.path)
            ok = self.allowed(q)
            fn(path, q, ok)
        except Problem as e:
            self.fail(str(e), e.code)
        except api.HumanoidError as e:
            self.fail(str(e), 400)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception as e:
            traceback.print_exc()
            self.fail(f"{type(e).__name__}: {e}", 500)

    def fail(self, text, code):
        try:
            unread = self.command == "POST" and not getattr(self, "_read", False)  # what was sent is still in the line: this line is done
            self.answer({"error": text}, code=code, head={"Connection": "close"} if unread else None)
        except OSError:
            self.close_connection = True

    def body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if n > 8_000_000:
            raise Problem("That is too large.", 413)
        raw = self.rfile.read(n)
        self._read = True
        try:
            d = json.loads(raw or b"{}")
        except ValueError:
            raise Problem("This is not valid JSON.") from None
        if not isinstance(d, dict):
            raise Problem("Expected a JSON object.")
        return d

    def get(self, path, q, ok):
        a = self.app
        if path in ("/", "/index.html"):
            if not ok:
                return self.answer(LOCKED, "text/html; charset=utf-8", 403)
            return self.answer((WEB / "index.html").read_bytes(), TYPES[".html"])
        if path == "/favicon.ico":
            path = "/web/icon.svg"
        if path.startswith("/web/"):  # code and icons of the page: nothing private in there
            f = (WEB / path[5:]).resolve()
            if WEB not in f.parents or not f.is_file() or f.suffix not in TYPES:
                raise Problem("No such file.", 404)
            return self.answer(f.read_bytes(), TYPES[f.suffix])
        if not ok:
            raise Problem("The key in the link is missing or old. Open the link that the studio window shows.", 403)
        if path == "/api/start":
            return self.answer(a.start())
        if path == "/api/controls":
            return self.answer(controls())
        if path == "/api/jobs":
            return self.answer({"jobs": a.jobs.list()})
        if path.startswith("/api/tex/"):
            t = a.session.pictures.get(path[9:])
            if t is None:
                raise Problem("This picture is not there any more.", 404)
            return self.answer(memoryview(t).tobytes(), "application/octet-stream", head={"X-Size": f"{t.shape[1]},{t.shape[0]}"}, cache=False)  # raw pictures: megabytes each, they must not fill the disk of the browser
        if path.startswith("/api/light/"):
            return self.answer(light(path[11:]), "application/octet-stream", cache=False)
        if path == "/api/thumb":
            return self.thumb(q.get("p", [""])[0], q.get("v", [""])[0])
        if path.startswith("/api/pictures/"):
            f = (api.home() / "pictures" / path[14:]).resolve()
            if f.parent != (api.home() / "pictures").resolve() or f.suffix.lower() not in SHOWN or not f.is_file():
                raise Problem("No such picture.", 404)
            return self.answer(f.read_bytes(), TYPES[f.suffix.lower()], cache=True)
        raise Problem("Nothing here.", 404)

    def thumb(self, pid, value):
        P = registry.params()
        if pid != "preset" and (pid not in P or value not in P[pid].choice_ids) or not re.fullmatch(r"[\w .+-]*", value):
            raise Problem("No such picture.", 404)
        t = picture_of(pid, value)
        if not t:
            raise Problem("No picture yet.", 404)
        f = pathlib.Path(t)
        return self.answer(f.read_bytes(), mimetypes.guess_type(f.name)[0] or "image/jpeg", cache=900)

    def post(self, path, q, ok):
        a = self.app
        if not ok:
            raise Problem("The key in the link is missing or old. Open the link that the studio window shows.", 403)
        d = self.body()
        if path == "/api/live":
            b = a.session.live(d.get("params") or {}, bool(d.get("final")), str(d.get("label") or "Change")[:60], d.get("pose"))
            if d.get("final"):
                a._dirty.set()
            return self.answer(b, "application/octet-stream")
        if path == "/api/news":
            return self.answer(a.session.news_for(d.get("have") or {}, int(d.get("rev") or 0), d.get("busy"), min(float(d.get("wait", 20)), 25)), "application/octet-stream")
        m = re.fullmatch(r"/api/do/([a-z]+)", path)
        if m and hasattr(a, "op_" + m[1]):
            return self.answer(getattr(a, "op_" + m[1])(d))
        raise Problem("Nothing here.", 404)


LOCKED = b"""<!doctype html><meta charset=utf-8><title>Humanoid Maker</title><body style="background:#141517;color:#d8dade;font:16px system-ui;display:grid;place-items:center;height:100vh;margin:0">
<div style="max-width:26em"><h1 style="font-size:20px">The key in this link is missing or old</h1><p>Start the studio again (start_studio.bat), or open the complete link that the studio window shows.</p></div>"""


def light(name):
    from . import lights
    from .live import Packet

    if name not in lights.RIGS:
        raise Problem("No such light.", 404)
    r = lights.rig(name)
    pk = Packet()
    m = pk.put(r["map"])
    return pk.finish({"map": m, "width": r["map"].shape[1], "height": r["map"].shape[0], "key": r["key"], "background": r["background"], "exposure": r["exposure"], "seen": r["seen"]})


class Server(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = False  # on Windows "reuse" would share the port with a running studio

    def handle_error(self, request, client_address):
        e = sys.exc_info()[1]
        if not isinstance(e, (ConnectionError, TimeoutError)):
            traceback.print_exc()

    def server_bind(self):
        if hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()


def serve(port=PORT, spec=None, tier=2, fresh=False):
    """(server, link). The server is not running yet: call server.serve_forever()."""
    app = Studio(spec, tier, fresh)
    h = type("H", (Handler,), {"app": app})
    srv = None
    for p in [port] + [port + i for i in range(1, 20)] + [0]:
        try:
            srv = Server(("127.0.0.1", p), h)
            break
        except OSError:
            continue
    if srv is None:
        raise OSError("No free port was found for the studio.")
    srv.app = app
    return srv, f"http://127.0.0.1:{srv.server_address[1]}/?t={app.token}"


def running():
    """The link of a studio that already works with the same folder, or None. Two of them would write over each other."""
    f = api.home() / ".studio" / "running.json"
    try:
        link = json.loads(f.read_text(encoding="utf8"))["link"]
        u = urllib.parse.urlsplit(link)
        if u.hostname != "127.0.0.1":
            return None
        c = http.client.HTTPConnection(u.hostname, u.port, timeout=2)
        c.request("GET", "/api/jobs?" + u.query)
        return link if c.getresponse().status == 200 else None
    except (OSError, ValueError, KeyError, TypeError, http.client.HTTPException):
        return None


def main(argv=None):
    a = argparse.ArgumentParser(prog="humanoid studio", description="Opens the studio: a page with all controls and a live 3D view.")
    a.add_argument("--port", type=int, default=int(os.environ.get("HM_STUDIO_PORT") or PORT))
    a.add_argument("--no-browser", action="store_true")
    a.add_argument("--open", metavar="SPEC", help="a .json file, a preset name or words such as \"tall old fisherman\"")
    a.add_argument("--tier", type=int, default=2, choices=(1, 2, 3, 4, 5))
    a.add_argument("--fresh", action="store_true", help="do not bring back the last character")
    a = a.parse_args(argv)
    link = None if a.open or a.fresh else running()
    if link:
        print(f"\n  The studio is already open:\n  {link}\n", flush=True)
        if not a.no_browser:
            webbrowser.open(link)
        return 0
    print("Humanoid Maker studio is starting ...", flush=True)
    srv, link = serve(a.port, a.open, a.tier, a.fresh)
    print(f"\n  Open this link in your browser:\n  {link}\n\n  Close this window (or press Ctrl+C) to stop the studio. Your character is kept.\n", flush=True)
    mark = api.home() / ".studio" / "running.json"
    try:
        mark.parent.mkdir(parents=True, exist_ok=True)
        mark.write_text(json.dumps({"link": link}), encoding="utf8")
    except OSError:
        pass
    if not a.no_browser:
        threading.Timer(.3, lambda: webbrowser.open(link)).start()
    try:
        srv.serve_forever(poll_interval=.3)
    except KeyboardInterrupt:
        pass
    finally:
        srv.app.jobs.stop()
        try:
            srv.app.write_memory()
        except Exception:
            pass
        mark.unlink(missing_ok=True)
        srv.app.session.close()
        srv.server_close()
    return 0


_ = struct
