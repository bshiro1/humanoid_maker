"""The studio without a browser: who may ask, live answers, undo, saving, jobs.   python tests/test_studio.py"""
import http.client
import json
import os
import pathlib
import shutil
import struct
import sys
import tempfile
import threading
import time
import urllib.parse

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
for k in ("NUMBA_NUM_THREADS", "OMP_NUM_THREADS"):
    os.environ.setdefault(k, "3")
HOME = tempfile.mkdtemp(prefix="hm_studio_test_")
os.environ["HM_HOME"] = HOME

import numpy as np  # noqa: E402

from hm import registry  # noqa: E402
from hm.studio import lights, server  # noqa: E402

PARTS = {"body", "skin_head", "skin_body", "eyes", "outfit", "hair", "mouth", "nails", "shade"}


class Page:
    """Asks like the page does."""

    def __init__(self, link):
        u = urllib.parse.urlsplit(link)
        self.port, self.token = u.port, urllib.parse.parse_qs(u.query)["t"][0]
        self.line = http.client.HTTPConnection("127.0.0.1", self.port, timeout=100)  # one connection for everything, like a browser

    def ask(self, method, path, body=None, token=True, **head):
        c = self.line
        h = {k.replace("_", "-"): v for k, v in head.items()} | ({"X-Studio": self.token} if token else {})
        c.request(method, path, None if body is None else json.dumps(body), h)
        r = c.getresponse()
        return r.status, dict(r.getheaders()), r.read()

    def do(self, op, code=200, **d):
        s, _, b = self.ask("POST", "/api/do/" + op, d)
        assert s == code, (op, s, b[:300])
        return json.loads(b)

    def packet(self, path, body):
        s, _, b = self.ask("POST", path, body)
        assert s == 200, (path, s, b[:300])
        return unpack(b)


def unpack(b):
    n = struct.unpack("<I", b[:4])[0]
    rest = b[4 + n:]
    return json.loads(b[4:4 + n]), lambda d: np.frombuffer(rest, d["t"], d["n"], d["o"])


def test_access(p):
    code = lambda *a, **k: p.ask(*a, **k)[0]
    assert code("GET", "/api/start", token=False) == 403
    assert code("GET", "/", token=False) == 403
    assert code("GET", "/?t=" + p.token, token=False) == 200
    assert code("GET", "/?t=" + p.token[:-1] + "x", token=False) == 403
    assert code("GET", "/api/start", Host="evil.example") == 403
    assert code("GET", "/api/start", Origin="http://evil.example") == 403
    assert code("GET", "/api/start", Sec_Fetch_Site="cross-site") == 403
    assert code("GET", "/?t=" + p.token, token=False, Sec_Fetch_Site="cross-site", Sec_Fetch_Mode="navigate", Sec_Fetch_Dest="document") == 200
    assert code("GET", "/?t=" + p.token, token=False, Sec_Fetch_Site="cross-site", Sec_Fetch_Mode="navigate", Sec_Fetch_Dest="iframe") == 403
    assert code("POST", "/api/do/save", {}, token=False) == 403
    for path in ("/web/../server.py", "/web/%2e%2e/server.py", "/web/..%5cserver.py", "/web/vendor/../../live.py", "/api/pictures/..%2f..%2fREADME.md", "/api/thumb?p=hair.style&v=../../x", "/api/light/none", "/api/tex/none", "/nothing"):
        assert code("GET", path) == 404, path
    assert code("POST", "/api/do/__init__", {}) == 404
    for f in ("app.js", "view.js", "shade.js", "style.css", "vendor/three.module.js"):
        assert code("GET", "/web/" + f, token=False) == 200, f


def test_start(p):
    s, _, b = p.ask("GET", "/api/start")
    st = json.loads(b)
    assert s == 200 and len(st["values"]) == len(registry.params()) and len(st["tiers"]) == 5 and len(st["sections"]) >= 10
    c = json.loads(p.ask("GET", "/api/controls")[2])
    assert len(c["params"]) == len(registry.params())
    assert all("list" in d for d in c["params"] if d["kind"] == "choice")
    for name in lights.RIGS:
        head, get = unpack(p.ask("GET", "/api/light/" + name)[2])
        m = get(head["map"])
        assert len(m) == head["width"] * head["height"] * 4 and np.isfinite(m).all(), name


def test_everything_arrives(p):
    have, points, t0 = {}, {}, time.time()
    rev = 0
    while time.time() - t0 < 300:  # the computer may be busy
        head, get = p.packet("/api/news", {"have": have, "rev": rev, "wait": 10})
        rev = head.get("pose", rev)
        for q in head["parts"]:
            assert not q["error"], (q["name"], q["error"])
            have[q["name"]] = q["rev"]
            for m in q["meshes"]:
                index, vid, pos = get(m["index"]), get(m["vid"]), get(m["pos"])
                points[m["name"]] = len(pos)
                assert index.max(initial=0) < len(vid) and vid.max(initial=0) < len(pos) / 3 and np.isfinite(pos).all(), m["name"]
                assert sum(g[1] for g in m["groups"]) == len(index)
            for look in q["looks"].values():
                for t in look["tex"].values():
                    s, h, b = p.ask("GET", "/api/tex/" + t)
                    w, hh = map(int, h["X-Size"].split(","))
                    assert s == 200 and len(b) == w * hh * 4 and h["Cache-Control"] == "no-store"
        if head.get("shade"):
            have["shade"] = head["shade"]["rev"]
        if PARTS <= set(have):
            print(f"    everything after {time.time() - t0:.1f} s")
            return points
    raise AssertionError(("still missing", PARTS - set(have)))


def test_live(p, points):
    t = []
    for i in range(12):
        t0 = time.perf_counter()
        head, get = p.packet("/api/live", {"params": {"nose.width": i / 12}, "final": False})
        t.append(time.perf_counter() - t0)
        m = {m["name"]: get(m["pos"]) for m in head["moved"]}
        assert m and all(len(v) == points[k] for k, v in m.items()), "a slider moves meshes that are there"
    print(f"    a dragged slider answers in {1000 * np.median(t):.0f} ms (worst {1000 * max(t):.0f})")
    assert np.median(t) < .25
    was = json.loads(p.ask("GET", "/api/start")[2])["steps"]
    p.packet("/api/live", {"params": {"nose.width": .5}, "final": True, "label": "Nose width"})
    st = p.do("undo")
    assert abs(st["values"]["nose.width"] - .5) > 1e-6 and "Nose width" in st["said"], st["said"]
    assert abs(p.do("redo")["values"]["nose.width"] - .5) < 1e-6 and was is not None
    assert p.do("set", params={"nose.width": 99})["values"]["nose.width"] < 99
    p.do("undo")
    st = p.do("set", params={"lipstick.color": "#a01020"})["values"]
    assert st["lipstick.color"] == "#a01020" and st["lipstick.amount"] > .3, "a colour that is chosen can be seen"
    p.do("undo")


def test_files(p):
    st = p.do("save", name="Test Person")
    f = pathlib.Path(st["file"])
    assert f.is_file() and pathlib.Path(HOME) in f.parents and json.loads(f.read_text(encoding="utf8"))["params"]["nose.width"] == .5
    assert any("est" in str(x) for x in p.do("library")["saved"])
    p.do("new")
    assert p.do("open", spec=str(f))["values"]["nose.width"] == .5
    p.do("delete", name="Test Person")
    assert not f.exists() and list((pathlib.Path(HOME) / ".studio" / "deleted").glob("*.json")), "deleted characters are only moved aside"
    p.do("delete", 404, name="Test Person")
    p.do("open", 400, spec="{ broken")
    assert any(k.startswith("nose.") for k in p.do("find", query="nose")["controls"][:4])
    assert p.do("find", query="make her older")["controls"][0] == "identity.age"
    assert p.do("spec")["params"]


def test_tiers_and_presets(p):
    """Every tier arrives (the parts of the old one must not stay in the way), presets bring their name."""
    for tier, name in ((3, "body"), (5, "figure")):
        p.do("tier", tier=tier)
        t0, have, rev, got = time.time(), {}, 0, 0
        while time.time() - t0 < 90 and not got:
            head, get = p.packet("/api/news", {"have": have, "rev": rev, "wait": 10})
            rev = head.get("pose", rev)
            for q in head["parts"]:
                have[q["name"]] = q["rev"]
                got += q["name"] == name and sum(m["index"]["n"] for m in q["meshes"]) // 3
        assert got > 100, (tier, have)
        print(f"    tier {tier}: {name} with {got} triangles after {time.time() - t0:.1f} s")
    p.do("tier", tier=2)
    pre = p.do("library")["presets"]
    if pre:
        st = p.do("open", spec=pre[0]["id"])
        assert st["name"] not in ("", "Humanoid") and len([1 for k, v in st["values"].items() if v != registry.params()[k].default]) > 10, st["name"]
        p.do("undo")


def test_memory(app):
    app.write_memory()
    again = server.Studio()
    try:
        assert again.session.person.values["nose.width"] == .5 and again.session.steps()["undo"], "the last character and its steps come back"
    finally:
        again.session.close()


def test_one_studio(link):
    m = pathlib.Path(HOME) / ".studio" / "running.json"
    m.parent.mkdir(exist_ok=True)
    assert server.running() is None
    m.write_text(json.dumps({"link": link}))
    assert server.running() == link
    m.write_text(json.dumps({"link": link[:-2]}))
    assert server.running() is None
    m.write_text("nonsense")
    assert server.running() is None
    m.unlink()


def wait(p, id, longest=300):
    t0 = time.time()
    while True:
        last = next(x for x in json.loads(p.ask("GET", "/api/jobs")[2])["jobs"] if x["id"] == id)
        if last["state"] in ("done", "failed", "stopped") or time.time() - t0 > longest:
            return last
        time.sleep(.5)


def test_jobs(p):
    p.do("export", 400, folder="some/where", engine="unity")
    p.do("picture", 400, view="no such view")
    p.do("reveal", 403, path=str(ROOT.anchor))
    j = p.do("picture", view="portrait", tier=3, engine="quick", size=[240, 300])
    t0 = time.time()
    last = wait(p, j["id"])
    assert last["state"] == "done", last
    print(f"    quick picture in a process of its own: {time.time() - t0:.0f} s")
    f = pathlib.Path(HOME) / "pictures"
    assert [x for x in f.glob("*.jpg") if x.stat().st_size > 4000]
    groups = p.do("motions")["groups"]
    assert sum(len(g[1]) for g in groups) > 100 and any(c[0] == "walk" for g in groups for c in g[1])
    p.do("film", 400, motion="no such thing at all")
    j = p.do("film", motion="wave", tier=4, size=[180, 240])
    last = wait(p, j["id"])
    assert last["state"] == "done", last
    f = pathlib.Path(last["result"]["file"])
    s, h, b = p.ask("GET", "/api/pictures/" + f.name)
    assert s == 200 and h["Content-Type"] == "video/mp4" and len(b) > 4000 and f.name in [x["name"] for x in p.do("library")["pictures"]]
    j = p.do("picture", view="face", tier=3, engine="quick", size=[240, 300])
    time.sleep(1.5)
    assert p.do("cancel", id=j["id"])["state"] == "stopped"
    time.sleep(1)
    assert next(x for x in json.loads(p.ask("GET", "/api/jobs")[2])["jobs"] if x["id"] == j["id"])["state"] == "stopped"
    p.do("cancel", 404, id=999)


def main():
    srv, link = server.serve(0, {"name": "Tess", "seed": 5, "params": {"identity.sex": 0.0}}, 2, True)
    threading.Thread(target=srv.serve_forever, kwargs={"poll_interval": .05}, daemon=True).start()
    p, bad = Page(link), 0
    points = {}

    def arrive():
        points.update(test_everything_arrives(p))

    try:
        for name, fn in (("access", lambda: test_access(p)), ("start", lambda: test_start(p)), ("everything arrives", arrive), ("live", lambda: test_live(p, points)), ("files", lambda: test_files(p)), ("tiers and presets", lambda: test_tiers_and_presets(p)),
                         ("memory", lambda: test_memory(srv.app)), ("one studio", lambda: test_one_studio(link)), ("jobs", lambda: test_jobs(p))):
            t0 = time.time()
            try:
                fn()
                print(f"ok    {name}  {time.time() - t0:.1f} s", flush=True)
            except Exception as e:
                bad += 1
                import traceback

                traceback.print_exc()
                print(f"FAIL  {name}: {type(e).__name__} {e}", flush=True)
    finally:
        srv.app.jobs.stop()
        srv.app.session.close()
        srv.shutdown()
        srv.server_close()
        shutil.rmtree(HOME, ignore_errors=True)
    print("all good" if not bad else f"{bad} failed")
    return bad


if __name__ == "__main__":
    sys.exit(main())
