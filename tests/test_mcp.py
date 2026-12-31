"""The MCP server as a client sees it: python tests/test_mcp.py (about a minute; --film also takes one path traced picture)"""
import base64
import io
import json
import os
import pathlib
import queue
import re
import subprocess
import sys
import tempfile
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
HOME = tempfile.mkdtemp(prefix="hm_mcp_")
META = {"io.modelcontextprotocol/protocolVersion": "2026-07-28", "io.modelcontextprotocol/clientInfo": {"name": "t", "version": "1"}, "io.modelcontextprotocol/clientCapabilities": {}}


class Client:
    def __init__(self, wait=40):
        self.follow = wait > 5
        env = os.environ | {"PYTHONPATH": str(ROOT), "HM_HOME": HOME, "HM_MCP_WAIT": str(wait)}
        self.p = subprocess.Popen([sys.executable, "-P", "-m", "hm", "mcp"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, env=env, cwd=tempfile.gettempdir())
        self.q, self.other, self.n, self.err = queue.Queue(), [], 0, []
        threading.Thread(target=self._read, daemon=True).start()
        threading.Thread(target=lambda: [self.err.append(l) for l in self.p.stderr], daemon=True).start()

    def _read(self):
        for l in self.p.stdout:
            m = json.loads(l)  # anything but JSON on standard output is a mistake
            (self.q.put(m) if "id" in m else self.other.append(m))

    def raw(self, text):
        self.p.stdin.write((text + "\n").encode())
        self.p.stdin.flush()

    def ask(self, method, params=None, timeout=150, **more):
        self.n += 1
        self.raw(json.dumps({"jsonrpc": "2.0", "id": self.n, "method": method, "params": params or {}} | more))
        end = time.time() + timeout
        while True:
            m = self.q.get(timeout=max(.1, end - time.time()))
            if m["id"] == self.n:
                return m

    def tool(self, tool, /, timeout=150, token=None, **args):
        r = self.ask("tools/call", {"name": tool, "arguments": args} | ({"_meta": {"progressToken": token}} if token else {}), timeout)["result"]
        d = json.loads(r["content"][0]["text"])
        if d.get("status") == "running" and self.follow:
            assert d["job"] and d["next"]
            return self.tool("job_status", job=d["job"], timeout=timeout)
        return d, next((base64.b64decode(c["data"]) for c in r["content"] if c["type"] == "image"), None), r["isError"]

    def close(self):
        self.p.stdin.close()
        return self.p.wait(10)


def picture(b):
    from PIL import Image

    assert b and len(b) < 750_000, "a picture under 1 MB as base64"
    im = Image.open(io.BytesIO(b))
    assert im.format == "JPEG" and max(im.size) <= 1500, im.size
    return im


def test_protocol(c):
    for v in ("2024-11-05", "2025-03-26", "2025-06-18", "2025-11-25", "2026-07-28"):
        r = c.ask("initialize", {"protocolVersion": v, "capabilities": {}, "clientInfo": {"name": "t", "version": "1"}})["result"]
        assert r["protocolVersion"] == v and r["serverInfo"]["name"] == "humanoid-maker" and len(r["instructions"]) < 2500
    assert c.ask("initialize", {"protocolVersion": "1999-01-01"})["result"]["protocolVersion"] == "2025-11-25"
    c.raw('{"jsonrpc":"2.0","method":"notifications/initialized"}')
    r = c.ask("server/discover", {"_meta": META})["result"]
    assert r["supportedVersions"] == ["2026-07-28"] and r["resultType"] == "complete" and r["_meta"]["io.modelcontextprotocol/serverInfo"]["name"] == "humanoid-maker"
    e = c.ask("tools/list", {"_meta": META | {"io.modelcontextprotocol/protocolVersion": "2031-01-01"}})["error"]
    assert e["code"] == -32022 and e["data"]["supported"]
    assert c.ask("ping")["result"] == {}
    assert c.ask("no/such")["error"]["code"] == -32601
    c.raw("this is not json")
    assert c.q.get(timeout=10)["error"]["code"] == -32700


def test_tools(c):
    r = c.ask("tools/list")["result"]
    T = {t["name"]: t for t in r["tools"]}
    assert len(T) <= 12 and len(json.dumps(r)) < 14000, (len(T), len(json.dumps(r)))
    for t in T.values():
        assert t["description"] and t["inputSchema"]["type"] == "object" and "title" in t and "annotations" in t
        assert set(t["inputSchema"].get("required", ())) <= set(t["inputSchema"]["properties"])
    r = c.ask("tools/list", {"_meta": META})["result"]
    assert r["ttlMs"] == 0 and r["cacheScope"] == "private"


def test_search(c):
    t = time.time()
    d, _, bad = c.tool("find_options", query="red evening dress")
    assert not bad and d["results"][0]["set"], d
    assert time.time() - t < 8
    d, _, _ = c.tool("find_options", query="droopy eyelids", kind="controls")
    assert any("eyelids" in r["id"] for r in d["results"][:3]), d
    d, _, _ = c.tool("find_options", kind="hairstyles", limit=200)
    assert len(d["results"]) > 80
    for kind, least in (("motions", 100), ("hairstyles", 90), ("garments", 500)):  # without a question: every id, short enough to read
        d, _, bad = c.tool("find_options", kind=kind)
        assert not bad and len(json.dumps(d)) < 20000 and len(re.findall(r"[a-z0-9]+(?:_[a-z0-9]+)*", json.dumps(d))) >= least, (kind, len(json.dumps(d)))
    d, _, _ = c.tool("explain_control", control="eyebrow thickness")
    assert d["id"] == "brows.thickness" and d["min"] == -1
    d, _, bad = c.tool("explain_control", control="nose.wdth")
    assert bad and "nose.width" in d["error"], d
    d, _, bad = c.tool("view_humanoid")
    assert bad and "name" in d["error"]
    d, _, bad = c.tool("view_humanoid", name="Nobody")
    assert bad and "create_humanoid" in d["error"]
    d, _, bad = c.tool("make_person", description="x")
    assert bad and "create_humanoid" in d["error"]


def test_resources(c):
    U = [r["uri"] for r in c.ask("resources/list")["result"]["resources"]]
    assert "humanoid://guide" in U and "humanoid://schema" in U
    assert len(c.ask("resources/read", {"uri": "humanoid://guide"})["result"]["contents"][0]["text"]) > 500
    s = json.loads(c.ask("resources/read", {"uri": "humanoid://schema"})["result"]["contents"][0]["text"])
    assert "nose.width" in s["properties"]["params"]["properties"]
    assert c.ask("resources/read", {"uri": "humanoid://nothing"})["error"]["code"] == -32602
    assert c.ask("prompts/list")["result"]["prompts"][0]["name"] == "make_character"
    assert "tired nurse" in c.ask("prompts/get", {"name": "make_character", "arguments": {"description": "a tired nurse"}})["result"]["messages"][0]["content"]["text"]


def test_create_and_edit(c):
    d, im, bad = c.tool("create_humanoid", name="Test Tom", description="tall old fisherman, grey beard, yellow raincoat", params={"nose.width": .3}, picture=False)
    assert not bad and im is None and "facts" in d and d["facts"]["sex"] == "man" and d["facts"]["age"] > 60, d
    assert "yellow" in d["facts"]["wearing"]["jacket"] and d["params"]["nose.width"] == .3 and pathlib.Path(d["file"]).is_file(), d
    d, _, _ = c.tool("create_humanoid", age=30, sex="female", hair="short red", picture="false")  # controls not wrapped up, no name
    assert d["facts"]["age"] == 30 and d["name"] and "problems" not in d, d
    d, _, bad = c.tool("edit_humanoid", name="test tom", changes={"nose.width": "+0.2", "hat": "black beanie", "height": "+5 cm"}, picture=False)
    assert not bad and d["changed"]["nose.width"] == "0.3 -> 0.5" and "hat.item" in d["changed"], d
    d, _, _ = c.tool("edit_humanoid", name="Test Tom", changes="take off the hat, a bit older", picture=False)
    assert "none" in d["changed"]["hat.item"] and "identity.age" in d["changed"], d
    d, _, _ = c.tool("edit_humanoid", name="Test Tom", undo=True, picture=False)
    assert "hat.item" in d["changed"], d
    d, _, _ = c.tool("edit_humanoid", name="Test Tom", changes={"zorblax": 3, "nose.width": .1}, save_as="Tom Two", picture=False)
    assert d["name"] == "Tom Two" and "zorblax" in d["problems"][0], d
    d, _, _ = c.tool("saved_humanoids")
    assert {"Test Tom", "Tom Two"} <= {s["name"] for s in d["saved"]}, d
    d, _, _ = c.tool("saved_humanoids", action="get", name="Tom Two")
    assert d["spec"]["params"]["nose.width"] == .1
    d, _, bad = c.tool("saved_humanoids", action="rename", name="Tom Two", new_name="Tom Three")
    assert not bad
    d, _, bad = c.tool("saved_humanoids", action="delete", name="Tom Three")
    assert not bad and pathlib.Path(d["kept_in"]).is_file()


def test_view(c):
    d, im, bad = c.tool("view_humanoid", name="Test Tom", views=["portrait:20", "full:back"], tier=4, token="p1")
    assert not bad, d
    picture(im)
    assert d["picture"]["triangles"] > 5000 and pathlib.Path(d["picture"]["file"]).is_file()
    p = [m["params"]["progress"] for m in c.other if m["method"] == "notifications/progress"]
    assert p and p == sorted(p), p
    d, _, bad = c.tool("view_humanoid", name="Test Tom", views=["elbow"])
    assert bad and "portrait" in d["error"], d


def test_slow(c2):
    d, im, bad = c2.tool("view_humanoid", name="Test Tom", views="face", tier=4)  # waits one second only
    assert d["status"] == "running" and d["job"], d
    first = d["job"]
    d, _, _ = c2.tool("view_humanoid", name="Test Tom", views=["face"], tier=4)
    assert d.get("job", first) == first, "the same call joins the running job"
    end = time.time() + 120
    while d.get("status") == "running" and time.time() < end:
        d, im, bad = c2.tool("job_status", job=first, wait=10)
    assert not bad and picture(im), d
    d, _, bad = c2.tool("job_status", job="job-99")
    assert bad and first in d["error"]
    d, _, _ = c2.tool("view_humanoid", name="Test Tom", views=["hands"], tier=3)
    d, _, _ = c2.tool("job_status", job=d["job"], cancel=True)
    assert d["status"] == "failed"
    d, _, _ = c2.tool("job_status")
    assert len(d["jobs"]) >= 2


if __name__ == "__main__":
    t0 = time.time()
    c = Client()
    for f in (test_protocol, test_tools, test_search, test_resources, test_create_and_edit, test_view):
        t = time.time()
        f(c)
        print("ok  ", f.__name__, f"{time.time() - t:.1f} s", flush=True)
    if "--film" in sys.argv:
        d, im, bad = c.tool("view_humanoid", name="Test Tom", views=["closeup:20"], quality="film")
        while d.get("status") == "running":
            print("    ", d["doing"], d["progress"], flush=True)
            d, im, bad = c.tool("job_status", job=d["job"])
        assert not bad, d
        picture(im).save(pathlib.Path(HOME) / "film.jpg")
        print("ok   film", d["picture"])
    t = time.time()
    assert c.close() == 0 and time.time() - t < 8, "it goes when the client goes"
    c = Client(wait=1)
    test_slow(c)
    c.close()
    print("ok   test_slow")
    if "--keep" not in sys.argv:
        import shutil

        shutil.rmtree(HOME, ignore_errors=True)
    else:
        print(HOME)
    print(f"all passed in {time.time() - t0:.0f} s")
