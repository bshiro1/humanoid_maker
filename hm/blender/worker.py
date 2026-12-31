"""Long-running Blender process. Reads one JSON job per line from a local socket and answers with one JSON line.

Started by hm/render.py:  blender -b --factory-startup -noaudio -P worker.py -- <port> <token> <idle seconds>
Jobs: {"op": "ping"} {"op": "render", "scene": dir, "shots": [...]} {"op": "script", "file": path, "args": {...}} {"op": "quit"}
"""
import gc
import json
import pathlib
import runpy
import select
import socket
import sys
import time
import traceback

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import bpy  # noqa: E402
import builder as B  # noqa: E402
from hm import room  # noqa: E402

STATE = {"scene": None, "stamp": None, "sc": None, "light": None}


def load(folder, once=False):
    """once = a temporary scene: read it completely, so that its folder can be deleted while Blender goes on."""
    p = pathlib.Path(folder) / "scene.json"
    stamp = (str(p), p.stat().st_mtime_ns)
    if STATE["stamp"] != stamp:
        B.wipe()
        STATE.update(stamp=stamp, sc=B.Scene.load(folder, mapped=not once), light=None)
        B.build(STATE["sc"])
    return STATE["sc"]


def render(job):
    sc = load(job["scene"], job.get("once", False))
    out = []
    for i, shot in enumerate(job["shots"]):
        t = time.perf_counter()
        shot = dict(shot)
        for o in [o for o in bpy.data.objects if o.type in ("LIGHT", "CAMERA")]:
            bpy.data.objects.remove(o)
        cam, target, height = B.camera(sc, shot)
        big = height > 1.2
        B.lights(shot.get("light", "studio"), target, 1.0 if not big else 1.9)
        B.render_settings(shot)
        bpy.context.scene.render.use_persistent_data = i + 1 < len(job["shots"])  # the last picture gives the graphics memory back
        bpy.context.scene.update_tag()
        for o in bpy.data.objects:
            if o.type in ("MESH", "CURVES"):
                o.hide_render = o.name in shot.get("hide", ())
        bpy.context.scene.render.filepath = shot["out"]
        bpy.ops.render.render(write_still=True)
        out.append({"file": shot["out"], "seconds": round(time.perf_counter() - t, 2)})
    if job.get("once"):  # nobody can ask for this scene again: do not sit on its gigabytes
        del sc
        STATE.update(stamp=None, sc=None, light=None)
        B.wipe()
        gc.collect()
    return {"images": out}


def handle(job):
    op = job.get("op")
    if op == "ping":
        return {"blender": bpy.app.version_string, "device": bpy.context.scene.cycles.device}
    if op == "render":
        return render(job)
    if op == "script":  # run a module of this package inside Blender: it must define main(args) -> dict
        STATE["stamp"] = None
        return runpy.run_path(job["file"], run_name="hm_job")["main"](job.get("args") or {})
    raise ValueError(f"unknown op {op}")


def wanted(s, idle):
    """Wait for the next job. False when it is time to go: nothing to do for `idle` seconds, or for a minute while the computer is short of memory."""
    t = time.time()
    while time.time() - t < idle:
        if select.select([s], [], [], 5)[0]:
            return True
        if time.time() - t > 60 and room.memory() < 6:
            return False
    return False


def main():
    port, token, idle = int(sys.argv[-3]), sys.argv[-2], float(sys.argv[-1])
    B.low_priority()
    bpy.context.scene.render.engine = "CYCLES"
    dev = B.choose_device()
    s = socket.create_connection(("127.0.0.1", port), timeout=30)
    s.settimeout(idle)
    f = s.makefile("rwb")
    f.write((json.dumps({"hello": token, "device": dev, "blender": bpy.app.version_string}) + "\n").encode())
    f.flush()
    while wanted(s, idle):
        try:
            line = f.readline()
        except (TimeoutError, socket.timeout):
            break
        if not line:
            break
        job = json.loads(line)
        if job.get("op") == "quit":
            break
        try:
            r = {"ok": True, "result": handle(job)}
        except Exception as e:
            r = {"ok": False, "error": f"{type(e).__name__}: {e}", "trace": traceback.format_exc()}
        f.write((json.dumps(r) + "\n").encode())
        f.flush()


main()
