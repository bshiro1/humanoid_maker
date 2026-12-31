"""More hands for pictures of several people: up to three helper processes build and draw while this one does the same.

pictures(jobs, say) -> what api.picture gives for every job, in the same order. A job: {"who": Character, "out": file, "views": [...], "tier": 3, "light": "studio", "size": [w, h], "opts": {}}

Helpers come up for three or more different people when the computer has room for them (hm/room.py), stay two minutes for the next line-up, or less when others need the memory, and leave
together with the process that called them. What a helper cannot do is done here. HM_CREW=0 turns them off."""
from __future__ import annotations

import atexit
import collections
import json
import os
import pathlib
import subprocess
import sys
import threading
import time

ROOT = pathlib.Path(__file__).resolve().parents[1]
IDLE = 120
_lock, _helpers = threading.Lock(), []


class Helper:
    def __init__(self, threads):
        env = os.environ | {"PYTHONPATH": os.pathsep.join(x for x in (str(ROOT), os.environ.get("PYTHONPATH")) if x), "PYTHONIOENCODING": "utf-8", "HM_CREW": "0", "NUMBA_NUM_THREADS": str(threads)}
        flags = 0x08000000 | 0x4000 if sys.platform == "win32" else 0  # no window, and the person at the computer goes first
        self.p = subprocess.Popen([sys.executable, "-P", "-c", "from hm import crew; crew.serve()"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, env=env, cwd=str(ROOT), creationflags=flags)
        self.busy, self.last = False, time.time()

    def do(self, job):
        self.p.stdin.write((json.dumps(job, ensure_ascii=False, default=str) + "\n").encode())
        self.p.stdin.flush()
        line = self.p.stdout.readline()
        self.last = time.time()
        if not line:
            raise OSError("the helper is gone")
        r = json.loads(line)
        if "error" in r:
            raise RuntimeError(r["error"])
        return r

    def close(self):
        try:
            self.p.stdin.close()
        except OSError:
            pass


def _tidy():
    from . import room

    while True:
        time.sleep(10)
        idle = IDLE if room.memory() > 6 else 0
        with _lock:
            for h in [h for h in _helpers if h.p.poll() is not None or not h.busy and time.time() - h.last > idle]:
                h.close()
                _helpers.remove(h)
            if not _helpers:
                return


@atexit.register
def dismiss():
    with _lock:
        while _helpers:
            _helpers.pop().close()


def _call(n):
    """Helpers for n people: as many as the memory, the processor and the other programs allow, often none"""
    from . import room

    if n < 3 or os.environ.get("HM_CREW") == "0" or room.playing():
        return []
    cores = os.cpu_count() or 4
    k = max(0, min(n - 1, 2 if n < 6 else 3, cores // 5, int((room.memory() - 6) // 3)))
    with _lock:
        fresh = not _helpers
        got = [h for h in _helpers if h.p.poll() is None and not h.busy][:k]
        for _ in range(k - len(got)):
            try:
                h = Helper(max(2, min(cores // (k + 1), int(os.environ.get("NUMBA_NUM_THREADS") or cores))))
            except OSError:
                break
            _helpers.append(h)
            got.append(h)
        for h in got:
            h.busy = True
        if fresh and _helpers:
            threading.Thread(target=_tidy, daemon=True).start()
    return got


def _mine(job):
    from . import api

    return api.picture(job["who"], job["out"], views=job["views"], tier=job["tier"], light=job["light"], size=job["size"], engine="quick", **job["opts"])


def pictures(jobs, say=None):
    say = say or (lambda f, t: None)
    n, out, todo, lock = len(jobs), [None] * len(jobs), collections.deque(range(len(jobs))), threading.Lock()
    alike = len({j["who"].seed for j in jobs}) < n  # versions of one person share what they have in common, in this process only
    helpers = [] if alike else _call(n)

    def take():
        with lock:
            return todo.popleft() if todo else None

    def told():
        k = sum(r is not None for r in out)
        say(min(.05 + .93 * k / n, .98), f"{k} of {n} people drawn")

    def share(h):
        try:
            while (i := take()) is not None:
                try:
                    out[i] = h.do(jobs[i] | {"who": jobs[i]["who"].spec(), "out": str(jobs[i]["out"])})
                    told()
                except (OSError, ValueError, RuntimeError):
                    h.close()  # this process does it
                    return
        finally:
            h.busy, h.last = False, time.time()

    threads = [threading.Thread(target=share, args=(h,), daemon=True) for h in helpers]
    for t in threads:
        t.start()
    told()
    while (i := take()) is not None:
        out[i] = _mine(jobs[i])
        told()
    for t in threads:
        t.join()
    for i in range(n):
        if out[i] is None:
            out[i] = _mine(jobs[i])
            told()
    return out


def serve():
    """The helper: one JSON line in, one JSON line out, until the pipe closes"""
    import queue
    import traceback

    from .mcp import _own_pipes

    inp, back = _own_pipes()
    jobs = queue.Queue()

    def read():
        for line in inp:
            jobs.put(line)
        os._exit(0)

    threading.Thread(target=read, daemon=True).start()
    from . import api, model, quick  # noqa: F401

    model.base()
    while True:
        j = json.loads(jobs.get())
        try:
            r = _mine(j | {"who": api.create(j["who"])})
        except Exception as e:  # noqa: BLE001 - the caller tries it himself and tells what is wrong
            traceback.print_exc()
            r = {"error": f"{type(e).__name__}: {e}"}
        back.write((json.dumps(r, ensure_ascii=False, default=str) + "\n").encode())
        back.flush()
