"""Talks to Blender. One background Blender stays open so repeated pictures take a second instead of ten."""
from __future__ import annotations

import atexit
import contextlib
import json
import os
import pathlib
import secrets
import shutil
import socket
import subprocess
import sys
import sysconfig
import tempfile
import threading
import time

from . import film, room

HERE = pathlib.Path(__file__).resolve().parent
ROOT = HERE.parent


def find_blender():
    """HM_BLENDER, then PATH, then the usual install folders (newest first)."""
    e = os.environ.get("HM_BLENDER")
    if e and pathlib.Path(e).exists():
        return e
    w = shutil.which("blender")
    if w:
        return w
    pats = []
    if sys.platform == "win32":
        for v in ("ProgramFiles", "ProgramW6432", "LOCALAPPDATA"):
            if os.environ.get(v):
                pats += list(pathlib.Path(os.environ[v]).glob("Blender Foundation/Blender */blender.exe"))
    elif sys.platform == "darwin":
        pats = list(pathlib.Path("/Applications").glob("Blender*.app/Contents/MacOS/Blender"))
    else:
        pats = list(pathlib.Path("/opt").glob("blender*/blender"))
    ver = lambda p: [int(x) for x in "".join(c if c.isdigit() else " " for c in p.parent.name).split()] or [0]
    pats.sort(key=ver, reverse=True)
    return str(pats[0]) if pats else None


class BlenderError(RuntimeError):
    pass


@contextlib.contextmanager
def gpu_slot(n=None):
    """At most two heavy GPU jobs at once, counted over every process on this computer; the second one only while there is plenty of room."""
    n = n or int(os.environ.get("HM_GPU_SLOTS", 2))
    d = pathlib.Path(tempfile.gettempdir())
    t0 = time.time()
    while True:
        for i in range(1 if room.playing() else n):  # one after the other while somebody plays on this computer
            if not room.enough(12, 7) if i else not room.enough(5, 3) and time.time() - t0 < 180:
                break
            f = open(d / f"humanoid_maker_gpu_{i}.lock", "a+b")
            try:
                if sys.platform == "win32":
                    import msvcrt

                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                else:
                    import fcntl

                    fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except OSError:
                f.close()
                continue
            try:
                yield
                return
            finally:
                if sys.platform == "win32":
                    f.seek(0)
                    msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
                f.close()
        time.sleep(.15 if time.time() - t0 < 2 else .8)


TEMP = ("hm_scene_", "hm_tex_", "hm_look_", "hm_fbx_", "hm_blend_", "hm_check_")  # every temporary folder this program makes
_left, _swept = [], [0.0]


def temp_folder(kind):
    """A temporary folder whose name says which process owns it, so that sweep() can tell when nobody needs it any more."""
    return tempfile.mkdtemp(prefix=f"hm_{kind}_{os.getpid()}_")


def alive(pid):
    if sys.platform == "win32":  # os.kill(pid, 0) would end the process on Windows
        import ctypes

        k = ctypes.WinDLL("kernel32", use_last_error=True)
        k.OpenProcess.restype = ctypes.c_void_p
        k.WaitForSingleObject.argtypes = [ctypes.c_void_p, ctypes.c_uint32]
        k.CloseHandle.argtypes = [ctypes.c_void_p]
        h = k.OpenProcess(0x00100000, False, pid)
        if not h:
            return ctypes.get_last_error() == 5
        try:
            return k.WaitForSingleObject(h, 0) == 0x102
        finally:
            k.CloseHandle(h)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        pass
    return True


def drop(folder=None):
    """Delete a temporary folder. Windows refuses while anything still reads it: then it stays on a list and goes next time."""
    if folder:
        _left.append(str(folder))
    for d in list(_left):
        shutil.rmtree(d, ignore_errors=True)
        if not os.path.isdir(d):
            _left.remove(d)


def sweep(every=300):
    """Remove what stopped or crashed runs of this program left in the temp folder (at most every few minutes)."""
    if time.time() - _swept[0] < every:
        return
    _swept[0] = time.time()
    for p in pathlib.Path(tempfile.gettempdir()).glob("hm_*_*"):
        if not p.name.startswith(TEMP):
            continue
        try:
            pid = p.name.split("_")[2]
            old = not alive(int(pid)) if pid.isdigit() and p.name.count("_") >= 3 else time.time() - p.stat().st_mtime > 7200
            if old and p.is_dir():
                shutil.rmtree(p, ignore_errors=True)
        except OSError:
            pass


class Worker:
    def __init__(self, idle=900):
        self.idle, self.proc, self.f, self.lock, self.info = idle, None, None, threading.Lock(), None

    def start(self):
        exe = find_blender()
        if not exe:
            raise BlenderError("Blender was not found. Install Blender 5.1 or newer from blender.org, or set HM_BLENDER to blender.exe. Everything except path-traced pictures and .blend/.fbx export works without it.")
        srv = socket.socket()
        srv.bind(("127.0.0.1", 0))
        srv.listen(1)
        srv.settimeout(60)
        token = secrets.token_hex(8)
        self.log = open(pathlib.Path(tempfile.gettempdir()) / f"humanoid_maker_blender_{os.getpid()}.log", "w", encoding="utf8")
        flags = 0x08000000 if sys.platform == "win32" else 0
        self.proc = subprocess.Popen([exe, "-b", "--factory-startup", "-noaudio", "-P", str(HERE / "blender" / "worker.py"), "--", str(srv.getsockname()[1]), token, str(self.idle)], stdout=self.log, stderr=subprocess.STDOUT, creationflags=flags, env=dict(os.environ, HM_SITE=sysconfig.get_paths()["purelib"] if "numpy" not in sys.modules else str(pathlib.Path(sys.modules["numpy"].__file__).parents[1])))
        try:
            c, _ = srv.accept()
        except TimeoutError:
            self.proc.kill()
            raise BlenderError(f"Blender did not start. Log: {self.log.name}")
        finally:
            srv.close()
        self.f = c.makefile("rwb")
        self.info = json.loads(self.f.readline())
        if self.info.get("hello") != token:
            raise BlenderError("unexpected process on the Blender port")

    def call(self, job, retry=True):
        with self.lock:
            if self.proc is None or self.proc.poll() is not None:
                self.start()
            try:
                self.f.write((json.dumps(job, default=str) + "\n").encode())
                self.f.flush()
                line = self.f.readline()
            except OSError:
                line = b""
            if not line:
                self.proc = None
                if retry:
                    pass
                else:
                    raise BlenderError(f"Blender stopped while working. Log: {self.log.name}")
        if not line:
            return self.call(job, retry=False)
        r = json.loads(line)
        if not r["ok"]:
            raise BlenderError(r["error"] + "\n" + r.get("trace", ""))
        return r["result"]

    def stop(self):
        if self.proc is not None and self.proc.poll() is None:
            try:
                self.f.write(b'{"op": "quit"}\n')
                self.f.flush()
                self.proc.wait(5)
            except Exception:
                self.proc.kill()
        self.proc = None


_worker = Worker()
atexit.register(lambda: (_worker.stop(), drop()))


def worker() -> Worker:
    return _worker


def _threads(shots, strands):
    """A hair is thinner than a point of the picture. Drawn twice as large with fewer light paths and made smaller afterwards it stays a hair; in a picture of the final size the denoiser melts all of them into one mass."""
    for s in shots:
        W, H = s.get("size", (900, 1100))
        k = min(float(s.get("oversample", 2 if strands else 1)), (16e6 / (W * H)) ** .5)  # more points than this need more memory than many graphics cards have
        if k >= 1.25:
            s |= {"prefilter": "NONE", "noise": .018} | s | {"size": (round(W * k), round(H * k)), "samples": max(16, round(2.5 * s.get("samples", 64) / k ** 2)), "final": (int(W), int(H))}
    return shots


def _smaller(path, size):
    from PIL import Image

    with Image.open(path) as im:
        cut = "A" in im.getbands()
        im = im.convert("RGBa" if cut else "RGB").resize(size, Image.LANCZOS)  # colours times alpha, or somebody cut out gets a dark seam
    (im.convert("RGBA") if cut else im).save(path)


def render_scene(scene, shots, folder=None):
    """scene: hm.scene.Scene or a saved folder. shots: list of dicts, see hm/blender/builder.py. Returns file names and times.
    A shot may name its camera "finish": photo (default), film, phone or none, see hm/film.py. Hair strands are drawn in twice the size, "oversample": 1 switches that off."""
    sweep()
    tmp = None
    if not isinstance(scene, (str, pathlib.Path)):
        free = room.disk()
        if free < 3:
            raise BlenderError(f"Only {free:.1f} GB are free on the disk with the temp folder ({tempfile.gettempdir()}). A picture needs up to 3 GB for a moment: please free some space.")
        tmp = temp_folder("scene") if folder is None else str(folder)
    try:
        if tmp:
            strands = bool(scene.strands)
            scene = scene.save(tmp)
        else:
            strands = False
        shots = _threads([dict(s, out=str(pathlib.Path(s["out"]).resolve())) for s in shots], strands)
        for s in shots:
            pathlib.Path(s["out"]).parent.mkdir(parents=True, exist_ok=True)
        with gpu_slot():
            images = _worker.call({"op": "render", "scene": str(scene), "shots": shots, "once": folder is None and tmp is not None})["images"]
        for s in shots:
            if "final" in s:
                _smaller(s["out"], s["final"])
            film.develop(s["out"], s.get("finish", "photo"))
        return images
    finally:
        if tmp and folder is None:
            drop(tmp)
