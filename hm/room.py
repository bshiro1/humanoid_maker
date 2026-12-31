"""Is there room for one more heavy job? The computer is shared: with the game engine, other tools and other runs of this program.

free() -> {"memory", "graphics", "disk"} in GB (graphics is None without an NVIDIA card).
wait(memory=4, graphics=0, seconds=120) waits politely until that much is free, or the time is over (then the job runs anyway).
playing() -> somebody uses this computer for a game or a film right now: fewer jobs run at once then.
with turn("build", 3): at most three jobs of this kind at once, counted over all programs that use this package. Fewer when memory gets short.
with first(): somebody sits and waits for this job (the studio): it never queues, and all others hold back until it is done.
"""
from __future__ import annotations

import contextlib
import os
import pathlib
import shutil
import subprocess
import sys
import tempfile
import threading
import time

_smi = [shutil.which("nvidia-smi")]


def memory():
    """GB this computer can still promise to programs (RAM + page file), or RAM alone where that is not known."""
    if sys.platform == "win32":
        import ctypes

        class S(ctypes.Structure):
            _fields_ = [("n", ctypes.c_uint32), ("load", ctypes.c_uint32)] + [(k, ctypes.c_uint64) for k in ("ram", "ram_free", "page", "page_free", "v", "v_free", "x")]

        s = S()
        s.n = ctypes.sizeof(S)
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(s))
        # Windows makes its page file longer when nine tenths of all memory are promised, and that eats the disk: stay below while the disk is small
        d = disk()
        room = min(s.page_free - (.04 if d > 40 else .10) * s.page, s.ram_free + 8 * 2**30) / 2**30
        return room if d > 6 else min(room, s.ram_free / 2**30 - 5)
    try:
        with open("/proc/meminfo") as f:
            return next(int(l.split()[1]) for l in f if l.startswith("MemAvailable")) / 2**20
    except (OSError, StopIteration):
        return 99.0


def graphics():
    if not _smi[0]:
        return None
    try:
        r = subprocess.run([_smi[0], "--query-gpu=memory.free", "--format=csv,noheader,nounits"], capture_output=True, text=True, timeout=5, creationflags=0x08000000 if sys.platform == "win32" else 0)
        return max(float(x) for x in r.stdout.split()) / 1024
    except (OSError, ValueError, subprocess.SubprocessError):
        _smi[0] = None
        return None


def disk():
    return shutil.disk_usage(tempfile.gettempdir()).free / 2**30


def playing():
    """A full-screen program (a game, a film, a presentation) is in front and somebody sits at the computer."""
    if sys.platform != "win32" or os.environ.get("HM_NO_WAIT"):
        return False
    import ctypes

    class L(ctypes.Structure):
        _fields_ = [("n", ctypes.c_uint32), ("at", ctypes.c_uint32)]

    try:
        state, last = ctypes.c_int(), L()
        last.n = ctypes.sizeof(L)
        ctypes.windll.shell32.SHQueryUserNotificationState(ctypes.byref(state))
        ctypes.windll.user32.GetLastInputInfo(ctypes.byref(last))
        return state.value in (2, 3, 4) and ((ctypes.windll.kernel32.GetTickCount() - last.at) & 0xFFFFFFFF) < 600_000
    except (OSError, AttributeError):
        return False


def polite():
    """Run behind normal programs. Not lower than that: on a busy computer an "idle" job gets no time at all and blocks others with the turn it holds."""
    if sys.platform == "win32":
        import ctypes

        k = ctypes.windll.kernel32
        k.GetCurrentProcess.restype = ctypes.c_void_p
        k.SetPriorityClass(ctypes.c_void_p(k.GetCurrentProcess()), 0x4000)


def tight():
    """How many heavy jobs fewer than usual should run at once: 0 with plenty of memory, 1 or 2 when it gets short."""
    m = memory()
    return 0 if m > 14 else 1 if m > 7 else 2


_mine = threading.local()
_FIRST = pathlib.Path(tempfile.gettempdir()) / "humanoid_maker_first.lock"


@contextlib.contextmanager
def first():
    """Work somebody sits and waits for: no queue for this process, fewer turns for the others."""
    old = os.environ.get("HM_FIRST")
    os.environ["HM_FIRST"] = "1"
    try:
        with lock(_FIRST):
            yield
    finally:
        os.environ.pop("HM_FIRST", None) if old is None else os.environ.update(HM_FIRST=old)


def waited_for():
    """Another process does something a person is waiting for right now."""
    if os.environ.get("HM_FIRST"):
        return False
    try:
        with lock(_FIRST) as got:
            return not got
    except OSError:
        return False


def hurry():
    """No queue: for work somebody waits for, and with HM_NO_WAIT=1 for small jobs, as long as there is room for everybody."""
    return bool(os.environ.get("HM_FIRST")) or bool(os.environ.get("HM_NO_WAIT")) and memory() > 8 and not waited_for()


@contextlib.contextmanager
def lock(path):
    """Yields True when this process got the lock file, False when somebody else has it."""
    f = open(path, "a+b")
    try:
        try:
            if sys.platform == "win32":
                import msvcrt

                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            yield False
            return
        try:
            yield True
        finally:
            if sys.platform == "win32":
                f.seek(0)
                msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)
    finally:
        f.close()


@contextlib.contextmanager
def turn(kind, most=3, seconds=300):
    """At most `most` jobs of one kind at once (one less while somebody plays). After `seconds` the job goes ahead without a turn. A job inside a job does not wait."""
    held = getattr(_mine, "held", None)
    if held is None:
        held = _mine.held = set()
    if kind in held or hurry():
        yield
        return
    t = time.time()
    while time.time() - t < seconds:
        for i in range(max(1, most - playing() - tight() - waited_for())):
            with lock(pathlib.Path(tempfile.gettempdir()) / f"humanoid_maker_{kind}_{i}.lock") as got:
                if got:
                    held.add(kind)
                    try:
                        yield
                    finally:
                        held.discard(kind)
                    return
        time.sleep(.3)
    yield


def free():
    return {"memory": memory(), "graphics": graphics(), "disk": disk()}


def enough(mem=0., gfx=0.):
    if mem and memory() < mem:
        return False
    if gfx:
        g = graphics()
        if g is not None and g < gfx:
            return False
    return True


def wait(mem=4., gfx=0., seconds=120):
    """Returns the seconds waited. With almost nothing left for anybody it waits five times as long: starting now would push other programs out."""
    t = time.time()
    if os.environ.get("HM_FIRST"):
        seconds = min(seconds, 20)  # somebody waits
    elif hurry():
        return 0.
    while not enough(mem + 3 * waited_for(), gfx) and time.time() - t < seconds * (5 if memory() < min(mem, 2) else 1):
        time.sleep(1.5)
    return time.time() - t
