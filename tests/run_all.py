"""Runs every test file and prints one line for each.

python tests/run_all.py            everything, several at once while there is room in memory
python tests/run_all.py skin hair  only the files with these words in their names
python tests/run_all.py -1         one after the other
"""
import os
import pathlib
import subprocess
import sys
import time

HERE = pathlib.Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from hm import room  # noqa: E402

words = [a for a in sys.argv[1:] if not a.startswith("-")]
most = next((int(a[1:]) for a in sys.argv[1:] if a[1:].isdigit() and a[0] == "-"), 3)
files = [p for p in sorted(HERE.glob("test_*.py")) if not words or any(w in p.stem for w in words)]
env = {**os.environ, "NUMBA_NUM_THREADS": str(max(2, (os.cpu_count() or 8) // most // 2)), "OMP_NUM_THREADS": "4", "PYTHONIOENCODING": "utf8", "PYTHONUTF8": "1"}
running, failed, t0 = {}, [], time.time()
queue = list(files)
while queue or running:
    while queue and len(running) < most and (not running or room.enough(6)):
        p = queue.pop(0)
        log = open(HERE.parent / "data" / "cache" / f"{p.stem}.log", "w+", encoding="utf8")
        running[p] = subprocess.Popen([sys.executable, "-u", str(p)], stdout=log, stderr=subprocess.STDOUT, env=env, cwd=HERE.parent), log, time.time()
    for p, (job, log, t) in list(running.items()):
        if job.poll() is None:
            if time.time() - t > 1500:
                job.kill()
            continue
        log.seek(0)
        lines = [x for x in log.read().splitlines() if x.strip()]
        log.close()
        running.pop(p)
        good = job.returncode == 0
        print(f"{'ok  ' if good else 'FAIL'} {p.stem:22} {time.time() - t:5.0f} s  {lines[-1][:150] if lines else ''}", flush=True)
        if not good:
            failed.append(p.stem)
            print("\n".join("       " + x for x in lines[-14:]))
    time.sleep(.3)
print(f"{len(files) - len(failed)} of {len(files)} test files passed in {time.time() - t0:.0f} s" + (f"; failed: {', '.join(failed)}" if failed else ""))
sys.exit(bool(failed))
