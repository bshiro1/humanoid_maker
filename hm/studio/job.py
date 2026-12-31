"""One long job of the studio in its own process: reads the job from standard input, writes progress lines that start with @@."""
from __future__ import annotations

import json
import sys


def say(**d):
    print("@@" + json.dumps(d, default=str), flush=True)


def main():
    job = json.loads(sys.stdin.read())
    from hm import api, room

    with room.first():  # somebody sits in front of the page and waits
        return work(job, api)


def work(job, api):

    progress = lambda f, text: say(progress=round(float(f), 3), text=str(text))
    try:
        if job["kind"] == "picture":
            v = [x if isinstance(x, str) else dict(x) for x in job["views"]]
            r = api.picture(api.create(job["spec"]), job["out"], views=v, tier=job["tier"], light=job["light"], size=tuple(job["size"]), samples=job["samples"], engine=job["engine"], progress=progress)
        elif job["kind"] == "film":
            r = api.film(api.create(job["spec"]), job["motion"], job["out"], says=job["says"], mood=job["mood"], view=job["view"], tier=job["tier"], light=job["light"], size=tuple(job["size"]), progress=progress)
        elif job["kind"] == "export":
            r = api.export(api.create(job["spec"]), job["folder"], engine=job["engine"], tiers=job["tiers"], formats=job["formats"], progress=progress, **job["options"])
            r = {k: r[k] for k in ("folder", "files", "triangles", "textures", "warnings") if k in r}
        else:
            raise ValueError("unknown job")
        say(result=json.loads(json.dumps(r, default=str)))
    except (api.HumanoidError, RuntimeError, OSError, ValueError, MemoryError) as e:
        say(error=str(e)[:900] or type(e).__name__)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
