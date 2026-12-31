"""Writes CREDITS.md from the records of everything that is bundled, and complains when a record is incomplete."""
import collections
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from hm import credits  # noqa: E402

E = credits.everything()
G = collections.defaultdict(list)
for e in E:
    G[(e["author"], e["licence"], e["title"], e["url"], e["changes"])].append(e["part"])
rows = lambda want: sorted((a, t, l, u, c, p) for (a, l, t, u, c), p in G.items() if want({"licence": l}))
out = ["# Credits", "", "Humanoid Maker's own code, sculpted controls, hair, eyes, skin and generated clothes are original work. It also builds on free work by other people, listed here.",
       "Everything may be used in commercial games. Material under CC-BY asks you to name its author; every exported character comes with a `CREDITS.txt` that lists just what that character uses.", ""]
by = rows(credits.needs_credit)
out += [f"## Please name these authors when you use their things ({len(by)})", "", "| Used for | Title | Author | Licence | Source | Changes |", "|---|---|---|---|---|---|"]
cell = lambda s: str(s).replace("|", "/").replace("\n", " ")
for a, t, l, u, c, p in by:
    out.append(f"| {cell('; '.join(sorted(set(p))[:3]))} | {cell(t)} | {cell(a)} | {cell(l)} | {u} | {cell(c)} |")
free = rows(lambda e: not credits.needs_credit(e))
out += ["", f"## Free to use without naming anybody, with thanks ({len(free)})", "", "| Used for | Title | Author | Licence | Source |", "|---|---|---|---|---|"]
for a, t, l, u, c, p in free:
    out.append(f"| {cell('; '.join(sorted(set(p))[:3]))} | {cell(t)} | {cell(a)} | {cell(l)} | {u} |")
out += ["", "The quick pictures have the colours of Blender's film look: `data/film/agx.npz` is a table of measured colours (tools/build_film_look.py). The look is AgX, designed by Troy Sobotka and brought into Blender by its developers. Thank you."]
out += ["", f"The Apache License 2.0 is here: {credits.APACHE}. A copy lies in `licences/`.", ""]
(ROOT / "CREDITS.md").write_text("\n".join(out), "utf8")
bad = credits.problems(E)
print(f"{len(E)} records, {len(by)} need a credit, {len(free)} do not, {len(bad)} with problems")
for b in bad:
    print("  ", *b)
sys.exit(bool(bad))
