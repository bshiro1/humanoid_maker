# tools/tight: skin-tight garments (notes for whoever continues)
Run: `export NUMBA_NUM_THREADS=4 OMP_NUM_THREADS=4; nice -n 10 .venv/Scripts/python.exe tools/tight/build.py briefs socks_crew --dirs front,back --sheet out.jpg` ('all' = every recipe). Items land in data/outfit/items/<id>.
How it works
* surface.py  Body(ref): lines are drawn in template coordinates (`spot` notes f b t s p or limb charts), `Line` = signed distance to it, `sheet` = fine skin mesh, `Sheet.split` cuts it cleanly.
* wrap.py     a second skin that spans hollows (toes, ears, mitten fingers): closing on a distance grid + surface nets. Socks, hats, mittens use it.
* make.py     `Garment`: region, take, cut (edge), band / stripe / fill (zones with own height and cloth), seam / contour (lines, pattern cuts), mark (stitches), crease (small folds), finish.
* kit.py + lines.py  blocks: necklines, armholes, legs, socks, hands, heads, standard folds. recipes_*.py = the items.
* cloth.py    `relax`: springs + skin wall. Cut narrower than the body = spans hollows, cut longer = wrinkles.
* sew.py      `assemble` thickness, steps, folded hems; `layout` panels to metric uv; `Canvas` draws seams/stitches/ribs/creases into normal.jpg; `lods` (tiers 3-4 from the plain sheet).
* flat.py     as-rigid-as-possible flattening; grain=1 keeps knitted ribs running along the limb.
* see.py      quick pictures without Blender.
Rules learned: mirrored lines are walked backwards; middle lines use the base model's own x=0 loop (ln.MIDDLE); lines on wraps are projected to the wrap (g.wall).
* suit_kit.py panels / plates / discs / strips (straps, light lines) / ribs / borders (gauntlets, boots) for suits; recipes_suits.py = 4 hero and 4 sci-fi suits.
* recipes_head2.py `tied` = knot and hanging ends grown out of the head net, `hijab` = drape on a wrap of head, neck and shoulders.
* zones with clean=True (hard plates) get no creases; `paint_last` draws on them. Regions may carry "glow": n (light strips; needs hm/outfit/__init__.py to read it).
State: every item of the brief has a recipe; rebuild one with build.py <id>.
