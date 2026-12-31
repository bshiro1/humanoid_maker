# Sewing engine (tools/sew), state 2026-12-23 evening
Own cloth solver and pattern engine. Families: families.py (top shirt trousers jeans chinos joggers sweat skirt jacket) and outerwear.py (zipped jackets, zips, flap pockets, quilting). Recipes: tools/sew/recipes/*.py.
How to write recipes: docs/SEWING.md. Tests: tests/test_sew.py. `make.py --list` shows all recipes; items that exist have a folder in data/outfit/items.
Solved today: jackets climbed up the body because the rank of the button strip pushed folds of the same panel apart (cloth._pairs now ignores rank inside one panel);
jackets settle at full fineness first, then lapels and collar are laid on (Garment.rebase) and everything is pinned; not enough memory: make.py waits and tries again.
Finished: 42 items (list: `grep -l "sewn and draped" data/outfit/items/*/item.json`), 12 looks in data/outfit/looks/modern.json. Open: poncho (dropped, capes exist), shirt under a blazer: a little of the right front shows below the
last button and the shirt collar is pressed wide by squeeze() in fit.py; long narrow dresses dent between the legs.
## Wanted from hm/outfit/fit.py (integrator). tools/sew/follow.py does all of this at run time for check.py and closeup.py, the product needs it in the file
Sewn items carry `lead` (int32: the point every point follows) and `pull` (bool: inner folds that take the outside along).
1. `solid_mean(item)`: hems and buttons follow their cloth. First lines: `if item.mesh.get("lead") is not None and item.moves == "cloth": return follow.mover(item)` (copy mover() from follow.py).
2. `outward(P, n)`: first lines `lead = P.item.mesh.get("lead")` / `if lead is not None and P.item.moves == "cloth": return P.normals[lead]`.
3. `rims(P, n)`: same test, then `return ((np.abs(np.einsum("nd,nd->n", P.normals, P.normals[lead])) < .5) | P.item.border).astype(np.float64)`.
   Between the legs the skin points down, so the guess of 2 and 3 fails at the front middle of every hem.
4. `squeeze()`: a T-shirt hangs 6 cm in front of the hem band of a hoodie, but only 2 to 4 cm are searched. `.02)` -> `.09)` twice in the line `near = ...`, `else .04)` -> `else .09)`,
   `np.clip(h + clear, 0, .06)` -> `.09`, `for r in range(4)` -> `range(6)`. Without it the T-shirt pokes through the front of hoodies, bombers and blazers and bends their hem up.
## Wanted from hm/outfit/paint.py (cloth look)
Tiers 3 and 4 should use item.picture("normal3") / ("normal4") when they exist: the coarse meshes need their own normal maps.

## tools/sew/recipes/requests.py (24 December)
raincoat (outer, vinyl, storm flap with snaps, hood down), nightgown (one_piece, wide cotton to the calf), cassock (one_piece, 23 buttons, white collar tab, region `tab`), gown_judge (outer, open sleeves,
velvet strips = dye 2; shirt, tie and trousers go under it). coat_frock is in recipes/coats.py. The tape of the zip of `jumpsuit` has the colour of the cloth (dye 1): on a wide chest a strip of it shows
between the lips, black it looked like a tear.

## tools/sew/recipes/world.py and more.py, tools/sew/duo.py (24 December, noon): 30 garments
dress_bodycon dress_bodycon_mini dress_slip dress_wrap kaftan abaya boubou thobe sari hanfu hanbok dress_victorian dirndl (one_piece), ao_dai choli jersey_hockey (top), sweater_vest (mid), shorts_bermuda salwar skirt_lehenga
hakama trousers_palazzo (bottom), sherwani haori poncho serape coat_pea coat_duffle jacket_varsity gambeson (outer). Their outfits stand in data/outfit/looks/peoples.json, modern.json, everyday.json and lands.json.
- duo.py: `two_piece` (bodice and skirt drape as one garment), `hugged` (pulls stretch jersey flat after the drape: tight dresses without bunched folds; keep gap >= .005 or the briefs push a ledge out), `lay_over` (the
  edge of a short jacket on a full skirt), `before` (a step ahead of the finishing), `rows_as`, `knife_pleats` (only up to tier 1: thin raised folds break into dashes in light versions; take a relief like `front_pleats`),
  `ironed` (the crumpled hem of a poncho).
- One garment of a people brings the rest of its outfit: `_ONE_OUTFIT` in hm/needs.py (a sherwani asks for a salwar, not for jeans).

## Later additions (24 December, evening)
- recipes/history.py: `breeches` (knee breeches of the 16th to 18th century: fall front with buttons, band with buttons at the knee). Knee stockings (`tights_opaque`, `socks_knee`) belong under them. Riding breeches with leather patches stay `riding_breeches`.
- `robes.hanging()`: ribbons that hang BEHIND the body (apron bows) use a front direction that points backwards and are pushed out of the wearer; before, one end of the bow was twisted into the skirt.
- The gap of an apron over a skirt is made when somebody gets dressed (`fit.over_skirt`), not in the recipe: the apron is sewn on the body without a skirt.
