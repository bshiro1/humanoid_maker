# Sewing garments (tools/sew)

How the sewn clothes of the wardrobe are made and how to add new ones. No Blender needed; one garment takes one to three minutes on three threads.

## 1. The idea
A recipe is one function call with sizes in metres. The engine cuts panels on a table, sews them point by point around a reference body (arms at 45 degrees), lets the cloth fall
with its own solver (`cloth.py`), adds hems, pockets, buttons and stitches as real geometry (`finish.py`, `details.py`) and writes `data/outfit/items/<id>`:
`mesh.npz` (four tiers), `normal.png`, `normal3.png`, `normal4.png`, `ao.jpg`, `item.json`. Colours, fabrics and stitches are painted later by `hm/outfit/paint.py`, so they stay adjustable.

## 2. Quick start
```
export NUMBA_NUM_THREADS=3 OMP_NUM_THREADS=3; PY=.venv/Scripts/python.exe
$PY tools/sew/make.py --list                                              all recipes
$PY tools/sew/make.py ID --quick --only picture --sheet C:/tmp/a.jpg      try sizes: coarse cloth, writes no item
$PY tools/sew/make.py ID --sheet C:/tmp/a.jpg --zoom "neck:0,1.5,.03:.3"  the real thing with a picture (zoom = name:centre:height[:direction to the camera])
$PY tools/sew/make.py ID --stages C:/tmp/s.jpg                            built / relaxed / fallen, when a drape goes wrong
$PY tools/sew/make.py A B C --jobs 2                                      batch (never more than two at a time)
$PY tools/outfit_thumbs.py ID                                             thumb.jpg
$PY tools/sew/check.py C:/tmp/b.jpg ID+jeans --bodies woman,man,heavy_woman,strong_man      on other bodies
$PY tools/sew/closeup.py C:/tmp/c.jpg --set top.item=ID --set bottom.item=jeans --views collar:20,cuff:40,hem:30 --tier 1    path-traced close-ups (Blender, slow)
```
Recipes live in `tools/sew/recipes/*.py`; every file there is loaded by itself. The drape is stored in `%TEMP%/humanoid_maker_sew` and used again until sizes, cloth or grid change,
so changing colours, pockets or stitches costs seconds.
```python
from ..families import top
top("tshirt_vneck", "V-neck T-shirt", who="male", fit="slim", neck_shape="v", neck_front=.15,
    main=dict(fabric="jersey", color="#39424e"), info=dict(tags=["tee", "v-neck", "casual"]))
```

## 3. Sizes every top understands (`families.measured`)
Leave out what you do not care about: it is worked out from the body and the fit. `who="male"` or `"female"` is the body it is cut for; the wardrobe carries it to every other body.

| parameter | meaning |
|---|---|
| `fit` | tight, slim, regular, relaxed, oversized. Cloth that does not stretch automatically gets 3 to 5 cm more than knitted cloth |
| `ease` | metres added to the chest instead of the one from `fit`; `chest`, `hem`: finished circumferences |
| `length` | crop, waist, hip, shirt, seat, thigh, knee, calf, floor, or metres from the point where neck and shoulder meet |
| `sleeve` | none, cap, short, elbow, three_quarter, long, or metres from the shoulder point including the cuff; `sleeve_slack` extra length |
| `neck_open` | how far the neckline stays away from the neck at the side (.011); `neck_front`, `neck_back`: how deep it is; `neck_shape`: crew round v scoop square boat sweetheart |
| `collar_ease` | the neckline becomes exactly neck + this (collars, hoods); without it the neckline is only made longer when it would be too tight |
| `shoulder`, `shoulder_drop`, `drop`, `strap` | shoulder width, dropped shoulders, slope of the shoulder, shoulder width of vests |
| `bicep`, `cuff`, `cuff_size`, `cuff_ease`, `cuff_ratio`, `cuff_band` | width of the sleeve at top and end; finished size and height of a cuff that is sewn on; ratio below 1 gathers the sleeve into it |
| `cap`, `armhole`, `scoop` | sleeve cap (.105 is right for arms at 45 degrees), depth and curve of the armhole |
| `shape` | [(metres below the shoulder, circumference), ...] for waisted garments |
| `tail`, `tail_back`, `back_longer` | curved shirt hem |
| `front_point` | (metres from the front edge, metres high): the pointed front hem of a waistcoat; with a negative `back_longer` the back ends higher than the points |
| `armhole_low` | how far below the armpit the armhole of a sleeveless garment ends (.012; waistcoats .040) |

## 4. Families
**`top(id, label, cloth, main, rib, band, band_ratio, hem, sleeve_hem, arm_band, ...)`** T-shirts, long sleeves, vests, simple jersey dresses. `band` height of the neckband, `band_ratio` how
much shorter it is than the neckline (.86; V-necks .92; below .82 it pulls the neckline up), `hem` and `sleeve_hem` heights of the stitched hems, `arm_band` bands of sleeveless tops (`sleeve="none", strap=.055`).
`collar={}` puts a soft fold collar in place of the neckband and `placket=.145` a button strip below it: polo shirts. Jersey dresses: `slot="one_piece", length="thigh" ... "floor", sim=dict(under=None)`,
waisted with `shape=[(.38, waist)]` and `hem=`.

**`shirt(id, label, cloth, ext, buttons, collar, cuff, cuff_ratio, tail, yoke, pocket, button, first, last, ...)`** Buttoned shirts and blouses. `ext` half the width of the button strip,
`first` / `last` distance of the first button from the neckline and of the last one from the hem, `collar=dict(stand, leaf, point, spread, closed)` see `blocks.fold_collar`
(`spread` -.030 ordinary, -.055 cut away, 0 narrow; `closed=0` open at the throat), `yoke=0`, `pocket=False`. With `sleeve="short"` the cuffs disappear by themselves.

**`trousers(id, label, cloth, waistband, hem, heavy, shoes, fit, ...)`** Everything with two legs. fit: skinny slim regular relaxed wide. `rise` waist seam above the crotch, `inseam` (short values make
shorts), `knee`, `hem` circumferences; `heavy=False` hides the stitches (chinos, suits). Details are added by `extra_finish`: `scoop_pocket(f, slant=True, rivets=False, coin=False, kind="blind")`,
`fly(f)`, `back_pockets(f)`, `yoke_lines(f)`, `belt_loops(f)`, `waist_front(f, metal=False)`.

**`jeans(id, label, fit, main, coin, label_patch, loops, ...)`** = `trousers` with five pockets, rivets, loops and patch. `inseam=.20` makes shorts.

**`chinos(id, label, crease, ...)`** slanted pockets, covered zip, slit pockets behind. Suit trousers: `cloth="suiting", crease=True, fit="regular"`.

**`joggers(id, label, ankle, cords, pockets, ...)`** elastic waistband with a cord, ribbed ankles (`ankle=0`: open legs, track pants).

**`sweat(id, label, hood, pocket, cords, cuff, cuff_ratio, hem_band, hem_ratio, band, ...)`** Sweatshirts, hoodies (`hood=True` or `dict(height=.345, corner=.115, ridge=.045)`), sweaters (`cloth="knit"` or
`"chunky_knit"`, `main=dict(fabric="cable_knit")`, `thick=.003`). `hem_ratio` .88 blouses over the band, .97 hangs straight; `cuff=0`, `hem_band=0` give plain hems.

**`skirt(id, label, cut, flare, length, low, pleats, gather, waistband, zip, ...)`** `cut`: pencil straight a_line half_circle circle, or `flare` = metres the hem grows per metre of length. `length`: mini short knee
midi maxi or metres below the waist seam. `pleats=20` makes pressed knife pleats (`fullness` 2.7 = three layers at the waist, `stitched` metres that are sewn down), `gather=1.6` gathers that much
cloth into the waistband, `low` sinks the waistband below the natural waist.

**`jacket(id, label, roll, lapel, gorge, collar, buttons, fasten, waisted, flaps, welt, sleeve_buttons, ...)`** Tailored jackets with lapels. `roll` how far below the neck point the lapels begin (.405 two buttons,
.30 three buttons), `lapel` their width, `waisted` how much narrower the waist is than the chest. Coats: `cloth="coat_wool", length="thigh"` or `"knee"`, `ease=.20`.

Jackets hang open with `fasten=0, part=(metres at the neck, at the hem)`, shirts with `part=(.018, .055)`. Denim jackets are `shirt` with `cloth="denim"`, `snap=` (metal buttons) and `stitch="heavy"`.
Leave `rank=False` for jackets; only thin long coats settle with `rank=True`. `hem=` is the height of the stitches in `top` and `trousers`: the finished width is `hem_width=`. Waisted dresses: `fitted=.05` (ease along the body) with `hem_width` and `tail` .04 to .05.

**`outerwear.zipped(id, label, zip, slider, path, collar, details, ...)`** Zip jackets: `sweat` with a closed zip as geometry on a front in one piece. `path` lets the zip run at an angle (biker jacket), `collar` height of the stand collar or `hood=True`,
`rib` / `trim_cloth` what cuffs and hem band are made of, `extra_build` may give panels other regions (`G.panels["sleeve_l"].region = "accent"`). Details: `zip_pocket`, `slit`, `flap_pocket` (places on the table), `quilt(pitch, height)` as `relief=` for down jackets.

**`robes.robe(id, label, wrap, vee, waist, belt, trim, ...)`** Everything that is wrapped or hangs open to the floor: wizards, kimonos, bathrobes. `wrap` how far each front reaches past the middle, `vee` depth of the
neckline, `belt` "sash" or a function. `robes.py` also has `kilt`, `scarf` and the pieces that are laid on a finished drape: `facing` (collars, trims, wings along an edge), `girdle` (belts), `hanging` (ribbons),
`rope_belt`, `cinch` (draws a waist in).

After the drape `blocks.part_collars` lifts the leaf of a fold collar off its stand, and `item.small_wrinkles` bakes the wrinkle picture panel by panel (hidden parts of a panel overlap their neighbours in the picture).

**`onepiece.jumpsuit(id, label, collar, blouse, trousers, ...)`** Overalls: a blouson top and trousers joined under a waistband.

**`aprons.half_apron(id, label, length, half, gather, frill, frill_ratio, waistband, ...)`** Half apron with a frill; `aprons.bow` ties a big bow. An apron must lie across both thighs: `sim=dict(under=(.004, 1.05, "across"))`
fills the room between the legs, without it the cloth falls in there and crumples.

Hats, masks and eye patches are not sewn but modelled: `tools/outfit_hats.py`, `tools/outfit_headwear.py`, built with `tools/outfit_things.py`.
The item is built in `data/outfit/.build` and swapped in at the end, the old one stays usable until then. The lower tiers are measured (`lost`, `lighter` in `tools/outfit_kit.py`):
a thing with many seams gets up to 2.3 times the planned triangles, because with fewer its large surfaces break. Do not call `build` with `library.save` switched off to try something: the swap would remove the mesh.

Regions: `accent`, `stripe` and `cord` have the second colour control, `buttons` the third, zips, metal and threads keep their own colour (`dye` 0).

`recipes/` basics, proofs, everyday, jackets, coats, shirts, bottoms and knits are examples of all of them.

`cloth` = how it moves (jersey heavy_jersey rib fleece knit chunky_knit poplin linen flannel silk satin chiffon velvet denim light_denim twill corduroy canvas suiting coat_wool leather nylon
padded lycra stiff), `main=dict(fabric=..., color=...)` = how it looks (names: docs/notes/fabrics.md). `thick` = real thickness of one layer. `info` goes to item.json: `tags` (at least five words people
would search for), `layer`, `gap`, `thread`. Every region (`main`, `rib`, `buttons`, `more={...}`) can be dyed on its own; give each a default colour that sells the garment.

Building blocks for new families: `blocks.py` (trunk, sleeve, trousers, band, fold_collar, overlap) and `shapes.py` (skirt, pleats, waist_ring, hood, lapels, `walk` = paths over a garment). A family is
`build(G)` + `finish(f)` + a `Recipe`; copy the one that is closest.

## 5. Own details
`extra_build(G, q)` runs after the panels are built (more bands, glue), `extra_finish(f)` after the hems. Places are table coordinates of a panel in metres:
tops: `front` (or `front_l`, `front_r`), `back`: x 0 in the middle, + is the wearer's left on the front, y 0 at the neck point of the shoulder, negative down. Trousers: `front_l front_r back_l back_r`,
y 0 at the crotch. Bands (`collar waistband cuffband_l`): x along the band, y across it. Useful calls:
```
f.hem(line, fold, t)                 edge that turns back      f.along(line, h, kind)        stitches parallel to an edge
f.patch(name, panel, grid, t, mouth) pocket or label on top    f.around(name, d, kind)       stitches around a patch
f.lip(name, panel, curve, width, lift) edge of a placket, fly  f.stitch(panel, points, kind) any line of stitches
D.button(f, panel, (x, y))  D.zipper(...)  D.cord(...)  D.eyelet(...)  D.rivet(...)  D.loop(...)       (sew/details.py)
```
Kinds of stitches: top heavy fine cover blind groove ridge crease fell overlock bartack hole quilt. Grids for patches: `shape_grid(w, h, point=, corner=, taper=)` and `turned(grid, (x, y), degrees)`.

## 6. Checking a garment
1. **The log.** `speed` at the end below 30 mm/s, `stretch` (1 % and 99 % of all threads) within about 6 %, `skin` (least distance) above 1 mm.
2. **The picture** of make.py: front, side, back, and zooms on collar, cuff and hem. Compare it with a photograph of the real thing: length, width, where the folds start.
3. **Other bodies** with check.py: heavy_woman and strong_man show pulled seams and cloth that goes through the body; always wear something above or below as people do.
4. `closeup.py` once per family, not for every colour. `tests/test_sew.py` checks files, budgets and the solver.

## 7. Rules learned the hard way
- The neckline must be at least 2 cm longer than the neck is round, or the garment climbs until it hangs from the jaw.
- A ring that is tight around the widest part of the body slides to a narrower part. Hems of tops need hip + 3 cm for the trousers below + ease.
- Trouser legs: opening .17 (skinny) to .31 (wide) of the height; slim legs end above the shoe, wide ones on it. Too long by 3 cm looks like 10.
- Sleeve cap about 10 cm. Lower caps pile up on top of the shoulder.
- Never build cloth larger than its pattern: it snaps back and pumps energy into the drape.
- Collars, hoods and lapels are built after `drape.presettle(G)`, on the garment as it really lies. Folds that are pressed go into `G.hinges`, they bend without force.
- Pressed and stiffened parts (lapels, coat collars, the sewn-down top of pleats) keep the shape they are built in: `G.pins.append(panel)` or `(panel, height)` for everything above a height.
  For jackets the body and the sleeves fall first (`drape.fall(G, levels=0)` inside `build`), then lapels and collar are laid on the result. Left free, many tight layers push each other into knots.
- `rank` says who lies outside, judged by the outer side of the cloth. Use it only where two layers really cover each other and both show their right side; pleats and hoods
  turn over, they and everything on them need equal rank (0) and must start in the right order.
- Fold hems by 5 mm (`FOLD`), not by their real height: hidden cloth only costs triangles and shows through on other bodies. The stitches are drawn at the real height.

## 8. When it goes wrong
| what you see | why | cure |
|---|---|---|
| garment sits too high, folds under the arms | neckline or hem too tight | `neck_open`, `collar_ease`, `ease`, `hem` |
| pile of cloth on the shoulder | sleeve cap too low or armhole too shallow | `cap`, `armhole` |
| rolls above the hips | woven cloth too narrow at the hips | `hem` +.03, `fit` one step wider |
| legs bunch at the ankle | opening too narrow or leg too long | `hem`, `above_floor` |
| "the cloth exploded" | a panel built inside the body, or much larger than its pattern | `--stages`; `least`, `sim=dict(...)` with more damping |
| cloth trembles, speed stays above 100 mm/s | layers that push each other (wrong `rank`, `thick` larger than the cells) | thinner `thick`, `rank` |
| stitches or pockets in the wrong place | table coordinates | look at `f.grids[panel].Q` |
| stretch above 50 %, contacts at 200000 | layers in a knot | find the panel: build step by step and compare edge lengths with `Q`; pin pressed parts, equal `rank` for cloth that turns over |
| old shape although the recipe changed | only colours or details changed on purpose, or a new engine | `--redrape` |

## 9. Limits
Tier 1 about 60 000 triangles (jackets with zips, lapels or quilting up to 80 000; the test allows 90 000), tier 2 20 000, tier 3 4 500, tier 4 1 300; make.py says how many it wrote. If tier 1 is far above, use a coarser `grid` (.0125 to .016 metres between threads).
