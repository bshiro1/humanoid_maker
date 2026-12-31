# Notes: hair module (hm/hair, hm/params/hair.py, hm/blender/mat_hair.py)

How it runs: `build.apply(ch, scene, tier, opts)` -> tier 1 `build.add_scalp` + `facial.add_strands`; tiers 2-4 `cards.add`.
* `styles.py` table of 101 styles -> `options.py` (style + controls -> numbers `o`) -> `builders.py` (one function per kind of cut) with
  `engine.py`/`kernels.py` (grow, clump, curl, push out of skin) on follicles from `data/hair/roots.npz` (`field.pool`).
* `cards.py`: strands of the same style are gathered into ribbons, drawn into one atlas (`atlas.py`: raw numbers, colours come later so a new
  colour needs no new strands); `cap()` = skin tight layer with hairline and partings; `facecards.py` = brows, lashes, beard cards.
* `color.py` melanin/dye -> absorption `sigma`; `seen()` = colour of a mass of hair. `masks.py` = what the skin module paints (follicles, shadow).
* `preview.py` = pictures without Blender (0.3 s). `extras.py` = hats, ties, chains for physics.

Look at it: `tools/look.py --set hair.style=bob --tier 3 --views portrait:25 --out x.jpg`; own cell sheets: scratch folder hair/my.py.

## Status (builder of the hair on the head, Dec 23 evening)
Done, tests/test_hair.py passes:
- Parting and hairline at tier 1: `kernels.resample_rooted` gives long hairs three points in the first 5 mm (before, the first piece was a centimetre long and grazed
  under the skin, which made every parting 8 mm wide). `engine.edge_density` = single hairs first, dense after a centimetre. Zigzag below .45 only drifts (`wander`).
- Natural texture by ancestry: `options.natural_texture` (shares in TEXTURE_SHARE) + `styles.SHORT_COILS`; cuts in `styles.STRAIGHT` stay straight. `room` in a wave = coil that
  is round on very short hair too.
- Locks at different heights (`relief`), long hair spreads over the shoulders (`wide` in engine.free), shorter and flatter flyaways.
- Old age: fewer and wirier hairs, uneven ends; white, light grey and dark hairs one by one (mat_hair.py, `C.GREYED`).
- Colours of fair and red hair measured in Blender (`color.melanin_sigma`: `warm`, `copper`).
- Tiers 2-4: wavy ribbons follow one lock each and have more rows; the parting is cut out of the cap (`parting_hole`); tight curls are layers over the scalp (`cards.coils`, picture `MAT`).
- Tied styles: hair no longer circles the neck (`kernels.gather` stops when it passed the tie), tails and pigtails hang down, no bare seam under half-up styles at tiers 2-4.

Next, if somebody has time: a 2 mm pale line stays at tier 1 between the halves of half-up styles; a bob on an old head still ends rather evenly; speed on a free computer was
never measured (it was 70-100 % busy): most time goes into `atlas.draw` and the distance grid `field._grid`.

Traps: `o["len"]` (cm) tells the skin module how much scalp shade to paint. `COL`, `march`, `clump`, `frizz`, `push_out`, `resample` and `melanin_sigma` are also used by the beard
builder: keep their signatures.

## Review round, Dec 24
- `volume.py` (tiers 2-4): big curls that stand away from the head (`fits`: wave length up to 26 mm, not tied, not hanging) are a ball: 2-4 closed layers from the outline of the
  strands, painted with pieces of the real curls on the scalp chart, plus many small cards with the ends of single locks. Pictures: `CURLS`, `GROUND`, `end_tiles` (what a beard leaves free).
- Hanging corkscrews (`curls` in `cards.add_ribbons` and `ribbon_tile`): the ribbon runs straight, its picture shows two or three ropes; the near side of a turn is light.
- Colour of cards (`atlas._paint`): measured in Blender against tier 1. The constant .007 is the white shine of the surface; without it dark hair turns red. quick.py has its own factor.
- Greying: a share of the painted hairs is white. `mixed` in `cards.scalp` only softens the border; a much smaller slope there turns most hairs half grey.
- A ribbon gets a picture that is as grey as itself (`pale`), so white from the temples no longer shows up at the back of the head.
- `skin_patch` keeps faces up to 1.6 cm outside the border: a big face can hold a corner of the hairline with none of its points near it (this was the notch beside the parting).
- Budgets on the head: 40,000 / 13,000 / 3,200 triangles.
- `facial.mascara()` = own control or make-up look. Brow style `coarse` is for heavy ridges, nobody gets it by chance.

## Third round, Dec 24 morning (cards of tiers 2 to 4)
- Which picture a ribbon carries (inner dark, middle, open top) is measured: `cards.over_under` counts the ribbons over and under each point. A rank at the root put dark cards on the outside ("feathers").
- Waves of a ribbon go sideways only; the part of the wave that goes in and out is painted as height. Otherwise neighbours cut through each other and look like scales.
- Hair combed to a tie (`all_tied`): the cap is lifted to the real height of the hair (`risen`) and is the hair of the head; cards begin 3 cm before the tie, braids need none. A hat can remove the ties: then the old way.
- Card starts: narrow, flat on the cap, without dark filling (`hole` in `ribbon_tile`).
- `skin_patch`: every corner of a face lifts by its share of what is missing (`share`), at most 2.5 / 3.5 / 5 mm. Before, the beard layer stood up to 17 mm off the jaw (torn beards in engines). `margin` > -1 = beard: no faces over the slit of the mouth or on the ear.
- Colour numbers are averaged where two colours share a pixel: row 1 between main colour and streaks must be a mix of both unless there is a second colour (`rows`).
- White hair: `_paint` adds light to green and blue only up to a share of red. Stubble has its own duller white (`white` in the tones).
- Automatic styles are drawn again when the head cannot wear them (`options.suits`): curly ponytail needs own curls, hair falling from the front corners a hairline that still has them.

## Fourth round, Dec 24 morning (the top of the head at tiers 2 to 4)
- Loose, half tied and combed hair (`cards.lies`): the top of the head is one closed sheet (`cap(..., laid=True)`, lifted by `risen` to the real height of the hair) with every hair painted on it
  in groups of 5 and 2 mm; the cards begin where the hair leaves the head. Many cards on the scalp always looked like blotches and roof tiles. Very curly hair still goes to `volume.py`.
- `risen` returns three values (points, normals, height). `skin` of a laid cap is a tuple of nine, its height `high` is what the cards are pressed onto (`R.hs`).
- `row_samples` and `over_sheet`: a long card has only 7 to 10 rows. With equal steps the first piece (7 cm) cut through the round head and all cards came out of the hair on one straight line. Now
  the rows are dense near the start and lifted until the straight pieces lie on the sheet. Debug such things with one bright colour per picture of the atlas, it takes a minute.
- `earlier` / `later` move the start of a card along the hair; `ease` in `ribbon_tile` lets its hairs begin one by one over 3 cm; `strays` are the single hairs of the outline (240 / 90 / 0).
- `parting_hole(..., fine)`: one thin line of skin, now wider, now narrower, hairs lie across it, towards the crown it closes. `shut` closes every other hole well inside the hairline, but not where
  hair is lost (balding).
- Single hairs in front of the hairline are painted only when a hair is about as wide as a pixel of the picture (`fine_` in `cap`): on coarser pictures they were red dots or cracks in the forehead.
- Cornrows, box braids and locs (`tubes` > 6) are never a closed sheet, the skin between them has to show. Many thin braids of few triangles look like braids, few thick ones like planks.
- Pictures for people: build a person once and change only the hair (`HA.apply` on a copy of the scene), 30 seconds a style in Blender instead of three minutes.
- Buns are coils (`builders._bun` gives the centre line, `cards.add_tubes` kind `bun`), not balls of tiles.
- Closed hats: `extras.hidden` drops the hair under the cloth, `extras.pressed` pushes the rest inside.
- White hair: `atlas._paint` white is neutral now (it was greenish beside skin); column `own` of `color_row`: 1 = every white hair is seen by itself (stubble), 0 = the usual share.
- Grey pattern `temples` is salt and pepper with greyer temples, not a white band (`build.grey_tint`).
- The border of an afro (`volume.paint_layers`, `GROUND`) shows pieces of curls; at tier 4 it can still look like a lighter band from the front.
- Neat tied hair has no single loose lock at tiers 2 to 4 (`cards.add_ribbons`): one card of it is a strip of tape on the temple. From `hair.messiness` .3 on, or with a "messy" style, the locks come back, narrow and with many steps.

## Sixth round, Dec 24 noon
- `cards.row_samples`: the rows of a ribbon sit where the lock bends (75 % by curvature, 25 % evenly), the same rows for the test against the sheet and for the mesh.
- Long round curls (`cards.winds`: wave r >= 4, wl <= 72, flat >= .85, more than 2.6 turns, not tied) are ribbons wound round their own middle line at tiers 2 to 4 (`ringlets`): flat at the roots,
  11 / 7 / 6 rows per turn, never wider than 31 mm times the size of the tier. 30 % of the ribbons lie flat and closed below them, so that no skin shows. Flat cards with curls painted on them looked like wet straps.
- White single hairs (`strays`) only when more than half of the hair is white: one white hair is as wide as its strip and looked like a worm on dark hair.
- `hair_texture_size` left out: twice the texture_size, at least half of the plan of the tier (4096 / 2048 / 1024). With texture_size 1024 brows, lashes and beards of tier 2 came out of 1024 pixels and were torn.
- Hats: `options.under_hat` / `worn_low`: a knot, bun or tail above 25 degrees moves to the nape under a hat whose hair mode is "tuck" or "inside"; half-up styles become their style without the tie.
- Film (tier 1): white hairs are up to 45 % thicker (`micron`) and scatter light in their core (hm/blender/mat_hair.py `k_hair`: half the absorption, 42 % diffuse), otherwise one saw the wall through them.
- Streaks: chunky ones are chosen by the place where a hair hangs (`split_colors` in build.py), not by its root, and take whole ribbons a little above the others; fine highlights are drawn inside every ribbon
  (`fine_streaks`, `at.fine` in cards.py). By the root a streak was a row of blots.
- Tier 5: dark hair is no longer lifted to grey (`palette.mood` from .045), a bun is one ball, thresholds for bare places by style in `cap.py`, light and dark planes in the beard.
- tests/test_hair.py `test_colour_is_fast` needs red colours only (it compares red with green light) and fails on a very busy computer.
