# Faces and body shape (hm/shape_defs, sculpt, traits, measure, skin/draw, skin/wrinkles)

State 2026-12-23, afternoon.

## What exists
- `tools/build_shapes.py` turns `hm/shape_defs.py` (283 sliders, 297 columns) into `data/base/shapes.npz` (10 s). Run it after every change of shape_defs. Grooves (`line`) take the strongest pull along the whole line (no breaks), two-sided sliders are exactly symmetric.
- `hm/traits.py`: `sliders(ch)` adds user values, masters, choices, the face lottery, good looks (STAR) and the body tables: SHOWN (landmarks everybody shows), LEAN, FAT, OLD, TRAINED, BUILT (outline of a trained body). They judge fat by `dry_bmi` (BMI without trained muscle). If the sum of the face sliders exceeds 4.2 (natural faces reach 3.2) all of them give way a little; what the years do comes on top of that.
- `hm/sculpt.py`
  - `crisp`, `crisp_body`: sharpen edges of head and body. `calm_muscle`: takes the hard steps out of the muscle direction of the base model. `lay`: lays the eyelid fold.
  - `seal_lips`: closed lips overlap evenly by 0.7 mm (they used to cut 3-4 mm into each other).
  - Closing the eye: the stored blink fits only the average eye. `closing(V, eyes, unfold)` returns the correction per blink/look-down expression, `face_points(ch, expression, gaze)` the real skin (lids meet, unfold, never cross), `tuck` keeps the socket lining inside the ball (the first ring follows the cornea).
  - Pictures go through `Character._follow_expression`, games and exports through `Character.lid_moves()` in `tiers.lid_shapes`.
- `hm/skin/wrinkles.py`: groups lid, wing, corner, red. The lid crease sits on lid row 9 (row 3 = lash line) and fades with the blink. `shade(ch, cv, D)` darkens the folds and moves the redness from the cheek onto the nose wing. It compensates `paint.HEAD` nose_side/alar_crease: adapt it if `data/skin/fields.npz` is rebuilt.
- `hm/measure.py`: `measure_all(V, J)` and `fit(ch or values, {"chest": 102, "waist": 84, "hips": 98, "inseam": 80, "shoe_size_eu": 43, "weight": 78, "height": 181})` -> params, measured, missed, message. Also inches/pounds (`units="in"`), synonyms, bmi, UK/US shoes.
- `tests/test_shapes.py`: every control at both ends (effect, symmetry, folds, lids, lips), extreme mixes, fit, speed. `--table 0|1 [file.json]` lists the worst per check for a woman or a man.

## Close-up review (23-24 December)
- Relief of the skin (`paint.regions`, `cv.amp`) is about 1.45 times what the scan statistics gave, forehead and temples another 1.28 times. With less, highlights stay whole and skin reads as wax in side light. Judge in `dramatic` light, view `face`.
- Lower lips of dark skin start as dark as the skin and get paler toward the mouth, by a different amount per person (`pale` in `paint.lips`). A constant pale lip looks pasted on.
- White of the eye: L* 71, not 78; warmer and with more brown patches on dark-skinned people. Pale irises are toned down in `eyes/colour.palette` (custom colours stay exact).
- Forehead lines: most of the depth belongs to the wide fold, the thin line in it is shallow; the other way round they look scratched in.
- `sculpt.calm_lids(..., old)`: the upper lid sinks 0.7 mm by 85.
- Mouth lining gives off a trace of red light (`mat_eyes.k_mouth`), or the corners of a smile are black holes.
- `hm/quick.py` is matched to Blender by eye: lamps of `studio`, hair times .75, iris times .58.

## Second close-up review (24 December, morning)
- **Dark skin came out orange in Blender** (chroma 40 on a cheek, photographs 25 to 32). The skin shader gives back the painted colour within 1 to 3 units (furnace test), but the contrast look of AgX makes middle and dark tones more colourful. `pigment.CALM` takes up to 26 % of the chroma out of dark tones at the same brightness. Not needed when the look changes.
- `atlas._jacobian` adds up per corner of the unwrapping, not per vertex: along the seams at wrist, ankle and neck the size of the relief was wrong by up to ten times, seen as a ring of specks.
- `atlas` field `rim`: millimetres from the edge between lip and lining. `paint.lips` keeps the corners of the mouth red and moist with it; without it a smile showed a hard step from skin to lining.
- `model._ease_smile` spreads mouthSmile, cheekSquint and mouthDimple over the cheekbone: the scans squeeze everything into 5 mm, a thin light ridge in every laugh. The steepest squeeze went from .60 to .32.
- Teeth: `mouth.SHADE` holds medians measured in the mouth (front L* 75.5). `mouth.DEEP` = light the cheeks take from the back teeth: tiers 3 and 4 paint them darker and redder, tiers 1 and 2 only take colour out of them, because traced light is orange there by itself. Tier 2 uses finer teeth (`mouth.TEETH`, 13,000 triangles instead of 3,300).
- `paint.scatter_map`: the wet side of the lips (`rim` under 4.5 mm) lets no light through. The corner of the mouth is only 3 mm thick in this model, and the daylight that came through it made the last teeth of a laugh glow orange (chroma 48, now 29).
- White of the eye: vessels faint and pink, yellowing ochre and not lemon, brown patches as soft smudges.
- `Character.aging` has a bump between 30 and 85 with its top at 50. With one smooth curve people of 45 looked 30. Deep wrinkles, thin crepe skin and age spots follow a higher power of it, or hands of 45 get the spots of 70.
- Still open: lashes of quick pictures look dotted, grey stubble at tier 1 is white dashes, eye shadow and lipstick of evening make-up lie on the skin like paint.

## Women, men and age (24 December, noon)
- Tables WOMEN, WOMEN_MOUTH, MEN and DEEP in `hm/traits.py` correct what the averages of the scans get wrong. Two judges were used: face measures of 14 women and 14 men of each of six ancestries beside published ones (Farkas), and a classifier trained on photographs
  (FairFace) that looked at faces under swim caps, 30 random small changes for each of 12 women. What told it "woman": thin and light brows, big open eyes, a flat mouth, a short middle face, an upright forehead, a narrow nose, high brows. The classifier is not part of the product.
- It took people of 60 for 45. The shape of the face tells the age first (`AGE_SHAPE` in `hm/character.py`: folds beside the nose, bags, hooded outer lids from forty on, jowls, hollow cheeks and temples after fifty). Lines alone do not: doubled in depth a woman of 52 looked carved in film quality while small pictures still
  read 40. So the lines have powers above 1 in `wrinkles.GROUPS` (shallow at 50, deep after 65). Always judge both: a small quick picture for the age, a tier 1 close-up for the lines.
- `cheeks.smile_line` is a crease with the cheek hanging over it. As a groove alone it was an orange ditch.
- Three places make the sexes differ (the far side of the scans in `Character._own_side`, `LEANS`, the tables WOMEN and MEN) and each of them had moved the eyes: those of women stood 3 mm too far forward, those of men 3 mm too deep (brow 1 and 11 mm in front of the lids,
  6.3 and 7.8 in the scans). Women from India, Mexico or Lebanon were taken for Chinese, by the classifier (0.85) and by eye. `eyes.depth` in both tables puts it right. After a change to one of the three measure root of the nose, brow and lids (landmarks 27, 19 + 24, 37 + 38 + 43 + 44) against `model.base().semantic["means"]`.

## Traps
- `Character.scene` must call `tiers.finish` also with `features=()`: otherwise lids are not fitted.
- `hm/quick.py` keeps the prepared scene in `sc._quick`: set it to None after changing `sc.expression`.
- An id in a body table that is not a control raises KeyError for every character (body.taper is a master, not a control); the test checks it.
- `model.eye_radius` takes the cosine to the gaze direction; `ch.gaze()` holds unit vectors.

## Sixth round, Dec 24 noon
- `ROOTS` in hm/skin/makeup.py: the lash line runs along the whole upper lid. Never cut with `eye_c` near the outer corner: it is above .88 from the middle of the lid on, and only the inner half was painted.
- Fine lines have a limit: `d = 620*w*(1-exp(-d/(620*w)))` (w = width in mm, d in micrometres). A line deeper than about half its width is an ink line in side light, not skin.
- `wrinkles.amount` x1.55 at 1 (was 2.4): age draws its own lines, and many presets add .45 to 1 on top.
- AGE_SHAPE in hm/character.py: folds beside the mouth, jowls, hollow cheeks, temples, double chin and neck are 15 to 45 % smaller; before, 65 and more was a caricature in side light. The corners of the mouth at
  rest were .6 to 1 mm lower than in the scans, which reads as "sad" on every neutral face.
- `sculpt.ease_roll` (after `calm_lids` in hm/character.py): turning the scanned lids to rest pushes the skin below them together; a shelf with a sharp edge ran round every young eye and drew a white half ring in light
  from above. It fades with age and with `under_eyes.bags` / `under_eyes.trough`.
- Skin is moist only within 5 mm of the lashes; below that it is less shiny than the cheek (hm/skin/paint.py).
- Eye colours: `ODDS` in hm/eyes/colour.py: dark brown and near black are what one sees in African and East Asian people; brown, chestnut and light brown together 17 % and 12 %. Dark irises were orange in light (`_warm`).
- Teeth `SHADE`: front Lab 78.8 / 1.5 / 10.2; 75.5 / 1.1 / 13.0 came out olive in film light.
- `_flat_tongue()` in hm/model.py: `jawOpen` lowers the back of the tongue by up to 13 mm, `tongueOut` adds a third of it; it stood in the open mouth like a ball.
- hm/blender/builder.py, `lights("studio")`: one small weak light under the camera, or dark eyes are black holes without a glint.
- Lips: the pale rim takes little blue (`lb -= .06`, it was a yellow line), its border is 1.5 to 2.4 mm soft, less blood for men and old people, lines of the lips .86 of the depth.
- Lips of old people keep more of their body (`AGE_SHAPE` lips.fullness -.55, lips.edge -.45, lips.roll -.06): at 65 the lower lip vanished in every smile.
- Lash line at level 1 (`ROOTS[1]` = .26, .78) in a neutral dark, wet rim of the lids in pale pink: hair-coloured they were a golden rubber band.
- Lipstick is a film: thinner in the middle, darker at edge and seam, uneven by 8 %.
- Moles are round and soft (rough .04), freckles brown also on tanned skin (cap .062 + .085 dark), fewer strong ones and less in heaps.
- Scalp with less blood (`HEAD["scalp"]` .90, .60) and at least .34 shade under long hair: the parting glowed orange at level 1.
