# Notes: face hair (hm/hair/facial.py facial_styles.py facecards.py masks.py)

* `facial.py`: strands for tier 1. `brows` (kinds: strong hairs, fine ones, single ones outside; density, heading and length vary along the brow),
  `lashes` (`_lash_curves`; a heavy lid pushes them lower and flatter, see `give`), `beard` (`beard_length` = length and density of every root,
  `growth` = how a beard thins out by itself, `loose` 0..1 mixes it with the drawn outline, `kinky` = tight curls), `fuzz` (60k hairs).
* Colour: `_single` deepens a hair that stands alone on skin (it lets light through and looks orange otherwise). Cards: `facecards.tones` (`_umber`, factors measured
  against tier 1). White hairs that lie alone on skin are a strand set of their own (`brows_white`, `beard_white`) with an opaque material.
* `facecards.py`: tiers 2-3 `tufts` = small cards with 1 to 8 hairs each, 6 / 3 pieces long, few drawn pictures shared by many cards; brows = flat layer +
  tufts on top (both brows share one picture unless a slit or a unibrow makes them different). Tier 4: `lash_strips` and a flat brow.
* `masks.py`: density maps for the skin painter, same `growth`.
* Look: scratch hairface/lab.py keeps skin+eyes+mouth as pickle and renders new hair on it (eye, brow, mouth, cheek from 10 cm).
* Lens: at f/18 lashes in front of the iris blur away. Eye close-ups need about f/40 (`fstop` of the shot), or focus on the lashes.

* `_lid_bind`: game meshes only know sums of vertex movements, so each lash card is a mix of lid points solved to give the true turn of the lid for
  blinking (0.5 and 1), squinting, wide eyes and looking down. `facekernels.coils` = tight curls.
* Test: tests/test_hairface.py (26 s on a quiet computer).

## Status (Dec 23, 18:00)
- [x] tier 1 lashes, brows, stubble, beards (28 styles on a sheet), tight curls, white hairs, fuzz 60k; [x] cards tiers 2-4; [x] blink at tiers 1-4
- [ ] white full beards at tier 2 are greyer and denser than at tier 1 (white of the atlas is limited in atlas._paint)
- [ ] single lashes at tier 2 have thick blunt roots on the inner lower lid

## Fourth round, Dec 24 morning
- White hairs of stubble and brows at tier 1 come in three greys with their own thickness and thin tips (`facial._add`: `_white`, `_white_b`, `_white_c`). In one white they were grains of rice.
- `beard_tones`: the share of white hairs is taken to the power 1.3, because on skin a white hair is seen three times as well as a dark one; at most 74 per cent in stubble, or it is flour.
  Stubble of blond men is darker than their hair, or nobody sees it.
- No hair grows on a brow scar (`brows`, control `scar.brow`): the gap is what one sees of it, the line is the one of `skin/marks.py`.
- Moustaches worn alone have `cover` 1.3 to 1.5 (about 100 hairs a square centimetre), the pencil moustache takes every follicle of its line.
- Grey brows are a warm grey, near-white beards neutral: a cold grey beside pink or brown skin looks green (`facecards.py`, sigma of `beard` and `brows`).
- Peach fuzz on dark skin was orange dashes: `add_strands` gives it the darkness of the skin (`deep`), 30 % thinner.
- Lashes at level 1: roots further out on the lid edge (2.22 + .36 row), tapered from .52, black on everybody but fair people (1.9 to 3.6 of the pigment), 10 % more of them. Natural ones are 7 % shorter than with mascara.
- Brows of women lie down sooner (table by sex), clumping .36, `comb` x .35 when the style is automatic; blond brows are taupe, not ginger. `bushy` is calmer.
- Full beards (12 mm and longer) are 40 to 60 % denser; automatic beards of men with little growth stay short: long single wires over bare lips looked like a goat.
