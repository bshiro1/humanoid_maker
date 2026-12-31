# Fantasy and sci-fi beings (hm/fantasy)

A race only sets defaults. hm/registry.py resolve() calls races.settle() at its end; values somebody set himself always win, and changing the race
takes the old one back. Our own saved files are taken as they are. `races.person(spec)` gives a Character of a race for tests.

What makes a being believable (learned in three rounds): colours a living thing can have, eyes with natural irises and visible whites, pores and folds
that stay, forms at a third to a half of what is possible, nothing glows by itself. Judge at tier 1 in Blender at 25 degrees, the face filling the picture.

Head of a bull: `fantasy.bull_face` (beasts.py `_bull`), a table made by rule from the wolf's: everything that travels forward on the wolf travels forward and down here, twice as broad, nostrils at the corners. Goes with `fantasy.beast_nose` 1.0
and no muzzle or snout. Fur cards at tier 4 are lit like the coat below them (material "feather"), as hair they looked like black shreds.

## Files
* races.py    the table: {control: value}, tuples = several looks, the face seed picks. `f`, `m`, `any`, `one` (whole sets), `one_f`, `one_m`. `_WILD_BROWS`: brow style "coarse" for heavy ridges.
              WOMEN: what women of each people get on top (figure `_HER`, face `_SHE`). Without it they are the men with long hair. Every woman is already softened by hm/traits.py; keep these small.
* sculpt.py   the forms fantasy.* on the base mesh. form(name, woman) blends the man's face of a people with the woman's (sculpt.WOMEN: *_face_f in legends, folk, creature). folk.py (dwarf, halfling, gnome, giant), legends.py (elves, angel, fairy; `fantasy.bloom` = petal and leaf tints), creature.py (orc,
  demon, noses, lips, folds, tusk lips), beasts.py (wolf, fox, cat), water.py (merfolk, fins), undead.py + decay.py: movements in centimetres, bent through the average face by creature._bend.
* wraps.py    bandages of a mummy (fantasy.skin = bandages): strips are lines of height + n * width * angle / full circle, n whole, so they close behind the body.
* skin.py + kernels.py + leather.py   scales, stone, bark, rot, hide; coat patterns; seams. Painted into the finished pictures of skin_head and skin_body.
* heads.py    heads of bear, rabbit, horse, pig, rhino, goat, sheep, deer, mouse, ape, bird: a dozen numbers each (how far the nose travels, bridge, width, chin, skull,
  side of the eyes); table() makes the pairs for beasts.bend() from the wolf's table. A new head = one row in HEADS + its name in sculpt.HEADS + a control `<kind>_face` in
  params/fantasy.py + ears in parts.EARS + a row in fur.KINDS and fur.MASKS + a row in hm/animals.py. Look at the bare form first, a second per head:
  sculpt.field("bear_face") on model.base().V.
* beak.py     two horn sheaths over the jaws of bird_face (raven, eagle, owl, parrot, songbird, heron, duck); the lower one follows the chin when the mouth opens.
* plumage.py  feathers of bird people: rows of rounded feathers with shaft and barbs over the whole head and body (contour, hackle, soft), small round beak and eyes, long at neck and
  shoulders, every feather a tone of its own (LOOKS per beak.style: rims, streaks, bars, gloss, how unlike two neighbours are). fur.py asks it for undercoat, picture and cards. Bristles hide the seam of the beak.
  Darts and stamping are small numba kernels of their own. fantasy.markings does nothing on birds.
* hooves.py   hooves.style single or split: field() draws the foot in to a pastern (form of the body), apply() sets the hooves there, fur.lengths/_length let the hair hang over them. With a real shoe as
  shoes.item there are feet again. The knee and the ankle stay those of a person: bent-back legs would need another skeleton. The garment faun_legs brings hooves of its own.
* manyeyes.py fantasy.extra_eyes: two, four or six small black domes on the forehead with a dark fold in the skin round each (spider people). No lids, no gaze.
* ../stylized/markings.py  tier 5: stripes, spots, patches, face marks, lion's mane and crest of horses, painted or built for a figure of 2,400 triangles.
* creature.padded(v) says whether the nose has a leather pad; horses, goats, sheep, pigs, rhinos, apes and birds have none.
* fur.py      real hairs at tier 1, cards at tiers 2 to 4 (8200, 2350, 475 locks; at tier 4 at most 42 mm long, else they stand off like spines). `fur.ruff` above .6 on a cat = lion's mane.
* wings.py    grown_wings.*: feathers one by one, or clear insect wings. The feather picture: 8 flight feathers (upper half), 14 coverts, quill, down. Its relief must stay tiny (.002 cm):
  more looks like plaster. Shader k_feather: silky (anisotropic) and translucent, twice as much in the upper half of the picture.
* parts.py + paint.py   horns, beast ears, tails (with chains for engines), crests, antennas, halos, eye housing, tusks. One shared picture. `animal_ears.size` below 0 makes cat ears round.
* machines.py + kit.py   robots built whole (cyber.body = worker, scout, veteran; cyber.wear), machine arms and legs (arms_and_legs, attach), android opening (works). machines.finish runs after
  outfit and hair: a robot keeps only bones and clothes. Every plate hangs on one bone, only cables bend; the jaw is a stiff jawOpen morph. panels.py: face plates (face_plate.style).
  Repeating pictures need params tile=1. b.faces_of() returns face ids.
* hm/stylized/beings.py   tier 5. parts(): the tier 4 parts reduced to flat planes, a new people with horns, tail or wings needs no extra code. machine(): robots and machine limbs out of the
  pieces machines.build makes at tier 4, one shape per bone and colour; below 1000 triangles closed hulls and an eye band. face(): pale muzzle and dark nose of beasts, called by facepaint.face.
* tools/build_fantasy.py -> data/fantasy/plates.npz: where scales and tufts sit (*_earless for heads whose ears are drawn in). Half a minute, needs nothing from outside.
* perlin is wrapped in kernels.py on purpose: hm.noise.perlin is inlined and makes numba compile for minutes.

## Words
* Beings that are no people (golem, mummy, gargoyle, minotaur, yeti, treant, oni ...): `_BEINGS` in hm/lexicon.py, built from a people or from single controls. "note" says what is missing (hooves, bare bones) and reaches
  whoever asked. "none" and 0 in a row count too (a rabbit girl has no cat's tail). "winged", "horned", "scaly", "furry" are in SKIN. Their colour is skin.color, not fantasy.skin_color: rims of lids and lips take it too. Usual sex: MAN_SHARE in hm/roles.py. Looks stone_wrap, tomb_linen, wastes_bare leave the surface in sight.

## Traps
* Skull ridge: a head that is pulled forward (beasts.bend) leaves a hard line where the pull ends. `dome` in heads.py irons crown and temples in one sweep, `thin` takes away the human lips (pig, rhino).
* fantasy.skin_area = legs or limbs with fur: skin.cover masks the picture, kd["only"] (fur.lengths) masks hairs and locks, the pads of hands and feet are painted only for a whole coat, and a part may
  have no hair at all (fur.coat then returns empty arrays). Satyr and faun are made that way (hm/animals.py _FAUN), not with the garment faun_legs, which has paws.
* A being without a coat has no colours in fur.shades (they are those of a wolf): take skin.colours(ch, "none"). That is why ears and lips of pig and rhino were brown.
* rows() in hm/animals.py: a species that is a people of races.py (demon) must stay in the row, only species of the lexicon are filled in.
* A coat follows the flow of human body hair (hair/facial._body_space), but not on the trunk: there human hair turns upwards on belly and collar, which left a bare dark band
  across the chest; fur.coat lets it lie downwards. Birds: plumage.MANY says how many feathers and of how many faces, 24,000 of 3 x 3 at tier 1; more than that breaks the budget of 900,000 triangles for an owl (873,000 with clothes).
* races.settle keeps one head: a fox person that is given the head of a goat loses the jaws of the fox.
* Fur cards have the material kind "feather" at every tier: as "hair_cards" the quick renderer drew them nearly black with jagged edges.
* Animal people wear no hat of their own accord (hat.item "none" in animals.rows); one that is asked for sits on the skull, ears and horns go through it.
* There is no elephant: a trunk needs bones of its own. The words are left out, a report says "Not understood".
* Separate toes take their colours from the foot before it had fur or scales: fantasy/__init__._toes() paints them again.
* Drained skin keeps warm blood in nose, ears and lids, and oil only on nose, lower lip and brow, or it looks like metal paint. Keep gnome eyelids.outer_hood negative.
* Triangles of a whole being without clothes and hair above a human: tier 2 60,000, tier 3 20,000, tier 4 6,000, tier 5 600. Robots replace the person: about 390k / 115k / 19k / 8.7k / 1.9k.
* Tests: tests/test_fantasy.py [words].

## Bones and snakes (Dec 24, noon)
* People "skeleton" (hm/fantasy/bones.py, data/fantasy/skeleton.npz, tools/build_skeleton.py): the control `fantasy.bones` takes away skin, eyes, hair and nails and puts bones on the same joints, so clothes, clips and
  exports work as for everybody. hm/facts.py tells about bones instead of skin.
* `fantasy.snakes` (hm/fantasy/snakes.py): living snakes for a medusa, fixed to the bone of the head: they do not swing and do not know the clothes under them. Bald hair goes with them.
* Claws have no pale tip any more (`horn()` in hm/nails/extras.py).

## Grown over, half a skull (Dec 24, evening)
* `hm/fantasy/growth.py`: a last layer over the whole skin, `fantasy.growth` = moss, lichen, frost, slime or mud, `fantasy.growth_amount` 0..1 (default .55), `fantasy.growth_color` (empty = natural). It lies where it would in nature: moss on
  shoulders, crown and in the joints, frost on edges, slime runs down, mud on the lower half. Works on every skin (stone, bark, scales, plain skin), levels 1 to 4. `marks.mud` on skin that has scales, stone or bark is laid by the same code.
* `hm/fantasy/halfskull.py`: `fantasy.skull_side` = left or right: that half of the face is bare bone with teeth, a torn dried edge and an empty eye socket (with a light in it if `eyes.glow` > 0). Levels 1 to 4; at level 5 it is not shown.
* Words: `PHRASES_BEINGS` in hm/animals.py ("overgrown with moss", "covered in slime", "half of his face a skull"), used by hm/parts.py.
* Level 5: birds' beaks are built in few planes (`hm/stylized/beings.py`, `beak()`), lions have a mane of pointed locks (`hm/stylized/markings.py`, `mane()`).
* "a grey alien" has a row of its own in hm/animals.py (`_MORE`); without the word an alien is one of three kinds. Beings of a stuff ("a woman of ice", "a man of stone", "a living shadow"): `_OF_STUFF`, `_SHADOW`; a shadow is a matt black body
  with a faint light in the eyes, the smoke comes from the game (the answer says so).
* `panels.stray_locks()` takes away a single lock that hangs free beside the head (long locs over the ear of a troll), levels 2 to 4. `fur._clear()`: hanging manes lie on the head instead of cutting through it; at level 4 the locks of a
  lion go to the mane first. `snakes.py`: a snake leaves the face to one side as a whole. Level 5: `_eye_x()` in hm/stylized/markings.py is where the eyes are (`face.E` is the point between them); `GROWN` = moss, frost, slime, mud there.
* Tests: tests/test_growth.py.
