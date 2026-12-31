# Wardrobe: garments, accessories and complete looks

**What exists**
- `data/outfit/items/<id>/` one folder per garment (item.json, mesh.npz, colour/normal/ao/mask/alpha pictures, thumb.jpg).
- `data/outfit/looks/*.json` complete outfits (everyday, occasions, jobs, sport, worlds). Tag `everyday` dresses the random characters. A look with a missing item is left out, so item names must exist.
- `tools/outfit_import.py` brings in the free MakeHuman community clothes (CC0/CC-BY) from ROOT/_sources with `tools/wardrobe.json`; `tools/outfit_shoes.py` models shoes; `tools/outfit_things.py` builds the accessories of `outfit_jewellery.py`, `outfit_headwear.py`, `outfit_gear.py`, `outfit_armour.py` with the kit in `outfit_model.py`, `outfit_kit.py`.

**How to run** (python = .venv/Scripts/python.exe, `NUMBA_NUM_THREADS=3`)
- `tools/outfit_things.py [ids|slot:head|new] [--look out.jpg --views main,back --cols 8 --size 190x190 --who man] [--only-look]` builds accessories
- `tools/outfit_thumbs.py` makes the missing thumb.jpg; `--sheet out.jpg ids`, `--looks out.jpg ids [--back]` make contact sheets without Blender
- `python -P -E tools/outfit_import.py ROOT/_sources [--new] [--part 0/3] [ids]`; `--sources` rewrites data/outfit/SOURCES.json
- `tests/test_outfit.py` (1 minute), `tests/test_outfit.py all 0/2` audits every garment

**Format notes**
- item.json: `slot` gives the layer (`hm.outfit.library.SLOTS`), `moves` cloth | rigid | parts, `stiff` = names of regions that never bend (buckles, pouches), `opacity` of clear parts goes to alpha.png.
- Dressing (`hm/outfit/fit.py`): carry over, settle on the skin, press soft lower layers flat, settle on them, last round against the skin, hide what nobody sees. Rims of a lower garment are never walls.
- A new look: add it to a file in `data/outfit/looks`, colours as "#rrggbb", `{"item": id, "color": …, "fabric": …, "pattern": …, "tuck": true}`.

**State**
- All ids of the brief exist: 4 hero and 4 sci-fi suits (layer 12, so boots go over the legs), wetsuit, catsuit, racing suit, hijab, headscarf, durag, all gloves and socks. Looks in 8 files, `suits_and_seasons.json` is the newest.
- Taken out (rough or replaced): gown_elven, mask_surgical, cap_swim, bow_tie. `tools/outfit_clean.py` paints over logos (umbrella added), `tools/outfit_tiers.py` also reduces tier 1 above 95,000 triangles.
- Audit limits (tests/test_outfit.py): straps, chains and beads are not checked for even cloth; painted imports may be stretched up to 75 % because their pattern is in the picture.

**Wanted from hm/outfit (integrator)**
1. `fit.carry`: the ref bodies have no single toes, the character has. Shoes, socks and tights copy the relief of the toes. Before `X = ...`:
   `if item.slot in ("shoes", "socks", "legwear") and item.moves != "rigid": V = item.ref + even_feet(V - item.ref)`

       def even_feet(D):
           """Shoes and socks bridge the toes: the shape of a foot reaches them without the relief of single toes."""
           F, ids = skin()
           low = ids[model.base().V[ids][:, 1] < .11]
           A, X = smoother(len(D), F)[low], np.array(D, np.float64)
           for _ in range(60):
               X[low] = .4 * X[low] + .6 * (A @ X)
           return X

2. `outfit.add`: regions with "glow" (light strips of suits). After `tex = ...`:

       glow = [i for i, r in enumerate(it.regions) if r.get("glow")]
       light = {}
       if glow:
           img = maps["base_color"]
           on = np.isin(paint.sheet(it, img.shape[0]).region, glow)[..., None]
           tex["emission"] = scene.add_texture(f"{name}_emission", np.where(on, img[..., :3], 0).astype(np.uint8), "srgb")
           light = {"emission_color": (1.0, 1.0, 1.0), "emission_strength": max(float(it.regions[i]["glow"]) for i in glow)}

   and add `| light` to the params of every material of the garment.

**Light versions (tiers 3 and 4)**: `python tools/outfit_light.py <id> [--check|--dry]` makes them. Its judge `Eye` compares pictures from 16 sides (outline, shading,
colour, depth) with the full garment; candidates are with and without the inside of thick things, whole seams or none, and rows of beads for chains. When a person is dressed,
`hm/outfit/coarse.py` lays the light versions on each other again: `lift` raises cloth over the light version of what lies below, `tuck` takes away what is covered and lets the
rest give way. `tests/test_tiers.py layers` counts how much of a person shows the wrong garment (`mixed_up`).
helmet_army_net was made by hand (its net, piece 0, left out): do not rebuild it with the tool. Most glasses, watch_steel, necklace_goth, hat_straw_wide and wings_fairy use
their tier 3 at tier 4 too (with less the frames bend, the hat band and the veins of the wings fall to shreds); `outfit_light.py --all` on them would undo that.

**Cloth of one garment over itself** (lapels, sashes, linings), all in `hm/outfit/coarse.py`, found once per garment on the body it was made on: `folds` = what lies under the
garment's own cloth and how deep, `sides` / `sheets` = which points belong to the inside. After something has pressed on a garment `in_order` pulls the lower cloth back under the
upper; at tiers 2-4 `fold_in` sinks it by FOLDS and `over_lining` lifts the outside over the lining. `tuck(..., never=)` drops faces that nobody sees in the full version.
- `fit.through`: what stands out through a cape or a plate is hidden together with the covered cloth around it (`plate`: judged from the nearest place of the cape). Creases of a
  shirt that stand through a jacket are hidden in `fit.cover` (`spot`). Armour never bends under a cape, a boot gives way under a greave.
- `fit.folded`: lapels and lying collars whose outside faces the body. `fit._buttons` hides a button with cloth straight in front of it.
- `crisp` in `hm/outfit/__init__.py`: at tiers 2-4 both sides of a thin edge get their own points; shared normals there made black dashes along lapels.
- Capes: cape_red, cape_travel and cape_fur are made by `python tools/outfit_capes.py [ids] [--light]` now: cloth and lining are whole columns and rows of one net at every tier and share the points of the rim, so no
  lining looks out and the hem is a smooth line. `tools/outfit_linings.py` is not needed for them any more. The lining lies .0012 (tier 3) and .003 m (tier 4) under the cloth (`coarse.stack`).
- jacket_dinner: the white cloth under its black collar is painted black, jacket_paramedic: the tapes are painted anew as straight bands (picture and mask).
- A look may set `"layer"` of a piece (santa's belt lies over the coat).
- Base underwear under trousers with legs is hidden as a whole (`gone` in `fit.cover`), decided before the skin is hidden: no rim above a low waistband, no hole either. Under skirts and
  short shorts it stays, but `fit.low_rise` pushes its waistband (and that of tights) under the waistband of the skirt: over a bare midriff it looked out.

**Open coats, missing garments, light versions (24 December)**
- `coat_frock` (tools/sew/recipes/coats.py, `_frock`) is the long coat that hangs open: skirts to the knee, turned-back cuffs, pocket flaps, metal buttons. color = coat, color2 = lapels and
  cuffs, color3 = buttons. Redcoat, continental soldier, pirate captain, highwayman, ringmaster and the hunters wear it. `long_coat` is the closed one down to the ankle: plague doctor, monks of
  horror, nobody else. After every new make of it: `python tools/outfit_holes.py coat_frock --cuffs`
  (the sleeve ends 9 mm inside the rim of the turned-back cuff at tiers 2 to 4, else its long triangles come through as red teeth), and tier 1 down to 85,000 triangles with `outfit_tiers.lighter`.
- tools/sew/recipes/requests.py: raincoat, nightgown, cassock, gown_judge. tools/outfit_extras.py: hat_ushanka, mask_sack, glasses_monocle, braces (slot belt, layer 36: over the shirt, under a jacket).
  Mary Janes (flat and platform) are own work now (tools/outfit_shoe_styles.py, `_maryjane`); the imported one was a crumpled lump at tiers 3 and 4.
- `tools/outfit_relief.py ids|slot:armor`: relief pictures normal3 / normal4 for things that are not sewn, taken from the full mesh. They are made for normals that are split where a thin edge
  turns over, item.json says `"crisp": true`, and `_mesh` then splits them the same way. Make them again whenever tier 3 or 4 of such an item changes (outfit_light, outfit_tiers, outfit_seams).
- `tools/outfit_seams.py [ids] [--check]`: imported pictures are cut into many pieces; triangles of the light versions that ran from one piece into another showed the wrong spot (bright triangles
  on a dark helmet, blotches on skirt_full_long). They get the right piece or one single spot of it. Run it after every new light version of an imported garment.
- `coarse.under`: a light triangle is only dropped as covered when all of its area is, not just its corners (one under the flap of a pocket, one under the button placket: there was a hole between
  them in the raincoat, the jumpsuit and other sewn garments with pockets). `tools/outfit_holes.py [ids] --check` looks for holes that are in the light versions themselves.
- `tools/outfit_flat.py helmet_nasal`: its picture was useless (pieces of a few pixels, the true reason for the bright triangles); it has plain regions (steel, trim) and a new layout now.
  bandana_mask and veil_black also use next to nothing of their picture, they are of one colour.
- A garment with `"plain_when_dyed"` loses its whole print when one plain colour is asked for (`paint._unprinted`, style `plain`): only the broad light and dark of the photograph stays. Before, the
  flowers of skirt_full_long stayed as blotches. outfit_clean.py knows `"white"`: white strips of lining in a picture take the colour beside them (skirt_tiered).
- The plates are made of `polished_metal` (#868a91), the fabric `steel` is rougher and clouded and made whole suits of armour look like marble.
- `tools/outfit_soften.py`: takes points out of a shape (the two on the cups of top_bodice), a table of places. `tools/outfit_tiers.py --small`: numbers of their own for ties, chains and other small things.
- An extra (`outfit.extra`) that the outfit wears already is dropped (two bow ties on a tuxedo).

- **Fur**: `hm/outfit/pile.py` lays tufts on small cards over every region whose cloth is of the kind "fur" (fur_short, fur_long, quilted_fur) at tiers 2 to 4; tier 1 has hairs (fuzz.py). `Mesh.rides` ties them to the cloth
  below, so hm/drape.py takes them along. `scene(..., ("outfit",), {"pile": False})` leaves them out.
- **Legs in long skirts**: `fit.in_skirts` takes away legs, stockings, trousers and shoes inside a skirt that ends below the middle of the shin and is closed all round (tiers 2 to 4, standing and walking; not when the person sits: `drape.lowered`).
  Every renderer and export gets the body without them. The last hand's breadth above the hem stays.
- **Beads and chains** at tiers 3 and 4: `library.Item._beads`: eight triangles for every bead, all with the colour of the face that looks outwards; what is too many is joined in little boxes, never along the string.
- `coarse.whole`: pearls, links and stones move as whole pieces when a light version is lifted over the clothes; point by point they became long white shards. `coarse.lift` leaves out samples whose nearest spot is an
  edge (|height| < .7 distance) when no rim is given: a pleated skirt was pushed away from the leg holes of the briefs and crumpled in its middle at tier 2.
- item.json: `hides: "fingers"` (mittens: nothing of the hand is drawn), `fit` (default looseness, racing_suit .7), `with: {"one_piece": id}` (a tutu that is asked for by name brings its leotard),
  `stiff: [regions]` + `layer` of the tutu (its layers keep their shape and lie over the leotard).
- `drape.SLIP`: cloth caught between body and seat slips a tenth of its way, or its threads stretch by 70 % (tests/test_flesh.py test_falling).
- Tier 5: an apron (open behind) is one panel in front of both legs (hm/stylized/wardrobe.py `skirt`).
- New pieces in tools/outfit_extras.py: hat_mortarboard, hat_jester, tutu, cap_flat (low and wide, replaced the round imported one), mob_cap, hairband; skates_figure in tools/outfit_shoe_styles.py; gi_jacket and jersey_basketball in tools/sew/recipes/requests.py.

- **Heraldry**: `tabard` (tools/sew/recipes/tabard.py: open sides, belt, layer 61 = over armour, sword belts are 63). Coats of arms are chest prints in `prints.py` (`arms_*`, `cross*`, words in `EMBLEMS`); item.json `arms: metres` prints them in front and behind.
  Patterns `half_half` (halved) and `quartered` take color2; `parting` in item.json is the height of the cross line.
- **On the hair**: item.json `hair: "on"` (hair_flower, hair_ribbon): the thing does not press the hair down, it is laid on it (hm/hair/extras.py `laid_on`, `seat`); `tie: true` moves a bow to the ribbon of a ponytail.
- **Goggles**: `goggles_flying`, `goggles_flying_black` on the eyes; `goggles_forehead` has layer 69 and `over_hat: true`: with a hat on it lies on the crown (`fit.over_hat`).
- tools/outfit_finery.py: goggles, flowers, bow, armbands. tools/outfit_samurai.py: armour_samurai, kabuto, belt_katana (`row()` = a row of plates with its cords).
- tools/sew/recipes/sport.py: vest_hivis (bands are patches cut to the panel), skirt_skater (flare above 2 crumples in the solver: contacts run to their limit). recipes/antique.py: chiton_long, tunic_antique, toga.
  The toga's big cloth is not simulated (gathered on one shoulder it fell to pieces): `_sweep` lays it over the sewn tunic with its folds along the rows.
- After new items: `tools/outfit_import.py --sources` (credits of all items), `tools/outfit_thumbs.py`; an armour of many plates also needs `outfit_tiers.lighter` (tier 1 to 85,000) and `tools/outfit_relief.py`.
- `AO_SOFT` in tools/sew/item.py: the fit fills the groove a long skirt has between the legs, but its baked shade stayed as a black line; deep pleats (chiton_long) get a softer shade.

**Next**: more folds in the hijab when worn, better umbrella pose, a bonnet, fur trim on the hood of the parka.

## Light tiers, linings and seams (Dec 24, noon)
- **Plates (tools/outfit_nets.py, `nets=True` in tools/outfit_model.py `build`)**: armor_plate, armor_cuirass, armor_leather, armour_samurai and kabuto get all tiers from whole rows and columns of the nets they were
  modelled from. Dropping points anywhere turned their thin curved plates into shards. New armours: `BIG` in tools/outfit_armour.py, `SAM` in tools/outfit_samurai.py. Never run tools/outfit_light.py on these five.
- **No `see_through` on armour**: with it nothing under a plate was left out, so leggings came through greaves.
- **One diagonal for both sheets (tools/outfit_diagonals.py)**: a square whose corners do not lie in one plane has two shapes. The lining is the outside turned over, so it was split along the other diagonal and stood in
  front of the cloth as whole dark squares. Run it on every new cape, cloak and armour after its last build step. It is safe to run twice.
- **Capes are laid twice (hm/outfit/fit.py `hung`, `line`, `one_way`)**: with the arms out like everything else, and once more in the pose people stand in, because elbows and shoulder plates only come through there. After
  that the lining is put behind its finished cloth point for point (`fit._lined`; only cape_red, cape_fur and cape_travel have a lining of their own cloth).
- **tools/outfit_seams.py `--across`** puts light triangles that run over a seam of the picture on one side of it. The older comparison by colour takes the lining of a cape or the next link of a chain for the front: it did
  harm to 46 garments in one run, so never run it over the whole wardrobe.
- Do not try to part melted sheets of thin straps by moving corners to the other sheet: it opens three to four times as many gaps as it closes. The place to cure it is `melt()` in `rough()` of tools/outfit_kit.py.
- **Faces without paint**: twelve garments had faces that lie nowhere in their picture and came out black (nose ring, tail_devil, glasses_classic ...). `Item.bare` finds them, `Item.room` in hm/outfit/library.py lends them the
  place of the nearest painted face; tests/test_wardrobe.py `test_every_face_is_painted`.

## Things for the hands (Dec 24, noon)
- Slots `held` (right) and `held_left`; an item with `"hand"` in its item.json can be worn in both (`Item.other_hand`). hm/outfit/hold.py closes the fingers and thumb round it, `hold.grip` keeps them closed in every clip and
  calms the arm that carries something in walking, standing and talking clips. Exports hang the thing on the bone of the hand.
- hm/hands.py `take()` runs before everything else in a sentence, takes the things in the hands out of it and hands the rest on. A sentence about hands that goes wrong: look there, table THINGS.

## Wide sleeves, loose ends, aprons and cloth by name (Dec 24, evening)
- **Wide sleeves (hm/outfit/sleeves.py)**: `WIDE` lists the garments whose sleeves are a bag or a trumpet. They are made on somebody with the arms out; turned by the bones alone they stand off like wings. `hang` lets them fall
  from the lower side of the arm in every picture (Scene.posed), `rest` gives files for games the shape that hangs right on somebody who stands. `fit.on_arm` finds the cloth that must follow the arm alone (its nearest skin is the
  hip while the arms are out). A new garment with wide sleeves needs its id in `WIDE`, nothing else. A bracelet or a watch goes under such a sleeve (hm/outfit/wear.py, layer 28).
- **Loose ends (hm/outfit/strings.py)**: ends of sashes, ropes and ribbons follow the cloth behind them bit by bit, knots and tassels along with them. A piece counts as a loose end when it is longer than .14 m, narrower than
  .076 m, stands at least 4 mm off, and 70 % of it lies within 8 cm of the garment's own cloth. Without the last rule the bow at the BACK of an apron was tied to the front and went through the wearer in long grey spikes.
- **Over a wide skirt (`fit.over_skirt`)**: `settle` looks 3 cm far, a crinoline stands 20 cm off the legs. Everything worn over a skirt (apron, cardigan, open coat) is first taken outwards by a map of side and height, so folds
  and bows keep their shape; sleeves are left out (`_arm_share`). `fit.showing` is the wall a garment makes for what is worn over it: without the tail that is tucked in and without folds that face the body.
- **Jewellery (`fit.LIES_ON`)** lies on cloth and never presses it.
- **`"gives_way"` in item.json** takes a slot OR the id of another garment: `{"armor": ["sash"], "belt_leather_black": ["rope"]}` leaves those regions out when the other thing is worn.
- **Light versions of layered pieces (`coarse.riders`, `coarse.on_top`)**: bands, belts, pockets and bows come out of the cloth they lie on at tiers 3 and 4, buttons and buckles move as one (`_stiff`).
  tools/outfit_ropes.py (ropes: two thirds of a robe's triangles went into three strands; now a tube with the twist in the relief), tools/outfit_tiers.py `--suits` (shirt and lapels of suits), tools/outfit_panels.py (sci-fi boots).
  tests/test_sew.py `test_items` holds every sewn garment to 90,000 / 20,400 / 4,700 / 2,400 triangles.
- **Cloth by name**: every fabric of data/fabrics can be asked for in words (`lexicon.MATERIALS`), with the colour one has in mind when only the cloth is named (`CLOTH_HUE`: snakeskin is brown, blackened steel black) and dresses in the
  cut that cloth is worn in (`DRESS_IN`, `DRESS_SHINY`). A garment is only called "of leather" by its main region (`registry.index` "fabrics"), not by its trim: before, "steel armor" gave a leather one with steel buckles.
- **Lining (`wear._lined`, `paint.lining`)**: lace, tulle, chiffon or mesh chosen through `x.fabric` for a dress, a skirt, trousers or a blouse lies on a lining of its own colour (deeper; under black lace a little lighter, or its flowers
  would be lost), so nobody stands there in underwear. `outfit.lining = off`, or the words "sheer" and "see-through", leave it out. Garments that are made of open cloth (veil, fishnet tights) never have one.
- `tools/outfit_wanted.py`: pieces of our own that the looks lacked (helmet_galea, hat_nemes, gloves_boxing, backpack_space, hat_bearskin, hat_shako, hat_skullcap, helmet_brodie, helmet_pilot, tank_scuba, mask_diving, fins_diving). Built like the others: `tools/outfit_things.py ids`.
- `tools/outfit_inside.py ids [--check]`: takes away faces of a rigid head piece that lie inside the head and lays crossing points on the skin (helmet_skull: 7.4 % to 0).
  After every new or newly simplified shoe, hat, mask or bag: `tools/outfit_inside.py ids --lining --fine --turn` (lining that comes through the outer side at levels 3 and 4), then `--colours` (coarse faces that wear the colour of another part, such as the light
  lining on black pumps, get the picture of what the finest level shows there). `--check` only counts. Not for armour_samurai, armor_*, printed cloth and cloaks.
- `tools/outfit_share.py ids`: level 4 for things made of many loose parts (pistol, rifle, glasses, space pack): the simplifier folded their big plain boxes away first and left splinters.
- `Item._string` in hm/outfit/library.py: at levels 3 and 4 a fine chain becomes one closed string; loose links fell apart into triangles.
- tools/sew/recipes/dresses.py: sheaths and dresses (`dress()`, `halter()`, `fringe()`, `tier()`, `_beads()`); bodices of `two_piece()` end INSIDE the waistband (halter length .388) and get a band `_seam` over the join, or the skin shows there at
  tiers 3 and 4. evening.py: the tailcoat; `duo.mirrored()` makes both lapels alike after the drape. jackets.py: vest_puffer (`families.sweat()` works without sleeves).
- Fabrics `fringe` and `fringe_suede` (tools/fabric_made.py) have gaps; `sequins`: every sequin has its own tilt. `satin` carries lustre .55 on purpose: at tiers 2 to 4 its picture says metal .55, so that engines give coloured highlights
  instead of white ones (white ones look like latex).
- `coarse.unfold()` (tiers 3 and 4, garments with "shell"): narrow folds are laid flat where a face looks against its own corner normals. `fit._pits()`: skin of an armpit with covered skin all round it is taken away. The shade picture of a garment is
  never darker than .34.
