# Nails, hands and feet: builder's notes (2026-12-23, evening)

Module: hm/nails/, hm/params/nails.py, hm/blender/mat_nails.py, data/nails/, data/base/toes.npz, tools/build_nails.py, tools/nails_fit/, tests/test_nails.py

## What exists
* `skin_delta` (Character._shape adds it): knuckles, tendons, nail beds, toes; "old" in toes.npz = hollows between tendons, thick joints, scaled by age.
* `plate.py` twenty nail plates (one affine map per nail), `polish.py` natural nail, lacquer, art, `extras.py` claws, stones, `relief.py` skin round the nail.
* `feet.py` real toes sewn into the body mesh at tiers 1-2 (watertight); tiers 3-4 keep the closed foot with toe ridges and painted gaps.
* `details.py` veins and tendons on hands and feet (age, sex, weight, marks.veins), creases over the toe joints, warmer toes. All tiers.

## Traps
* Right foot's uv = left one mirrored about u = 0.75. UVRaster rows start at the TOP of the picture.
* Faces of the new toes whose old uv straddles a seam of the old picture are filled from neighbours (`_old_uv` torn, `_Fill`).
* Displacement picture is uint16 with a range in `displacement_scale`; `details.raise_skin` stretches it when needed.
* Coarse nails (tiers 3-4): `_rest_on` shifts and tilts each nail onto the coarse skin, `_above` lifts the whole nail, never single corners.

## Pictures
scratch/nails/nlook.py out.jpg --shots hand,palm,side,tips,index,thumb,toe1,toe4,foot,foot_side,toes,sole,jback,jpalm --rows "tier=3&nails.color=#aa1122;..." [--quick] [--wr tries the
proposed wrinkle and palm changes]. --quick needs no Blender. Without "outfit" in --features only hands and feet stay in the picture.

## Waiting for the integrator (tried out with scratch/nails/shoefix.py and wrfix.py)
* Shoes and socks must be fitted to `nails.worn_points(ch)` instead of `ch.shape.V` (hm/outfit fit.dress, apply, clear), or they show toe dents.
* hm/skin/wrinkles.py body_lines: palm lines start on the back of the hand; hm/skin/paint.py: palms and soles of dark skin too dark.

## Next
* Tier 3: real toe silhouettes (now a mitten with ridges and painted gaps). Tier 4: toe nail patches are ragged.
* Claws: bright point at the very tip in quick pictures.
