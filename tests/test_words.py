"""Does the maker understand what an AI types that has read nothing? Run: python tests/test_words.py [-v]"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[1]))
from hm import lexicon, registry, words  # noqa: E402

VERBOSE = "-v" in sys.argv

# one name -> the control that must change. Separated by | ; the control stands before the colon.
NAMES = """
identity.sex: gender | sex | masculinity | biological_sex | Gender
identity.age: age | years old | ageYears | apparent age | character.age
body.height: height | stature | body_height | heightCm | height_cm | bodyHeight | tall | character height
body.bmi: bmi | body mass index | overweight | fat | fatness
body.muscle: muscles | muscularity | muscle_mass | muscleTone | muscle definition | strength | muscle | musculature | body.muscles | muscle size
nose.width: nose width | noseWidth | nose_width | width of the nose | Nose-Width | face.nose.width | nasal width | wide nose
nose.length: nose length | noseLength | length of nose | long nose
nose.size: nose size | big nose | noseSize | size of the nose
nose.bridge_height: nose.bridge | nose bridge | noseBridge | nose bridge height | bridge height | nasal bridge
nose.bridge_width: nose bridge width | bridge width | noseBridgeWidth
nose.bridge_curve: nose hump | dorsal hump | nose bump | nose curve | nose_bridge_curve
nose.tip_height: nose tip height | nose tip angle | upturned nose | nose rotation | noseTipHeight
nose.tip_size: nose tip | nose tip size | noseTipSize
nose.nostril_width: nostrils | nostril width | nostrilWidth | nostril flare | flared nostrils
nose.nostril_size: nostril size
nose.crooked: crooked nose | nose crookedness
nose.projection: nose projection | nose depth | nose prominence
lips.fullness: lips.size | lip size | lipFullness | lip thickness | lip_fullness | full lips | lipSize | lips thickness | lip volume | lip plumpness
lips.upper: upper lip | upper_lip_thickness | upperLip | upper lip size
lips.lower: lower lip | lower_lip_thickness | lowerLipThickness | bottom lip
lips.cupids_bow: cupid's bow | cupids_bow | cupidsBow
mouth.width: mouth width | mouth size | mouthWidth | mouth_width | wide mouth
mouth.height: mouth height | mouth position
mouth.corners: mouth corners | mouth curve
jaw.width: jaw width | jaw size | jawWidth | jaw | strong jaw
jaw.definition: jawline | jaw definition | jawline definition | jawline sharpness | sharp jawline
jaw.angle: square jaw | jaw angle | jaw squareness
chin.height: chin length | chin height | chinLength | long chin
chin.width: chin width | chinWidth
chin.projection: chin projection | chin prominence | chinProjection | weak chin
chin.cleft: cleft chin | chin cleft | chin dimple | butt chin
chin.double: double chin | doubleChin
cheekbones.prominence: cheekbones | cheekbone prominence | high cheekbones | cheek bones | cheekboneProminence | cheekbone definition
cheekbones.height: cheekbone height | cheekboneHeight
cheekbones.width: cheekbone width
cheeks.fullness: cheek fullness | cheeks | cheek size | chubby cheeks | cheekFullness
cheeks.hollow: hollow cheeks | sunken cheeks | cheek hollowness
cheeks.dimples: dimples | cheek dimples
forehead.height: forehead | forehead height | forehead size | foreheadHeight | forehead_height
forehead.width: forehead width
brow_ridge.size: brow ridge | brow bone | browRidge | brow_ridge | heavy brow
eyes.size: eye size | eyeSize | eyes size | eye_size | big eyes | size of eyes
eyes.spacing: eye spacing | eye distance | eyeSpacing | distance between eyes | wide-set eyes | eye_separation
eyes.tilt: eye tilt | eye slant | canthal tilt | eye angle | eyeTilt | eye_rotation
eyes.depth: eye depth | deep set eyes | eyeDepth | eye socket depth
eyes.opening: eye openness | eye opening | sleepy eyes | eyeOpenness
eyes.color: eye color | eyeColor | eye_colour | iris color | Eye Colour | eyecolor
eyes.right_color: right eye color | heterochromia
eyes.pupil_size: pupil size | pupils | pupil dilation
eyes.pupil_shape: pupil shape
eyes.iris_size: iris size
eyes.glow: glowing eyes | eye glow | eyeGlow
eyes.redness: bloodshot eyes | eye redness
eyes.contact: contact lenses | contacts
eyelids.hood: hooded eyes | eyelid hood | hooded_eyes
eyelids.epicanthic: epicanthic fold | epicanthus
under_eyes.bags: eye bags | bags under eyes | eyeBags | puffy eyes
marks.dark_circles: dark circles | dark circles under eyes | darkCircles
ears.size: ear size | ears | earSize | big ears
ears.angle: protruding ears | ear angle | ears stick out
ears.pointed: pointed ears | elf ears | pointy ears | elven ears | pointedEars
ears.lobe: earlobes | ear lobe size | earlobe
face.width: face width | faceWidth | facial width
face.length: face length | face height | long face
face.fullness: face fat | face fullness | baby face | facial fullness
face.gaunt: gaunt | gaunt face
head.size: head size | headSize | head scale
neck.thickness: neck thickness | neck width | neck size | neckThickness | thick neck
neck.length: neck length | neckLength | long neck
neck.adams_apple: adam's apple | adams_apple
shoulders.width: shoulder width | shoulders | shoulderWidth | broad shoulders | shoulder_width
shoulders.slope: shoulder slope
chest.width: chest width | chestWidth | ribcage width
chest.pecs: pecs | pectorals | chest muscles | pectoral size
chest.bust: bust | breast size | bust size | breastSize | breasts
waist.width: waist width | waist size | waistWidth | slim waist
belly.size: belly | belly size | stomach size | beer belly | tummy | bellyFat | pot belly
belly.abs: abs | six pack | ab definition | abdominal muscles
belly.pregnant: pregnant | pregnancy
hips.width: hip width | hips size | hipWidth | hip_width | wide hips
glutes.size: butt size | glutes | buttocks | glute size
arms.length: arm length | armLength | long arms
arms.upper_size: arm size | arm thickness | armSize | upper arm size
arms.biceps: biceps | bicep size
arms.forearm_size: forearm size | forearm thickness
hands.size: hand size | hands size | handSize | big hands
hands.finger_length: finger length | fingerLength
legs.length: leg length | legLength | long legs
legs.thigh_size: thigh size | thigh thickness | thighs size | leg thickness
legs.calf_size: calf size | calves | calf thickness
feet.size: foot size | feet size | footSize | big feet
torso.length: torso length | torsoLength
back.hunch: hunched back | hunchback
skin.tone_shift: skin darkness | skin lightness | skin brightness | tan
skin.undertone: undertone | skin undertone | skin warmth
skin.oil: oily skin | skin oiliness | skin shine | skinShine | greasy skin | skin_gloss
skin.pores: pores | skin pores | pore size | poreSize
skin.texture: skin texture | skin roughness | skinRoughness | rough skin
skin.redness: skin redness | ruddiness
wrinkles.amount: wrinkles | wrinkle amount | wrinkleDepth | facial wrinkles | skin.wrinkles | wrinkled
wrinkles.crow: crow's feet | crows feet
wrinkles.forehead: forehead lines | forehead wrinkles
wrinkles.frown: frown lines
freckles.amount: freckles | freckle density | freckles amount | skin.freckles | freckleAmount
moles.amount: moles | skin.moles
marks.beauty: beauty mark | beauty spot
marks.birthmark: birthmark | birth mark
marks.acne: acne | pimples | blemishes | skin.acne
marks.vitiligo: vitiligo
marks.veins: veins | vascularity | veiny
marks.sweat: sweat | sweaty | skin.sweat
marks.dirt: dirt | dirtiness | dirty face | grime
marks.age_spots: age spots | liver spots
marks.sunburn: sunburn
blood.splatter: blood | bloody | blood splatter | blood_amount
bruise.eye_left: black eye
scar.eye: eye scar | scar over eye
scar.cheek: cheek scar | cheekScar
scar.brow: eyebrow scar
scar.burn: burn scar | burns | burned face
hair.style: hairstyle | hair style | hairStyle | haircut | hair_style | hair cut
hair.color: hair color | hairColor | hair_colour | hair colour | Hair Color
hair.length: hair length | hairLength | hair_length
hair.density: hair density | hair fullness | thick hair
hair.volume: hair volume | hairVolume
hair.texture: hair texture | hair type | hairTexture
hair.curl: curliness | hair curliness | curl strength
hair.frizz: frizz | frizziness | hair frizz
hair.messiness: messy hair | hair messiness
hair.fringe: bangs | fringe
hair.part: hair part | hair parting
hair.hairline: hairline height | hairline position
hair.loss: baldness | hair loss | balding
hair.grey: grey hair | greying | hair.greyness | gray_hair
hair.streaks: highlights | hair highlights
hair.wetness: wet hair | hair wetness
hair.sideburns: sideburns
hair.dye_color: hair dye color | dye color
brows.thickness: eyebrow thickness | eyebrowThickness | eyebrow_thickness | brow thickness | thick eyebrows
brows.color: eyebrow color | eyebrow colour | eyebrowColor
brows.arch: eyebrow arch | brow arch
brows.style: eyebrow style | eyebrows style
brows.density: eyebrow density
brows.height: eyebrow height
lashes.length: eyelash length | lash length | eyelashLength
lashes.density: eyelash density | lash thickness
beard.style: beard style | facial hair style | beardStyle | beard type
beard.length: beard length | beardLength | facial hair length
beard.color: beard color | beard colour | facial hair color | mustache color
beard.density: beard density | beard fullness
bodyhair.amount: body hair | hairiness | bodyHair
bodyhair.chest: chest hair | chestHair
teeth.whiteness: teeth whiteness | white teeth
teeth.gap: tooth gap | gap teeth
teeth.crooked: crooked teeth
teeth.fangs: fangs | vampire teeth
teeth.tusks: tusks
makeup.look: makeup style | makeup look
makeup.amount: makeup intensity | makeup amount | makeupIntensity
makeup.coverage: foundation coverage | foundation
makeup.contour: contour | contouring
lipstick.color: lipstick color | lip color | lipstickColor | lip_color
lipstick.amount: lipstick intensity
eyeshadow.lid: eyeshadow color | eyeshadowColor
eyeliner.style: eyeliner style
eyeliner.color: eyeliner color
blush.color: blush color
blush.amount: blush amount | blush intensity
mascara.amount: mascara
face_paint.design: face paint design
tattoo1.design: tattoo design
tattoo1.color: tattoo color
top.color: shirt color | shirtColor | top color | t-shirt color | blouse color
bottom.color: pants color | trousers colour | pantsColor | skirt color | jeans color
shoes.color: shoe color | shoes color | boot color
jacket.color: jacket color | coat color
hat.color: hat color
dress.color: dress color | gown color
top.pattern: shirt pattern
top.fabric: shirt material | shirt fabric
outfit.dirt: dirty clothes | clothing dirt
outfit.fade: worn out clothes | clothing wear
pose.name: body pose
pose.head_tilt: head tilt | headTilt
pose.head_turn: head turn | head rotation
pose.slouch: posture | slouch
expression.jawOpen: mouth open | open mouth | jaw open
identity.face_seed: face seed
identity.attractive: attractiveness | beauty
identity.asymmetry: asymmetry | facial asymmetry
"""

# key=value -> controls that must come out (with =value when it matters). Lines that must not leave an error or a warning behind.
VALUES = """
ethnicity=japanese -> identity.asian=1
ethnicity=half black half white -> identity.african=.5 identity.european=.5
race=african american -> identity.african
race=caucasian -> identity.european=1
ancestry=scandinavian -> identity.european=1
nationality=brazilian -> identity.latin=1
origin=indian -> identity.south_asian=1
ethnicity=quarter chinese, mostly irish -> identity.asian identity.european
ethnicity=70% asian 30% european -> identity.asian=.7 identity.european=.3
ethnicity=mixed -> identity.african identity.european
race=elf -> fantasy.race
race=orc -> fantasy.race
species=vampire -> fantasy.race
species=zombie -> fantasy.race
build=athletic -> body.muscle body.bmi
build=skinny -> body.bmi body.muscle
build=curvy -> hips.width waist.width
build=stocky -> shoulders.width body.bmi
build=dad bod -> belly.size
body type=muscular -> body.muscle
bodyType=slim -> body.bmi
physique=heavyset -> body.bmi
body=lean and muscular -> body.muscle body.bmi
body_shape=hourglass -> hips.width waist.width
figure=petite -> body.bmi
weight=80 -> body.bmi
weight=75 kg -> body.bmi
weight=180 lbs -> body.bmi
weight=heavy -> body.bmi=32
weight_kg=95 -> body.bmi
bodyFat=12% -> body.bmi body.muscle
height=6'2" -> body.height=187.96
height=5 foot 6 -> body.height=167.64
height=1.75 m -> body.height=175
height=1.82 -> body.height=182
height=182 -> body.height=182
height=tall -> body.height=186
height=175cm -> body.height=175
height=5ft 10in -> body.height=177.8
age=mid 40s -> identity.age=45
age=early thirties -> identity.age=32
age=60 years old -> identity.age=60
age=elderly -> identity.age=80
age=middle-aged -> identity.age=50
age=late 20s -> identity.age=28
age=45 -> identity.age=45
age=young adult -> identity.age=23
gender=male -> identity.sex=1
gender=woman -> 
gender=androgynous -> identity.sex=.5
sex=M -> identity.sex=1
eyes=green -> eyes.color=green
eyes=big brown -> eyes.color=brown eyes.size
eyes=icy blue -> eyes.color=ice_blue
eyes=almond -> eyes.shape=almond/eyes.tilt
eyes=hazel almond-shaped -> eyes.color=hazel eyes.shape=almond/eyes.tilt
eyes=one blue one brown -> eyes.color=blue eyes.right_color=brown
eyes=glowing red -> eyes.color=red eyes.glow
eye color=hazel green -> eyes.color=hazel_green
eyeColor=#3a6ea5 -> eyes.color=custom eyes.color_outer=#3a6ea5
eye shape=hooded -> eyes.shape=hooded/eyelids.hood
eye shape=monolid -> eyes.shape=monolid/eyelids.epicanthic
eyes=deep-set grey -> eyes.color=grey eyes.depth/eyes.shape=deep_set
hair=long wavy blond -> hair.color=blond hair.style
hair=short black -> hair.color=black hair.style
hair=bald -> hair.style=bald
hair=red curly -> hair.color=red hair.style
hair=messy brown bun -> hair.color=brown hair.style=messy_bun
hair=blonde ponytail -> hair.color=blond hair.style=low_ponytail
hair=dreadlocks -> hair.style=long_locs
hair=platinum blonde pixie cut -> hair.color=platinum hair.style=pixie
hair=slicked back -> hair.style=slick_back
hair=black bob with bangs -> hair.style=bob hair.color=black hair.fringe=straight
hair=salt and pepper -> hair.grey
hair=buzz cut -> hair.style=buzz
hair=afro -> hair.style=afro
hair=shoulder-length auburn -> hair.color=auburn hair.style
hair=pink -> hair.color=pink
hair=braids -> hair.style=double_braids/hair.style=cornrows
hair=long straight black -> hair.style=long_straight hair.color=black
hair=brown with blonde highlights -> hair.color=brown hair.streaks hair.streak_color
hair color=dirty blonde -> hair.color=dark_blond
hair color=jet black -> hair.color=black
hair color=#aa3355 -> hair.color=custom hair.dye_color=#aa3355
hairColor=light brown -> hair.color=light_brown
hair_color=brunette -> hair.color=brown
hairstyle=undercut -> hair.style=undercut
hairstyle=high ponytail -> hair.style=high_ponytail
hairstyle=cornrows -> hair.style=cornrows
hair style=man bun -> hair.style=man_bun
hair.style=long wavy -> hair.style=beach_waves
hair length=long -> hair.length
beard=full -> beard.style=full
beard=short brown -> beard.style=short beard.color=brown
beard=none -> beard.style=none
beard=clean shaven -> beard.style=none
beard=long white -> beard.style=long beard.color=white
beard=stubble -> beard.style=stubble
beard=grey goatee -> beard.style=goatee beard.color=grey
facial hair=handlebar mustache -> beard.style=handlebar
facialHair=mustache -> beard.style=moustache
mustache=true -> beard.style=moustache
beard=true -> beard.style=full
beard=thick black -> beard.style=full beard.color=black
eyebrows=thick -> brows.thickness
eyebrows=bushy black -> brows.style=bushy brows.color=black
eyebrow shape=arched -> brows.arch
eyelashes=long -> lashes.length
skin=dark brown -> skin.tone=dark_brown
skin=pale -> skin.tone=fair
skin=olive -> skin.tone=olive
skin=tan with freckles -> skin.tone=tan freckles.amount
skin=green -> skin.color
skin=#8d5524 -> skin.tone
skin=#4caf50 -> skin.color
skin tone=medium brown -> skin.tone=brown
skinTone=deep -> skin.tone=deep
skin_color=very dark -> skin.tone=ebony
skin color=fair -> skin.tone=fair
complexion=porcelain -> skin.tone=porcelain
skin=weathered -> skin.texture wrinkles.amount
skin type=oily -> skin.oil
skin=smooth -> skin.texture
nose=big -> nose.size
nose=aquiline -> nose.shape=aquiline/nose.bridge_curve
nose=wide and flat -> nose.width nose.bridge_height
nose=button -> nose.shape=button/nose.size
nose shape=roman -> nose.shape=roman/nose.bridge_curve
nose_shape=upturned -> nose.tip_height
noseShape=broken -> nose.broken
nose type=bulbous -> nose.shape=bulbous/nose.tip_size
nose=slightly crooked -> nose.shape=crooked/nose.crooked
lips=full -> lips.fullness
lips=thin -> lips.fullness
lip shape=heart -> lips.shape=heart/lips.cupids_bow
lips=red -> lipstick.color lipstick.amount
mouth=wide -> mouth.width
jaw=square -> jaw.shape=square/jaw.angle
jaw shape=strong -> jaw.width
jawline=sharp -> jaw.definition
chin=cleft -> chin.cleft
chin=pointed -> chin.shape
chin shape=square -> chin.shape
face shape=round -> face.shape=round/cheeks.fullness
face_shape=heart -> face.shape=heart/face.heart
faceShape=square -> face.shape=square/jaw.angle
face shape=diamond -> face.shape=diamond/cheekbones.width
face=long and narrow -> face.length/face.shape=long face.width
face=gaunt -> face.gaunt
face shape=oval -> face.shape=oval/face.length
forehead=high -> forehead.height
cheekbones=high -> cheekbones.prominence
cheeks=hollow -> cheeks.hollow
ears=pointed -> ears.pointed
ears=big -> ears.size
teeth=yellow -> teeth.yellowing
teeth=gold -> teeth.metal
teeth.color=white -> teeth.whiteness
teeth=crooked -> teeth.crooked
neck=thick -> neck.thickness
neck=long and slender -> neck.length neck.thickness
shoulders=broad -> shoulders.width
chest=broad -> chest.width
chest=muscular -> chest.pecs
waist=narrow -> waist.width
hips=wide -> hips.width
belly=big -> belly.size
stomach=six pack -> belly.abs
arms=muscular -> arms.biceps
hands=large -> hands.size
legs=long -> legs.length
feet=big -> feet.size
scars=left cheek -> scar.cheek
scars=across the right eye -> scar.eye scars.side=right
scars=true -> scar.cheek
scar=burn -> scar.burn
tattoos=dragon on the back -> tattoo1.design=dragon tattoo1.place=back
tattoo=tribal on the right upper arm -> tattoo1.design=tribal tattoo1.place=upper_arm_right
tattoos=skull on left forearm, rose on neck -> tattoo1.design=skull tattoo2.design=rose tattoo2.place=neck_left
expression=smiling -> expression.mood=happy
expression=angry -> expression.mood=angry
mood=scared -> expression.mood=afraid
emotion=slight smile -> expression.mood=content
facial expression=smirk -> expression.mood=confident
expression=serious -> expression.mood=focused
facialExpression=surprised -> expression.mood=surprised
pose=arms crossed -> pose.name=arms_crossed
pose=T-pose -> pose.name=t_pose
pose=sitting -> pose.name=sit
pose=standing -> 
pose=fighting stance -> pose.name=fists
smile=0.5 -> expression.mouthSmileLeft
makeup=natural -> makeup.look=natural
makeup=goth -> makeup.look=goth
makeup=red lipstick, winged eyeliner -> lipstick.color eyeliner.style=winged
makeup=heavy glam -> makeup.look=full_glam
makeup=smokey eyes -> eyeshadow.style=smoky
makeup=none -> 
lipstick=red -> lipstick.color lipstick.amount
lipstick=matte burgundy -> lipstick.color lipstick.finish=matte
eyeshadow=blue -> eyeshadow.lid eyeshadow.style
eyeliner=winged -> eyeliner.style=winged
eyeliner=black cat eye -> eyeliner.style=cat_eye
blush=pink -> blush.color blush.amount
face paint=blue war stripes -> face_paint.design=war_stripes face_paint.color
warpaint=skull -> face_paint.design=skull
clothes=white t-shirt and blue jeans -> top.item bottom.item
outfit=red evening dress -> dress.item
clothing=black leather jacket -> jacket.item
shirt=white -> top.item top.color
pants=black jeans -> bottom.item
shoes=black boots -> shoes.item
boots=brown leather -> shoes.item
hat=witch hat -> hat.item=hat_witch
glasses=true -> glasses.item
glasses=round sunglasses -> glasses.item=sunglasses_round
jacket=paramedic -> jacket.item=jacket_paramedic
dress=blue -> dress.item dress.color
skirt=plaid -> bottom.item
hoodie=grey -> layer.item layer.color
necklace=pearl -> necklace.item=necklace_pearl
earrings=gold hoops -> earrings.item
wings=dragon -> back.item=wings_dragon
helmet=viking -> hat.item=helmet_viking
horns=true -> horns.style
horns=ram -> horns.style=ram
antlers=deer -> hat.item=antlers_deer
tail=cat -> tail.style=cat
occupation=nurse -> outfit.look
job=farmer -> outfit.look
role=knight -> body.muscle
freckles=many -> freckles.amount
freckles=light -> freckles.amount=.25
wrinkles=deep -> wrinkles.amount
muscles=very muscular -> body.muscle=1.3
acne=mild -> marks.acne
nose.width=wide -> nose.width=.7
nose.width=slightly narrow -> nose.width
lips.fullness=full -> lips.fullness
eyes.size=big -> eyes.size
symmetry=1 -> identity.asymmetry=0
chin.shape=cleft -> chin.cleft
eyes closed=true -> expression.eyeBlinkLeft
"""

NESTED = [
    ({"face": {"nose": {"width": .3, "shape": "hooked"}, "eyes": {"color": "blue", "size": "large"}, "jaw": "square"}}, "nose.width nose.bridge_curve/nose.shape=hawk eyes.color=blue eyes.size jaw.angle/jaw.shape=square"),
    ({"hair": {"style": "bob", "color": "red", "length": "short"}}, "hair.style=bob hair.color=red hair.length"),
    ({"body": {"height": "180cm", "weight": "80kg", "build": "athletic"}}, "body.height=180 body.muscle body.bmi=24.69"),
    ({"appearance": {"skin": {"tone": "olive", "freckles": .4}, "hair": "long black"}}, "skin.tone=olive freckles.amount=.4 hair.color=black"),
    ({"clothes": {"top": {"type": "t-shirt", "color": "white"}, "bottom": {"type": "jeans", "color": "blue"}, "shoes": "sneakers"}}, "top.item bottom.item shoes.item"),
    ({"clothing": ["white t-shirt", "blue jeans", {"type": "jacket", "material": "leather", "color": "black"}]}, "top.item bottom.item jacket.item"),
    ({"outfit": {"jacket": {"color": "red"}, "look": "auto"}}, "jacket.item jacket.color"),
    ({"makeup": {"lipstick": "red", "eyeliner": "winged", "blush": .3}}, "lipstick.color eyeliner.style=winged blush.amount=.3"),
    ({"identity": {"gender": "male", "age": "mid 50s", "ethnicity": "italian"}}, "identity.sex=1 identity.age=55 identity.european"),
    ({"ethnicity": {"asian": .5, "european": .5}}, "identity.asian=.5 identity.european=.5"),
    ({"scars": [{"location": "left cheek", "size": "large"}]}, "scar.cheek=.9"),
    ({"tattoos": [{"design": "dragon", "location": "back"}, {"design": "rose", "location": "neck", "color": "red"}]}, "tattoo1.design=dragon tattoo2.design=rose tattoo2.color"),
    ({"eyes": {"color": "green", "shape": "almond"}}, "eyes.color=green eyes.tilt/eyes.shape=almond"),
    ({"hair": {"color": {"r": 200, "g": 30, "b": 30}}}, "hair.color=custom hair.dye_color"),
    ({"skin": {"color": "dark"}}, "skin.tone=deep"),
    ({"eyebrows": {"thickness": .5, "color": "black"}}, "brows.thickness=.5 brows.color=black"),
    ({"beard": {"style": "goatee", "color": "grey"}}, "beard.style=goatee beard.color=grey"),
    ({"expression": {"mood": "happy", "strength": .5}}, "expression.mood=happy expression.strength=.5"),
]

SEARCHES = """
nose width: nose.width | eyebrow thickness: brows.thickness | oily skin: skin.oil | eye color: eyes.color | how old: identity.age | weight: body.bmi | muscles: body.muscle | face shape: face.shape face.width
ethnicity: identity.african identity.asian identity.european | race: identity.african identity.asian identity.european | build: body.bmi body.muscle body.type | elf ears: ears.pointed ears.elf_length | beard colour: beard.color | hair length: hair.length | skin tone: skin.tone | wet hair: hair.wetness
shirt colour: top.color | six pack: belly.abs | double chin: chin.double | scar on cheek: scar.cheek | bags under the eyes: under_eyes.bags | dark circles: marks.dark_circles | tired: marks.dark_circles expression.mood under_eyes.bags | freckles: freckles.amount | lipstick: lipstick.color lipstick.amount | red lips: lipstick.color
smile: expression.mood | angry face: expression.mood | wrinkles: wrinkles.amount | bald: hair.style hair.loss | grey hair: hair.grey hair.color | gray hair: hair.grey hair.color | tattoo: tattoo1.design | dragon tattoo: tattoo1.design | big nose: nose.size | crooked nose: nose.crooked | hooked nose: nose.bridge_curve
wide shoulders: shoulders.width | long legs: legs.length | tall: body.height | fat: body.bmi | thin waist: waist.width | broad chest: chest.width | sweat: marks.sweat | blood on the face: blood.splatter blood.nose blood.head blood.mouth | dirty clothes: outfit.dirt | glowing eyes: eyes.glow | cat pupils: eyes.pupil_shape
vampire teeth: teeth.fangs | gold tooth: teeth.metal | braces: teeth.braces | bangs: hair.fringe | fade haircut: hair.fade | highlights: hair.streaks | eyeliner: eyeliner.style | smokey eye: eyeshadow.style makeup.look | contour: makeup.contour | war paint: face_paint.design | arms crossed: pose.name | look to the left: pose.look_x
head tilt: pose.head_tilt | mouth open: expression.jawOpen | cheekbones: cheekbones.prominence | jawline: jaw.definition jaw.width | hairy chest: bodyhair.chest | shoes: shoes.item | hat: hat.item | jacket: jacket.item | glasses: glasses.item | veins: marks.veins eyes.veins | vitiligo: marks.vitiligo
eyelashes: lashes.style lashes.length | lip fullness: lips.fullness | shape of the eyes: eyes.shape eyes.tilt | posture: pose.slouch | nostrils: nose.nostril_width nose.nostril_size | femininity: identity.sex | asymmetry: identity.asymmetry | pose: pose.name | muddy: marks.mud | burn: scar.burn
"""

FIND = """
clothes red dress: dress. | clothes black leather jacket: jacket. | clothes witch hat: hat_witch | clothes sunglasses: glasses_round_shades sunglasses_sport | clothes jeans: jeans | clothes boots: boots | clothes pearl necklace: necklace_pearl | clothes dragon wings: wings_dragon
hairstyles ponytail: ponytail | hairstyles box braids: box_braids | hairstyles short curly: tapered_curls curly_fro pixie | beards goatee: goatee | makeup goth: goth | tattoos dragon: dragon | poses crossed arms: arms_crossed | moods happy: happy | eye_colors light blue: light_blue | hair_colors dark blonde: dark_blond
"""


def _value(t):
    t = t.strip()
    if t in ("true", "false"):
        return t == "true"
    try:
        return float(t) if "." in t else int(t)
    except ValueError:
        return t


def _wanted(text, vals, base):
    """'a.b=1 c.d' -> the ones that did not come out"""
    bad = []
    for w in text.split():
        if "/" in w:  # one of these is enough
            if all(_wanted(x, vals, base) for x in w.split("/")):
                bad.append(w)
            continue
        k, _, x = w.partition("=")
        if k not in vals:
            bad.append(w + " (no such control)")
        elif x:
            y = _value(x)
            ok = abs(float(vals[k]) - float(y)) < .011 if isinstance(vals[k], float) and not isinstance(y, str) else str(vals[k]) == str(y)
            if not ok:
                bad.append(f"{w} is {vals[k]}")
        elif vals[k] == base[k]:
            bad.append(w)
    return bad


def _run(cases, name, most=0.0):
    fails = [c for c in cases if c]
    for f in fails[:400 if VERBOSE else 25]:
        print("   ", f)
    print(f"{name}: {len(cases) - len(fails)} of {len(cases)}")
    assert len(fails) <= most * len(cases), f"{name}: {len(fails)} failed"


def test_vocabulary():
    """Every control named in the vocabulary exists."""
    P = registry.params()
    ids = set(lexicon.ALIASES.values()) | {c for t in lexicon.SHAPES.values() for d in t.values() for c in d} | {c for d in lexicon.BUILDS.values() for c in d} | {c for d in lexicon.ANCESTRY.values() for c in d} | {c for d in lexicon.SKIN.values() for c in d} | {c for d in lexicon.HAIR_MORE.values() for c in d} | {m for m, _, _ in lexicon.PARTS.values()}
    ids |= {s for m in words.MACROS.values() for s in m.sets}
    bad = sorted(i for i in ids if i not in P)
    assert not bad, bad
    for pid, table in (("hair.color", lexicon.HAIR_COLORS), ("beard.style", lexicon.BEARDS), ("expression.mood", lexicon.MOODS), ("pose.name", lexicon.POSES), ("makeup.look", lexicon.LOOKS), ("top.fabric", lexicon.MATERIALS), ("top.pattern", lexicon.PATTERNS), ("eyes.color", words._EYES)):
        bad = sorted({v for v in table.values() if v not in P[pid].choice_ids})
        assert not bad, (pid, bad)
    bad = sorted({s for v in (*lexicon.HAIR_NAMES.values(), *[x[:2] for t in lexicon.HAIR_FIT.values() for x in t.values()]) for s in v if s not in P["hair.style"].choice_ids})
    assert not bad, bad


def test_names():
    P, base = registry.params(), registry.defaults()
    out = []
    for line in NAMES.strip().splitlines():
        pid, names = line.split(":", 1)
        for n in names.split("|"):
            v = words.example(P[pid]) if P[pid].kind != "slider" else words.example(P[pid]) if P[pid].max > 3 else (.3 if P[pid].default < .3 else .9)
            vals, notes = registry.resolve({"params": {n.strip(): v}})
            out.append(None if vals[pid] != base[pid] and not notes.errors else f"{n.strip()} = {v}: wanted {pid}, got {registry.compact(vals)} {[m['message'][:90] for m in notes.errors]}")
    _run(out, "names of controls")
    return len(out)


def test_values():
    base = registry.defaults()
    out = []
    for line in VALUES.strip().splitlines():
        left, want = line.split("->")
        k, _, v = left.strip().partition("=")
        vals, notes = registry.resolve({"params": {k: _value(v)}})
        bad = _wanted(want, vals, base) + [m["message"][:120] for m in notes if m["level"] != "info"]
        out.append(f"{left.strip()}: {'; '.join(bad)} | got {str(registry.compact(vals))[:150]}" if bad else None)
    _run(out, "plain words")
    return len(out)


def test_nested():
    base = registry.defaults()
    out = []
    for spec, want in NESTED:
        for form in (spec, {"params": spec}):
            vals, notes = registry.resolve(form)
            bad = _wanted(want, vals, base) + [m["message"][:120] for m in notes if m["level"] != "info"]
            out.append(f"{str(spec)[:90]}: {'; '.join(bad)} | {str(registry.compact(vals))[:200]}" if bad else None)
    _run(out, "nested objects")
    return len(out)


def test_exact_wins():
    vals, _ = registry.resolve({"params": {"build": "muscular", "body.bmi": 20, "hair": "long red", "hair.color": "black"}})
    assert vals["body.bmi"] == 20 and vals["hair.color"] == "black" and vals["body.muscle"] > .5
    vals, n = registry.resolve({"params": {"nose.width": 2.5, "nose.wdth": 1, "eyes.color": "blurple"}})
    assert vals["nose.width"] == 1 and len(n) >= 2, n
    a = registry.resolve({"hair": "long wavy blond", "clothes": "jeans"})[0]
    assert a == registry.resolve({"hair": "long wavy blond", "clothes": "jeans"})[0]


def test_steps():
    base, _ = registry.resolve({"nose.width": .2, "body.height": 180, "hair": "long red"})
    v, _ = registry.resolve({"nose.width": "+0.2"}, base, relative=True)
    assert abs(v["nose.width"] - .4) < 1e-6
    v, _ = registry.resolve({"nose_width": "a bit wider"}, base, relative=True)
    assert .2 < v["nose.width"] < .6, v["nose.width"]
    v, _ = registry.resolve({"nose": "smaller"}, base, relative=True)
    assert v["nose.size"] < 0, v["nose.size"]
    v, n = registry.resolve({"hair.color": "black"}, base, relative=True)
    assert v["hair.color"] == "black" and v["hair.style"] == base["hair.style"] and not n.errors
    v, _ = registry.resolve({"body.height": "+5"}, base, relative=True)
    assert v["body.height"] == 185


def test_search():
    out = []
    for part in SEARCHES.replace("\n", "|").split("|"):
        if ":" not in part:
            continue
        q, want = part.split(":")
        got = [h["id"] for h in registry.search(q.strip(), 3)]
        out.append(None if set(want.split()) & set(got) else f"{q.strip()}: wanted {want.strip()}, got {got}")
    _run(out, "searches, right answer in the first three")
    return len(out)


def test_find():
    out = []
    for part in FIND.replace("\n", "|").split("|"):
        if ":" not in part:
            continue
        q, want = part.split(":")
        kind, q = q.strip().split(" ", 1)
        got = words.find(q, kind, 3)
        ok = any(w.rstrip(".") in g["id"] or w.endswith(".") and any(k.startswith(w) for k in g["set"]) for w in want.split() for g in got)
        out.append(None if ok else f"{kind} {q}: wanted {want.strip()}, got {[g['id'] for g in got]}")
    _run(out, "find")


if __name__ == "__main__":
    n = {}
    failed = []
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            try:
                n[k] = f()
                print("ok  ", k)
            except AssertionError as e:
                failed.append(k)
                print("FAIL", k, str(e)[:600])
    print("guesses:", sum(x for k, x in n.items() if x and k != "test_search"), "| searches:", n.get("test_search"))
    sys.exit(bool(failed))
