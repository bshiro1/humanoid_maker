"""Eye controls: colour, iris, pupil, white of the eye, tears, age and illness, special effects."""
from ..eyes.colour import PRESETS
from ..eyes.patterns import ARTIFICIAL, CONTACTS
from ..eyes.pupil import SHAPES
from ..registry import choice, color, integer, slider, toggle

S = "Eyes"
A = ("eyes",)
C, I, P, W, T, H, X, R = "Eye colour", "Iris", "Pupils", "White of the eye", "Tears and shine", "Age and health", "Special eyes", "Real-time options"
_presets = [(k, v[0]) for k, v in PRESETS.items()]
SIDE = [("both", "Both eyes"), ("left", "Left eye only"), ("right", "Right eye only")]

PARAMS = [
    choice("eyes.color", "Eye colour", S, C, "auto", [("auto", "Automatic (from ancestry)"), *_presets, ("custom", "Custom colours")], "Automatic picks a colour that is common for the ancestry. Custom uses the three colours below.",
           ("eye color", "iris color", "iris colour", "eyecolor"), A),
    color("eyes.color_outer", "Custom main colour", S, C, "#5b7f9b", "Main colour of the iris when the eye colour is Custom.", ("outer iris color",), A),
    color("eyes.color_inner", "Custom colour around the pupil", S, C, "#7f8f8c", "Used when the eye colour is Custom.", ("inner iris color",), A),
    color("eyes.color_ring", "Custom ring colour", S, C, "#16222e", "The dark ring at the rim of the iris when the eye colour is Custom.", ("limbal ring color",), A),
    choice("eyes.right_color", "Right eye colour", S, C, "same", [("same", "Same as the left eye"), *_presets, ("custom", "Custom (one colour)")], "Pick another colour here for two different eyes.",
           ("heterochromia", "odd eyes", "different eyes", "complete heterochromia", "two different colored eyes"), A),
    color("eyes.right_custom", "Right eye custom colour", S, C, "#6b4423", "Used when the right eye colour is Custom.", (), A),
    slider("eyes.brightness", "Eye brightness", S, C, 0, -1, 1, "paler, brighter iris", "darker iris", aliases=("light eyes", "iris brightness"), affects=A),
    slider("eyes.saturation", "Eye colour strength", S, C, 0, -1, 1, "vivid", "grey", aliases=("vivid eyes", "iris saturation"), affects=A),
    slider("eyes.central", "Central heterochromia", S, C, 0, 0, 1, "wide ring of another colour around the pupil", "", "A second colour that spreads outward from the pupil.", ("central heterochromia", "starburst", "sunflower eyes"), A),
    color("eyes.central_color", "Central colour", S, C, "#96642c", "Colour of the central ring.", (), A),
    slider("eyes.sector", "Sectoral heterochromia", S, C, 0, 0, 1, "half of the iris", "", "A wedge of another colour.", ("sectoral heterochromia", "partial heterochromia", "wedge"), A),
    color("eyes.sector_color", "Wedge colour", S, C, "#5a3a1f", "Colour of the wedge.", (), A),
    slider("eyes.sector_angle", "Wedge direction", S, C, -60, -180, 180, tip="0 points to the character's left, 90 up.", affects=A, unit="deg"),
    choice("eyes.sector_side", "Wedge in", S, C, "left", SIDE, affects=A),

    slider("eyes.iris_size", "Iris size", S, I, 0, -1, 1.6, "large, doll-like", "small, piercing", "0 is a natural 11.7 mm. The whole range up to 1 is still human.", ("big irises", "small irises", "doll eyes"), A),
    slider("eyes.limbal_ring", "Dark ring around the iris", S, I, 1, 0, 2, "strong dark ring", "no ring", "Strong rings look young and striking. It fades with age by itself.", ("limbal ring", "iris outline"), A),
    slider("eyes.iris_detail", "Iris fibres", S, I, .5, 0, 1, "dense and crisp", "soft and simple", aliases=("iris detail", "fibres", "fibers"), affects=A),
    slider("eyes.iris_depth", "Iris depth", S, I, 0, -1, 1, "strong light and dark", "flat", "Contrast and relief of the iris.", ("iris contrast",), A),
    slider("eyes.crypts", "Iris holes", S, I, .5, 0, 1, "many large openings", "almost none", "The petal-shaped openings between the fibres (crypts).", ("crypts", "fuchs crypts"), A),
    slider("eyes.furrows", "Iris folds", S, I, .5, 0, 1, "clear circular folds", "none", "Circular folds in the outer iris.", ("contraction furrows",), A),
    slider("eyes.waves", "Wavy fibres", S, I, .45, 0, 1, "curly", "straight", affects=A),
    slider("eyes.freckles", "Iris freckles", S, I, .2, 0, 1, "many spots", "none", aliases=("iris freckles", "naevus", "nevus", "eye freckles"), affects=A),
    slider("eyes.nodules", "Pale dots at the rim", S, I, 0, 0, 1, "clear ring of dots", "none", "Small whitish dots near the edge of the iris, seen in some pale eyes.", ("brushfield spots", "wolfflin nodules"), A),
    integer("eyes.pattern_seed", "Iris pattern", S, I, 0, 0, 2**31 - 1, "Every number is another iris. 0 uses the character's own.", ("iris seed",), A),

    slider("eyes.pupil_size", "Pupil size", S, P, 0, -1, 1, "wide open, as in the dark", "pinpoint", "0 is natural for the age in normal light.", ("dilated pupils", "pupil dilation", "big pupils", "pinpoint pupils"), A),
    slider("eyes.pupil_difference", "Unequal pupils", S, P, 0, -1, 1, "right pupil wider", "left pupil wider", aliases=("anisocoria", "bowie eyes", "blown pupil"), affects=A),
    choice("eyes.pupil_shape", "Pupil shape", S, P, "round", SHAPES, "The iris fibres stretch around the shape.", ("slit pupils", "reptile eyes", "cat pupils", "vertical pupils"), A),
    color("eyes.pupil_color", "Pupil colour", S, P, "#000000", "Leave black for natural eyes.", ("white pupils", "red pupils"), A),

    choice("eyes.sclera", "White of the eye", S, W, "natural", [("natural", "Natural"), ("black", "Black"), ("blood", "Blood red"), ("yellow", "Yellow"), ("blue", "Blue"), ("green", "Green"), ("violet", "Violet"), ("grey", "Grey"), ("porcelain", "Porcelain white"), ("custom", "Custom colour")],
           "Colour of the white part.", ("sclera", "black sclera", "demon eyes", "eye white color", "all black eyes"), A),
    color("eyes.sclera_color", "Custom colour of the white", S, W, "#e8e0d8", "Used when the white of the eye is Custom.", ("sclera color",), A),
    slider("eyes.veins", "Fine veins", S, W, .30, 0, 1, "many visible veins", "clean white", aliases=("eye veins", "blood vessels"), affects=A),
    slider("eyes.redness", "Bloodshot", S, W, 0, 0, 1, "very bloodshot", "clear", "Tired, crying, irritated or ill.", ("bloodshot", "red eyes", "irritated eyes", "tired eyes", "stoned"), A),
    slider("eyes.yellowing", "Yellowed", S, W, 0, 0, 1, "jaundice", "none", "Age adds a little by itself.", ("jaundice", "yellow eyes", "yellow sclera"), A),
    slider("eyes.brown_patches", "Brown patches", S, W, 0, 0, 1, "large patches", "none", "Harmless brown pigment on the white, common on dark skin, where a trace appears by itself.", ("ocular melanosis", "sclera pigment"), A),
    slider("eyes.blood_spot", "Burst vessel", S, W, 0, 0, 1, "large red patch", "none", "A bright red patch beside the iris, as after a punch.", ("subconjunctival hemorrhage", "punched eye", "blood in eye"), A),

    slider("eyes.wetness", "Eye wetness", S, T, .5, 0, 1, "glassy, watery", "dry, dull", aliases=("watery eyes", "shiny eyes", "glossy eyes"), affects=A),
    slider("eyes.tears", "Tears welling up", S, T, 0, 0, 1, "brimming with tears", "none", aliases=("teary eyes", "about to cry", "tearful", "crying eyes"), affects=A),
    slider("eyes.tear_tracks", "Tears on the cheeks", S, T, 0, 0, 1, "streams with drops", "none", aliases=("tear tracks", "crying", "tears on face", "tear streaks"), affects=A),
    slider("eyes.corner_redness", "Inner corner colour", S, T, 0, -1, 1, "red, sore", "pale", "Colour of the small pink flesh at the inner corner and of the wet lid edge.", ("tear duct", "caruncle", "waterline"), A),
    slider("eyes.corner_size", "Inner corner size", S, T, 0, -1, 1, "large", "small", aliases=("caruncle size",), affects=A),

    slider("eyes.arcus", "Pale ring of age", S, H, 0, 0, 1, "clear white ring", "none", "A grey-white ring around the iris. It appears by itself after about 60.", ("arcus senilis",), A),
    slider("eyes.cataract", "Cataract", S, H, 0, 0, 1, "white pupil", "none", "Clouds the lens behind the pupil.", ("cataract", "cloudy pupil"), A),
    slider("eyes.blind", "Clouded eye", S, H, 0, 0, 1, "milky, blind", "clear", "Milky cornea, as in a blind eye.", ("blind eye", "milky eye", "cloudy eye", "blind"), A),
    slider("eyes.dull", "Lifeless eyes", S, H, 0, 0, 1, "dried out, dead", "alive", "Takes away the shine and clouds the cornea a little.", ("dead eyes", "corpse eyes"), A),
    choice("eyes.special_side", "Which eye", S, H, "both", SIDE, "Which eye gets the clouding, burst vessel, special pupil, lens, artificial iris and glow.", ("one eye", "affected eye"), A),

    choice("eyes.contact", "Contact lenses", S, X, "none", CONTACTS, "Printed lenses that sit on the cornea.", ("contacts", "contact lens", "sfx contacts"), A),
    color("eyes.contact_color", "Lens colour", S, X, "#4f8fd0", "Main colour of tinted lenses.", (), A),
    choice("eyes.artificial", "Artificial eye", S, X, "none", ARTIFICIAL, "Replaces the iris with something made.", ("robot eye", "cyborg eye", "prosthetic eye", "bionic eye", "android eyes"), A),
    color("eyes.artificial_color", "Artificial eye colour", S, X, "#35b7ff", "Colour of lights and details in an artificial eye.", (), A),
    slider("eyes.glow", "Glowing eyes", S, X, 0, 0, 3, "blazing", "none", aliases=("glowing eyes", "emissive eyes", "magic eyes"), affects=A),
    color("eyes.glow_color", "Glow colour", S, X, "", "Automatic is the colour of the iris.", (), A),
    choice("eyes.glow_part", "What glows", S, X, "iris", [("iris", "Iris"), ("pupil", "Pupil"), ("ring", "Ring at the rim"), ("all", "Whole eye")], affects=A),

    toggle("eyes.baked_highlight", "Painted highlight", S, R, False, "Medium and semi-realistic tiers only: paints a small highlight into the texture for engines without reflections.", ("eye highlight", "catchlight"), A),
    slider("eyes.lid_shadow", "Lid shadow", S, R, .6, 0, 1, "strong", "none", "Realistic to medium tiers: the soft shadow that eyelids and lashes throw on the eye. The cinematic tier gets it from real light.", ("eye occlusion",), A),
]
