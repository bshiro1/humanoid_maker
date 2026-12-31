"""Skin: tone, evenness, texture, lines, spots, shine."""
from ..registry import choice, color, slider

S = "Skin"

PARAMS = [
    choice("skin.tone", "Skin tone", S, "Tone", "auto", [
        ("auto", "Automatic (follows ancestry)"), ("albino", "Albino"), ("porcelain", "Porcelain"), ("fair", "Fair"), ("light", "Light"), ("light_medium", "Light medium"), ("medium", "Medium"), ("olive", "Olive"), ("tan", "Tan"),
        ("brown", "Brown"), ("dark_brown", "Dark brown"), ("deep", "Deep"), ("ebony", "Ebony")], "Real measured skin tones, from the lightest to the darkest.", ("skin color", "skin colour", "complexion", "race"), ("skin",)),
    slider("skin.tone_shift", "Lighter or darker", S, "Tone", 0, -1, 1, "darker, tanned", "lighter, paler", "Moves away from the chosen tone; the colour always stays a real skin colour.", ("tan", "tanned", "paler", "darker skin"), ("skin",)),
    slider("skin.sun", "Sun on the skin", S, "Tone", 0, -1, 1, "works outdoors: tanned face, neck, forearms and hands", "hardly ever outdoors", "Darkens only what the sun reaches in everyday clothes.", ("suntan", "sun tan", "outdoor tan", "farmer tan", "tan lines", "sun kissed skin", "weathered tan"), ("skin",)),
    slider("skin.undertone", "Undertone", S, "Tone", 0, -1, 1, "warm, golden", "cool, pink", aliases=("warm", "cool"), affects=("skin",)),
    slider("skin.redness", "Redness", S, "Tone", 0, -1, 1, "flushed", "pale, drained of blood", "More or less blood in the skin: warmth, health, embarrassment, or a sickly look.", ("pallor", "pale", "flushed", "blood flow", "sickly"), ("skin",)),
    slider("skin.blotchy", "Unevenness", S, "Tone", .5, 0, 1, "blotchy, uneven colour", "airbrushed", aliases=("evenness", "even skin", "mottled"), affects=("skin",)),
    slider("skin.blush", "Natural blush", S, "Tone", .35, 0, 1, "rosy cheeks, nose and ears", "none", aliases=("rosy cheeks", "cold nose"), affects=("skin",)),
    color("skin.color", "Skin colour override", S, "Tone", "", "Any colour, for aliens, orcs, elves, undead. Leave empty for a natural tone.", ("alien skin", "green skin", "blue skin", "custom skin color"), ("skin",)),
    slider("skin.pores", "Pores", S, "Texture", 0, -1, 1, "large, visible pores", "almost invisible pores", affects=("skin",)),
    slider("skin.texture", "Skin texture", S, "Texture", 0, -1, 1, "coarse, leathery", "smooth, baby-soft", "Strength of the fine relief.", ("rough skin", "smooth skin", "coarse"), ("skin",)),
    slider("skin.oil", "Oily shine", S, "Texture", 0, -1, 1, "oily, shiny", "matte, dry", aliases=("shiny", "greasy", "matte", "glossy skin"), affects=("skin",)),
    slider("lips.redness", "Lip redness", S, "Lips", 0, -1, 1, "deep red", "pale, bloodless", "Natural colour of the lips, without make-up.", ("lip color", "lip colour", "pale lips", "red lips"), ("skin",)),
    slider("lips.dark", "Lip darkness", S, "Lips", 0, -1, 1, "brown, pigmented", "pink", aliases=("dark lips",), affects=("skin",)),
    slider("lips.lines", "Lip lines", S, "Lips", 0, -1, 1, "deep furrows", "smooth, plump", "The fine vertical furrows on the lips.", ("lip creases", "lip furrows", "smooth lips"), ("skin",)),
    slider("lips.dry", "Dry lips", S, "Lips", .15, 0, 1, "cracked, chapped", "smooth", aliases=("chapped", "cracked lips"), affects=("skin",)),
    slider("lips.wet", "Wet lips", S, "Lips", 0, 0, 1, "moist, shiny", "natural", aliases=("moist lips",), affects=("skin",)),
    slider("wrinkles.amount", "Wrinkles", S, "Lines", 0, -1, 1, "many more than usual for the age", "none, ironed smooth", "All lines together. They come with age on their own; this makes more or fewer of them.", ("lines", "wrinkled", "old skin", "smooth face"), ("skin",)),
    slider("wrinkles.expression", "Expression lines", S, "Lines", 1, 0, 1.5, "strong creases when the face moves", "face moves without creasing", "How much the current expression creases the skin.", ("dynamic wrinkles",), ("skin",)),
    *[slider("wrinkles." + i, n, S, "Lines", 0, -1, 1, "deep", "none", aliases=a, affects=("skin",)) for i, n, a in (
        ("forehead", "Forehead lines", ("brow lines",)), ("frown", "Frown lines", ("glabella", "eleven lines", "worry lines")), ("nose", "Nose bridge lines", ("bunny lines",)), ("crow", "Crow's feet", ("eye wrinkles", "laugh lines")),
        ("undereye", "Under-eye lines", ("eye creases",)), ("smile", "Smile lines", ("nasolabial folds", "laugh lines")), ("marionette", "Marionette lines", ("mouth corner lines",)), ("lips", "Lines around the lips", ("smoker lines", "lip wrinkles")),
        ("chin", "Chin crease", ()), ("cheek", "Cheek creases", ("dimple lines", "accordion lines")), ("neck", "Neck lines", ("neck rings", "tech neck")), ("hands", "Hand and finger creases", ("palm lines", "knuckle lines")))],
    slider("wrinkles.crepe", "Crinkled skin", S, "Lines", 0, -1, 1, "thin, papery, crinkled", "firm", "The fine paper-like net of very old or sun-damaged skin.", ("crepey", "sun damaged", "papery"), ("skin",)),
]
