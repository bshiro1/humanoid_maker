"""Tier 5: how the low-poly character is designed. Everything else (body, face, hair, clothes) comes from the other controls."""
from ..registry import choice, color, integer, slider

S, G = "Output", "Low poly style"
A = ("stylized",)


def _s(id, label, plus, minus, tip="", aliases=(), default=0.0, lo=-1.0, hi=1.0):
    return slider("low_poly." + id, label, S, G, default, lo, hi, plus, minus, tip, aliases, A)


PARAMS = [
    choice("low_poly.style", "Low poly design", S, G, "adventure", [
        ("adventure", "Adventure: big head, sturdy hands and boots"), ("heroic", "Heroic: broad shoulders, long legs"), ("slim", "Slim: long legs, narrow and elegant"), ("chibi", "Chibi: three heads tall, huge eyes"),
        ("blocky", "Blocky: everything is a box"), ("toy", "Toy figure: smooth and round, dot eyes")], "The proportions and the drawing style of tier 5. All other low poly controls change this design.", ("low poly style", "stylized", "stylised", "cartoon style", "chibi", "blocky", "art style"), A),
    integer("low_poly.triangles", "Triangle budget", S, G, 2400, 300, 4000, "Largest number of triangles for the whole tier 5 character with hair and clothes. Below 700 it is a crowd figure: the face is painted and has no expressions.", ("polycount", "poly count", "low poly triangles", "triangle count"), A),
    choice("low_poly.texture", "Low poly texture size", S, G, "512", [("512", "512 x 512 pixels"), ("256", "256 x 256 pixels, for very old phones")], "The only texture of the tier 5 character.", ("low poly texture",), A),
    _s("size", "Height of the figure", "taller", "shorter", "1 = the height that belongs to the design (chibi and toy figures are shorter than the real person).", ("low poly scale", "figure height"), 1.0, .4, 1.6),
    _s("head_size", "Low poly head size", "bigger head", "smaller head", aliases=("big head", "bobblehead")),
    _s("eye_size", "Low poly eye size", "bigger eyes", "smaller eyes", aliases=("big eyes", "cartoon eyes")),
    choice("low_poly.eye_style", "Low poly eye style", S, G, "auto", [
        ("auto", "What suits the design"), ("iris", "White with iris"), ("anime", "Anime: large iris with highlights"), ("oval", "Dark ovals"), ("dot", "Dots"), ("half", "Half closed, cool"), ("pixel", "Square, like pixels")],
        "How the eyes are drawn. All of them blink and look around.", ("cartoon eye style", "anime eyes", "dot eyes", "pixel eyes"), A),
    _s("nose", "Low poly nose size", "bigger nose", "hardly any nose", aliases=("cartoon nose",)),
    _s("brow_size", "Low poly brow size", "bolder brows", "finer brows"),
    _s("likeness", "Likeness", "the person's features exaggerated", "a plain, neutral face", "How strongly nose, jaw, lips, eyes and brows of the person show in the simple face.", ("caricature", "exaggerate features")),
    _s("face_detail", "Low poly face detail", "blush, lips, lines and freckles", "a clean, empty face", "How much is painted on the face.", ("cartoon face detail",), 1.0, 0.0, 1.5),
    choice("low_poly.attitude", "Low poly attitude", S, G, "auto", [
        ("auto", "One that suits the person"), ("neutral", "Neutral"), ("friendly", "Friendly"), ("cheerful", "Cheerful"), ("gentle", "Gentle"), ("confident", "Confident, half a smile"), ("determined", "Determined"), ("serious", "Serious"), ("grumpy", "Grumpy"),
        ("curious", "Curious, one brow up"), ("sly", "Sly"), ("shy", "Shy"), ("worried", "Worried"), ("sleepy", "Sleepy"), ("surprised", "Surprised")], "The look on the resting face of the low poly figure. All face shapes still work on top of it.",
        ("resting face", "mood of the face", "default expression", "personality"), A),
    _s("shoulders", "Low poly shoulder width", "broader shoulders", "narrower shoulders"),
    _s("limbs", "Low poly limb thickness", "chunky arms and legs", "thin arms and legs", aliases=("chunky", "noodle limbs")),
    _s("leg_length", "Low poly leg length", "longer legs", "shorter legs"),
    _s("hands", "Low poly hand size", "bigger hands", "smaller hands", aliases=("big hands",)),
    _s("feet", "Low poly foot size", "bigger feet and shoes", "smaller feet and shoes", aliases=("big feet",)),
    choice("low_poly.fingers", "Low poly fingers", S, G, "auto", [("auto", "What suits the budget"), ("mitten", "Mitten and thumb"), ("three", "Thumb, index finger, the rest together"), ("four", "Thumb and three fingers"), ("five", "All five fingers")], "How many finger groups are modelled. All finger bones work in every case.", ("cartoon fingers", "mitten hands"), A),
    _s("facets", "Facets", "flat faces, crisp planes", "smooth and round", "0 = smooth shading, 1 = every face flat.", ("flat shading", "faceted", "smooth shading"), .35, 0.0, 1.0),
    integer("low_poly.tones", "Colour tones", S, G, 0, 0, 6, "0 = soft painted gradients, 1 = one flat colour, 2 to 6 = that many steps from shade to light, like cel shading.", ("cel shading", "toon shading", "colour steps", "number of colors"), A),
    _s("light", "Painted light", "strong painted shade and light", "flat colours", "Soft shadows and light that are part of the colours, so the figure looks good without any lighting.", ("baked light", "painted shading", "baked occlusion"), 1.0, 0.0, 1.6),
    choice("low_poly.mood", "Palette", S, G, "natural", [
        ("natural", "Natural, a little fresher"), ("vivid", "Vivid"), ("pastel", "Pastel"), ("earthy", "Earthy"), ("sunset", "Sunset"), ("moonlight", "Moonlight"), ("candy", "Candy"), ("retro", "Retro"), ("noir", "Noir"), ("toxic", "Toxic")], "Moves all colours into one mood.", ("colour palette", "color mood", "palette mood"), A),
    _s("cloth_volume", "Low poly cloth volume", "thicker, puffier clothes", "thin clothes", "How far clothes stand off the body.", ("puffy clothes",)),
    _s("hair_volume", "Low poly hair volume", "bigger hair", "flatter hair"),
    _s("hair_locks", "Low poly hair locks", "deeper locks and points", "one smooth shape", "How strongly the hair is cut into planes.", ("hair chunks",)),
    _s("outline", "Outline", "thick outline", "no outline", "A dark line around the figure, made of turned-over faces: works in every engine without post effects. Doubles the triangles.", ("inverted hull", "toon outline", "ink line"), 0.0, 0.0, 1.0),
    color("low_poly.outline_color", "Outline colour", S, G, "", "Empty = nearly black.", ("ink colour",), A),
]
