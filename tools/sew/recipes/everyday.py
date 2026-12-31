"""Everyday garments: variations of the families, also examples of how little a new recipe needs."""
from ..families import chinos, joggers, sweat, top

top("tshirt_vneck", "V-neck T-shirt", fit="slim", neck_shape="v", neck_front=.150, band=.016, band_ratio=.92, main=dict(fabric="jersey", color="#39424e"), info=dict(tags=["tee", "v-neck", "casual", "cotton", "short sleeve"]))
top("tshirt_oversized", "Oversized T-shirt", cloth="heavy_jersey", fit="oversized", shoulder_drop=.040, length="shirt", sleeve="elbow", band=.024, main=dict(fabric="jersey", color="#b9b2a3"), info=dict(tags=["tee", "oversized", "streetwear", "boxy", "loose", "cotton"]))
top("longsleeve", "Long-sleeved T-shirt", fit="regular", sleeve="long", main=dict(fabric="jersey", color="#5d6b58"), info=dict(tags=["longsleeve", "tee", "casual", "cotton", "layer", "basic"]))
top("tank_top", "Tank top", fit="slim", sleeve="none", strap=.055, neck_shape="scoop", neck_open=.026, neck_front=.120, neck_back=.050, band=.013, band_ratio=.92, arm_band=0, main=dict(fabric="jersey", color="#efede8"), info=dict(tags=["vest", "sleeveless", "singlet", "summer", "gym", "cotton"]))
top("polo_shirt", "Polo shirt", cloth="heavy_jersey", fit="slim", collar={}, placket=.145, neck_open=.006, collar_ease=.030, main=dict(fabric="pique", color="#27465f"), info=dict(tags=["polo", "collar", "smart casual", "golf", "pique", "short sleeve"]))
chinos(info=dict(tags=["chinos", "trousers", "pants", "smart casual", "khaki", "cotton"]))
chinos("suit_trousers", "Suit trousers", cloth="suiting", crease=True, fit="regular", main=dict(fabric="twill", color="#2c3448"), more=dict(buttons=dict(fabric="plastic", color="#2a2420"), thread=dict(fabric="poplin", color="#1d2230")), info=dict(tags=["suit", "trousers", "formal", "business", "dress pants", "pants"]))
joggers(info=dict(tags=["joggers", "sweatpants", "track pants", "gym", "casual", "loungewear"]))
sweat("sweatshirt_crew", "Sweatshirt", main=dict(fabric="fleece", color="#8c4a3f"), info=dict(tags=["sweater", "crew neck", "pullover", "casual", "jumper"]))
top("dress_tshirt", "T-shirt dress", who="female", slot="one_piece", cloth="heavy_jersey", fit="relaxed", length="thigh", sleeve="short", main=dict(fabric="jersey", color="#33373d"), sim=dict(under=None), info=dict(tags=["dress", "casual", "summer", "jersey", "loose", "tee dress"]))
