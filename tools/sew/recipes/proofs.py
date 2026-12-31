"""One garment of each of the other families: hood and ribbed bands, pressed pleats, lapels."""
from ..families import jacket, skirt, sweat

sweat("hoodie", "Hoodie", who="male", hood=True, pocket=True, main=dict(fabric="fleece", color="#7f858c"), info=dict(tags=["hoodie", "sweater", "casual", "hooded", "pullover", "streetwear", "pocket"]))
skirt("skirt_pleated", "Pleated skirt", who="female", cloth="suiting", length="mini", flare=.40, pleats=20, thick=.0008, main=dict(fabric="twill", color="#2f3b57"), info=dict(tags=["skirt", "pleated", "tennis skirt", "school", "mini", "preppy"]))
jacket("blazer", "Blazer", who="male", main=dict(fabric="twill", color="#2c3448"), info=dict(tags=["blazer", "suit jacket", "formal", "business", "sport coat", "lapels"]))
