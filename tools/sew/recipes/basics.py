"""The six garments the engine was built with. Good starting points for new ones."""
from ..families import jeans, shirt, top

top("tshirt", "T-shirt", who="male", fit="regular", main=dict(fabric="jersey", color="#dcdad4"), info=dict(tags=["tee", "crew neck", "casual", "cotton", "short sleeve", "basic"]))
jeans("jeans", "Jeans", who="male", fit="slim", info=dict(tags=["denim", "trousers", "pants", "casual", "blue jeans"]))
shirt("dress_shirt", "Dress shirt", who="male", fit="slim", main=dict(fabric="poplin", color="#e9edf2"), info=dict(tags=["shirt", "formal", "business", "button up", "white shirt", "collar", "long sleeve"]))
