"""The feature sets compared in the paper."""
from .encoders import CNN_NAMES

FUSION = "clip+ram_join_c_10"
MAIN = [*CNN_NAMES, "clip", "ram_join_c_10", "clip+ram_join_s_10", FUSION]
TAG_COUNTS = [3, 5, 7, 10]
TEXT = [f"ram_{how}_{encoder}_{n}"
        for how in ("join", "avg", "max") for encoder in ("c", "s") for n in TAG_COUNTS]
SIZES = [4, 8, 12, 16, 20]


def suite(name, max_images):
    """List of (feature spec, images per album)."""
    suites = {
        "main": [(s, max_images) for s in MAIN],
        "text": [(s, max_images) for s in TEXT],
        "size": [(FUSION, n) for n in SIZES],
    }
    return suites[name]
