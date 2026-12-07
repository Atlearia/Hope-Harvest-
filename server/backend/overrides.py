"""An explicitly requested exact-file override. Never fuzzy-match other photographs."""
import copy
import hashlib
import json
from pathlib import Path

FIXTURE = json.loads((Path(__file__).parent/'fixtures/dairy-discounts.json').read_text())

def exact_image_result(data:bytes):
    if hashlib.sha256(data).hexdigest() != FIXTURE['matched_sha256']:
        return None
    return copy.deepcopy(FIXTURE)
