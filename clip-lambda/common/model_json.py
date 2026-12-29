"""Reading JSON out of a model's answer."""

import json
import re


def json_object(text: str) -> dict:
    """The first {...} in the model's answer as a dict. Raises ValueError if there is none or it is not JSON."""
    match = re.search(r"\{.*\}", text, re.DOTALL)
    if not match:
        raise ValueError(f"No JSON in the model answer: {text[:100]!r}")
    return json.loads(match.group(0))
