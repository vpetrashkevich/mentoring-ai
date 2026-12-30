"""An area of the world a search is limited to, as the place resolver (search/places.py) finds it.

The index is filtered by the stored place fields; vector_query.area_filter turns an Area into that filter.
"""

from dataclasses import dataclass


@dataclass(frozen=True)
class Area:
    title: str
    approximate: bool = False   # the area comes from a model's guess, not from the geocoder
    country: str | tuple[str, ...] | None = None   # one code means exactly that country; a tuple, any of them (a country and its territories)
    region: str | None = None
    locality: str | None = None
    box: tuple[float, float, float, float] | None = None   # west, south, east, north
    final: bool = False   # a country: with no photo in it, asking for a better area would not help
    alternatives: tuple["Area", ...] = ()   # the area is any of these (a name shared by several places); the fields above are then unused
