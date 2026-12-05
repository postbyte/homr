"""
Describes what the decoder read for every staff of a page as one JSON line,
including the probabilities of the decoder and the position of the staffs.
"""

import json
from collections.abc import Sequence
from typing import Any, Protocol

import numpy as np

from homr.point_mapping import PointMapping
from homr.transformer.vocabulary import EncodedSymbol
from homr.type_definitions import NDArray

reading_version = 1
line_prefix = "Reading JSON:"


class _StaffBox(Protocol):
    min_x: float
    max_x: float
    min_y: float
    max_y: float


# (system, staff index in the system, part, the staff, the decoded tokens)
ReadingEntry = tuple[int, int, int, _StaffBox, Sequence[EncodedSymbol]]


def chosen_probability(logits: NDArray) -> float:
    """
    The softmax probability of the most likely class, logits are the values of one step.
    """
    values = np.asarray(logits, dtype=np.float64).reshape(-1)
    shifted = values - np.max(values)
    return round(float(1.0 / np.exp(shifted).sum()), 4)


def _box(staff: _StaffBox, page_to_input_image: PointMapping) -> list[int]:
    corners = [
        page_to_input_image((x, y))
        for x in (staff.min_x, staff.max_x)
        for y in (staff.min_y, staff.max_y)
    ]
    xs = [c[0] for c in corners]
    ys = [c[1] for c in corners]
    return [int(round(min(xs))), int(round(min(ys))), int(round(max(xs))), int(round(max(ys)))]


def _token(symbol: EncodedSymbol) -> dict[str, Any]:
    xy = symbol.image_coordinates
    return {
        "rhythm": symbol.rhythm,
        "pitch": symbol.pitch,
        "lift": symbol.lift,
        "articulation": symbol.articulation,
        "slur": symbol.slur,
        "position": symbol.position,
        "xy": None if xy is None else [int(round(xy[0])), int(round(xy[1]))],
        "p": None if symbol.probabilities is None else dict(symbol.probabilities),
    }


def build_reading(
    entries: Sequence[ReadingEntry], fallback: bool, page_to_input_image: PointMapping
) -> dict[str, Any]:
    """
    entries are (system, staff, part, staff, tokens), the system and staff are the indices
    of the staff on the page as detected.
    """
    staffs = [
        {
            "system": system,
            "staff": index,
            "part": part,
            "box": _box(staff, page_to_input_image),
            "tokens": [_token(symbol) for symbol in tokens],
        }
        for system, index, part, staff, tokens in sorted(entries, key=lambda e: (e[0], e[1]))
    ]
    return {"version": reading_version, "fallback": fallback, "staffs": staffs}


def to_line(reading: dict[str, Any]) -> str:
    return json.dumps(reading, separators=(",", ":"))
