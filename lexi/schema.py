"""Stable keyword label schema shared by data, training, export, and benchmarks."""

from __future__ import annotations

LABELS: tuple[str, ...] = (
    "O",
    "FOOD",
    "GAME",
    "ANIMAL",
    "PERSON",
    "PLACE",
    "TIME",
    "OBJECT",
    "ITEM",
    "ACTIVITY",
    "EMOTION",
    "OTHER",
)
LABEL_TO_ID = {label: index for index, label in enumerate(LABELS)}
SLOT_TO_LABEL: dict[str, str] = {
    "food": "FOOD",
    "game": "GAME",
    "animal": "ANIMAL",
    "person": "PERSON",
    "place": "PLACE",
    "time": "TIME",
    "object": "OBJECT",
    "item": "ITEM",
    "activity": "ACTIVITY",
    "emotion": "EMOTION",
}

