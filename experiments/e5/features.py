"""Symmetric attribute comparisons for the E5 cross-encoder."""

import re
from decimal import Decimal

from experiments.e0.run import normalize
from experiments.e4.attributes import QUANTITIES, extract_attributes


FIELDS = tuple(dict.fromkeys((
    "артикул", "единица", "серийный номер", "учетный номер", "стандарт",
    "резьба", "шаг", "длина", "обозначение резьбы", "диаметр", "размеры",
    *QUANTITIES, "состояние", "цвет", "сторона", "материал", "обозначение", "маркировка",
)))
FEATURE_NAMES = [f"{key}_{state}" for key in FIELDS for state in ("match", "conflict")]
MEASURED = set(QUANTITIES) | {"длина", "шаг", "диаметр", "размеры"}
MEASUREMENT = re.compile(r"(\d+(?:\.\d+)?(?:х\d+(?:\.\d+)?)*)\s*(\S*)")


def relation(key, left, right):
    """Compare like quantities only. Partial overlap and missing values are unknown."""
    if not left or not right:
        return "unknown"
    if left == right:
        return "match"
    if key in MEASURED:
        # Keep identifiers as text. For quantities, 11 and 11.0 have the same value.
        a = MEASUREMENT.fullmatch(left[0])
        b = MEASUREMENT.fullmatch(right[0])
        if len(left) != 1 or len(right) != 1 or not a or not b or a[2] != b[2]:
            return "unknown"
        x = tuple(map(Decimal, a[1].split("х")))
        y = tuple(map(Decimal, b[1].split("х")))
        if len(x) != len(y):
            return "unknown"
        return "match" if x == y else "conflict"
    if set(left) == set(right):
        return "match"
    return "conflict" if set(left).isdisjoint(right) else "unknown"


def compare(row):
    cards = []
    for side in "ab":
        fields = extract_attributes(row[f"name_{side}"])
        for column, key in (("unit", "единица"), ("article", "артикул")):
            value = normalize(row[f"{column}_{side}"])
            if value:
                fields[key] = [value]
        cards.append(fields)
    left, right = cards
    states = {key: relation(key, left.get(key), right.get(key)) for key in FIELDS}
    # Unknown is encoded as (0, 0), match as (1, 0), conflict as (0, 1).
    vector = [float(states[key] == state) for key in FIELDS for state in ("match", "conflict")]
    return vector, {"pair_id": row["pair_id"], "a": left, "b": right,
                    "relations": {k: v for k, v in states.items() if k in left or k in right}}
