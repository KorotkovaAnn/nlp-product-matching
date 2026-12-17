"""Extract explicit attributes from one short product name, independently of its pair."""

import re

from experiments.e0.run import normalize


VALUE = r"\d+(?:\.\d+)?"
THREAD = re.compile(rf"(?<![\w/-])[мm]\s*({VALUE})(?:х({VALUE}))?(?:х({VALUE}))?(?!\w|\.\d)")
FASTENER = re.compile(r"\b(?:болт|винт|шпилька|зажим|гайка|метчик|плашка|резьба|штуцер)\b")
DIAMETER = re.compile(
    rf"(?<!\w)(?:ф|ø|⌀|диам(?:етр)?\.?|d)\s*-?\s*({VALUE})(?:х([фø⌀]?)({VALUE}))?"
    r"(?:\s*(мм|см))?(?!\w|\.\d)"
)
DIMENSIONS = re.compile(rf"(?<![\w.])({VALUE}(?:х{VALUE}){{1,3}})\s*(мм|см|м)?(?!\w)")
STANDARD = re.compile(r"(?<!\w)(гост(?:\s+р)?|ту|iso|din)\s*(\d+(?:[.-]\d+)*)(?!\w)")
SERIAL = re.compile(
    r"\b(?:с\s*/\s*н|s\s*/\s*n|серийный номер|заводской номер|зав\.?\s*no)"
    r"\s*(?:no|:)?\s*((?=[\w-]*\d)[\w-]+)"
)
INVENTORY = re.compile(
    r"(?:\bинв(?:ентарный номер|\.?\s*no)\s*([\w-]+)|"
    r"\(\s*([а-яa-z]{0,3}0\d{4,}|[а-яa-z]{1,3}-\d{2}-\d{4,})\s*\)\s*$)"
)
SIZE = re.compile(
    rf"\b(?:размер|р-р)\s*[:.]?\s*({VALUE}(?:[-/]{VALUE})*|x{{0,3}}[ls]|m)(?!\w|\.\d)"
)
QUANTITIES = {
    "плотность": ("г/м2", "кг/м3"), "размер": ("мм", "см", "мкм"),
    "объем": ("мл", "л"), "масса": ("мг", "кг", "г"), "мощность": ("квт", "вт"),
    "напряжение": ("кв", "в"), "ток": ("ма", "а"), "давление": ("мпа", "бар"),
    "сопротивление": ("ком", "ом"), "память": ("гб", "тб"), "количество": ("шт",),
    "срок": ("мес",), "процент": ("%",),
}
UNIT_KIND = {unit: kind for kind, units in QUANTITIES.items() for unit in units}
MEASURE = re.compile(rf"(?<![\w.])({VALUE})\s*({'|'.join(UNIT_KIND)})(?!\w)")
DRAWING = re.compile(
    r"(?<!\w)(?:[а-яa-z]{1,5}(?:\d+[а-яa-z]+)?\s*)?\d+(?:\.\d+){2,}[а-яa-z]*"
    r"(?:-[\w]+)*(?!\w)"
)
MODEL = re.compile(
    r"(?<![\w.])(?:[а-яa-z]{1,12}-?\d+[а-яa-z\d]*(?:[./-][а-яa-z\d]+)*"
    r"|\d{3,}(?:-\d{2,})+[а-яa-z]*)(?!\w)"
)
COLOR = re.compile(
    r"\b(?:черн|бел|красн|зелен|желт|сер|голуб|оранжев|коричнев|бордов|син)"
    r"(?:ый|ий|ая|яя|ое|ее|ые|ие|ого|его)\b|"
    r"\b(?:black|white|red|green|yellow|blue|cyan|magenta|gray|grey)\b"
)
MATERIAL = re.compile(
    r"\b(?:сталь(?:\s+[а-яa-z]*\d+[а-яa-z\d]*)?|нерж|пвх|мдф|лдсп|дсп|"
    r"полиэтилен|полиуретан|резина|латекс|epdm|fpm|nbr|\d{1,2}х\d+н\d+[а-я]*)\b"
)


def extract_attributes(name):
    text = normalize(name)
    fields = {}

    def add(key, value):
        values = fields.setdefault(key, [])
        if value not in values:
            values.append(value)

    # Reserve matched spans so that a serial, standard or thread is not also a model.
    for pattern, kind in ((SERIAL, "серийный номер"), (INVENTORY, "учетный номер"),
                          (STANDARD, "стандарт"), (SIZE, "размер")):
        for match in pattern.finditer(text):
            add(kind, " ".join(part for part in match.groups() if part))
        text = pattern.sub(" ", text)

    def thread_field(match):
        diameter, second, third = match.groups()
        if not second and not FASTENER.search(text):
            return match.group()
        add("резьба", "м" + diameter)
        if third:
            add("шаг", second + " мм")
            add("длина", third + " мм")
        elif second and re.search(r"\b(?:болт|винт|шпилька)\b", text) and float(second) > 4:
            add("длина", second + " мм")
        elif second and re.search(r"\b(?:гайка|метчик|плашка)\b", text):
            add("шаг", second + " мм")
        elif second:
            add("обозначение резьбы", match.group().replace(" ", ""))
        return " "

    text = THREAD.sub(thread_field, text)

    for match in DIAMETER.finditer(text):
        unit = " " + match[4] if match[4] else ""
        add("диаметр", match[1] + unit)
        if match[3]:
            add("размеры", match[1] + "х" + match[3] + unit)
        if match[2]:
            add("диаметр", match[3] + unit)
    text = DIAMETER.sub(" ", text)
    for match in DIMENSIONS.finditer(text):
        add("размеры", match[1] + (" " + match[2] if match[2] else ""))
    text = DIMENSIONS.sub(" ", text)
    for match in MEASURE.finditer(text):
        add(UNIT_KIND[match[2]], f"{match[1]} {match[2]}")
    text = MEASURE.sub(" ", text)
    if re.search(r"\bб\s*/\s*у\b", text):
        add("состояние", "б/у")
    for match in COLOR.finditer(text):
        add("цвет", match.group())
    for side in re.findall(r"\b(?:лев|прав)(?:ый|ая|ое|ые)\b", text):
        add("сторона", side)
    for match in MATERIAL.finditer(text):
        add("материал", match.group())
    text = MATERIAL.sub(" ", text)
    for match in DRAWING.finditer(text):
        add("обозначение", match.group().replace(" ", ""))
    text = DRAWING.sub(" ", text)
    for match in MODEL.finditer(text):
        add("маркировка", match.group())
    return fields
