"""Build reproducible positive pairs from E6 training cards only."""

import csv
import json
import random
import re
from collections import Counter, defaultdict
from pathlib import Path

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import digest
from experiments.e2 import run as e2
from experiments.e5 import features
from experiments.e6 import mine, run as e6

HERE = layout.results("e7") / "prepared"
EXTRA = (layout.DATA if layout.PUBLIC else HERE) / "synthetic_positives.csv"
MANIFEST = layout.PUBLIC_INPUTS if layout.PUBLIC else HERE / "augmentation.json"
PER_KIND = 13
KINDS = ("сокращение", "единица", "порядок слов", "опечатка")
ABBREVIATIONS = {"размер": "р-р", "комплект": "компл.", "модель": "мод.",
                 "диаметр": "диам.", "длина": "дл.", "ширина": "шир."}
UNITS = {"мм": "mm", "см": "cm", "кг": "kg", "мл": "ml", "кВт": "kW", "Вт": "W"}
# Restrict reordering to a noun and its own modifier, and typos to generic nouns.
PHRASES = {
    "автошина всесезонная", "аккумулятор стартерный", "батарейка щелочная",
    "бинт стерильный", "бокорезы комбинированные", "ботинки кожаные",
    "боты диэлектрические", "бумага наждачная", "ведро пожарное",
    "вентилятор настольный", "вкладыши коренные", "вкладыши шатунные",
    "вода питьевая", "выключатель дифференциальный", "гайка корончатая",
    "гайка накидная", "галоши диэлектрические", "гель антисептический",
    "жилет сигнальный", "ключ рожковый", "ключ гаечный", "костюм зимний",
    "мешок спальный", "пена монтажная", "ручка шариковая", "сода кальцинированная",
    "стол письменный", "тумба приставная", "перчатки резиновые",
}
NOUNS = set("""автошина аккумулятор бокорезы ботинки вентилятор вкладыши втулка
    выключатель генератор изолента картридж компьютер конденсатор коммутатор
    манжета микросхема монитор напильник перчатки переходник плоскогубцы
    подшлемник принтер пружина радиостанция резистор рукавицы сверло сальник
    смазка стеллаж телефон трубка фильтр шплинт электрод""".split())


def variants(name):
    match = re.search(r"\b(" + "|".join(ABBREVIATIONS) + r")\b", name, re.I)
    if match:
        yield KINDS[0], name[:match.start()] + ABBREVIATIONS[match[0].lower()] + name[match.end():]
    match = re.search(r"(?<=\d)\s*(" + "|".join(UNITS) + r")\b", name)
    if match:
        yield KINDS[1], name[:match.start()] + " " + UNITS[match[1]] + name[match.end():]
    match = re.match(r"([А-Яа-яёЁ]+)\s+([а-яё]+)(?=\s|$|,)", name)
    if match and " ".join(match.groups()).lower() in PHRASES:
        yield KINDS[2], f"{match[2].capitalize()} {match[1].lower()}" + name[match.end():]
    word = name.split()[0].lower()
    if word in NOUNS:
        i = len(word) // 2 - 1
        if name[i] != name[i + 1]:
            yield KINDS[3], name[:i] + name[i + 1] + name[i] + name[i + 2:]


def pair(card, kind, variant):
    row_id = card["row_id"]
    row = {f"{k}_{side}": card[v] for k, v in mine.COLUMNS.items() for side in "ab"}
    row.update(pair_id=f"SP-{row_id}", label=e0.D, label_ru="Дубль",
               label_source="synthetic_positive", reason=kind, row_id_b=f"SYN-{row_id}",
               code_b="", name_b=variant, full_name_b="")
    return row


def signature(name):
    return e0.tokens(e0.normalize(name))


def generate(train, validation):
    with mine.CATALOG.open(encoding="utf-8-sig", newline="") as stream:
        catalog = {r["row_id"]: r for r in csv.DictReader(stream, delimiter=";")}
    held = set(e0.documents(validation)) | mine.gold_ids()
    groups = mine.components(catalog)
    blocked = {groups[i] for i in held}
    sources = e0.documents(train)
    excluded = set(mine.near_holdout(catalog, held, sources))
    reserved = {signature(catalog[i]["Наименование"]) for i in held}
    known = {signature(c["Наименование"]) for c in catalog.values()}
    pool = defaultdict(list)
    for i, original in sources.items():
        card = catalog[i]
        name = card["Наименование"].strip()
        if (not name or i in excluded or groups[i] in blocked or original in reserved
                or mine.EXCLUDE.search(e0.normalize(name)) or signature(name) != original):
            continue
        for kind, variant in variants(name):
            if signature(variant) in known:
                continue
            row = pair(card, kind, variant)
            if "conflict" not in features.compare(row)[1]["relations"].values():
                pool[kind].append(row)

    rng = random.Random(e2.SEED)
    selected, used, families = [], set(), Counter()
    for kind in KINDS:
        rng.shuffle(pool[kind])
        stems = Counter()
        for row in pool[kind]:
            original, variant = signature(row["name_a"]), signature(row["name_b"])
            stem = original.split()[0]
            if (original in used or variant in used or families[stem] >= 2 or stems[stem]
                    or not row["unit_a"]):
                continue
            selected.append(row)
            used.update((original, variant))
            stems[stem] += 1
            families[stem] += 1
            if len(stems) == PER_KIND:
                break
        if len(stems) != PER_KIND:
            raise ValueError(f"{kind}: found only {len(stems)} distinct product types")
    return selected


def metadata():
    if layout.PUBLIC:
        layout.check_public_inputs()
        return {"source": "public", "extra_sha256": digest(EXTRA)}
    return json.loads(MANIFEST.read_text(encoding="utf-8"))


def validate(extra, train, validation):
    sources = e0.documents(train)
    held = set(e0.documents(validation)) | mine.gold_ids()
    seen = set()
    counts = Counter()
    for row in extra:
        i, j = row["row_id_a"], row["row_id_b"]
        a, b = row["name_a"], row["name_b"]
        # Infer the edit from the two public names, without a private reason column.
        kind = next((k for k, text in variants(a.strip()) if text == b), None)
        counts[kind] += 1
        if (row["label"] != e0.D or not kind
                or (not layout.PUBLIC and (row["label_source"] != "synthetic_positive"
                                           or row["reason"] != kind))
                or sources.get(i) != signature(a) or j != f"SYN-{i}" or j in sources
                or {i, j} & held
                or any(row[f"{f}_a"] != row[f"{f}_b"] for f in ("unit", "article"))
                or e0.NUMBER.findall(e0.normalize(a)) != e0.NUMBER.findall(e0.normalize(b))
                or e2.card(row, "a") == e2.card(row, "b")
                or {signature(a), signature(b)} & seen):
            raise ValueError(f"Invalid augmentation: {row['pair_id']}")
        seen.update((signature(a), signature(b)))
    if counts != Counter({k: PER_KIND for k in KINDS}):
        raise ValueError("Unexpected augmentation mix")


def main():
    if layout.PUBLIC:
        layout.check_public_inputs()
        print(f"Используются готовые синтетические пары {EXTRA}.")
        return
    HERE.mkdir(parents=True, exist_ok=True)
    train, validation, hashes = e6.load_splits()
    extra = generate(train, validation)
    validate(extra, train, validation)
    with EXTRA.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(train[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(extra)
    info = {"seed": e2.SEED, "inputs": hashes, "generator_sha256": digest(Path(__file__)),
            "extra_sha256": digest(EXTRA), "counts": dict(Counter(r["reason"] for r in extra))}
    MANIFEST.write_text(json.dumps(info, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("Синтетические дубли:", info["counts"])


if __name__ == "__main__":
    main()
