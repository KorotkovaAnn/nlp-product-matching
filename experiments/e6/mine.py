"""Mine real hard negatives for E6 using the frozen E5 checkpoint."""

import argparse
import csv
import json
import re
from collections import Counter, defaultdict
from decimal import Decimal
from itertools import combinations
from pathlib import Path

import torch
from openpyxl import load_workbook
from rapidfuzz.fuzz import ratio

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest
from experiments.e2 import run as e2
from experiments.e4 import attributes
from experiments.e5 import run as e5


HERE = layout.results("e6") / "prepared"
CATALOG = e0.DATA.parent / "nomenclature_for_matching.csv"
EXTRA = (layout.DATA if layout.PUBLIC else HERE) / "hard_negatives.csv"
MANIFEST = layout.PUBLIC_INPUTS if layout.PUBLIC else HERE / "mining.json"
COLUMNS = {
    "row_id": "row_id", "code": "Код", "name": "Наименование",
    "full_name": "НаименованиеПолное", "article": "Артикул", "unit": "ЕдиницаИзмерения",
    "item_type": "ВидНоменклатуры", "product_group": "ТоварнаяГруппа",
}
EXCLUDE = re.compile(
    r"\b(?:инв|инвентарн\w*|серийн\w*|заводской номер|с\s*/\s*н|s\s*/\s*n|б\s*/\s*у|"
    r"мес\w*|каб\.|no\s*\d|гв)\b|\(\s*[а-яa-z-]*\d{5,}\s*\)|"
    r"\b[авекмнорстух]\d{3}[авекмнорстух]{2}\d{2,3}\b"
)
NUMBER = r"\d+(?:\.\d+)?"
PATTERNS = {
    "габариты": re.compile(rf"(?<![\w.]){NUMBER}(?:х{NUMBER}){{1,3}}(?:\s*мм)?(?!\w|\.\d)"),
    "резьба": re.compile(rf"(?<!\w)[мm]\s*{NUMBER}(?:х{NUMBER}){{1,2}}(?!\w|\.\d)"),
    "диаметр": re.compile(rf"(?<!\w)(?:ф|ø|⌀|диаметр)\s*-?\s*{NUMBER}(?![\d.])"),
    "размер": re.compile(r"\b(?:размер|р-р|р:)\s*[:.]?\s*(?:\d{2,3}(?:[-/]\d{2,3})*|x{0,3}[ls]|m)\b"),
    "параметр": re.compile(rf"(?<![\w.]){NUMBER}\s*(?:мм|мкм|см|кг|мл|вт|квт|в|бар|мпа|ом|ком|мом|мкф|пф|гб)\b"),
    "цвет": attributes.COLOR,
    "сторона": re.compile(r"\b(?:лев|прав)(?:ый|ая|ое|ые)\b"),
    "материал": re.compile(r"\b(?:fpm|nbr|epdm|мдф|лдсп|пвх|латекс|полиэтилен)\b"),
    "обозначение": re.compile(r"(?<!\w)[а-яa-z]{2,6}\s*\d+(?:\.\d+){2,}[а-яa-z]*(?:-\w+)*(?!\w)"),
}


def gold_ids():
    if layout.PUBLIC:
        with GOLD.open(encoding="utf-8-sig", newline="") as stream:
            return {r[k] for r in csv.DictReader(stream, delimiter=";")
                    for k in ("row_id_a", "row_id_b")}
    book = load_workbook(GOLD, read_only=True, data_only=True)
    try:
        # Read only row identifiers, never expert labels or gold predictions.
        return {str(value) for row in book["Пары"].iter_rows(
            min_row=6, min_col=9, max_col=10, values_only=True
        ) for value in row}
    finally:
        book.close()


def compact(text):
    return "".join(re.findall(r"[а-яa-z0-9]+", e0.normalize(text)))


def keys(row):
    yield "code", row["Код"]
    article = compact(row["Артикул"])
    if article:
        yield "article", article
    for field in ("Наименование", "НаименованиеПолное"):
        text = re.sub(r"\[компания\s*\d+\]", " ", e0.normalize(row[field]))
        words = re.findall(r"[а-яa-z]+|\d+", text)
        if not words:
            continue
        yield "text", "".join(words)
        yield "bag", tuple(sorted(words))
        if len(words) >= 2:
            yield "shape", tuple("#" if w.isdigit() else w for w in words)
        letters = [w[:8] for w in words if w.isalpha() and len(w) >= 3]
        if len(letters) >= 2:
            yield "family", tuple(letters[:2])
        for token in re.findall(r"(?<!\w)[a-zа-я]{2,}-?\d+[a-zа-я0-9.-]{3,}", text):
            if len(token) >= 8:
                yield "model", compact(token)


def components(catalog):
    # Connect through the full catalog, including rows not selected for mining.
    parent = {i: i for i in catalog}

    def root(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    first = {}
    for i, row in catalog.items():
        for key in keys(row):
            a, b = root(i), root(first.setdefault(key, i))
            if a != b:
                parent[a] = b
    return {i: root(i) for i in catalog}


def grams(row):
    for field in ("Наименование", "НаименованиеПолное"):
        value = compact(re.sub(r"\[компания\s*\d+\]", "", e0.normalize(row[field])))
        for text in {value, re.sub(r"\d+", "#", value)}:
            if len(text) >= 8:
                yield frozenset(text[i:i + 3] for i in range(len(text) - 2))


def near_holdout(catalog, held_out, candidates):
    index = defaultdict(list)
    for signature in {s for i in held_out for s in grams(catalog[i])}:
        for token in signature:
            index[token].append(signature)
    for i in candidates:
        for signature in set(grams(catalog[i])):
            overlap = Counter(other for token in signature for other in index[token])
            n = len(signature)
            if any(k >= 0.74 * (n + len(other) - k) or
                   (k >= 0.91 * min(n, len(other)) and min(n, len(other)) >= 0.74 * max(n, len(other)))
                   for other, k in overlap.items()):
                yield i
                break


def templates(text):
    for kind, pattern in PATTERNS.items():
        for match in pattern.finditer(text):
            raw = match.group()
            if kind == "резьба" and not attributes.FASTENER.search(text):
                continue
            if kind in ("цвет", "сторона"):
                value = re.sub(r"(?:ый|ий|ая|яя|ое|ее|ые|ие|ого|его)$", "", raw)
            elif kind == "обозначение":
                value = tuple(int(n) for n in re.findall(r"\d+", raw))
            elif kind == "материал":
                value = raw
            else:
                if kind == "габариты" and re.search(r"\.\d{3}\b", raw):
                    continue
                value = tuple(Decimal(n) for n in re.findall(NUMBER, raw))
                if not value:
                    value = raw.split()[-1]
            # Keep the unit, separators and surrounding words fixed for measurements.
            if kind == "обозначение":
                slot = re.sub(r"\d+", "#", raw)
            elif kind in ("цвет", "сторона", "материал", "размер"):
                slot = "#"
            else:
                slot = re.sub(NUMBER, "#", raw)
            masked = (text[:match.start()] + "<" + slot + ">" + text[match.end():]).replace(" ", "")
            yield kind, masked, raw, value


def propose(catalog, train, validation):
    held_out = gold_ids() | set(e0.documents(validation))
    used = set(e0.documents(train)) | held_out
    groups = components(catalog)
    blocked = {groups[i] for i in held_out}
    seen_names = {compact(catalog[i]["Наименование"]) for i in used}
    blocks = defaultdict(list)
    names = {}
    for i, row in catalog.items():
        text = e0.normalize(row["Наименование"])
        if (i in used or groups[i] in blocked or not row["ЕдиницаИзмерения"]
                or len(text) < 8 or EXCLUDE.search(text) or compact(text) in seen_names):
            continue
        seen_names.add(compact(text))
        names[i] = text
        for kind, template, raw, value in templates(text):
            blocks[kind, template, row["ЕдиницаИзмерения"]].append((i, raw, value))
    candidates = {}
    for (kind, template, _), items in blocks.items():
        if len(items) < 2:
            continue
        for (a, x, left), (b, y, right) in combinations(items[:40], 2):
            if left == right or catalog[a]["Код"] == catalog[b]["Код"]:
                continue
            if catalog[a]["Артикул"] and compact(catalog[a]["Артикул"]) == compact(catalog[b]["Артикул"]):
                continue
            full = [e0.normalize(catalog[i]["НаименованиеПолное"]) for i in (a, b)]
            if full[0] and full[0] == full[1]:
                continue
            similarity = ratio(names[a], names[b])
            if similarity >= 80:
                candidates.setdefault((a, b), (kind, template, x, y, similarity))
    blocked_ids = set(near_holdout(catalog, held_out, {i for pair in candidates for i in pair}))
    shortlist = []
    counts = Counter()
    for (a, b), (kind, template, x, y, similarity) in sorted(
            candidates.items(), key=lambda item: -item[1][-1]):
        if a in blocked_ids or b in blocked_ids or counts[template] >= 6 or counts[kind] >= 250:
            continue
        if re.search(r"(?<!\d)\d{7,}(?!\d)", template):
            continue
        counts[template] += 1
        counts[kind] += 1
        row = {f"{key}_{side}": catalog[i][field] for i, side in ((a, "a"), (b, "b"))
               for key, field in COLUMNS.items()}
        row.update(pair_id=f"HN-{a}-{b}", kind=kind, template=template, similarity=similarity,
                   reason=f"{kind.capitalize()} — «{x}» и «{y}».")
        shortlist.append(row)
    return shortlist


@torch.inference_mode()
def rank(rows, device):
    metadata = json.loads((layout.latest("e5") / "metrics.json").read_text(encoding="utf-8"))
    path = layout.latest("e5") / "model"
    if metadata["code_sha256"] != e5.code_hashes() or digest(path / "model.safetensors") != metadata["model_sha256"]:
        raise ValueError("Mining requires the original E5 model and feature extractor")
    tokenizer = e5.BertTokenizerFast.from_pretrained(path, local_files_only=True, fix_mistral_regex=False)
    model = e5.FusionModel.from_pretrained(path, local_files_only=True, attn_implementation="eager")
    if model.config.comparison_features != e5.features.FEATURE_NAMES or model.config.id2label != dict(enumerate(e2.LABELS)):
        raise ValueError("Unexpected E5 features or labels")
    model.to(device).eval()
    loader, _ = e5.make_loader(rows, tokenizer, 8)
    scores = torch.cat([model(**batch.to(device)).logits.softmax(-1).cpu() for batch in loader])
    for row, probs in zip(rows, scores, strict=True):
        row["e5_p_duplicate"] = round(probs[e2.LABELS.index(e0.D)].item(), 7)
        row["e5_prediction"] = e2.LABELS[int(probs.argmax())]
    return metadata["model_sha256"]


def select(rows):
    selected = []
    used, templates_seen = set(), set()
    kinds = Counter()
    for row in sorted(rows, key=lambda x: (-x["e5_p_duplicate"], -x["similarity"])):
        if row["e5_prediction"] != e0.D:
            continue
        ids = {row["row_id_a"], row["row_id_b"]}
        if ids & used or row["template"] in templates_seen or kinds[row["kind"]] >= 25:
            continue
        selected.append(row)
        used.update(ids)
        templates_seen.add(row["template"])
        kinds[row["kind"]] += 1
        if len(selected) == 100:
            break
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    args = parser.parse_args()
    if layout.PUBLIC:
        layout.check_public_inputs()
        print(f"Используется готовый набор {EXTRA}. Повторный отбор требует исходного справочника.")
        return
    HERE.mkdir(parents=True, exist_ok=True)
    train, validation, hashes = e2.load_splits()
    with CATALOG.open(encoding="utf-8-sig", newline="") as stream:
        catalog = {row["row_id"]: row for row in csv.DictReader(stream, delimiter=";")}
    rows = propose(catalog, train, validation)
    print("Кандидатов для E5:", len(rows), Counter(row["kind"] for row in rows), flush=True)
    if not rows:
        raise ValueError("Empty candidate set")
    model_hash = rank(rows, args.device)
    selected = select(rows)
    fields = [*train[0], "kind", "similarity", "e5_prediction", "e5_p_duplicate"]
    with EXTRA.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, delimiter=";")
        writer.writeheader()
        for row in selected:
            row.pop("template")
            row.update(label=e0.N, label_ru="Не дубль", label_source="silver_hard_negative")
            writer.writerow(row)
    report = {
        "catalog_sha256": digest(CATALOG), "splits": hashes, "gold_sha256": digest(GOLD),
        "e5_model_sha256": model_hash, "mining_code_sha256": digest(Path(__file__)),
        "extra_sha256": digest(EXTRA), "scored": len(rows), "selected": len(selected),
        "predicted_duplicate_before_dedup": sum(r["e5_prediction"] == e0.D for r in rows),
        "kinds": dict(Counter(r["kind"] for r in selected)),
        "e5_predictions": dict(Counter(r["e5_prediction"] for r in selected)),
    }
    MANIFEST.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
