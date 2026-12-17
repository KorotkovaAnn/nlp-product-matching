"""Rebuild E8's unlabelled corpus locally. Persist counts and hashes, not raw texts."""

import csv
import hashlib
import json
import random
from collections import defaultdict
from pathlib import Path

from transformers import BertTokenizerFast

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import digest
from experiments.e2 import run as e2
from experiments.e6 import mine
from experiments.e7 import run as e7

MANIFEST = layout.results("e8") / "prepared" / "corpus.json"
MAX_LENGTH = 64
CONTROL_SIZE = 500


def public_names():
    """A smaller, distinct MLM experiment using only the original public train split."""
    source = layout.DATA / "train_pairs.csv"
    docs = e0.documents(e0.load(source))
    items = sorted({text for text in docs.values() if len(text.split()) >= 2})
    random.Random(e2.SEED).shuffle(items)
    split = max(1, len(items) // 10)
    if split >= len(items):
        raise ValueError("Too few unique training names for MLM")
    # Use the same (id, text) format as the local catalog corpus.
    records = list(enumerate(items))
    return records[split:], records[:split], {
        "source": "public/train_pairs.csv", "train_sha256": digest(source),
        "unique_names": len(items),
    }


def catalog_names(train, validation):
    with mine.CATALOG.open(encoding="utf-8-sig", newline="") as stream:
        catalog = {row["row_id"]: row for row in csv.DictReader(stream, delimiter=";")}
    held = set(e0.documents(validation)) | mine.gold_ids()
    used = e0.documents(train)
    groups = mine.components(catalog)
    blocked = {groups[i] for i in held}
    candidates = [i for i in catalog if i not in used and groups[i] not in blocked]
    near = set(mine.near_holdout(catalog, held, candidates))
    seen = set(used.values()) | set(e0.documents(validation).values())
    seen.update(e0.tokens(e0.normalize(catalog[i]["Наименование"])) for i in held)
    by_group = defaultdict(list)
    for i in candidates:
        if i in near:
            continue
        text = e0.tokens(e0.normalize(catalog[i]["Наименование"]))
        if text in seen or len(text.split()) < 2:
            continue
        seen.add(text)
        by_group[groups[i]].append((i, text))

    # Keep whole product groups together in a separate, fixed MLM diagnostic split.
    order = sorted(by_group)
    random.Random(e2.SEED).shuffle(order)
    control, training = [], []
    for group in order:
        items = by_group[group]
        target = control if len(control) + len(items) <= CONTROL_SIZE else training
        target.extend(items)
    if len(control) != CONTROL_SIZE or not training:
        raise ValueError("Unexpected corpus size")
    return training, control, {
        "catalog_sha256": digest(mine.CATALOG), "catalog_rows": len(catalog),
        "held_ids": len(held), "after_group_and_id_filter": len(candidates),
        "removed_near": len(near),
    }


def build(train, validation):
    training, control, source = public_names() if layout.PUBLIC else catalog_names(train, validation)
    tokenizer = BertTokenizerFast.from_pretrained(e2.MODEL_ID, revision=e2.REVISION,
                                                  local_files_only=True)
    info = {**source, "code_sha256": digest(Path(__file__)),
            "seed": e2.SEED, "backbone": e2.MODEL_ID, "revision": e2.REVISION,
            "max_length": MAX_LENGTH}
    splits = {}
    for key, items in (("train", training), ("control", control)):
        ids = tokenizer([text for _, text in items], return_attention_mask=False,
                        return_token_type_ids=False, add_special_tokens=False)["input_ids"]
        # Truncate content before adding CLS/SEP. Only content can be masked.
        data = [[tokenizer.cls_token_id, *tokens[:MAX_LENGTH-2], tokenizer.sep_token_id]
                for tokens in ids]
        payload = json.dumps([items, data], ensure_ascii=False, separators=(",", ":"))
        info[key] = {"rows": len(items), "tokens": sum(len(x)-2 for x in data),
                     "truncated": sum(len(x) > MAX_LENGTH-2 for x in ids),
                     "sha256": hashlib.sha256(payload.encode()).hexdigest()}
        splits[key] = data
    return tokenizer, splits, info


if __name__ == "__main__":
    train, validation, _ = e7.load_splits()
    _, _, report = build(train, validation)
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    MANIFEST.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(report)
