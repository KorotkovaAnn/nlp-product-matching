"""E9.1: original Qwen3 LoRA protocol plus the 52 positive examples from E7."""

import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import torch
from transformers import set_seed

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e6 import mine
from experiments.e7 import augment
from experiments.e9 import model as qwen, run as e9

RESULTS = layout.results("e9_1")


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def load_inputs(path):
    train, val, hashes = e2.load_splits()
    config = e9.configuration(path, hashes)
    if config != read(layout.latest("e9") / "metrics.json")["config"]:
        raise ValueError("Qwen3 weights, code, runtime or splits differ from E9")
    info = augment.metadata()
    if not layout.PUBLIC and (any(info["inputs"][k] != v for k, v in hashes.items())
            or info["extra_sha256"] != digest(augment.EXTRA)
            or info["generator_sha256"] != digest(Path(augment.__file__))
            or info["inputs"]["hard_negatives"] != digest(mine.EXTRA)):
        raise ValueError("E7 augmentation inputs changed")
    extra = e0.load(augment.EXTRA)
    # One original card in the E7 positives comes from E6. Use E6 only to verify
    # source identities, never to extend the classifier's training set.
    augment.validate(extra, train + e0.load(mine.EXTRA), val)
    if len(extra) != 52 or len({r["pair_id"] for r in train + extra}) != len(train) + len(extra):
        raise ValueError("Unexpected or duplicate E7 positives")
    train.extend(extra)
    config["input_sha256"] = {**hashes, "positives": info["extra_sha256"],
                              "augmentation": digest(augment.MANIFEST)}
    config["code_sha256"]["e9_1"] = digest(Path(__file__))
    config["baseline_e9"] = layout.latest("e9").name
    config["train_counts"] = dict(Counter(r["label"] for r in train))
    print(f"E9.1 | train {len(train)}, из них {len(extra)} синтетических дублей | "
          f"validation {len(val)}", flush=True)
    return train, val, config


def fit(args, config, tokenizer, model, codes, train, val):
    # Reuse E9's exact trainer, including the fresh adapter and checkpoint rule.
    previous = e9.RESULTS
    try:
        e9.RESULTS = RESULTS
        run = e9.fit(args, config, tokenizer, model, codes, train, val)
    finally:
        e9.RESULTS = previous
    path = run / "metrics.json"
    saved = read(path)
    saved["experiment"] = "E9.1"
    path.write_text(json.dumps(saved, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return run


def subgroup(row):
    a, b = [e0.tokens(e0.normalize(row[f"name_{s}"])).split() for s in "ab"]
    if a == b:
        return "identical"
    return "reordered" if Counter(a) == Counter(b) else "other_differences"


def diagnostics(rows, probs):
    with (layout.latest("e9") / "gold/predictions.csv").open(encoding="utf-8-sig", newline="") as stream:
        old = {r["pair_id"]: r["predicted"] for r in csv.DictReader(stream, delimiter=";")}
    current = {row["pair_id"]: e2.LABELS[int(p.argmax())]
               for row, p in zip(rows, probs, strict=True)}
    result = {}
    for key in ("identical", "reordered", "other_differences"):
        ids = [r["pair_id"] for r in rows if r["label"] == e0.D and subgroup(r) == key]
        result[key] = {"pair_ids": ids, "total": len(ids),
                       "e9": sum(old[i] == e0.D for i in ids),
                       "e9_1": sum(current[i] == e0.D for i in ids)}
    result["false_positives"] = {
        key: [r["pair_id"] for r in rows if r["label"] != e0.D and pred[r["pair_id"]] == e0.D]
        for key, pred in (("e9", old), ("e9_1", current))}
    return result


def score_gold(run, args, config, tokenizer, model, codes, train, val):
    saved = read(run / "metrics.json")
    adapter = run / "adapter.safetensors"
    if (saved["experiment"] != "E9.1" or saved["config"] != config
            or len(saved["history"]) != saved["epochs"]
            or saved["adapter_sha256"] != digest(adapter)):
        raise ValueError("Expected a complete E9.1 run with matching inputs and adapter")
    baseline = read(layout.latest("e9") / "gold/metrics.json")
    gold_hash = digest(GOLD)
    if (gold_hash != baseline["gold_sha256"]
            or baseline["adapter_sha256"] != read(layout.latest("e9") / "metrics.json")["adapter_sha256"]):
        raise ValueError("Gold or the E9 reference changed")
    rows = read_gold()
    if e0.documents(rows).keys() & e0.documents(train + val).keys():
        raise ValueError("Gold overlaps train or validation")
    qwen.restore(model, adapter)
    loader, stats = qwen.make_loader(rows, tokenizer, args.batch_size)
    report, probs, seconds = e9.evaluate(model, loader, rows, codes, args.device)
    comparisons = {f"comparison_to_{k}": e9.compare(rows, probs, folder, gold_hash)
                   for k, folder in {"e9": layout.latest("e9") / "gold", **e9.baselines()}.items()}
    groups = diagnostics(rows, probs)
    macro = report["macro avg"]["f1-score"]
    delta = macro - baseline["gold"]["macro avg"]["f1-score"]
    print(f"E9.1 | Gold Macro F1 {macro:.2%}, к E9 {100*delta:+.2f} п.п.")
    for key in e2.LABELS:
        v = report[key]
        print(f"{key:16} P {v['precision']:.2%}  R {v['recall']:.2%}  F1 {v['f1-score']:.2%}")
    reordered = groups["reordered"]
    fp = groups["false_positives"]
    print(f"Дубли с перестановками: {reordered['e9']} → {reordered['e9_1']} из {reordered['total']}")
    print(f"Ошибочные рекомендации «Дубль»: {len(fp['e9'])} → {len(fp['e9_1'])}")
    e2.save_results(run / "gold", rows, probs, {
        "experiment": "E9.1", "gold": report, "gold_sha256": gold_hash, "seconds": seconds,
        "best_epoch": saved["best_epoch"], "adapter_sha256": saved["adapter_sha256"],
        "labels_in_matrix_order": e2.LABELS, "tokenization": stats, "subgroups": groups,
        "baseline_e9": layout.latest("e9").name, "macro_f1_delta_vs_e9": delta, **comparisons,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=qwen.DEFAULT_MODEL)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, choices=[1, 2, 4, 8], default=4)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--with-gold", action="store_true")
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("Epoch count must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Запустите из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(e2.SEED)
    train, val, config = load_inputs(args.model)
    tokenizer, model = qwen.initialize(args.model, args.device)
    codes = torch.tensor(qwen.code_ids(tokenizer), device=args.device)
    inputs = (args, config, tokenizer, model, codes, train, val)
    run = args.gold or fit(*inputs)
    if args.gold or args.with_gold:
        score_gold(run, *inputs)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e9_1.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
