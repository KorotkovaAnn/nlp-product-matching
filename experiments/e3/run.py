"""E3: frozen local BGE reranker. Choose decision thresholds on validation only."""

import argparse
import csv
import hashlib
import json
import time
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
import transformers
from tqdm.auto import tqdm
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2

DEFAULT_MODEL = Path.home() / "bge-reranker-v2-m3"
TARGET = .99


def model_files(path):
    hashes = {}
    for name in ("model.safetensors", "config.json", "tokenizer.json",
                 "tokenizer_config.json", "special_tokens_map.json", "sentencepiece.bpe.model"):
        with (path / name).open("rb") as stream:
            hashes[name] = hashlib.file_digest(stream, "sha256").hexdigest()
    return hashes


@torch.inference_mode()
def score(rows, tokenizer, model, args):
    started = time.monotonic()
    # Same input fields, normalization, canonical order and length limit as E2.
    pairs = [sorted(e2.card(row, side) for side in "ab") for row in rows]
    tokens = tokenizer(pairs, padding=False, truncation=False)
    lengths = [len(seq) for seq in tokens["input_ids"]]
    order = np.argsort(lengths, kind="stable")
    scores = np.empty(len(rows), dtype=np.float64)
    for offset in tqdm(range(0, len(rows), args.batch_size), unit="batch"):
        indices = order[offset:offset + args.batch_size]
        inputs = tokenizer([pairs[i] for i in indices], padding=True, truncation="longest_first",
                           max_length=e2.MAX_LENGTH, return_tensors="pt")
        logits = model(**inputs.to(args.device)).logits
        if logits.shape != (len(indices), 1):
            raise ValueError(f"Expected one relevance logit per pair, got {logits.shape}")
        scores[indices] = logits[:, 0].float().cpu().numpy()
    if not np.isfinite(scores).all():
        raise ValueError("Non-finite BGE scores")
    return scores, {"seconds": time.monotonic() - started, "pairs": len(rows),
                    "truncated": sum(n > e2.MAX_LENGTH for n in lengths)}


def select(scores, truth):
    # Enumerate distinct partitions including empty classes. Never split equal scores.
    values = np.unique(scores)
    cuts = np.r_[np.nextafter(values[0], -np.inf), (values[1:] + values[:-1]) / 2,
                 np.nextafter(values[-1], np.inf)]
    i, j = np.triu_indices(len(cuts))
    low, high = cuts[i], cuts[j]
    macro = np.zeros(len(low))
    for label, pred in ((e0.N, scores < low[:, None]),
                        (e0.REVIEW, (scores >= low[:, None]) & (scores < high[:, None])),
                        (e0.D, scores >= high[:, None])):
        actual = truth == label
        hits = pred[:, actual].sum(axis=1)
        macro += 2 * hits / np.maximum(1, actual.sum() + pred.sum(axis=1)) / 3
    best = np.lexsort((low, high, macro))[-1]
    # Highest coverage subject to the project precision goal; abstain if infeasible.
    accepted = scores >= cuts[:, None]
    counts = accepted.sum(axis=1)
    correct = accepted[:, truth == e0.D].sum(axis=1)
    eligible = np.flatnonzero((counts > 0) & (correct >= TARGET * counts))
    return {"low": float(low[best]), "high": float(high[best]),
            "high_precision": float(cuts[eligible[0]]) if len(eligible) else None}


def evaluate(output, split, rows, scores, timing, config, thresholds):
    truth = np.array([row["label"] for row in rows])
    rules = [(None, "")] * len(rows)
    predicted = e0.predict(scores, rules, thresholds["low"], thresholds["high"])
    report = e0.metrics(truth, predicted, scores, rules)
    cut = thresholds["high_precision"]
    flagged = scores >= cut if cut is not None else np.zeros(len(rows), dtype=bool)
    accepted = int(flagged.sum())
    hits = int((flagged & (truth == e0.D)).sum())
    metadata = {split: report, "experiment": "E3-BGE", "config": config,
                "labels_in_matrix_order": e0.LABELS, "thresholds": thresholds,
                "inference": timing, "high_precision": {
                    "target": TARGET, "accepted": accepted, "correct": hits,
                    "precision": hits / accepted if accepted else None,
                    "recall": hits / int((truth == e0.D).sum())}}
    if split == "gold":
        metadata["gold_sha256"] = digest(GOLD)
    records = [{
        "pair_id": row["pair_id"], "actual": row["label"], "predicted": label,
        "bge_logit": float(logit), "high_precision_duplicate": bool(flag),
        **{key: row[key] for key in ("name_a", "name_b", "unit_a", "unit_b",
                                     "article_a", "article_b")},
    } for row, label, logit, flag in zip(rows, predicted, scores, flagged, strict=True)]
    output.mkdir(parents=True, exist_ok=False)
    errors = [r for r in records if r["actual"] != r["predicted"]]
    for name, items in (("predictions", records), ("errors", errors)):
        with (output / f"{name}.csv").open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=records[0].keys(), delimiter=";")
            writer.writeheader()
            writer.writerows(items)
    (output / "metrics.json").write_text(json.dumps(metadata, ensure_ascii=False, indent=2,
                                                   allow_nan=False) + "\n", encoding="utf-8")
    print(f"{split} | Macro F1 {report['macro avg']['f1-score']:.2%} | "
          f"ошибок {len(errors)} из {len(rows)} | {timing['seconds']:.1f} с", flush=True)
    for key in e0.LABELS:
        v = report[key]
        print(f"{key:16} P {v['precision']:.2%}  R {v['recall']:.2%}  F1 {v['f1-score']:.2%}")
    print("Режим высокой точности:", metadata["high_precision"], flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--device", choices=["cpu", "mps", "cuda"], default="cpu")
    parser.add_argument("--batch-size", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--with-gold", action="store_true")
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Use saved validation thresholds")
    args = parser.parse_args()
    if args.batch_size <= 0:
        parser.error("Batch size must be positive")
    train, validation, inputs = e2.load_splits()
    config = {"model": args.model.name, "files": model_files(args.model),
              "input_sha256": inputs, "code_sha256": digest(Path(__file__)),
              "e2_sha256": digest(Path(e2.__file__)), "device": args.device,
              "torch": torch.__version__, "transformers": transformers.__version__,
              "batch_size": args.batch_size, "max_length": e2.MAX_LENGTH,
              "scoring": "single logit, sorted E2 cards, frozen model",
              "selection": "max validation macro F1; ties: higher high, then higher low"}
    tokenizer = AutoTokenizer.from_pretrained(args.model, local_files_only=True)
    model, info = AutoModelForSequenceClassification.from_pretrained(
        args.model, local_files_only=True, use_safetensors=True, output_loading_info=True)
    if any(info.values()) or model.config.num_labels != 1:
        raise ValueError(f"Expected complete BGE reranker weights: {info}")
    model.to(args.device).eval()
    run = args.gold or layout.results("e3") / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    print(f"E3 | {args.model} | {args.device} | {run}", flush=True)
    if not args.gold:
        scores, timing = score(validation, tokenizer, model, args)
        thresholds = select(scores, np.array([r["label"] for r in validation]))
        print("Пороги на validation:", thresholds)
        evaluate(run, "validation", validation, scores, timing, config, thresholds)
    if args.with_gold or args.gold:
        saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
        if saved["config"] != config:
            raise ValueError("BGE model, code, inputs or runtime differ from validation")
        reference = json.loads((e0.RESULTS / "gold/metrics.json").read_text(encoding="utf-8"))
        if digest(GOLD) != reference["gold_sha256"]:
            raise ValueError("Gold differs from the original E0 evaluation")
        rows = read_gold()
        if e0.documents(rows).keys() & e0.documents(train + validation).keys():
            raise ValueError("Gold overlaps train or validation")
        scores, timing = score(rows, tokenizer, model, args)
        evaluate(run / "gold", "gold", rows, scores, timing, config, saved["thresholds"])


if __name__ == "__main__":
    main()
