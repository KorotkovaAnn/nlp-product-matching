"""E5: concatenate ruBERT's CLS vector and symmetric technical comparisons."""

import argparse
import json
import math
import time
from datetime import datetime
from pathlib import Path

import torch
import transformers
from torch import nn
from tqdm.auto import tqdm
from transformers import (BertModel, BertPreTrainedModel, BertTokenizerFast,
                          get_linear_schedule_with_warmup, set_seed)
from transformers.modeling_outputs import SequenceClassifierOutput

from experiments import paths as layout
from experiments.e0 import run as e0
from experiments.e0.gold import GOLD, digest, read_gold
from experiments.e2 import run as e2
from experiments.e4 import run as e4
from experiments.e5 import features


RESULTS = layout.results("e5")


class FusionModel(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.classifier = nn.Sequential(
            nn.Linear(config.hidden_size + len(features.FEATURE_NAMES), 128),
            nn.GELU(),
            nn.Dropout(config.hidden_dropout_prob),
            nn.Linear(128, config.num_labels),
        )
        self.post_init()

    def forward(self, input_ids, attention_mask, token_type_ids, comparisons, labels=None):
        hidden = self.bert(input_ids=input_ids, attention_mask=attention_mask,
                           token_type_ids=token_type_ids).last_hidden_state
        combined = torch.cat((hidden[:, 0], comparisons.to(hidden.dtype)), dim=1)
        logits = self.classifier(combined)
        loss = nn.functional.cross_entropy(logits, labels) if labels is not None else None
        return SequenceClassifierOutput(loss=loss, logits=logits)


def initialize():
    source = {"revision": e2.REVISION, "local_files_only": True}
    tokenizer = BertTokenizerFast.from_pretrained(e2.MODEL_ID, **source)
    tokenizer.add_special_tokens({"additional_special_tokens": ["[COL]", "[VAL]"]})
    model = FusionModel.from_pretrained(
        e2.MODEL_ID, **source, use_safetensors=False, weights_only=True,
        attn_implementation="eager", num_labels=len(e2.LABELS),
        id2label=dict(enumerate(e2.LABELS)),
        label2id={label: i for i, label in enumerate(e2.LABELS)},
    )
    model.resize_token_embeddings(len(tokenizer), mean_resizing=False)
    model.config.comparison_features = features.FEATURE_NAMES
    return tokenizer, model


def make_loader(rows, tokenizer, batch_size, *, training=False):
    loader = e2.make_loader(rows, tokenizer, batch_size, training=training)
    details = []
    # Attach the vector before the DataLoader shuffles training examples.
    for row, item in zip(rows, loader.dataset, strict=True):
        vector, attributes = features.compare(row)
        item["comparisons"] = vector
        details.append(attributes)
    return loader, details


def code_hashes():
    return {**e4.code_hashes(), "e5": digest(Path(__file__)),
            "features": digest(Path(features.__file__))}


def fit(args, train, validation, hashes):
    tokenizer, model = initialize()
    model.to(args.device)
    training, _ = make_loader(train, tokenizer, args.batch_size, training=True)
    evaluation, details = make_loader(validation, tokenizer, args.batch_size)
    output = RESULTS / datetime.now().strftime("%Y%m%d-%H%M%S-%f")
    output.mkdir(parents=True)
    print(f"Train: {len(train)}, validation: {len(validation)}. Каталог: {output}", flush=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=e2.LEARNING_RATE, weight_decay=0.01,
                                  foreach=False)
    steps = args.epochs * len(training)
    scheduler = get_linear_schedule_with_warmup(optimizer, round(0.1 * steps), steps)
    best_f1 = -1.0
    history = []
    for epoch in range(1, args.epochs + 1):
        start = time.monotonic()
        model.train()
        total_loss = 0.0
        progress = tqdm(training, desc=f"Эпоха {epoch}/{args.epochs}", unit="batch")
        for batch in progress:
            optimizer.zero_grad(set_to_none=True)
            loss = model(**batch.to(args.device)).loss
            value = loss.item()
            if not math.isfinite(value):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0, foreach=False)
            optimizer.step()
            scheduler.step()
            total_loss += value * len(batch["labels"])
            progress.set_postfix(loss=f"{value:.4f}")
        report, probabilities = e2.evaluate(model, evaluation, validation, args.device)
        macro = report["macro avg"]["f1-score"]
        history.append({"epoch": epoch, "train_loss": total_loss / len(train),
                        "validation_macro_f1": macro, "seconds": time.monotonic() - start})
        print(f"Эпоха {epoch}: loss {total_loss / len(train):.4f}, validation Macro F1 {macro:.2%}, "
              f"Precision дублей {report[e0.D]['precision']:.2%}, "
              f"Recall дублей {report[e0.D]['recall']:.2%}", flush=True)
        if macro > best_f1:
            best_f1 = macro
            best_epoch = epoch
            best_report = report
            best_probabilities = probabilities
            model.save_pretrained(output / "model", safe_serialization=True)
            tokenizer.save_pretrained(output / "model")
            print(f"Сохранена лучшая модель, эпоха {epoch}", flush=True)

    metadata = {
        "experiment": "E5", "backbone": e2.MODEL_ID, "revision": e2.REVISION,
        "device": args.device, "torch": torch.__version__, "transformers": transformers.__version__,
        "labels_in_matrix_order": e2.LABELS, "seed": e2.SEED, "learning_rate": e2.LEARNING_RATE,
        "batch_size": args.batch_size, "max_length": e2.MAX_LENGTH, "epochs": args.epochs,
        "features": features.FEATURE_NAMES, "input_sha256": hashes, "code_sha256": code_hashes(),
        "model_sha256": digest(output / "model/model.safetensors"),
        "history": history, "best_epoch": best_epoch, "validation": best_report,
    }
    e4.save_attributes(output, details)
    e2.save_results(output, validation, best_probabilities, metadata)
    print(f"Лучшая эпоха: {best_epoch}, validation Macro F1: {best_f1:.2%}")
    return output


def score_gold(run, device, batch_size, train, validation, hashes):
    saved = json.loads((run / "metrics.json").read_text(encoding="utf-8"))
    path = run / "model"
    if (saved.get("experiment") != "E5" or saved["input_sha256"] != hashes
            or saved["code_sha256"] != code_hashes()
            or saved["model_sha256"] != digest(path / "model.safetensors")):
        raise ValueError("E5 code, inputs or checkpoint differ from the validation run")
    baseline = json.loads((e0.RESULTS / "gold/metrics.json").read_text(encoding="utf-8"))
    if digest(GOLD) != baseline["gold_sha256"]:
        raise ValueError("Gold differs from the E0 test")
    rows = read_gold()
    if e0.documents(rows).keys() & e0.documents(train + validation).keys():
        raise ValueError("Gold shares card IDs with train or validation")
    tokenizer = BertTokenizerFast.from_pretrained(path, local_files_only=True,
                                                 fix_mistral_regex=False)
    model = FusionModel.from_pretrained(path, local_files_only=True,
                                        attn_implementation="eager").to(device)
    if (model.config.id2label != dict(enumerate(e2.LABELS))
            or model.config.comparison_features != features.FEATURE_NAMES):
        raise ValueError("Unexpected checkpoint class or feature order")
    loader, details = make_loader(rows, tokenizer, batch_size)
    report, probabilities = e2.evaluate(model, loader, rows, device)
    print(f"Gold Macro F1: {report['macro avg']['f1-score']:.2%}")
    for key in e2.LABELS:
        values = report[key]
        print(f"{key:16} P {values['precision']:.2%}  R {values['recall']:.2%}  "
              f"F1 {values['f1-score']:.2%}")
    e2.save_results(run / "gold", rows, probabilities, {
        "gold": report, "gold_sha256": baseline["gold_sha256"],
        "model_sha256": saved["model_sha256"], "labels_in_matrix_order": e2.LABELS,
        "best_epoch": saved["best_epoch"],
    })
    e4.save_attributes(run / "gold", details)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["mps", "cpu", "cuda"], default="mps")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=8)
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument("--gold", type=Path, metavar="RUN_DIR", help="Evaluate a saved E5 run")
    modes.add_argument("--with-gold", action="store_true", help="Evaluate after checkpoint selection")
    args = parser.parse_args()
    if args.batch_size < 1 or args.epochs < 1:
        parser.error("Batch size and epochs must be positive")
    if args.device == "mps" and not torch.backends.mps.is_available():
        parser.error("MPS недоступен этому процессу. Проверьте запуск из терминала macOS.")
    if args.device == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA is unavailable")
    set_seed(e2.SEED)
    print(f"E5 | {e2.MODEL_ID} | устройство: {args.device} | batch: {args.batch_size} | "
          f"признаков: {len(features.FEATURE_NAMES)}", flush=True)
    splits = e2.load_splits()
    run = args.gold or fit(args, *splits)
    if args.gold or args.with_gold:
        score_gold(run, args.device, args.batch_size, *splits)
    else:
        print(f'Gold: .venv/bin/python -m experiments.e5.run --device {args.device} --gold "{run}"')


if __name__ == "__main__":
    main()
