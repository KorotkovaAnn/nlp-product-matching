"""Local Qwen3 causal model with trainable low-rank query and value updates."""

import math
from pathlib import Path

import torch
from safetensors.torch import load_file, save_file
from torch import nn
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, Qwen3ForCausalLM

from experiments.e0 import run as e0
from experiments.e2 import run as e2

DEFAULT_MODEL = Path.home() / "Qwen3-0.6B"
RANK = 8
ALPHA = 16
DROPOUT = .05
TARGETS = ("q_proj", "v_proj")
CODES = {e0.N: "0", e0.REVIEW: "1", e0.D: "2"}
INSTRUCTION = (
    "Сравни две карточки номенклатуры. Ответь одной цифрой. "
    "0 — не дубль, 1 — недостаточно данных, 2 — дубль."
)


class LoRALinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base
        self.down = nn.Linear(base.in_features, RANK, bias=False)
        self.up = nn.Linear(RANK, base.out_features, bias=False)
        self.dropout = nn.Dropout(DROPOUT)
        nn.init.kaiming_uniform_(self.down.weight, a=math.sqrt(5))
        nn.init.zeros_(self.up.weight)

    def forward(self, x):
        return self.base(x) + (ALPHA / RANK) * self.up(self.down(self.dropout(x)))


def initialize(path, device):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    if not tokenizer.chat_template or tokenizer.pad_token_id is None:
        raise ValueError("Expected the Qwen3 chat tokenizer and a padding token")
    model, info = Qwen3ForCausalLM.from_pretrained(
        path, local_files_only=True, use_safetensors=True, dtype=torch.float32,
        attn_implementation="sdpa", output_loading_info=True,
    )
    if info["missing_keys"] or info["mismatched_keys"] or info["error_msgs"]:
        raise ValueError(f"Incomplete Qwen3 weights: {info}")
    model.config.use_cache = False
    model.requires_grad_(False)
    for layer in model.model.layers:
        for key in TARGETS:
            setattr(layer.self_attn, key, LoRALinear(getattr(layer.self_attn, key)))
    return tokenizer, model.to(device)


def adapters(model):
    params = {name: p for name, p in model.named_parameters() if p.requires_grad}
    if len(params) != 2 * len(TARGETS) * len(model.model.layers) or any(
            not k.endswith((".down.weight", ".up.weight")) for k in params):
        raise ValueError("Only LoRA parameters should be trainable")
    return params


def save_adapter(model, path):
    save_file({k: p.detach().cpu().contiguous() for k, p in adapters(model).items()}, str(path))


@torch.no_grad()
def restore(model, path):
    state = load_file(str(path))
    params = adapters(model)
    if state.keys() != params.keys():
        raise ValueError("Adapter targets differ from the saved model")
    for name, p in params.items():
        if state[name].shape != p.shape:
            raise ValueError(f"Adapter shape mismatch for {name}")
        p.copy_(state[name])


def code_ids(tokenizer):
    codes = [tokenizer.encode(CODES[label], add_special_tokens=False) for label in e2.LABELS]
    if any(len(x) != 1 for x in codes) or len({x[0] for x in codes}) != len(codes):
        raise ValueError("Expected three distinct single-token verdicts")
    return [x[0] for x in codes]


def encode_rows(rows, tokenizer):
    # Keep E2's fields and canonical pair ordering. Limit only card content,
    # so truncation cannot remove the assistant turn or part of the task description.
    prompts, clipped = [], 0
    for row in rows:
        left, right = sorted(e2.card(row, side) for side in "ab")
        a, b = [tokenizer.encode(x, add_special_tokens=False) for x in (left, right)]
        if len(a) + len(b) > e2.MAX_LENGTH:
            clipped += 1
            while len(a) + len(b) > e2.MAX_LENGTH:
                (a if len(a) > len(b) else b).pop()
            left, right = tokenizer.batch_decode([a, b])
        content = f"{INSTRUCTION}\nA: {left}\nB: {right}"
        prompt = tokenizer.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=True,
            add_generation_prompt=True, enable_thinking=False,
        )
        prompts.append(prompt)
    return prompts, {"pairs": len(rows), "truncated": clipped,
                     "max_prompt_tokens": max(map(len, prompts))}


def make_loader(rows, tokenizer, batch_size, training=False):
    prompts, stats = encode_rows(rows, tokenizer)
    items = [(torch.tensor(ids, dtype=torch.long),
              e2.LABELS.index(row["label"]) if training else -1)
             for ids, row in zip(prompts, rows, strict=True)]

    def collate(batch):
        seqs, labels = zip(*batch)
        lengths = torch.tensor([len(s) for s in seqs])
        ids = nn.utils.rnn.pad_sequence(seqs, batch_first=True, padding_value=tokenizer.pad_token_id)
        mask = torch.arange(ids.size(1))[None, :] < lengths[:, None]
        return ids, mask.long(), lengths - 1, torch.tensor(labels)

    return DataLoader(items, batch_size=batch_size, shuffle=training,
                      num_workers=0, collate_fn=collate), stats


def next_logits(model, batch, device):
    ids, mask, last, _ = batch
    states = model.model(input_ids=ids.to(device), attention_mask=mask.to(device),
                         use_cache=False).last_hidden_state
    # Score the first answer token, not padding. Avoid a full [B, T, vocab] tensor.
    final = states[torch.arange(len(ids), device=device), last.to(device)]
    return model.lm_head(final).float()
