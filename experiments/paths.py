"""Separate the published CSV experiments from local runs on the original data."""

import hashlib
import json
import os
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parent
PUBLIC_INPUTS = ROOT / "public_inputs.json"
MODE = os.environ.get("MATCH_DATA", "public")
if MODE not in ("public", "original"):
    raise ValueError("MATCH_DATA must be public or original")
PUBLIC = MODE == "public"
DATA = ROOT.parent / "data" / ("public" if PUBLIC else "labels")


def results(experiment):
    return ROOT / experiment / "results" / MODE


@lru_cache(maxsize=None)
def latest(experiment):
    """Pin one completed validation run per dependency for the current process."""
    folder = results(experiment)
    key = f"MATCH_{experiment.upper()}_RUN"
    if key in os.environ:
        run = Path(os.environ[key]).expanduser().resolve()
        if run.parent != folder or not (run / "metrics.json").is_file():
            raise ValueError(f"{key} must point to a completed run inside {folder}")
        return run
    candidates = sorted(folder.glob("20*/metrics.json"))
    if not candidates:
        raise FileNotFoundError(
            f"No {MODE} run for {experiment}. Run python -m experiments.{experiment}.run "
            "--with-gold first (see README.md).")
    return candidates[-1].parent


def check_public_inputs():
    """The two precomputed training extensions belong to this exact public release."""
    for name, expected in json.loads(PUBLIC_INPUTS.read_text(encoding="utf-8")).items():
        content = (DATA / name).read_bytes().replace(b"\r\n", b"\n")
        if hashlib.sha256(content).hexdigest() != expected:
            raise ValueError(f"{name} differs from the public release used for E6/E7/E9.1")
