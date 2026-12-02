"""Deterministically generate the synthetic fine-tuning benchmark shipped in this directory.

Everything here is ORIGINAL and SYNTHETIC: an invented "warehouse ticket" mini-language written for
EvalBench AI. Nothing is derived from a third-party dataset. Licence: Apache-2.0.

    python benchmarks/finetune/generate.py            # rewrite the files in place
    python benchmarks/finetune/generate.py --check    # fail if the committed files differ

The task is deliberately tiny so that a ~300k-parameter model can learn it on a CPU in seconds:

* a prompt names a size, a colour and an item ("order large amber lantern");
* the expected completion is a ticket built from fixed code words, in a different order
  ("ticket vosk miro tane done").

The mapping is compositional (one code word per attribute), and the held-out test set uses
(size, colour, item) combinations that never occur in the training file, so a model can only score on
the test set by learning the rule, not by memorising prompts.
"""

from __future__ import annotations

import argparse
import itertools
import json
import random
import sys
from pathlib import Path

SEED = 20240611
HERE = Path(__file__).resolve().parent

ITEMS = {
    "lantern": "vosk", "kettle": "brim", "ladder": "quen", "basket": "dorl", "hammer": "pell", "bucket": "yarn",
    "candle": "zeph", "mirror": "holt", "pillow": "wend", "shovel": "gray", "teapot": "lume", "blanket": "nark",
}  # fmt: skip
COLOURS = {"amber": "miro", "teal": "sabe", "ivory": "kito", "crimson": "ful", "olive": "dace", "navy": "rund"}
SIZES = {"small": "pim", "medium": "sol", "large": "tane", "giant": "obo"}
PROMPT_TEMPLATES = ("order {size} {colour} {item}", "please pack {size} {colour} {item}", "we need {size} {colour} {item}")
REFUSALS = ("no ticket today", "cannot help with that", "ask someone else")
N_TEST_COMBOS = 60
N_TRAIN = 360
N_PREF_TRAIN = 160
N_PREF_TEST = 48

_SUBJECTS = ("the clerk", "a driver", "the manager", "our team", "the night shift", "a visitor")
_VERBS = ("counts", "moves", "checks", "stores", "labels", "ships", "cleans", "weighs")
_PLACES = ("in aisle one", "in aisle two", "near the dock", "on the top shelf", "behind the counter", "by the scale")
_SMALL_TALK = (
    ("hello there", "good morning"),
    ("how is the weather", "it is quiet and dry"),
    ("is the dock open", "the dock is open"),
    ("who counts the stock", "the clerk counts the stock"),
    ("where is the scale", "the scale is by the counter"),
    ("thank you", "you are welcome"),
)


def ticket(size: str, colour: str, item: str) -> str:
    """The reference completion: item code, colour code, size code — NOT the order used in the prompt."""
    return f"ticket {ITEMS[item]} {COLOURS[colour]} {SIZES[size]} done"


def _combos(rng: random.Random) -> tuple[list[tuple[str, str, str]], list[tuple[str, str, str]]]:
    combos = list(itertools.product(SIZES, COLOURS, ITEMS))
    rng.shuffle(combos)
    return combos[N_TEST_COMBOS:], combos[:N_TEST_COMBOS]


def _chat(idx: str, prompt: str, completion: str) -> dict[str, object]:
    return {"id": idx, "messages": [{"role": "user", "content": prompt}, {"role": "assistant", "content": completion}]}


def build() -> dict[str, str]:
    """Return ``{file name: file content}`` for every generated file."""
    rng = random.Random(SEED)
    train_combos, test_combos = _combos(rng)

    train = []
    for i in range(N_TRAIN):
        size, colour, item = train_combos[i % len(train_combos)]
        template = PROMPT_TEMPLATES[(i // len(train_combos) + i) % len(PROMPT_TEMPLATES)]
        train.append(_chat(f"train-{i:04d}", template.format(size=size, colour=colour, item=item), ticket(size, colour, item)))
    test = []
    for i, (size, colour, item) in enumerate(test_combos):
        template = PROMPT_TEMPLATES[i % len(PROMPT_TEMPLATES)]
        test.append(_chat(f"test-{i:04d}", template.format(size=size, colour=colour, item=item), ticket(size, colour, item)))

    def pref(idx: str, combo: tuple[str, str, str], k: int) -> dict[str, object]:
        size, colour, item = combo
        prompt = PROMPT_TEMPLATES[k % len(PROMPT_TEMPLATES)].format(size=size, colour=colour, item=item)
        return {"id": idx, "prompt": prompt, "chosen": ticket(size, colour, item), "rejected": REFUSALS[k % len(REFUSALS)]}

    pref_train = [pref(f"pref-train-{i:04d}", train_combos[(i * 7) % len(train_combos)], i) for i in range(N_PREF_TRAIN)]
    pref_test = [pref(f"pref-test-{i:04d}", test_combos[i % len(test_combos)], i) for i in range(N_PREF_TEST)]

    # Pre-training corpus: generic sentences that use the whole vocabulary (so the tokenizer knows every
    # word) but pair code words with attributes at RANDOM, so the corpus does not leak the mapping.
    codes = [*ITEMS.values(), *COLOURS.values(), *SIZES.values()]
    lines = []
    for _ in range(900):
        kind = rng.randrange(5)
        subject, verb, place = rng.choice(_SUBJECTS), rng.choice(_VERBS), rng.choice(_PLACES)
        size, colour, item = rng.choice(list(SIZES)), rng.choice(list(COLOURS)), rng.choice(list(ITEMS))
        if kind == 0:
            lines.append(f"{subject} {verb} the {size} {colour} {item} {place} .")
        elif kind == 1:
            lines.append(f"{subject} {verb} a {item} {place} .")
        elif kind == 2:
            lines.append(f"the label {rng.choice(codes)} is printed on a {colour} box {place} .")
        elif kind == 3:
            lines.append(f"ticket {rng.choice(codes)} {rng.choice(codes)} {rng.choice(codes)} is done , {subject} {verb} it .")
        else:
            lines.append(f"{subject} says {rng.choice(REFUSALS)} , please order or pack what we need .")
    dialogues = [_chat(f"talk-{i:04d}", *_SMALL_TALK[i % len(_SMALL_TALK)]) for i in range(120)]

    def jsonl(rows: list[dict[str, object]]) -> str:
        return "".join(json.dumps(r, sort_keys=True) + "\n" for r in rows)

    return {
        "instruct_train.jsonl": jsonl(train),
        "instruct_test.jsonl": jsonl(test),
        "preferences_train.jsonl": jsonl(pref_train),
        "preferences_test.jsonl": jsonl(pref_test),
        "pretrain_corpus.txt": "\n".join(lines) + "\n",
        "pretrain_dialogues.jsonl": jsonl(dialogues),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true", help="verify the files on disk instead of writing them")
    parser.add_argument("--out", type=Path, default=HERE)
    args = parser.parse_args()
    stale = []
    for name, content in build().items():
        path = args.out / name
        if args.check:
            if not path.exists() or path.read_text(encoding="utf-8") != content:
                stale.append(name)
        else:
            path.write_text(content, encoding="utf-8")
            print(f"wrote {path} ({len(content.splitlines())} lines)")
    if stale:
        print(f"out of date: {', '.join(stale)} - run python benchmarks/finetune/generate.py", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
