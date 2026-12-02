# Synthetic fine-tuning benchmark ("warehouse tickets")

**Original, synthetic data written for EvalBench AI.** Nothing here is derived from a third-party dataset
or from real people, companies or products. Licence: Apache-2.0, like the rest of the repository.

Its only purpose is to let the fine-tuning laboratory run end-to-end, offline, on a CPU, in seconds, with a
~350k-parameter randomly initialised model. Results on it demonstrate that the *pipeline* works; they say
nothing about the quality of any real model.

| File | Rows | Content |
|------|------|---------|
| `pretrain_corpus.txt` | 900 sentences | Generic invented sentences covering the whole vocabulary. Code words are paired with attributes **at random**, so the corpus does not leak the task. Used to train the tokenizer and to "pre-train" the tiny base model. |
| `pretrain_dialogues.jsonl` | 120 | Small-talk chats (`messages`) so the base model has seen the chat format and its special tokens. |
| `instruct_train.jsonl` | 360 | Instruction data (`messages`: one user turn, one assistant turn). |
| `instruct_test.jsonl` | 60 | Held-out test set built from (size, colour, item) combinations that **never occur** in `instruct_train.jsonl`. |
| `preferences_train.jsonl` | 160 | DPO preference pairs: `prompt`, `chosen` (the correct ticket), `rejected` (a curt refusal). |
| `preferences_test.jsonl` | 48 | Held-out preference pairs on the held-out combinations. |

## The task

A prompt names a size, a colour and an item in one of three phrasings; the completion is a ticket made of one
fixed code word per attribute, in a different order, followed by `done`:

```
user:      please pack large amber lantern
assistant: ticket vosk miro tane done        # item code, colour code, size code
```

There are 4 sizes x 6 colours x 12 items = 288 combinations; 60 are reserved for the test set. Because the
mapping is compositional, a model can only solve held-out prompts by learning the rule (which attribute maps
to which code word, and the output order), not by memorising training prompts. The untrained base model
scores ~0 exact match; full fine-tuning with the default configuration reaches ~100 %.

For DPO the "rejected" replies (`no ticket today`, ...) are shorter than the chosen ones, so a base model
that sums token log-probabilities prefers them. That makes the effect of preference optimisation easy to
see (preference accuracy goes from ~0 to ~1) but it is a property of this toy set, not a general result.

## Regenerating

```bash
python benchmarks/finetune/generate.py            # rewrite the files (deterministic, seed in the script)
python benchmarks/finetune/generate.py --check    # exit 1 if the committed files differ
```

The generator uses only the Python standard library; the unit tests run `--check` so the data and the script
cannot drift apart.
