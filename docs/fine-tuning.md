# Fine-tuning laboratory

The fine-tuning laboratory answers one question reproducibly: **did fine-tuning change the model's behaviour
on held-out data, and by how much, with what uncertainty?** It covers data hygiene, four training methods,
checkpointing, and a paired base-vs-tuned evaluation.

> **What actually ran in this repository.** Everything described as *executed* below was run on a **CPU-only
> machine, without a GPU and without downloading any model**, using a randomly initialised ~350k-parameter
> GPT-2-style model and an invented dataset. That is a **synthetic tiny-model demonstration: it shows that
> the pipeline works, not that any model is good.** No GPU fine-tuning has been run, QLoRA has not been
> executed, and no Hub model has been fine-tuned. Runs record `executed_on` (`"cpu"` or `"cuda"`) from the
> device PyTorch really used.

| Capability | Status here |
|------------|-------------|
| Data checks (roles, duplicates, contamination, chat template, truncation) | executed, tested |
| Full supervised fine-tuning (SFT) | executed on CPU with the tiny model, tested |
| LoRA (PEFT) | executed on CPU with the tiny model, tested |
| DPO, TRL `DPOTrainer` backend | executed on CPU with the tiny model, tested |
| DPO, native PyTorch backend | executed on CPU with the tiny model, tested |
| Checkpoints, retention, best-by-validation, resume, early stopping | executed, tested |
| Loading a model from a local directory (`model.kind: pretrained`) | executed with the tiny checkpoint only |
| Loading a model by Hugging Face Hub id | **code path exists, not executed** (no network) |
| QLoRA (4-bit bitsandbytes) | **documented only, not executed** - raises `unavailable` without bitsandbytes + CUDA |
| CUDA training, mixed precision (fp16/bf16), GPU memory tracking | **code path exists, not executed** |

## 1. Workflow

```
load / build base model ──► prepare data ──► evaluate BASE on test ──► train ──► evaluate TUNED on the same test ──► paired comparison
                              │ parse + validate roles                 │ loss, LR, validation loss per step
                              │ split (deterministic)                  │ checkpoints (every N steps, best, last K)
                              │ duplicates, contamination              │ cancellation, resume
                              │ chat template, truncation
```

```bash
evalbench finetune capabilities                                   # what can run on this machine, and why not
evalbench finetune check-data my.jsonl --test my_test.jsonl       # data hygiene only, no training
evalbench finetune run --config examples/finetune.yaml            # the tiny CPU demo (SFT)
evalbench finetune run --config examples/finetune.yaml --method lora --epochs 8 --lr 0.005
evalbench finetune run --config examples/finetune.yaml --method dpo  --epochs 2 --lr 0.001
evalbench finetune run --config examples/finetune.yaml --resume latest
```

Python: `eval_engine.fine_tuning.run_finetune(FineTuneConfig(...))` returns a `FineTuneResult` (history,
checkpoints, metrics, data report, both evaluations, comparison). The API (`/api/v1/finetuning/...`) runs the
same function in a background job and stores the result in `training_runs` / `model_checkpoints`.

All artifacts are written below `output_dir` (CLI) or `<artifact_dir>/finetuning/<run id>` (API):
`base/` (tiny demo only), `checkpoints/checkpoint-<step>/`, `final/`, `result.json`. **Nothing is uploaded
anywhere**; TRL is started with `report_to=[]` and `push_to_hub=False`.

## 2. Data

### Formats

Instruction data is JSONL (or a `.json` list) with either form per row:

```json
{"id": "a1", "messages": [{"role": "system", "content": "..."}, {"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}
{"id": "a2", "prompt": "...", "completion": "...", "system": "optional"}
```

Preference data for DPO uses TRL's column names: `{"prompt": "...", "chosen": "...", "rejected": "..."}`
(`prompt` may also be a message list).

Role rules: an optional single `system` message first; then `user` / `assistant` strictly alternating,
starting with `user`; the last message must be from the `assistant` - it is the completion that is learned.
Empty content, unknown roles, duplicate ids and unparsable lines are errors; all of them are collected and
reported together.

### Splits

If no test file is given, the test split is carved out of the training file with
`eval_engine.datasets.assign_splits`: the assignment depends only on `(seed, example id)`, so it is identical
across machines and independent of row order, and the proportions are exact (largest remainder). A separate
`test_path` is always preferable - it lets several runs be compared on literally the same examples.

### Data hygiene: duplicates and contamination

* **Exact duplicates** (same normalized prompt *and* same target) inside a split are removed
  (`data.deduplicate`) and counted. Rows that share a prompt but have different targets are *reported* as
  groups, not removed - they may be legitimate, or label noise.
* **Train/evaluation contamination**: a prompt that occurs both on a training side and on an evaluation side
  (train↔test, train↔validation, validation↔test), compared after Unicode NFKC, lower-casing and whitespace
  collapsing (`eval_engine.datasets.find_contamination`). A leaked prompt makes the held-out score
  optimistic because the model may simply have memorised the answer. The count and up to 20 `(train id,
  eval id)` pairs are always written to the run's `data_report.contamination`. `data.on_contamination`
  decides what happens next:
  * `report` (default) - keep going, add a warning;
  * `fail` - stop the run (`DataContaminationError`; API run status `FAILED`, with the data report stored;
    CLI exit code 3);
  * `drop` - remove the leaking rows from the *training* side, so the evaluation set stays intact.

  The typical cause is splitting a file that contains repeated prompts at random; `check-data` shows this
  before any compute is spent. **Limitation:** only exact matches after normalization are detected.
  Paraphrases, near-duplicates and leakage of the *answer* through other prompts are not.

### Chat template validation

`validate_chat_template` renders the examples through the tokenizer's chat template and checks:

| Check | Why it matters |
|-------|----------------|
| the template renders every example | strict templates raise on unexpected role orders |
| EOS / pad / BOS / UNK tokens exist (pad falls back to EOS, reported) | batching and stopping need them |
| `generation_prompt_distinct` | `add_generation_prompt=True` must actually mark the start of the assistant turn |
| `generation_prompt_is_prefix` | the prompt used at inference must be an exact token prefix of the training text, otherwise the tuned model is evaluated on a format it never saw |
| `completion_ends_with_eos` | the end-of-turn token must be part of the supervised completion or generation never stops |
| `system_role_supported` | error if the data has system messages the template silently drops |

A tokenizer without a template gets a plain `### User: / ### Assistant:` fallback (reported as
`template_source: "fallback"`), or `model.chat_template` from the config.

### Tokenization and truncation

The loss is computed on completion tokens only (`labels = -100` on the prompt; `data.train_on_prompt`
changes that). Sequences are truncated on the right to `data.max_length`. Per split the report contains the
token-length distribution *before* truncation (min/mean/p50/p95/max), the number of truncated examples, the
number of examples whose completion was cut off entirely (these are dropped - they carry no training
signal), the number of completion tokens lost, and the unknown-token rate.

## 3. What each method changes

| Method | What is trained | What is saved | Needs |
|--------|-----------------|---------------|-------|
| **SFT** (full supervised fine-tuning) | every weight of the model | the full model | torch, transformers |
| **LoRA** | low-rank matrices `A`,`B` added to selected linear layers (`W + (alpha/r)·B·A`); the base weights are frozen | only the adapter (`adapter_model.safetensors`) | + peft |
| **QLoRA** | the same adapters, on a base model loaded in 4-bit NF4 quantization to fit in GPU memory | only the adapter | + bitsandbytes, CUDA |
| **DPO** | the policy (all weights, or a LoRA adapter with `dpo.use_lora`) on preference pairs; a frozen copy of the starting model is the reference | the policy | torch, transformers (TRL optional) |

**SFT** minimises next-token cross-entropy on the completions. It has the most capacity and the largest
storage and memory cost (a full copy of the model per checkpoint, optimizer state for every parameter).

**LoRA** trains typically <1 % of the parameters of a real model. Because `B` starts at zero the adapted
model is initially identical to the base. For GPT-2-style models the default targets are `c_attn`, `c_proj`
and `c_fc`; other architectures use PEFT's defaults or `lora.target_modules`. The run does not merely assume
the base stayed frozen: a sha256 over all base tensors is taken before the adapter is attached and again
after training, and reported as `metrics.lora_base_weights_unchanged`.

**QLoRA** differs from LoRA only in how the base model is loaded (`BitsAndBytesConfig`, 4-bit, optional double
quantization, `prepare_model_for_kbit_training`). 4-bit bitsandbytes layers require CUDA, so on this
machine the method fails *before any work starts* with the list of requirements (API: HTTP 503; CLI: exit
code 5). It is never silently replaced by plain LoRA. **This path has not been executed.**

**DPO** (Rafailov et al., 2023) optimises, for each `(prompt x, chosen y_c, rejected y_r)`:

```
L = -log σ( β · [ (log π(y_c|x) − log π_ref(y_c|x)) − (log π(y_r|x) − log π_ref(y_r|x)) ] )
```

where log-probabilities are summed over the reply tokens and `π_ref` is the frozen starting model. `β`
controls how far the policy may drift from the reference. At step 1 policy and reference are identical, so
the loss is exactly `ln 2 ≈ 0.6931` - a useful sanity check that the tests assert. Two backends implement
this objective (`dpo.backend`):

* `trl` - TRL's `DPOTrainer`, with a deep copy of the base model as `ref_model`. Per-step logs (loss,
  learning rate, reward accuracy/margin, validation loss) and cancellation are bridged with a
  `TrainerCallback`. Not wired for this backend: intermediate checkpoints, resume, early stopping - one
  final checkpoint is written.
* `native` - the same loss in EvalBench's training loop. The reference log-probabilities are computed once
  (the reference never changes), so no second model is kept in memory, and checkpoints / resume / early
  stopping work as for SFT.
* `auto` (default) - `trl` when TRL is installed and neither resume nor early stopping is requested,
  otherwise `native`. The choice and its reason are stored in `metrics.dpo`.

Both backends were executed and are tested here; the native loss is additionally verified against
hand-computed values.

## 4. Training configuration

`training.*`: `learning_rate`, `batch_size`, `gradient_accumulation_steps`, `num_epochs` (or `max_steps`),
`lr_scheduler` (`constant` | `linear` | `cosine`), `warmup_steps` / `warmup_ratio`, `weight_decay`,
`max_grad_norm`, `mixed_precision`, `logging_steps`, `eval_steps`, `save_steps`, `save_best`,
`load_best_at_end`, `keep_last_k`, `early_stopping_patience`, `early_stopping_min_delta`,
`resume_from_checkpoint`.

* **Optimizer steps.** Micro-batches form one stream across epochs and the optimizer steps every
  `gradient_accumulation_steps` micro-batches: `total_steps = ceil(num_epochs · ceil(n / batch_size) /
  accumulation)`. Accumulating two batches of 4 gives the same update as one batch of 8 (tested).
* **Learning rate.** Linear warm-up `(step+1)/(warmup+1)`, then the schedule to zero. The value recorded
  per step is the one that step actually used.
* **Mixed precision** is applied with `torch.autocast` (+ `GradScaler` for fp16) on CUDA only. On CPU the run
  records `{"requested": "fp16", "applied": false, "reason": ...}` and trains in float32.
* **Checkpoints.** One is written every `save_steps`, whenever validation loss improves (`save_best`), and
  at the end. Retention keeps the `keep_last_k` newest plus the best. Each checkpoint has `path`, `step`,
  `epoch`, `metrics`, `is_best`, `size_bytes` and a `sha256` over its weight files (not over the trainer
  state, so identical weights always give the same digest). With `load_best_at_end` the best checkpoint is
  what gets evaluated and exported. For large models do not evaluate more often than
  you can afford to checkpoint - every improved evaluation writes one - or set `save_best: false`.
* **Early stopping** counts *evaluations* without an improvement larger than `early_stopping_min_delta`.
* **Resume.** A checkpoint stores weights, optimizer, scheduler, the torch RNG state and the history. The
  example order of epoch `e` is a pure function of `(seed, e)`. Resuming therefore replays exactly the
  remaining batches; on CPU the final weights are bit-identical to an uninterrupted run (tested). The API
  job uses this when a job is delivered a second time after a worker loss.
* **Cancellation** is cooperative and takes effect after the current optimizer step; a cancelled run keeps
  its history and checkpoints but has no tuned evaluation.

### What is tracked

Per step: training loss, validation loss (every `eval_steps`), learning rate, epoch, elapsed seconds (and DPO
reward accuracy / margin). Per run: training and total duration, trainable vs total parameters, peak
resident set size of the process (a process-wide high-water mark: it includes the Python runtime and, in a
worker, whatever ran before), GPU peak memory **only when CUDA is used** (otherwise `null` with the reason),
hardware information, `executed_on`, and a manifest (package versions, git commit, config hash, sha256 of
the data files).

## 5. Evaluation and comparison

The base model is evaluated **before** training and the tuned model **after**, on the same held-out test
examples:

* **loss / perplexity** - teacher-forced negative log-likelihood of the reference completion, averaged over
  tokens; `perplexity = exp(loss)`. Deterministic, no sampling.
* **exact match / token F1** - on greedy generations (`do_sample=False`, stop at EOS or the template's
  end-of-turn token), scored with `eval_engine.scorers.text` (SQuAD-style normalization).
* DPO runs instead report **preference accuracy** (share of held-out pairs with `log p(chosen) >
  log p(rejected)`) and the **preference margin** (`log p(chosen) − log p(rejected)`).

Because both models see identical examples, the improvement is a **paired** difference `tuned − base`
with a percentile bootstrap confidence interval and bootstrap p-value (`eval_engine.stats.paired_bootstrap`,
default 2 000 resamples, 95 %). Binary metrics also get an exact McNemar test. `improved` is `true`/`false`
only when the interval excludes zero and `null` (inconclusive) otherwise.

Caveats: the interval reflects sampling of *test examples* only - not seed-to-seed variance of training, for
which several seeds must be run. With few test examples the interval is wide (a note is added below 30
pairs). Summed log-probabilities depend on reply length, so the raw preference margin is not comparable
across datasets; the paired difference cancels this and equals the DPO reward margin divided by `β`.

## 6. The offline demonstration (executed here)

`benchmarks/finetune` contains an original synthetic "warehouse ticket" task (see its README): a prompt such
as `please pack large amber lantern` must be answered with `ticket vosk miro tane done` (one fixed code word
per attribute, reordered). The 60 test prompts use attribute combinations that never occur in training.

1. A word-level tokenizer is trained with the `tokenizers` library on the synthetic corpus (125 tokens incl.
   special tokens) and wrapped with a chat template.
2. A GPT-2 architecture (3 layers, 4 heads, width 96; 353 856 parameters) is created from a config with
   random weights and "pre-trained" for 150 steps on the corpus → the **base checkpoint**.
3. The base is fine-tuned and compared with itself on the held-out set.

Results of the default configurations on this machine (seed 0, CPU, single-threaded; a few seconds each).
They are a property of this toy task and model - **not** evidence about real models:

| Run | Trainable / total parameters | Steps | Held-out result (base → tuned, paired 95 % CI of the difference) |
|-----|------------------------------|-------|------------------------------------------------------------------|
| SFT | 353 856 / 353 856 (100 %) | 320 | loss 6.491 → 0.009 (−6.48 [−6.54, −6.43]); exact match 0.00 → 1.00; token F1 0.01 → 1.00 |
| LoRA r=16 | 73 728 / 427 584 (17.2 %) | 160 | loss 6.491 → 1.378 (−5.11 [−5.16, −5.07]); token F1 0.01 → 0.47 (+0.46 [+0.43, +0.50]); exact match 0.00 → 0.00 |
| DPO (TRL backend) | 353 856 / 353 856 | 18 | preference accuracy 0.00 → 1.00; margin −15.6 → +35.2 (+50.8 [+48.5, +53.0]) |
| DPO (native backend) | 353 856 / 353 856 | 18 | preference accuracy 0.00 → 1.00; margin −15.6 → +38.8 (+54.3 [+52.3, +56.3]) |

Reading them honestly: SFT learns the rule and generalises to unseen combinations. LoRA lowers the held-out
loss substantially and gets the output *format* right, but with frozen embeddings on a barely pre-trained
base it does not learn the attribute→code mapping in this budget - a real limitation of adapters on a weak
base, visible here, and no statement about LoRA on real pre-trained models. The base model's preference
accuracy of 0 is an artifact of the toy data (rejected replies are shorter, and summed log-probabilities
favour short replies); DPO reverses the preference. The LoRA adapter's 17 % share is large only because the
model is tiny.

## 7. Real models (not executed here)

```yaml
model:
  kind: pretrained
  name_or_path: HuggingFaceTB/SmolLM2-135M-Instruct   # a Hub id, or a local directory
  local_files_only: false
method: lora
training: {learning_rate: 2.0e-4, batch_size: 4, gradient_accumulation_steps: 4, num_epochs: 3, mixed_precision: bf16}
data: {train_path: data/train.jsonl, test_path: data/test.jsonl, max_length: 1024, on_contamination: fail}
```

The code path is identical (`AutoTokenizer` / `AutoModelForCausalLM`, `trust_remote_code` is always off). A
model that cannot be loaded - offline, unknown id, gated - produces an `unavailable` error naming the cause.
Through the API, a local model directory must lie inside the artifact directory.

Indicative compute requirements (rules of thumb, **not measured here**): full fine-tuning needs roughly
`4 ×` the fp32 model size in memory (weights, gradients, two Adam moments) plus activations - about 2 GB for
a 135M-parameter model, tens of GB for a 7B model in 16-bit; LoRA needs the frozen weights once plus small
adapter state and activations; QLoRA stores the base in 4 bits (about 5-6 GB for a 7B model) and is the
usual way to fit such models on a single 16-24 GB GPU. CPU training of anything beyond ~100M parameters is
impractically slow. Measure with `metrics.memory` on your own hardware before planning.

## 8. Reading the loss curves

`history` (API: `GET /finetuning/runs/{id}/history`) holds `train_loss`, `eval_loss`, `learning_rate` per
step.

* **Both fall, validation tracks training** - learning something that generalises to the validation split.
* **Training falls, validation rises** - over-fitting; use the best checkpoint (`load_best_at_end`), early
  stopping, fewer epochs or more data.
* **Validation far below what the test set later shows** - suspect contamination or a validation split that
  is too similar to training data; check `data_report`.
* **A plateau followed by a sudden drop** (the tiny demo shows one at roughly steps 30-70: the model first learns
  the output format, then the mapping) - stopping at the plateau would have missed the solution; patience
  must be longer than the plateau.
* **Spikes or NaN** - learning rate too high / no warm-up; the loop aborts on a non-finite loss.
* **Flat from step 1** - learning rate too low, nothing trainable, or labels fully masked (check the
  truncation statistics).
* For DPO the loss starts at `ln 2`; a loss that quickly approaches 0 with reward accuracy 1.0 means the
  pairs are easy to separate (as in the toy set) and says little about output quality - inspect
  generations.

Training loss is noisy (one batch); validation loss is the mean over the whole validation split. Neither is
the task metric: always look at the held-out comparison.

## 9. Reproducibility

* One `seed` drives model initialisation, pre-training, splits, batch order and bootstrap resampling.
  Same seed + same machine + same thread count ⇒ identical losses and identical checkpoint digests (tested).
* The tiny demo runs PyTorch single-threaded (`num_threads`), which is both faster for such small matrices
  and removes thread-count dependence. Across CPU types or BLAS builds, last-bit differences are possible.
  On GPU, bit-exactness is not guaranteed (non-deterministic kernels, mixed precision).
* Splits depend only on `(seed, id)`; the benchmark files are regenerated by
  `python benchmarks/finetune/generate.py` and verified by `--check` in the test-suite.
* Each run stores its full resolved configuration, config hash, data file hashes, package versions, git
  commit and hardware.

## 10. Limitations

* The demonstration model is a toy; its numbers must never be quoted as model quality.
* Contamination detection is exact-match after normalization only.
* The comparison quantifies test-set sampling uncertainty, not training variance across seeds.
* Single-device training only: no multi-GPU, no gradient checkpointing, no dataset streaming; data is held
  in memory.
* The TRL DPO backend has no intermediate checkpoints / resume / early stopping (use `native`).
* `num_threads` sets a process-wide PyTorch setting for the duration of a run (restored afterwards).
