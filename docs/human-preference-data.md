# Human preference data

The review workspace collects pairwise preferences between two responses to the same task and turns them
into training-ready preference datasets. Engine: `eval_engine/human`; API: `/api/v1/reviews`.

## Protocol

1. **Items.** A review item holds the task prompt, an optional reference and two candidates (text, or for
   coding tasks a diff with test results and metrics). Items are created manually, from two models of an
   evaluation run (all samples, only samples where exactly one model passed, or samples where either
   failed), or from a coding comparison.
2. **Blinding.** Reviewers see "Response 1" and "Response 2". Model names and internal ids are stripped
   server-side. The order is a deterministic function of `(item, reviewer)`: stable across reloads,
   balanced across items, independent between reviewers.
3. **Scale.** Eight points from *strongly prefer Response 1* to *strongly prefer Response 2*. There is no
   midpoint on purpose; **tie**, **insufficient evidence** and **invalid comparison** are separate
   outcomes that never get a numeric rating.
4. **Rubric.** Per-criterion choices (correctness, instruction following, completeness, honesty,
   confidence calibration, safety, code quality) plus an overall rationale. Criteria flagged
   `requires_rationale` need an evidence-based rationale; the API rejects incomplete annotations.
5. **Independence.** A reviewer never sees other reviewers' judgements. Revising an annotation creates a
   new revision; previous revisions are kept as history.
6. **Storage.** Ratings are stored in canonical orientation (1 = strongly prefer A) together with the
   presentation order that was used, so position effects can be analysed afterwards.

## Resolution

With `required_reviews` human annotations an item becomes:

* **resolved** when all reviewers chose the same *direction* (A, B, tie, …) — strength may differ and
  the spread is reported;
* **needs adjudication** when directions differ. An editor sees the unblinded item and all annotations
  and records an adjudicated outcome with a note. Adjudication closes the item and overrides consensus.

## Agreement metrics

Computed per annotator type over items that a pair of reviewers both annotated:

| Metric | Computed on | Notes |
|--------|-------------|-------|
| Percentage agreement | direction; exact 8-point rating | Easy to read, ignores chance agreement. |
| Cohen's kappa | direction (nominal) | Chance-corrected; unstable with few items or skewed labels. |
| Weighted kappa (quadratic) | 8-point ratings | Penalizes large ordinal disagreements more. |
| Krippendorff's alpha | all reviewers, ordinal and nominal | Handles missing ratings and more than two reviewers. |

Also reported: **position bias** (how often the first-shown response was preferred, with a binomial
test) and **calibration** (direction accuracy and mean absolute deviation on hidden gold items).

Implementations are verified against scikit-learn and published reference values (`tests/unit/core`).

## Export

`GET /reviews/export/preferences` produces JSONL.

* `format=preference`: one record per resolved comparison with a winner —
  `{"prompt", "chosen", "rejected", "preference_strength", "metadata", "provenance"}`. This matches the
  `prompt / chosen / rejected` layout used for DPO-style preference training. `preference_strength` is
  the distance of the mean rating from the scale centre, scaled to (0, 1].
* `format=raw`: one record per current annotation.

Excluded from the preference format, with counts returned in response headers: ties and invalid
comparisons (no winner), unresolved disagreements, items with too few reviews, and calibration items
(unless requested).

`provenance` records the review id, how the label was decided (consensus or adjudication), reviewers,
individual ratings, the source run or coding comparison, the winning and losing model labels, the
annotator type, the data origin (`synthetic` when mock models produced the responses) and the export
time.

## Separation of annotation sources

Annotations carry `annotator_type`:

* `human` — submitted by an authenticated reviewer;
* `automated` — produced by an LLM judge (`POST /reviews/auto-annotate`). Each pair is judged in both
  presentation orders; a verdict is kept only when the two agree, otherwise the annotation is
  `insufficient_evidence`;
* `synthetic` — simulated annotations created by the demo seed script.

Only human annotations drive resolution. Each export file contains exactly one annotator type, and the
agreement endpoint reports one type at a time. Do not merge them into one training set without recording
the source of every label.

## Preparing preference data responsibly

* Calibrate reviewers on gold items first and monitor agreement; low kappa means the rubric is ambiguous.
* Keep the review blind; unblinding changes ratings.
* Balance presentation order and check the position-bias statistic.
* Deduplicate prompts and keep evaluation prompts out of training data (see contamination in
  `evaluation-methodology.md`).
* Record provenance and consent for any real user data, and remove personal data before export.
* A preference is relative: "chosen" may still be a poor response. Track absolute quality separately.

The platform is intended for authorized evaluation work, independent research and portfolio
demonstrations. It does not submit anything to external hiring, contracting or evaluation websites.
