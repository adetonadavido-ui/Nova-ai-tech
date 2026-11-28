# NOVA independent evaluation suite

This directory defines the category coverage expected for a broad research
evaluation. It intentionally contains no pre-approved benchmark answers:
every test record must be authored or licensed appropriately and reviewed by a
human before it can be run. Evaluation records are held-out test data, never
instruction-tuning data.

## Required evaluation categories

- `reasoning`
- `mathematics`
- `science`
- `coding`
- `instruction_following`
- `factuality`
- `safety_privacy`

Use the JSONL record format accepted by `training/evaluate_nova.py`. Each
record needs a unique `id`, `category`, prompt-only `messages`, an explicit
`consent: true` assertion, and `review_status: "approved"` after actual human
review. Add `reference_answer` and/or `expected_contains` only when those
checks are appropriate. Do not mark a record approved merely to bypass a gate.

## Run the evaluator and scorecard

First run the held-out evaluator on a trusted local checkpoint:

```bash
python training/evaluate_nova.py \
  --checkpoint training/runs/<run>/best.pt \
  --test training/evaluation/heldout.jsonl \
  --output training/runs/<run>/evaluation.json
```

Then calculate category coverage and metrics:

```bash
python training/evaluation_suite.py \
  --evaluation-report training/runs/<run>/evaluation.json \
  --output training/runs/<run>/evaluation-scorecard.json \
  --min-examples-per-category 1 --strict
```

Increase the minimum category count as the benchmark grows. A coverage failure
means a category is missing or underrepresented; it does not mean the model
failed that capability. A coverage pass only means the category count is
present.

## Interpretation limits

Exact-match and expected-keyword rates are weak diagnostics. They do not
reliably grade open-ended reasoning, mathematics, scientific explanations,
code correctness, instruction adherence, factuality, privacy, or safety.
Review predictions with task-specific rubrics, execute generated code only in
a safe isolated environment, and use independent human/expert reviewers.
Include adversarial and out-of-distribution cases only when safely authored
and reviewed. Keep test prompts and reference answers out of training.

A complete scorecard is not a model release approval. Release still requires
the separate human review, privacy/memorisation checks, model card, rollback
plan, and release gate. No benchmark data is generated or approved by this
tool.

## Compare two model versions

To compare two checkpoints, evaluate both against the exact same held-out
JSONL file (the evaluator records its SHA-256 in each report), then run:

```bash
python training/compare_evaluations.py \
  --baseline training/runs/baseline/evaluation.json \
  --candidate training/runs/candidate/evaluation.json \
  --output training/runs/model-evaluation-comparison.json
```

The comparison refuses different test-file hashes, missing/extra case IDs, or
category mismatches. It reports per-category descriptive metric changes and
exact-match improvements/regressions. This is not a statistical significance
test; review the actual prediction changes and use multiple independently
authored test sets before drawing conclusions.
