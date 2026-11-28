# NOVA independent evaluation milestone

**Status:** source implementation committed; local execution and human review pending.

## Delivered

- `training/evaluation_suite.py` builds a per-category scorecard from the held-out evaluator's prediction report.
- Required coverage categories: reasoning, mathematics, science, coding, instruction-following, factuality, and safety/privacy.
- The scorecard reports sample counts, nonempty-response rate, exact-match rate, and expected-keyword hit rate, plus missing/underrepresented categories.
- `training/compare_evaluations.py` compares two checkpoint reports only when they share the exact same test-file SHA-256, case IDs, and category labels.
- The central `training/training_orchestrator.py` now runs the scorecard after held-out inference.
- Pipeline ordering was hardened: base/scratch checkpoints pass tokenizer/architecture compatibility checks before instruction tuning; final checkpoints pass the same gate before evaluation; registration happens only after compatibility checks.
- Unit-test source files cover category scoring, duplicate IDs, malformed IDs, missing coverage, test-set mismatch, category mismatch, and orchestrator ordering.
- The central controller distinguishes standalone held-out evaluation (`--base-checkpoint --test`) from SFT: a test-only file no longer triggers the incomplete-SFT error, while supplying train or validation still requires all three splits.
- The controller regression tests now cover test-only evaluation and partial-SFT rejection. Path assertions were corrected to compare full command arguments by suffix.
- The checkpoint compatibility validator now checks all required word-tokenizer special tokens and enforces unique, contiguous vocabulary IDs before model loading.
- `training/evaluation/README.md` documents human review, test isolation, execution, and interpretation.

## Safety and interpretation

These tools do not generate or approve benchmark records. Each evaluation record
must have a valid rights/consent basis and actual human review before it is
marked approved. Held-out prompts and reference answers must not enter training.

Keyword and exact-match metrics are weak diagnostics. Category coverage means
only that enough records exist; it is not evidence that the model passes that
capability. Automated reports do not certify factuality, code correctness,
privacy, safety, or general assistant quality. Model release remains blocked
on the separate human-review and release-gate process.

## Verification still required

The GitHub source changes were committed and fetched back for source-level
confirmation. The repository test suites have **not** been executed in this
environment, and no new training run, benchmark evaluation, model comparison,
or production deployment is claimed. The latest controller and checkpoint-
validator regression test sources were committed and fetched back, but remain
unexecuted. Run:

```bash
python -m unittest discover -s training -p "test_*.py"
python -m unittest discover -s inference -p "test_*.py"
```

Then prepare and independently review the held-out benchmark before using the
scorecard on a real checkpoint. Do not run training or activate a model until
the relevant local prerequisites, data review, and compute checks pass.
