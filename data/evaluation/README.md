# NOVA independent evaluation drafts

This directory contains original, project-authored evaluation prompts and reference answers. The initial file is a **draft review pack**, not an approved test set.

## Files

- `heldout-draft.jsonl`: 20 original prompts across mathematics, physics, chemistry, biology, computing, databases, networking, AI, defensive cybersecurity, privacy, statistics, environment, engineering and technical writing.

## Important status rules

- Every record is deliberately marked `review_status: "pending"`.
- Do not change a record to `approved` until a human has checked the prompt, reference answer, expected terms, ambiguity, factual accuracy, privacy and safety.
- `consent: true` records that these are newly authored project examples, not copied user conversations or scraped personal data. It is not a substitute for rights review of any later-added material.
- Keep the draft separate from all training files. A held-out test prompt must not be used for pretraining, supervised fine-tuning, or prompt selection.
- The current evaluator rejects pending examples. This is intentional: copy reviewed rows into a separate approved test file only after genuine review. Do not change the draft in bulk just to make the evaluator run.

## Review procedure

For each row, a human reviewer should:
1. Check the question is clear, answerable, and within the stated category.
2. Verify every factual statement and calculation in `reference_answer`.
3. Decide whether equivalent correct wording should be accepted; `expected_contains` is only a rough diagnostic and can unfairly reject valid paraphrases.
4. Check for personal data, unsafe instructions, copyrighted material, or other rights concerns.
5. Record the reviewer and date in a separate review log, along with the item ID and any correction.
6. Only then mark that individual record approved in a separate reviewed copy.

The evaluator reports exact-match and expected-term hits. These are limited diagnostics, not a complete measure of reasoning, factuality, fairness, robustness, or safety. A human must inspect every generated prediction before any research-demo release decision.

## Current status

- Draft examples: 20
- Human-approved examples: 0
- Training runs performed from this pack: 0
- Production approval: none


## Enforced approval and export

Use the review template as a starting point, save the completed copy as `review-log.csv`, and run:

```bash
python training/approve_evaluation_set.py \
  --draft data/evaluation/heldout-draft.jsonl \
  --review-log data/evaluation/review-log.csv \
  --output data/evaluation/approved-test.jsonl \
  --min-examples 10
```

The exporter checks that every draft ID has exactly one review row; every decision is approved; reviewer and ISO date are present; all five review checks are `yes`; and no unresolved correction notes remain. It refuses to overwrite an existing output. It writes an approved JSONL plus a SHA-256 manifest. It does not certify the truthfulness or competence of a human reviewer. Any corrections must first be applied to a separate reviewed copy and checked again. Never fill the review sheet automatically or approve it just to pass the validator.
