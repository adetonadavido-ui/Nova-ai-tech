# Independent review dataset — draft v1

`independent-review-v1.jsonl` contains 14 original prompt/reference pairs: two examples in each of the seven NOVA evaluation categories.

## Status: NOT APPROVED

Every row is deliberately marked:

- `consent: false`
- `review_status: "pending"`
- source and licence basis pending owner review

This is a review packet, not an executable benchmark. The evaluator correctly rejects it until a human reviewer has checked the wording, reference answers, expected terms, category assignment, rights/reuse basis and any safety implications, and the project owner has confirmed permission for its use. Do not change the status fields merely to make the evaluator run.

## Required review process

1. Have a reviewer who did not author the model inspect every case and reference answer.
2. Check factual accuracy, ambiguity, category fit, answer acceptability and whether the prompts are independent of training material.
3. Record reviewer identity, date, decisions and corrections in a separate review record.
4. Have the project owner confirm the dataset's rights and consent basis. Only then may the appropriate records be marked approved.
5. Preserve a pristine copy and SHA-256 hash of the final held-out test file. Do not train on test prompts or reference answers.
6. Run `prepare_sft_dataset.py` only for SFT splits; for held-out evaluation, use `evaluate_nova.py` after the review gate has been genuinely completed.

Even after approval, 14 examples are a smoke-sized initial benchmark, not sufficient evidence for broad model capability or release readiness. Expand the set with additional independently authored cases and expert review before a research-demo release.
