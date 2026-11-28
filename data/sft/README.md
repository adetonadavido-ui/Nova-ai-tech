# SFT starter data

This directory intentionally contains no pre-approved training answers. Add human-reviewed, original examples to separate files named `train.jsonl`, `validation.jsonl`, and `test.jsonl`. Use the schema and commands in `training/REPRODUCIBLE-PIPELINE.md`.

Do not change `review_status` to `approved` until a human has verified each record. Keep test prompts separate from their reference answers and never feed the test file to the trainer.
