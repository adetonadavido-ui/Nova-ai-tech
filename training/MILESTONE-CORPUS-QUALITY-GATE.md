# NOVA corpus quality gate milestone

**Status:** implemented in source; execution and measured results pending.

## Deliverables

- `training/audit_corpus.py`: standalone audit for manifest structure, explicit consent and provenance fields, safe in-corpus paths, UTF-8 files, empty files, exact duplicate document hashes, manifest count mismatches, deterministic document splits, and tokenizer unknown-token coverage.
- `training/pretrain_from_scratch.py`: reports train and validation unknown-token rates before training, records per-document coverage in the run manifest, and optionally stops when validation unknown-token rate exceeds a user-selected threshold.
- `training/test_audit_corpus.py`: unit tests for manifest validation, reproducible document splits and unknown-token measurement.
- Updated training documentation and bumped the scratch trainer run version to 0.0.4.

## Run commands

```bash
python training/audit_corpus.py --output training/corpus/audit-report.json
python -m unittest discover -s training -p "test_*.py"
python training/pretrain_from_scratch.py --device cpu --context 64 --width 32 --layers 1 --heads 2 --batch-size 2 --steps 40 --seed 42 --output training/runs/pretrain-v0.0.4
```

Optional strict coverage gate:

```bash
python training/audit_corpus.py --max-validation-unknown-rate 0.10
python training/pretrain_from_scratch.py --max-unknown-rate 0.10 --device cpu --output training/runs/pretrain-v0.0.4
```

Choose thresholds after reviewing the audit report; 10% is an example, not a universal standard.

## Honest completion criteria

This milestone is implemented in GitHub but not yet executed in a Python training environment. No audit report, passing test result, or new checkpoint is claimed. The next execution gate is to run the audit and tests, review unknown-token rates, then train a fresh 0.0.4 checkpoint from the expanded corpus. The CPU path is for a small research experiment only.
