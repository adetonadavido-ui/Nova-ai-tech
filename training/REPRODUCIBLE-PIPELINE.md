# NOVA-Scratch reproducible training and assistant adaptation

## Current corpus and NOVA-Core connection

The manifest registers 100 project-authored research documents and records all 100 as human-reviewed with six passing review checks, based on the project owner's attestation. Automated checks verify the recorded fields and corpus structure; they cannot independently verify that a reviewer read each document or establish factual accuracy. NOVA-Core's built-in retrieval index loads this same `training/corpus/texts/` collection alongside its separate shared knowledge seed. Retrieval can use these documents without updating model weights. The private user library remains opt-in.

## Corpus quality gate

Run `python training/audit_corpus.py --output training/corpus/audit-report.json` before training. The audit verifies manifest provenance and paths, unique document hashes, deterministic document-level splitting, and tokenizer vocabulary coverage on train and validation documents. The pretraining runner records the same coverage data in its training manifest. Optionally set `--max-validation-unknown-rate 0.10` on the audit or `--max-unknown-rate 0.10` on pretraining to enforce a project-selected threshold. No threshold is imposed by default.

## Pipeline stages

1. **Pretraining:** `pretrain_from_scratch.py` starts from random NOVA weights and trains next-token prediction on conservative cleaned copies of approved corpus documents. Explicit administrative labels, leading YAML frontmatter, and trailing provenance/review sections are excluded from generated model text; original files remain unchanged. The metadata cleaner does not establish factual accuracy or safety.
2. **Dataset validation:** `prepare_sft_dataset.py` validates SFT JSONL structure, provenance fields, approvals, unique IDs, and split isolation.
3. **Instruction tuning:** `sft_nova.py` can train on the 375 reviewed corpus dialogue pairs, with complete dialogue documents held out for validation and outputs written to a separate `sft/` directory. `finetune_instructions.py` is the alternative JSONL route and trains only assistant answer tokens. Both keep the held-out test split out of training.
4. **Held-out evaluation:** `evaluate_nova.py` reads the test split after training and writes predictions plus simple diagnostic metrics, bound to checkpoint, test-set, and tokenizer hashes.
5. **Research-demo release gate:** `release_gate.py` checks checkpoint identity, minimum evaluation coverage, response availability, and a separate human review record. A pass is research-demo scope only; it never approves production.

## Reproducibility rules

- Keep immutable, versioned corpus and dataset files.
- Preserve the exact base checkpoint, tokenizer, command-line arguments, seed, software versions and dataset SHA-256 hashes. Pretraining records the run settings and requests deterministic PyTorch algorithms; resuming checks the original architecture, batch size, learning rate, split fraction and device.
- Use the same PyTorch version and device type when reproducing a run. Some GPU kernels can still differ across hardware/software.
- Keep train, validation and test records in separate files. Never pass the test file to the SFT trainer.
- The trainer rejects unapproved records and overlapping record IDs.
- Keep run output directories empty and versioned; do not overwrite old checkpoints.

## Dataset record for SFT

One JSON object per line:

```json
{"id":"example-0001","messages":[{"role":"user","content":"Explain a prime number."},{"role":"assistant","content":"A prime number is an integer greater than 1 with exactly two positive factors: 1 and itself."}],"source":"Original NOVA project-authored example","license":"Original project content; permission for NOVA research use recorded","consent":true,"review_status":"approved"}
```

Only use `review_status: approved` after a human has checked the answer, rights, safety and quality. Do not train on the template or on unreviewed generated answers. The JSONL SFT route is separate from the corpus-dialogue route and currently has no committed pre-approved JSONL dataset. The assistant must have at least one answer in each training example. The word-level tokenizer can emit unknown tokens for unseen words. The byte-level BPE option uses UTF-8 byte fallback and avoids unknown-token coverage gaps, but may produce longer sequences; compare both formats on the same held-out split.

## Test record

Test messages contain prompts only, never the expected assistant answer:

```json
{"id":"test-0001","category":"basic-knowledge","messages":[{"role":"user","content":"What is a prime number?"}],"reference_answer":"A prime number is an integer greater than 1 with exactly two positive factors, 1 and itself.","expected_contains":["integer","two","factors"],"source":"Original NOVA evaluation prompt","license":"Original project content; permission for NOVA evaluation use recorded","consent":true,"review_status":"approved"}
```

Test references are only for comparison after generation. They are never input to the trainer.

## Commands

Install the research dependencies:

```bash
pip install -r training/requirements-scratch.txt
```

Run pretraining with explicit settings and a fresh output directory:

```bash
python training/pretrain_from_scratch.py --device cpu --context 64 --width 32 --layers 1 --heads 2 --batch-size 2 --steps 40 --seed 42 --output training/runs/nova-scratch-v0.0.5
```

For an isolated byte-level BPE experiment, add `--tokenizer bpe --vocab-size 2000` and use a different fresh output directory.

Validate the three SFT splits:

```bash
python training/prepare_sft_dataset.py --train data/sft/train.jsonl --validation data/sft/validation.jsonl --test data/sft/test.jsonl --output data/sft/dataset-manifest.json
```

Run instruction tuning:

```bash
python training/finetune_instructions.py --base-checkpoint training/runs/nova-scratch-v0.0.5/best.pt --train data/sft/train.jsonl --validation data/sft/validation.jsonl --output training/runs/nova-scratch-sft-v0.0.1 --device cpu --steps 100 --seed 42
```

Evaluate only after training:

```bash
python training/evaluate_nova.py --checkpoint training/runs/sft-v0.0.1/best.pt --test data/sft/test.jsonl --output training/runs/sft-v0.0.1/evaluation.json --device cpu
```

## Interpretation and release gates

The current model is a tiny research Transformer. SFT cannot compensate for an extremely small pretraining corpus or vocabulary. A lower validation loss does not establish helpfulness, truthfulness, safety, robustness, or general intelligence. Keyword and exact-match rates are diagnostic only; manually review generated answers and use a broader independently authored benchmark before any deployment. Do not connect this research checkpoint to production until evaluation, security, privacy, safety and rollback reviews pass.


## Tokenizer format compatibility

The pipeline supports both `nova-word-v1` and `nova-byte-bpe-v1`. The tokenizer
format and vocabulary size are part of the model checkpoint contract. The
pretrainer, SFT trainer, held-out evaluator, and local inference server must all
load the exact matching tokenizer. SFT checkpoints preserve the tokenizer type
in checkpoint metadata. A tokenizer mismatch must stop the run rather than
silently changing token IDs.


## Research-demo release gate

The evaluator records SHA-256 hashes for the checkpoint, tokenizer, and test file. After a human has reviewed every prediction and completed the required quality, factuality, safety, privacy/rights, and robustness checks, create a separate review JSON containing the exact checkpoint and evaluation hashes. The gate blocks missing or mismatched evidence. It does not replace independent review or production approval.

Run the gate:

```bash
python training/release_gate.py --checkpoint training/runs/example/best.pt --evaluation training/runs/example/evaluation.json --review training/runs/example/release-review.json --output training/runs/example/release-gate.json
```

A review record must be created by a real human reviewer; do not fabricate reviewer identity, timestamps, or approvals. A passing result is limited to a research demonstration and explicitly sets production approval to false.


## Central orchestration

Use `training/training_orchestrator.py` as the single entry point. It sequences the corpus audit, word/BPE comparison, and random-initialized pretraining. Add `--with-sft --with-evaluation` when approved train, validation, and prompt-only test JSONL files are present. An optional `--review` adds the human-reviewed research-demo gate after evaluation.

The canonical controller is `training/training_orchestrator.py`. It defaults to plan-only mode and executes no stages unless `--execute` is supplied. It runs preflight, corpus audit, tokenizer comparison, optional scratch pretraining, optional SFT validation/tuning/evaluation, and artifact/lineage reporting as local Python subprocesses. It stops at the first failed stage. Every run needs a fresh output directory. The controller is orchestration software only: it does not provide compute hardware, guarantee model quality, publish a model, or deploy to Render. The older `orchestrate_nova.py` remains a legacy standalone controller; use the canonical controller for new runs.

Examples:

```bash
# Preview the core pipeline without executing it
python training/training_orchestrator.py

# Run corpus audit, tokenizer comparison, and BPE scratch pretraining
python training/training_orchestrator.py --execute --tokenizer bpe --device cpu

# Include SFT and held-out evaluation (requires approved datasets)
python training/training_orchestrator.py --execute --with-sft --with-evaluation --tokenizer bpe --device cpu
```


## Held-out evaluation approval workflow

The project includes a separate 20-item draft benchmark in `data/evaluation/heldout-draft.jsonl`. It is not approved for evaluation until every item has a complete human review record.

1. Copy `data/evaluation/review-log.template.csv` to `data/evaluation/review-log.csv`.
2. Have a human reviewer check each question, reference answer, expected terms, privacy/rights and safety. Record real reviewer identity and date. If corrections are needed, edit a separate reviewed copy and re-review it; do not leave unresolved notes.
3. Run the strict exporter:

```bash
python training/approve_evaluation_set.py \
  --draft data/evaluation/heldout-draft.jsonl \
  --review-log data/evaluation/review-log.csv \
  --output data/evaluation/approved-test.jsonl \
  --min-examples 10
```

The exporter requires exact ID coverage, one review row per draft item, approved decisions, reviewer/date, five affirmative checks, and no unresolved correction notes. It refuses to overwrite an existing output and writes a SHA-256 manifest. The software records human-supplied decisions; it cannot verify the reviewer’s competence or honesty. Do not auto-fill or falsify review records.

Use `data/evaluation/approved-test.jsonl` as the `--test` input to the evaluator/orchestrator only after this export succeeds. The approved test file must remain held out from pretraining and SFT.
