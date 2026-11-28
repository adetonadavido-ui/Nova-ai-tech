# NOVA milestone: expanded corpus and Core retrieval connection

**Milestone status:** implementation committed; runtime deployment and evaluation execution still pending.

## Completed

- Expanded the original NOVA-Scratch corpus from 6 to 17 project-authored Markdown documents.
- Updated `training/corpus/corpus_manifest.json` to register all 17 files and their project-use provenance basis.
- Connected `training/corpus/texts/` to NOVA-Core's built-in retrieval loader alongside `backend/knowledge_seed/`.
- Made shared NOVA-Core knowledge retrieval part of every chat plan.
- Preserved private-library isolation: the signed-in user's private documents are retrieved only when the user explicitly enables `Use my library`.
- Exposed shared-core passage and scratch-corpus document counts in the knowledge status/readiness responses.
- Added 16 original offline retrieval benchmark cases and `backend/evaluate_core_retrieval.py`, reporting Recall@k, mean reciprocal rank and top-one accuracy.
- Added regression tests for default shared retrieval, private-library opt-in, corpus loading and retrieval.
- Documented how a future NOVA-Scratch OpenAI-compatible inference endpoint connects to NOVA-Core.

## Important distinctions

- Retrieval availability is not model training. The 17 documents can be retrieved by NOVA-Core without changing NOVA-Scratch weights.
- The existing CPU checkpoint experiment used the original six-document seed and is not a checkpoint trained on this expanded corpus.
- No new pretraining run, SFT run, or model-quality evaluation is claimed as completed.
- The retrieval benchmark has been committed but has not yet been executed in this milestone.
- The current NOVA-Scratch model remains unavailable as a live generation backend until a checkpoint is produced, reviewed, and served.

## Next gates

1. Run the pretraining runner against the 17-document manifest and inspect the tokenizer's unknown-token coverage.
2. Create and human-review original SFT train and validation examples.
3. Train SFT from the expanded-corpus checkpoint.
4. Run the offline Core retrieval benchmark and manually inspect failures.
5. Run held-out model evaluation, safety review, privacy/memorisation review and release checks.
6. Deploy a reviewed NOVA-Scratch inference endpoint and configure NOVA-Core's local runtime only after endpoint verification.

## Offline retrieval evaluation

From the repository root:

```bash
python backend/evaluate_core_retrieval.py --k 5
```

The output report is written to `backend/evaluation/core_retrieval_report.json` and should be reviewed before any retrieval-quality claim is made.
