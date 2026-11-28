# NOVA training corpus workspace

The NOVA-Scratch corpus now contains **100 original project-authored educational and technical documents** registered in `corpus_manifest.json`. The same training text collection is also indexed by NOVA-Core's built-in retrieval system, so the assistant can retrieve these references without retraining its model.

## Corpus organisation

- `texts/`: original NOVA-authored pretraining documents.
- `corpus_manifest.json`: exact paths, provenance and project-use basis.
- `../README-SCRATCH.md`: model track and training overview.
- `../REPRODUCIBLE-PIPELINE.md`: repeatable pretraining, SFT and held-out evaluation workflow.

The registered corpus includes foundational educational material and 75 new synthetic instructional dialogue files across mathematics, physics, chemistry, biology, computing, AI, engineering, Earth science, agriculture, environment, economics, business, finance, history and geography. All 100 documents remain pending independent human review; automated checks do not count as human review.

## Rights and review

These documents were authored specifically for this NOVA project. The project owner explicitly instructed that original material be created for the corpus. That establishes the project's intended use basis, but it is not a substitute for any legal review required before commercial distribution.

Do not add private chats, student records, medical or financial details, passwords, API keys, private repositories, copyrighted books, paid course materials, or scraped websites without a valid rights basis and appropriate consent.

## Adding material

1. Write original educational or technical material, or obtain a clear licence or written permission that permits machine-learning training.
2. Save UTF-8 `.txt` or `.md` documents under `training/corpus/texts/`.
3. Add every file to `corpus_manifest.json` with its exact source, licence or ownership basis, and explicit consent assertion.
4. Review factual quality, privacy, duplicates, harmful content, and rights before training.
5. Keep related documents together where possible. The random document split cannot automatically detect paraphrases or documents from the same source.

## Training and data quality

The trainer checks that each split contains enough tokens for the configured context. That is only a technical smoke-test threshold, not enough data to make a useful general-purpose language model. A small corpus can be memorised and produce misleading validation loss. Continue expanding the corpus with diverse, carefully reviewed original material and maintain a separate final test set.

The current tokenizer is a simple word-level research tokenizer. Rare words and unfamiliar terminology may become unknown tokens. Vocabulary coverage and tokenizer design need improvement before serious scale-up.

Do not commit private or restricted datasets to a public repository. Store large or restricted data in access-controlled storage and preserve checksums, licence records, exclusions, and reviewer decisions with each run.

## Shared NOVA-Core retrieval

`backend/builtin_knowledge.py` loads both `backend/knowledge_seed/` and this `texts/` directory. The NOVA-Core knowledge tool searches shared references by default. Access to a signed-in user's private library remains a separate opt-in and is never implied by shared-core retrieval.
