# Milestone: NOVA byte-level BPE tokenizer v1

## Delivered in source

- Added a NOVA-owned byte-level BPE tokenizer with a versioned JSON format.
- Added deterministic merge selection and UTF-8 byte fallback.
- Added special-token preservation and exact Unicode round-trip tests.
- Added a word-vs-BPE comparison tool that fits on training documents only and reports held-out token counts and unknown rates.
- Added an optional `--tokenizer bpe` mode to the scratch trainer while keeping word-level as the default.
- Updated the inference server to load either supported tokenizer format.
- Kept tokenizer/checkpoint compatibility explicit: do not swap tokenizer files for existing checkpoints.

## Vocabulary integrity hardening

The tokenizer now reuses an existing token ID when distinct merge paths produce
the same byte sequence. This keeps the model vocabulary contiguous and avoids
unused embedding rows. Loading also validates the special-token metadata,
base-byte count, hexadecimal merge pieces, merge ordering dependencies, and
duplicate merge pairs. Regression tests cover duplicate outputs, vocabulary
contiguity, invalid merge references, and incompatible metadata.

## Verification still required

The GitHub source commits are not evidence that tests passed or that a model trained.
Run the tokenizer tests, comparison command, and then a small fresh BPE CPU run in
an environment with the declared training dependencies. Review the resulting
held-out loss, token counts, throughput, and training manifest before deciding
whether BPE should become the default.

## Research limitations

Byte fallback prevents unknown-token loss for valid UTF-8 text. It does not make
a small randomly initialised model knowledgeable, instruction-following, safe,
or production-ready. The existing expanded corpus is still a small research
seed. No new checkpoint, SFT run, or live model activation is claimed here.


## Pipeline compatibility extension

The instruction fine-tuner and held-out evaluator now load either supported
tokenizer format. SFT checkpoints record the tokenizer type so the local
inference server can reject a mismatched tokenizer/checkpoint pair. This is
source-level integration; execution and model training remain pending.
