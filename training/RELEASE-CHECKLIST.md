# NOVA-Scratch release and activation gates

A training job finishing is not equivalent to a safe, capable assistant. Every
gate below must have evidence recorded before a release is approved.

## Gate 1 — data rights and quality

- [ ] Every document has verified ownership/licence and permission for training.
- [ ] Private, sensitive, confidential, and credential-bearing data are excluded.
- [ ] Duplicates, near-duplicates, contamination, and source-family overlap are
      checked; split membership is reviewed by a human.
- [ ] Training, validation, and final test sets are separate.
- [ ] Corpus manifest, document hashes, exclusions, and reviewer decisions are
      preserved with the run.

## Gate 2 — reproducible pretraining

- [ ] Record exact code commit, configuration, random seed, software versions,
      GPU type, training duration, and corpus fingerprint.
- [ ] Save resumable checkpoints and verify that a resume uses the same corpus,
      tokenizer, split, and model configuration.
- [ ] Inspect train/validation loss curves for divergence or suspicious gaps.
- [ ] Run at least one repeat or controlled comparison before claiming results.

## Gate 3 — assistant adaptation

The current scratch trainer performs next-token pretraining only. It does not
teach the model a reliable assistant conversation format, instruction following,
tool use, refusal behaviour, or calibrated uncertainty.

- [ ] Design a separately governed instruction-tuning dataset with rights and
      quality review.
- [ ] Preserve held-out prompts and answers that are never used for tuning.
- [ ] Implement a versioned supervised fine-tuning stage and document its
      objective, data format, and checkpoint lineage.
- [ ] Add preference/safety alignment only with reviewed data and measurable
      evaluation; do not treat a scripted refusal list as alignment.

## Gate 4 — independent evaluation

- [ ] Evaluate factuality with source-grounded questions and adversarial claims.
- [ ] Evaluate reasoning, maths, coding, multilingual quality, and instruction
      following against held-out examples.
- [ ] Evaluate prompt injection, privacy leakage, memorisation, and unsafe output.
- [ ] Measure calibration, abstention, citation correctness, and claim support.
- [ ] Have qualified human reviewers inspect failures and document limitations.
- [ ] Compare results to a baseline; publish no unsupported capability claims.

## Gate 5 — release and operations

- [ ] Produce a model card, data statement, model/checkpoint hashes, and licence
      notices.
- [ ] Confirm inference hardware capacity, latency, concurrency, and cost limits.
- [ ] Add authentication, rate limits, logging minimisation, monitoring, rollback,
      and a documented incident response.
- [ ] Obtain owner/adult approval for any paid cloud service or billing.
- [ ] Deploy to a private staging endpoint first; verify health and evaluations.
- [ ] Only then consider connecting the checkpoint to NOVA-Core.

Current state: the repository contains a research architecture and training
runner. No NOVA-Scratch training checkpoint or production release is implied by
this checklist.
