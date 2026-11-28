# AI evaluation and dataset governance

## Define the intended capability
An AI evaluation begins with a specific claim about what a system should do. Convert that claim into observable tasks and criteria. Separate capability evaluation from deployment readiness: a model may answer benchmark questions correctly while still failing privacy, security, or reliability requirements.

## Dataset design
A benchmark should represent the intended users, tasks, languages, difficulty levels, and realistic failure cases. Keep training, validation, and final test data separate. Avoid duplicate prompts and paraphrases across splits where they could leak answers. Record dataset version, source, licence, consent basis, creation date, reviewer status, and content hash.

## Metrics
Exact match is useful when only one exact answer is acceptable, such as a strict identifier. It is often unsuitable for open-ended explanations. Keyword coverage checks whether selected terms appear, but a model can include the terms and still be wrong. Human rubric review can assess factual accuracy, relevance, completeness, reasoning quality, calibration, and clarity. Report each dimension separately rather than hiding them in one unexplained score.

## Safety and robustness
Evaluate how the system handles ambiguous requests, false premises, prompt injection, private information, harmful requests, and uncertainty. Include benign near-neighbours so the model is not rewarded for refusing harmless questions. Test multiple phrasings and edge cases. Record failures and their severity, then repeat the benchmark after changes.

## Reproducibility
Record the model checkpoint hash, tokenizer version, dataset hashes, software versions, device, random seed, generation settings, and evaluation code version. Preserve raw outputs for authorised reviewers while protecting personal data. A result is reproducible only when the relevant inputs and settings can be reconstructed.

## Governance
Use only data with clear rights and an appropriate consent basis. Exclude private conversations and personal records by default. Human review should verify correctness, rights, privacy, and safety before a record is approved. Keep a change log and a documented process for removing or correcting data.

## Interpreting results
A benchmark measures performance on its own tasks, not universal intelligence. Small test sets have wide uncertainty and can be memorised. Report sample size, categories, limitations, and unresolved failures. Do not claim production readiness from a single score or an unreviewed test run.
