# NOVA final release status

Last reconciled: 2026-11-28

This file is the operational status record for the NOVA repository. A source-code
change, passing unit test, successful deployment, research checkpoint, and
production release are separate milestones. Never report one as proof of another.

## Repository and platform

- Repository: `adetonadavido-ui/Nova-ai-tech`, branch `main`.
- Render API service: `nova-ai-api` (free CPU web-service plan).
- Render service auto-deploy is configured for commits to `main`.
- The latest Render deploy visible during this review is commit
  `548f5303ae3bc1bdbd762f5bc1d8cdcff1a4a9cd`; it is older than the validated
  GitHub source commit. Render reports auto-deploy enabled, but no matching
  deployment has appeared yet. Do not claim the latest source is live until a
  matching deploy reaches `live` and its health/readiness endpoints are checked.
- The full NOVA CI run for commit `ce2bd1ab79a0b4d02a28aa38158a48f29693975f`
  completed successfully: Python compilation passed and the complete backend
  suite reported **129 passed, 1 deprecation warning**. The warning concerns
  Starlette's TestClient/httpx compatibility notice; it did not fail tests.
  This validates the backend suite and Python syntax, not every training,
  inference, deployment or production behaviour.
- The GitHub Actions workflow compiles backend, training and inference Python
  modules and runs the backend pytest suite. Research/training workflows are
  manual-only to avoid starting CPU training on routine source commits.

## Research data and model

| Gate | Recorded state | Required evidence |
|---|---|---|
| Original corpus | 100 project-authored documents | Independent factual, privacy, safety and rights review of every document |
| Held-out evaluation | 20 draft examples; 0 approved | Human review log, approved export and checksum |
| SFT dataset | No approved train/validation/test files | Human-reviewed original examples with split isolation |
| NOVA-Scratch training | No current full run from the 100-document corpus verified | Reproducible run manifest, checkpoints and logs |
| Tokenizer comparison | Paired word/BPE runs not verified | Matching paired CPU runs and comparison report |
| Model evaluation | No approved held-out evaluation report | Evaluation on approved test set and reviewed predictions |
| Research release gate | No approved release package | Exact artifact hashes and genuine human review |
| Production approval | Not granted | Separate security, privacy, rights, quality and safety approval |

The small CPU research experiment recorded elsewhere in project history used
an earlier six-document corpus. It is not evidence of a current checkpoint
trained on the 100-document corpus. Render's current free service is an API
host, not a GPU training environment.

## Remaining gates, in order

1. Wait for the current GitHub CI run to finish. Resolve every failing test;
   do not waive failures just to make the workflow green.
2. Confirm Render auto-deploys the exact validated commit and that the service
   starts correctly. Check health, readiness, diagnostics and authenticated
   chat without exposing secrets in logs or reports.
3. Complete human review of the 100 corpus documents. Preserve corrections,
   reviewer identity and review dates; do not bulk-mark approvals.
4. Review each held-out evaluation item and export a separate approved set.
   Keep test prompts out of all training and tuning datasets.
5. Create separately reviewed SFT train and validation data, plus an isolated
   test split. No SFT run should proceed until these files pass the validator.
6. Run reproducible CPU scratch experiments as research only. Compare word
   and BPE tokenizers using paired settings and report limitations. Use a
   suitable GPU environment only if one is genuinely available and authorized.
7. Evaluate a resulting checkpoint on the approved held-out set. Have a human
   inspect predictions for factuality, reasoning, privacy, safety and robustness.
8. Prepare and verify a research-demo serving package only after all required
   checks and exact-hash review are complete.
9. Keep production activation disabled until a separate production review is
   genuinely completed.

## Non-negotiable reporting rules

- Do not invent human approvals, test results, model scores, GPU access or deploys.
- A corpus manifest's consent/provenance fields are declarations, not proof of
  independent legal review.
- Retrieval quality and heuristic verification are not model intelligence or
  proof that an answer is true.
- A research-demo release is not production approval.
- If a gate is blocked by a human decision, external account, service plan or
  physical compute resource, record the blocker rather than bypassing it.
