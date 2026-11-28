# NOVA final release status

Last reconciled: 2026-11-29

This is the operational status record for NOVA. Source changes, passing tests,
a live deployment, model training, research release and production approval
are separate milestones. Never report one as proof of another.

## Repository and verified CI

- Repository: `adetonadavido-ui/Nova-ai-tech`, branch `main`.
- Latest source commit checked: `3fa735af1b5158a1d71b68315902c56e8a4cc272`.
- Latest recorded GitHub Actions run: `46202270888`.
- The run passed Python compilation for `backend`, `training` and
  `inference`; frontend JavaScript syntax checks for `frontend/app.js` and
  `frontend/monitoring.js`; the backend suite (**163 passed, 1 warning**);
  and corpus-governance tests (**15 passed**).
- The warning is a Starlette/httpx TestClient deprecation notice; it did not
  fail the test run. These checks do not prove live-provider compatibility,
  successful deployment, trained-model quality or production safety.
- Research/training workflows remain manual-only so ordinary source commits
  do not unexpectedly start long-running CPU jobs.

## Hosting and runtime

- Render API service: `nova-ai-api`, free CPU web-service plan, automatic
  deploy configured for commits to `main`.
- The latest deployment previously inspected was commit
  `548f5303ae3bc1bdbd762f5bc1d8cdcff1a4a9cd`, older than the latest source
  commit recorded above. A matching deployment and live health/readiness
  verification have **not** been confirmed in this status update.
- Do not claim v3.4 is live until Render deployment history shows the exact
  validated commit as `live` and health, readiness, diagnostics and an
  authenticated chat smoke test have been checked.
- Render workspace access still requires the account owner's confirmation
  before inspection. Do not guess or silently select a workspace.
- The free Render service is an API host, not a GPU training environment.
  Provider API keys and model IDs must be configured privately; never commit
  secrets or expose them in browser code, logs or reports.

## Research data and model gates

| Gate | Current recorded state | Evidence required to pass |
|---|---|---|
| Original corpus | 100 project-authored documents; 25 marked owner-authorized for research use but not independently reviewed; 75 pending review | Independent document-by-document factual, privacy, safety, rights/provenance and training-quality review |
| Held-out evaluation | 20 draft examples; 0 approved | Human review log, approved export and checksum; test split kept isolated |
| Reasoning evaluation | 8 draft examples pending review | Human review and approved export |
| SFT dataset | No approved train/validation/test files | Reviewed original examples, split isolation and validator pass |
| Current NOVA-Scratch run | No verified full run from the current 100-document corpus | Reproducible run manifest, exact corpus hash, checkpoints and logs |
| Tokenizer comparison | Paired word/BPE runs not verified | Comparable paired runs and a report with matching settings |
| Model evaluation | No approved held-out evaluation report | Evaluation on approved test data and human inspection of predictions |
| Research release | No approved release package | Artifact hashes, reproducibility checks and genuine human review |
| Production approval | Not granted | Separate security, privacy, rights, quality and safety review |

The repository includes a from-scratch decoder-only Transformer trainer and
an authenticated inference server. These are research infrastructure, not
proof that a useful assistant model has been trained. A prior small CPU
experiment used an earlier six-document corpus and produced collapsed,
repetitive output; it is not a viable assistant checkpoint.

## NOVA v3.4 capability boundary

- Bounded multi-agent research orchestration is implemented in source and
  covered by focused tests. Three specialist calls use the same configured
  model; they are not independent models or independent corroboration.
- The feature is disabled by default. Enabling
  `NOVA_MULTI_AGENT_RESEARCH_ENABLED=true` can add up to three provider
  requests per chat and may incur additional usage charges. Do not enable it
  without explicit approval of provider usage and limits.
- Specialist verdicts are diagnostics, not verified facts. Human review
  remains required even when all specialists agree.
- Knowledge graph, retrieval, claim checks, bounded reasoning and memory
  features have documented limits. Heuristic checks do not prove truth;
  lexical retrieval is not semantic understanding; specialist roles are not
  autonomous agents; memory is not a verified knowledge store.
- Semantic search is only active when a supported knowledge store and
  embedding provider are configured and confirmed at runtime.
- The NOVA-Scratch checkpoint availability diagnostic remains false.
- General-purpose file management, calendar, voice/vision and persistent
  background-agent integrations are not fully implemented as NOVA runtime
  capabilities. A planned/catalogued tool is not an active integration.

## Required next steps, in order

1. **Deployment:** obtain owner confirmation for the Render workspace, inspect
   deploy history and logs, wait for auto-deploy of the validated commit, and
   run live health/readiness/diagnostics/authenticated-chat checks.
2. **Corpus review:** have a qualified human review every document. Record the
   actual reviewer, timezone-aware review timestamp, notes, all required
   checks and exact file hashes using the repository review workflow. Do not
   invent approvals or bulk-mark documents.
3. **Evaluation data:** review the held-out and reasoning drafts; approve and
   export isolated test data with checksums. Never train on the held-out set.
4. **SFT data:** create reviewed train and validation examples, preserve split
   isolation, and pass the dataset validators before any tuning run.
5. **Scratch research:** after the corpus gate passes, run controlled,
   reproducible CPU experiments only at an explicitly approved scale. A
   larger GPU run requires suitable hardware and explicit budget/account-owner
   approval; do not incur paid compute automatically.
6. **Model evaluation:** evaluate only against the approved held-out set,
   inspect predictions for factuality, reasoning, privacy, safety and
   robustness, and publish limitations alongside measured results.
7. **Research package:** verify exact tokenizer/checkpoint hashes, loading,
   authenticated inference, reproducibility and human-reviewed outputs.
8. **Production review:** keep production activation disabled until a separate
   review genuinely approves security, privacy, rights, quality, reliability
   and safety.

## Human actions still required

- Confirm the Render workspace before hosted-service inspection.
- Complete and record the independent review of all 100 corpus documents.
- Approve the evaluation and SFT datasets after reviewing the actual examples.
- Explicitly approve any provider usage or paid compute before it is enabled.

## Non-negotiable reporting rules

- Never invent human approvals, review identities, dates, test results, model
  scores, GPU access, provider configuration or deployments.
- A manifest's consent/provenance fields are declarations, not independent
  legal review.
- Retrieval quality, source-domain signals and heuristic verification are not
  proof that an answer is true.
- A research-demo release is not production approval.
- When a gate depends on a human decision, external account, service plan or
  physical compute resource, record the blocker rather than bypassing it.
