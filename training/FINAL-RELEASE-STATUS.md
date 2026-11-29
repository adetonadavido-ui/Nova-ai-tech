# NOVA final release status

Last reconciled: 2026-11-29

This is the operational status record for NOVA. Source changes, passing tests,
a live deployment, model training, research release and production approval
are separate milestones. Never report one as proof of another.

## Repository and verified CI

- Repository: `adetonadavido-ui/Nova-ai-tech`, branch `main`.
- Latest source commit checked: `aaa41ece0e8fc1145e19d9cc41754afe4fad5286`.
- Latest recorded GitHub Actions run: `46205150013`, completed successfully for source commit `aaa41ece0e8fc1145e19d9cc41754afe4fad5286`. This CI workflow compiles backend/training/inference source, runs frontend syntax checks, backend tests, and corpus-governance tests; it does not run the full training suite or DDP smoke test.
- The verified pipeline includes Python compilation for `backend`,
  `training` and `inference`; frontend JavaScript syntax checks for
  `frontend/app.js` and `frontend/monitoring.js`; backend tests
  (**163 passed, 1 warning** in the preceding full suite); and corpus-governance
  tests (**15 passed** in the preceding full suite).
- The warning was a Starlette/httpx TestClient deprecation notice. These
  automated checks do not prove live-provider compatibility, trained-model
  quality or production safety.
- Research/training workflows remain manual-only so ordinary source commits
  do not unexpectedly start long-running CPU jobs.

## Hosting and runtime

- Render API service: `nova-ai-api`, free CPU web-service plan, automatic
  deploy configured for commits to `main`.
- Render deployment `dep-dc5me87f3r2c73fe2260` is **live** and points to
  the exact latest source commit above.
- Render recorded successful build and deploy events. Runtime logs show
  application startup complete, Uvicorn listening on port 10000, and the
  platform root health check returning HTTP 200.
- Public API endpoint:
  `https://nova-ai-api-l2nm.onrender.com`.
- The following live checks have **not** yet been independently confirmed:
  `/api/health`, `/api/readiness`, `/api/system/diagnostics`,
  `/api/runtime/status`, and an authenticated end-to-end `/api/chat`
  request. A prior HTTP 503 for `/api/chat` appears in logs from the older
  deployment; it is not evidence of the current deployment's chat status.
- Provider API keys and model IDs must be configured privately; never commit
  secrets or expose them in browser code, logs or reports.
- The free Render service is an API host, not a GPU training environment.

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
| Research release | No approved release package | Artifact hashes, reproducibility checks and genuine review |
| Production approval | Not granted | Separate security, privacy, rights, quality, reliability and safety review |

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
- Specialist verdicts are diagnostics, not verified facts. Agreement does
  not remove the existing training/release safeguards.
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

1. **Runtime verification:** inspect live `/api/health`,
   `/api/readiness`, `/api/system/diagnostics` and
   `/api/runtime/status`; then run an authenticated chat smoke test without
   exposing credentials. Resolve any provider configuration issue privately.
2. **Corpus review:** the project owner has requested that human review be
   skipped. That preference is recorded, but it does not satisfy the existing
   independent-review gate. Do not fabricate approvals or disable the gate.
   If the project changes its research policy, document a formally approved
   alternative data-governance policy before changing trainer safeguards.
3. **Evaluation data:** review the held-out and reasoning drafts; approve and
   export isolated test data with checksums. Never train on the held-out set.
4. **SFT data:** create reviewed train and validation examples, preserve split
   isolation, and pass the dataset validators before any tuning run.
5. **Scratch research:** only after the data gate passes, run controlled,
   reproducible CPU experiments at an explicitly bounded scale. A larger GPU
   run requires suitable hardware and explicit budget/account-owner approval;
   do not incur paid compute automatically.
6. **Model evaluation:** evaluate only against the approved held-out set,
   inspect predictions for factuality, reasoning, privacy, safety and
   robustness, and publish limitations alongside measured results.
7. **Research package:** verify exact tokenizer/checkpoint hashes, loading,
   reproducibility, authenticated inference and reviewed outputs.
8. **Production review:** keep production activation disabled until a separate
   review genuinely approves security, privacy, rights, quality, reliability
   and safety.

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

## Independent architecture and distributed-training update (2026-11-29)

- Added named NOVA architecture presets. The large preset is approximately 1.28B parameters (32,000-token vocabulary, width 2,048, 24 layers, 16 attention heads, context 2,048). It is randomly initialized; it is not a pretrained model.
- Added a parameter-count and lower-bound memory estimator. The large preset's FP32 parameter/gradient/Adam-state lower bound is approximately 19 GiB per full model replica, excluding activations and runtime overhead.
- The pretraining CLI accepts named presets. Large allocation requires an explicit `--allow-large-model` acknowledgement and prints the estimate.
- Integrated torchrun DistributedDataParallel into scratch pretraining: rank-zero tokenizer/token artifact preparation and checkpoint writes, rank-specific random streams, gradient synchronization, averaged validation loss, and checkpoint resume checks bound to the worker count.
- DDP is data parallel, not model parallel. Every rank retains a full model replica. FSDP/ZeRO model sharding and multi-node orchestration are not implemented. A large-model run therefore still requires each GPU to hold the complete model plus activations and overhead.
- Added a two-worker CPU/Gloo gradient synchronization smoke script and wired it into the manual research-verification workflow. The manual workflow has not yet been run on GitHub. A local two-process Gloo smoke check of the same helper logic passed; this is not a full pretraining run.
- No NOVA large-model weights have been trained. No paid GPU, hosted model provider, or other paid service was enabled. The corpus review, approved instruction-tuning data, held-out evaluation and release gates remain unchanged and unpassed.

### Decoder architecture v1 implementation

- Replaced the earlier `nn.TransformerEncoderLayer` wrapper with NOVA-owned
  causal multi-head attention, pre-normalized residual decoder blocks, GELU
  MLPs, learned positional embeddings, tied token/output embeddings, and
  residual-projection initialization. Attention uses PyTorch SDPA kernels.
- Added architecture lineage tag `nova-decoder-v1` to new checkpoints and
  validation in the inference server. Earlier prototype checkpoint layouts
  are not compatible with this architecture; new runs must start from random
  initialization.
- Targeted local checks passed: 7 decoder architecture tests, 4 preset tests,
  6 distributed-helper tests, and a two-worker CPU/Gloo gradient-sync and
  optimizer-step smoke test. These targeted local checks are separate from
  the GitHub CI workflow and do not constitute a full pretraining run.

## Architecture completion snapshot (2026-11-29)

- NOVA decoder-only architecture v1 is implemented in `training/nova_transformer.py`: NOVA-owned causal multi-head attention, pre-normalized residual blocks, GELU MLP, learned positional embeddings, tied token/output weights and initialization. New checkpoints carry the `nova-decoder-v1` lineage tag.
- Named tiny/small/medium/large configurations and parameter/memory estimates are implemented. The large target is approximately 1.28B parameters. The trainer requires explicit acknowledgement and CUDA memory checks before allocating this configuration.
- Scratch pretraining includes corpus-level splits, tokenizer fitting on training documents, checkpoint/resume fingerprints, deterministic options, and torchrun DDP. DDP synchronizes gradients but replicates the full model on every worker; it is not FSDP/ZeRO model sharding. Large-model distributed training is therefore not yet practical without GPUs that each fit a full replica.
- Instruction fine-tuning, assistant-only loss masking, evaluation, checkpoint comparison, inference loading and release-gate utilities exist in source. The instruction-tuning data guide now accurately describes these implemented tools.
- Automated architecture checks cover shapes, causal non-leakage, tied embeddings, gradients, invalid inputs/configs and parameter estimates. Local targeted test counts and CPU/Gloo smoke checks are documented in the scratch README; the full manual research workflow has not been executed.
- No approved SFT dataset, independently reviewed corpus, large-model weights, or approved held-out evaluation exists. Therefore no useful general-purpose NOVA model has been trained or released. No paid services were enabled.
