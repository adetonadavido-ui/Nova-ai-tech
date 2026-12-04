# NOVA independent model research programme

NOVA is being developed as an independently owned AI stack. Its independent
model track starts from randomly initialised NOVA architecture and tokenizer
weights; optional third-party open-weight adapters are a separate prototype
track and must never be described as NOVA-owned base weights.

## Three tracks

1. **NOVA-Scratch:** NOVA's decoder-only Transformer, tokenizer, approved
   training corpus, training recipe, checkpoints, and evaluation.
2. **NOVA-Adapt:** optional LoRA/QLoRA experiments on licensed third-party
   open-weight models. These do not create NOVA-owned base weights.
3. **NOVA-Core:** NOVA-owned orchestration, retrieval, tools, memory policy,
   claim verification, evaluation, and product APIs.

## Current scratch trainer

The scratch runner:
- starts neural model weights randomly;
- assigns complete documents to train or validation;
- fits either NOVA's word-level tokenizer or byte-level BPE tokenizer on training documents only;
- records source, licence, consent assertion, file hash, and split membership;
- writes separate train and validation token files;
- saves best/last checkpoints with optimizer, scaler, and RNG state;
- binds resume checkpoints to the same corpus fingerprint and model config;
- supports CPU, CUDA, and Apple MPS when available.

This reduces one source of validation leakage. It does not detect paraphrases,
source-family overlap, or every form of contamination. Human review and a
final held-out test set remain necessary.

## Current original corpus

The repository includes 100 original project-authored educational, technical and structured dialogue documents under `training/corpus/texts/`, registered in `corpus_manifest.json`. The manifest records project authorship, use/consent basis, exact file paths, and the project owner's attestation that all 100 documents were reviewed against six criteria. Automated checks verify the recorded fields but cannot independently prove the review or establish factual accuracy. The collection is also connected to NOVA-Core's built-in retrieval index. This is a broader research seed, not an encyclopaedia or a sufficient dataset for a capable general assistant. Continue adding diverse, reviewed material and retain provenance for every document.

Do not use private chats, personal records, credentials, copyrighted books, or scraped websites without a valid rights basis and appropriate consent.

## Corpus quality audit

Before a new training run, inspect corpus integrity, explicit administrative metadata, and vocabulary coverage. The cleaner removes explicitly labelled metadata lines, leading YAML frontmatter, and trailing provenance/review sections from generated training copies; source documents remain unchanged:

```bash
python training/audit_corpus_text_cleaning.py --output training/corpus/text-cleaning-audit.json
python training/audit_dialogue_corpus.py --output training/corpus/dialogue-audit.json
python training/audit_corpus.py --output training/corpus/audit-report.json
```

The audit checks manifest paths, consent/provenance fields, duplicate document hashes, document-level train/validation split reproducibility, and unknown-token rates for the NOVA word-level tokenizer. The validation tokenizer is fitted on the training documents only, matching the pretraining pipeline.

Optionally enforce a maximum validation unknown-token rate:

```bash
python training/audit_corpus.py --max-validation-unknown-rate 0.10
```

Pretraining also records per-split token coverage in `training_manifest.json`. To make the trainer stop when validation unknown-token coverage is too high, pass `--max-unknown-rate 0.10`. No threshold is forced by default because the right threshold depends on corpus quality and tokenizer design.

Run the audit unit tests with:

```bash
python -m unittest discover -s training -p "test_*.py"
```

## NOVA byte-level BPE tokenizer v1

NOVA now has a separate deterministic byte-level BPE implementation
(`nova-byte-bpe-v1`) with UTF-8 byte fallback, stable merge ordering,
special-token handling, and JSON save/load. It is optional; the established
`nova-word-v1` format remains the default for backward compatibility.

Compare both tokenizers on the same document-level train/validation split:

```bash
python training/compare_tokenizers.py --vocab-size 2000 --output training/runs/tokenizer-comparison.json
```

Start a fresh BPE research run (do not reuse a word-tokenizer run directory):

```bash
python training/pretrain_from_scratch.py --tokenizer bpe --vocab-size 2000 --output training/runs/nova-scratch-bpe-v0.0.5
```

The scratch inference server, instruction fine-tuner, and held-out evaluator recognise either tokenizer format from
`tokenizer.json`. The SFT checkpoint records its tokenizer type so inference can verify compatibility. A checkpoint's vocabulary and tokenizer format are coupled;
never replace the tokenizer file beside an existing checkpoint. BPE guarantees
byte coverage, not factual knowledge or assistant quality, and can produce
longer sequences than a word tokenizer. Select it only after comparing
sequence lengths, throughput, and held-out loss.

BPE is supported by instruction fine-tuning and held-out evaluation as well. Supply the BPE base checkpoint and its matching tokenizer; do not substitute a word-level tokenizer.

Run tokenizer unit tests:

```bash
python -m unittest discover -s training -p "test_nova_bpe_tokenizer.py"
```

## Run a first CPU research experiment

The defaults are intentionally small so that a first run is realistic on a
modest CPU. They are smoke-test settings, not production model settings.

```bash
pip install -r training/requirements-scratch.txt
python training/pretrain_from_scratch.py \
  --corpus training/corpus \
  --manifest training/corpus/corpus_manifest.json \
  --output training/runs/nova-scratch-v0.0.5
```

For a larger supported GPU, explicitly increase dimensions and steps after
checking available memory. Do not assume a phone can train a useful
multi-billion-parameter model.

To inspect available hardware:

```bash
python training/compute_engine.py --device auto
```

To resume an interrupted run, preserve the run directory and use a larger total
target step count with `--resume training/runs/<run>/last.pt`. The script
rejects a resume if the corpus fingerprint or architecture differs.

## NOVA Portable Compute

`training/compute_engine.py` detects CPU, CUDA, and Apple MPS devices and
selects an available device. It is NOVA-owned compute orchestration software,
not a physical GPU. Software cannot manufacture GPU silicon or add compute
capacity beyond the host hardware.

## Research-run status

A previous small CPU research experiment was executed against an earlier corpus version using the NOVA tokenizer/model design. Its checkpoint bundle is an experiment artifact, not a production release and not automatically installed in the hosted API. It is not a checkpoint trained on the current 100-document corpus. Run the repository trainer again to create a reproducible checkpoint for the current corpus.

## Compute reality

No AI PC or cloud GPU is required for a small CPU research experiment. A
compatible GPU is strongly recommended for larger runs. GPU time, storage,
and data transfer may cost money and may require an adult-owned account. The
repository does not provision paid compute. Do not start paid compute without
an approved budget and shutdown plan. See the cloud GPU runbook.

## Reproducible instruction tuning and evaluation

The complete staged workflow is documented in [REPRODUCIBLE-PIPELINE.md](REPRODUCIBLE-PIPELINE.md). It includes:
- a JSONL dataset validator with provenance, human-review and split-isolation checks;
- supervised instruction tuning from a NOVA-owned scratch checkpoint, masking user/system tokens so only assistant answers contribute to loss;
- a separate held-out evaluation runner that does not expose test answers to training;
- run manifests with checkpoint and dataset hashes, seed, hyperparameters and software versions.

The repository includes 75 synthetic dialogue documents (four or five question/answer pairs each; the audit reports the exact total) in the 100-document corpus. `sft_nova.py` can use those pairs after the manifest review gate passes; the gate relies on the project owner's recorded attestation and does not independently verify review actions. The separate JSONL route (`finetune_instructions.py`) has no committed pre-approved train/validation/test dataset. Add original examples and have a human review every record before setting `review_status` to `approved`. The JSONL trainer deliberately rejects unreviewed examples.

## Adaptation, evaluation, and release

The current scratch trainer is next-token pretraining only. It does not
instruction-tune NOVA, align it for safe assistant behaviour, or establish
factuality. A separate supervised fine-tuning stage, held-out evaluations,
privacy/memorisation checks, human review, model card, and rollback plan are
required. Track each gate in the release checklist.

A training script in GitHub is not a trained model. A saved checkpoint is not
a production assistant. Keep training, evaluation, deployment, and activation
as separate verified stages.


## End-to-end source verification

Run both unit-test suites before training:

```bash
python -m unittest discover -s training -p "test_*.py"
python -m unittest discover -s inference -p "test_*.py"
```

Then inspect the complete dry-run plan:

```bash
python training/training_orchestrator.py --output-dir training/runs/nova-first-research
```

The tests and dry run are software checks only. They do not train weights,
prove answer quality, or approve a release. The current repository does not
contain an approved SFT train/validation/test set, so do not supply SFT paths
until each split has been created and human-reviewed. For the first
scratch-only experiment, use a separately approved held-out test file and
follow [the end-to-end runbook](NOVA-END-TO-END-RUNBOOK.md).

## Central pipeline controller

`training/training_orchestrator.py` is the canonical controller. It coordinates corpus auditing, word-vs-BPE
comparison, optional scratch pretraining, optional SFT dataset validation,
instruction fine-tuning, held-out evaluation, and the human-reviewed
research-demo release gate. It runs each stage as a separate Python process,
stops on the first failure, and records stage names and exit codes in its
terminal output.

The default is a **dry run**: it prints the complete plan and executes nothing.

Preview corpus audit + tokenizer comparison:

```bash
python training/training_orchestrator.py
```

Run audit, comparison, and a fresh small CPU BPE pretraining experiment:

```bash
python training/training_orchestrator.py --execute --pretrain --tokenizer bpe --device cpu --pretrain-steps 40
```

Run the full pipeline when approved SFT train/validation/test JSONL files are
available:

```bash
python training/training_orchestrator.py --execute --pretrain --tokenizer bpe --device cpu --train data/sft/train.jsonl --validation data/sft/validation.jsonl --test data/sft/test.jsonl
```

To adapt an existing checkpoint instead, omit `--pretrain` and supply
`--base-checkpoint path/to/best.pt`. The three SFT split files must all be
provided together. A human review JSON may be supplied with `--review` only
after reviewing the generated evaluation report; the controller never
fabricates human approval.

The controller is local and does not run on GitHub's file-edit service or the
Render API. A successful GitHub commit does not execute training. Do not pass
`--execute` until dependencies are installed and the datasets/checkpoint are
present on the machine running Python. No paid APIs or cloud GPU services are
called.


### Pipeline preflight

The orchestrator begins with `training/preflight.py`. It checks the Python
version, corpus and manifest paths, document-file presence, output-directory
parent, and training dependencies when model training is requested. It writes
`preflight-report.json` and blocks later stages if a prerequisite is missing.
Preflight is a readiness check, not a substitute for executing and validating
each subsequent stage.


## NOVA research runtime and experiment telemetry

The scratch pretrainer and instruction fine-tuner append structured progress
and checkpoint events to `events.jsonl` in their run directory. Events include
evaluation losses, checkpoint-save events, best-effort CPU/resource snapshots,
and SHA-256 fingerprints for available checkpoint/tokenizer files. The
orchestrator also records stage start, completion, and failure events in its
own run directory.

Generate an offline HTML and JSON report for a run:

```bash
python training/runtime_dashboard.py --run-dir training/runs/orchestrated-v1
```

The orchestrator adds this dashboard step automatically after the planned
training/evaluation stages. Open the generated `dashboard.html` locally.
Telemetry is append-only and dependency-free. Resource readings vary by
operating system; hashes prove artifact identity, not model quality. The
dashboard is an offline report, not a live hosted service or production
approval. Test the telemetry and dashboard with:

```bash
python -m unittest discover -s training -p "test_runtime_*.py"
```


## NOVA checkpoint registry and recovery

Every scratch-pretraining and instruction-tuning checkpoint save is registered
in the run's parent directory as `checkpoint-artifact-registry.jsonl`. Registry entries
record the run root, relative checkpoint path, file size, registration time,
and SHA-256. The registry is append-only and duplicate registrations are
idempotent. Verification hashes files without loading or deserializing them.

Verify all registered entries:

```bash
python training/checkpoint_artifact_registry.py --registry training/runs/checkpoint-artifact-registry.jsonl verify --all
```

Recover the newest intact registered checkpoint to a new, non-existing path:

```bash
python training/checkpoint_artifact_registry.py --registry training/runs/<run>/checkpoint-artifact-registry.jsonl recover-latest --destination training/recovery/restored.pt
```

Recovery never overwrites an existing destination and rechecks the copied
file's hash. It does not deserialize the checkpoint or guarantee compatibility:
use the normal tokenizer/configuration checks and evaluation before resuming.
The orchestrator verifies the registry after training stages. Registry
verification and file hashes establish integrity only, not model quality,
safety, or production readiness.

Tests:

```bash
python -m unittest discover -s training -p "test_checkpoint_registry.py"
```


## NOVA model lineage and version comparison

Index every scratch-pretraining and SFT manifest below a run directory:

```bash
python training/model_lineage.py --root training/runs \
  --index training/runs/model-lineage.jsonl index
```

Compare runs only when stage, architecture, tokenizer format, model
configuration, and (for SFT) parent checkpoint identity match:

```bash
python training/model_lineage.py --root training/runs \
  --index training/runs/model-lineage.jsonl compare \
  --output training/runs/model-comparison.json
```

The index stores manifest, checkpoint, and tokenizer SHA-256 fingerprints,
model/configuration details, training status, and validation loss. Re-indexing
the same unchanged manifest is idempotent; a changed manifest creates a new
lineage record. The orchestrator indexes and compares after checkpoint
verification, then generates one consolidated dashboard from the complete
pipeline output directory, including nested training events and checkpoints.

Validation loss can rank comparable experiments, not factuality, safety,
helpfulness, or general capability. The tool never automatically selects or
activates a production model. A lineage record also does not independently
validate dataset rights or human review.


## Optional gated serving package stage

When `--review review.json` is supplied together with a checkpoint and
held-out test evaluation, the orchestrator runs the human research-demo release
gate and then prepares a hash-matched `serving-package`. If the gate blocks,
the pipeline stops and no package is created. Without a real review file,
packaging is skipped. This is still research-demo packaging, never production
activation.

After packaging, independently re-check the package before loading it:

```bash
python training/verify_serving_package.py --package-dir path/to/serving-package
```

The verifier checks the exact three-file layout, rejects symlinks, and verifies
checkpoint/tokenizer hashes, sizes, and tokenizer-format agreement. It never
deserializes model weights and cannot establish model quality or safety. Its
unit tests are included in the full training test suite.


## Checkpoint compatibility gate

Before the central controller registers a checkpoint, it now runs
`training/validate_checkpoint.py` against the matching `tokenizer.json`.
The validator checks checkpoint structure, model configuration, strict model
weight shapes/keys, tokenizer format/type, vocabulary size, required special
tokens, and SHA-256 fingerprints. A mismatch stops the pipeline before
registration.

Run it manually only on a checkpoint whose origin you trust:

```bash
python training/validate_checkpoint.py --checkpoint training/runs/<run>/best.pt
```

PyTorch checkpoint loading uses Python serialization and is not safe for
untrusted files. Do not validate arbitrary downloads. Compatibility does not
establish model quality, safety, or production readiness.


## Independent capability evaluation scorecard

After held-out inference, the central controller now creates
`evaluation-scorecard.json` with per-category example counts, nonempty
response rates, exact-match diagnostics, keyword-hit diagnostics, and a
coverage status for reasoning, mathematics, science, coding,
instruction-following, factuality, and safety/privacy.

The scorecard is generated by:

```bash
python training/evaluation_suite.py \
  --evaluation-report training/runs/<run>/evaluation.json \
  --output training/runs/<run>/evaluation-scorecard.json
```

The category benchmark authoring and review requirements are documented in
[evaluation/README.md](evaluation/README.md). The repository deliberately
does not invent or pre-approve benchmark examples. Each held-out test record
must be reviewed by a human before evaluation. Category coverage is not a
capability pass, and these automated metrics do not establish correctness,
factuality, privacy, safety, or release readiness.

Compare two checkpoint evaluation reports on the exact same held-out test
file (the tool checks matching test SHA-256 and case IDs):

```bash
python training/compare_evaluations.py \
  --baseline training/runs/baseline/evaluation.json \
  --candidate training/runs/candidate/evaluation.json \
  --output training/runs/model-evaluation-comparison.json
```

This reports descriptive per-category changes, not statistical significance
or a model-quality certification.


See [MILESTONE-INDEPENDENT-EVALUATION.md](MILESTONE-INDEPENDENT-EVALUATION.md)
for the delivered evaluation tooling and the remaining verification steps.


### Pipeline safety order

The central controller now validates a supplied base checkpoint before
instruction tuning, validates a freshly pretrained scratch checkpoint before
using it as an SFT base, and validates the final tuned checkpoint before
held-out evaluation. Checkpoint registration follows successful compatibility
validation. A stage failure stops the controller before later stages run.


## Strict held-out inference input checks

Before generating any predictions, `evaluate_nova.py` now requires each evaluation row to contain a non-empty category, prompt-only system/user messages, valid expected-term data, explicit consent, `review_status: "approved"`, and a human review record with reviewer and strict `YYYY-MM-DD` date. This prevents a manually edited approval flag by itself from bypassing the review-export workflow. The evaluator copies the review attribution into each prediction record for auditability.

Run its input-validation tests with:

```bash
python -m unittest discover -s training -p "test_evaluate_nova_input.py"
```

This is a provenance/structure check; it cannot independently prove that a human review actually occurred or that the reviewer was competent. Keep the approval manifest and source review log alongside evaluation artifacts.

## NOVA-Scratch reproducibility fingerprints

Each scratch checkpoint and `training_manifest.json` now records a `nova-run-fingerprints-v1` record. It hashes the exact source corpus manifest, document split, tokenizer file, train/validation token streams, and stable training settings (architecture dimensions, batch size, learning rate, seed, deterministic mode, validation fraction, tokenizer type, and device). The target total step count is intentionally excluded so a run can be extended by resuming.

Resume now fails closed if any fingerprint differs. This protects against silently resuming with a changed corpus manifest, tokenizer, token data, or incompatible settings. The fingerprint is an integrity/provenance check, not proof that training is deterministic across different hardware or software builds.

Run the focused tests with:

```bash
python -m unittest discover -s training -p "test_run_fingerprints.py"
```

## Reproducible tokenizer benchmark v2

The tokenizer comparison now validates every manifest entry's consent assertion,
source and licence/ownership basis, safe in-corpus path, UTF-8 content, unique
document hash, and declared document count. It trains both tokenizers on the
same seeded document split and reports separate train/validation sequence
lengths, unknown-token rate, vocabulary utilisation, fit time, and repeated
encoding throughput measurements.

Run it with:

```bash
python training/compare_tokenizers.py --vocab-size 2000 --repeats 3 \
  --seed 42 --output training/runs/tokenizer-comparison.json
```

The offline dashboard now reads this report and displays held-out token count,
encoding throughput, unknown rate and tokenizer fit time. These are tokenizer
microbenchmarks, not Transformer training speed or model-quality results.
Only matched-configuration pretraining and independent held-out evaluation can
compare next-token loss; even that does not establish factuality or safety.

## Matched tokenizer training comparison

Each new scratch training run now records:
- steps/second and estimated training tokens/second;
- elapsed training time and number of completed steps;
- peak CUDA allocated memory when training on CUDA (CPU peak RSS remains in best-effort runtime telemetry);
- validation token and UTF-8 byte counts;
- approximate held-out validation bits-per-byte, derived from token-average loss.

Because word and BPE token losses are measured over different token units, raw
validation loss per token must not be ranked across tokenizer formats. Create
separate runs with the same vocabulary budget, corpus split, seed, architecture,
target steps, device and all non-tokenizer settings:

```bash
python training/pretrain_from_scratch.py --tokenizer word --vocab-size 2000 --output training/runs/nova-word-run --context 64 --width 32 --layers 1 --heads 2 --batch-size 2 --steps 40 --seed 42 --device cpu
python training/pretrain_from_scratch.py --tokenizer bpe --vocab-size 2000 --output training/runs/nova-bpe-run --context 64 --width 32 --layers 1 --heads 2 --batch-size 2 --steps 40 --seed 42 --device cpu
```

After both runs complete, compare their manifests:

```bash
python training/compare_tokenizer_runs.py \
  training/runs/nova-word-run \
  training/runs/nova-bpe-run \
  --output training/runs/cross-tokenizer-comparison.json
```

The comparison rejects mismatched corpus fingerprints or experiment settings.
It ranks only approximate validation bits-per-byte and reports throughput,
CUDA allocated memory and checkpoint hashes. The offline dashboard displays
the result when the comparison JSON is placed in the dashboard root. This
metric is approximate and does not prove general language ability, factuality,
safety or production readiness. The script never selects or activates a model.

## NOVA training intelligence v0.3

The append-only run telemetry can now be analysed by
`training/regression_monitor.py`. It detects a latest validation-loss rise,
a sustained rise across adjacent windows, and a possible train/validation gap.
It is advisory only: it never interrupts training, selects a checkpoint,
modifies weights, or approves a release.

Run it after a completed or interrupted scratch run:

```bash
python training/regression_monitor.py \
  --run-dir training/runs/<scratch-run> \
  --output training/runs/<scratch-run>/regression-report.json
```

The central orchestrator automatically runs this monitor after scratch
checkpoint compatibility validation and before checkpoint registration. Its
report is included in the offline dashboard when present. A monitor warning
requires human inspection; short runs and stochastic mini-batches can create
noisy signals.

Checkpoint recovery remains integrity-first: the artifact registry verifies
SHA-256 before copying a recovery candidate and never overwrites an existing
destination. The scratch trainer writes checkpoints to a temporary file in
the same directory and atomically replaces the destination only after the
write completes. It saves `last.pt` at each evaluation boundary and restores
optimizer and random-number-generator state when resuming. A
process killed between evaluation boundaries can lose progress since the
previous checkpoint; choose a smaller `--eval-interval` when more frequent
recovery points are important.

## NOVA corpus and evaluation quality triage v0.4

The corpus audit now reports:
- candidate near-duplicate document pairs using five-token shingle Jaccard similarity (default threshold 0.80);
- document-level structural signals such as word/sentence/paragraph counts, headings, lists, code lines and lexical diversity;
- review-status counts and the number of documents marked human-reviewed in the manifest.

Run the audit with a stricter near-duplicate threshold when desired:

```bash
python training/audit_corpus.py --near-duplicate-threshold 0.75 --output training/corpus/audit-report.json
```

Near-duplicate matches are candidates for human inspection, not proof of copying. Structural profiles are triage signals, not a numeric quality score. The manifest records all 100 documents as reviewed based on the project owner's attestation; manifest flags are declarations, not independent proof of review. Embedded pending-review labels in source documents are stale metadata and are excluded from generated training copies by the conservative cleaner.

The evaluation scorecard now also reports empty responses, repeated normalized responses, response-length distribution and hashes of repeated outputs. These diagnostics help reveal collapse or generic-output patterns but cannot establish semantic quality. Review predictions individually before any release decision.


## NOVA multi-step reasoning evaluation v0.5

A separate draft benchmark lives at `data/evaluation/reasoning-draft.jsonl`. It contains eight original mathematics, physics, chemistry and statistics problems. Each item has a reviewer-editable `reasoning_rubric` with required step phrases and final-answer phrases. Every item is explicitly marked pending; it is not an approved test set and must not be used for release claims.

The evaluator validates and preserves optional rubric metadata on approved test items. After a real human reviewer has checked every item and completed the established approval workflow, run the ordinary held-out evaluator, then create a checklist report:

```bash
python training/evaluate_nova.py --checkpoint PATH_TO_CHECKPOINT --test PATH_TO_APPROVED_REASONING_TEST.jsonl --output reasoning-evaluation.json
python training/reasoning_scorecard.py --evaluation-report reasoning-evaluation.json --output reasoning-scorecard.json
```

The checklist scorer reports whether reviewer-authored phrases appear in each model response. It cannot establish that a step is logically valid, that a phrase is used correctly, or that the model has sound reasoning. Human subject-matter review remains mandatory. Do not mark draft examples approved merely to make the pipeline run.


## NOVA checkpoint-to-checkpoint evaluation comparison

Evaluate a baseline and candidate checkpoint against the exact same approved held-out JSONL file, then compare their reports:

```bash
python training/evaluate_nova.py --checkpoint training/runs/baseline/best.pt --test data/evaluation/approved-test.jsonl --output training/runs/baseline/evaluation.json
python training/evaluate_nova.py --checkpoint training/runs/candidate/best.pt --test data/evaluation/approved-test.jsonl --output training/runs/candidate/evaluation.json
python training/compare_checkpoints.py --baseline training/runs/baseline/evaluation.json --candidate training/runs/candidate/evaluation.json --output training/runs/checkpoint-comparison.json
```

The comparator requires matching held-out file hashes, exact case IDs, categories, and expected-phrase metadata. It reports exact-match, non-empty, and expected-phrase diagnostic deltas by category and identifies changed outputs. These are not semantic correctness metrics; inspect changed answers and obtain human review. The tool never selects, activates, or approves a checkpoint. Run its tests with `python -m unittest discover -s training -p "test_compare_checkpoints.py"`.


## NOVA error analysis and curriculum priorities

After generating a held-out evaluation report, create a review queue and skill-level curriculum priorities:

```bash
python training/analyze_errors.py --evaluation-report training/runs/current/evaluation.json --output training/runs/current/error-analysis.json
```

The report flags empty answers, exact-reference mismatches, missing expected phrases, missing reasoning checklist phrases, and groups them by category and optional `skill_tags`. These are candidate failures: phrase and exact-match checks can produce false positives, so verify the prompt, reference, and response manually. Use the resulting priorities to author separate original examples in a reviewed training split. Never move held-out test prompts or answers into training. The tool does not generate training data or change any checkpoint. Tests: `python -m unittest discover -s training -p "test_analyze_errors.py"`.


## Difficulty-aware curriculum planning

The error-analysis review queue preserves optional difficulty labels: `introductory`, `intermediate`, or `advanced`. The reasoning draft pack now includes difficulty and skill tags while every item remains pending human review.

Generate a curriculum plan after error analysis:

```bash
python training/curriculum_manager.py --error-analysis training/runs/current/error-analysis.json --output training/runs/current/curriculum-plan.json --min-skill-examples 2
```

The planner groups reviewed-candidate failures by skill and difficulty, filters skills below the minimum sample count, and proposes a progression from foundational to advanced review. It does not author examples, approve data, or start training. Tests: `python -m unittest discover -s training -p "test_curriculum_manager.py"`.


## NOVA dataset intelligence v0.9

The SFT dataset validator now requires explicit provenance and consent assertions, approved status, a human reviewer and valid ISO review date, difficulty labels, skill tags, valid message roles, assistant targets for train/validation, and prompt-only test examples. It checks unique IDs, normalized exact-prompt split isolation, and reports identical normalized assistant-answer overlaps as human-review warnings. It also reports skill and difficulty coverage for the training splits.

The validator additionally emits lexical near-duplicate prompt candidates using token-shingle Jaccard similarity. These are triage candidates only; lexical overlap is not semantic understanding and does not automatically reject examples. Review candidates before training.

Run:

```bash
python training/prepare_sft_dataset.py \\
  --train data/sft/train.jsonl \\
  --validation data/sft/validation.jsonl \\
  --test data/sft/test.jsonl \\
  --output data/sft/validated-manifest.json
python -m unittest discover -s training -p "test_prepare_sft_dataset.py"
```

No approved SFT dataset has been created by this development step. Existing draft evaluation material is not automatically training material. Human approval, factual checks, rights review, and split isolation remain mandatory.


## NOVA Learning Intelligence Engine v1.0

The learning-intelligence planner combines three separate signals:

- evaluation error-analysis counts and their skill/difficulty tags;
- training example coverage by skill and difficulty from the validated SFT manifest;
- the initial NOVA skill taxonomy in `training/skill_taxonomy.json`.

Run it directly after evaluation and error analysis:

```bash
python training/analyze_errors.py --evaluation-report training/runs/current/evaluation.json --output training/runs/current/error-analysis.json
python training/learning_intelligence.py \\
  --error-analysis training/runs/current/error-analysis.json \\
  --dataset-manifest training/runs/current/sft-dataset-manifest.json \\
  --taxonomy training/skill_taxonomy.json \\
  --output training/runs/current/learning-intelligence-plan.json
python -m unittest discover -s training -p "test_learning_intelligence.py"
```

The dataset manifest is optional when no approved SFT dataset is available. The central orchestrator automatically adds error analysis and learning-intelligence planning after held-out evaluation; when SFT data is part of the run, it also supplies the validated dataset coverage manifest. These stages only produce a review plan. They do not create examples, change model weights, or establish mastery. Evaluation phrase matching and small sample counts remain weak signals and must be checked by a human reviewer.

The dataset validator also reports per-skill, per-difficulty example counts so the planner can identify coverage gaps. A coverage gap is not proof of poor model performance, and no recorded error is not proof of mastery.


## NOVA Autonomous Research Cycle proposal v1.1

After held-out evaluation, error analysis, and the Learning Intelligence Engine, the central controller now creates `research-cycle-proposal.json` with `training/research_cycle_planner.py`.

The planner turns priority skills and difficulty coverage gaps into structured human authoring briefs. Each brief carries the source checkpoint and held-out test hashes, a stable proposal ID, suggested example count, held-out protection rules, and a pending approval field. The output includes required subject-matter, rights/consent, dataset-validation, approved-manifest, budget/compute, and post-training evaluation gates.

Run it manually:

```bash
python training/research_cycle_planner.py \\
  --learning-plan training/runs/current/learning-intelligence-plan.json \\
  --output training/runs/current/research-cycle-proposal.json \\
  --examples-per-gap 3
python -m unittest discover -s training -p "test_research_cycle_planner.py"
```

The planner does not generate the examples, approve content, alter checkpoints, provision compute, or start training. The example count is a planning default, not an empirically optimised value. The central orchestrator includes this stage only when a held-out test evaluation is configured. A research proposal is not an approved dataset; reviewers must create original material separately and pass it through the dataset validation gates before any SFT run.


## NOVA Experiment Management System v1.2

The orchestrator now creates a unique experiment record at the start of every executed run. The record is saved as `experiment.json` in that run directory, while lifecycle events are appended to `training/runs/experiments.jsonl` (or the selected output directory's parent). Records include a stable configuration fingerprint, compatibility key, source-artifact SHA-256 values, run status, stage history, and failure details.

Inspect or compare recorded experiments:

```bash
python training/experiment_manager.py --registry training/runs/experiments.jsonl list
python training/experiment_manager.py --registry training/runs/experiments.jsonl compare --output training/runs/experiment-comparison.json
```

Mark stale running records as interrupted after inspecting the relevant run age:

```bash
python training/experiment_manager.py --registry training/runs/experiments.jsonl recover-stale --older-than-seconds 3600
```

Recovery only marks records as interrupted. It does not resume or restart training. Experiment comparisons group runs by declared compatible settings; they do not rank model quality or select checkpoints. Inspect each run's manifests, source hashes, evaluation reports, and review status before drawing conclusions. The registry is append-only, and each run has a separate current `experiment.json` status snapshot.

Run the experiment manager tests with:

```bash
python -m unittest discover -s training -p "test_experiment_manager.py"
```


## NOVA Model Quality Intelligence v1.3

The controller now runs `training/model_quality_intelligence.py` after held-out evaluation and category scorecard generation. It scans the selected run root for `evaluation.json` reports, validates checkpoint and test SHA-256 values, deduplicates checkpoint identities, and groups reports only when they use the same held-out test-file hash. It reports non-empty, exact-match, and expected-keyword rates, empty responses, repeated-response instances, category coverage, and metric deltas against the previous report path in each group.

Run it independently:

```bash
python training/model_quality_intelligence.py \\
  --root training/runs \\
  --output training/runs/model-quality-intelligence.json
```

The offline dashboard displays the resulting history and regression signals. Report paths are sorted lexically, not inferred training timestamps; use chronologically meaningful run directory names when building a longitudinal history. Different held-out test hashes are kept separate. A single report is only a baseline. Exact-match and keyword metrics are weak signals, and a negative delta is a review prompt rather than proof of a regression. No checkpoint is ranked, selected, activated, or approved automatically.

Tests:

```bash
python -m unittest discover -s training -p "test_model_quality_intelligence.py"
python -m unittest discover -s training -p "test_runtime_dashboard.py"
python -m unittest discover -s training -p "test_training_orchestrator.py"
```


## Final release status

See [FINAL-RELEASE-STATUS.md](FINAL-RELEASE-STATUS.md) for the current evidence-based release gates and remaining human, CI, deployment and training requirements.

## Scalable architecture presets

NOVA now defines named architecture configurations in `training/model_presets.py`:

| Preset | Width | Layers | Heads | Context | Intended use |
|---|---:|---:|---:|---:|---|
| tiny | 128 | 4 | 4 | 128 | CPU smoke tests |
| small | 384 | 6 | 6 | 512 | Small research baseline |
| medium | 1,024 | 16 | 16 | 2,048 | Multi-GPU research target |
| large | 2,048 | 24 | 16 | 2,048 | Approximately 1.3B parameters |

Inspect a preset without allocating model weights:

```bash
PYTHONPATH=training python -c "from model_presets import preset_summary; import json; print(json.dumps(preset_summary('large'), indent=2))"
```

The large preset is a configuration target, not a recommendation to train on
Render free CPU, a phone, or an unverified GPU. The sizing report estimates
parameters and a lower bound for FP32 parameters, gradients and Adam moments;
it deliberately excludes activations, attention workspaces, framework
overhead, communication buffers and storage. Actual peak memory is higher.

## Distributed training foundations

`training/distributed_support.py` adds torchrun environment validation,
CUDA/NCCL and CPU/Gloo process-group setup, DDP wrapping, rank-aware random
seeds, model unwrapping and process-group cleanup. It does not provision
machines or launch a cloud cluster. The existing `pretrain_from_scratch.py`
runner now supports torchrun-launched DistributedDataParallel (DDP):
rank zero prepares tokenizer/token artifacts and writes checkpoints, each
worker samples distinct batches, gradients are synchronised by DDP, and
validation loss is averaged across workers. Checkpoint resumes are bound to
the worker count. DDP is data parallel, not model parallel: every worker
still holds a full model replica. Model-sharded FSDP/ZeRO is not implemented.

The first integration gate is a two-process CPU/Gloo test, followed by a
small CUDA/NCCL smoke test on hardware that is already available. No paid
compute is started automatically.

### Distributed pretraining commands

CPU/Gloo integration smoke test:

    torchrun --standalone --nnodes=1 --nproc_per_node=2 training/distributed_smoke.py

Example medium DDP run on four suitable GPUs:

    torchrun --standalone --nnodes=1 --nproc_per_node=4 training/pretrain_from_scratch.py --preset medium --device cuda --tokenizer bpe --batch-size 2 --steps 1000 --output training/runs/nova-medium-ddp

The batch size is per worker. Every worker must see the same corpus, manifest,
run directory and checkpoints. Resume with the same worker count. The large
preset's FP32 parameter/gradient/Adam-state lower bound is about 19 GiB per
replica before activations and framework overhead. DDP does not shard a model;
each GPU must hold a complete replica. FSDP/ZeRO is not yet implemented.

Large-run example, only on hardware that can hold the complete model:

    torchrun --standalone --nnodes=1 --nproc_per_node=4 training/pretrain_from_scratch.py --preset large --allow-large-model --device cuda --tokenizer bpe --batch-size 1 --steps 1000 --output training/runs/nova-large-ddp

Do not run this on Render free CPU or a phone. The allow-large-model flag
only acknowledges the memory warning; it does not provision compute or
promise that the run will fit. No paid service is activated automatically.

## NOVA decoder architecture v1

The base model is implemented in `training/nova_transformer.py` rather than wrapping `nn.TransformerEncoderLayer`. NOVA owns the causal multi-head attention module, pre-normalized residual decoder block, GELU feed-forward network, learned positional embeddings, tied token/output embedding matrix, and residual-projection initialization. Attention uses PyTorch's scaled-dot-product attention kernels with an explicit causal mode. The model starts from random weights; this is an original implementation of a standard decoder-only Transformer design, not a claim to reproduce proprietary GPT-4o internals.

The architecture tests cover tensor shapes, causal non-leakage, tied embeddings, finite backward gradients, invalid configuration handling, and agreement between the analytical parameter estimator and an instantiated tiny model. Run them with:

    PYTHONPATH=training python -m unittest training.test_nova_transformer_architecture training.test_model_presets training.test_distributed_support -v

Architecture v1 checkpoints are tagged `nova-decoder-v1`. Experimental
checkpoints produced by the earlier `nn.TransformerEncoderLayer` prototype
are not compatible with this new decoder block layout; start a fresh run
rather than attempting to resume those old prototype weights.
