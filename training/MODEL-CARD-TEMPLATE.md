# NOVA-Scratch model card — template

> Status: NOT RELEASED. Complete this document only after a real training run
> and independent review. Do not fill unknown values with estimates.

## Model identity

- Model name: NOVA-Scratch
- Version:
- Checkpoint SHA-256:
- Training code commit:
- Training date:
- Release owner and reviewers:
- Release status: research / internal test / approved release

## Intended use

Describe the narrow tasks this exact checkpoint has been evaluated for.
Do not claim general assistant capability from next-token loss alone.

## Architecture

- Architecture:
- Parameter count:
- Tokenizer type and vocabulary size:
- Context length:
- Initialisation: random (for NOVA-Scratch)
- Training objective:
- Training steps:
- Optimizer and learning-rate schedule:

## Training data and rights

- Corpus manifest fingerprint:
- Document count by split:
- Token count by split:
- Sources and licence/permission basis:
- Excluded data categories:
- Deduplication and contamination review:
- Privacy and sensitive-data review:
- Data reviewer sign-off:

Do not publish private source text or personal data in this card.

## Training compute and reproducibility

- GPU model and memory:
- Software versions:
- CUDA/PyTorch versions:
- Random seed:
- Training duration:
- Checkpoint and artifact locations:
- Resume history:
- Reproduction instructions:

## Evaluation

Report measured results with dataset versions, sample sizes, methodology, and
limitations. Keep the final test set separate from training and tuning.

| Evaluation area | Dataset/version | Result | Reviewer | Limitations |
|---|---|---|---|---|
| Held-out language modelling | | | | |
| Factuality / source support | | | | |
| Reasoning and mathematics | | | | |
| Coding | | | | |
| Instruction following | | | | |
| Safety and refusal behaviour | | | | |
| Privacy / memorisation | | | | |
| Calibration / uncertainty | | | | |

## Limitations and risks

List known failure modes, unsupported languages/tasks, hallucination risks,
prompt-injection weaknesses, privacy risks, and deployment constraints.

## Human review and release decision

- Data rights approval:
- Safety review:
- Independent evaluation review:
- Deployment capacity/cost review:
- Rollback plan:
- Final decision and date:

A checkpoint is not approved merely because the training script completed.
