# NOVA instruction-tuning data specification

This describes a future NOVA-Scratch assistant-adaptation stage. It is a data
contract and preparation guide, not a claim that a supervised fine-tuning (SFT)
trainer or approved dataset already exists.

## Required JSONL shape

One conversation per line:

```json
{
  "id": "stable-example-id",
  "messages": [
    {"role": "system", "content": "A reviewed instruction for the assistant."},
    {"role": "user", "content": "A task written by the dataset author."},
    {"role": "assistant", "content": "A verified, high-quality answer."}
  ],
  "source": "Original NovaTech-authored example",
  "license": "Owned original content; author approval recorded",
  "consent": true,
  "review_status": "approved"
}
```

The values above are placeholders for schema illustration, not a training item.
Use only roles `system`, `user`, and `assistant` until a later trainer
explicitly supports additional roles. Each record must include at least one
user message and one assistant answer. Keep the conversation order intact.

## Quality requirements

- Use original or explicitly licensed/permissioned examples.
- Verify factual answers and attach source references in the dataset governance
  record when the answer depends on external facts.
- Include diverse tasks and clear examples of when NOVA should say it does not
  know, ask for clarification, or identify uncertainty.
- Keep unsafe, privacy-invasive, deceptive, or rights-violating examples out.
- Do not use private chats, personal records, passwords, or confidential data.
- Deduplicate exact and near-duplicate examples and inspect source overlap.
- Human-review every record before it is marked approved.

## Split policy

Maintain separate files for training, validation, and final testing. Split by
source, author, or topic family where practical so near-duplicate answers do
not appear across splits. The final test file must not be used for tokenizer
fitting, pretraining, SFT, hyperparameter selection, or prompt development.

## Do not overclaim

A well-formed JSONL file is not a trained assistant. SFT must be implemented,
run from a verified NOVA-Scratch checkpoint, evaluated on held-out data, and
reviewed before the resulting checkpoint can be considered for staging.
