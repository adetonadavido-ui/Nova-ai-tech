# NOVA training corpus workspace

This folder is a governed workspace, not a pre-populated training dataset. No
corpus has been supplied or approved yet. The example manifest is a template,
not a grant of rights.

## Add reviewed documents

1. Write original educational or technical material, or obtain a clear licence
   or written permission that permits machine-learning training.
2. Save UTF-8 `.txt` or `.md` documents under `training/corpus/`.
3. Add every file to `corpus_manifest.json` with its exact source, licence or
   ownership basis, and an explicit consent assertion.
4. Have a human reviewer check factual quality, privacy, duplicates, harmful
   content, and rights before inclusion.
5. Keep related documents together where possible. The random document split
   cannot automatically detect paraphrases or documents from the same source.

## Manifest example

Copy `corpus_manifest.example.json` to `corpus_manifest.json` and replace
the placeholders with truthful entries:

```json
{
  "documents": [
    {
      "path": "texts/math-basics-001.md",
      "source": "Original NovaTech-authored lesson",
      "license": "Owned original content; author approval recorded",
      "consent": true
    },
    {
      "path": "texts/computing-basics-001.txt",
      "source": "Original NovaTech-authored guide",
      "license": "Owned original content; author approval recorded",
      "consent": true
    }
  ]
}
```

Do not copy these descriptions unless they are actually true. The `consent`
field is a governance assertion, not a substitute for legal review.

## Exclude by default

- Private chats, student records, medical or financial details, passwords, API
  keys, private repositories, and other personal or confidential information.
- Copyrighted books, paid course materials, scraped websites, or datasets whose
  terms do not clearly permit this use.
- Documents with unknown authorship, unclear provenance, or unverifiable rights.
- Duplicate, corrupted, low-quality, or unreviewed material.

## Data quality and scale

The trainer checks that each split contains enough tokens for the configured
context. That is only a technical smoke-test threshold, not enough data to make
a useful general-purpose language model. A tiny corpus can be memorised and can
produce misleading validation loss. Build a diverse, reviewed corpus across
the intended subject areas and keep a separate final test set.

Do not commit private or restricted datasets to a public repository. Store
large or restricted data in access-controlled storage and preserve checksums,
licence records, exclusions, and reviewer decisions with each run.

## Conversational examples are a later stage

The current NOVA-Scratch runner performs next-token pretraining. It does not
instruction-tune the model or teach reliable assistant behaviour. Conversation
role markers in a document are only useful once a separately governed
instruction-tuning pipeline has been implemented and evaluated.
