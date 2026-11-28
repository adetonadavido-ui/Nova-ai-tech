# NOVA 100-document corpus review status

- Existing project-authored documents: **25**
- New original synthetic dialogue documents: **75**
- Total registered research documents: **100**

The 25 existing reference documents are authorised for controlled project research but have not been independently human-reviewed. The 75 new files contain original instructional explanations and five question-answer examples each; all 75 are marked `pending_independent_human_review`. They were drafted specifically for NOVA and do not reproduce third-party books or websites.

Automated checks can verify structure, word count, dialogue-pair counts, unique paths and hashes. They cannot certify factual accuracy. An independent human reviewer must check accuracy, clarity, duplication, safety and rights before public release or production use.

The 75 new dialogue files are included in controlled scratch research training to test whether varied examples reduce repetition collapse, but they are excluded from NOVA-Core shared retrieval until independently approved. This is an experiment, not a claim that synthetic data has been human validated. A failed quality gate means no deployment.

## How to complete the human review

The verification workflow generates `artifacts/corpus-review-packet.json`. Download the `nova-deep-research-experiment` artifact from the latest successful Actions run. For each of the 75 synthetic documents:

1. Open the exact Markdown file listed in the packet and inspect its full content.
2. Check factual accuracy against reliable references, clarity, duplication, safety, rights/provenance and usefulness as a training example.
3. Set `decision` to `approve`, `reject` or `revise`.
4. Fill in reviewer, timezone-aware ISO-8601 review time, and a short evidence note.
5. Mark all six checks true only if each really passed. An approval with any false or missing check is rejected by the validator.
6. Submit the completed packet as `--decisions` to `training/review_corpus_documents.py`. The script checks each file's SHA-256 so decisions cannot accidentally approve changed content.

Example command after placing the completed packet at `artifacts/corpus-review-decisions.json`:

```bash
python training/review_corpus_documents.py --decisions artifacts/corpus-review-decisions.json
python training/audit_dialogue_corpus.py --output artifacts/corpus-100-audit.json
```

Only documents marked `independently_human_reviewed` with a complete six-point audit trail become eligible for shared NOVA-Core retrieval. Rejected or revision-required documents stay excluded. Automated checks never substitute for the actual reviewer.
