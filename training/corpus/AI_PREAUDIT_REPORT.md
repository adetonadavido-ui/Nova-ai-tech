# NOVA corpus AI pre-audit report

**Audit date:** 2026-11-29  
**Scope:** All 100 document paths listed in `training/corpus/corpus_manifest.json`  
**Method:** AI-assisted content inspection of all 100 files, cross-document repetition review, and technical/safety/clarity screening. This is a preliminary automated/AI review, not independent human approval, legal advice, or a guarantee of correctness.

## Executive result

- **100/100 listed files were located and inspected.**
- **0 files are approved by this audit for independent-human-review status.** The manifest correctly keeps all 100 as not human reviewed.
- The foundational reference material is generally coherent and useful as introductory material. No obvious critical factual error was identified in the inspected foundational explanations, but claims have not been independently source-verified.
- The 75 newer topic-dialogue files (the numbered `dialogue-*-NN-v1.md` set) have a major dataset-quality problem: they reuse an almost identical five-question dialogue template and repeated generic assistant filler. This is a high-priority issue for instruction tuning.
- No obvious actionable harmful instructions, private personal data, or copied third-party passages were identified in the inspected content. This does not constitute a complete legal, privacy, or safety certification.

## Findings by priority

### High — repetitive synthetic instruction dialogues

Across the 75 numbered topic-dialogue files, the same dialogue structure is repeated:
1. definition question;
2. request for a simple example;
3. common-mistake question;
4. practical-use question;
5. understanding-check question.

The assistant answers also repeat stock phrases, including:
- “The key is to state the conditions under which the idea applies.”
- “This shows how the definition works in a concrete case.”
- “Check the assumptions before applying a rule.”
- “Choose a method that fits the evidence and explain its limits.”
- “Try explaining the idea in your own words…”

These repeated strings make the corpus look templated rather than like varied, natural tutoring conversations. The filler sometimes does not answer the actual question. This can teach NOVA to produce generic, repetitive responses instead of addressing the user's exact request.

**Recommendation:** Rewrite or exclude these 75 files from instruction tuning until each dialogue is made natural, varied, context-specific, and checked. Keep the underlying accurate core explanations as draft reference material where appropriate.

### High — grammar and question formulation

Many generated prompts use grammatically incorrect singular/plural constructions, for example:
- “What is algebraic expressions?”
- “What is ratios and proportions?”
- “What is Newton's laws?”
- “What is electric circuits?”
- “What is ecological relationships?”

**Recommendation:** Correct each question to natural English (for example, “What are ratios and proportions?”) and vary question intent rather than applying one template to every subject.

### Medium — awkward generated answer formatting

Many example answers start with “For example, A…” or “For example, If…”, producing an unnecessary capital letter after the introductory phrase. Some “common mistake” answers mechanically prepend “A frequent mistake is this:” to an already complete sentence. This is readable but unnatural and should be edited.

### Medium — topic-specific precision and scope

The following items deserve a human subject-matter check:
- `dialogue-geography-04-v1.md`: the opening definition discusses climate zones, while the document title is “Climate adaptation”. Add a direct definition of climate adaptation and make the climate-zone sentence supporting context.
- `dialogue-physics-03-v1.md` and the physics reference: state the conditions for using (F=ma) (net force, classical mechanics, and constant mass in the simple form) when teaching it as a general rule.
- `dialogue-physics-05-v1.md`: explicitly state that (V=IR) applies to an ohmic resistor under the relevant conditions; the current wording does say “ohmic resistor”, which is good, but should be reinforced in the worked explanation.
- `dialogue-earth-02-v1.md`: “plates move over the underlying mantle system” is a simplification; a reviewer should clarify the lithosphere/asthenosphere relationship without implying plates float on a liquid mantle.
- `dialogue-agriculture-03-v1.md`: the legume example should say nitrogen fixation depends on compatible symbiotic microorganisms and conditions.
- `dialogue-biology-03-v1.md`: the inheritance example is very brief; include a clearly stated simple Mendelian assumption if a Punnett-square probability is taught.
- `dialogue-economics-01-v1.md`: the price conclusion is correctly qualified as a standard-model tendency; preserve that qualification in any rewrite.

### Medium — training-format and metadata handling

The numbered topic files contain explanatory prose, provenance notes, and embedded `<|user|>` / `<|assistant|>` markers. Before instruction tuning, verify that the dataset loader extracts only intended conversation turns and does not accidentally train on headings, review-status labels, or provenance boilerplate as assistant answers.

The manifest records project authorship and project-owner authorization, but a human reviewer should still verify the rights basis and the intended training use for every document. A checksum can detect changes; it cannot establish factual truth or legal permission.

### Low — coverage and pedagogy

The foundational reference documents cover useful introductory areas, but most are concise summaries rather than full teaching material. Add worked calculations, boundary cases, counterexamples, source-backed facts, and multi-turn follow-up dialogues. For numerical examples, retain units and show the calculation where useful.

## Technical spot-checks

The inspected examples below are internally consistent at an introductory level:
- `mathematical-reasoning.md`: the linear-equation example gives (x=5); the balanced water equation gives a (2:1:2) coefficient ratio.
- `dialogue-math-02-v1.md`: (5x-3=17) gives (x=4).
- `dialogue-math-03-v1.md`: the notebook price scales from 600 for 3 to 1,000 for 5 at the same unit price.
- `dialogue-math-05-v1.md`: a fair six-sided die has (P(\text{even})=3/6=1/2).
- `dialogue-physics-01-v1.md`: 250 cm equals 2.50 m.
- `dialogue-physics-03-v1.md`: 12 N on 3 kg gives 4 m/s² under the stated net-force model.
- `dialogue-physics-05-v1.md`: 6 V across 3 Ω gives 2 A for an ohmic resistor.
- `dialogue-chemistry-03-v1.md`: (2H_2+O_2\rightarrow2H_2O) gives the ratio (2:1:2).
- `dialogue-chemistry-04-v1.md`: hydrochloric acid and sodium hydroxide form sodium chloride and water in neutralisation.
- `dialogue-economics-02-v1.md`: an index increase from 120 to 126 is 5%.
- `dialogue-finance-01-v1.md`: 100 units compounded annually at 10% becomes 110 after one year and 121 after two years.
- `dialogue-geography-01-v1.md`: at 1:50,000, 2 cm represents 1 km.

These are spot-checks, not an exhaustive proof of every factual statement.

## Safety and privacy screening

The corpus is educational and technical. Defensive cybersecurity material is framed around authorised systems, secure configuration, and defensive testing. The agriculture and environment material is high-level and does not provide dangerous operational instructions. The inspected documents did not appear to contain personal records, credentials, or private conversations. A human reviewer must still check the complete files and their provenance.

## Recommended remediation plan

1. Keep all 100 records marked pending human review.
2. Rewrite the 75 numbered dialogue files to remove repetitive filler, correct grammar, vary dialogue structure, and make every answer directly responsive.
3. Correct the topic-specific issues listed above.
4. Run a duplicate/near-duplicate check and inspect the actual training-data extraction output.
5. Prepare a reviewer packet containing each file, its source/rights basis, checksums, and the six review questions.
6. Have a qualified human reviewer inspect each file and record their own findings, reviewer identity, timestamp, and checklist results.
7. Re-run the existing corpus gate only after genuine review evidence is entered.

## Remediation status

- Rewrote the instruction-tuning dialogue sections in all 75 numbered topic-dialogue files to remove stock filler and vary the prompts.
- Retained each file's core explanation, example, misconception and practical-application content.
- Corrected the climate-adaptation definition in `dialogue-geography-04-v1.md`.
- Clarified the lithosphere/asthenosphere relationship in `dialogue-earth-02-v1.md`.
- These are AI-assisted edits and still require human verification. The original AI pre-audit included several mismatched path-specific examples; the corrected notes above supersede those examples.

## Review status

**AI pre-audit: completed for all 100 listed documents.**  
**Independent human review: pending for all 100 documents.**  
**Training gate: must remain closed.**

Do not change `human_reviewed`, `review_status`, reviewer identity, timestamps, or checklist values based on this AI report. This report is evidence to support human review, not a substitute for it.
