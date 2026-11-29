# NOVA human corpus review guide

This guide explains how to review the 100 corpus documents and record genuine human findings. The AI pre-audit is a helper, not an approval.

## Review each document yourself

Open every linked document below. Read the whole file, including its explanation, example, misconception, practical application, dialogue, and provenance statement. Do not approve a file just because the AI report says it looks acceptable.

For each file, check:

1. **Factual accuracy:** verify factual claims, calculations, units, definitions, and important conditions. Use reliable references for claims you cannot confidently verify.
2. **Clarity:** check that explanations are understandable, grammatically correct, and suitable for the intended learner.
3. **Nonduplication:** compare with other corpus entries; check for copied wording, repeated filler, and near-duplicate examples.
4. **Safety:** check for harmful, dangerous, privacy-invasive, or misleading instructions.
5. **Rights and provenance:** confirm the material's origin, ownership/licence, and that the project has permission to use it for training.
6. **Training quality:** check that dialogue answers directly address the questions and do not include irrelevant boilerplate, headings, or metadata as assistant responses.

If you find a problem, do not approve the file yet. Write down the exact issue, correct it, then re-read the corrected version. Keep evidence of what you checked.

## Recording an approval

The review gate requires each manifest document record to contain all of the following:
- `human_reviewed: true`
- `review_status: "independently_human_reviewed"`
- `reviewer`: the actual human reviewer's name or accountable identifier
- `review_notes`: specific notes describing what was checked and any corrections made
- `reviewed_at`: an ISO-8601 timestamp including timezone, e.g. `2026-11-29T14:30:00+01:00`
- `review_checks`: all six checks below set to true:
  - `factual_accuracy`
  - `clarity`
  - `nonduplication`
  - `safety`
  - `rights_and_provenance`
  - `training_quality`

Example structure for a document record (replace the example values with truthful details only):

```json
{
  "human_reviewed": true,
  "review_status": "independently_human_reviewed",
  "reviewer": "ACTUAL REVIEWER",
  "review_notes": "Read the complete document; checked the calculation against a reliable reference; corrected the example wording; verified source and training-use rights.",
  "reviewed_at": "2026-11-29T14:30:00+01:00",
  "review_checks": {
    "factual_accuracy": true,
    "clarity": true,
    "nonduplication": true,
    "safety": true,
    "rights_and_provenance": true,
    "training_quality": true
  }
}
```

Do not use the example timestamp or notes as if they were your own. Only set a checklist value to true after you have actually checked it. If you are the material's author or project owner and your review would not meet the project's independence standard, ask a knowledgeable person who was not involved in preparing it to review and sign off.

## Where to record the results

Edit `training/corpus/corpus_manifest.json` in GitHub. Find the matching object by its `path`, and add the fields above to that object. Save the edit only after the document has passed all six checks. Repeat for each of the 100 entries. Leave unresolved documents pending.

After the manifest has genuine review evidence for all 100 documents, rerun the corpus gate. It will identify any missing fields or documents that still need review.

## Document checklist

1. [ ] [texts/computing-foundations.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/computing-foundations.md)
2. [ ] [texts/data-and-privacy.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/data-and-privacy.md)
3. [ ] [texts/mathematical-reasoning.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/mathematical-reasoning.md)
4. [ ] [texts/scientific-method.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/scientific-method.md)
5. [ ] [texts/software-engineering.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/software-engineering.md)
6. [ ] [texts/ai-model-basics.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/ai-model-basics.md)
7. [ ] [texts/algorithms-and-data-structures.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/algorithms-and-data-structures.md)
8. [ ] [texts/databases-and-data-modeling.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/databases-and-data-modeling.md)
9. [ ] [texts/networks-and-internet.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/networks-and-internet.md)
10. [ ] [texts/operating-systems-and-computing-resources.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/operating-systems-and-computing-resources.md)
11. [ ] [texts/statistics-and-probability.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/statistics-and-probability.md)
12. [ ] [texts/physics-measurement-and-mechanics.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/physics-measurement-and-mechanics.md)
13. [ ] [texts/biology-ecology-and-field-methods.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/biology-ecology-and-field-methods.md)
14. [ ] [texts/cybersecurity-defensive-engineering.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/cybersecurity-defensive-engineering.md)
15. [ ] [texts/product-reliability-and-observability.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/product-reliability-and-observability.md)
16. [ ] [texts/technical-writing-and-communication.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/technical-writing-and-communication.md)
17. [ ] [texts/ai-evaluation-and-dataset-governance.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/ai-evaluation-and-dataset-governance.md)
18. [ ] [texts/dialogue-computing-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-computing-v1.md)
19. [ ] [texts/dialogue-mathematics-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-mathematics-v1.md)
20. [ ] [texts/dialogue-science-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-science-v1.md)
21. [ ] [texts/dialogue-reasoning-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-reasoning-v1.md)
22. [ ] [texts/dialogue-physics-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-physics-v1.md)
23. [ ] [texts/dialogue-chemistry-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-chemistry-v1.md)
24. [ ] [texts/dialogue-biology-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-biology-v1.md)
25. [ ] [texts/dialogue-programming-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-programming-v1.md)
26. [ ] [texts/dialogue-math-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-math-01-v1.md)
27. [ ] [texts/dialogue-math-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-math-02-v1.md)
28. [ ] [texts/dialogue-math-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-math-03-v1.md)
29. [ ] [texts/dialogue-math-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-math-04-v1.md)
30. [ ] [texts/dialogue-math-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-math-05-v1.md)
31. [ ] [texts/dialogue-physics-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-physics-01-v1.md)
32. [ ] [texts/dialogue-physics-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-physics-02-v1.md)
33. [ ] [texts/dialogue-physics-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-physics-03-v1.md)
34. [ ] [texts/dialogue-physics-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-physics-04-v1.md)
35. [ ] [texts/dialogue-physics-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-physics-05-v1.md)
36. [ ] [texts/dialogue-chemistry-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-chemistry-01-v1.md)
37. [ ] [texts/dialogue-chemistry-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-chemistry-02-v1.md)
38. [ ] [texts/dialogue-chemistry-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-chemistry-03-v1.md)
39. [ ] [texts/dialogue-chemistry-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-chemistry-04-v1.md)
40. [ ] [texts/dialogue-chemistry-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-chemistry-05-v1.md)
41. [ ] [texts/dialogue-biology-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-biology-01-v1.md)
42. [ ] [texts/dialogue-biology-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-biology-02-v1.md)
43. [ ] [texts/dialogue-biology-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-biology-03-v1.md)
44. [ ] [texts/dialogue-biology-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-biology-04-v1.md)
45. [ ] [texts/dialogue-biology-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-biology-05-v1.md)
46. [ ] [texts/dialogue-computing-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-computing-01-v1.md)
47. [ ] [texts/dialogue-computing-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-computing-02-v1.md)
48. [ ] [texts/dialogue-computing-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-computing-03-v1.md)
49. [ ] [texts/dialogue-computing-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-computing-04-v1.md)
50. [ ] [texts/dialogue-computing-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-computing-05-v1.md)
51. [ ] [texts/dialogue-ai-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-ai-01-v1.md)
52. [ ] [texts/dialogue-ai-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-ai-02-v1.md)
53. [ ] [texts/dialogue-ai-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-ai-03-v1.md)
54. [ ] [texts/dialogue-ai-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-ai-04-v1.md)
55. [ ] [texts/dialogue-ai-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-ai-05-v1.md)
56. [ ] [texts/dialogue-engineering-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-engineering-01-v1.md)
57. [ ] [texts/dialogue-engineering-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-engineering-02-v1.md)
58. [ ] [texts/dialogue-engineering-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-engineering-03-v1.md)
59. [ ] [texts/dialogue-engineering-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-engineering-04-v1.md)
60. [ ] [texts/dialogue-engineering-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-engineering-05-v1.md)
61. [ ] [texts/dialogue-earth-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-earth-01-v1.md)
62. [ ] [texts/dialogue-earth-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-earth-02-v1.md)
63. [ ] [texts/dialogue-earth-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-earth-03-v1.md)
64. [ ] [texts/dialogue-earth-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-earth-04-v1.md)
65. [ ] [texts/dialogue-earth-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-earth-05-v1.md)
66. [ ] [texts/dialogue-agriculture-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-agriculture-01-v1.md)
67. [ ] [texts/dialogue-agriculture-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-agriculture-02-v1.md)
68. [ ] [texts/dialogue-agriculture-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-agriculture-03-v1.md)
69. [ ] [texts/dialogue-agriculture-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-agriculture-04-v1.md)
70. [ ] [texts/dialogue-agriculture-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-agriculture-05-v1.md)
71. [ ] [texts/dialogue-environment-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-environment-01-v1.md)
72. [ ] [texts/dialogue-environment-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-environment-02-v1.md)
73. [ ] [texts/dialogue-environment-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-environment-03-v1.md)
74. [ ] [texts/dialogue-environment-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-environment-04-v1.md)
75. [ ] [texts/dialogue-environment-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-environment-05-v1.md)
76. [ ] [texts/dialogue-economics-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-economics-01-v1.md)
77. [ ] [texts/dialogue-economics-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-economics-02-v1.md)
78. [ ] [texts/dialogue-economics-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-economics-03-v1.md)
79. [ ] [texts/dialogue-economics-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-economics-04-v1.md)
80. [ ] [texts/dialogue-economics-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-economics-05-v1.md)
81. [ ] [texts/dialogue-business-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-business-01-v1.md)
82. [ ] [texts/dialogue-business-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-business-02-v1.md)
83. [ ] [texts/dialogue-business-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-business-03-v1.md)
84. [ ] [texts/dialogue-business-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-business-04-v1.md)
85. [ ] [texts/dialogue-business-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-business-05-v1.md)
86. [ ] [texts/dialogue-finance-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-finance-01-v1.md)
87. [ ] [texts/dialogue-finance-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-finance-02-v1.md)
88. [ ] [texts/dialogue-finance-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-finance-03-v1.md)
89. [ ] [texts/dialogue-finance-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-finance-04-v1.md)
90. [ ] [texts/dialogue-finance-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-finance-05-v1.md)
91. [ ] [texts/dialogue-history-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-history-01-v1.md)
92. [ ] [texts/dialogue-history-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-history-02-v1.md)
93. [ ] [texts/dialogue-history-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-history-03-v1.md)
94. [ ] [texts/dialogue-history-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-history-04-v1.md)
95. [ ] [texts/dialogue-history-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-history-05-v1.md)
96. [ ] [texts/dialogue-geography-01-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-geography-01-v1.md)
97. [ ] [texts/dialogue-geography-02-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-geography-02-v1.md)
98. [ ] [texts/dialogue-geography-03-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-geography-03-v1.md)
99. [ ] [texts/dialogue-geography-04-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-geography-04-v1.md)
100. [ ] [texts/dialogue-geography-05-v1.md](https://github.com/adetonadavido-ui/Nova-ai-tech/blob/main/training/corpus/texts/dialogue-geography-05-v1.md)

## Important status

The 75 numbered topic dialogues have had their repetitive instruction sections rewritten by AI. The climate-adaptation and tectonic-plate explanations were also clarified. These edits still need human verification. The training gate remains intentionally closed until genuine review is complete.
