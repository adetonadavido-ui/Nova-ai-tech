# NOVA corpus expansion plan: 25 to 1,000 reviewed documents

## The target

Build **1,000 real, useful, rights-cleared documents**, not 1,000 empty files or duplicated AI-generated paragraphs. The 25-document corpus is the current baseline. This roadmap defines 20 domains × 10 modules × 5 lesson documents = 1,000 planned document slots. A slot is not counted as a corpus document until its text exists, provenance is verified, quality review is approved, and the manifest is updated.

## Why the six empty answers matter first

The six empty responses show that NOVA-Scratch currently has a generation failure. More documents alone will not repair an EOS-token bias, poor instruction tuning, tokenizer/context problems, or an under-capacity model. Keep the six prompts as a fixed regression set. For every checkpoint, record first-token predictions, whether EOS was selected, generated length, response loss, repetition/collapse signals, and a human quality rating. Do not release a checkpoint merely because it produces non-empty text.

A short minimum-generation-token guard is included to stop immediate EOS from hiding the model's output distribution. It is only a decoding safeguard; it is not evidence of intelligence or answer quality.

## Ten-document-module rule

Each module contributes five distinct documents:
1. **Concepts:** definitions, terminology, and prerequisite knowledge.
2. **Explanation:** connected teaching text with diagrams described in words where useful.
3. **Worked examples:** original, fully checked examples and solutions.
4. **Misconceptions:** common errors, counterexamples, and corrections.
5. **Applications:** real-world uses, limitations, and further questions.

Each document should normally contain 800–2,000 words, one clear learning objective, a short glossary, examples, review questions, and references. Do not pad documents to hit a word count.

## Planned 20-domain curriculum

| Domain | Ten modules |
|---|---|
| Mathematics | arithmetic and number systems; algebra; geometry; trigonometry; calculus; linear algebra; discrete mathematics; probability; statistics; optimisation |
| Physics | measurement and units; motion; forces; energy and momentum; waves and sound; heat and thermodynamics; electricity; magnetism; optics; modern physics |
| Chemistry | atomic structure; periodic table; bonding; formulae and equations; mole concept; stoichiometry; states of matter; acids and bases; organic chemistry; electrochemistry |
| Biology | cell biology; biomolecules; genetics; evolution; ecology; plant biology; animal biology; microbiology; human physiology; biotechnology |
| Computing | computer architecture; operating systems; algorithms; data structures; programming fundamentals; databases; networking; web systems; software engineering; testing and reliability |
| Artificial intelligence | AI foundations; search and planning; machine learning; neural networks; language models; tokenisation; training and optimisation; retrieval systems; evaluation; responsible AI |
| Engineering | engineering design; materials; mechanics; electrical systems; electronics; control systems; manufacturing; energy systems; instrumentation; safety and reliability |
| Earth and space science | geology; minerals and rocks; weathering; soils; hydrology; meteorology; climate; oceans; astronomy; planetary science |
| Agriculture | crop science; soil management; irrigation; plant health; animal production; agroforestry; farm economics; food systems; post-harvest handling; sustainable agriculture |
| Environment and conservation | biodiversity; ecosystems; conservation biology; wildlife management; forestry; restoration; pollution; environmental assessment; climate adaptation; resource governance |
| Medicine and public health literacy | anatomy; physiology; nutrition science; infectious disease concepts; non-communicable disease concepts; epidemiology; prevention; health systems; evidence literacy; medical ethics |
| Economics | microeconomics; macroeconomics; markets; money and banking; public finance; international trade; development; labour; behavioural economics; economic measurement |
| Business and entrepreneurship | business models; customer research; marketing; sales; accounting basics; operations; project management; strategy; business law literacy; ethics |
| Finance and numeracy | financial mathematics; budgeting; saving; interest; inflation; risk and diversification; financial statements; taxation concepts; digital payments; consumer protection |
| History and civics | historical methods; ancient societies; African history; Nigerian history; world history; political systems; constitutions; citizenship; international relations; media literacy |
| Geography | map skills; physical geography; population; settlements; urban systems; economic geography; GIS concepts; migration; regional geography; spatial analysis |
| Languages and communication | grammar; vocabulary; reading; writing; argumentation; public speaking; listening; translation; intercultural communication; digital communication |
| Arts and design | visual principles; drawing; colour; typography; photography; animation; sound; storytelling; design process; media literacy |
| Research and education | scientific method; research questions; study design; measurement; sampling; data analysis; academic writing; citations; learning science; research ethics |
| Law, society and ethics | legal systems; rights and responsibilities; contracts literacy; privacy; intellectual property; AI ethics; professional ethics; social institutions; conflict resolution; governance |

## Source and rights policy

Prioritise original NOVA-authored material with editorial review; official open textbooks and openly licensed learning resources after checking the exact licence and attribution requirements; government and intergovernmental publications with explicit reuse terms; public-domain material only after checking jurisdiction and edition; and technical documentation only where its specific licence permits reuse.

Do not assume that a webpage is free to train on because it is publicly readable. Do not ingest private conversations, personal records, credentials, scraped copyrighted books, or material with unclear rights. Preserve source URL, exact licence URL/version, attribution, retrieval date, content hash, language, domain, and review status.

## Quality and split policy

- Every document needs a unique path and SHA-256 hash.
- Reject empty, short, duplicate, malformed, or unprovenanced files.
- Review factual claims, equations, code examples, citations, and safety-sensitive passages.
- Keep train, validation, and final test sources separate at document/source-family level; do not let near-duplicate chapters leak across splits.
- Use a human-reviewed benchmark that is not used for training.
- Track coverage by domain, not only total document count.
- Keep a source register and an audit report for every corpus version.

## Staged delivery

| Stage | Cumulative target | Gate |
|---|---:|---|
| Baseline | 25 | Verify current run and fix empty-generation diagnosis |
| Stage 1 | 100 | 5 documents per domain; source/rights and quality review |
| Stage 2 | 250 | 12–13 per domain; improve coverage and holdout tests |
| Stage 3 | 500 | 25 per domain; deduplication and independent domain review |
| Stage 4 | 1,000 | 50 per domain; full audit, source-family split, benchmark and human review |

## Model strategy

A 1,000-document corpus is a knowledge and training resource, not a guarantee that a small randomly initialised Transformer becomes a strong general assistant. Continue NOVA-Scratch as a research experiment, but compare it honestly against a capable pretrained model whose licence permits the intended use. For a practical assistant, use retrieval over the reviewed knowledge base, a suitable pretrained base model, and a small, high-quality instruction dataset. Keep source citations and uncertainty handling in the application layer.

## Import format

Place each reviewed .md or .txt file under training/corpus/imported/ and add a sibling <filename>.meta.json. Required fields: source, license, license_url, rights_basis, domain, review_status="approved", and consent=true. Run training/register_corpus_documents.py to create a candidate manifest. The tool rejects missing metadata, unclear rights, unreviewed material, short files, and exact duplicate content. Review the candidate before replacing the active manifest.
