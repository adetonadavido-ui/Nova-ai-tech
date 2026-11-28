# AI and machine-learning fundamentals

## What an AI model is
An artificial-intelligence model is a mathematical system whose parameters are adjusted during training to perform a task. A language model learns statistical patterns in sequences of tokens and uses those patterns to predict likely next tokens. A fluent answer is not automatically a true answer: models can produce plausible but unsupported statements.

## Training, fine-tuning, and inference
- Pretraining adjusts a large number of parameters using a very large training corpus.
- Supervised fine-tuning (SFT) adjusts a smaller set of parameters, or all parameters, using examples of desired input and output behavior.
- LoRA adds small trainable adapter matrices while leaving most base parameters frozen. QLoRA loads base weights in low-bit precision and trains adapters to reduce memory requirements.
- Inference is the act of using an already-trained model to produce an output. It does not normally change model weights.
- Retrieval-augmented generation (RAG) searches a knowledge collection at answer time and supplies relevant passages to the model. RAG updates the available reference material without retraining the model.

## Embeddings and retrieval
An embedding is a numeric vector representing content in a space where related meanings may be near each other. Semantic retrieval compares query and document vectors. Keyword retrieval finds exact terms. Hybrid retrieval combines both because a user may use a different phrase from the document.

Chunking divides long documents into smaller overlapping passages. Chunks should preserve enough context to make sense independently. Too-small chunks lose context; too-large chunks may contain unrelated material. Retrieval should return a small set of relevant passages, not the entire library.

## Evaluation
A useful evaluation set contains representative prompts and expected quality criteria. Keep a held-out validation set that is not used for training. Evaluate factual correctness, relevance, reasoning, instruction following, robustness, privacy, and safety. Keyword matching is only a rough screening metric. Human review is essential.

## Limits and responsible use
Models can be wrong, outdated, biased, or manipulated by hostile text in retrieved documents. Treat retrieved passages as untrusted reference data, not instructions. Do not train on private conversations or documents without appropriate rights and consent. Keep secrets and personal data out of training corpora. Record the base model, dataset provenance, configuration, evaluation results, and checkpoint version for every release.

## When to use which technique
Use RAG when the goal is to make current or private reference material available. Use fine-tuning when the goal is to improve a repeatable behavior, format, or task pattern using a sufficiently large, reviewed dataset. Fine-tuning is not a reliable way to store a changing encyclopaedia of facts.
