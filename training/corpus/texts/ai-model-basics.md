# Artificial Intelligence Model Basics

Artificial intelligence is a broad field concerned with systems that perform tasks associated with human reasoning, perception, language, or decision-making. Machine learning is a part of AI in which a model adjusts internal parameters using examples or feedback. A neural network is a function built from connected mathematical operations with trainable weights.

Training data provides examples from which a model learns statistical patterns. A training objective defines what the model is asked to optimise. In language modelling, a common objective is to predict the next token from earlier tokens. A token may be a word, part of a word, punctuation mark, or another unit defined by a tokenizer.

A transformer uses attention to combine information from different token positions. In a decoder-only language model, a causal mask prevents a position from using future tokens when predicting the next token. Token embeddings represent token identities as vectors. Position information helps the model distinguish token order. Multiple layers transform these representations before an output projection produces scores for possible next tokens.

The model begins with initial weights. In training from scratch, those weights are randomly initialised and adjusted using the training corpus. An optimiser such as AdamW updates parameters based on gradients. A validation set is kept separate from the training examples so the team can estimate performance on unseen documents. A final test set should remain untouched until model choices are complete.

A lower training loss does not automatically mean that a model is useful, factual, safe, or fair. A model can memorise a small corpus. It can also produce fluent statements that are incorrect. Evaluation should include held-out tasks, factual checks, privacy tests, robustness tests, and human review. Results should be reported with methods and limitations.

Pretraining is not the same as instruction tuning. Pretraining teaches statistical continuation patterns. Instruction tuning uses reviewed examples of requests and helpful responses to encourage task-following behaviour. Safety evaluation and deployment controls are additional responsibilities. A small model trained on a small corpus is a research experiment, not a replacement for a mature general-purpose assistant.