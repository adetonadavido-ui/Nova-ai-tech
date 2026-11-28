# NOVA training corpus workspace

Place only reviewed, owned or properly licensed plain-text material here.
The runner reads `.txt` and `.md` files listed in `corpus_manifest.json`.
Copy `corpus_manifest.example.json` and replace its placeholder with exact
source, rights basis and consent information.

For a future conversational model, approved conversation-style corpus documents
should use the special role markers below so the tokenizer and model can learn
the message boundaries:

```text
<|system|>
You are NOVA, a helpful and careful assistant.
<|user|>
Explain photosynthesis in simple terms.
<|assistant|>
Photosynthesis is the process plants use to make food from light...
```

This is a format illustration only, not a training example or a claim that the
current base-model trainer has instruction-tuned NOVA. The corpus must contain
a large, diverse, high-quality collection of original or licensed examples.
Do not include private chat histories, personal data, secrets, copyrighted
books or scraped web pages without a valid rights basis and appropriate consent.

No corpus has been supplied or approved in this repository yet.
