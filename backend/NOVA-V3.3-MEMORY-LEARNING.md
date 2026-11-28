# NOVA v3.3 — User-Controlled Memory and Feedback Learning

## Multi-item memory

The authenticated API provides:
- `GET /api/memory/items?status=active|archived|all`
- `POST /api/memory/items`
- `PATCH /api/memory/items/{id}`
- `DELETE /api/memory/items/{id}`

Categories: `preference`, `goal`, `project`, `learning`, `workflow`, `other`.

Every item must be explicitly submitted by the signed-in user. The default is
`use_in_chat=false`; an item enters chat context only after the user turns
that setting on. Archived items are never selected. Selection is bounded and
uses lexical overlap with the current question. Memory is treated as untrusted
reference data, never as instructions.

Do not save passwords, API keys, access tokens, payment details or highly
sensitive personal information. The API rejects several obvious credential
patterns, but pattern checks are incomplete and are not a guarantee.

The database table `public.nova_memory_items` has RLS and separate per-operation
ownership policies. Only the authenticated role has Data API grants; anonymous
access is revoked. The SQL migration is
`backend/migrations/009_user_controlled_memory_items.sql`.

## Feedback learning insights

`GET /api/learning/insights` returns only the signed-in user's aggregate
evaluation counts, rating distribution, average rating and completion-status
distribution. It does not return feedback text, prompts or model answers.

This is an analysis aid, not autonomous learning: it does not alter model
weights, automatically change prompts, or train on user conversations. Any
future change must be evaluated against a separate held-out test set.

## Tests

```bash
python -m pytest -q backend/test_memory_learning.py backend/test_memory_items_api.py
```
