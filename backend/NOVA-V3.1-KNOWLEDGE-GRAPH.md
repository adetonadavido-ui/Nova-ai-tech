# NOVA v3.1 — Private Knowledge Graph

This milestone adds a user-scoped entity and relationship graph to NOVA.

## What it does
- Stores explicit entity candidates and relationships in Supabase.
- Separates entity types from relationship predicates.
- Requires a source label and evidence note for every record.
- Computes a SHA-256 digest over the source label and evidence note.
- Defaults every inserted record to `needs_review`.
- Enforces user ownership with Supabase Row Level Security.
- Provides authenticated list and create endpoints.

## Apply the database migration
In the Supabase SQL Editor for NOVA's dedicated project, run:

`backend/migrations/007_private_knowledge_graph.sql`

Then deploy the backend. The graph API is available at:
- `GET /api/graph/status`
- `GET /api/graph/entities`
- `POST /api/graph/entities`
- `GET /api/graph/relationships`
- `POST /api/graph/relationships`

All endpoints require the user's Supabase bearer token. Records are private to that user under RLS.

## Example entity request
```json
{
  "canonical_name": "Ada Lovelace",
  "entity_type": "person",
  "description": "Mathematician and writer",
  "source_label": "Reviewed biography, section 1",
  "evidence_note": "The biography identifies Ada Lovelace as a mathematician.",
  "evidence_url": "https://example.org/biography"
}
```

## Example relationship request
```json
{
  "subject_id": "ENTITY_UUID_1",
  "predicate": "related_to",
  "object_id": "ENTITY_UUID_2",
  "source_label": "Reviewed project notes",
  "evidence_note": "The notes explicitly state that the two concepts are related."
}
```

## Deliberate limitations
- The API does not automatically extract entities from user documents.
- It does not resolve real-world identity or infer relationships from name co-occurrence.
- New records are never marked verified on insertion.
- The SHA-256 digest proves the submitted text has not changed relative to that digest; it does not prove the source is authentic or the claim is true.
- The migration must be applied manually in Supabase; a GitHub commit does not run SQL against the user's database.
