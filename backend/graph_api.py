"""Authenticated, user-scoped NOVA knowledge graph API.

Graph facts are explicit user submissions with provenance. Insertion never
marks a fact as verified; review status must be changed through a later,
separately audited human-review workflow.
"""
from __future__ import annotations

import hashlib
import re
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field, HttpUrl

from knowledge_api import current_user, supabase

router = APIRouter(prefix="/api/graph", tags=["knowledge-graph"])
ENTITY_TYPES = {"person", "organization", "concept", "place", "event", "product", "document", "other"}
PREDICATES = {
    "works_at", "created", "located_in", "part_of", "related_to", "studies",
    "occurred_at", "uses", "depends_on", "contradicts", "supports", "other",
}


def normalize_entity_name(value: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not cleaned or len(cleaned) > 160:
        raise ValueError("Entity name must contain 1–160 characters.")
    return cleaned


def evidence_digest(source_label: str, evidence_note: str) -> str:
    payload = (source_label.strip() + "\n" + evidence_note.strip()).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


class EntityCreate(BaseModel):
    canonical_name: str = Field(min_length=1, max_length=160)
    entity_type: str
    description: str = Field(default="", max_length=1200)
    source_label: str = Field(min_length=1, max_length=160)
    evidence_note: str = Field(min_length=8, max_length=1200)
    evidence_url: HttpUrl | None = None


class RelationshipCreate(BaseModel):
    subject_id: UUID
    predicate: str
    object_id: UUID
    source_label: str = Field(min_length=1, max_length=160)
    evidence_note: str = Field(min_length=8, max_length=1200)


@router.get("/status")
async def graph_status(request: Request):
    user_id, token = await current_user(request)
    # Empty scoped reads confirm that the authenticated API can access the tables.
    entities = await supabase(
        "GET", "/rest/v1/nova_graph_entities?select=id&limit=1", token
    )
    relationships = await supabase(
        "GET", "/rest/v1/nova_graph_relationships?select=id&limit=1", token
    )
    return {
        "status": "ready",
        "scope": "authenticated_user_only",
        "entity_count_sample": len(entities) if isinstance(entities, list) else 0,
        "relationship_count_sample": len(relationships) if isinstance(relationships, list) else 0,
        "automatic_extraction": False,
        "automatic_verification": False,
    }


@router.get("/entities")
async def list_entities(request: Request, limit: int = 100):
    _, token = await current_user(request)
    limit = max(1, min(int(limit), 200))
    return await supabase(
        "GET",
        "/rest/v1/nova_graph_entities?select=id,canonical_name,entity_type,description,source_label,evidence_note,evidence_url,evidence_sha256,review_status,created_at,updated_at&order=created_at.desc&limit="
        + str(limit),
        token,
    )


@router.post("/entities", status_code=201)
async def create_entity(payload: EntityCreate, request: Request):
    user_id, token = await current_user(request)
    if payload.entity_type not in ENTITY_TYPES:
        raise HTTPException(status_code=422, detail="Unsupported entity type.")
    try:
        name = normalize_entity_name(payload.canonical_name)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    source = payload.source_label.strip()
    note = payload.evidence_note.strip()
    record = {
        "user_id": user_id,
        "canonical_name": name,
        "entity_type": payload.entity_type,
        "description": payload.description.strip(),
        "source_label": source,
        "evidence_note": note,
        "evidence_url": str(payload.evidence_url) if payload.evidence_url else None,
        "evidence_sha256": evidence_digest(source, note),
        "review_status": "needs_review",
    }
    result = await supabase(
        "POST", "/rest/v1/nova_graph_entities?select=id,canonical_name,entity_type,review_status,created_at",
        token, json=record, headers={"Prefer": "return=representation"},
    )
    return result[0] if isinstance(result, list) and result else result


@router.get("/relationships")
async def list_relationships(request: Request, limit: int = 100):
    _, token = await current_user(request)
    limit = max(1, min(int(limit), 200))
    return await supabase(
        "GET",
        "/rest/v1/nova_graph_relationships?select=id,subject_id,predicate,object_id,source_label,evidence_note,evidence_sha256,review_status,created_at&order=created_at.desc&limit="
        + str(limit),
        token,
    )


@router.post("/relationships", status_code=201)
async def create_relationship(payload: RelationshipCreate, request: Request):
    user_id, token = await current_user(request)
    if payload.predicate not in PREDICATES:
        raise HTTPException(status_code=422, detail="Unsupported relationship predicate.")
    if payload.subject_id == payload.object_id:
        raise HTTPException(status_code=422, detail="An entity cannot be related to itself.")
    source = payload.source_label.strip()
    note = payload.evidence_note.strip()
    record = {
        "user_id": user_id,
        "subject_id": str(payload.subject_id),
        "predicate": payload.predicate,
        "object_id": str(payload.object_id),
        "source_label": source,
        "evidence_note": note,
        "evidence_sha256": evidence_digest(source, note),
        "review_status": "needs_review",
    }
    result = await supabase(
        "POST", "/rest/v1/nova_graph_relationships?select=id,subject_id,predicate,object_id,review_status,created_at",
        token, json=record, headers={"Prefer": "return=representation"},
    )
    return result[0] if isinstance(result, list) and result else result
