"""Authenticated CRUD for user-explicit NOVA memory items."""
from __future__ import annotations

import re
from typing import Literal
from uuid import UUID

from fastapi import APIRouter, HTTPException, Request
from pydantic import BaseModel, Field

from knowledge_api import current_user, supabase
from memory_learning import validate_memory_text

router = APIRouter(prefix="/api/memory/items", tags=["memory"])
MemoryCategory = Literal["preference", "goal", "project", "learning", "workflow", "other"]
MemoryStatus = Literal["active", "archived"]


class MemoryItemCreate(BaseModel):
    category: MemoryCategory
    title: str = Field(min_length=1, max_length=120)
    content: str = Field(min_length=1, max_length=1500)
    use_in_chat: bool = False


class MemoryItemUpdate(BaseModel):
    category: MemoryCategory | None = None
    title: str | None = Field(default=None, min_length=1, max_length=120)
    content: str | None = Field(default=None, min_length=1, max_length=1500)
    use_in_chat: bool | None = None
    status: MemoryStatus | None = None


def _clean_text(value: str, field: str) -> str:
    cleaned = re.sub(r"\s+", " ", value).strip()
    if not cleaned:
        raise HTTPException(status_code=422, detail=f"{field} cannot be blank.")
    try:
        validate_memory_text(cleaned)
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc))
    return cleaned


@router.get("")
async def list_memory_items(
    request: Request,
    status: Literal["active", "archived", "all"] = "active",
    limit: int = 50,
):
    user_id, token = await current_user(request)
    limit = max(1, min(int(limit), 100))
    query = (
        "select=id,category,title,content,source_type,status,use_in_chat,created_at,updated_at"
        f"&user_id=eq.{user_id}&order=updated_at.desc&limit={limit}"
    )
    if status != "all":
        query += f"&status=eq.{status}"
    rows = await supabase("GET", "/rest/v1/nova_memory_items?" + query, token)
    return {"items": rows if isinstance(rows, list) else []}


@router.post("", status_code=201)
async def create_memory_item(payload: MemoryItemCreate, request: Request):
    user_id, token = await current_user(request)
    title = _clean_text(payload.title, "Title")
    content = _clean_text(payload.content, "Content")
    result = await supabase(
        "POST",
        "/rest/v1/nova_memory_items?select=id,category,title,content,source_type,status,use_in_chat,created_at,updated_at",
        token,
        json={
            "user_id": user_id,
            "category": payload.category,
            "title": title,
            "content": content,
            "source_type": "user_explicit",
            "status": "active",
            "use_in_chat": payload.use_in_chat,
        },
        headers={"Prefer": "return=representation"},
    )
    return result[0] if isinstance(result, list) and result else result


@router.patch("/{item_id}")
async def update_memory_item(item_id: UUID, payload: MemoryItemUpdate, request: Request):
    user_id, token = await current_user(request)
    changes = payload.model_dump(exclude_unset=True, exclude_none=True)
    if not changes:
        raise HTTPException(status_code=422, detail="Provide at least one field to update.")
    if "title" in changes and changes["title"] is not None:
        changes["title"] = _clean_text(changes["title"], "Title")
    if "content" in changes and changes["content"] is not None:
        changes["content"] = _clean_text(changes["content"], "Content")
    rows = await supabase(
        "PATCH",
        f"/rest/v1/nova_memory_items?id=eq.{item_id}&user_id=eq.{user_id}"
        "&select=id,category,title,content,source_type,status,use_in_chat,created_at,updated_at",
        token,
        json=changes,
        headers={"Prefer": "return=representation"},
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    return rows[0]


@router.delete("/{item_id}")
async def delete_memory_item(item_id: UUID, request: Request):
    user_id, token = await current_user(request)
    rows = await supabase(
        "DELETE",
        f"/rest/v1/nova_memory_items?id=eq.{item_id}&user_id=eq.{user_id}",
        token,
        headers={"Prefer": "return=representation"},
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Memory item not found.")
    return {"deleted": True, "id": str(item_id)}
