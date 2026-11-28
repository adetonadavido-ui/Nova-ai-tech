"""Private NOVA knowledge API. Every document operation uses the signed-in user's Supabase JWT."""
from io import BytesIO
from pathlib import PurePosixPath
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, File, Header, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from knowledge import extract_document_text, chunk_text, MAX_DOCUMENT_BYTES


class KnowledgeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    nova_supabase_url: str = ""
    nova_supabase_publishable_key: str = ""
    nova_max_knowledge_chunks: int = 120


config = KnowledgeSettings()
router = APIRouter(prefix="/api", tags=["knowledge"])


class AuthPayload(BaseModel):
    email: str = Field(min_length=3, max_length=254)
    password: str = Field(min_length=8, max_length=128)
    name: str | None = Field(default=None, max_length=80)


class RefreshPayload(BaseModel):
    refresh_token: str = Field(min_length=10, max_length=4096)


class SearchPayload(BaseModel):
    query: str = Field(min_length=2, max_length=500)
    limit: int = Field(default=5, ge=1, le=10)


def configured() -> bool:
    return bool(config.nova_supabase_url and config.nova_supabase_publishable_key)


def headers(token: str | None = None) -> dict:
    if not configured():
        raise HTTPException(status_code=503, detail="NOVA's separate private database is not configured yet.")
    result = {"apikey": config.nova_supabase_publishable_key}
    if token:
        result["Authorization"] = "Bearer " + token
    return result


async def supabase(method: str, path: str, token: str | None = None, **kwargs):
    request_headers = headers(token)
    request_headers.update(kwargs.pop("headers", {}))
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(30, connect=10)) as client:
            response = await client.request(method, config.nova_supabase_url.rstrip("/") + path, headers=request_headers, **kwargs)
        if response.status_code >= 400:
            detail = "The private knowledge service rejected the request."
            try:
                body = response.json()
                detail = body.get("msg") or body.get("message") or body.get("error_description") or detail
            except ValueError:
                pass
            raise HTTPException(status_code=502 if response.status_code >= 500 else response.status_code, detail=detail[:300])
        if response.status_code == 204 or not response.content:
            return None
        return response.json()
    except httpx.TimeoutException:
        raise HTTPException(status_code=504, detail="The private knowledge service timed out.")
    except httpx.RequestError:
        raise HTTPException(status_code=502, detail="NOVA could not connect to its private knowledge service.")


async def current_user(request: Request) -> tuple[str, str]:
    auth = request.headers.get("authorization", "")
    if not auth.lower().startswith("bearer "):
        raise HTTPException(status_code=401, detail="Sign in to use your private knowledge library.")
    token = auth[7:].strip()
    user = await supabase("GET", "/auth/v1/user", token)
    if not isinstance(user, dict) or not user.get("id"):
        raise HTTPException(status_code=401, detail="Your sign-in session is invalid. Please sign in again.")
    return str(user["id"]), token


@router.get("/auth/config")
async def auth_config():
    return {"configured": configured(), "url": config.nova_supabase_url if configured() else None,
            "publishable_key": config.nova_supabase_publishable_key if configured() else None}


@router.post("/auth/signup")
async def signup(payload: AuthPayload):
    body = {"email": payload.email, "password": payload.password}
    if payload.name:
        body["data"] = {"display_name": payload.name.strip()}
    return await supabase("POST", "/auth/v1/signup", json=body)


@router.post("/auth/signin")
async def signin(payload: AuthPayload):
    return await supabase("POST", "/auth/v1/token?grant_type=password",
                          json={"email": payload.email, "password": payload.password})


@router.post("/auth/refresh")
async def refresh(payload: RefreshPayload):
    return await supabase("POST", "/auth/v1/token?grant_type=refresh_token",
                          json={"refresh_token": payload.refresh_token})


@router.post("/auth/logout")
async def logout(request: Request):
    await current_user(request)
    token = request.headers["authorization"][7:].strip()
    await supabase("POST", "/auth/v1/logout", token)
    return {"signed_out": True}


@router.get("/knowledge/status")
async def knowledge_status():
    return {"status": "ready" if configured() else "not_connected", "upload_enabled": configured(),
            "authentication_enabled": configured(), "formats": ["txt", "md", "pdf", "docx"],
            "max_file_bytes": MAX_DOCUMENT_BYTES,
            "reason": None if configured() else "Create a dedicated NOVA Supabase project and set NOVA_SUPABASE_URL and NOVA_SUPABASE_PUBLISHABLE_KEY on the backend."}


@router.get("/knowledge/documents")
async def documents(request: Request):
    _, token = await current_user(request)
    return await supabase("GET", "/rest/v1/nova_documents?select=id,filename,mime_type,status,created_at&order=created_at.desc", token)


@router.post("/knowledge/upload")
async def upload(request: Request, file: UploadFile = File(...)):
    user_id, token = await current_user(request)
    raw = await file.read(MAX_DOCUMENT_BYTES + 1)
    if len(raw) > MAX_DOCUMENT_BYTES:
        raise HTTPException(status_code=413, detail="The document exceeds the 5 MB limit.")
    try:
        text = extract_document_text(file.filename or "document.txt", raw)
        chunks = chunk_text(text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc))
    except Exception as exc:
        if exc.__class__.__name__ == "UnsupportedDocument":
            raise HTTPException(status_code=415, detail=str(exc))
        raise HTTPException(status_code=400, detail="NOVA could not read this file. Check that it is a valid supported document.")
    if not chunks or len(chunks) > config.nova_max_knowledge_chunks:
        raise HTTPException(status_code=413, detail="This document creates too many text sections for one upload.")
    original = PurePosixPath((file.filename or "document.txt").replace("\\", "/")).name
    safe_name = "".join(ch for ch in original if ch.isalnum() or ch in " ._-()")[:180].strip() or "document.txt"
    document_id = str(uuid4())
    storage_path = f"{user_id}/{document_id}/{safe_name}"
    mime = file.content_type or "application/octet-stream"
    created = await supabase("POST", "/rest/v1/nova_documents?select=id,filename,mime_type,status,created_at", token,
                             json={"id": document_id, "filename": safe_name, "mime_type": mime, "storage_path": storage_path},
                             headers={"Prefer": "return=representation"})
    try:
        await supabase("POST", "/storage/v1/object/nova-knowledge/" + quote(storage_path, safe="/"), token,
                       content=raw, headers={"Content-Type": mime, "x-upsert": "false"})
        rows = [{"document_id": document_id, "chunk_index": i, "content": part} for i, part in enumerate(chunks)]
        await supabase("POST", "/rest/v1/nova_document_chunks", token, json=rows)
    except Exception:
        try:
            await supabase("DELETE", "/storage/v1/object/nova-knowledge/" + quote(storage_path, safe="/"), token)
            await supabase("DELETE", f"/rest/v1/nova_documents?id=eq.{document_id}", token)
        except Exception:
            pass
        raise
    return {"document": created[0] if isinstance(created, list) and created else {"id": document_id, "filename": safe_name},
            "chunks_created": len(chunks)}


@router.post("/knowledge/search")
async def search(payload: SearchPayload, request: Request):
    _, token = await current_user(request)
    result = await supabase("POST", "/rest/v1/rpc/search_nova_knowledge", token,
                            json={"search_query": payload.query, "match_limit": payload.limit})
    return {"results": result if isinstance(result, list) else []}


@router.delete("/knowledge/documents/{document_id}")
async def delete_document(document_id: str, request: Request):
    _, token = await current_user(request)
    rows = await supabase("GET", f"/rest/v1/nova_documents?id=eq.{quote(document_id, safe='')}&select=id,storage_path", token)
    if not rows:
        raise HTTPException(status_code=404, detail="Document not found in your library.")
    path = rows[0]["storage_path"]
    await supabase("DELETE", "/storage/v1/object/nova-knowledge/" + quote(path, safe="/"), token)
    await supabase("DELETE", f"/rest/v1/nova_documents?id=eq.{quote(document_id, safe='')}", token)
    return {"deleted": True}


async def retrieve_knowledge_for_chat(request: Request, query: str) -> list[dict]:
    _, token = await current_user(request)
    rows = await supabase("POST", "/rest/v1/rpc/search_nova_knowledge", token, json={"search_query": query, "match_limit": 5})
    return rows if isinstance(rows, list) else []
