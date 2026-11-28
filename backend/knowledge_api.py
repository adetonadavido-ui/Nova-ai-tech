"""Private NOVA knowledge API with per-user storage, hybrid retrieval and optional embeddings."""
from pathlib import PurePosixPath
from urllib.parse import quote
from uuid import uuid4

import httpx
from fastapi import APIRouter, File, HTTPException, Request, UploadFile
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings, SettingsConfigDict

from knowledge import extract_document_text, chunk_text, MAX_DOCUMENT_BYTES
from retrieval_intelligence import prepare_retrieval_results


class KnowledgeSettings(BaseSettings):
    model_config = SettingsConfigDict(env_file=".env", env_file_encoding="utf-8", extra="ignore")
    nova_supabase_url: str = ""
    nova_supabase_publishable_key: str = ""
    nova_ai_api_key: str = ""
    nova_ai_base_url: str = "https://api.openai.com/v1"
    nova_embedding_model: str = "text-embedding-3-small"
    nova_max_knowledge_chunks: int = 120
    nova_embedding_batch_size: int = 48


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


def embeddings_configured() -> bool:
    return bool(config.nova_ai_api_key and config.nova_embedding_model)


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
        async with httpx.AsyncClient(timeout=httpx.Timeout(35, connect=10)) as client:
            response = await client.request(method, config.nova_supabase_url.rstrip("/") + path,
                                            headers=request_headers, **kwargs)
        if response.status_code >= 400:
            detail = "The private knowledge service rejected the request."
            try:
                body = response.json()
                detail = body.get("msg") or body.get("message") or body.get("error_description") or detail
            except ValueError:
                pass
            raise HTTPException(status_code=502 if response.status_code >= 500 else response.status_code,
                                detail=detail[:300])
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


async def create_embeddings(texts: list[str]) -> list[list[float]] | None:
    """Create compatible 1536-dimensional vectors using the configured OpenAI-compatible provider."""
    if not embeddings_configured() or not texts:
        return None
    url = config.nova_ai_base_url.rstrip("/") + "/embeddings"
    payload = {"model": config.nova_embedding_model, "input": texts, "encoding_format": "float"}
    try:
        async with httpx.AsyncClient(timeout=httpx.Timeout(75, connect=12)) as client:
            response = await client.post(url, headers={
                "Authorization": "Bearer " + config.nova_ai_api_key,
                "Content-Type": "application/json",
            }, json=payload)
            response.raise_for_status()
            data = response.json().get("data", [])
        ordered = sorted(data, key=lambda item: item.get("index", 0))
        vectors = [item.get("embedding") for item in ordered]
        if len(vectors) != len(texts) or any(not isinstance(v, list) or len(v) != 1536 for v in vectors):
            return None
        return vectors
    except (httpx.HTTPError, ValueError, TypeError, KeyError):
        return None


def vector_literal(vector: list[float]) -> str:
    return "[" + ",".join(f"{float(value):.8f}" for value in vector) + "]"


async def hybrid_search(token: str, query: str, limit: int) -> list[dict]:
    lexical = await supabase("POST", "/rest/v1/rpc/search_nova_knowledge", token,
                             json={"search_query": query, "match_limit": min(limit * 2, 20)})
    semantic = []
    vectors = await create_embeddings([query])
    if vectors:
        semantic = await supabase("POST", "/rest/v1/rpc/search_nova_knowledge_semantic", token,
                                  json={"query_embedding": vector_literal(vectors[0]),
                                        "match_limit": min(limit * 2, 20)})
    # Reciprocal-rank fusion combines exact-term and meaning-based results without
    # comparing unrelated raw score scales.
    fused: dict[str, dict] = {}
    for rank, row in enumerate(lexical if isinstance(lexical, list) else [], start=1):
        key = str(row.get("chunk_id"))
        fused[key] = {**row, "_rrf": 1.0 / (60 + rank), "match_type": "keyword"}
    for rank, row in enumerate(semantic if isinstance(semantic, list) else [], start=1):
        key = str(row.get("chunk_id"))
        if key in fused:
            fused[key]["_rrf"] += 1.0 / (60 + rank)
            fused[key]["match_type"] = "hybrid"
            fused[key]["similarity"] = row.get("similarity")
        else:
            fused[key] = {**row, "_rrf": 1.0 / (60 + rank), "match_type": "semantic"}
    # Mix the shared, NOVA-authored foundation with the user's private library.
    # Built-in passages are clearly labelled and never stored in a user's account.
    from builtin_knowledge import search_builtin
    for rank, row in enumerate(search_builtin(query, limit=min(limit * 2, 10)), start=1):
        key = str(row.get("chunk_id"))
        score = 1.0 / (60 + rank)
        if key in fused:
            fused[key]["_rrf"] += score
        else:
            fused[key] = {**row, "_rrf": score}
    ranked = sorted(fused.values(), key=lambda item: item["_rrf"], reverse=True)[:limit]
    for row in ranked:
        row.pop("_rrf", None)
    return prepare_retrieval_results(query, ranked, limit)


@router.get("/auth/config")
async def auth_config():
    return {"configured": configured(),
            "url": config.nova_supabase_url if configured() else None,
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
    _, token = await current_user(request)
    await supabase("POST", "/auth/v1/logout", token)
    return {"signed_out": True}


@router.get("/knowledge/status")
async def knowledge_status():
    from builtin_knowledge import load_passages
    core_passages = load_passages()
    return {
        "status": "ready" if configured() else "not_connected",
        "shared_core_knowledge": "ready",
        "retrieval_intelligence": {"version": "1.0", "quality_metadata": True, "injection_warning_signals": True, "offline_relevance_evaluation": True},
        "shared_core_passages": len(core_passages),
        "scratch_corpus_documents": len({row.get("filename") for row in core_passages if row.get("collection") == "scratch-corpus"}),
        "upload_enabled": configured(),
        "authentication_enabled": configured(),
        "keyword_search": configured(),
        "semantic_search": configured() and embeddings_configured(),
        "embedding_model": config.nova_embedding_model if embeddings_configured() else None,
        "formats": ["txt", "md", "pdf", "docx"],
        "max_file_bytes": MAX_DOCUMENT_BYTES,
        "reason": None if configured() else "NOVA's separate database is not configured on the backend.",
    }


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
                             json={"id": document_id, "filename": safe_name, "mime_type": mime,
                                   "storage_path": storage_path, "status": "processing"},
                             headers={"Prefer": "return=representation"})
    try:
        await supabase("POST", "/storage/v1/object/nova-knowledge/" + quote(storage_path, safe="/"), token,
                       content=raw, headers={"Content-Type": mime, "x-upsert": "false"})
        vectors: list[list[float]] | None = []
        batch_size = max(1, min(config.nova_embedding_batch_size, 64))
        if embeddings_configured():
            for start in range(0, len(chunks), batch_size):
                batch = await create_embeddings(chunks[start:start + batch_size])
                if batch is None:
                    vectors = None
                    break
                vectors.extend(batch)
        else:
            vectors = None

        rows = []
        for index, part in enumerate(chunks):
            row = {"document_id": document_id, "chunk_index": index, "content": part}
            if vectors is not None:
                row["embedding"] = vector_literal(vectors[index])
                row["embedding_model"] = config.nova_embedding_model
            rows.append(row)
        await supabase("POST", "/rest/v1/nova_document_chunks", token, json=rows)
        await supabase("PATCH", f"/rest/v1/nova_documents?id=eq.{document_id}", token,
                       json={"status": "ready"}, headers={"Prefer": "return=minimal"})
    except Exception:
        try:
            await supabase("DELETE", "/storage/v1/object/nova-knowledge/" + quote(storage_path, safe="/"), token)
            await supabase("DELETE", f"/rest/v1/nova_documents?id=eq.{document_id}", token)
        except Exception:
            pass
        raise
    return {"document": created[0] if isinstance(created, list) and created else {"id": document_id, "filename": safe_name},
            "chunks_created": len(chunks), "semantic_indexed": vectors is not None}


@router.post("/knowledge/reindex")
async def reindex(request: Request):
    """Create missing vectors for this user's existing document chunks."""
    if not embeddings_configured():
        raise HTTPException(status_code=503, detail="Configure an embeddings-capable provider on the server before indexing.")
    _, token = await current_user(request)
    rows = await supabase(
        "GET",
        "/rest/v1/nova_document_chunks?select=id,document_id,chunk_index,content&embedding=is.null&order=id.asc&limit=500",
        token,
    )
    if not rows:
        return {"indexed": 0, "limit_reached": False}
    batch_size = max(1, min(config.nova_embedding_batch_size, 32))
    indexed = 0
    for start in range(0, len(rows), batch_size):
        batch = rows[start:start + batch_size]
        vectors = await create_embeddings([row["content"] for row in batch])
        if vectors is None:
            raise HTTPException(status_code=502, detail="The embedding provider did not return compatible 1536-dimensional vectors.")
        payload = [
            {
                "id": row["id"],
                "document_id": row["document_id"],
                "chunk_index": row["chunk_index"],
                "content": row["content"],
                "embedding": vector_literal(vectors[index]),
                "embedding_model": config.nova_embedding_model,
            }
            for index, row in enumerate(batch)
        ]
        await supabase(
            "POST",
            "/rest/v1/nova_document_chunks?on_conflict=id",
            token,
            json=payload,
            headers={"Prefer": "resolution=merge-duplicates,return=minimal"},
        )
        indexed += len(batch)
    return {"indexed": indexed, "limit_reached": len(rows) == 500}


@router.post("/knowledge/core/search")
async def search_core_knowledge(payload: SearchPayload):
    """Search NOVA's shared, non-user-specific reference collection."""
    from builtin_knowledge import search_builtin
    results = prepare_retrieval_results(payload.query, search_builtin(payload.query, payload.limit), payload.limit)
    return {"results": results, "search_mode": "built_in_keyword"}


@router.post("/knowledge/search")
async def search(payload: SearchPayload, request: Request):
    _, token = await current_user(request)
    results = await hybrid_search(token, payload.query, payload.limit)
    return {"results": results, "search_mode": "hybrid" if embeddings_configured() else "keyword"}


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
    """Always retrieve shared knowledge; add private library results only for signed-in users."""
    authorization = request.headers.get("authorization", "")
    if authorization.lower().startswith("bearer "):
        _, token = await current_user(request)
        return await hybrid_search(token, query, 5)
    from builtin_knowledge import search_builtin
    return prepare_retrieval_results(query, search_builtin(query, 5), 5)
