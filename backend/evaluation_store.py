"""Owner-scoped persistence for NOVA orchestration evaluation metrics."""
from fastapi import HTTPException, Request

from knowledge_api import current_user, supabase


async def persist_evaluation(request: Request, record: dict) -> str | None:
    """Persist aggregate metrics for signed-in users; never store prompts or answers."""
    if not request.headers.get("authorization", "").lower().startswith("bearer "):
        return None
    try:
        owner_id, token = await current_user(request)
        payload = {
            "owner_id": owner_id,
            "plan_id": record["plan_id"],
            "model": record["model"][:120],
            "complexity": record["complexity"],
            "planned_task_count": record["planned_task_count"],
            "planned_tool_count": record["planned_tool_count"],
            "workstream_count": record["workstream_count"],
            "connected_tool_count": record["connected_tool_count"],
            "evidence_count": record["evidence_count"],
            "assumption_count": record["assumption_count"],
            "retrieved_evidence_count": record["retrieved_evidence_count"],
            "answer_characters": record["answer_characters"],
            "completion_status": record["completion_status"],
        }
        rows = await supabase(
            "POST", "/rest/v1/nova_evaluation_records?select=id,created_at", token,
            json=payload, headers={"Prefer": "return=representation"},
        )
        return str(rows[0]["id"]) if isinstance(rows, list) and rows else None
    except Exception:
        # Evaluation telemetry must never make an otherwise successful chat fail.
        return None


async def list_evaluations(request: Request) -> list[dict]:
    owner_id, token = await current_user(request)
    rows = await supabase(
        "GET",
        f"/rest/v1/nova_evaluation_records?owner_id=eq.{owner_id}"
        "&select=id,plan_id,model,complexity,planned_task_count,planned_tool_count,"
        "connected_tool_count,evidence_count,assumption_count,retrieved_evidence_count,answer_characters,"
        "completion_status,user_rating,user_feedback,created_at&order=created_at.desc&limit=30",
        token,
    )
    return rows if isinstance(rows, list) else []


async def save_evaluation_feedback(request: Request, evaluation_id: str, rating: int, feedback: str = "") -> dict:
    owner_id, token = await current_user(request)
    rows = await supabase(
        "PATCH",
        f"/rest/v1/nova_evaluation_records?id=eq.{evaluation_id}&owner_id=eq.{owner_id}",
        token,
        json={"user_rating": rating, "user_feedback": feedback.strip()[:1000]},
        headers={"Prefer": "return=representation"},
    )
    if not rows:
        raise HTTPException(status_code=404, detail="Evaluation record not found.")
    return {"saved": True, "evaluation_id": evaluation_id}
