import json

import httpx
import pytest

from multi_agent_research import run_multi_agent_research
from nova_core import ModelRuntime


def runtime():
    return ModelRuntime(
        backend="hosted",
        base_url="https://provider.example/v1",
        api_key="test-secret",
        default_model="test-model",
        configured=True,
    )


@pytest.mark.asyncio
async def test_disabled_by_default_makes_no_provider_calls():
    async def handler(request):
        raise AssertionError("disabled feature must not call provider")

    report = await run_multi_agent_research(
        enabled=False, runtime=runtime(), model="test-model",
        question="Q", answer="A", transport=httpx.MockTransport(handler),
    )
    assert report["status"] == "disabled_by_default"
    assert report["additional_provider_calls"] == 0


@pytest.mark.asyncio
async def test_three_specialist_calls_run_and_disagreement_is_reported():
    seen = []

    async def handler(request):
        body = json.loads(request.content)
        system = body["messages"][0]["content"]
        role = (
            "evidence_critic" if "Audit whether the answer" in system else
            "alternative_analyst" if "Look for a plausible alternative" in system else
            "consistency_safety_auditor"
        )
        seen.append(role)
        verdict = {
            "evidence_critic": "SUPPORTED",
            "alternative_analyst": "MIXED",
            "consistency_safety_auditor": "SUPPORTED",
        }[role]
        payload = {"choices": [{"message": {"content": f"VERDICT: {verdict}\n- Review note."}}]}
        return httpx.Response(200, json=payload)

    report = await run_multi_agent_research(
        enabled=True, runtime=runtime(), model="test-model",
        question="Question", answer="Answer",
        evidence=[{"source_name": "Book", "content": "Evidence"}],
        transport=httpx.MockTransport(handler),
    )
    assert len(seen) == 3
    assert report["status"] == "completed"
    assert report["specialist_count"] == 3
    assert report["additional_provider_calls"] == 3
    assert report["disagreement_detected"] is True
    assert report["unanimous_verdict"] is None
    assert report["human_review_required"] is True
    assert report["limits"]["same_model_for_all_roles"] is True
    assert report["limits"]["model_weights_modified"] is False


@pytest.mark.asyncio
async def test_partial_failure_is_visible_and_never_claims_consensus():
    calls = 0

    async def handler(request):
        nonlocal calls
        calls += 1
        if calls == 1:
            return httpx.Response(503, json={"error": "unavailable"})
        return httpx.Response(200, json={"choices": [{"message": {"content": "VERDICT: SUPPORTED\n- Looks supported."}}]})

    report = await run_multi_agent_research(
        enabled=True, runtime=runtime(), model="test-model",
        question="Question", answer="Answer",
        transport=httpx.MockTransport(handler),
    )
    assert report["status"] == "partial"
    assert report["specialist_count"] == 2
    assert report["unanimous_verdict"] is None
    assert report["human_review_required"] is True
    assert any(row["status"] == "failed" for row in report["specialists"])


@pytest.mark.asyncio
async def test_unconfigured_runtime_does_not_attempt_calls():
    report = await run_multi_agent_research(
        enabled=True,
        runtime=ModelRuntime("hosted", "", "", "", False),
        model="",
        question="Question",
        answer="Answer",
    )
    assert report["status"] == "runtime_not_configured"
    assert report["additional_provider_calls"] == 0
