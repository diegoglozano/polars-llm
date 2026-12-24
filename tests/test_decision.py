"""Verify the decision adapters against provider HTTP response shapes."""

import json
from functools import partial

import httpx
import polars as pl
from typesafe_sdk import Noul

import polars_llm  # noqa: F401

QUESTIONS = {
    "route": {"type": "choice", "instructions": "Choose a team.", "criteria": {"billing": "Charges", "other": "Other"}},
    "severity": {"type": "score", "instructions": "Rate severity.", "criteria": ["Low", "High"]},
    "urgent": Noul(instructions="Is it urgent?", criteria={"true": "Act now", "false": "Can wait"}),
}


def test_openai_decisions(monkeypatch):
    async def handler(request):
        assert request.url.host == "api.openai.com"
        assert request.url.path == "/v1/decisions"
        assert request.headers["Authorization"] == "Bearer test-key"
        body = json.loads(request.content)
        assert body["model"] == "gpt-6-luna"
        assert body["input"] == [{"role": "user", "content": [{"type": "input_json", "data": {"ticket": "charged"}}]}]
        choice, score, predicate = body["questions"]
        assert choice["choices"][0] == {"value": "billing", "description": "Charges"}
        assert [level["description"] for level in score["levels"]] == ["Low", "High"]
        assert predicate["type"] == "predicate"
        assert "Act now" in predicate["instructions"]
        return httpx.Response(
            200,
            json={
                "model": "gpt-6-luna",
                "answers": [
                    {"name": "urgent", "type": "refusal"},
                    {
                        "name": "severity",
                        "type": "score",
                        "score": 0.75,
                        "confidence": 0.5,
                        "probabilities": [{"value": 0, "probability": 0.25}, {"value": 1, "probability": 0.75}],
                    },
                    {
                        "name": "route",
                        "type": "choice",
                        "choice": "billing",
                        "confidence": 0.8,
                        "probabilities": [
                            {"value": "billing", "probability": 0.9},
                            {"value": "other", "probability": 0.1},
                        ],
                    },
                ],
                "usage": {"input_tokens": 25, "output_tokens": 0},
            },
        )

    client = partial(httpx.AsyncClient, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "AsyncClient", client)
    df = pl.DataFrame({"ticket": ["charged"]}).lazy()
    result = (
        df.select(
            pl.struct("ticket").llm.adecision(
                provider="openai",
                questions=QUESTIONS,
                api_key="test-key",
                with_metadata=True,
            )
        )
        .collect()
        .item()
    )
    assert result["model"] == "gpt-6-luna"
    assert result["input_tokens"] == 25
    assert result["output_tokens"] == 0
    assert result["answers"]["route"]["probabilities"] == {"billing": 0.9, "other": 0.1}
    assert result["answers"]["severity"]["legend"] == {"0": "Low", "1": "High"}
    assert result["answers"]["urgent"] is None


def test_microsoft_decisions_use_the_foundry_deployment(monkeypatch):
    def handler(request):
        assert str(request.url) == "https://example.test/providers/microsoft/v1/systemone"
        assert request.headers["api-key"] == "test-key"
        payload = json.loads(request.content)
        assert payload["model"] == "my-decision-deployment"
        assert payload["state"] == "charged"
        assert payload["questions"]["urgent"]["criteria"] == {"true": "Act now", "false": "Can wait"}
        return httpx.Response(
            200,
            json={
                "model": "microsoft-decision-1.1",
                "answers": {"urgent": {"type": "noul", "noul": 0.72}},
            },
        )

    client = partial(httpx.Client, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("AZURE_ENDPOINT", "https://example.test/")
    monkeypatch.setenv("AZURE_API_KEY", "test-key")
    frame = pl.DataFrame({"ticket": ["charged"]})
    result = frame.select(
        pl.col("ticket").llm.decision(
            provider="microsoft",
            model="my-decision-deployment",
            questions={"urgent": QUESTIONS["urgent"]},
            with_metadata=True,
        )
    ).item()
    assert result["model"] == "microsoft-decision-1.1"
    assert result["answers"]["urgent"]["noul"] == 0.72


def test_gemini_decisions(monkeypatch):
    def handler(request):
        assert str(request.url) == "https://generativelanguage.googleapis.com/v1beta/decisions"
        assert request.headers["x-goog-api-key"] == "test-key"
        body = json.loads(request.content)
        assert body["model"] == "gemini-decision-2"
        assert json.loads(body["input"]) == {"ticket": "charged"}
        assert body["questions"]["urgent"]["criteria"] == {
            "true_description": "Act now",
            "false_description": "Can wait",
        }
        return httpx.Response(
            200,
            json={
                "answers": {"urgent": {"type": "noul", "noul": 0.72, "confidence": 0.72}},
                "usage": {"total_input_tokens": 15, "total_output_tokens": 0},
            },
        )

    client = partial(httpx.Client, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "Client", client)
    monkeypatch.setenv("GEMINI_API_KEY", "test-key")
    result = (
        pl.DataFrame({"ticket": ["charged"]})
        .select(
            pl.struct("ticket").llm.decision(
                provider="gemini",
                questions={"urgent": QUESTIONS["urgent"]},
                with_metadata=True,
            )
        )
        .item()
    )
    assert result["model"] == "gemini-decision-2"
    assert result["input_tokens"] == 15
    assert result["answers"]["urgent"]["noul"] == 0.72


def test_system_one_reuses_idempotency_key_only_for_retries(monkeypatch):
    keys = []

    def handler(request):
        assert str(request.url) == "https://system-one.dev/v1/systemone"
        keys.append(request.headers["Idempotency-Key"])
        body = json.loads(request.content)
        assert body["model"] == "clef-flash"
        assert body["questions"]["urgent"]["criteria"] == {"true": "Act now", "false": "Can wait"}
        if len(keys) == 1:
            return httpx.Response(503)
        return httpx.Response(
            200,
            json={
                "model": "clef-flash",
                "answers": {"urgent": {"type": "noul", "noul": 0.72}},
            },
        )

    client = partial(httpx.Client, transport=httpx.MockTransport(handler))
    monkeypatch.setattr(httpx, "Client", client)
    df = pl.DataFrame({"ticket": ["charged", "charged"]})
    result = df.select(
        pl.col("ticket").llm.decision(
            provider="system_one",
            model="clef-flash",
            api_key="test-key",
            questions={"urgent": QUESTIONS["urgent"]},
            retries=1,
            on_error="raise",
        )
    )
    assert len(keys) == 3
    assert keys[0] == keys[1]
    assert keys[1] != keys[2]
    assert result["ticket"].struct.field("urgent").struct.field("noul").to_list() == [0.72, 0.72]
