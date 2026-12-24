"""HTTP adapters for typed decision endpoints."""

from __future__ import annotations

import json
import os
from collections.abc import AsyncIterator, Awaitable, Callable, Iterator, Mapping
from contextlib import asynccontextmanager, contextmanager
from typing import Any
from uuid import uuid4

from ._decision import PrepareDecision, _json_text, _question_type, _value

_ENDPOINTS = {
    "openai": ("https://api.openai.com/v1", "decisions", "OPENAI_API_KEY"),
    "gemini": ("https://generativelanguage.googleapis.com/v1beta", "decisions", "GEMINI_API_KEY"),
    "microsoft": (None, "providers/microsoft/v1/systemone", "AZURE_API_KEY"),
    "system_one": ("https://system-one.dev/v1", "systemone", "SYSTEM_ONE_API_KEY"),
}
_DEFAULT_MODELS = {"openai": "gpt-6-luna", "gemini": "gemini-decision-2"}


def _openai_questions(questions: Mapping[str, Any]) -> list[dict[str, Any]]:
    result = []
    for name, question in questions.items():
        kind = _question_type(question)
        instructions = _json_text(_value(question, "instructions")) or ""
        criteria = _value(question, "criteria")
        entry = {"name": str(name), "type": kind, "instructions": instructions}
        if kind == "choice":
            entry["choices"] = [
                {"value": str(option), "description": _json_text(description) or ""}
                for option, description in criteria.items()
            ]
        elif kind == "score":
            entry["levels"] = [
                {"label": str(index), "description": _json_text(level) or ""} for index, level in enumerate(criteria)
            ]
        else:
            entry["type"] = "predicate"
            if criteria:
                entry["instructions"] = f"{instructions}\nTrue/false criteria: {_json_text(criteria)}".strip()
        result.append(entry)
    return result


def _openai_input(state: Any) -> Any:
    if isinstance(state, dict) or (isinstance(state, list) and state and all(isinstance(item, dict) for item in state)):
        return [{"role": "user", "content": [{"type": "input_json", "data": state}]}]
    return state if isinstance(state, str) else json.dumps(state)


def _named_questions(questions: Mapping[str, Any], provider: str) -> dict[str, Any]:
    result = {}
    for name, question in questions.items():
        wire = dict(question) if isinstance(question, Mapping) else question.model_dump(mode="json")
        if provider == "gemini":
            kind = _question_type(question)
            criteria: Any = wire.get("criteria")
            wire["instructions"] = _json_text(wire.get("instructions")) or ""
            if kind == "choice":
                wire["criteria"] = {str(key): _json_text(value) or "" for key, value in criteria.items()}
            elif kind == "score":
                wire["criteria"] = [_json_text(value) or "" for value in criteria]
            elif criteria:
                wire["criteria"] = {
                    f"{key}_description": _json_text(value) for key, value in criteria.items() if value is not None
                }
            else:
                wire.pop("criteria", None)
        result[str(name)] = wire
    return result


def _openai_response(response: dict[str, Any], questions: Mapping[str, Any]) -> dict[str, Any]:
    by_name = {answer["name"]: answer for answer in response["answers"]}
    answers: dict[str, Any] = {}
    for name, question in questions.items():
        answer = by_name[str(name)]
        kind = _question_type(question)
        expected = "predicate" if kind == "noul" else kind
        if answer["type"] == "refusal":
            answers[name] = None
        elif answer["type"] != expected:
            raise ValueError(f"Unexpected decision answer type for {name!r}: {answer['type']!r}")
        elif kind == "noul":
            answers[name] = {"noul": answer["probability"]}
        else:
            probabilities = {entry["value"]: entry["probability"] for entry in (answer.get("probabilities") or [])}
            normalised = {kind: answer[kind], "probabilities": probabilities, "confidence": answer.get("confidence")}
            if kind == "score":
                normalised["legend"] = dict(enumerate(_value(question, "criteria")))
            answers[name] = normalised
    return {**response, "answers": answers}


class DecisionEndpoint:
    def __init__(
        self,
        provider: str,
        *,
        model: str | None,
        questions: Mapping[str, Any],
        api_key: str | None,
        base_url: str | None,
    ) -> None:
        if provider not in _ENDPOINTS:
            raise ValueError(f"Unknown decision provider {provider!r}. Choose from {', '.join(_ENDPOINTS)}.")
        default_url, route, key_env = _ENDPOINTS[provider]
        if model is None:
            model = _DEFAULT_MODELS.get(provider)
        if model is None:
            raise ValueError(f"`model=` is required for the {provider!r} decision provider.")
        root = base_url or default_url
        if provider == "microsoft":
            root = root or os.getenv("AZURE_ENDPOINT")
        if not root:
            raise ValueError("Set AZURE_ENDPOINT or pass the Foundry resource endpoint with `base_url=`.")
        self.url = f"{root.rstrip('/')}/{route}"
        self.api_key = api_key
        self.key_env = key_env
        self.questions = questions
        self.provider = provider
        self.model = model

    def payload(self) -> dict[str, Any]:
        if self.provider == "openai":
            wire_questions = _openai_questions(self.questions)
        else:
            wire_questions = _named_questions(self.questions, self.provider)
        return {"model": self.model, "questions": wire_questions}

    def headers(self) -> dict[str, str]:
        api_key = self.api_key or os.getenv(self.key_env)
        if not api_key and self.provider == "gemini":
            api_key = os.getenv("GOOGLE_API_KEY")
        if not api_key:
            raise ValueError(f"Set {self.key_env} or pass `api_key=` to make decision requests.")
        if self.provider == "gemini":
            return {"x-goog-api-key": api_key}
        if self.provider == "microsoft":
            return {"api-key": api_key}
        return {"Authorization": f"Bearer {api_key}"}

    def prepare(self, payload: dict[str, Any], state: Any) -> tuple[dict[str, Any], dict[str, str]]:
        if self.provider == "system_one":
            return {**payload, "state": state}, {"Idempotency-Key": str(uuid4())}
        if self.provider == "microsoft":
            return {**payload, "state": state}, {}
        if self.provider == "openai":
            return {**payload, "input": _openai_input(state)}, {}
        return {**payload, "input": state if isinstance(state, str) else json.dumps(state)}, {}

    def parse(self, response: Any) -> dict[str, Any]:
        response.raise_for_status()
        body = response.json()
        if self.provider == "openai":
            return _openai_response(body, self.questions)
        if not isinstance(body.get("answers"), dict):
            raise TypeError("Decision response did not contain a named answers object.")
        if self.provider == "gemini":
            usage = body.get("usage") or {}
            body["usage"] = {
                "input_tokens": usage.get("total_input_tokens"),
                "output_tokens": usage.get("total_output_tokens"),
            }
            body.setdefault("model", self.model)
        return body


def _httpx() -> Any:
    try:
        import httpx
    except ImportError as exc:
        raise ImportError("Install the HTTP decision extra with `pip install polars-llm[decisions]`.") from exc
    return httpx


@contextmanager
def decision_http(endpoint: DecisionEndpoint, timeout: float) -> Iterator[PrepareDecision]:
    httpx = _httpx()
    payload = endpoint.payload()
    with httpx.Client(headers=endpoint.headers(), timeout=timeout) as client:

        def prepare(state: Any) -> Callable[[], dict[str, Any]]:
            body, headers = endpoint.prepare(payload, state)

            def request() -> dict[str, Any]:
                return endpoint.parse(client.post(endpoint.url, json=body, headers=headers))

            return request

        yield prepare


@asynccontextmanager
async def adecision_http(endpoint: DecisionEndpoint, timeout: float) -> AsyncIterator[PrepareDecision]:
    httpx = _httpx()
    payload = endpoint.payload()
    async with httpx.AsyncClient(headers=endpoint.headers(), timeout=timeout) as client:

        def prepare(state: Any) -> Callable[[], Awaitable[dict[str, Any]]]:
            body, headers = endpoint.prepare(payload, state)

            async def request() -> dict[str, Any]:
                response = await client.post(endpoint.url, json=body, headers=headers)
                return endpoint.parse(response)

            return request

        yield prepare
