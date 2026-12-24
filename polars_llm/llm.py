"""The ``.llm`` Polars expression namespace.

Importing :mod:`polars_llm` registers the namespace, after which any Polars
expression gains a ``.llm`` accessor with provider-agnostic chat and embedding
verbs, provider constructors, typed decisions, and async variants.

Vector columns produced by the embedding verbs additionally gain a
``cosine`` helper that lowers to native Polars arithmetic (no API call).

Provider SDKs are optional extras: install ``polars-llm[openai]``,
``polars-llm[anthropic]``, ``polars-llm[gemini]``, ``polars-llm[mistral]``, or
``polars-llm[ollama]``. Install ``[typesafe]`` for the TypeSafe SDK, ``[decisions]``
for HTTP decision providers, or ``[all]`` for every integration.
"""

from __future__ import annotations

import contextlib
import importlib
import os
from collections.abc import AsyncIterator, Callable, Iterator, Mapping
from functools import partial
from typing import Any

import polars as pl

from ._decision import PrepareDecision, decision_batch_async, decision_batch_sync, decision_map_batches
from ._decision_http import DecisionEndpoint, adecision_http, decision_http
from ._runtime import (
    OnError,
    _arun,
    chat_batch_async,
    chat_batch_sync,
    chat_map_batches,
    embed_batch_async,
    embed_batch_sync,
    embed_map_batches,
)

# ---- Optional provider imports ----
# Each name is set to None up front so it's a stable module attribute even when
# the corresponding extra isn't installed; the try/except below rebinds them to
# the real LangChain classes when available. Type as Any so monkeypatching in
# tests doesn't fight a narrower static type.
ChatOpenAI: Any = None
OpenAIEmbeddings: Any = None
ChatAnthropic: Any = None
ChatGoogleGenerativeAI: Any = None
GoogleGenerativeAIEmbeddings: Any = None
ChatMistralAI: Any = None
MistralAIEmbeddings: Any = None
ChatOllama: Any = None
OllamaEmbeddings: Any = None
TypeSafeClient: Any = None
AsyncTypeSafeClient: Any = None

with contextlib.suppress(ImportError):  # pragma: no cover - import guard
    from langchain_openai import ChatOpenAI, OpenAIEmbeddings

with contextlib.suppress(ImportError):  # pragma: no cover
    from langchain_mistralai import ChatMistralAI, MistralAIEmbeddings

with contextlib.suppress(ImportError):  # pragma: no cover
    from langchain_ollama import ChatOllama, OllamaEmbeddings

with contextlib.suppress(ImportError):  # pragma: no cover
    from langchain_anthropic import ChatAnthropic

with contextlib.suppress(ImportError):  # pragma: no cover
    from langchain_google_genai import (
        ChatGoogleGenerativeAI,
        GoogleGenerativeAIEmbeddings,
    )

with contextlib.suppress(ImportError):  # pragma: no cover
    _typesafe_sdk = importlib.import_module("typesafe_sdk")
    AsyncTypeSafeClient = _typesafe_sdk.AsyncTypeSafeClient
    TypeSafeClient = _typesafe_sdk.TypeSafeClient


def _require(provider: str, cls: Any, extra: str) -> Any:
    if cls is None:
        raise ImportError(
            f"polars-llm: the {provider!r} provider requires the optional "
            f"`{extra}` extra. Install it with `pip install polars-llm[{extra}]`.",
        )
    return cls


def _make_chat(
    provider: str | None,
    model: str | None,
    client: Any,
    model_kwargs: dict[str, Any],
) -> Any:
    if client is not None:
        return client
    if provider is None:
        raise ValueError("polars-llm: pass `client=` or select a chat provider with `provider=`.")
    providers = {
        "openai": ChatOpenAI,
        "anthropic": ChatAnthropic,
        "gemini": ChatGoogleGenerativeAI,
        "meta": ChatOpenAI,
        "mistral": ChatMistralAI,
        "ollama": ChatOllama,
    }
    if provider not in providers:
        raise ValueError(f"Unknown chat provider {provider!r}. Choose from {', '.join(providers)}.")
    if model is None:
        raise ValueError(f"polars-llm: `model=` is required for the {provider!r} chat provider.")
    cls = _require(provider, providers[provider], "openai" if provider == "meta" else provider)
    if provider == "meta":
        if "base_url" not in model_kwargs and "openai_api_base" not in model_kwargs:
            model_kwargs["base_url"] = "https://api.meta.ai/v1"
        if not (model_kwargs.get("api_key") or model_kwargs.get("openai_api_key")):
            api_key = os.getenv("MODEL_API_KEY")
            if not api_key:
                raise ValueError("Set MODEL_API_KEY or pass `api_key=` to call the Meta Model API.")
            model_kwargs["api_key"] = api_key
    return cls(model=model, **model_kwargs)


def _make_embed(
    provider: str | None,
    model: str | None,
    client: Any,
    model_kwargs: dict[str, Any],
) -> Any:
    if client is not None:
        return client
    if provider is None:
        raise ValueError("polars-llm: pass `client=` or select an embedding provider with `provider=`.")
    providers = {
        "openai": OpenAIEmbeddings,
        "gemini": GoogleGenerativeAIEmbeddings,
        "mistral": MistralAIEmbeddings,
        "ollama": OllamaEmbeddings,
    }
    if provider not in providers:
        raise ValueError(f"Unknown embedding provider {provider!r}. Choose from {', '.join(providers)}.")
    if model is None:
        raise ValueError(f"polars-llm: `model=` is required for the {provider!r} embedding provider.")
    cls = _require(provider, providers[provider], provider)
    return cls(model=model, **model_kwargs)


@pl.api.register_expr_namespace("llm")
class Llm:
    """Expression namespace for calling LLMs and embedding models per row."""

    def __init__(self, prompt: pl.Expr) -> None:
        self._prompt = prompt

    # ---- input shaping ----
    def _input_struct(self, system: str | pl.Expr | None) -> pl.Expr:
        if system is None:
            sys_expr: pl.Expr = pl.lit(None, dtype=pl.Utf8)
        elif isinstance(system, pl.Expr):
            sys_expr = system.cast(pl.Utf8)
        else:
            sys_expr = pl.lit(str(system))
        return pl.struct(self._prompt.alias("prompt"), sys_expr.alias("system"))

    # ---- internal chat dispatch ----
    def _chat(
        self,
        chat: Any,
        *,
        system: str | pl.Expr | None,
        schema: Any | None,
        retries: int,
        backoff: float,
        cache: bool,
        with_metadata: bool,
        on_error: OnError,
    ) -> pl.Expr:
        if schema is not None:
            chat = chat.with_structured_output(schema)

        def runner(rows: list[tuple[Any, Any]]) -> list[dict[str, Any]]:
            return chat_batch_sync(chat, rows, retries=retries, backoff=backoff, cache=cache)

        return chat_map_batches(
            self._input_struct(system),
            runner,
            with_metadata=with_metadata,
            on_error=on_error,
            structured=schema is not None,
        )

    def _achat(
        self,
        chat: Any,
        *,
        system: str | pl.Expr | None,
        schema: Any | None,
        retries: int,
        backoff: float,
        max_concurrency: int | None,
        cache: bool,
        with_metadata: bool,
        on_error: OnError,
    ) -> pl.Expr:
        if schema is not None:
            chat = chat.with_structured_output(schema)

        def runner(rows: list[tuple[Any, Any]]) -> list[dict[str, Any]]:
            return _arun(
                chat_batch_async(
                    chat,
                    rows,
                    retries=retries,
                    backoff=backoff,
                    max_concurrency=max_concurrency,
                    cache=cache,
                ),
            )

        return chat_map_batches(
            self._input_struct(system),
            runner,
            with_metadata=with_metadata,
            on_error=on_error,
            structured=schema is not None,
        )

    # ---- internal embed dispatch ----
    def _embed(
        self,
        embedder: Any,
        *,
        retries: int,
        backoff: float,
        cache: bool,
        chunk_size: int | None,
        dim: int | None,
        with_metadata: bool,
        on_error: OnError,
    ) -> pl.Expr:
        def runner(texts: list[Any]) -> list[dict[str, Any]]:
            return embed_batch_sync(
                embedder,
                texts,
                retries=retries,
                backoff=backoff,
                cache=cache,
                chunk_size=chunk_size,
            )

        return embed_map_batches(
            self._prompt,
            runner,
            with_metadata=with_metadata,
            on_error=on_error,
            dim=dim,
        )

    def _aembed(
        self,
        embedder: Any,
        *,
        retries: int,
        backoff: float,
        max_concurrency: int | None,
        cache: bool,
        chunk_size: int | None,
        dim: int | None,
        with_metadata: bool,
        on_error: OnError,
    ) -> pl.Expr:
        def runner(texts: list[Any]) -> list[dict[str, Any]]:
            return _arun(
                embed_batch_async(
                    embedder,
                    texts,
                    retries=retries,
                    backoff=backoff,
                    max_concurrency=max_concurrency,
                    cache=cache,
                    chunk_size=chunk_size,
                ),
            )

        return embed_map_batches(
            self._prompt,
            runner,
            with_metadata=with_metadata,
            on_error=on_error,
            dim=dim,
        )

    # ---- internal decision dispatch ----
    def _decision(
        self,
        open_client: Callable[[], contextlib.AbstractContextManager[PrepareDecision]],
        *,
        questions: Mapping[str, Any],
        retries: int,
        backoff: float,
        cache: bool,
        with_metadata: bool,
        on_error: OnError,
    ) -> pl.Expr:
        def runner(states: list[Any]) -> list[dict[str, Any]]:
            with open_client() as prepare:
                return decision_batch_sync(
                    prepare,
                    states,
                    questions=questions,
                    retries=retries,
                    backoff=backoff,
                    cache=cache,
                )

        return decision_map_batches(
            self._prompt,
            runner,
            questions=questions,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def _adecision(
        self,
        open_client: Callable[[], contextlib.AbstractAsyncContextManager[PrepareDecision]],
        *,
        questions: Mapping[str, Any],
        retries: int,
        backoff: float,
        max_concurrency: int | None,
        cache: bool,
        with_metadata: bool,
        on_error: OnError,
    ) -> pl.Expr:
        async def run(states: list[Any]) -> list[dict[str, Any]]:
            async with open_client() as prepare:
                return await decision_batch_async(
                    prepare,
                    states,
                    questions=questions,
                    retries=retries,
                    backoff=backoff,
                    max_concurrency=max_concurrency,
                    cache=cache,
                )

        return decision_map_batches(
            self._prompt,
            lambda states: _arun(run(states)),
            questions=questions,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ============================================================
    # Public chat verbs
    # ============================================================

    # ---- Provider-agnostic ----
    def chat(
        self,
        *,
        client: Any = None,
        provider: str | None = None,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run chat completions with any LangChain-compatible client.

        Pass a ``client`` with ``invoke``, or select ``provider`` and ``model``.
        Built-in providers are OpenAI, Anthropic, Gemini, Meta, Mistral, and Ollama.
        When ``schema`` is supplied, the client must support ``with_structured_output``.
        """
        return self._chat(
            _make_chat(provider, model, client, model_kwargs),
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def achat(
        self,
        *,
        client: Any = None,
        provider: str | None = None,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run chat completions concurrently with any compatible client.

        Pass an async-capable ``client`` with ``ainvoke`` or use the same
        built-in provider constructors as ``chat``.
        """
        return self._achat(
            _make_chat(provider, model, client, model_kwargs),
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ---- OpenAI ----
    def openai(
        self,
        *,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run an OpenAI chat completion per row, sync."""
        chat = _make_chat("openai", model, client, model_kwargs)
        return self.chat(
            client=chat,
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def aopenai(
        self,
        *,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run OpenAI chat completions concurrently across the batch."""
        chat = _make_chat("openai", model, client, model_kwargs)
        return self.achat(
            client=chat,
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ---- Anthropic ----
    def anthropic(
        self,
        *,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run an Anthropic chat completion per row, sync."""
        chat = _make_chat("anthropic", model, client, model_kwargs)
        return self.chat(
            client=chat,
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def aanthropic(
        self,
        *,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run Anthropic chat completions concurrently across the batch."""
        chat = _make_chat("anthropic", model, client, model_kwargs)
        return self.achat(
            client=chat,
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ---- Gemini ----
    def gemini(
        self,
        *,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run a Gemini chat completion per row, sync."""
        chat = _make_chat("gemini", model, client, model_kwargs)
        return self.chat(
            client=chat,
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def agemini(
        self,
        *,
        model: str | None = None,
        system: str | pl.Expr | None = None,
        schema: Any | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Run Gemini chat completions concurrently across the batch."""
        chat = _make_chat("gemini", model, client, model_kwargs)
        return self.achat(
            client=chat,
            system=system,
            schema=schema,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ---- Decisions ----
    def decision(
        self,
        *,
        provider: str,
        questions: Mapping[str, Any],
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
    ) -> pl.Expr:
        """Evaluate typed decisions with OpenAI, Gemini, Microsoft Foundry, or System One.

        Use ``provider="openai"``, ``"gemini"``, ``"microsoft"``, or ``"system_one"``. Questions
        use the same Choice, Score, and Noul definitions as ``typesafe``.
        OpenAI defaults to ``gpt-6-luna`` and Gemini to ``gemini-decision-2``.
        Microsoft Foundry requires its deployment name as ``model=`` and the
        Foundry resource endpoint as ``base_url=`` or ``AZURE_ENDPOINT``.
        System One requires ``model=``. For OpenAI, Gemini, and System One,
        ``base_url`` is the versioned API root.
        """
        endpoint = DecisionEndpoint(provider, model=model, questions=questions, api_key=api_key, base_url=base_url)
        return self._decision(
            partial(decision_http, endpoint, timeout),
            questions=questions,
            retries=retries,
            backoff=backoff,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def adecision(
        self,
        *,
        provider: str,
        questions: Mapping[str, Any],
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        timeout: float = 30.0,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
    ) -> pl.Expr:
        """Evaluate decisions concurrently with an optional in-flight request cap."""
        endpoint = DecisionEndpoint(provider, model=model, questions=questions, api_key=api_key, base_url=base_url)
        return self._adecision(
            partial(adecision_http, endpoint, timeout),
            questions=questions,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ---- TypeSafe System One ----
    def typesafe(
        self,
        *,
        questions: Mapping[str, Any],
        model: str | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **client_kwargs: Any,
    ) -> pl.Expr:
        """Evaluate TypeSafe Choice, Score, and Noul questions per row.

        The expression is the TypeSafe ``state``. ``questions`` may contain
        ``typesafe_sdk`` question objects or raw question dictionaries. By
        default the result is a nested Struct containing the named answers;
        ``with_metadata=True`` also includes model, token usage, timing, and
        per-row errors. If ``client`` is omitted, remaining keyword arguments
        are forwarded to ``typesafe_sdk.TypeSafeClient``.
        """
        client_cls: Any = None if client is not None else _require("typesafe", TypeSafeClient, "typesafe")

        @contextlib.contextmanager
        def open_client() -> Iterator[PrepareDecision]:
            active_client = client if client is not None else client_cls(**client_kwargs)
            try:
                yield lambda state: partial(active_client.system_one, state=state, questions=questions, model=model)
            finally:
                if client is None:
                    active_client.close()

        return self._decision(
            open_client,
            questions=questions,
            retries=retries,
            backoff=backoff,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def atypesafe(
        self,
        *,
        questions: Mapping[str, Any],
        model: str | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **client_kwargs: Any,
    ) -> pl.Expr:
        """Evaluate TypeSafe questions concurrently across each batch.

        Uses ``typesafe_sdk.AsyncTypeSafeClient`` unless an async ``client``
        is supplied. ``max_concurrency`` caps in-flight row evaluations.
        """
        client_cls: Any = None if client is not None else _require("typesafe", AsyncTypeSafeClient, "typesafe")

        @contextlib.asynccontextmanager
        async def open_client() -> AsyncIterator[PrepareDecision]:
            active_client = client if client is not None else client_cls(**client_kwargs)
            try:
                yield lambda state: partial(active_client.system_one, state=state, questions=questions, model=model)
            finally:
                if client is None:
                    await active_client.aclose()

        return self._adecision(
            open_client,
            questions=questions,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ============================================================
    # Public embed verbs
    # ============================================================

    # ---- Provider-agnostic ----
    def embed(
        self,
        *,
        client: Any = None,
        provider: str | None = None,
        model: str | None = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        chunk_size: int | None = None,
        dim: int | None = None,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Compute embeddings with any LangChain-compatible client.

        Pass a ``client`` with ``embed_query`` or select a ``provider``
        (OpenAI, Gemini, Mistral, or Ollama) and ``model``.
        With ``chunk_size``, the client must also provide ``embed_documents``.
        """
        return self._embed(
            _make_embed(provider, model, client, model_kwargs),
            retries=retries,
            backoff=backoff,
            cache=cache,
            chunk_size=chunk_size,
            dim=dim,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def aembed(
        self,
        *,
        client: Any = None,
        provider: str | None = None,
        model: str | None = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        chunk_size: int | None = None,
        dim: int | None = None,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Compute embeddings concurrently with any compatible client.

        Pass a ``client`` with ``aembed_query`` or use the same built-in
        provider constructors as ``embed``. With ``chunk_size``, the client must
        also provide ``aembed_documents``.
        """
        return self._aembed(
            _make_embed(provider, model, client, model_kwargs),
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            chunk_size=chunk_size,
            dim=dim,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def openai_embed(
        self,
        *,
        model: str | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        chunk_size: int | None = None,
        dim: int | None = None,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Compute OpenAI embeddings per row, sync.

        Pass ``chunk_size=N`` to batch ``N`` rows into a single
        ``embed_documents`` call (cheaper / faster for corpus-style embedding).
        Pass ``dim=N`` to return ``Array(Float64, N)`` instead of the default
        ``List(Float64)`` (catches dim drift, plays nicely with vector libs).
        """
        embedder = _make_embed("openai", model, client, model_kwargs)
        return self.embed(
            client=embedder,
            retries=retries,
            backoff=backoff,
            cache=cache,
            chunk_size=chunk_size,
            dim=dim,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def aopenai_embed(
        self,
        *,
        model: str | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        chunk_size: int | None = None,
        dim: int | None = None,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Compute OpenAI embeddings concurrently across the batch.

        Pass ``chunk_size=N`` to batch ``N`` rows per ``aembed_documents``
        call; ``max_concurrency`` then caps in-flight chunk calls. Pass
        ``dim=N`` to return ``Array(Float64, N)`` instead of ``List(Float64)``.
        """
        embedder = _make_embed("openai", model, client, model_kwargs)
        return self.aembed(
            client=embedder,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            chunk_size=chunk_size,
            dim=dim,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def gemini_embed(
        self,
        *,
        model: str | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        cache: bool = False,
        chunk_size: int | None = None,
        dim: int | None = None,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Compute Gemini embeddings per row, sync.

        Pass ``chunk_size=N`` to batch ``N`` rows into a single
        ``embed_documents`` call. Pass ``dim=N`` to return
        ``Array(Float64, N)`` instead of ``List(Float64)``.
        """
        embedder = _make_embed("gemini", model, client, model_kwargs)
        return self.embed(
            client=embedder,
            retries=retries,
            backoff=backoff,
            cache=cache,
            chunk_size=chunk_size,
            dim=dim,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    def agemini_embed(
        self,
        *,
        model: str | None = None,
        client: Any = None,
        retries: int = 0,
        backoff: float = 0.0,
        max_concurrency: int | None = None,
        cache: bool = False,
        chunk_size: int | None = None,
        dim: int | None = None,
        with_metadata: bool = False,
        on_error: OnError = "null",
        **model_kwargs: Any,
    ) -> pl.Expr:
        """Compute Gemini embeddings concurrently across the batch.

        Pass ``chunk_size=N`` to batch ``N`` rows per ``aembed_documents``
        call; ``max_concurrency`` then caps in-flight chunk calls. Pass
        ``dim=N`` to return ``Array(Float64, N)`` instead of ``List(Float64)``.
        """
        embedder = _make_embed("gemini", model, client, model_kwargs)
        return self.aembed(
            client=embedder,
            retries=retries,
            backoff=backoff,
            max_concurrency=max_concurrency,
            cache=cache,
            chunk_size=chunk_size,
            dim=dim,
            with_metadata=with_metadata,
            on_error=on_error,
        )

    # ============================================================
    # Vector helpers (no provider call)
    # ============================================================

    def cosine(self, other: pl.Expr | pl.Series | list[float] | tuple[float, ...]) -> pl.Expr:
        """Cosine similarity between this vector column and ``other``.

        Accepts both ``Array(Float64, dim)`` and ``List(Float64)`` inputs;
        they are cast to ``List`` internally so the math is uniform. ``other``
        may be a ``pl.Expr`` (e.g. ``pl.col("vector_b")``), a ``pl.Series``,
        or a literal Python list/tuple of floats (broadcast against every
        row). Returns a ``Float64`` expression.

        Lowers to native Polars arithmetic — no API call is made. Rows where
        either vector is null produce ``null``; rows where either vector is
        all-zero produce ``NaN`` (0/0).
        """
        list_dtype = pl.List(pl.Float64)
        a = self._prompt.cast(list_dtype)
        if isinstance(other, pl.Expr):
            b: pl.Expr = other.cast(list_dtype)
        elif isinstance(other, pl.Series):
            b = pl.lit(other).cast(list_dtype)
        elif isinstance(other, list | tuple):
            b = pl.lit(pl.Series("", [list(other)], dtype=list_dtype))
        else:
            raise TypeError(
                f"polars-llm: `cosine` expects a pl.Expr, pl.Series, or list of floats; got {type(other).__name__}",
            )
        dot = (a * b).list.sum()
        norm_a = (a * a).list.sum().sqrt()
        norm_b = (b * b).list.sum().sqrt()
        return dot / (norm_a * norm_b)
