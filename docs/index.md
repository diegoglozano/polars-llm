---
title: polars-llm — LLM and embedding calls from Polars DataFrames
description: Call chat, decision, and embedding models from a Polars DataFrame using native Polars expressions.
---

# polars-llm

[![PyPI version](https://img.shields.io/pypi/v/polars-llm.svg)](https://pypi.org/project/polars-llm/)
[![Python versions](https://img.shields.io/pypi/pyversions/polars-llm.svg)](https://pypi.org/project/polars-llm/)
[![Build status](https://img.shields.io/github/actions/workflow/status/diegoglozano/polars-llm/main.yml?branch=main)](https://github.com/diegoglozano/polars-llm/actions/workflows/main.yml?query=branch%3Amain)
[![License](https://img.shields.io/github/license/diegoglozano/polars-llm)](https://github.com/diegoglozano/polars-llm/blob/main/LICENSE)

**Call chat, decision, and embedding models from a [Polars](https://pola.rs) DataFrame, one row at a time, using native Polars expressions.**

`polars-llm` registers an `.llm` namespace on Polars expressions so you can call any [LangChain](https://python.langchain.com/)-supported chat model or embedding model on every row of a DataFrame — synchronously or asynchronously — and pipe the responses straight back into your data pipeline.

```python
import polars as pl
import polars_llm  # noqa: F401  — registers the `.llm` namespace

(
    pl.DataFrame({"user_prompt": ["Summarise polars in one sentence."]})
      .with_columns(
          pl.col("user_prompt").llm.openai(model="gpt-6-luna").alias("answer")
      )
)
```

## Why polars-llm?

- **Expression-native** — works inside `with_columns`, `select`, and any other Polars expression context.
- **Sync and async** — `aopenai`, `aanthropic`, `agemini` fan out concurrently with `asyncio.gather`.
- **Provider-agnostic clients** — `chat` / `achat` and `embed` / `aembed` accept any LangChain-compatible client.
- **Per-row prompts and system messages** — every argument can be a Polars expression.
- **Structured outputs** — pass a Pydantic schema as `schema=` and get a struct column back.
- **Typed decisions** — run `Choice`, `Score`, and `Noul` questions with OpenAI, Gemini, Microsoft Foundry, System One, or TypeSafe.
- **Embeddings** — `openai_embed` and `gemini_embed` return `List[Float64]` columns.
- **Vector search** — compare vectors in an expression or run a top-K nearest-neighbor join between DataFrames.
- **Powered by [LangChain](https://python.langchain.com/)**.

## Install

Python 3.10 or newer is required. Python 3.9 is no longer supported.

```sh
pip install "polars-llm[openai]"
```

See [Getting started](getting-started.md#install-a-provider) for provider extras and credentials.

## Quickstart

### Chat per row

```python
import polars as pl
import polars_llm  # noqa: F401

df = (
    pl.DataFrame({"user_prompt": ["Capital of Spain?", "Capital of France?"]})
      .with_columns(
          pl.col("user_prompt").llm.openai(model="gpt-6-luna").alias("answer")
      )
)
```

The result is an ordinary DataFrame with a new `answer` column. From there it can be filtered, joined, grouped, or written with the rest of your Polars pipeline.

### Built-in providers and custom clients

Use `provider=` and `model=` for a built-in constructor or pass a preconfigured LangChain client with `client=`.

```python
df.with_columns(
    pl.col("user_prompt").llm.chat(provider="ollama", model="qwen3.5:9b").alias("answer")
)
```

## Where next?

- [Getting started](getting-started.md) covers installation, authentication, and your first end-to-end pipeline.
- [Examples](examples.md) has recipes for prompts built from columns, structured extraction, concurrent calls, embeddings, and vector search.
- [API reference](documentation.md) lists every expression and DataFrame method.

## Project links

- **GitHub**: <https://github.com/diegoglozano/polars-llm>
- **PyPI**: <https://pypi.org/project/polars-llm/>
- **Issues**: <https://github.com/diegoglozano/polars-llm/issues>
