---
title: API reference
description: Full API reference for polars-llm — the .llm expression namespace registered on Polars.
---

# API reference

`polars-llm` registers an `llm` namespace on every Polars expression. Import the package once and the namespace becomes available on any expression that resolves to a string column (the prompt).

```python
import polars as pl
import polars_llm  # noqa: F401  — registers the `.llm` namespace
```

## Chat verbs

| Method                                         | Provider              | Mode  |
| ---------------------------------------------- | --------------------- | ----- |
| [`chat`](#polars_llm.llm.Llm.chat)             | Any compatible client | sync  |
| [`achat`](#polars_llm.llm.Llm.achat)           | Any compatible client | async |
| [`openai`](#polars_llm.llm.Llm.openai)         | OpenAI                | sync  |
| [`aopenai`](#polars_llm.llm.Llm.aopenai)       | OpenAI                | async |
| [`anthropic`](#polars_llm.llm.Llm.anthropic)   | Anthropic             | sync  |
| [`aanthropic`](#polars_llm.llm.Llm.aanthropic) | Anthropic             | async |
| [`gemini`](#polars_llm.llm.Llm.gemini)         | Google Gemini         | sync  |
| [`agemini`](#polars_llm.llm.Llm.agemini)       | Google Gemini         | async |

Chat verbs return a `Utf8` column with the model's response. With `schema=`, they return a struct column matching the Pydantic model.

## Embedding verbs

| Method                                               | Provider              | Mode  |
| ---------------------------------------------------- | --------------------- | ----- |
| [`embed`](#polars_llm.llm.Llm.embed)                 | Any compatible client | sync  |
| [`aembed`](#polars_llm.llm.Llm.aembed)               | Any compatible client | async |
| [`openai_embed`](#polars_llm.llm.Llm.openai_embed)   | OpenAI Embeddings     | sync  |
| [`aopenai_embed`](#polars_llm.llm.Llm.aopenai_embed) | OpenAI Embeddings     | async |
| [`gemini_embed`](#polars_llm.llm.Llm.gemini_embed)   | Google Gemini         | sync  |
| [`agemini_embed`](#polars_llm.llm.Llm.agemini_embed) | Google Gemini         | async |

Embedding verbs return a `List[Float64]` column.

## Decision verbs

| Method                                       | Provider                                      | Mode  |
| -------------------------------------------- | --------------------------------------------- | ----- |
| [`decision`](#polars_llm.llm.Llm.decision)   | OpenAI, Gemini, Microsoft Foundry, System One | sync  |
| [`adecision`](#polars_llm.llm.Llm.adecision) | OpenAI, Gemini, Microsoft Foundry, System One | async |
| [`typesafe`](#polars_llm.llm.Llm.typesafe)   | TypeSafe System One                           | sync  |
| [`atypesafe`](#polars_llm.llm.Llm.atypesafe) | TypeSafe System One                           | async |

Pass `questions=` with any mix of `Choice`, `Score`, and `Noul` SDK objects or their dictionary equivalents. These methods return a nested struct with one answer field per question. `with_metadata=True` also includes the model, token usage, elapsed time, and error. OpenAI predicates map to the `noul` field. A per-question refusal from OpenAI becomes a null answer field, and other answers on the row are preserved.

Use `[decisions]` for the HTTP methods and `[typesafe]` for the TypeSafe SDK methods. See [decision models and credentials](getting-started.md#decision-models).

## Vector helpers

| Method                                 | Description                                                                                             |
| -------------------------------------- | ------------------------------------------------------------------------------------------------------- |
| [`cosine`](#polars_llm.llm.Llm.cosine) | Compute cosine similarity with another vector expression or a literal vector. No provider call is made. |

## Nearest-neighbor joins

`polars_llm` also registers an `.ann` namespace on DataFrames. Use `df.ann.knn(other, ...)` to return the closest rows from another DataFrame. Both vector columns must have matching dimensions and use `List[Float32/64]` or `Array[Float32/64, dim]` values.

<!-- prettier-ignore -->
::: polars_llm._ann.Ann

## `polars_llm.Llm`

::: polars_llm.llm.Llm
