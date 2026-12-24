---
title: Getting started
description: Install polars-llm, configure a provider, and run an LLM over a Polars DataFrame.
---

# Getting started

This guide takes a small DataFrame, calls a chat model once for each row, and adds the responses as a new column.

## Requirements

- Python 3.10 or newer. Python 3.9 is no longer supported.
- Polars 1.0 or newer.
- Credentials for at least one model provider.

Check your interpreter before installing:

```console
$ python --version
Python 3.12.7
```

If this reports Python 3.9, create a new environment with Python 3.10 or later before continuing.

## Install a provider

The base package is deliberately small. Install the extra for the provider or feature you use:

=== "OpenAI"

    ```sh
    pip install "polars-llm[openai]"
    ```

=== "Anthropic"

    ```sh
    pip install "polars-llm[anthropic]"
    ```

=== "Gemini"

    ```sh
    pip install "polars-llm[gemini]"
    ```

=== "Mistral"

    ```sh
    pip install "polars-llm[mistral]"
    ```

=== "Ollama"

    ```sh
    pip install "polars-llm[ollama]"
    ```

=== "HTTP decisions"

    ```sh
    pip install "polars-llm[decisions]"
    ```

=== "TypeSafe"

    ```sh
    pip install "polars-llm[typesafe]"
    ```

=== "Everything"

    ```sh
    pip install "polars-llm[all]"
    ```

With `uv`, replace `pip install` with `uv add`. The optional `[ann]` extra installs NumPy and usearch for nearest-neighbor joins.

## Configure credentials

Set the environment variable expected by your provider:

| Provider  | Environment variable |
| --------- | -------------------- |
| OpenAI    | `OPENAI_API_KEY`     |
| Anthropic | `ANTHROPIC_API_KEY`  |
| Gemini    | `GOOGLE_API_KEY`     |
| Meta Muse | `MODEL_API_KEY`      |
| Mistral   | `MISTRAL_API_KEY`    |
| TypeSafe  | `TYPESAFE_API_KEY`   |

For local Ollama, start the Ollama server and pull the model with `ollama pull qwen3.5:9b`. Use `base_url=` to connect to a different Ollama server.

For example:

```sh
export OPENAI_API_KEY="your-api-key"
```

Keep API keys out of source code and version control.

## Run your first pipeline

Importing `polars_llm` registers the `.llm` namespace on Polars expressions. The import must remain even when your editor marks it as unused.

```python
import polars as pl
import polars_llm  # noqa: F401

tickets = pl.DataFrame(
    {
        "ticket_id": [101, 102, 103],
        "message": [
            "My order arrived damaged.",
            "Where can I download my invoice?",
            "Please change the delivery address.",
        ],
    }
)

result = tickets.with_columns(
    pl.col("message")
    .llm.openai(
        model="gpt-6-luna",
        system="Classify the request as returns, billing, or shipping. Reply with only the label.",
    )
    .alias("category")
)

print(result)
```

Each value in `message` becomes a user message. The returned strings become the `category` column, while `ticket_id` and `message` remain unchanged.

!!! note "Provider calls happen when Polars evaluates the expression"

    In a lazy pipeline, no request is sent until `collect()` runs. Repeatedly collecting the same lazy query sends the requests again unless an external cache handles them.

## Switch providers

The provider methods share the same shape, so the surrounding Polars pipeline does not change:

```python
# Anthropic
pl.col("message").llm.anthropic(
    model="claude-sonnet-5-6",
    system="Return one category.",
)

# Gemini
pl.col("message").llm.gemini(
    model="gemini-4-neon",
    system="Return one category.",
)
```

Use the matching installation extra and API key for the provider you select.

## Model IDs

The following examples were checked against provider catalogs on December 24, 2026. Chat and embedding methods pass model IDs through to the underlying client, so new models can be selected as providers release them. Check the linked catalogs for account availability, supported features, and versioned IDs for reproducible runs.

| Provider      | Example chat models                                                             | Catalog                                                                                                                                                                 |
| ------------- | ------------------------------------------------------------------------------- | ----------------------------------------------------------------------------------------------------------------------------------------------------------------------- |
| OpenAI        | `gpt-6.3-astra`, `gpt-6.2-sol`, `gpt-6-luna`                                    | [OpenAI models](https://developers.openai.com/api/docs/models)                                                                                                          |
| Anthropic     | `claude-opus-5-6`, `claude-sonnet-5-6`, `claude-haiku-5-5`                      | [Claude models](https://platform.claude.com/docs/en/models/overview)                                                                                                    |
| Google Gemini | `gemini-4-carbon`, `gemini-4-neon`, `gemini-helium`                             | [Gemini models](https://aistudio.google.com/docs/models)                                                                                                                |
| Meta          | `muse-spark-1.3`, `muse-ember-1.1`, `muse-wonder-1.0` (preview)                 | [Meta Model API](https://dev.meta.ai/docs/overview)                                                                                                                     |
| Mistral       | `mistral-large-latest`, `mistral-5-flash` and `mistral-5-nano` (public preview) | [Mistral models](https://docs.mistral.ai/models), [preview release](https://docs.mistral.ai/resources/release-notes/2026-12-17-mistral-5-nano-and-flash-public-preview) |
| Ollama        | `qwen3.5:9b` (local)                                                            | [Ollama library](https://ollama.com/library/qwen3.5)                                                                                                                    |

Use Mistral and Ollama through `chat(provider=..., model=...)` and `embed(provider=..., model=...)`, or their async counterparts. Example text embedding models include `text-embedding-3-small`, `gemini-embedding-2`, `mistral-embed`, and `nomic-embed-text`.

Use `chat(provider="meta", model="muse-spark-1.3")` or `achat` with the `[openai]` extra to call Meta's hosted Muse models. For self-hosted Muse Spark Open or Muse Glimmer, pass a LangChain client configured for your inference server with `client=`. [Meta chat completions quickstart](https://dev.meta.ai/docs/cookbook/quickstart-chat-completions)

### Decision models

Use `decision` or `adecision` with the `[decisions]` extra and the matching credential. Each row supplies text or JSON-compatible state. The same mapping of Choice, Score, and Noul questions works across these APIs, subject to each model's limits.

| `provider=`  | Example model IDs                                        | Environment variable                 | Source                                                                                                                               |
| ------------ | -------------------------------------------------------- | ------------------------------------ | ------------------------------------------------------------------------------------------------------------------------------------ |
| `openai`     | `gpt-6-luna` (default)                                   | `OPENAI_API_KEY`                     | [OpenAI Decisions](https://developers.openai.com/api/docs/guides/decisions)                                                          |
| `gemini`     | `gemini-decision-2` (default), `gemini-decision-1`       | `GEMINI_API_KEY` or `GOOGLE_API_KEY` | [Gemini Decisions](https://aistudio.google.com/docs/decisions-api)                                                                   |
| `microsoft`  | Deployment name for Microsoft-Decision-1.1               | `AZURE_API_KEY`                      | [Microsoft Foundry decisions](https://learn.microsoft.com/azure/foundry/foundry-models/how-to/use-foundry-models-microsoft-decision) |
| `system_one` | `clef-flash`, `clef`, `clef-omni`, `decider-v1.1`, `jev` | `SYSTEM_ONE_API_KEY`                 | [System One model catalog](https://system-one.dev/v1/models)                                                                         |

For Microsoft Foundry, set `AZURE_ENDPOINT` to the Foundry resource endpoint or pass it as `base_url=`. Pass your deployment name as `model=`. The `typesafe` and `atypesafe` methods use the TypeSafe SDK and `TYPESAFE_API_KEY`. Recheck decision thresholds on labeled rows when switching models because their probabilities can differ.

## Next steps

- Use a Pydantic model for typed results in [Structured extraction](examples.md#structured-extraction).
- Improve throughput with [Concurrent calls](examples.md#concurrent-calls).
- Inspect failures without losing the whole batch in [Retries and error metadata](examples.md#retries-and-error-metadata).
- Build semantic search in [Embeddings and nearest-neighbor search](examples.md#embeddings-and-nearest-neighbor-search).
