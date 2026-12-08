# logseq-pgvector-embeddings

A GitHub Action that turns a [Logseq](https://logseq.com) graph into a
block-aware, graph-structure-preserving vector index in PostgreSQL +
[pgvector](https://github.com/pgvector/pgvector).

It parses Logseq markdown pages into block-level chunks (keeping each
block's parent-outline chain, `[[links]]`, `#tags` and `((block-refs))` as
metadata rather than flattening everything), optionally parses PDF/DOCX
files from your `assets/` directory, embeds everything with an
[Ollama](https://ollama.com) model, and upserts the result into a pgvector
collection.

This action never reads your Logseq content itself -- it operates entirely
on whatever directories the *calling* workflow's checkout provides. Your
notes repo can stay private while this action stays public and reusable.

## Usage

In a workflow in your (private) notes repo:

```yaml
name: Build embeddings

on:
  push:
    branches: [main]
    paths:
      - "pages/**"
      - "assets/**"
  workflow_dispatch: {}

concurrency:
  group: build-embeddings
  cancel-in-progress: false

jobs:
  build:
    runs-on: self-hosted # needs network access to your pgvector database
    steps:
      - uses: actions/checkout@v4

      - uses: Tanchwa/logseq-pgvector-embeddings@main
        with:
          logseq-path: pages
          assets-path: assets
          pgvector-connection-string: ${{ secrets.PGVECTOR_CONNECTION_STRING }}
          collection-name: logseq_notes
```

Pin to a release tag (e.g. `@v1`) instead of `@main` once you've cut one,
so your private workflow doesn't silently pick up unreviewed changes.

## Inputs

| Input                        | Required | Default               | Description                                                                 |
| ----------------------------- | -------- | ---------------------- | ----------------------------------------------------------------------------|
| `logseq-path`                 | yes      | --                      | Path to the Logseq `pages/` directory in the calling repo's checkout.       |
| `assets-path`                 | no       | `""`                    | Path to the Logseq `assets/` directory. Omit to skip PDF/DOCX parsing.      |
| `pgvector-connection-string`  | yes      | --                      | `postgresql+psycopg://user:pass@host:5432/dbname`. Pass via a secret.       |
| `collection-name`             | no       | `logseq_notes`          | pgvector collection name.                                                   |
| `embed-model`                 | no       | `nomic-embed-text`      | Ollama embedding model.                                                     |
| `ollama-host`                 | no       | `http://localhost:11434` | Base URL of the Ollama server to embed against.                           |
| `manage-ollama`               | no       | `true`                  | Install Ollama + pull `embed-model` on the runner. Set `false` to use an already-running Ollama server at `ollama-host` instead. |
| `batch-size`                  | no       | `256`                   | Chunks per batched Ollama embed request / pgvector insert. Progress is logged after each batch. |

## Outputs

| Output        | Description                                             |
| ------------- | -------------------------------------------------------- |
| `chunk-count` | Number of blocks + asset chunks indexed in this run.      |

## Requirements

- A PostgreSQL database with the `vector` extension enabled
  (`CREATE EXTENSION IF NOT EXISTS vector;`). `PGVector.from_documents`
  creates the collection table on first run.
- Network access from the runner to that database. If it's on a private
  cluster, use a self-hosted runner with access to it (or join a VPN/tailnet
  as an earlier step in your calling workflow) rather than exposing it
  publicly.
- If `manage-ollama: true` (the default), the runner needs enough CPU/RAM to
  run the embedding model and enough disk to pull it each run (no model
  caching is done here, since self-hosted runner pods are often ephemeral).

## Design notes

- Each run does a full rebuild of the collection (`pre_delete_collection=True`).
  The collection is cleared at the start of the run, then chunks are embedded
  and inserted in batches of `batch-size`, so the collection is partially
  populated while a run is in progress. Simple, but means every chunk is
  re-embedded every time. Fine for small-to-
  medium graphs; if your graph grows large enough that this gets slow, fork
  or extend `build_embeddings.py` to diff changed pages and do incremental
  delete+reinsert instead.
- Retrieval-time graph expansion (walking `[[links]]` to pull in neighboring
  pages at query time) is intentionally **not** part of this action -- that's
  a concern for whatever app queries the resulting pgvector collection, not
  for the indexing pipeline.
