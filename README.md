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
| `force-rebuild`               | no       | `false`                 | If `true`, ignore tracked content hashes, wipe the collection, and re-embed everything from scratch. |

## Outputs

| Output            | Description                                                         |
| ----------------- | -------------------------------------------------------------------- |
| `chunk-count`      | Number of blocks + asset chunks embedded in this run.                |
| `changed-count`    | Number of pages/assets that were new or changed and got re-embedded. |
| `unchanged-count`  | Number of pages skipped because their content hash hadn't changed.  |
| `removed-count`    | Number of pages/assets deleted because they no longer exist in the graph. |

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

- **Incremental by default.** Each page/asset's content hash is tracked in a
  `logseq_sync_state` table in the same database. Only new/changed pages are
  parsed and re-embedded; unchanged pages are skipped entirely (no Ollama
  calls); pages/assets removed from the graph have their chunks deleted. A
  run that times out partway through still leaves completed pages recorded,
  so the next run picks up wherever it left off instead of starting over.
  Pass `force-rebuild: true` to wipe the collection and sync state and
  re-embed everything -- useful after changing the chunking logic itself.
- **Backlinks.** Every run builds the full `[[link]]` graph across all pages
  (cheap -- no embedding calls) and stores each page's `backlinks` (which
  other pages link to it) as chunk metadata, refreshed even on unchanged
  pages since another page's edit can change who links to you. Like the rest
  of the graph metadata, backlinks are metadata only -- not injected into the
  embedded text itself, to avoid polluting a chunk's vector with unrelated
  pages' content.
- Retrieval-time graph expansion (walking `[[links]]`/`backlinks` to pull in
  neighboring pages at query time) is intentionally **not** part of this
  action -- that's a concern for whatever app queries the resulting pgvector
  collection, not for the indexing pipeline.
