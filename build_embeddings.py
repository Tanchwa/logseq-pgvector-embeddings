"""
Build block-aware embeddings from a Logseq graph and store them in PostgreSQL + pgvector.

Parses Logseq markdown pages into block-level chunks (preserving parent-block
hierarchy, [[links]], #tags and ((block-refs)) as metadata), optionally parses
PDF/DOCX assets alongside them, embeds everything with an Ollama model, and
upserts the result into a pgvector-backed collection.

Incremental by default: each page/asset's content hash is tracked in a small
`logseq_sync_state` table in the same database. Only new/changed pages are
re-embedded; unchanged pages are skipped entirely; pages/assets removed from
the graph have their chunks deleted. A page's `backlinks` metadata (which
other pages link to it) is computed from a full link graph every run and
refreshed even on unchanged pages, since that's cheap (no embedding calls)
and can change even when the page's own text didn't.

This script never reads anything outside the paths it's given -- it has no
knowledge of any particular Logseq graph's content. It's invoked by action.yml
with paths pointing at whatever repo checked it out, so the graph's content
stays wherever that repo lives.

Configuration is via environment variables (set by action.yml from its inputs):
  LOGSEQ_PATH                  path to the Logseq pages/ directory (required)
  ASSETS_PATH                  path to the Logseq assets/ directory (optional)
  PGVECTOR_CONNECTION_STRING   required; e.g. postgresql+psycopg://user:pass@host:5432/dbname
  PGVECTOR_COLLECTION_NAME     default: "logseq_notes"
  OLLAMA_EMBED_MODEL           default: "nomic-embed-text"
  OLLAMA_HOST                  default: "http://localhost:11434"
  EMBED_BATCH_SIZE             default: 256 (chunks per embed + insert batch)
  FORCE_REBUILD                default: "false" -- if "true", wipes the collection
                                and sync state and re-embeds everything from scratch
"""

import hashlib
import json
import os
import re
import sys
import time
from collections import Counter
from pathlib import Path

import psycopg
from langchain_postgres import PGVector
from langchain_ollama.embeddings import OllamaEmbeddings
from langchain_community.document_loaders import PyPDFLoader, Docx2txtLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_core.documents import Document

LOGSEQ_PATH = os.environ.get("LOGSEQ_PATH")
ASSETS_PATH = os.environ.get("ASSETS_PATH")
COLLECTION_NAME = os.environ.get("PGVECTOR_COLLECTION_NAME", "logseq_notes")
CONNECTION_STRING = os.environ.get("PGVECTOR_CONNECTION_STRING")
EMBED_MODEL = os.environ.get("OLLAMA_EMBED_MODEL", "nomic-embed-text")
OLLAMA_HOST = os.environ.get("OLLAMA_HOST", "http://localhost:11434")
BATCH_SIZE = int(os.environ.get("EMBED_BATCH_SIZE") or 256)
FORCE_REBUILD = (os.environ.get("FORCE_REBUILD") or "false").strip().lower() == "true"
GITHUB_OUTPUT = os.environ.get("GITHUB_OUTPUT")

ASSET_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
BLOCK_REF_RE = re.compile(r"\(\(([a-f0-9-]{36})\)\)")
TAG_RE = re.compile(r"(?<!\[)#([\w/-]+)")


def raw_dsn(connection_string):
    """psycopg.connect() doesn't understand the '+psycopg' SQLAlchemy dialect suffix."""
    return re.sub(r"^postgresql\+\w+://", "postgresql://", connection_string)


def sha256_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_file(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_blocks(text, page_name, backlinks):
    """Split a Logseq page into block-level Documents, each carrying its parent chain."""
    lines = text.splitlines()
    docs = []
    stack = []  # (indent_level, content_snippet)

    page_links = LINK_RE.findall(text)
    page_tags = TAG_RE.findall(text)
    page_block_refs = BLOCK_REF_RE.findall(text)
    backlinks_str = ",".join(sorted(backlinks))

    for line in lines:
        stripped = line.lstrip()
        if not stripped.startswith("- "):
            continue
        indent = len(line) - len(stripped)
        content = stripped[2:].strip()
        if not content:
            continue

        while stack and stack[-1][0] >= indent:
            stack.pop()

        parent_chain = " > ".join(s[1][:80] for s in stack) if stack else ""
        stack.append((indent, content))

        block_links = LINK_RE.findall(content)
        block_tags = TAG_RE.findall(content)

        embed_text = f"[{page_name}]"
        if parent_chain:
            embed_text += f" [{parent_chain}]"
        embed_text += f"\n{content}"

        docs.append(
            Document(
                page_content=embed_text,
                metadata={
                    "page": page_name,
                    "parent_context": parent_chain,
                    "block_links": ",".join(block_links),
                    "page_links": ",".join(page_links),
                    "page_block_refs": ",".join(page_block_refs),
                    "tags": ",".join(set(page_tags + block_tags)),
                    "backlinks": backlinks_str,
                },
            )
        )

    return docs


def parse_asset_pdf(pdf_path):
    """Chunk a PDF asset into Documents, one chunk per piece of extracted text."""
    try:
        pages = PyPDFLoader(str(pdf_path)).load()
    except Exception as e:
        print(f"  Skipping {pdf_path.name}: {e}")
        return []
    docs = []
    asset_name = pdf_path.stem
    for page_doc in pages:
        for chunk in ASSET_SPLITTER.split_text(page_doc.page_content):
            docs.append(
                Document(
                    page_content=f"[Asset: {asset_name}] [p{page_doc.metadata.get('page', '?')}]\n{chunk}",
                    metadata={
                        "page": asset_name,
                        "source_type": "asset",
                        "file_type": "pdf",
                        "asset_page": str(page_doc.metadata.get("page", "")),
                    },
                )
            )
    return docs


def parse_asset_docx(docx_path):
    """Chunk a DOCX asset into Documents."""
    try:
        raw_docs = Docx2txtLoader(str(docx_path)).load()
    except Exception as e:
        print(f"  Skipping {docx_path.name}: {e}")
        return []
    asset_name = docx_path.stem
    docs = []
    for raw in raw_docs:
        for chunk in ASSET_SPLITTER.split_text(raw.page_content):
            docs.append(
                Document(
                    page_content=f"[Asset: {asset_name}]\n{chunk}",
                    metadata={
                        "page": asset_name,
                        "source_type": "asset",
                        "file_type": "docx",
                    },
                )
            )
    return docs


def ensure_sync_table(cur):
    cur.execute(
        """
        CREATE TABLE IF NOT EXISTS logseq_sync_state (
            collection_name TEXT NOT NULL,
            key TEXT NOT NULL,
            kind TEXT NOT NULL,
            content_hash TEXT NOT NULL,
            updated_at TIMESTAMPTZ NOT NULL DEFAULT now(),
            PRIMARY KEY (collection_name, key)
        )
        """
    )


def get_collection_uuid(cur, collection_name):
    cur.execute("SELECT uuid FROM langchain_pg_collection WHERE name = %s", (collection_name,))
    row = cur.fetchone()
    return row[0] if row else None


def delete_chunks(cur, collection_uuid, key):
    cur.execute(
        "DELETE FROM langchain_pg_embedding WHERE collection_id = %s AND cmetadata->>'page' = %s",
        (collection_uuid, key),
    )


def update_backlinks(cur, collection_uuid, key, backlinks):
    cur.execute(
        """
        UPDATE langchain_pg_embedding
        SET cmetadata = jsonb_set(cmetadata, '{backlinks}', %s::jsonb, true)
        WHERE collection_id = %s AND cmetadata->>'page' = %s
        """,
        (json.dumps(",".join(sorted(backlinks))), collection_uuid, key),
    )


def build_index():
    if not LOGSEQ_PATH:
        print("ERROR: LOGSEQ_PATH is not set.", file=sys.stderr)
        sys.exit(1)
    if not CONNECTION_STRING:
        print("ERROR: PGVECTOR_CONNECTION_STRING is not set.", file=sys.stderr)
        sys.exit(1)

    logseq_path = Path(LOGSEQ_PATH)
    if not logseq_path.exists():
        print(f"ERROR: LOGSEQ_PATH '{logseq_path}' does not exist.", file=sys.stderr)
        sys.exit(1)

    # ---- Read every page once: text, content hash, and outgoing [[links]] ----
    page_texts = {}
    page_hashes = {}
    forward_links = {}
    for md_file in sorted(logseq_path.glob("**/*.md")):
        text = md_file.read_text(encoding="utf-8")
        page_name = md_file.stem
        page_texts[page_name] = text
        page_hashes[page_name] = sha256_text(text)
        forward_links[page_name] = set(LINK_RE.findall(text))

    # Invert the link graph: backlinks_map[page] = {pages that link to it}
    backlinks_map = {page: set() for page in page_texts}
    for src_page, links in forward_links.items():
        for target in links:
            if target in backlinks_map:
                backlinks_map[target].add(src_page)

    # ---- Hash asset files (no backlinks tracking for these) ----
    asset_files = {}
    asset_hashes = {}
    if ASSETS_PATH:
        assets_path = Path(ASSETS_PATH)
        if assets_path.exists():
            for f in sorted(assets_path.glob("**/*.pdf")) + sorted(assets_path.glob("**/*.docx")):
                asset_files[f.stem] = f
                asset_hashes[f.stem] = sha256_file(f)
            print(f"Found {len(asset_files)} PDF/DOCX assets.")

    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)

    # PGVector creates the tables (and the collection row) on first use.
    store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION_STRING,
        use_jsonb=True,
        pre_delete_collection=FORCE_REBUILD,
    )

    dsn = raw_dsn(CONNECTION_STRING)
    changed_pages = []
    changed_assets = []
    unchanged_pages = []
    removed_keys = set()

    with psycopg.connect(dsn, autocommit=True) as conn:
        with conn.cursor() as cur:
            ensure_sync_table(cur)

            if FORCE_REBUILD:
                print("FORCE_REBUILD=true -- wiping collection and sync state, re-embedding everything.")
                cur.execute("DELETE FROM logseq_sync_state WHERE collection_name = %s", (COLLECTION_NAME,))
                existing = {}
            else:
                cur.execute(
                    "SELECT key, content_hash FROM logseq_sync_state WHERE collection_name = %s",
                    (COLLECTION_NAME,),
                )
                existing = dict(cur.fetchall())

            current_keys = set(page_hashes) | set(asset_hashes)
            removed_keys = set(existing) - current_keys
            changed_pages = [p for p in page_hashes if existing.get(p) != page_hashes[p]]
            changed_assets = [a for a in asset_hashes if existing.get(a) != asset_hashes[a]]
            unchanged_pages = [p for p in page_hashes if p not in set(changed_pages)]

            print(
                f"{len(page_hashes)} pages: {len(changed_pages)} new/changed, "
                f"{len(unchanged_pages)} unchanged."
            )
            if asset_hashes:
                print(f"{len(asset_hashes)} assets: {len(changed_assets)} new/changed.")
            if removed_keys:
                print(f"{len(removed_keys)} removed, will delete: {sorted(removed_keys)}")

            collection_uuid = get_collection_uuid(cur, COLLECTION_NAME)
            if collection_uuid:
                for key in [*changed_pages, *changed_assets, *sorted(removed_keys)]:
                    delete_chunks(cur, collection_uuid, key)
                # Backlinks can change even for pages whose own text didn't --
                # refresh that metadata field without re-embedding.
                for page in unchanged_pages:
                    update_backlinks(cur, collection_uuid, page, backlinks_map[page])

            if removed_keys:
                cur.execute(
                    "DELETE FROM logseq_sync_state WHERE collection_name = %s AND key = ANY(%s)",
                    (COLLECTION_NAME, list(removed_keys)),
                )

    # ---- Build Documents only for what actually needs (re-)embedding ----
    all_docs = []
    for page in changed_pages:
        all_docs.extend(parse_blocks(page_texts[page], page, backlinks_map[page]))
    for asset_key in changed_assets:
        f = asset_files[asset_key]
        if f.suffix.lower() == ".pdf":
            all_docs.extend(parse_asset_pdf(f))
        else:
            all_docs.extend(parse_asset_docx(f))

    # A page's hash must only be recorded once ALL of its chunks have landed in
    # the database -- otherwise a run that times out partway leaves pages that
    # were actually finished still marked "changed" next time, or (worse) marks
    # a page done before its last batch actually committed. Batches can mix
    # chunks from several pages, so track per-page completion as batches land.
    doc_counts = Counter(d.metadata["page"] for d in all_docs)
    seen_counts = Counter()
    recorded_keys = set()

    def hash_row(key):
        if key in page_hashes:
            return (COLLECTION_NAME, key, "page", page_hashes[key])
        return (COLLECTION_NAME, key, "asset", asset_hashes[key])

    def record_hashes(conn, keys):
        if not keys:
            return
        with conn.cursor() as cur:
            cur.executemany(
                """
                INSERT INTO logseq_sync_state (collection_name, key, kind, content_hash, updated_at)
                VALUES (%s, %s, %s, %s, now())
                ON CONFLICT (collection_name, key)
                DO UPDATE SET kind = EXCLUDED.kind, content_hash = EXCLUDED.content_hash, updated_at = now()
                """,
                [hash_row(k) for k in keys],
            )

    total = len(all_docs)
    if total == 0:
        print("Nothing new or changed -- collection is already up to date.")
    else:
        print(
            f"Embedding {total} blocks + asset chunks using '{EMBED_MODEL}' @ {OLLAMA_HOST} "
            f"in batches of {BATCH_SIZE}..."
        )
        with psycopg.connect(dsn, autocommit=True) as conn:
            # Changed pages/assets that produced zero chunks (e.g. an empty
            # page) will never appear in a batch below -- record them now so
            # they don't look "changed" forever.
            record_hashes(conn, [k for k in [*changed_pages, *changed_assets] if doc_counts.get(k, 0) == 0])

            start = time.monotonic()
            done = 0
            for i in range(0, total, BATCH_SIZE):
                batch = all_docs[i : i + BATCH_SIZE]
                store.add_documents(batch)
                done += len(batch)

                newly_complete = []
                for doc in batch:
                    key = doc.metadata["page"]
                    seen_counts[key] += 1
                    if key not in recorded_keys and seen_counts[key] == doc_counts[key]:
                        recorded_keys.add(key)
                        newly_complete.append(key)
                record_hashes(conn, newly_complete)

                elapsed = time.monotonic() - start
                rate = done / elapsed if elapsed else 0.0
                eta = (total - done) / rate if rate else 0.0
                print(
                    f"  {done}/{total} ({done / total:.0%}) | {rate:.1f} chunks/s | "
                    f"elapsed {elapsed / 60:.1f}m | eta {eta / 60:.1f}m",
                    flush=True,
                )

    print(
        f"Done. Embedded {total} chunks across {len(changed_pages) + len(changed_assets)} "
        f"new/changed pages+assets; skipped {len(unchanged_pages)} unchanged; "
        f"removed {len(removed_keys)} stale."
    )

    if GITHUB_OUTPUT:
        with open(GITHUB_OUTPUT, "a", encoding="utf-8") as f:
            f.write(f"chunk-count={total}\n")
            f.write(f"changed-count={len(changed_pages) + len(changed_assets)}\n")
            f.write(f"unchanged-count={len(unchanged_pages)}\n")
            f.write(f"removed-count={len(removed_keys)}\n")


if __name__ == "__main__":
    build_index()
