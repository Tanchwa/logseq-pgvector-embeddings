"""
Build block-aware embeddings from a Logseq graph and store them in PostgreSQL + pgvector.

Parses Logseq markdown pages into block-level chunks (preserving parent-block
hierarchy, [[links]], #tags and ((block-refs)) as metadata), optionally parses
PDF/DOCX assets alongside them, embeds everything with an Ollama model, and
upserts the result into a pgvector-backed collection.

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
"""

import os
import re
import sys
import time
from pathlib import Path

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
GITHUB_OUTPUT = os.environ.get("GITHUB_OUTPUT")

ASSET_SPLITTER = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=150)

LINK_RE = re.compile(r"\[\[([^\]]+)\]\]")
BLOCK_REF_RE = re.compile(r"\(\(([a-f0-9-]{36})\)\)")
TAG_RE = re.compile(r"(?<!\[)#([\w/-]+)")


def parse_blocks(text, page_name):
    """Split a Logseq page into block-level Documents, each carrying its parent chain."""
    lines = text.splitlines()
    docs = []
    stack = []  # (indent_level, content_snippet)

    page_links = LINK_RE.findall(text)
    page_tags = TAG_RE.findall(text)
    page_block_refs = BLOCK_REF_RE.findall(text)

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

    all_docs = []
    for md_file in logseq_path.glob("**/*.md"):
        text = md_file.read_text(encoding="utf-8")
        all_docs.extend(parse_blocks(text, md_file.stem))

    if ASSETS_PATH:
        assets_path = Path(ASSETS_PATH)
        if assets_path.exists():
            pdf_files = list(assets_path.glob("**/*.pdf"))
            docx_files = list(assets_path.glob("**/*.docx"))
            print(f"Parsing {len(pdf_files)} PDFs and {len(docx_files)} DOCX files from assets...")
            for f in pdf_files:
                all_docs.extend(parse_asset_pdf(f))
            for f in docx_files:
                all_docs.extend(parse_asset_docx(f))

    total = len(all_docs)
    print(
        f"Embedding {total} blocks + asset chunks using '{EMBED_MODEL}' @ {OLLAMA_HOST} "
        f"in batches of {BATCH_SIZE}..."
    )
    # langchain_ollama's OllamaEmbeddings sends each embed_documents() call as a
    # single batched /api/embed request, so one batch = one round-trip to Ollama.
    embeddings = OllamaEmbeddings(model=EMBED_MODEL, base_url=OLLAMA_HOST)

    # PGVector creates the table on first run; use_jsonb=True stores metadata as JSONB.
    # pre_delete_collection=True wipes the collection here, up front, for a full rebuild.
    store = PGVector(
        embeddings=embeddings,
        collection_name=COLLECTION_NAME,
        connection=CONNECTION_STRING,
        use_jsonb=True,
        pre_delete_collection=True,
    )

    # Embed + insert batch by batch so progress is visible in the job log and
    # work already done lands in the database even if the job dies partway.
    start = time.monotonic()
    done = 0
    for i in range(0, total, BATCH_SIZE):
        batch = all_docs[i : i + BATCH_SIZE]
        store.add_documents(batch)
        done += len(batch)
        elapsed = time.monotonic() - start
        rate = done / elapsed if elapsed else 0.0
        eta = (total - done) / rate if rate else 0.0
        print(
            f"  {done}/{total} ({done / total:.0%}) | {rate:.1f} chunks/s | "
            f"elapsed {elapsed / 60:.1f}m | eta {eta / 60:.1f}m",
            flush=True,
        )

    print(f"Done. Indexed {total} chunks into collection '{COLLECTION_NAME}'.")

    if GITHUB_OUTPUT:
        with open(GITHUB_OUTPUT, "a", encoding="utf-8") as f:
            f.write(f"chunk-count={len(all_docs)}\n")


if __name__ == "__main__":
    build_index()
