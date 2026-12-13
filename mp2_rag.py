"""MP2 · Mini-RAG — Starter Template
====================================

You'll build a complete RAG pipeline over the Sherlock Holmes corpus in this
file. Fill in every TODO. The reference solution is ~250 lines, but yours can
be shorter or longer — what matters is that it works end-to-end.

Pipeline you're building:
    corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                                  ↓
                              question  →  retrieve  →  answer + citations

Run sequence (once you've filled in the TODOs):
    pip install -r requirements.txt
    source .env                 # exports your OpenAI + Qdrant credentials
    python mp2_rag.py ingest    # builds the collection (run once)
    python mp2_rag.py ask       # interactive Q&A loop
    python mp2_rag.py validate  # runs against data/predefined_questions.jsonl

Tip: get the CORE pipeline working FIRST (Steps 1-7 below), THEN come back to
polish and add your 3 questions. Don't try to perfect each step before moving
on — you'll learn more from a rough end-to-end loop than a polished half.
"""
from __future__ import annotations

import json
import os
import re
import sys
import time
import uuid
from pathlib import Path
from typing import Any

from dotenv import load_dotenv    # read .env from inside the script
load_dotenv(override=True)        # .env values WIN over Vocareum's pre-set OPENAI_API_KEY / OPENAI_BASE_URL

from openai import OpenAI
from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams

# ─── Configuration ──────────────────────────────────────────────────────

CORPUS_DIR        = Path(__file__).parent / "corpus"
DATA_DIR          = Path(__file__).parent / "data"
COLLECTION_NAME   = "mp2_sherlock"
EMBEDDING_MODEL   = "text-embedding-3-small"
EMBEDDING_DIM     = 1536
CHAT_MODEL        = "gpt-4o-mini"
TARGET_CHUNK_SIZE = 500   # characters
CHUNK_OVERLAP     = 80    # characters
HEADER_MAX_LEN    = 60                                # lines shorter than this, with no end punctuation, are section headings
SENTENCE_END      = re.compile(r"(?<=[.!?])\s+")      # split point after . ! or ? followed by whitespace
openai = OpenAI()
qdrant = QdrantClient(
    url=os.environ["QDRANT_URL"],
    api_key=os.environ.get("QDRANT_API_KEY"),
)

EMBED_WITH_HEADER = False     # True: embed "title — section" + text (W8 header context); False: text only (original Brief version)

# ─── Step 1: Load the corpus ────────────────────────────────────────────

def load_corpus(corpus_dir: Path) -> list[dict[str, Any]]:
    """Read every .txt file in the corpus directory.

    Returns a list of dicts, each with: source (filename), title (first line),
    and text (full content).

    """
    docs: list[dict[str, Any]] = []                                   # one dict per story
    for path in sorted(corpus_dir.glob("*.txt")):                     # every .txt file, in fixed 01..05 order
        text = path.read_text(encoding="utf-8")                       # whole file as one string
        title = next(line.strip() for line in text.splitlines() if line.strip())   # first non-empty line
        docs.append({"source": path.name, "title": title, "text": text})           # file name, title, full text
    return docs


# ─── Step 2: Chunk each document ────────────────────────────────────────

def _is_header(line: str) -> bool:
    """Return True if a line looks like a section heading: short, no closing punctuation."""
    text = line.strip()
    return 0 < len(text) < HEADER_MAX_LEN and not text.endswith((".", "!", "?", ":", ",", '"', "'", "”", "’"))


def _split_sections(doc: dict[str, Any]) -> list[tuple[str, list[str]]]:
    """Walk the story line by line and group its paragraphs under their section heading."""
    sections: list[tuple[str, list[str]]] = []
    section, paragraphs, para_lines = "Opening", [], []         # text before the first heading goes to "Opening"

    def flush_paragraph() -> None:
        if para_lines:                                          # a blank line ends the current paragraph
            paragraphs.append(" ".join(para_lines))
            para_lines.clear()

    for line in doc["text"].splitlines():
        stripped = line.strip()
        if not stripped:                                        # blank line: paragraph boundary
            flush_paragraph()
        elif stripped == doc["title"] and not sections and not paragraphs:
            continue                                            # skip the title line at the top (already in doc["title"])
        elif not para_lines and _is_header(stripped):           # a heading starts a new section
            if paragraphs:
                sections.append((section, paragraphs))
            section, paragraphs = stripped, []
        else:
            para_lines.append(stripped)                         # ordinary text line
    flush_paragraph()
    if paragraphs:
        sections.append((section, paragraphs))
    return sections


def _pieces(paragraphs: list[str]) -> list[str]:
    """Keep paragraphs whole when they fit; split longer ones into groups of whole sentences."""
    pieces: list[str] = []
    for para in paragraphs:
        if len(para) <= TARGET_CHUNK_SIZE:
            pieces.append(para)
            continue
        group = ""
        for sentence in SENTENCE_END.split(para):              # never cut inside a sentence
            if group and len(group) + 1 + len(sentence) > TARGET_CHUNK_SIZE:
                pieces.append(group)
                group = sentence
            else:
                group = f"{group} {sentence}".strip()
        if group:
            pieces.append(group)
    return pieces


def _overlap_tail(text: str) -> str:
    """Return the last CHUNK_OVERLAP characters, starting at a word boundary."""
    tail = text[-CHUNK_OVERLAP:]
    return tail[tail.find(" ") + 1:] if " " in tail else tail


def chunk_document(doc: dict[str, Any]) -> list[dict[str, Any]]:
    """Split a story into section-aware chunks of about TARGET_CHUNK_SIZE characters.

    Chunks never cross a section heading; paragraphs stay whole where possible;
    each chunk after the first in a section starts with an overlap from the previous one.
    Each chunk dict has: source, title, section, chunk_index, text.
    """
    chunks: list[dict[str, Any]] = []
    for section, paragraphs in _split_sections(doc):
        current = ""
        for piece in _pieces(paragraphs):
            candidate = f"{current}\n\n{piece}" if current else piece
            if not current or len(candidate) <= TARGET_CHUNK_SIZE:
                current = candidate                             # piece still fits: keep packing
            else:
                chunks.append({"section": section, "text": current})        # chunk full: save it
                current = f"{_overlap_tail(current)}\n\n{piece}"            # next chunk starts with the overlap
        if current:
            chunks.append({"section": section, "text": current})            # last chunk of the section
    return [
        {"source": doc["source"], "title": doc["title"], "section": c["section"], "chunk_index": i, "text": c["text"]}
        for i, c in enumerate(chunks)
    ]
    
# ─── Step 3: Embed text ─────────────────────────────────────────────────

def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch-embed a list of texts using OpenAI's embedding model.

    Returns a list of 1536-dim float vectors (same order as inputs).
    """
    resp = openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)   # one API call for the whole list
    return [item.embedding for item in resp.data]                        # vectors, in the same order as texts


# ─── Step 4: Set up the Qdrant collection ───────────────────────────────

def setup_collection() -> None:
    """Create (or recreate) the Qdrant collection.

    Drops any existing collection with the same name, then creates an empty one
    for EMBEDDING_DIM-dimensional vectors compared by cosine similarity.
    """
    if qdrant.collection_exists(COLLECTION_NAME):                 # an old copy from a previous ingest?
        qdrant.delete_collection(COLLECTION_NAME)                 # drop it, so re-running ingest never duplicates points
    qdrant.create_collection(
        collection_name=COLLECTION_NAME,
        vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),   # 1536 numbers per point, compared by cosine
    )

# ─── Step 5: Ingest chunks into Qdrant ──────────────────────────────────

def ingest_chunks(chunks: list[dict[str, Any]]) -> None:
    """Embed every chunk and upsert it into Qdrant.

    If EMBED_WITH_HEADER is True, each chunk is embedded together with its story
    title and section heading, so a heading such as "The Identity of the Assistant"
    counts towards retrieval. The stored payload text is always the plain chunk text.
    Each point gets a random UUID, the vector, and the full chunk dict as its payload.
    """
    texts = [
        f"{c['title']} — {c['section']}\n{c['text']}" if EMBED_WITH_HEADER else c["text"]   # what gets embedded for each chunk
        for c in chunks
    ]
    vectors = embed_texts(texts)                                                           # all chunks embedded in one API call
    points = [
        PointStruct(id=str(uuid.uuid4()), vector=vector, payload=chunk)                    # one point = id + vector + metadata
        for chunk, vector in zip(chunks, vectors)                                          # zip pairs chunk i with vector i
    ]
    qdrant.upsert(collection_name=COLLECTION_NAME, points=points)                          # send all points to Qdrant in one request

# ─── Step 6: Retrieve ───────────────────────────────────────────────────

def retrieve(query: str, k: int = 3) -> list[dict[str, Any]]:
    """Retrieve the top-k chunks most similar to the query.

    Returns the chunk payload dicts, each with an added 'score' (cosine similarity).
    """
    query_vector = embed_texts([query])[0]                                             # embed the question exactly like the chunks
    hits = qdrant.query_points(COLLECTION_NAME, query=query_vector, limit=k).points    # k nearest points by cosine
    return [{**hit.payload, "score": hit.score} for hit in hits]                      # chunk fields + similarity score

# ─── Step 7: Generate the answer ────────────────────────────────────────

SYSTEM_PROMPT = """You are a helpful assistant answering questions about a small
collection of Sherlock Holmes stories. You will be given the user's question and
several relevant excerpts. Use ONLY the provided excerpts to answer. If the
excerpts don't contain the answer, say so plainly. Cite the source (story title
+ section) in your answer.

Strict rules:
- You may already know these stories. Ignore that knowledge completely; every fact in your answer must appear in the excerpts.
- If only part of the question is answered by the excerpts, answer that part and say exactly which part the excerpts do not cover.
- Never write phrases like "it is known that" or "from the broader context"."""

def answer(question: str, k: int = 3) -> dict[str, Any]:
    """End-to-end: retrieve, format context, call the LLM, return the result.

    Returns a dict with: question, answer, citations (the retrieved chunk dicts), latency_ms.
    """
    started = time.perf_counter()                                                     # start the stopwatch
    chunks = retrieve(question, k=k)                                                  # top-k excerpts
    context = "\n\n".join(f"[Source: {c['title']} — {c['section']}]\n{c['text']}" for c in chunks)   # labelled excerpts
    response = openai.chat.completions.create(
        model=CHAT_MODEL,
        temperature=0,                                                                # same context → same answer
        messages=[
            {"role": "system", "content": SYSTEM_PROMPT},                             # trusted rules (unchanged starter prompt)
            {"role": "user", "content": f"<retrieved_context>\n{context}\n</retrieved_context>\n\nQuestion: {question}"},   # data + question
        ],
    )
    return {
        "question": question,
        "answer": response.choices[0].message.content,                                # the model's reply text
        "citations": chunks,                                                          # validate reads c["source"]; ask prints title and section
        "latency_ms": round((time.perf_counter() - started) * 1000),                  # retrieval + LLM time in milliseconds
    }

# ─── Validation harness (provided — do not modify) ──────────────────────

def validate_against(jsonl_path: Path) -> None:
    questions = [json.loads(line) for line in jsonl_path.read_text().splitlines() if line.strip()]
    print(f"\n  Validating {len(questions)} questions from {jsonl_path.name}…\n")

    hits = 0
    for q in questions:
        result = answer(q["question"], k=3)
        cited_sources = {cit["source"] for cit in result["citations"]}
        source_hit = q["expected_source"] in cited_sources

        ans_lower = result["answer"].lower()
        facts_hit = sum(1 for fact in q.get("expected_facts", []) if fact.lower() in ans_lower)
        facts_total = len(q.get("expected_facts", []))

        verdict = "✓" if source_hit else "✗"
        print(f"  {verdict} {q['id']}")
        print(f"      Q: {q['question']}")
        print(f"      Cited: {', '.join(cited_sources)}")
        print(f"      Expected: {q['expected_source']}")
        print(f"      Facts matched: {facts_hit}/{facts_total}")
        print(f"      Latency: {result.get('latency_ms', '?')}ms")
        print()
        if source_hit:
            hits += 1

    print(f"  Source-match: {hits}/{len(questions)}")


# ─── CLI (provided — do not modify) ─────────────────────────────────────

def cmd_ingest() -> None:
    print("→ Loading corpus…")
    docs = load_corpus(CORPUS_DIR)
    print(f"  {len(docs)} documents loaded")

    print("→ Chunking…")
    all_chunks: list[dict[str, Any]] = []
    for doc in docs:
        chunks = chunk_document(doc)
        all_chunks.extend(chunks)
        print(f"  {doc['source']}: {len(chunks)} chunks")

    print(f"→ Total chunks: {len(all_chunks)}")
    print("→ Setting up Qdrant collection…")
    setup_collection()

    print("→ Ingesting…")
    ingest_chunks(all_chunks)
    print("\n✓ Done. Try: python mp2_rag.py ask")


def cmd_ask() -> None:
    print("Mini-RAG over the Sherlock Holmes corpus.")
    print("Type your question. Empty line or Ctrl-C to exit.\n")
    while True:
        try:
            q = input("? ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            return
        if not q:
            return
        result = answer(q, k=3)
        print(f"\n{result['answer']}\n")
        print("  Sources:")
        for c in result["citations"]:
            print(f"    - {c['title']} — {c['section']}")
        print(f"  Latency: {result.get('latency_ms', '?')}ms\n")


def cmd_validate() -> None:
    validate_against(DATA_DIR / "predefined_questions.jsonl")
    learner_path = DATA_DIR / "learner_questions.jsonl"
    if learner_path.exists():
        first = json.loads(learner_path.read_text().splitlines()[0])
        if not first["question"].startswith("Replace this"):
            validate_against(learner_path)


def main() -> None:
    if len(sys.argv) < 2:
        print(__doc__)
        sys.exit(0)
    cmd = sys.argv[1]
    if cmd == "ingest":   cmd_ingest()
    elif cmd == "ask":    cmd_ask()
    elif cmd == "validate": cmd_validate()
    else:
        print(f"Unknown command: {cmd}\n")
        print(__doc__)
        sys.exit(1)


if __name__ == "__main__":
    main()
