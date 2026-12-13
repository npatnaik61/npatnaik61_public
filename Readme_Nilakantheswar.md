# Readme_Nilakantheswar — My MP2 Implementation Guide

**Purpose:** I implement MP2 myself. This file is my step-by-step guide. For every command and code line it gives the
concept, a one-line comment, and the output I should expect to see.
**Where I run it:** the **Vocareum lab terminal (Linux)**, folder `~/learner/mp2-mini-rag-v2` (`~` = `/voc/work`).
Linux uses `.venv/bin/activate`. If I ever run it on my Windows PC in Git Bash instead, the only change is `.venv/Scripts/activate`.

| Part | What | Repository |
|---|---|---|
| **Part 1** | MP2 exactly as `MP2_Brief.md` asks, on the Sherlock corpus | `mp2-mini-rag/` (graded, submitted) |
| **Part 2** | My personal second project: same commands, my own corpus, the course `ragkit` folder layout | separate repository (not submitted) |

---

## Quick answers to my questions

**Where is `mp2-mini-rag/`?** It does not exist yet. It is the *name I chose* for the MP2 repository folder. I create it
on my PC (for example inside `Weekly notebooks & pdfs/`) in Step 0 below, and later as a GitHub repository with the
same name. The plan document `README.md` is also saved in this Claude Project under `mp2-mini-rag/README.md`.

**Where is the path of my own corpus written?** Nowhere yet. In the earlier plan it was a config key
(`corpus.dir = corpus/aimpa` in `configs/base.yaml`). **Decision now:** my corpus moves to the separate **Part 2**
project, at `data/raw/aimpa/`, and its path is written in Part 2's `configs/base.yaml` (see §2.3). The graded MP2
repository keeps only the Sherlock corpus, exactly as the Brief expects.

**Do I make a separate project for my corpus?** Yes. Three reasons:
1. The README of the MP2 bundle says MP2 is *"deliberately separate"* so it stays a clean portfolio artefact.
2. The grader runs the Sherlock version; extra corpora in the graded repo add risk and no marks.
3. Part 2 can grow into MP3 / capstone work without touching the submitted code.

**What is `.jsonl`?** See [Appendix A](#appendix-a--what-is-jsonl).

**Docker first, then Qdrant Cloud?** Yes, possible. See [§1.10](#110-optional-run-qdrant-in-docker-first-then-move-to-qdrant-cloud).

---

# Part 1: MP2_Brief.md

## 1.0 The big picture: `chunks → embeddings → Qdrant`

```text
corpus/*.txt  →  chunks  →  embeddings  →  Qdrant
                                              ↓
                          question  →  retrieve  →  answer + citations
```

| Stage | What happens | EE analogy |
|---|---|---|
| **corpus/*.txt** | 5 story files, ~3–5 KB each | The raw recorded signal |
| **chunks** | Each story is cut into pieces of ~500 characters, with ~80 characters overlap | Framing a long signal into short **windows with overlap**, as in an STFT (Short-Time Fourier Transform). The overlap stops an event at a window edge from being lost. Here an "event" is a sentence that holds the answer |
| **embeddings** | Each chunk becomes a list of **1,536 numbers** from `text-embedding-3-small`. Similar meaning gives nearby vectors | Turning each frame into a **spectral fingerprint**. Two recordings of the same note have similar spectra even if the samples differ; two sentences with the same meaning have similar embeddings even with different words |
| **Qdrant** | Stores every vector with its **payload** (source, title, section, text) and indexes them (HNSW graph) for fast nearest-neighbour search | A database of fingerprints with an index, like a meter-ID register you can search instantly instead of scanning every row |
| **question → retrieve** | The question is embedded the same way; Qdrant returns the 3 nearest chunks by **cosine similarity** | Cosine similarity ≈ the **correlation coefficient** of two normalised waveforms: 1 = same shape, 0 = unrelated |
| **answer + citations** | `gpt-4o-mini` reads only those 3 chunks and answers, citing `[Source: title — section]` | A protection relay that trips only on the measured inputs (retrieved chunks), not on memory |

**MFC/VC++ analogies for the Python tooling**

| Python thing | Meaning | VC++/MFC analogy |
|---|---|---|
| `.venv` (virtual environment) | Private folder of packages for this project only | A project-local folder of DLLs, so two projects can use different versions |
| `pip install -r requirements.txt` | Install the listed packages | NuGet restore from `packages.config` |
| `.env` + `source .env` | Load secret keys into environment variables | `SetEnvironmentVariable` before launching; the program reads them with `GetEnvironmentVariable` (`os.environ` in Python) |
| `python mp2_rag.py ingest` | Run the script with argument `ingest` | `MyApp.exe /ingest`, where `WinMain` parses `lpCmdLine` (`sys.argv[1]` in Python) |

---

## 1.1 Step 0: create the project folder (before the Brief's Step 1)

```bash
mkdir mp2-mini-rag                     # create the repository folder
cd mp2-mini-rag                        # work inside it from now on
# copy the bundle's learner/ contents here: mp2_rag_starter.py, corpus/, data/, requirements.txt, .env.example, MP2_FAQ.md
cp mp2_rag_starter.py mp2_rag.py       # Brief: "Rename it to mp2_rag.py" (copy keeps the original for reference)
ls                                     # check what is here
```

**Expected:** `ls` shows `corpus/  data/  mp2_rag.py  mp2_rag_starter.py  requirements.txt  .env.example ...`
(hidden files such as `.env.example` appear with `ls -a`).

Create `.gitignore` **before** anything else, so the API key can never be committed:

```bash
printf ".env\n.venv/\n__pycache__/\n*.pyc\n" > .gitignore   # write the 4 ignore rules into .gitignore
cat .gitignore                                               # show the file to confirm
```

---

## 1.2 Brief Step 1: get the environment ready (15 min)

### Commands (verbatim from the Brief, with comments)

```bash
cd learner/                                         # Brief's folder; skip this line, since I already am in mp2-mini-rag
python -m venv .venv && source .venv/bin/activate   # Brief's command; FAILS on Vocareum (no ensurepip), so use the 3 lines below instead
pip install --user virtualenv                       # Vocareum: a venv tool that brings its own pip
python -m virtualenv .venv                          # create .venv (about 40 s on the lab's network storage; prints "created virtual environment ...")
source .venv/bin/activate                           # switch to it; prompt starts with (.venv)
pip install -r requirements.txt                     # install openai, qdrant-client, python-dotenv
cp .env.example .env                                # copy the template; .env holds my real keys and is git-ignored
# Edit .env with your OPENAI_API_KEY and QDRANT_URL
source .env                                         # load the keys into this terminal session's environment
```

**Concept: `source`.** It runs the lines of `.env` *inside the current shell*. Each line must look like
`export OPENAI_API_KEY=sk-...`. Without `export`, the variable exists in the shell but Python cannot see it.
`source` lasts only for this terminal window; a new window needs `source .env` again.

**What `.env` should contain (3 lines):**

```bash
export OPENAI_API_KEY=sk-...                                  # from platform.openai.com
export QDRANT_URL=https://xxxx-xxxx.cloud.qdrant.io:6333      # from the Qdrant Cloud cluster page
export QDRANT_API_KEY=...                                     # from the same page
```

**Expected output:**
- `python -m venv` prints nothing.
- After activation, the prompt starts with `(.venv)`.
- `pip install` ends with `Successfully installed openai-... qdrant-client-... ...`.
- `source .env` prints nothing.

**Check the keys loaded:**

```bash
echo ${OPENAI_API_KEY:0:7}     # print only the first 7 characters, never the whole key; expect: sk-proj
echo $QDRANT_URL               # expect your https://...:6333 URL
```

### Vocareum lab notes (what actually happened)
| Situation | What I saw | What to do |
|---|---|---|
| `python -m venv` | `Error: ... ensurepip ... returned non-zero exit status 1` | Use `pip install --user virtualenv` then `python -m virtualenv .venv` |
| `pip install --user virtualenv` | `ERROR: ... awswrangler requires packaging<24.0` and a PATH warning | Harmless: MP2 does not use awswrangler; run virtualenv as `python -m virtualenv` |
| Brief's OpenAI test `models.list()` | `400 Invalid Service /v1/models` | The lab gateway (`OPENAI_BASE_URL=https://openai.vocareum.com/v1`) blocks model listing. Test with an embedding call instead (below) |
| OpenAI key | The lab sets `OPENAI_API_KEY` and `OPENAI_BASE_URL` itself | Do **not** put `OPENAI_*` lines in `.env`; they override the lab's values |
| `env` doesn't show `QDRANT_*` | Variables are in the file, not the terminal | Run `source .env`; every line needs `export` |

**OpenAI test that works on Vocareum:**

```bash
python -c "from openai import OpenAI; print(len(OpenAI().embeddings.create(model='text-embedding-3-small', input='hello').data[0].embedding))"   # expect 1536
```

**Every new terminal:**

```bash
cd ~/learner/mp2-mini-rag-v2 && source .venv/bin/activate && source .env   # folder, venv, Qdrant keys
```

### Windows traps (only if running on my own PC in Git Bash)
| Trap | Symptom | Fix |
|---|---|---|
| `.env` saved with Windows line endings (CRLF) | `401 Unauthorized` or "invalid key", because the key ends with a hidden `\r` | In VS Code, click `CRLF` in the bottom-right status bar → choose `LF` → save |
| ✓ / ✗ characters on the Windows console | `UnicodeEncodeError` when output goes to a file | Run `export PYTHONUTF8=1` once per terminal (add it to `.env` as a 4th line) |
| Files read with the Windows default encoding | strange characters such as `â€”` | Always read files with `encoding="utf-8"` |

### Create the free Qdrant Cloud cluster (one time, about 5 minutes)
1. Go to `cloud.qdrant.io` and sign up (no credit card).
2. Create a **Free** cluster (1 node, 0.5 vCPU, 1 GB RAM, 4 GB disk). Pick any region near India.
3. On the cluster page, copy the **endpoint URL** (ends in `:6333`) and create an **API key**.
4. Paste both into `.env`, then `source .env` again.

### Credential test (verbatim from the Brief)

```bash
python -c "from openai import OpenAI; print(OpenAI().models.list().data[0].id)"   # call OpenAI once; prints one model name
python -c "from qdrant_client import QdrantClient; import os; print(QdrantClient(url=os.environ['QDRANT_URL'], api_key=os.environ.get('QDRANT_API_KEY')).get_collections())"   # list collections in my cluster
```

**Expected output:**

```text
gpt-4-0613                      # any model name; the exact one does not matter
collections=[]                  # empty list: a new cluster has no collections yet
```

If the Qdrant call hangs about 60 seconds the first time, the free cluster was asleep. Wait and retry (FAQ).

---

## 1.3 Brief Step 2: fill in the 7 functions in `mp2_rag.py` (2–3 hours)

**Two small additions at the top of the file**, below the existing imports:
```

from dotenv import load_dotenv    # read .env from inside the script
load_dotenv(override=True)        # .env values WIN over Vocareum's pre-set OPENAI_API_KEY / OPENAI_BASE_URL

```

`load_dotenv` reads `KEY=value` lines and ignores a leading `export`, so the same `.env` works both ways.

Work through the functions **in order**, and run something after each one. Each section below gives the concept, the key
calls (with one-line comments), and a quick check. I write the full function bodies myself.

### Function 1: `load_corpus(corpus_dir)` → list of `{source, title, text}`

**Concept:** read every `.txt` file. `source` = file name (the validator compares it to `expected_source`).
`title` = first non-empty line.

```python
for path in sorted(corpus_dir.glob("*.txt")):                   # sorted → same order every run (01_, 02_, ...)
    text = path.read_text(encoding="utf-8")                     # utf-8 avoids Windows code-page surprises
    title = next(line.strip() for line in text.splitlines() if line.strip())   # first non-empty line
    # append {"source": path.name, "title": title, "text": text} to the result list
```

**Quick check:**

```bash
python -c "import mp2_rag as m; d=m.load_corpus(m.CORPUS_DIR); print(len(d), [x['source'] for x in d])"   # count and names of loaded docs
```

Expected: `5 ['01_red_headed_league.txt', '02_speckled_band.txt', '03_blue_carbuncle.txt', '04_engineers_thumb.txt', '05_scandal_in_bohemia.txt']`

### Function 2: `chunk_document(doc)` → list of `{source, title, section, text}`

**Concept:** paragraph-aware chunking. The Brief allows fixed windows, but its reference solution uses this approach.
1. Split the text on blank lines (`"\n\n"`) into paragraphs.
2. A **short line without end punctuation** is treated as a **section header**. Remember it as the current `section` and do not make it a chunk on its own.
3. Pack paragraphs into a chunk until adding the next one would pass `TARGET_CHUNK_SIZE` (500).
4. Start the next chunk with the last `CHUNK_OVERLAP` (80) characters of the previous one.
5. A single paragraph longer than ~800 characters gets split at `". "` (sentence boundary).

```python
paragraphs = [p.strip() for p in doc["text"].split("\n\n") if p.strip()]   # paragraphs, blanks removed
is_header = len(p) < 60 and not p.endswith((".", "!", "?", '"', ":"))        # heuristic: short and no end punctuation
overlap = current[-CHUNK_OVERLAP:]                                           # tail of the previous chunk, carried forward
```

**Quick check:**

```bash
python -c "import mp2_rag as m; d=m.load_corpus(m.CORPUS_DIR)[0]; c=m.chunk_document(d); print(len(c)); print(c[0])"   # chunk count for story 1 and the first chunk dict
```

Expected: about 10–20 chunks per story (~70–80 in total, FAQ), each `text` ≤ ~800 characters, with a sensible `section`.
**Under 30 or over 200 in total means a bug** (FAQ).

# Output and action based in data:

The files also have clear section headings: 5–8 per story, such as "The Hat and the Goose" and "Holmes Lets Him Go". That lets us use the better W8 strategy, structure-aware chunking:

A chunk never crosses a section heading. The heading becomes the chunk's section, which the Brief's citation [Source: title — section] uses.
Inside a section, whole paragraphs are packed up to ~500 characters. A longer paragraph is split at sentence ends (. ! ?), never mid-sentence.
Each new chunk starts with the last ~80 characters of the previous chunk in the same section (the overlap), cut at a word boundary.
The first line (the story title) is skipped, because it's already stored as title.



### Function 3: `embed_texts(texts)` → list of 1,536-number vectors

**Concept:** one batched API call for many texts. Order in = order out.

```python
resp = openai.embeddings.create(model=EMBEDDING_MODEL, input=texts)   # one HTTP call for the whole list
return [item.embedding for item in resp.data]                         # resp.data is in the same order as texts
```

**Quick check:**

```bash
python -c "import mp2_rag as m; v=m.embed_texts(['annual leave','vacation days']); print(len(v), len(v[0]))"   # 2 vectors of 1536
```

Expected: `2 1536`

### Function 4: `setup_collection()`

**Concept:** create an empty collection: a "table" of 1,536-dimension vectors compared by cosine.

```python
qdrant.recreate_collection(                                               # drop if it exists, then create (starter's call)
    collection_name=COLLECTION_NAME,
    vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE),
)
```

**If your `qdrant-client` version warns that `recreate_collection` is deprecated or no longer has it**, use the pattern from the W8 notebooks:

```python
if qdrant.collection_exists(COLLECTION_NAME):                             # is there an old copy?
    qdrant.delete_collection(COLLECTION_NAME)                             # remove it, so re-ingest never duplicates
qdrant.create_collection(COLLECTION_NAME, vectors_config=VectorParams(size=EMBEDDING_DIM, distance=Distance.COSINE))   # fresh, empty
```

### Function 5: `ingest_chunks(chunks)`

**Concept:** embed every chunk, then **upsert** (insert, or update if the ID already exists) one point per chunk.
A point = **ID + vector + payload**. Put the whole chunk dict in the payload; `text` must be there for answers
and for `inspect_chunk.py`.

```python
vectors = embed_texts([c["text"] for c in chunks])                        # all chunks in one call
points = [PointStruct(id=str(uuid.uuid4()), vector=v, payload=c)          # one point per chunk; payload keeps source/title/section/text
          for c, v in zip(chunks, vectors)]                               # zip pairs chunk i with vector i
qdrant.upsert(collection_name=COLLECTION_NAME, points=points)             # send all points to Qdrant
```

### Function 6: `retrieve(query, k=3)` → top-k chunk dicts with `score`

**Concept:** embed the question the **same way** as the chunks, then ask Qdrant for the k nearest.

```python
query_vector = embed_texts([query])[0]                                    # 1 question → 1 vector
hits = qdrant.search(collection_name=COLLECTION_NAME, query_vector=query_vector, limit=k)   # starter's call
# newer clients / W9 notebooks: hits = qdrant.query_points(COLLECTION_NAME, query=query_vector, limit=k).points
return [{**hit.payload, "score": hit.score} for hit in hits]             # payload fields + similarity score
```

**Quick check:**

```bash
python -c "import mp2_rag as m; [print(round(r['score'],3), r['source'], r['section']) for r in m.retrieve('Who is Irene Adler?')]"   # top-3 sources for a test question
```

Expected: three lines, mostly `05_scandal_in_bohemia.txt`, with scores roughly 0.4–0.7.

### Function 7: `answer(question, k=3)` → `{question, answer, citations, latency_ms}`

**Concept:** build the grounded prompt. Trusted rules go in the **system** message (the starter's `SYSTEM_PROMPT`,
unchanged); retrieved text goes in the **user** message, each excerpt labelled with its source. Temperature 0 makes
answers repeatable.

```python
started = time.perf_counter()                                             # start the stopwatch
chunks = retrieve(question, k=k)                                          # top-k excerpts
context = "\n\n".join(f"[Source: {c['title']} — {c['section']}]\n{c['text']}" for c in chunks)   # labelled excerpts
resp = openai.chat.completions.create(
    model=CHAT_MODEL,
    temperature=0,                                                        # deterministic answers (FAQ)
    messages=[{"role": "system", "content": SYSTEM_PROMPT},
              {"role": "user", "content": f"<retrieved_context>\n{context}\n</retrieved_context>\n\nQuestion: {question}"}],
)
latency_ms = round((time.perf_counter() - started) * 1000)                # elapsed milliseconds
# return {"question": ..., "answer": resp.choices[0].message.content, "citations": chunks, "latency_ms": latency_ms}
```

`citations` must be chunk dicts that contain `source`, `title` and `section`. The provided harness reads
`cit["source"]`, and `ask` prints `c['title']` and `c['section']`.

---

## 1.4 The run sequence (from the starter's docstring), with comments and expected output

```bash
pip install -r requirements.txt      # install dependencies (once per .venv)
source .env                          # exports your OpenAI + Qdrant credentials (once per terminal)
python mp2_rag.py ingest             # builds the collection (run once, or again after changing chunking)
python mp2_rag.py ask                # interactive Q&A loop; empty line or Ctrl-C to exit
python mp2_rag.py validate           # runs against data/predefined_questions.jsonl (+ my questions)
```

**Expected `ingest` output** (chunk counts will differ):

```text
→ Loading corpus…
  5 documents loaded
→ Chunking…
  01_red_headed_league.txt: 16 chunks
  02_speckled_band.txt: 15 chunks
  03_blue_carbuncle.txt: 14 chunks
  04_engineers_thumb.txt: 13 chunks
  05_scandal_in_bohemia.txt: 15 chunks
→ Total chunks: 73
→ Setting up Qdrant collection…
→ Ingesting…

✓ Done. Try: python mp2_rag.py ask
```

**Expected `ask` session:**

```text
Mini-RAG over the Sherlock Holmes corpus.
Type your question. Empty line or Ctrl-C to exit.

? Who hired Holmes in A Scandal in Bohemia?

The King of Bohemia hired Holmes ... [Source: A Scandal in Bohemia — <section>]

  Sources:
    - A Scandal in Bohemia — <section>
    - A Scandal in Bohemia — <section>
    - ...
  Latency: 1450ms
```

**Concept: why ingest "once".** The vectors stay in Qdrant Cloud after the script ends, so `ask` and `validate`
reuse them. Run `ingest` again only after changing the chunking or the corpus.

---

## 1.5 Look inside: print the 5th chunk, its embedding, and its Qdrant vector

`inspect_chunk.py` is a separate file, so the graded `mp2_rag.py` stays clean. It imports **my own functions**, so it
shows exactly what ingest did.

```python
"""Inspect one chunk end to end: its text, its OpenAI embedding, and the vector Qdrant stored for it.

Usage (after `python mp2_rag.py ingest`):
    python inspect_chunk.py        # 5th chunk (default)
    python inspect_chunk.py 12     # 12th chunk
"""
import sys                                                     # read the chunk number from the command line

import numpy as np                                             # vector maths: norm and difference
from qdrant_client.models import FieldCondition, Filter, MatchValue  # build a "payload text equals X" filter

from mp2_rag import (                                          # reuse YOUR functions, so this shows exactly what ingest did
    COLLECTION_NAME,
    CORPUS_DIR,
    chunk_document,
    embed_texts,
    load_corpus,
    qdrant,
)

SHOW = 8                                                       # how many of the 1,536 numbers to print

chunk_no = int(sys.argv[1]) if len(sys.argv) > 1 else 5        # 1-based chunk number; default = 5th chunk
docs = load_corpus(CORPUS_DIR)                                 # same loading as ingest
chunks = [c for doc in docs for c in chunk_document(doc)]      # same chunking, same order as ingest
chunk = chunks[chunk_no - 1]                                   # Python lists are 0-based: 5th chunk is index 4

print(f"\n=== Chunk #{chunk_no} of {len(chunks)} ===")
print(f"source : {chunk['source']}")                           # file name, used by validate for source-match
print(f"title  : {chunk['title']}")                            # first line of the story file
print(f"section: {chunk['section']}")                          # heading detected by your chunker
print(f"length : {len(chunk['text'])} characters")
print(f"text   :\n{chunk['text']}\n")

embedding = np.array(embed_texts([chunk["text"]])[0])          # fresh embedding of the same text from OpenAI
print("=== OpenAI embedding (fresh call) ===")
print(f"dimensions : {embedding.size}")                        # expect 1536 for text-embedding-3-small
print(f"first {SHOW}    : {np.round(embedding[:SHOW], 6)}")
print(f"L2 norm    : {np.linalg.norm(embedding):.6f}")         # OpenAI returns unit-length vectors, so ~1.000000

points, _ = qdrant.scroll(                                     # fetch the stored point whose payload text matches
    collection_name=COLLECTION_NAME,
    scroll_filter=Filter(must=[FieldCondition(key="text", match=MatchValue(value=chunk["text"]))]),
    limit=1,
    with_payload=False,
    with_vectors=True,                                         # vectors are not returned unless asked for
)
if not points:
    sys.exit("Chunk not found in Qdrant. Run `python mp2_rag.py ingest` first, and check the payload has a 'text' key.")

stored = np.array(points[0].vector)                            # the vector Qdrant actually holds for this chunk
print("\n=== Vector stored in Qdrant ===")
print(f"point id   : {points[0].id}")                          # the uuid you gave this point at ingest
print(f"dimensions : {stored.size}")
print(f"first {SHOW}    : {np.round(stored[:SHOW], 6)}")
print(f"L2 norm    : {np.linalg.norm(stored):.6f}")            # cosine collections store normalised vectors, so ~1.000000

print("\n=== Fresh embedding vs stored vector ===")
print(f"cosine similarity : {float(embedding @ stored):.6f}")  # dot product of two unit vectors = cosine; expect ~1.0
print(f"max |difference|  : {np.max(np.abs(embedding - stored)):.2e}")  # tiny: float32 storage + API rounding
```

**Run:**

```bash
python inspect_chunk.py        # 5th chunk
python inspect_chunk.py 40     # any other chunk number
```

**Expected output (numbers illustrative):**

```text
=== Chunk #5 of 73 ===
source : 01_red_headed_league.txt
title  : The Red-Headed League
section: <detected heading>
length : 478 characters
text   :
<the chunk's text>

=== OpenAI embedding (fresh call) ===
dimensions : 1536
first 8    : [ 0.012345 -0.034567  0.021098 ... ]
L2 norm    : 1.000000

=== Vector stored in Qdrant ===
point id   : 3f2b1c9e-....
dimensions : 1536
first 8    : [ 0.012345 -0.034567  0.021098 ... ]
L2 norm    : 1.000000

=== Fresh embedding vs stored vector ===
cosine similarity : 0.999998
max |difference|  : 3.1e-05
```

**What this teaches:**
- **1,536 dimensions** = the size of the "fingerprint". Each number on its own means nothing readable; together they encode meaning.
- **L2 norm ≈ 1**: OpenAI returns unit-length vectors, and Qdrant normalises again for cosine collections. That is why cosine = plain dot product here.
- **Tiny difference, not zero:** Qdrant stores 32-bit floats, and two OpenAI calls on the same text can differ in the last digits. A cosine of 0.9999… means it is the same point.
- **numpy** is already installed, because `qdrant-client` depends on it.

---

## 1.6 Brief Step 3: validate against the 2 predefined questions (15 min)

```bash
export PYTHONUTF8=1                              # lets ✓/✗ be written to a file on Windows
python mp2_rag.py validate                       # print results on screen
python mp2_rag.py validate > mp2_validation.txt  # same run, saved for submission (Brief: "separate mp2_validation.txt")
```

**Expected output** (format is fixed by the provided harness):

```text
  Validating 2 questions from predefined_questions.jsonl…

  ✓ q1
      Q: <predefined question 1>
      Cited: 02_speckled_band.txt
      Expected: 02_speckled_band.txt
      Facts matched: 2/3
      Latency: 1520ms

  ✓ q2
      ...

  Source-match: 2/2
```

| Marker | Meaning | If ✗ |
|---|---|---|
| ✓ | the expected story file is among the cited chunks | none needed |
| ✗ | retrieval missed the right story | print the retrieved chunks (the `retrieve` quick check above); usually chunking is the cause |
| Facts matched | substring check of expected facts in the answer | **diagnostic only, not graded** (FAQ) |

Learner questions are validated automatically once the first line of `learner_questions.jsonl` no longer starts with
"Replace this".

---

## 1.7 Brief Step 4: author my 3 questions (45 min)

Open `data/learner_questions.jsonl` and replace the 3 template lines, keeping the same keys as the predefined file:

```json
{"id": "L1", "question": "<easy: a named character or single fact>", "expected_source": "0X_....txt", "expected_facts": ["..."], "guidance": "<what a good answer contains, and why this question is easy/medium/hard>"}
```

Rules (Brief + rubric): **one easy, one medium, one hard** (multi-hop or buried detail); **at least 2 different
stories** (3 is safer); vary the phrasing (who / what / why); not the first sentence of a chunk. **I write these
myself**, after reading the summaries. The 10 questions in §2.7 are for testing only; I don't submit them.

**Check a fact really is in the corpus before using it:**

```bash
grep -il "carbuncle" corpus/*.txt      # -i ignore case, -l list only the matching file names
grep -in "goose" corpus/03_*.txt       # -n show line numbers of each match
```

---

## 1.8 Brief Step 5: reflection (45 min)

`mp2_reflection.md` with four headings: **What worked / What didn't work / What I'd change / One surprise**.
From day one I keep `docs/build_log.md` and write every failure with its numbers (for example "chunk 5 had no
section, header heuristic missed a line ending in a quote"). The reflection is then written **by me** from those notes.
The rubric penalises generic or AI-sounding reflections.

---

## 1.9 Brief Step 6 (Stretch, attempting it): hybrid + rerank (45–60 min)

```bash
pip install rank-bm25 sentence-transformers    # BM25 keyword index + cross-encoder reranker (downloads PyTorch, ~80 MB model on first use)
```

**Concept, in order:**
1. **BM25 (Best Matching 25):** keyword scores over all chunk texts (`rank_bm25.BM25Okapi`), as in the W9 Session 1 notebook.
2. **Dense:** the Qdrant top-10 I already have.
3. **RRF (Reciprocal Rank Fusion):** for each chunk, score = Σ 1/(60 + rank) across both lists; keep the best 10.
4. **Cross-encoder rerank:** `CrossEncoder("cross-encoder/ms-marco-MiniLM-L-6-v2").predict([(question, chunk_text), ...])` scores each pair; keep the top 3.
5. Add the section **"Did hybrid + rerank help?"** to the reflection, with before/after source-match numbers on the same questions.

Keep the default path **dense**, so the graded behaviour is unchanged. Switch to hybrid with a constant (for example
`RETRIEVAL_MODE = "dense"`) in the configuration block at the top of `mp2_rag.py`.

---

## 1.10 Optional: run Qdrant in Docker first, then move to Qdrant Cloud

**Concept.** Docker runs a program inside a sealed box (a **container**) that carries its own runtime.
- **Image** = the packaged program, like a **class definition**. `qdrant/qdrant` is the official Qdrant server image.
- **Container** = a running instance of that image, like an **object** created from the class.
- Qdrant in Docker and Qdrant Cloud are the **same server software with the same API**. Moving between them only changes `QDRANT_URL` and `QDRANT_API_KEY` in `.env`. **No code change.**
- The data does not move by itself. After switching, run `python mp2_rag.py ingest` again; it takes seconds and costs well under a cent.

**Commands (Docker Desktop must be running):**

```bash
docker run -d --name qdrant-mp2 -p 6333:6333 -v "$(pwd)/qdrant_storage:/qdrant/storage" qdrant/qdrant   # start Qdrant in the background; data kept in ./qdrant_storage
docker ps                                       # list running containers; expect qdrant-mp2 with 0.0.0.0:6333->6333
export QDRANT_URL=http://localhost:6333         # point the script at the local server
unset QDRANT_API_KEY                            # local server needs no key
python mp2_rag.py ingest && python mp2_rag.py validate   # same commands as with Cloud
# browser: http://localhost:6333/dashboard      # Qdrant's web UI: see the collection, points, vectors
docker stop qdrant-mp2                          # stop the server when done (data stays in ./qdrant_storage)
```

**Switch to Cloud for the final, graded run:** restore the Cloud lines in `.env` → `source .env` → `python mp2_rag.py ingest` → `python mp2_rag.py validate > mp2_validation.txt`.
Add `qdrant_storage/` to `.gitignore` if you use Docker.

**Use in my personal project (Part 2):** same pattern. Develop against Docker offline with no sleep delays, then point
at Cloud for demos.

---

## 1.11 Optional: examiner "run all" mode

`run_all.py` runs the Brief's commands in order and saves `mp2_validation.txt`. It does not replace them; the README
still shows the manual commands.

```python
"""Optional one-shot runner for an examiner: ingest -> (inspect a chunk) -> validate -> mp2_validation.txt.

Usage (credentials must already be in the environment, e.g. after `source .env`):
    python run_all.py             # ingest + validate, saves mp2_validation.txt
    python run_all.py --inspect   # also prints chunk 5, its embedding and its stored Qdrant vector
"""
import os                                                      # read environment variables
import subprocess                                              # run mp2_rag.py exactly as a person would
import sys                                                     # current Python interpreter and arguments
from pathlib import Path                                       # build paths next to this file

ROOT = Path(__file__).parent                                   # project folder, wherever it is cloned
REQUIRED_VARS = ["OPENAI_API_KEY", "QDRANT_URL"]               # the starter cannot run without these
CHILD_ENV = {**os.environ, "PYTHONUTF8": "1"}                  # child prints ✓/✗ safely on a Windows console


def run(*args: str, capture: bool = False) -> str:
    """Run one Python script with the current interpreter; stop everything if it fails."""
    result = subprocess.run(
        [sys.executable, *args],
        cwd=ROOT,
        env=CHILD_ENV,
        capture_output=capture,
        text=True,
        encoding="utf-8",
    )
    if result.returncode != 0:
        if capture:
            print(result.stdout, result.stderr, sep="\n")
        sys.exit(f"Step failed: python {' '.join(args)}")
    return result.stdout or ""


def main() -> None:
    """Check credentials, then run the Brief's commands in order and save the validation output."""
    missing = [name for name in REQUIRED_VARS if not os.environ.get(name)]
    if missing:
        sys.exit(f"Missing environment variables: {', '.join(missing)}. Run `source .env` first.")

    print("STEP 1/3  python mp2_rag.py ingest")
    run("mp2_rag.py", "ingest")

    if "--inspect" in sys.argv:
        print("\nSTEP 2/3  python inspect_chunk.py 5")
        run("inspect_chunk.py", "5")
    else:
        print("\nSTEP 2/3  inspect skipped (add --inspect to see chunk 5 and its vectors)")

    print("\nSTEP 3/3  python mp2_rag.py validate")
    report = run("mp2_rag.py", "validate", capture=True)
    print(report)
    (ROOT / "mp2_validation.txt").write_text(report, encoding="utf-8")
    print("Saved mp2_validation.txt")


if __name__ == "__main__":
    main()
```

**Run:**

```bash
source .env                   # credentials first
python run_all.py             # ingest + validate + save mp2_validation.txt
python run_all.py --inspect   # same, plus chunk 5 with its embedding and stored vector
```

**Expected:** the `ingest` output (§1.4), then the validate report (§1.6), then `Saved mp2_validation.txt`.

---

## 1.12 Test the 10 extra Sherlock questions without touching the harness

The harness function `validate_against` accepts any `.jsonl` path. Copy `sherlock_extended.jsonl` (§2.7) into `data/`, then:

```bash
python -c "from pathlib import Path; import mp2_rag; mp2_rag.validate_against(Path('data/sherlock_extended.jsonl'))"   # run the provided harness on my extra set
```

**Expected:** the same ✓/✗ report for x01–x10, ending `Source-match: n/10`. This is a quick quality check for
experiments (chunk size, hybrid). It is not part of the submission.

---

## 1.13 Submit (Brief: "Push to a personal GitHub repo … Submit the repo URL")

```bash
git init                                          # make this folder a git repository
git status                                        # .env must NOT appear in the list (it is ignored)
git add .                                         # stage all other files
git commit -m "MP2 Mini-RAG: pipeline, 5 Q&A, reflection, validation"   # first snapshot
git branch -M main                                # name the branch main
git remote add origin https://github.com/<my-user>/mp2-mini-rag.git     # link to the empty GitHub repo I created
git push -u origin main                           # upload; then submit this URL
```

**Submission files (Brief):** `mp2_rag.py` · `data/learner_questions.jsonl` · `mp2_reflection.md` · `mp2_validation.txt`.
Extras that help: `README.md`, `inspect_chunk.py`, `run_all.py`, `docs/build_log.md`.

---

# Part 2: Personal 2nd Project Nilakantheswar

An **independent** project: my own repository, my own corpus, the course `ragkit` folder layout, and the **same
command verbs** as Part 1 (`ingest`, `ask`, `validate`). It is never submitted for MP2.

## 2.1 Which repository?
- **Option A: new repository**, `rag-lab-nilakantheswar`, built with the structure below.
- **Option B: my old repository.** Move its code into the same structure and keep its git history.

In both cases I write the code myself, using Part 1 as the working reference. The course `rag-capstone-starter`
(ragkit) is the **layout model only**. Its code belongs to the Week 10 tasks and is not copied in.

## 2.2 Folder structure (from the explorer layout I shared)

```text
rag-lab-nilakantheswar/
├── .github/workflows/ci.yml      runs offline tests on every push (optional)
├── configs/
│   ├── base.yaml                 ALL settings: corpus path, store mode, chunking, retrieval, models
│   └── experiments.yaml          named overrides: E01_dense, E02_hybrid, E03_rerank, ...
├── data/
│   ├── raw/
│   │   ├── aimpa/                MY corpus (.md / .txt / .pdf / .docx)
│   │   └── sherlock/             the 5 MP2 stories, as a known-good control corpus
│   └── golden/
│       ├── aimpa_questions.jsonl       my questions on my corpus
│       └── sherlock_extended.jsonl     the 10 questions from §2.7
├── docs/                         design notes, diagrams, build log
├── prompts/
│   └── answer_v1.txt             system prompt kept as a versioned file, not inside code
├── src/raglab/
│   ├── __init__.py
│   ├── __main__.py               lets `python -m raglab ingest` work
│   ├── cli.py                    ingest | ask | validate | inspect
│   ├── config.py                 loads base.yaml + experiment override
│   ├── ingestion/                loaders (txt, md, pdf, docx) + chunkers
│   ├── stores/                   Qdrant (memory / local / docker / cloud)
│   ├── providers/                OpenAI embeddings + chat
│   ├── retrieval/                dense, BM25 + RRF, rerank
│   ├── generation/               prompt building + citations
│   └── evaluation/               hit rate, MRR, latency, cost
├── tests/                        offline tests (no API key)
├── results/                      tables + charts I commit
├── .env.example  .gitignore  Makefile  pyproject.toml  README.md  requirements.txt  requirements-optional.txt
```

## 2.3 Where my corpus path is written

In `configs/base.yaml`, the only place:

```yaml
corpus:
  dir: data/raw/aimpa          # my corpus; change to data/raw/sherlock for the control run
  extensions: [".txt", ".md", ".pdf", ".docx"]   # file types the loader will read
golden:
  path: data/golden/aimpa_questions.jsonl      # question set used by `validate`
store:
  mode: docker                 # memory | local | docker | cloud
  collection: raglab_aimpa     # separate collection per corpus, so they never mix
```

## 2.4 Steps: same as Part 1, with these differences

| Part 1 step | Part 2 equivalent | Difference |
|---|---|---|
| Step 1 environment | identical commands | `pip install -e .` also installs my package |
| Step 2: 7 functions | same 7 functions, split into modules under `src/raglab/` | settings come from `base.yaml`, not constants |
| `load_corpus` | loader with PDF/DOCX parsers (W8: PyMuPDF, python-docx) | my notes may not be `.txt` |
| Step 3 validate | `validate` on `golden.path` | first run on `data/raw/sherlock` must match Part 1's results; that proves the port |
| Step 4 questions | write `aimpa_questions.jsonl` | about 10 questions on my own content |
| Step 6 Stretch | `experiments.yaml` E02/E03 | switch by name, no code edits |

## 2.5 Same commands, copied

```bash
python -m virtualenv .venv && source .venv/bin/activate   # private package folder, activated (Linux path; Windows Git Bash: .venv/Scripts/activate)
pip install -r requirements.txt && pip install -e .     # dependencies + my package in editable mode
cp .env.example .env && source .env                      # keys into the environment
python -m raglab ingest                                  # builds the collection for corpus.dir
python -m raglab ask                                     # interactive Q&A
python -m raglab validate                                # runs golden.path
python -m raglab inspect 5                               # 5th chunk, its embedding, its stored vector
RAGLAB_EXPERIMENT=E02_hybrid python -m raglab validate   # same run with an experiment override (one command)
```

## 2.6 Order of work
1. Port Part 1 into the structure and run it on **`data/raw/sherlock`**. Results must equal Part 1.
2. Switch `corpus.dir` to **`data/raw/aimpa`**, write my questions, ingest, validate.
3. Add the experiment ladder and charts.

## 2.7 Ten extra Sherlock questions (`sherlock_extended.jsonl`)

Same keys as the predefined file (`id`, `question`, `expected_source`, `expected_facts`, `guidance`), plus an optional `difficulty`. `guidance` is for the human reviewer: what a good answer contains and why the question is easy or hard. The harness does not read it. Two per story. These are drawn from the original
stories, and the corpus files are condensed summaries. **Check each expected fact with `grep` before trusting a ✗**,
and edit facts to match the wording of my summaries.

```json
{"id": "x01", "difficulty": "easy", "question": "What work did the Red-Headed League pay Jabez Wilson to do each day?", "expected_source": "01_red_headed_league.txt", "expected_facts": ["copy", "Encyclopaedia"], "guidance": "A good answer says he copied out the Encyclopaedia Britannica by hand at the League's office. Single-fact lookup inside one chunk."}
{"id": "x02", "difficulty": "hard", "question": "Why did Wilson's assistant Vincent Spaulding encourage him to apply to the League?", "expected_source": "01_red_headed_league.txt", "expected_facts": ["tunnel", "bank"], "guidance": "A good answer says Spaulding (really the criminal John Clay) wanted Wilson away from the shop so he could dig a tunnel from the cellar to the nearby bank. Multi-hop: the motive is revealed late, far from where the League is introduced."}
{"id": "x03", "difficulty": "easy", "question": "Who comes to Holmes for help in The Speckled Band, and whom does she fear?", "expected_source": "02_speckled_band.txt", "expected_facts": ["Helen Stoner", "stepfather"], "guidance": "A good answer names Helen Stoner and says she fears her stepfather, Dr Grimesby Roylott. Both names usually sit in the opening chunk."}
{"id": "x04", "difficulty": "hard", "question": "Which odd features of the bedroom at Stoke Moran made Holmes suspicious?", "expected_source": "02_speckled_band.txt", "expected_facts": ["ventilator", "bell", "bed"], "guidance": "A good answer mentions the ventilator into the next room, the dummy bell-pull that rings nothing, and the bed clamped to the floor. Buried detail spread across the investigation; may need two chunks, so a k=3 miss is informative."}
{"id": "x05", "difficulty": "medium", "question": "Where was the stolen blue carbuncle found?", "expected_source": "03_blue_carbuncle.txt", "expected_facts": ["goose"], "guidance": "A good answer says it was found inside (in the crop of) a Christmas goose. Distractor risk: the lost hat and the goose are introduced together."}
{"id": "x06", "difficulty": "medium", "question": "Who actually stole the Countess of Morcar's jewel, and who was wrongly accused?", "expected_source": "03_blue_carbuncle.txt", "expected_facts": ["Ryder", "Horner"], "guidance": "A good answer names James Ryder, the hotel attendant, as the thief and John Horner, the plumber, as the man wrongly arrested. Two names that may sit in different chunks."}
{"id": "x07", "difficulty": "easy", "question": "What was Victor Hatherley's profession, and what was he hired to look at?", "expected_source": "04_engineers_thumb.txt", "expected_facts": ["hydraulic", "press"], "guidance": "A good answer says he is a hydraulic engineer hired to examine a faulty hydraulic press. Single fact near the start of the story."}
{"id": "x08", "difficulty": "hard", "question": "What was the machine at the house really being used for?", "expected_source": "04_engineers_thumb.txt", "expected_facts": ["counterfeit", "coin"], "guidance": "A good answer says the press was used for counterfeiting coins, not for the cover story he was told. 'Why/what really' question; the reveal comes at the end."}
{"id": "x09", "difficulty": "easy", "question": "What did the King of Bohemia want Holmes to recover from Irene Adler?", "expected_source": "05_scandal_in_bohemia.txt", "expected_facts": ["photograph"], "guidance": "A good answer says a compromising photograph of the King together with Irene Adler. Easy; may overlap with a predefined question, so do not reuse it as a learner question."}
{"id": "x10", "difficulty": "hard", "question": "How did Holmes trick Irene Adler into revealing where she kept the photograph?", "expected_source": "05_scandal_in_bohemia.txt", "expected_facts": ["fire", "smoke"], "guidance": "A good answer describes the staged fire alarm (a smoke rocket thrown in while Holmes was disguised inside), which made her rush to the hiding place. 'How' question in the middle-to-late story; a good test of chunk boundaries."}
```

**Verify facts in one go (bash):**

```bash
for w in Encyclopaedia tunnel "Helen Stoner" ventilator goose Ryder Horner hydraulic counterfeit photograph smoke; do   # loop over key facts
  echo "== $w: $(grep -il "$w" corpus/*.txt | xargs -n1 basename 2>/dev/null | tr '\n' ' ')"                   # which story files contain it
done
```

Expected: each word lists its story file. An empty result means the summary words it differently, so edit that fact.

**Print statement to check the file loads correctly:**

```bash
python -c "import json; [print(q['id'], q['expected_source'], q['question']) for q in map(json.loads, open('data/sherlock_extended.jsonl', encoding='utf-8'))]"   # one line per question: id, source, text
```

Expected: 10 lines, `x01 01_red_headed_league.txt What work did ...` through `x10 ...`.

To also show the guidance for each question:

```bash
python -c "import json; [print(q['id'], '|', q['guidance']) for q in map(json.loads, open('data/sherlock_extended.jsonl', encoding='utf-8'))]"   # id and guidance text per question
```

---

## Appendix A: what is `.jsonl`?

**JSONL = JSON Lines.** A text file where **each line is one complete JSON object**. There is no outer `[ ]` array
and no commas between lines.

```text
{"id": "q1", "question": "...", "expected_source": "02_speckled_band.txt"}
{"id": "q2", "question": "...", "expected_source": "05_scandal_in_bohemia.txt"}
```

| Why it is used | Analogy |
|---|---|
| Read or append one record at a time, without loading the whole file | A CSV (Comma-Separated Values) file where each row is a full JSON object |
| One broken line doesn't ruin the rest of the file | Like a log file: one record per line |
| Easy to stream large datasets | **`mongoexport` writes exactly this format by default**: one document per line |

How the harness reads it, line by line:

```python
questions = [json.loads(line)                                  # parse one line into a dict
             for line in jsonl_path.read_text().splitlines()   # split the file into lines
             if line.strip()]                                  # skip blank lines
```

Rule: **one object per line, never split across lines**. A pretty-printed, multi-line object breaks `json.loads`.

## Appendix B: glossary

| Term | Full form / meaning |
|---|---|
| RAG | Retrieval-Augmented Generation |
| LLM | Large Language Model (`gpt-4o-mini` here) |
| API | Application Programming Interface |
| CLI | Command-Line Interface |
| STFT | Short-Time Fourier Transform (EE analogy for overlapping chunks) |
| HNSW | Hierarchical Navigable Small World: Qdrant's index |
| BM25 | Best Matching 25: keyword ranking |
| RRF | Reciprocal Rank Fusion |
| Upsert | Update if the ID exists, otherwise insert |
| Payload | The JSON metadata stored next to each vector in Qdrant |
| L2 norm | Length of a vector: √(sum of squares). 1 for unit vectors |
| CRLF / LF | Windows / Unix line endings (Carriage Return + Line Feed / Line Feed only) |
| JSONL | JSON Lines |
