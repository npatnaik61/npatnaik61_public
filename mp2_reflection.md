# MP2 Reflection

**Corpus:** the 5 Sherlock Holmes summaries supplied with the Brief.
**Final configuration:** paragraph- and section-aware chunking (86 chunks), `text-embedding-3-small`, Qdrant Cloud
(free tier), dense retrieval with k = 3, `gpt-4o-mini` at temperature 0, with a stricter grounding prompt.
**Result:** source-match 5/5 (2 predefined + 3 of my own). Full output in `mp2_validation.txt`.

## What worked
Using the stories' own section headings as chunk boundaries. Every summary has 5–8 headings ("The Hat and the Goose",
"Holmes Lets Him Go"). A simple rule (a line under 60 characters with no closing punctuation is a heading) found all
of them. Chunks never cross a heading, and the heading is stored with each chunk, so every citation names a real part
of the story. I got 86 chunks of 132–565 characters, and in a spot check of three questions all 9 retrieved chunks
came from the correct story.

## What didn't work
The model answered from its own memory when retrieval missed. For q1 ("Who was the assistant … and what was his real
identity?") the section that reveals the name, "The Identity of the Assistant", ranked only 8th and 9th, so it was not
in the top 3. In one run the answer still said "John Clay" and added "this information is not explicitly stated in the
provided excerpts, but it is known from the broader context". Same question, same prompt, temperature 0: in another
run with slightly different chunks it correctly said the identity was not in the excerpts. The validator still showed
✓, because it only checks that the right story was retrieved, not the right section. I fixed the behaviour by adding
three rules to the system prompt (ignore your own knowledge of the stories; say exactly which part is not covered;
never write "it is known that"). After that the answer was "Vincent Spaulding. His real identity is not covered in the
excerpts provided." It scores lower on facts (1/5), but it is honest.

## What I'd change
Embedding each chunk together with its heading. I tried this (`EMBED_WITH_HEADER = True`): "The Identity of the
Assistant" moved up from ranks 8–9 to 4–5 for q1, but q2 got worse. Its question names "Julia Stoner" and asks what
"killed" her, so all three hits came from the section called "The Death of Julia Stoner", which only describes the
mystery, and facts fell from 4/6 to 0/6. With 5 more hours I would run all 15 questions (the 5 graded ones plus 10
extra ones I prepared) under each setting, header on/off and k = 3/5, and choose by the totals. I would also stop
k = 3 from spending all three slots on one section. For now I kept the header off, because that is what scored best on
the graded questions.

## One surprise
How much the model "knows" outside the excerpts. I expected "use ONLY the provided excerpts" to be enough, but
gpt-4o-mini knows these stories well, and the instruction alone did not stop it filling gaps from memory. The
fact-matching check even rewarded it (q1 went from 1/5 to 2/5 facts). I had to make the prompt explicitly forbid
outside knowledge.

## Environment notes (Vocareum)
- `python -m venv` failed because the lab Python has no `ensurepip`; `virtualenv` worked. I rebuilt the project in a
  new folder (`mp2-mini-rag-v2`) with a clean environment.
- The Brief's `models.list()` test returned 400, because the lab gateway only allows Completions, Embeddings, Images
  and Responses.
- The lab's OpenAI key was rejected ("This key was not found") in every folder, environment and library version, which
  showed the key itself was the problem. I used my own OpenAI key with `OPENAI_BASE_URL=https://api.openai.com/v1`,
  loaded by `load_dotenv(override=True)`.
- The starter's `recreate_collection` and `search` calls were replaced with `create_collection` and `query_points`
  (qdrant-client 1.20.1).

## Stretch (hybrid + rerank)
Not attempted, due to time. The header-in-embedding experiment above was my extra retrieval experiment instead.

## Note on my questions
My 3 questions (q3–q5) were drafted with AI assistance. I chose one per uncovered story (stories 3, 4, 5) at
easy / medium / hard level, and confirmed every expected fact is present in the corpus before running them. The hardest
is q5 ("Why did Holmes let James Ryder go?"), because it asks for reasoning from the very end of the story rather than a
single fact.
