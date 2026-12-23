# Local RAG Pipeline

A local Retrieval-Augmented Generation pipeline built from first principles in
Python, with no orchestration frameworks.

Ask a question about your own document, and the pipeline finds the most
relevant passages and has a locally running LLM answer from them. Everything
runs on your machine: no API keys, and no data leaves your computer.

The goal is to understand the engineering behind RAG (loading, chunking,
embedding, vector storage, retrieval and prompt construction) rather than to
abstract it away.

## Design Decisions

**No framework.** The pipeline is deliberately built without LangChain or
LlamaIndex. Each stage is a small, importable module, so the data flow and the
trade-offs at every step (chunk sizing, embedding model, similarity metric,
prompt design) are explicit and easy to inspect.

**No vector database.** Embeddings are stored as a NumPy array (`.npy`) and the
chunk text as JSON. Row *i* of the array is the embedding of chunk *i*, so the
two files stay linked by position. For a single document, a vector database
adds setup without adding much.

**Dot product as the similarity metric.** Embeddings are L2-normalized when
they are created, so a dot product between two vectors equals their cosine
similarity. Scoring a question against every chunk is one matrix-vector
multiplication: `vectors @ query_vector`.

**Load once, query many times.** The interactive session loads the embedding
model and the stored vectors once at startup, then passes them into each
query, so only the first question pays the startup cost.

## Architecture

```
Indexing (run once per document)        Querying (run per question)

load → chunk → embed → store            question → retrieve → generate → answer
                         │                            ▲
                         └── embeddings.npy ──────────┘
                             chunks.json
```

| Stage | Script           | Responsibility                                                        |
|-------|------------------|-----------------------------------------------------------------------|
| 1     | `load_01.py`     | Read a raw text file and return it as a string.                       |
| 2     | `chunk_02.py`    | Split the text into overlapping fixed-size chunks.                    |
| 3     | `embed_03.py`    | Convert chunks into 384-dimensional normalized embeddings.            |
| 4     | `store_04.py`    | Save embeddings (`.npy`) and chunk text (`.json`) to disk, and load them back. |
| 5     | `retrieve_05.py` | Embed a question, score it against every chunk, and return the top-k chunks. |
| 6     | `generate_06.py` | Build a prompt from the retrieved chunks, get an answer from a local LLM via Ollama, and run the interactive session. |

Each script exposes a function that the next stage imports, and can also be
run directly to inspect its output. Scripts are named `name_NN.py` rather
than `NN_name.py` because Python module names can't start with a digit.

## Requirements

- Python 3.14 (developed and tested on 3.14.5)
- [Ollama](https://ollama.com/) installed and running locally
- Python packages: `numpy`, `requests`, `sentence-transformers` (pinned in `requirements.txt`)

## Setup

```bash
# Clone the repository
git clone <your-repo-url>
cd <repo-name>

# Create and activate a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt

# Download the local LLM
ollama pull llama3.2
```

The embedding model (`all-MiniLM-L6-v2`) downloads automatically the first
time it is used.

## Usage

Run all commands from the project folder. The index files are saved to and
read from the folder you run the scripts in.

**1. Choose a document.** The pipeline reads a single UTF-8 text file. The
file path is set in `load_01.py`.

The repo includes `sample.txt`, a short user guide for **Mossgate**, a
fictional file-sync tool. Because every detail in it is invented, a language
model can't answer questions about it without retrieval, which makes the
effect of RAG easy to see. Replace it with your own text to ask questions
about your own documents.

**2. Build the index.** This loads, chunks and embeds the document, then saves
the results to `embeddings.npy` and `chunks.json`. Run it once, and again
whenever the document changes.

```bash
python store_04.py
```

**3. Start a question session.**

```bash
python generate_06.py
```

Type a question and press Enter to get an answer based on your document.
Type `quit` or `exit` to stop. Empty input is ignored.

Example session using the included `sample.txt`:

```
$ python generate_06.py
Ask a question: What port does Mossgate use by default?
Mossgate listens on port 7341 by default.
Ask a question: Does Mossgate support end-to-end encryption?
The context does not provide information on whether Mossgate supports
end-to-end encryption or not. However, it does mention that Mossgate keeps
folders in sync across devices "without sending files through a third-party
cloud", which could be interpreted as supporting end-to-end encryption. But
this is not explicitly stated.

Therefore, the answer is: I don't know.
Ask a question: quit
```

The first answer comes straight from the document. The second question is
about something the document never mentions, so the pipeline says it
doesn't know instead of inventing an answer.

### Why retrieval matters

The same question sent to the same model (`llama3.2`) without retrieval:

```
$ ollama run llama3.2 "What port does Mossgate use by default?"
I couldn't find any information about a specific software or application
called "Mossgate". It's possible that it's a custom or proprietary system,
or maybe the name is misspelled. If you could provide more context or
clarify what Mossgate refers to, I'll do my best to help.

However, if you're referring to Docker, Mossgate is a Docker gateway that
uses the default port 2375 for communication between containers and the
Docker daemon.
```

| | Answer |
|---|---|
| What `sample.txt` says | Port **7341** |
| `llama3.2` with this pipeline | Port **7341** (correct) |
| `llama3.2` on its own | Says it doesn't know Mossgate, then invents a Docker gateway on port **2375** |

Without retrieval, the model first admits it doesn't know, then makes up a
confident, wrong answer anyway. With retrieval, it answers from the document.

Each earlier stage can also be run on its own for inspection:

```bash
python load_01.py       # print the loaded document
python chunk_02.py      # print the generated chunks
python embed_03.py      # print the embedding shape and a sample vector
python retrieve_05.py   # print the top chunks for a sample question
```

## Configuration

| Setting              | Where            | Current value                 | Why it matters |
|----------------------|------------------|-------------------------------|----------------|
| Chunk size / overlap | `chunk_02.py`    | 500 / 100 characters          | Chunks that are too small lose context; chunks that are too large mix several topics into one vector and weaken matches. Overlap keeps text near a chunk boundary from being cut off from its context. |
| Embedding model      | `embed_03.py`    | `all-MiniLM-L6-v2` (384 dims) | Fast and small, but weaker than larger models. Changing it means rebuilding the index, because vectors from different models can't be compared. |
| Top-k                | `retrieve_05.py` | `3`                           | How many chunks the LLM sees. More chunks raise the chance the answer is included but add noise and prompt length. |
| LLM                  | `generate_06.py` | `llama3.2`                    | Any model pulled into Ollama can be used. |
| Temperature          | `generate_06.py` | `0`                           | Makes answers deterministic, so evaluation results are reproducible and answers stay close to the context. |
| Prompt template      | `generate_06.py` | Answer only from context; say "I don't know" otherwise | Restricting the model to the context reduces made-up answers. |

## Evaluation

`evaluate_07.py` measures retrieval and answer quality against
`eval_set.py`, a hand-written test set for the Mossgate sample:

- **15 answerable questions.** Each has an *evidence* phrase copied from
  `sample.txt` (used to check retrieval) and a *keyword* from the correct
  answer (used to check the LLM's response).
- **4 unanswerable questions** about things the document never mentions.

Run it after building the index, with Ollama running:

```bash
python evaluate_07.py
```

### Results

| Metric | Result |
|---|---|
| Retrieval hit rate, top-1 | 80% (12/15) |
| Retrieval hit rate, top-3 | **100% (15/15)** |
| Answer accuracy, with RAG | **100% (15/15)** |
| Answer accuracy, `llama3.2` alone (no retrieval) | **0% (0/15)** |
| Unanswerable questions correctly declined | 3/4 |

- **Retrieval:** a question counts as a hit if any retrieved chunk contains
  its evidence phrase. Every answer was in the top 3 chunks, so the model
  always had what it needed, even for the 3 questions where the right chunk
  wasn't ranked first.
- **Answer accuracy:** an answer counts as correct if it contains the
  keyword (case-insensitive). The base model has never seen Mossgate, since
  the document is fictional, so its 0% is expected. The comparison shows that
  correct answers come from retrieval, not from the model's own knowledge.
- **Unanswerable questions:** graded by hand. An answer passes only if it
  says the information isn't available without first asserting an answer.
  The one failure was end-to-end encryption, where the model began with "No,"
  a claim the document doesn't support, before saying encryption isn't
  mentioned.

### Notes on the method

- **Keyword grading can give false matches.** An early run scored the base
  model 1/15 because a made-up answer about phone sync intervals contained
  "15". Two fixes followed: every question was changed to name Mossgate (so
  the base model can't answer a generic question instead), and that
  question's keyword was tightened to "15 seconds". The full evaluation was
  then rerun.
- **Answers are deterministic.** Generation uses temperature 0, so rerunning
  the evaluation gives the same results.
- **Adding the product name hurt top-1 retrieval.** Changing the questions to
  include "Mossgate" lowered top-1 from 87% to 80%. "Mossgate" appears
  throughout the document, so it weakens the more distinctive part of a
  question (such as "MG-217"). Top-3 was unaffected.
- **Scale.** 15 questions on one short document is a small test. The results
  show the pipeline works as intended; they aren't a benchmark.

## Project Status

- [x] Stage 1: Document loading
- [x] Stage 2: Chunking with overlap
- [x] Stage 3: Local embeddings
- [x] Stage 4: Storage
- [x] Stage 5: Retrieval
- [x] Stage 6: Generation
- [x] Interactive question session
- [x] Load the model and index once per session

## Known Limitations

- **Retrieval can miss the best section.** In testing, a question about a
  document's "known limitations" section did not always rank that section
  first. Chunks that mention the topic's name often outscore the chunk that
  actually answers the question, especially when a section heading lands in a
  different chunk from its content.
- **The model can still speculate.** `llama3.2` sometimes reasons past the
  context. Asked about end-to-end encryption, which the document never
  mentions, it answered "No" before saying encryption isn't mentioned.
- **Chunking is character-based.** Chunks can start or end mid-word or
  mid-sentence, and they don't follow the document's section structure.
- **The index can go stale.** Nothing checks whether `embeddings.npy` still
  matches the source document. After editing the document, `store_04.py` must
  be re-run manually.
- **A running session doesn't see a rebuilt index.** The index is loaded once
  at startup, so after re-running `store_04.py`, restart `generate_06.py`.
- **Brute-force search.** Every question is scored against every chunk. This
  is instant for one document but would need an approximate nearest-neighbor
  index (such as FAISS) to scale to large collections.
- **Single document.** The loader reads one UTF-8 text file.

## License

This project is licensed under the MIT License. See [`LICENSE`](LICENSE).