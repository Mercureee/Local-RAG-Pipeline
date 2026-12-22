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
| 6     | `generate_06.py` | Build a prompt from the retrieved chunks and get an answer from a local LLM via Ollama. |

Each script exposes a function that the next stage imports, and can also be
run directly to inspect its output. Scripts are named `name_NN.py` rather
than `NN_name.py` because Python module names can't start with a digit.

## Requirements

- Python 3.10+ <!-- TODO: confirm the version you're actually using -->
- [Ollama](https://ollama.com/) installed and running locally
- Python packages: `sentence-transformers`, `numpy`, `requests` (see `requirements.txt`)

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
time `embed_03.py` runs.

## Usage

**1. Build the index.** This loads, chunks and embeds the document, then saves
the results to `embeddings.npy` and `chunks.json`. Run it once, and again
whenever the source document changes.

```bash
python store_04.py
```

**2. Ask a question.**

```bash
python generate_06.py
```

This retrieves the top 3 chunks for the question, sends them to the LLM with
the question, and prints the answer. For comparison, it then asks the LLM the
same question with no context, which shows what retrieval adds: without the
document, the model either doesn't know or makes something up.

<!-- TODO: paste a short real example of the with/without-context output here -->

Each earlier stage can also be run on its own for inspection:

```bash
python load_01.py       # print the loaded document
python chunk_02.py      # print the generated chunks
python embed_03.py      # print the embedding shape and a sample vector
python retrieve_05.py   # print the top chunks for a sample question
```

## Configuration

| Setting            | Where            | Current value         | Why it matters |
|--------------------|------------------|-----------------------|----------------|
| Chunk size / overlap | `chunk_02.py`  | <!-- TODO -->         | Chunks that are too small lose context; chunks that are too large mix several topics into one vector and weaken matches. Overlap keeps sentences that cross a boundary from being split. |
| Embedding model    | `embed_03.py`    | `all-MiniLM-L6-v2` (384 dims) | Fast and small, but weaker than larger models. Changing it means rebuilding the index, because vectors from different models can't be compared. |
| Top-k              | `retrieve_05.py` | `3`                   | How many chunks the LLM sees. More chunks raise the chance the answer is included but add noise and prompt length. |
| LLM                | `generate_06.py` | `llama3.2`            | Any model pulled into Ollama can be used. |
| Prompt template    | `generate_06.py` | Answer only from context; say "I don't know" otherwise | Restricting the model to the context reduces made-up answers. |

## Project Status

- [x] Stage 1: Document loading
- [x] Stage 2: Chunking with overlap
- [x] Stage 3: Local embeddings
- [x] Stage 4: Storage
- [x] Stage 5: Retrieval
- [x] Stage 6: Generation

**Planned:**
- [ ] Interactive question loop, so the models load once per session
- [ ] Show which chunks each answer came from
- [ ] Improve retrieval ranking (see Known Limitations)

## Known Limitations

- **Retrieval can miss the best section.** In testing, a question about a
  document's "known limitations" section did not always rank that section
  first. Chunks that mention the topic's name often outscore the chunk that
  actually answers the question, especially when a section heading lands in a
  different chunk from its content.
- **The index can go stale.** Nothing checks whether `embeddings.npy` still
  matches the source document. After editing the document, `store_04.py` must
  be re-run manually.
- **Models reload on every run.** The embedding model loads when
  `embed_03.py` is imported, so each question pays a startup cost of several
  seconds.
- **Brute-force search.** Every question is scored against every chunk. This
  is instant for one document but would need an approximate nearest-neighbor
  index (such as FAISS) to scale to large collections.
- **Single document.** The loader reads one UTF-8 text file.
- **Overlap must be smaller than chunk size**, or the chunker can't advance.

## License

<!-- TODO: add a license if you make this public (MIT is common for portfolios). -->