---
title: RAG PDF Chatbot
emoji: "\U0001F4DA"
colorFrom: blue
colorTo: indigo
sdk: docker
app_port: 7860
pinned: false
---

# RBI Grade B RAG Chatbot

An asynchronous Retrieval-Augmented Generation (RAG) chatbot built on top of
a single source PDF (the RBI Grade B Core Compendium). The system extracts
text from the PDF, splits it into overlapping chunks, computes sentence
embeddings on CPU, and answers user questions by retrieving the most
semantically similar chunks and passing them as grounded context to a hosted
LLM. Answers stream into the browser in real time with page citations.

The project is designed to run on a standard Windows or Linux machine without
a GPU. All embedding work happens on the CPU, and the LLM is called over the
network through the Groq free tier.


## Features

- Local CPU-only embedding pipeline using `sentence-transformers`
  (`all-MiniLM-L6-v2`, 384 dimensions).
- Cosine similarity search implemented with PyTorch tensors.
- Persistent index on disk under `.rag_index/` so the embedding step runs
  only once per PDF.
- Asynchronous FastAPI backend with Server-Sent Events for token streaming.
- Multi-turn chat with conversation history.
- Hosted LLM inference via Groq (Llama 3.3 70B by default).
- Inline citations (`[1]`, `[2]`, ...) linked to a side panel that shows
  the retrieved excerpts with page numbers and similarity scores.
- Single-page chat UI with no build step.


## How it works

```
PDF ──► extract text (PyMuPDF)
     ──► chunk into overlapping windows (~512 chars, 64 overlap)
     ──► embed each chunk on CPU (sentence-transformers)
     ──► save tensors to .rag_index/

Query ──► embed the question
       ──► cosine similarity against all chunks (PyTorch matmul)
       ──► take top-K
       ──► inject as labeled excerpts into the LLM prompt
       ──► stream the answer token by token via SSE
```

The system prompt instructs the model to answer only from the retrieved
excerpts and to add `[n]` citations. If the answer is not in the excerpts,
the model is told to say so rather than guess.


## Tech stack

| Layer       | Library                              |
|-------------|--------------------------------------|
| PDF parsing | PyMuPDF (`fitz`)                     |
| Embeddings  | sentence-transformers, PyTorch (CPU) |
| Retrieval   | PyTorch (cosine via matmul + topk)   |
| Backend     | FastAPI, Uvicorn                     |
| Templating  | Jinja2                               |
| LLM         | Groq (`llama-3.3-70b-versatile`)     |
| Frontend    | Vanilla HTML, CSS, JavaScript        |


## Prerequisites

- Python 3.10 or newer
- A Groq API key (free tier is sufficient). Get one at
  https://console.groq.com/keys
- The source PDF placed in the project root. Any single `.pdf` file in the
  root is picked up automatically.


## Installation

Clone or download the project, then from the project root:

```powershell
# 1. Create and activate a virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 2. Install PyTorch (CPU build is fine on Windows)
pip install torch

# 3. Install everything else
pip install -r requirements.txt
```

On Linux or macOS, swap the activation command for `source .venv/bin/activate`.


## Configuration

Copy `.env.example` to `.env` and fill in the values:

```powershell
Copy-Item .env.example .env
```

Open `.env` in any text editor and set:

| Variable        | Required | Default                      | Description                                                                 |
|-----------------|----------|------------------------------|-----------------------------------------------------------------------------|
| `GROQ_API_KEY`  | Yes      | (none)                       | Your Groq API key. Without this the chat endpoint returns 500.              |
| `GROQ_MODEL`    | No       | `llama-3.3-70b-versatile`    | Any model ID supported by Groq.                                             |
| `TOP_K`         | No       | `5`                          | Number of retrieved chunks passed to the LLM per query.                     |
| `TEMPERATURE`   | No       | `0.3`                        | LLM sampling temperature. Lower values are more deterministic.              |
| `HOST`          | No       | `127.0.0.1`                  | Bind address. Use `0.0.0.0` to allow access from other devices on the LAN.  |
| `PORT`          | No       | `5000`                       | Port to listen on.                                                          |

The `.env` file is listed in `.gitignore` and will not be committed if you
later turn the project into a git repository.


## Running

From the project root with the virtual environment active:

```powershell
python app.py
```

You will see a startup banner like this:

```
============================================================
  RBI Grade B RAG Chatbot
============================================================
  Open in your browser:  http://localhost:5000
  API status check:      http://localhost:5000/api/status
  Press CTRL+C to stop
============================================================
```

Open the URL printed in the banner in a web browser. The first start parses
the PDF and computes embeddings, which takes 30 to 90 seconds depending on
your CPU. Subsequent starts load the cached index from `.rag_index/` and are
nearly instant.


## Using the chat

1. Wait for the status bar in the top right to read
   `<N> chunks, llama-3.3-70b-versatile`. A green dot means the index loaded
   successfully.
2. Type a question in the box at the bottom of the page and press Enter.
   Use Shift+Enter to insert a newline without sending.
3. The retrieved sources appear in the right sidebar as soon as the query is
   sent. The answer streams into the chat area below it.
4. Inline references like `[1]` and `[2]` in the answer correspond to the
   numbered entries in the sidebar.
5. Follow-up questions reuse the conversation history, so you can ask
   "explain that further" or "give an example" after the first answer.


## API reference

The application exposes four HTTP endpoints. Apart from the HTML page, they
return JSON.

### `GET /`

Serves the chat UI.

### `GET /api/status`

Reports backend readiness. Useful for confirming the index is loaded and
the LLM is configured before opening the UI.

```json
{
  "status": "ready",
  "pdf": "RBI_GradeB_2026_Core_Compendium.pdf",
  "total_chunks": 91,
  "embedding_dim": 384,
  "device": "cpu",
  "model": "llama-3.3-70b-versatile",
  "llm_configured": true
}
```

### `POST /api/search`

Returns the top-K most similar chunks for a query without invoking the LLM.
Useful for debugging retrieval quality.

Request:

```json
{ "query": "Open Market Operations", "top_k": 5 }
```

Response:

```json
{
  "query": "Open Market Operations",
  "pdf": "RBI_GradeB_2026_Core_Compendium.pdf",
  "results": [
    { "id": 12, "page": 18, "text": "...", "score": 0.7421 }
  ]
}
```

### `POST /api/chat`

Streaming chat endpoint. Returns `text/event-stream` with three event types:

- `sources` (sent once at the start): the chunks used to ground the answer.
- `token` (sent many times): an incremental piece of the model's reply.
- `done` (sent once at the end): summary including token usage.
- `error` (sent on failure): a human-readable error message.

Request:

```json
{
  "message": "What is OMO?",
  "history": [
    { "role": "user", "content": "Earlier question" },
    { "role": "assistant", "content": "Earlier answer" }
  ],
  "top_k": 5
}
```


## Project structure

```
RAG_RBI_GRADE/
├── app.py                       FastAPI application and endpoints
├── rag_engine.py                PDF parsing, chunking, embedding, search
├── requirements.txt             Python dependencies
├── .env.example                 Template for environment variables
├── .env                         Your local environment (gitignored)
├── .gitignore
├── README.md                    This file
├── templates/
│   └── index.html               Single-page chat UI
├── .rag_index/                  Cached embeddings (auto-generated)
│   ├── chunks.json
│   └── embeddings.pt
└── RBI_GradeB_2026_Core_Compendium.pdf
```


## Reindexing

The embedding index is built once and saved to `.rag_index/`. If you replace
the PDF or change the chunking parameters in `rag_engine.py`, delete the
folder and restart the server:

```powershell
Remove-Item -Recurse -Force .rag_index
python app.py
```

The chunking parameters are constants near the top of `rag_engine.py`:

- `CHUNK_SIZE` (default 512): target characters per chunk.
- `CHUNK_OVERLAP` (default 64): characters of overlap between adjacent chunks.
- `EMBED_MODEL_NAME` (default `all-MiniLM-L6-v2`): any sentence-transformers
  model. Smaller models are faster on CPU; larger models tend to retrieve
  better but use more RAM.


## Standalone CLI

`rag_engine.py` also runs as a command-line tool for quick retrieval tests
without spinning up the web server:

```powershell
python rag_engine.py
```

It builds (or loads) the index and prompts for queries in the terminal. Type
`quit` to exit.


## Troubleshooting

**`Internal Server Error` on opening the page.**
Make sure you are not using an old version of Starlette with a new version
of FastAPI, or vice versa. Reinstall with `pip install -r requirements.txt`.

**`GROQ_API_KEY is not set`.**
The `.env` file is missing, in the wrong location, or empty. The file must
be in the project root next to `app.py`. After editing, restart the server.

**`429 RESOURCE_EXHAUSTED` from Groq.**
You have hit the free-tier rate limit. Wait the number of seconds the error
message reports, or switch to a smaller model such as `llama-3.1-8b-instant`
by updating `GROQ_MODEL` in `.env`.

**The server prints `No PDF files found in the project root.`**
Put any `.pdf` file in the same folder as `app.py`. The first PDF found
alphabetically is used.

**Embedding step is very slow on first run.**
This is expected. CPU embedding of a 100-page PDF takes around a minute.
The result is cached, and subsequent starts load instantly.

**The model says it cannot find the answer even though it is in the PDF.**
The retrieved chunks may not contain the relevant section. Try increasing
`TOP_K` in `.env`, or rephrase the question to use vocabulary closer to the
text. You can inspect what was retrieved by calling `POST /api/search`
directly or by looking at the sources panel in the UI.

**Port 5000 is already in use.**
Set `PORT=5001` (or any free port) in `.env` and restart.


## Notes on cost and privacy

- Embedding and retrieval run entirely on your machine. The PDF contents
  never leave your computer during these steps.
- For each chat turn, only the retrieved excerpts plus the conversation
  history are sent to Groq. The full PDF is never uploaded.
- Groq's free tier is sufficient for normal study use (30 requests per
  minute, 14,400 per day). No payment information is required.


## From prototype to production

The current build is fine for one user and one PDF. Turning it into something
a team or a company could rely on would mean changing several pieces. These
are the main ones, roughly in the order I would tackle them.

**Auth and tenant isolation.** Right now anyone on the network can hit the
server. A real deployment needs login (OAuth or similar), per-user roles, and
a way to keep one organization's documents separated from another's. The
usual pattern is a `tenant_id` on every record and strict filtering on every
query.

**A real vector store.** Holding the embedding tensor in memory works only at
small scale. Past a few thousand documents you want a dedicated vector
database like Qdrant, pgvector, or Weaviate. They handle millions of vectors,
filter by metadata at query time, and let several app servers share one
index.

**Better retrieval.** Plain top-K cosine search misses a lot. Two cheap
upgrades give big quality gains: combine vector search with keyword search
(hybrid), and re-rank the top 50 candidates with a cross-encoder before
sending the best 5 to the LLM. Most production RAG systems do both.

**Ingestion as its own service.** The app picks up one PDF on startup. A real
system needs file uploads, multiple formats, table extraction,
deduplication, version tracking, and a way to delete a document and its
embeddings on request. That work belongs in a background worker, not in the
request path.

**LLM operations.** One provider is a single point of failure. Production
setups route through a gateway like LiteLLM with a fallback model, log every
call for cost tracking, and cache common queries semantically so the same
question is not paid for twice.

**Observability.** Metrics, structured logs, traces. RAG-specific signals
worth tracking: retrieval latency, hit rate against a fixed eval set, the
"I don't know" rate, and token usage per user. Langfuse or Phoenix plus
OpenTelemetry covers this.

**Security and evaluation.** Treat retrieved text as untrusted input. PDFs
can contain prompt injections. Strip PII before embedding. Rate-limit per
user and cap token budgets. And keep an eval set of 50 to 100 real
question-answer pairs that gate every prompt or model change. Without it you
cannot tell if a change helped or hurt.

**Deployment basics.** Dockerfile, CI on every PR, separate staging and
production environments, secrets in a real vault rather than `.env`, health
and readiness endpoints, rolling deploys. Boring work, but most production
outages come from getting these wrong rather than from the AI parts.

The pattern across all of this is the same. Every assumption a one-user demo
gets to make falls apart at scale. Most of the work is finding those
assumptions and replacing them one at a time.
