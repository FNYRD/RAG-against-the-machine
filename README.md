*This project has been created as part of the 42 curriculum by jericard.*

## Description

RAG against the machine is a Retrieval-Augmented Generation system that answers
questions about a codebase: the vLLM repository (version 0.10.1).

The goal is to find the right evidence in a large codebase and make a small
model answer from it. The system works in four stages:

1. **Indexing:** cuts the `.py`, `.md` and `.txt` files into chunks of at most
   2000 characters and builds a searchable index.
2. **Retrieving:** finds the chunks that best match a question.
3. **Augmenting:** puts those chunks in the context of the model, within its
   token budget.
4. **Generating:** `Qwen/Qwen3-0.6B` writes the answer from that context.

On top of the mandatory pipeline, the project has the five bonuses: semantic
search with embeddings, hybrid ranking, incremental indexing, caching and a
local HTTP API. A small web chat, run with Docker, uses that API.

## Instructions

### Requirements

- [uv](https://docs.astral.sh/uv/) with Python 3.14.
- The vLLM repository in `data/raw/vllm-0.10.1/`.
- The question datasets in `data/datasets/UnansweredQuestions/` and
  `data/datasets/AnsweredQuestions/`.
- Docker, only for the web chat.

### Installation

```bash
make install
```

It installs the dependencies and downloads the embedding model and the answer
model. To install only the dependencies, run `uv sync`; each model is then
downloaded the first time it is used.

### Execution

All commands run as `uv run python -m src <command> [options]`. Start by
building the index:

```bash
uv run python -m src index --max_chunk_size 2000
```

The command ends when the lexical index is ready. The embeddings are then
computed in the background. Until they are ready, `--method semantic` and
`--method hybrid` report that they are not available.

The commands are `index`, `search`, `search_dataset`, `answer`,
`answer_dataset` and `evaluate`. To see the options of a command:

```bash
uv run python -m src <command> --help
```

### HTTP API

```bash
make server
```

The server listens on `127.0.0.1:1024`. To use another port, run
`make server PORT=8000`.

### Web chat

Build the index first, because the image copies the `data/` folder. Then run:

```bash
docker compose up --build
```

Open `http://localhost:5173`. The API is on `127.0.0.1:1024`.

### Checks

```bash
make lint
uv run pytest
make clean
```
