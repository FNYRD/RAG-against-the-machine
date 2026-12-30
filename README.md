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

### Download

```bash
git clone https://github.com/FNYRD/RAG-against-the-machine-.git
cd RAG-against-the-machine-
```

### Requirements

- [uv](https://docs.astral.sh/uv/) with Python 3.14.
- The vLLM repository (version 0.10.1).
- The question datasets.
- Node.js 24, only for the web chat without Docker.
- Docker, only for the web chat with Docker.

The repository and the datasets are not in this project. You can keep them in
any folder and tell the command where they are with an option.

### Folders

| Option | What it points to | Commands | Default |
| --- | --- | --- | --- |
| `--raw_dir` | Repository to index | `index` | `data/raw` |
| `--processed_dir` | Index | `index`, `search`, `search_dataset`, `answer`, API server | `data/processed` |
| `--dataset_path` | Questions file | `search_dataset`, `evaluate` | none, required |
| `--student_search_results_path` | Search results file | `answer_dataset`, `evaluate` | none, required |
| `--save_directory` | Output folder | `search`, `search_dataset`, `answer`, `answer_dataset` | `search`: `data/output/search_results/search`; `answer`: `data/output/search_results_and_answer/answer`; required in the other two |
| `--report_dir` | Report folder | `evaluate` | `data/output/evaluation_reports` |
| `--log_dir` | Log folder | all commands, API server | `logs` |

If you build the index with another `--processed_dir`, pass the same one to the
commands that read it.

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
uv run python -m src index --max_chunk_size 2000 \
  --raw_dir data/raw --processed_dir data/processed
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
`make server PORT=8000`. To serve an index from another folder, run:

```bash
uv run python -m src.api.server --port 1024 --processed_dir data/processed
```

### Web chat

Docker does not use the folder options. The image copies `data/`, so the
repository must be in `data/raw/` and the index in `data/processed/`. Build the
index first. Then run:

```bash
docker compose up --build
```

Open `http://localhost:5173`. The API is on `127.0.0.1:1024`.

### Supported generation models

| Model | Use |
| --- | --- |
| `Qwen/Qwen3-0.6B` | Default. All the results in this README use it |
| `Qwen/Qwen3-1.7B` | Optional. Same family and chat format; slower on CPU, with an estimated 7 GB of RAM. Not measured in this project |

To use the optional model:

1. In `src/shared/defaults.py`, change the constant:

   ```python
   GENERATION_MODEL: str = "Qwen/Qwen3-1.7B"
   ```

2. Ask a question. The first answer downloads the model:

   ```bash
   uv run python -m src answer "How to configure OpenAI server?" --k 10
   ```

The index does not need to be rebuilt, because the answer model takes no part in
the search. Cached answers are kept apart for each model. If the API server is
running, restart it. To go back to the default, restore `Qwen/Qwen3-0.6B`.

### Checks

```bash
make lint
make clean
```

### Testing

The project was tested during development with a private `pytest` suite. It is
not included in this repository, so `uv run pytest` finds no tests here.

- **Tests of each part:** chunkers, tokenizer, BM25, semantic and hybrid
  ranking, index builder, storage, cache, services, run log, command line and
  HTTP API. Each part was tested apart, with test doubles where the real models
  were not needed.
- **Tests of the whole system:** the project requirements, and scenarios of basic
  use, index life cycle and stress.

The suite was run with `uv run pytest` while the parts were built, to find errors
and to check that a change did not break another part. Retrieval quality was
measured apart, with the public questions; see
[Performance analysis](#performance-analysis).

## Resources

### References

- [Retrieval-Augmented Generation (Lewis et al., 2020)](https://arxiv.org/abs/2005.11401)
- [Okapi BM25](https://en.wikipedia.org/wiki/Okapi_BM25)
- [Reciprocal Rank Fusion (Cormack et al., 2009)](https://plg.uwaterloo.ca/~gvcormac/cormacksigir09-rrf.pdf)
- [Sentence Transformers](https://sbert.net)
- [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2)
- [Qwen3-0.6B](https://huggingface.co/Qwen/Qwen3-0.6B)
- [FastAPI](https://fastapi.tiangolo.com)
- [Pydantic](https://docs.pydantic.dev)
- [Python Fire](https://github.com/google/python-fire)

### Use of AI

AI was used in all parts of the project, for these tasks:

- Studying the concepts.
- Validating and discussing the design.
- Testing.
- Writing the code, while I reviewed and approved it.

## System architecture

The system has two flows that share the index on disk.

```
Indexing
  data/raw -> path finder -> chunking -> BM25 data -> store (new version)
                                                        |
                                  background process: embeddings

Query
  CLI or API -> services -> cache -> store -> retriever -> sources
                                                   |
                                  answer service -> Qwen3-0.6B -> answer
```

The code is in `src/`, in these layers:

| Folder | What it does |
| --- | --- |
| `shared/` | Data models (pydantic), constants, tokenizer and file hash. |
| `indexing/` | Finds the files, cuts them into chunks, computes the BM25 data and the embeddings. |
| `store/` | Saves and loads the index versions. |
| `retrieval/` | BM25, semantic and hybrid retrievers, with the same `search` method. |
| `services/` | Search, answer, evaluation and the answer model. |
| `cache/` | Saves the results of repeated queries on disk. |
| `logs/` | Writes warnings and errors to `stderr` and to a log file per run. |
| `api/` | FastAPI server with `/search`, `/answer` and `/health`. |

`src/__main__.py` is the command line. The command line and the API server only
call the services, so both give the same results.

The web chat in `frontend/` (React) calls the API. Docker runs the two
together.

## Chunking strategy

Each file type has its own chunker. All of them follow these rules: a chunk is
never longer than `--max_chunk_size` (2000 characters by default), and its text
is an exact slice of the file.

- **Python (`.py`):** cut by structure with `ast`. Each function and each
  method is a piece. The code between them forms other pieces. A piece that is
  too long is cut by statements. A file that Python cannot read is cut by lines.
- **Markdown (`.md`):** cut by sections (titles). A section that is too long is
  cut by paragraphs and code blocks. A code block stays with the paragraph that
  describes it, when both fit.
- **`CMakeLists.txt`:** cut by blocks (`if`, `foreach`, `function`...).
- **Other `.txt`:** one chunk per paragraph. A long paragraph is cut at a
  sentence end, a line end or a comma.

A chunk can also have a header, kept apart from its text: the class and
function, the titles or the CMake conditions that contain it. The header is not
counted in the size. BM25 and the embeddings read it together with the text.

## Retrieval method

`--method` chooses how the chunks are ranked. The default is `lexical`.

- **`lexical` (BM25):** matches words (`k1 = 1.2`, `b = 0.75`). The text is
  lowercased and `snake_case` and `CamelCase` names are split. Frequent names of
  the codebase (such as `vllm`) stay whole. 33 common English words are
  removed. The score of a `.md` chunk is then multiplied by 1.3 (`MD_BOOST`),
  because documentation chunks are few next to the Python ones.
- **`semantic`:** compares meaning. The model `all-MiniLM-L6-v2` turns each
  chunk and the question into vectors, and the chunks are ranked by cosine
  similarity. A long chunk has several vectors and its best one counts.
- **`hybrid`:** joins the two rankings with Reciprocal Rank Fusion. Each list
  gives a chunk `1 / (100 + position)` and the two values are added. It
  does not use `MD_BOOST`.

The index is built once. A search only loads it. The results of repeated
queries come from a cache on disk, tied to the index version.

## Performance analysis

The figures come from the public questions (100 about documentation and 99 about
code), with `--k 10`, on an Apple M3. recall@k is the share of the correct
sources found in the first k results. A source counts as found when a result is
in the same file and their character ranges overlap with IoU > 0.05.

### Recall with chunks of 2000 characters

| Method | Questions | recall@1 | recall@3 | recall@5 | recall@10 |
| --- | --- | --- | --- | --- | --- |
| lexical | docs | 60.0 % | 80.0 % | 84.0 % | 85.0 % |
| lexical | code | 33.3 % | 55.6 % | 63.6 % | 71.7 % |
| semantic | docs | 39.0 % | 57.0 % | 64.0 % | 72.0 % |
| semantic | code | 23.2 % | 45.5 % | 51.5 % | 64.6 % |
| hybrid | docs | 51.0 % | 76.0 % | 81.0 % | 84.0 % |
| hybrid | code | 39.4 % | 57.6 % | 66.7 % | 72.7 % |

The goals are a recall@5 of 80 % on documentation and 50 % on code. `lexical`
and `hybrid` reach both.

`MD_BOOST` raises the `lexical` recall@5 on documentation from 80.0 % to 84.0 %
and lowers it on code from 65.7 % to 63.6 %.

### Chunk size

recall@5 for each `--max_chunk_size`, measured before `MD_BOOST` was added, so
the `lexical` columns do not include it:

| Size | Chunks | lexical docs | lexical code | hybrid docs | hybrid code |
| --- | --- | --- | --- | --- | --- |
| 2000 | 65638 | 80.0 % | 65.7 % | 81.0 % | 66.7 % |
| 1500 | 79710 | 79.0 % | 66.7 % | 80.0 % | 67.7 % |
| 1000 | 101208 | 80.0 % | 68.7 % | 82.0 % | 67.7 % |
| 500 | 137732 | 79.0 % | 63.6 % | 78.0 % | 63.6 % |

A size of 1000 gives slightly better results, at most 3 points. The default
stays at 2000, which gives fewer chunks and also reaches both goals.

### Speed with chunks of 2000 characters

| Task | Time |
| --- | --- |
| Lexical index of the whole corpus | 13 s |
| Embeddings, computed in the background | 321 s |
| `search_dataset`, 199 questions, `lexical` | 14 s |
| `search_dataset`, 199 questions, `semantic` | 21 s |
| `search_dataset`, 199 questions, `hybrid` | 48 s |

The `search_dataset` times add the two runs, one for each dataset.

## Design decisions

- **Versioned index.** A new version is written apart, checked and only then
  made active with one atomic file replacement. An interrupted run leaves the
  previous version working.
- **Embeddings in the background.** `index` ends as soon as the lexical index is
  ready, so it does not wait several minutes for the embeddings.
- **Incremental indexing.** Each version stores the SHA-256 of every file. Only
  new or changed files are cut and embedded again.
- **One retriever interface.** The three retrievers share `search`, so adding
  semantic and hybrid search did not change the command line or the API.
- **One service layer.** The command line and the API call the same services.
- **Strict data models.** Data that enters a part of the system is validated
  with pydantic, and no type is converted.
- **Cache tied to the index version.** A new version never returns results of an
  old one.
- **Simple vector search.** All vectors are compared with NumPy. No vector
  database is needed for this size.
- **`sentence-transformers` on CPU.** It was faster than `fastembed` in our
  measurements.
- **Prompt limit of 3200 tokens.** A prompt of about 28000 tokens did not finish
  in 9 minutes on CPU. Sources that do not fit are left out and reported.
- **No thinking mode.** The answer model writes at most 200 tokens, without its
  thinking step, after tests with real questions.
- **Local API only.** The server has no authentication, so it listens only on
  `127.0.0.1`.

## Challenges faced

- **Embeddings were too slow to be part of `index`.** On CPU, computing them
  for the whole corpus takes several minutes. `index` now activates the lexical
  version first and a background process adds the embeddings.
- **Misleading speed measurements.** On a Mac, `sentence-transformers` uses the
  Apple GPU by default. The embeddings are now computed and measured on CPU,
  like on the target machine.
- **Long prompts did not finish.** A prompt close to the model limit was not
  answered after 9 minutes on CPU. The prompt is now limited to 3200 tokens.
- **Exact character positions.** Sources are compared by character range, so
  files are read as bytes and decoded as UTF-8, which keeps `\r\n` line endings
  unchanged.
- **Hybrid search lowered recall on documentation.** Fusing the first 100
  chunks of each ranking gave a recall@5 of 76 %. Fusing only the first k of
  each gives 80 % or more, but code questions gain less.

## Example usage

A step by step guide. Run every command from the root of the project, unless a
step says otherwise.

### 1. Download and install

```bash
git clone https://github.com/FNYRD/RAG-against-the-machine-.git
cd RAG-against-the-machine-
make install
```

`make install` installs the dependencies and downloads the two models.

### 2. Build the index

Tell `index` where the vLLM repository is with `--raw_dir`, and where to save
the index with `--processed_dir`:

```bash
uv run python -m src index --max_chunk_size 2000 \
  --raw_dir data/raw --processed_dir data/processed
```

The lexical index is ready when the command ends. The embeddings need some more
minutes in the background. They are ready when this file exists (`v1_2000` is
the version that `index` prints):

```bash
ls data/processed/v1_2000/vectors.npy
```

### 3. Use it from the terminal

Search one question. The sources are saved to a JSON file in the folder of
`--save_directory`:

```bash
uv run python -m src search "How to use LoRA adapters?" --k 3 \
  --processed_dir data/processed \
  --save_directory data/output/search_results/search
```

Answer one question. The answer and its sources are printed as JSON and saved to
a file in the folder of `--save_directory`:

```bash
uv run python -m src answer "How to use LoRA adapters?" --k 3 \
  --processed_dir data/processed \
  --save_directory data/output/search_results_and_answer/answer
```

Both commands accept `--method lexical`, `semantic` or `hybrid`.

Run a whole dataset. First search, then answer, then measure the recall. Change
the paths after `--dataset_path` to the folder where your datasets are:

```bash
uv run python -m src search_dataset \
  --dataset_path data/datasets/UnansweredQuestions/dataset_docs_public.json \
  --k 10 \
  --processed_dir data/processed \
  --save_directory data/output/search_results/UnansweredQuestions

uv run python -m src answer_dataset \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --save_directory data/output/search_results_and_answer/UnansweredQuestions

uv run python -m src evaluate \
  --student_search_results_path data/output/search_results/UnansweredQuestions/dataset_docs_public.json \
  --dataset_path data/datasets/AnsweredQuestions/dataset_docs_public.json \
  --report_dir data/output/evaluation_reports
```

`evaluate` prints:

```
Recall@1: 0.600
Recall@3: 0.800
Recall@5: 0.840
Recall@10: 0.850
Report: data/output/evaluation_reports/dataset_docs_public_v1_2000_lexical_k10.json
```

### 4. Use the API

Start the server and leave this terminal open:

```bash
uv run python -m src.api.server --port 1024 --processed_dir data/processed
```

In a second terminal:

```bash
curl "http://127.0.0.1:1024/health"
curl "http://127.0.0.1:1024/search?query=LoRA&k=3"
curl "http://127.0.0.1:1024/answer?query=LoRA&k=3&method=hybrid"
```

Stop the server with `Ctrl+C`.

### 5. Run the web chat without Docker

It needs [Node.js](https://nodejs.org) 24 and the server of step 4 running on
port 1024. In a second terminal:

```bash
cd frontend
npm ci
npm run dev
```

Open `http://localhost:5173`. Use `localhost`, not `127.0.0.1`: the API only
accepts that origin.

In the chat:

1. Skip the intro video.
2. Choose `lexical`, `semantic` or `hybrid`, and the number of sources in `K`.
3. Write a question and press `answer` or `search`. `Enter` does not send it.
4. Press `health` to see the state of the index.

Stop the chat and the server with `Ctrl+C`.

### 6. Run everything with Docker

It needs Docker running. Before you start:

1. Do steps 1 and 2 with the repository in `data/raw/` and the index in
   `data/processed/`. Docker does not use the folder options, because the image
   copies `data/`. Wait for the embeddings if you want `semantic` and `hybrid`.
2. Stop the server and the chat of steps 4 and 5, because Docker uses the same
   ports.

Build and start the API and the chat:

```bash
docker compose up --build
```

Open `http://localhost:5173`. The API is on `http://127.0.0.1:1024`. The models
are read from `~/.cache/huggingface` of your computer.

To stop, press `Ctrl+C`. To remove the containers:

```bash
docker compose down
```

After a new `index`, run `docker compose up --build` again, so the image gets
the new data.
